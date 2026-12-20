// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// GLM-5.3-Flash layer-45 (NextN) draft-block sequence bookkeeping. Host only: no Level-Zero types, so the CPU
// suites exercise the exact position arithmetic the engine runs (tests/test_glm5_spec_cpu.cpp).
//
// What the draft block computes. For position p of the committed stream the block consumes
//     x_p = eh_proj(concat(enorm(embed(t_{p+1})), hnorm(h_p)))
// where t_{p+1} is the token that follows position p and h_p is the backbone's collapsed pre-norm hidden state at
// p (the same mean over the mHC streams that feeds the final norm). It writes its own MLA/indexer state at p and its
// output at p predicts t_{p+2}. So the draft block is its own sequence whose row p needs the *target's* hidden state
// of p; a draft row computed from a drafted hidden state is a guess and must never stay in the committed cache.
//
// Lazy commit. The engine therefore keeps the block's cache in two parts:
//   committed rows  rows 0 .. committed-1 of the block's local sequence, each built from (real token, real hidden).
//                   They advance only inside plan_catchup()/commit(): the target rows of every verified position.
//   speculative     the K - 1 autoregressive steps of one proposal write rows past `committed` from drafted hidden
//                   states. They are overwritten by the next catch-up, and the indexer's compression state is
//                   snapshotted before them and restored after, so a rejected draft leaves no trace. That is the
//                   whole "rollback" of the block: nothing to undo, because nothing speculative was ever committed.
//
// Window. A long prompt would cost a full layer of MoE streaming per prompt chunk, so the block only follows the last
// `context` positions of the prompt (`base` = n_prompt - context). The block has no RoPE (GLM-5.3 MLA is no-RoPE), so
// its local positions are simply absolute - base. Hidden states of the last `ring_rows()` forward rows stay in a ring
// (slot = absolute position % ring_rows) so a catch-up can read them back without having been planned at prefill time.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kGlm5MtpMaxK = 4;             // most drafts one proposal produces (--mtp-k 1..4)
inline constexpr int kGlm5MtpDefaultK = 2;         // --mtp-weights without --mtp-k
inline constexpr int kGlm5MtpBatchRows = 16;       // rows of one layer-45 call (the exact verify row bound)
inline constexpr int kGlm5MtpDefaultContext = 512; // prompt positions the block follows (XE_GLM5_MTP_CTX)
inline constexpr int kGlm5MtpMaxContext = 1024;

// The block's indexer compresses groups of 4 rows keyed by absolute position % 4, so the local window base
// must be a multiple of 4: local_pos % 4 == abs_pos % 4 for every row.
inline int glm5_mtp_align_base(int base) { return base <= 0 ? 0 : (base & ~3); }

// XE_GLM5_MTP_NORM=0|1|2|3 (default 3):
//   0 legacy: pre-final_norm target hidden, raw block output fed back
//   1 target final_norm(hc_mean(x_hc)) only
//   2 recurrent shared_head.norm(block output) chaining only
//   3 both (upstream GLM5Next MTP)
inline int glm5_mtp_parse_norm_mode(const char* v) {
    if (v == nullptr || v[0] == '\0') return 3;
    if (v[1] == '\0' && v[0] >= '0' && v[0] <= '3') return v[0] - '0';
    throw std::invalid_argument("Fail-closed: XE_GLM5_MTP_NORM must be 0, 1, 2 or 3 (got '" + std::string(v) + "')");
}
inline bool glm5_mtp_norm_target(int mode) { return mode == 1 || mode == 3; }
inline bool glm5_mtp_norm_recurrent(int mode) { return mode == 2 || mode == 3; }

// XE_GLM5_MTP_CTX / XE_GLM5_MTP_CONTEXT value parser (strict decimal integer in 1..kGlm5MtpMaxContext).
inline int glm5_mtp_parse_context(const char* v, int dflt) {
    if (v == nullptr || v[0] == '\0') return dflt;
    const std::string s(v);
    bool digits = true;
    for (char c : s) digits = digits && c >= '0' && c <= '9';
    if (!digits || s.size() > 9) {
        throw std::invalid_argument("Fail-closed: XE_GLM5_MTP_CTX must be an integer in 1.." +
                                    std::to_string(kGlm5MtpMaxContext) + " (got '" + s + "')");
    }
    const int x = std::stoi(s);
    if (x < 1 || x > kGlm5MtpMaxContext) {
        throw std::invalid_argument("Fail-closed: XE_GLM5_MTP_CTX must be an integer in 1.." +
                                    std::to_string(kGlm5MtpMaxContext) + " (got '" + s + "')");
    }
    return x;
}

class Glm5MtpSeq {
public:
    // Ring slots [slot, slot + n) receive rows [row, row + n) of one forward (capture), or are read for a catch-up
    // batch (src segments: the batch's rows in order).
    struct Seg {
        int slot = 0;
        int row = 0;
        int n = 0;
    };
    struct Batch {
        int first_pos = 0;   // absolute position of the batch's first row
        int rows = 0;        // 1 .. batch_rows
        int local_pos = 0;   // the block's own position of that row (first_pos - base)
        int n_src = 0;       // ring segments holding the rows' hidden states, in row order
        Seg src[2];
    };
    struct Plan {
        bool restart = false;   // the block's window moved: reset its indexer state; rows restart at local position 0
        bool cached = false;    // nothing to catch up: the last committed row is the one the proposal needs
        int base = 0;           // base after applying the plan
        int committed = 0;      // committed local rows after applying the plan
        std::vector<Batch> batches;
    };

    explicit Glm5MtpSeq(int context = kGlm5MtpDefaultContext, int batch_rows = kGlm5MtpBatchRows)
        : context_(context), batch_(batch_rows) {
        if (context_ < 1 || context_ > kGlm5MtpMaxContext) {
            throw std::invalid_argument("XE_GLM5_MTP_CONTEXT must be in 1.." + std::to_string(kGlm5MtpMaxContext));
        }
        if (batch_ < 1 || batch_ > 64) throw std::invalid_argument("glm5 mtp batch rows must be in 1..64");
    }

    int context() const { return context_; }
    int batch_rows() const { return batch_; }
    // Forward rows the ring keeps. The newest verify block may hold up to `batch` rows the target later rejects, and
    // they sit in the ring too, so the guaranteed history is ring_rows() - batch_rows() = context + 3 positions:
    // three extra rows cover rounding the window base down to a multiple of 4.
    int ring_rows() const { return context_ + batch_ + 3; }

    bool active() const { return active_; }
    int base() const { return base_; }
    int committed() const { return committed_; }
    int local(int abs_pos) const { return abs_pos - base_; }

    void reset() {
        active_ = false;
        base_ = 0;
        committed_ = 0;
    }
    // A new sequence of n_prompt prompt tokens is about to prefill. The block follows its last `context` positions.
    void begin(int n_prompt) {
        if (n_prompt < 1) throw std::invalid_argument("glm5 mtp: empty prompt");
        active_ = true;
        base_ = glm5_mtp_align_base(std::max(0, n_prompt - context_));
        committed_ = 0;
    }

    // Ring segments that capture the hidden states of one forward of `rows` rows starting at absolute `start_pos`.
    // Only the last ring_rows() rows can ever be read back. Returns the segment count (0..2).
    int plan_capture(int start_pos, int rows, Seg out[2]) const {
        if (!active_ || rows < 1 || start_pos < 0) return 0;
        const int R = ring_rows();
        const int cnt = std::min(rows, R);
        const int row0 = rows - cnt;
        const int slot0 = (start_pos + row0) % R;
        if (slot0 + cnt <= R) {
            out[0] = {slot0, row0, cnt};
            return 1;
        }
        const int first = R - slot0;
        out[0] = {slot0, row0, first};
        out[1] = {0, row0 + first, cnt - first};
        return 2;
    }

    // The committed rows the next proposal at `pos` needs: absolute positions [base + committed, pos - 1], each from
    // the hidden state captured for it. `pos` is the position the target's next forward runs at, so the history
    // holds pos + 1 tokens (the pending token at index pos). Does not change the sequence: call commit() once the
    // batches ran. When the gap is longer than the guaranteed history the window restarts at pos - context.
    Plan plan_catchup(int pos) const {
        if (!active_) throw std::logic_error("glm5 mtp: proposal without begin()");
        if (pos < 1) throw std::invalid_argument("glm5 mtp: proposal needs at least one committed position");
        Plan plan;
        plan.base = base_;
        int first = base_ + committed_;
        if (first > pos) throw std::logic_error("glm5 mtp: committed rows run ahead of the stream");
        if (pos - first > context_) {
            plan.restart = true;
            plan.base = glm5_mtp_align_base(pos - context_);
            first = plan.base;
        }
        plan.committed = pos - plan.base;
        if (first == pos) {
            plan.cached = true;
            return plan;
        }
        const int R = ring_rows();
        for (int p = first; p < pos; p += batch_) {
            Batch b;
            b.first_pos = p;
            b.rows = std::min(batch_, pos - p);
            b.local_pos = p - plan.base;
            const int slot0 = p % R;
            if (slot0 + b.rows <= R) {
                b.n_src = 1;
                b.src[0] = {slot0, 0, b.rows};
            } else {
                const int head = R - slot0;
                b.n_src = 2;
                b.src[0] = {slot0, 0, head};
                b.src[1] = {0, head, b.rows - head};
            }
            plan.batches.push_back(b);
        }
        return plan;
    }
    void commit(const Plan& plan) {
        base_ = plan.base;
        committed_ = plan.committed;
    }

private:
    int context_;
    int batch_;
    bool active_ = false;
    int base_ = 0;
    int committed_ = 0;
};

// --mtp-k resolution for glm5_next: --mtp-weights (or a bundled layer 45) without --mtp-k drafts 2; an explicit
// --mtp-k must be 0..4 (0 turns drafting off); --mtp-k > 0 without a draft block fails closed.
inline int glm5_resolve_mtp_k(bool have_block, bool k_set, int k) {
    if (k_set && (k < 0 || k > kGlm5MtpMaxK)) {
        throw std::invalid_argument("--mtp-k must be in 0.." + std::to_string(kGlm5MtpMaxK) + " on glm5_next (got " +
                                    std::to_string(k) + ")");
    }
    if (k_set && k > 0 && !have_block) {
        throw std::invalid_argument("--mtp-k needs the layer-45 draft block: pass --mtp-weights <sidecar_dir> "
                                    "(tools/extract_glm5_mtp_sidecar.py) or use a checkpoint that keeps layer 45");
    }
    if (!have_block) return 0;
    return k_set ? k : kGlm5MtpDefaultK;
}

} // namespace xe2
