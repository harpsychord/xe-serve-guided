// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <cstdlib>
#include <string_view>
#include <vector>

// Commit-to-stop helpers for Qwen4 speculative verification rounds
// (header-only, GPU-free; CPU tests: tests/test_qwen4_spec_commit_cpu.cpp).
//
// In every Qwen4 speculative loop, verify runs on [cur_tok, draft_0, ..., draft_{K-1}]
// and accepts `accepted` draft tokens plus one `bonus` token (1 + accepted total rows).
// Plain decode stops without feeding an EOS token into KV/GDN/PLE/DFlash/MTP state.
// Committing past an accepted EOS token leaves EOS and trailing draft tokens in live_state->tokens
// and model state, causing +k cached_tokens overshoot, lookahead mismatches, or output drift
// on the next warm turn (issue #174).
namespace xe2 {

// Number of verified rows to commit (1 .. 1 + accepted), stopping right before the first
// accepted draft that ends generation (EOS, or defensively max_tokens).
// Signature matches PR #114's q4_dflash_commit_count 1:1 so the helpers collapse cleanly.
// Note: Current Qwen4 callers cap K <= remaining - 1, so max_tokens cannot land mid-span
// at runtime; the completion_tokens + d + 1 >= max_tokens guard is kept defensively.
template <class IsEos>
inline int q4_spec_commit_count(const int* drafts, int accepted, int completion_tokens,
                                int max_tokens, IsEos&& is_eos) {
    for (int d = 0; d < accepted; ++d) {
        if (is_eos(drafts[d]) || completion_tokens + d + 1 >= max_tokens) {
            return d + 1;
        }
    }
    return 1 + accepted;
}

// True when live_state must be invalidated on a stop at emitted index `stop_emit_idx`
// (0 .. accepted, where `accepted` is the bonus slot):
//   - n_commit > stop_emit_idx + 1: more rows were committed than emitted before the stop
//     (e.g., XE_DFLASH_COMMIT_TO_STOP=0 on mid-span EOS).
//   - cb_stop && !eos_stop: callback / stop-string / repetition-or-timeout guard stopped
//     generation without EOS.
// Note: when EOS lands on the bonus slot (stop_emit_idx == accepted), n_commit == 1 + accepted
// == stop_emit_idx + 1, so this returns false and Tier-1 live reuse is preserved even under
// XE_DFLASH_COMMIT_TO_STOP=0.
constexpr bool q4_spec_live_slot_invalidate(int n_commit, int stop_emit_idx,
                                            bool eos_stop, bool cb_stop) {
    return n_commit > stop_emit_idx + 1 || (cb_stop && !eos_stop);
}

// Populate the MTP accepted tail (tokens + positions) for exactly `n_commit` committed rows
// (1 <= n_commit <= 1 + accepted). Pairs hidden row d (0 .. n_commit - 1) with the token
// emitted at row d (drafts[d] for d < accepted, else bonus) at position pos0 + d, so
// out_pos.back() + 1 == live_state->tokens.size() and out_toks.back() is the stop/next token.
inline void q4_mtp_fill_accepted_tail(const int* drafts, int accepted, int bonus,
                                      int pos0, int n_commit,
                                      std::vector<int>& out_toks,
                                      std::vector<int>& out_pos) {
    out_toks.clear();
    out_pos.clear();
    if (n_commit <= 0) return;
    const int limit = n_commit < (1 + accepted) ? n_commit : (1 + accepted);
    out_toks.reserve(static_cast<size_t>(limit));
    out_pos.reserve(static_cast<size_t>(limit));
    for (int d = 0; d < limit; ++d) {
        out_toks.push_back(d < accepted ? drafts[d] : bonus);
        out_pos.push_back(pos0 + d);
    }
}

// Existing DFlash rollback switch (XE_DFLASH_COMMIT_TO_STOP=0 restores full-span commit
// on DFlash loops; MTP loops have no rollback switch).
inline bool q4_dflash_commit_to_stop_from_env(const char* raw) {
    return !(raw && std::string_view(raw) == "0");
}

inline bool q4_dflash_commit_to_stop_enabled() {
    static const bool enabled = q4_dflash_commit_to_stop_from_env(std::getenv("XE_DFLASH_COMMIT_TO_STOP"));
    return enabled;
}

}  // namespace xe2
