// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1 decode / verify / draft expert residency: where a routed expert that is not in a persistent VRAM slot
// goes for one MoE wave. Index bookkeeping only (no device, no I/O); DeepseekV41Model::ensure_resident() turns the
// plan into copies. The data never changes with the plan, so the model output does not depend on it.
//
// A pool keeps three places for an expert: persistent VRAM slots (MoeHostTier `vram`), host RAM slots (`host`,
// exclusive with the persistent slots) and the checkpoint. On top of them a pool has probation slots: slab slots past
// the persistent ones that no index maps. A probation slot holds an expert for one epoch (one MoE wave group of one
// layer), and the next epoch reuses it.
//
// Why: before this, every miss took a persistent slot. That evicted a resident, which then moved to the host tier: one
// VRAM -> VRAM staging copy plus one VRAM -> RAM copy of a whole expert per miss, queued on the copy engine in front of
// the next layer's loads. And an expert read once from the checkpoint pushed a resident out of VRAM.
//   - A RAM-tier hit that streams into a probation slot costs the RAM -> VRAM copy alone and keeps its host copy.
//   - A checkpoint (cold) miss that streams is repacked into a probation slot. No resident is evicted and nothing is
//     staged. Its repacked bytes are then copied probation -> RAM when the host tier has a free slot or an entry that is
//     not hotter, so a repeat hit is a RAM-tier hit instead of a second checkpoint read. With only hotter entries in the
//     host tier the expert is dropped after the wave: one copy saved now, one more read if it comes back.
//
// XE_DSV41_DEC_PROMOTE (N) for RAM-tier hits, XE_DSV41_DEC_COLD_PROMOTE (N) for checkpoint misses:
//   1        the miss takes a persistent slot (the behaviour before probation slots)
//   2..16    default 2. The miss takes a persistent slot when one is free, or when the expert has N or more hits in
//            the decayed frequency table and a scanned resident has at least N - 1 fewer (N = 2: strictly fewer).
//            Otherwise it streams. A larger N swaps less: fewer demote copies, slower adoption of a newly hot expert.
//   0        the miss only ever takes a free persistent slot; it never displaces a resident.
// The frequency table counts hits of every expert, resident or not, so a cold expert that keeps coming back earns its
// slot like any other. With every probation slot of the epoch taken, a miss takes a persistent slot as with N = 1.
// Probation slots are reserved unless both variables are 1.
//
// Host-tier admission (a displaced resident, or a streamed cold expert): a free slot, else the coldest scanned entry
// when it is not hotter than the incoming expert. XE_DSV41_DEC_HOST_TIE=0 requires it to be strictly colder.
// XE_DSV41_DEC_PROMOTE=1 turns the admission off for displaced residents: they always replace the coldest entry.
// XE_DSV41_DEC_PROMOTE=1 with XE_DSV41_DEC_COLD_PROMOTE=1 is the planner before probation slots, wave for wave.
#include "qwen4_moe_tiers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kDsv41DecPromoteDefault = 4;
inline constexpr int kDsv41DecColdPromoteDefault = 6;
inline constexpr int kDsv41DecPromoteMax = 16;
inline constexpr int kDsv41DecLookaheadDefault = 4;
inline constexpr int kDsv41DecLookaheadMax = 8;
// Probation slots of a pool sized from free VRAM. A wave streams at most rows * top_k experts in decode/verify,
// or up to kDsv41DecProbSlots misses per wave in zero-Belady prefill tail-streaming.
inline constexpr int kDsv41DecProbSlots = 32;

// Decimal digits giving a whole number in [lo, hi] (0 <= lo), or `def` when the variable is unset or empty. Fails
// closed on anything else, including a sign or surrounding blanks.
inline int dsv41_parse_env_int(const char* name, const char* value, int def, int lo, int hi) {
    if (!value || !*value) return def;
    char* end = nullptr;
    const bool digits = value[0] >= '0' && value[0] <= '9';
    const long v = digits ? std::strtol(value, &end, 10) : 0;
    if (!digits || *end != '\0' || v < lo || v > hi)
        throw std::runtime_error(std::string("Fail-closed: ") + name + " must be a whole number in [" + std::to_string(lo) +
                                 ", " + std::to_string(hi) + "] (got '" + value + "')");
    return (int)v;
}

inline int dsv41_parse_dec_promote(const char* value) {
    return dsv41_parse_env_int("XE_DSV41_DEC_PROMOTE", value, kDsv41DecPromoteDefault, 0, kDsv41DecPromoteMax);
}
inline int dsv41_parse_dec_cold_promote(const char* value) {
    return dsv41_parse_env_int("XE_DSV41_DEC_COLD_PROMOTE", value, kDsv41DecColdPromoteDefault, 0, kDsv41DecPromoteMax);
}
inline int dsv41_parse_dec_lookahead_max(const char* value) {
    return dsv41_parse_env_int("XE_DSV41_DEC_LOOKAHEAD_MAX", value, kDsv41DecLookaheadDefault, 1,
                               kDsv41DecLookaheadMax);
}
inline bool dsv41_parse_prefill_stream(const char* value) {
    return dsv41_parse_env_int("XE_DSV41_PREFILL_STREAM", value, 1, 0, 1) != 0;
}

// Probation slots for a pool of `pool_slots` slab slots that offloads to a host tier.
//   carve:  the pool was sized from free VRAM; the probation slots come out of pool_slots (at most one eighth).
//   !carve: the slot count was forced; the probation slots are added on top (half the pool, at least one).
inline int dsv41_probation_slots(int pool_slots, bool carve, int promote_min, int cold_promote_min) {
    if ((promote_min == 1 && cold_promote_min == 1) || pool_slots < 2) return 0;
    if (carve) return std::min(kDsv41DecProbSlots, pool_slots / 8);
    return std::clamp(pool_slots / 2, 1, kDsv41DecProbSlots);
}

// Slab slots [first, first + size) handed out once per epoch, in order.
// Safe reuse across epochs rests on two facts of the caller: the compute list has finished every kernel of the
// previous epoch before this one plans (router wait), and the copy engine runs its copies in order.
class Dsv41ProbationSlots {
public:
    void configure(int first_slot, int n_slots) {
        if (first_slot < 0 || n_slots < 0) throw std::invalid_argument("Dsv41ProbationSlots: negative range");
        first_ = first_slot;
        n_ = n_slots;
        reset();
    }
    void reset() {
        used_ = 0;
        epoch_ = 0;
        bank_used_[0] = bank_used_[1] = 0;
        bank_epoch_[0] = bank_epoch_[1] = 0;
    }
    int first() const { return first_; }
    int size() const { return n_; }
    int used(uint64_t epoch) const { return epoch == epoch_ ? used_ : 0; }
    // Next free probation slot of `epoch`, or -1 when the epoch already holds every one.
    int take(uint64_t epoch) {
        if (epoch != epoch_) { epoch_ = epoch; used_ = 0; }
        if (used_ >= n_) return -1;
        return first_ + used_++;
    }
    // Ping-pong banked allocation: bank 0 owns [first, first + bank_size), bank 1 owns
    // [first + bank_size, first + 2 * bank_size). Disjoint across adjacent waves.
    int take_bank(int bank, int bank_size, uint64_t epoch) {
        if (bank < 0 || bank > 1 || bank_size <= 0 || 2 * bank_size > n_) return -1;
        if (epoch != bank_epoch_[bank]) {
            bank_epoch_[bank] = epoch;
            bank_used_[bank] = 0;
        }
        if (bank_used_[bank] >= bank_size) return -1;
        return first_ + bank * bank_size + bank_used_[bank]++;
    }

private:
    int first_ = 0, n_ = 0, used_ = 0;
    uint64_t epoch_ = 0;
    int bank_used_[2] = {0, 0};
    uint64_t bank_epoch_[2] = {0, 0};
};

struct Dsv41DecodePolicy {
    int promote_min = kDsv41DecPromoteDefault;           // XE_DSV41_DEC_PROMOTE (RAM-tier hits)
    int cold_promote_min = kDsv41DecColdPromoteDefault;  // XE_DSV41_DEC_COLD_PROMOTE (checkpoint misses)
    bool host_tie = false;                               // XE_DSV41_DEC_HOST_TIE: an equally cold host entry is replaced
    int scan = 256;                                      // LRU window of the persistent-slot victim scan (host tier: 2 * scan)
    uint64_t decay = 262144;                             // MoeHostTier::note_hit decay interval (8x longer Zipf memory)
};

struct Dsv41MissPlan {
    //   ColdPromote   checkpoint read, repacked into a persistent slot
    //   ColdStream    checkpoint read, repacked into a probation slot
    //   HostPromote   RAM-tier hit copied into a persistent slot (its host slot is released)
    //   HostStream    RAM-tier hit copied into a probation slot (it keeps its host slot)
    enum class Src : uint8_t { ColdPromote, ColdStream, HostPromote, HostStream };
    Src src = Src::ColdPromote;
    int slot = -1;          // slab slot the wave reads the expert from: persistent, or probation (the Stream kinds)
    int host_src = -1;      // host slot that holds the expert's bytes (HostPromote, HostStream)
    int evicted_key = -1;   // resident displaced from `slot` (-1: the slot was free, or a probation slot)
    int demote_to = -1;     // host slot the displaced resident's bytes move to, read before `slot` is rewritten (-1: no copy)
    int save_to = -1;       // ColdStream: host slot the repacked expert is copied to, after the repack (-1: no copy)
    bool cold() const { return src == Src::ColdPromote || src == Src::ColdStream; }
};

struct Dsv41DecodeCounters {
    uint64_t stream = 0;        // RAM-tier hits streamed into a probation slot
    uint64_t promote = 0;       // RAM-tier hits that took a persistent slot
    uint64_t cold = 0;          // checkpoint reads, both kinds
    uint64_t cold_stream = 0;   // checkpoint reads repacked into a probation slot
    uint64_t cold_saved = 0;    // of those, copied to the host tier afterwards
    uint64_t demote = 0;        // displaced residents copied to the host tier
    uint64_t demote_skip = 0;   // displaced residents dropped: no host tier, or it holds only hotter experts
    uint64_t prob_full = 0;     // misses that found every probation slot of the epoch taken
};

// Per-pool decode residency state.
struct Dsv41DecodeResidency {
    Dsv41DecodePolicy pol;
    Dsv41ProbationSlots prob;
    Dsv41DecodeCounters n;
    // One entry per key, all 1. As the frequency table of MoeHostTier::take_victim_lfu with max_victim_freq 0 it makes
    // the scan return a free slot or nothing.
    std::vector<uint16_t> never_evict;

    void configure(int n_keys, int first_prob_slot, int n_prob_slots, const Dsv41DecodePolicy& policy) {
        pol = policy;
        prob.configure(first_prob_slot, n_prob_slots);
        never_evict.assign((size_t)n_keys, 1u);
        n = Dsv41DecodeCounters{};
    }
};

// Plans one decode / verify / draft wave: keys[0..n) are the wave's experts that are not in a persistent slot, in wave
// order. Updates both indexes and fills out[i] for keys[i]. Throws when every persistent slot is pinned by this epoch
// (the caller resets its caches, as for any failed load).
//   - Every pending host hit is pinned before any slot is taken, so an earlier miss of the wave cannot evict it.
//   - Persistent slots taken here are pinned for `epoch`; a probation slot is unique within `epoch`.
//   - A streamed RAM-tier hit keeps its host slot (touched, pinned for the epoch) and takes no persistent slot.
//   - A streamed cold expert is mapped to save_to in the host tier (pinned for the epoch) or to nothing.
//   - A host slot written by this wave (demote_to, save_to) is never one a copy of this wave reads (host_src).
// count_hits: whether this wave may count its hits in the durable frequency table (decode calls). Verify and DSpark
// draft waves pass false: their rows are speculative until the verify commits, and the caller commits durable
// note_hit() increments through Dsv41RouteJournal for accepted rows only.
inline void dsv41_plan_decode_misses(MoeHostTier& vram, MoeHostTier* host, Dsv41DecodeResidency& st, const int* keys,
                                     size_t n, uint64_t epoch, std::vector<Dsv41MissPlan>& out,
                                     bool count_hits = true) {
    const Dsv41DecodePolicy& pol = st.pol;
    out.assign(n, Dsv41MissPlan{});
    if (host) {
        for (size_t i = 0; i < n; ++i) {
            const int hs = host->lookup(keys[i]);
            if (hs >= 0) {
                host->pin(hs, epoch);
                out[i].host_src = hs;
            }
        }
    }
    // Host slot for an expert with `f` hits: a free one, else the coldest scanned entry when it is not hotter (or, with
    // host_tie off, strictly colder). -1: the host tier keeps what it has.
    auto host_admit = [&](uint32_t f) {
        if (!host) return -1;
        if (pol.host_tie) return host->take_victim_lfu(epoch, 2 * pol.scan, nullptr, &vram.freq_table(), (uint16_t)f);
        if (f == 0) return host->take_victim_lfu(epoch, 1, nullptr, &st.never_evict, 0u);   // free slots only
        return host->take_victim_lfu(epoch, 2 * pol.scan, nullptr, &vram.freq_table(), (uint16_t)(f - 1u));
    };
    for (size_t i = 0; i < n; ++i) {
        const int key = keys[i];
        Dsv41MissPlan& p = out[i];
        const int hs = p.host_src;
        const int pmin = hs >= 0 ? pol.promote_min : pol.cold_promote_min;
        int vs = -1, ev = -1;
        if (pmin != 1) {
            const uint32_t f = std::min<uint32_t>(65000u, (uint32_t)vram.hit_freq(key) + (count_hits ? 1u : 0u));
            if (pmin >= 2 && f >= (uint32_t)pmin)
                vs = vram.take_victim_lfu(epoch, pol.scan, &ev, nullptr, (uint16_t)(f - (uint32_t)(pmin - 1)));
            else
                vs = vram.take_victim_lfu(epoch, 1, &ev, &st.never_evict, 0u);
            if (vs < 0) {
                const int ps = st.prob.take(epoch);
                if (ps >= 0) {
                    if (count_hits) vram.note_hit(key, pol.decay);
                    p.slot = ps;
                    if (hs >= 0) {
                        host->touch(hs);
                        p.src = Dsv41MissPlan::Src::HostStream;
                        ++st.n.stream;
                    } else {
                        p.src = Dsv41MissPlan::Src::ColdStream;
                        ++st.n.cold;
                        ++st.n.cold_stream;
                        // Reject-proof speculative admission: on verify/draft passes (count_hits == false), an expert
                        // with zero prior accepted hits may fill only a genuinely free host slot and never evict a
                        // mapped RAM resident (nor spend D2H bandwidth on a potentially rejected draft row).
                        const int hd = (!count_hits && f == 0)
                            ? (host ? host->take_free_unpinned(epoch) : -1)
                            : host_admit(f);
                        if (hd >= 0) {
                            host->assign(hd, key);
                            host->pin(hd, epoch);
                            p.save_to = hd;
                            ++st.n.cold_saved;
                        }
                    }
                    continue;
                }
                ++st.n.prob_full;
            }
        }
        if (vs < 0) vs = vram.take_victim_lfu(epoch, pol.scan, &ev);
        if (vs < 0) throw std::runtime_error("Fail-closed: every VRAM expert slot is pinned by this wave");
        vram.assign(vs, key);
        vram.pin(vs, epoch);
        if (count_hits) vram.note_hit(key, pol.decay);
        p.slot = vs;
        p.evicted_key = ev;
        if (hs >= 0) {
            host->evict_key(key);   // the freed host slot stays pinned for this epoch: the promote still reads it
            p.src = Dsv41MissPlan::Src::HostPromote;
            ++st.n.promote;
        } else {
            p.src = Dsv41MissPlan::Src::ColdPromote;
            ++st.n.cold;
        }
        if (ev < 0) continue;
        if (host && host->lookup(ev) >= 0) continue;   // the host tier already holds the displaced resident
        int hd = -1;
        if (host && pol.promote_min == 1) hd = host->take_victim_lfu(epoch, 2 * pol.scan, nullptr, &vram.freq_table(), 65535u);
        else hd = host_admit(vram.hit_freq(ev));
        if (hd >= 0) {
            host->assign(hd, ev);
            host->pin(hd, epoch);
            p.demote_to = hd;
            ++st.n.demote;
        } else {
            ++st.n.demote_skip;
        }
    }
}

// Route journal of one verify call: MoE records every routed expert's key with the bitmask of query rows that route
// to it. Durable LFU hits (MoeHostTier::note_hit) are committed only for entries touched by an accepted row, so a
// rejected draft row never inflates persistent VRAM/RAM frequency tables or promotes itself.
struct Dsv41RouteHit {
    int pool = 0;
    int key = 0;
    uint32_t rows = 0;   // bit i set: verify row i routes to this expert
    int layer = -1;      // optional backbone layer id (decode lookahead history)
    int expert = -1;     // optional routed expert id inside that layer
};

class Dsv41RouteJournal {
public:
    void begin() { hits_.clear(); }
    void record(int pool, int key, uint32_t rows) {
        if (!rows) return;
        for (auto& h : hits_)
            if (h.pool == pool && h.key == key) { h.rows |= rows; return; }
        hits_.push_back({pool, key, rows, -1, -1});
    }
    // Same durable LFU accounting, plus the layer/expert identity kept for selective decode lookahead history.
    void record_layer(int layer, int expert, int pool, int key, uint32_t rows) {
        if (!rows) return;
        for (auto& h : hits_) {
            if (h.pool == pool && h.key == key) {
                h.rows |= rows;
                if (h.layer < 0) { h.layer = layer; h.expert = expert; }
                return;
            }
        }
        hits_.push_back({pool, key, rows, layer, expert});
    }
    // Calls note(pool, key) once for every recorded expert with at least one accepted row; clears the journal and
    // returns the number of experts committed.
    template <class Note>
    size_t commit(uint32_t accepted_rows, Note&& note) {
        size_t n = 0;
        for (const auto& h : hits_)
            if (h.rows & accepted_rows) { note(h.pool, h.key); ++n; }
        hits_.clear();
        return n;
    }
    size_t size() const { return hits_.size(); }
    bool empty() const { return hits_.empty(); }
    const std::vector<Dsv41RouteHit>& hits() const { return hits_; }
    void clear() { hits_.clear(); }

private:
    std::vector<Dsv41RouteHit> hits_;
};

// Decode-loop accounting from the three calls a pipeline sees: a decode or verify call, the rollback after a verify,
// and the next call. No device work.
class Dsv41DecodeSteps {
public:
    // One decode (rows == 1) or verify (rows == 1 + drafted tokens) call starting at start_pos.
    void begin_step(int start_pos, int rows) {
        settle();
        ++steps_;
        drafted_ += (uint64_t)std::max(0, rows - 1);
        pend_pos_ = start_pos;
        pend_rows_ = rows;
    }
    // rollback(keep_pos) after the pending verify: rows [start_pos, keep_pos) stay.
    void commit(int keep_pos) {
        if (pend_rows_ == 0) return;
        const int kept = std::clamp(keep_pos - pend_pos_, 0, pend_rows_);
        emitted_ += (uint64_t)kept;
        accepted_ += (uint64_t)std::max(0, kept - 1);
        pend_rows_ = 0;
    }
    // A pending step that saw no rollback kept every row.
    void settle() {
        if (pend_rows_ == 0) return;
        emitted_ += (uint64_t)pend_rows_;
        accepted_ += (uint64_t)(pend_rows_ - 1);
        pend_rows_ = 0;
    }
    void reset() { *this = Dsv41DecodeSteps{}; }
    uint64_t steps() const { return steps_; }
    uint64_t emitted() const { return emitted_; }     // tokens kept by settled steps
    uint64_t drafted() const { return drafted_; }
    uint64_t accepted() const { return accepted_; }   // drafted tokens kept by settled steps
    double avg_k() const { return steps_ ? (double)drafted_ / (double)steps_ : 0.0; }
    double acc_rate() const {
        const uint64_t settled = drafted_ - (uint64_t)std::max(0, pend_rows_ - 1);
        return settled ? (double)accepted_ / (double)settled : 0.0;
    }

private:
    uint64_t steps_ = 0, emitted_ = 0, drafted_ = 0, accepted_ = 0;
    int pend_pos_ = 0, pend_rows_ = 0;
};

// Decode-loop counters of one pipeline stage since construction: decode and verify stage calls, plus the expert
// residency of every non-prefill MoE call (decode, verify, DSpark draft). Counted on the host with no added device
// sync, so the async router wait and the copy-engine overlap stay as they are (unlike XE_DSV41_PROF=1).
struct DsDecodeStageStats {
    uint64_t calls = 0, rows = 0;             // decode + verify stage calls and their rows
    uint64_t l1_hits = 0;                     // experts found in a persistent VRAM slot
    uint64_t l2_stream = 0, l2_prom = 0;      // RAM-tier hits: streamed into a probation slot / given a persistent slot
    uint64_t nvme_cold = 0;                   // checkpoint reads (nvme_prom = nvme_cold - nvme_stream took a persistent slot)
    uint64_t nvme_stream = 0;                 // of those, repacked into a probation slot
    uint64_t nvme_to_ram = 0;                 // of the streamed ones, copied probation -> RAM afterwards
    uint64_t demotes = 0, demote_skips = 0;   // displaced residents copied to RAM / dropped
    uint64_t prob_full = 0;                   // misses that found no free probation slot
    // Host-only decode/verify telemetry (no sync, no extra GPU work): distinct routed experts, pre-lookup tier counts,
    // exposed cold I/O time, victim D2H copies, EP rank arrival skew and selective lookahead accounting.
    uint64_t distinct_e = 0;
    uint64_t tier_vram = 0, tier_ram = 0, tier_nvme = 0;
    uint64_t demote_d2h_count = 0;
    double cold_io_ms = 0;
    double ep_skew_ms = 0;
    uint64_t look_issued = 0, look_hits = 0, look_wasted_bytes = 0, look_paused = 0;
    double resid_ms = 0;                      // host time inside ensure_resident (planning, NVMe waits, queueing)
    double call_ms = 0;                       // host time of the stage calls

    DsDecodeStageStats& operator+=(const DsDecodeStageStats& o) {
        calls += o.calls; rows += o.rows; l1_hits += o.l1_hits; l2_stream += o.l2_stream; l2_prom += o.l2_prom;
        nvme_cold += o.nvme_cold; nvme_stream += o.nvme_stream; nvme_to_ram += o.nvme_to_ram;
        demotes += o.demotes; demote_skips += o.demote_skips; prob_full += o.prob_full;
        distinct_e += o.distinct_e; tier_vram += o.tier_vram; tier_ram += o.tier_ram; tier_nvme += o.tier_nvme;
        demote_d2h_count += o.demote_d2h_count; cold_io_ms += o.cold_io_ms; ep_skew_ms += o.ep_skew_ms;
        look_issued += o.look_issued; look_hits += o.look_hits; look_wasted_bytes += o.look_wasted_bytes;
        look_paused += o.look_paused;
        resid_ms += o.resid_ms; call_ms += o.call_ms;
        return *this;
    }
    // Counters gained since `base` (an earlier copy of the same stage's counters).
    DsDecodeStageStats since(const DsDecodeStageStats& base) const {
        DsDecodeStageStats d = *this;
        d.calls -= base.calls; d.rows -= base.rows; d.l1_hits -= base.l1_hits; d.l2_stream -= base.l2_stream;
        d.l2_prom -= base.l2_prom; d.nvme_cold -= base.nvme_cold; d.nvme_stream -= base.nvme_stream;
        d.nvme_to_ram -= base.nvme_to_ram; d.demotes -= base.demotes;
        d.demote_skips -= base.demote_skips; d.prob_full -= base.prob_full;
        d.distinct_e -= base.distinct_e; d.tier_vram -= base.tier_vram; d.tier_ram -= base.tier_ram;
        d.tier_nvme -= base.tier_nvme; d.demote_d2h_count -= base.demote_d2h_count;
        d.cold_io_ms -= base.cold_io_ms; d.ep_skew_ms -= base.ep_skew_ms;
        d.look_issued -= base.look_issued; d.look_hits -= base.look_hits;
        d.look_wasted_bytes -= base.look_wasted_bytes; d.look_paused -= base.look_paused;
        d.resid_ms -= base.resid_ms; d.call_ms -= base.call_ms;
        return d;
    }
};

// "l1_hits=.. l2_stream=.. l2_prom=.. nvme_cold=.. nvme_stream=.. nvme_prom=.. nvme_to_ram=.. demotes=.. demote_skips=..
//  prob_full=.. distinct_e=.. vram=.. ram=.. nvme=.. cold_io_ms=.. demote_d2h_count=.. resid_ms=.."
inline std::string dsv41_format_stage_stats(const DsDecodeStageStats& d, bool include_ep = false) {
    char b[640];
    std::snprintf(b, sizeof(b), "l1_hits=%llu l2_stream=%llu l2_prom=%llu nvme_cold=%llu nvme_stream=%llu nvme_prom=%llu "
                  "nvme_to_ram=%llu demotes=%llu demote_skips=%llu prob_full=%llu distinct_e=%llu vram=%llu ram=%llu "
                  "nvme=%llu cold_io_ms=%.2f demote_d2h_count=%llu resid_ms=%.1f",
                  (unsigned long long)d.l1_hits, (unsigned long long)d.l2_stream, (unsigned long long)d.l2_prom,
                  (unsigned long long)d.nvme_cold, (unsigned long long)d.nvme_stream,
                  (unsigned long long)(d.nvme_cold - d.nvme_stream), (unsigned long long)d.nvme_to_ram,
                  (unsigned long long)d.demotes, (unsigned long long)d.demote_skips, (unsigned long long)d.prob_full,
                  (unsigned long long)d.distinct_e, (unsigned long long)d.tier_vram, (unsigned long long)d.tier_ram,
                  (unsigned long long)d.tier_nvme, d.cold_io_ms, (unsigned long long)d.demote_d2h_count, d.resid_ms);
    std::string s = b;
    if (include_ep) {
        char eb[64];
        std::snprintf(eb, sizeof(eb), " ep_skew_ms=%.2f", d.ep_skew_ms);
        s += eb;
    }
    return s;
}

// The XE_DSV41_DEC_STATS=1 line body: the decode loop of one generation, the residency of every stage summed, then
// each stage. step_ms is the wall time of the counted decode / verify calls (drafting and sampling are outside it).
inline std::string dsv41_format_dec_stats(const Dsv41DecodeSteps& steps, double step_ms,
                                          const std::vector<DsDecodeStageStats>& stages, bool include_ep = false) {
    DsDecodeStageStats sum;
    for (const auto& d : stages) sum += d;
    char b[256];
    const double n = steps.steps() ? (double)steps.steps() : 1.0;
    std::snprintf(b, sizeof(b), "steps=%llu emitted_tok=%llu avg_k=%.2f acc_rate=%.3f tok_per_step=%.2f step_ms=%.2f | ",
                  (unsigned long long)steps.steps(), (unsigned long long)steps.emitted(), steps.avg_k(), steps.acc_rate(),
                  (double)steps.emitted() / n, step_ms / n);
    std::string s = b + dsv41_format_stage_stats(sum, include_ep);
    const double useful_pct = sum.look_issued ? 100.0 * (double)sum.look_hits / (double)sum.look_issued : 0.0;
    char lb[192];
    std::snprintf(lb, sizeof(lb), " | look_issued=%llu look_hits=%llu look_useful_pct=%.1f look_wasted_mb=%.1f look_paused=%llu",
                  (unsigned long long)sum.look_issued, (unsigned long long)sum.look_hits, useful_pct,
                  (double)sum.look_wasted_bytes / 1048576.0, (unsigned long long)sum.look_paused);
    s += lb;
    for (size_t k = 0; stages.size() > 1 && k < stages.size(); ++k)
        s += " | st" + std::to_string(k) + ": " + dsv41_format_stage_stats(stages[k], include_ep);
    return s;
}

} // namespace xe2
