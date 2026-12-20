// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host RAM expert-tier residency policy for glm5_next (host only: the CPU suite exercises the same
// decisions the engine makes, tests/test_glm5_warroom_cpu.cpp).
//
// Auto (default, XE_GLM5_INCLUSIVE_HOST=auto): uses inclusive mode only when the configured host RAM
// budget can hold all routed experts for the stage (VRAM union RAM stays 100% with zero NVMe spills
// and zero VRAM->RAM D2H demotions). On tighter RAM hosts (e.g. 60 GiB where VRAM + RAM == total),
// auto selects exclusive mode so VRAM experts are not duplicated in RAM and NVMe stays at zero reads.
// Explicit 1 forces inclusive; explicit 0 forces exclusive.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xe2 {

enum class Glm5HostTierMode {
    Auto = 0,
    Exclusive = 1,
    Inclusive = 2,
};

inline Glm5HostTierMode glm5_parse_inclusive_host_mode(const char* v) {
    if (v == nullptr || v[0] == '\0') return Glm5HostTierMode::Auto;
    const std::string s(v);
    if (s == "auto") return Glm5HostTierMode::Auto;
    if (s == "1") return Glm5HostTierMode::Inclusive;
    if (s == "0") return Glm5HostTierMode::Exclusive;
    throw std::runtime_error("Fail-closed: XE_GLM5_INCLUSIVE_HOST must be auto, 0 or 1 (got '" + s + "')");
}

inline bool glm5_resolve_inclusive_host(Glm5HostTierMode mode, uint64_t host_budget_slots,
                                        uint64_t total_stage_experts) {
    if (mode == Glm5HostTierMode::Inclusive) return true;
    if (mode == Glm5HostTierMode::Exclusive) return false;
    return total_stage_experts > 0 && host_budget_slots >= total_stage_experts;
}

inline int glm5_host_need_slots(bool inclusive, int total_stage_experts, int vram_slots) {
    if (inclusive) return std::max(0, total_stage_experts);
    return std::max(0, total_stage_experts - vram_slots);
}

struct Glm5HostTierPolicy {
    bool inclusive = false;

    explicit Glm5HostTierPolicy(bool inc = false) : inclusive(inc) {}

    // Inclusive promotion leaves the host slot mapped and occupied.
    bool erase_host_on_promote() const { return !inclusive; }

    // A VRAM eviction needs a D2H demotion only when the victim has no host copy yet.
    bool demote_on_evict(bool victim_has_host_copy) const { return !victim_has_host_copy; }
};

// Fail-closed 0/1 environment switches (empty/unset keeps the default).
inline int glm5_parse_binary_switch(const char* name, const char* v, int dflt) {
    if (v == nullptr || v[0] == '\0') return dflt;
    const std::string s(v);
    if (s == "0") return 0;
    if (s == "1") return 1;
    throw std::runtime_error(std::string("Fail-closed: ") + name + " must be 0 or 1 (got '" + s + "')");
}

// XE_GLM5_SWAP_V2: transactional exclusive VRAM<->host swap (default on; 0 = legacy rollback).
inline int glm5_parse_swap_v2(const char* v) {
    return glm5_parse_binary_switch("XE_GLM5_SWAP_V2", v, 1);
}

// XE_GLM5_COLD_PIPE: double-buffered pinned host cold-read staging (default on; 0 = legacy rollback).
inline int glm5_parse_cold_pipe(const char* v) {
    return glm5_parse_binary_switch("XE_GLM5_COLD_PIPE", v, 1);
}

// XE_GLM5_COLD_STREAM: stream grouped-prefill cold misses directly through the tail streaming bank
// once persistent VRAM is full (0 VRAM evictions, 0 host evictions, eliminating Belady cascade
// thrashing during wide prefills when VRAM_during_loan + RAM < total_stage_experts). Default on;
// 0 restores the legacy prepare_expert_batch() eviction path.
inline int glm5_parse_cold_stream(const char* v) {
    return glm5_parse_binary_switch("XE_GLM5_COLD_STREAM", v, 1);
}

struct Glm5ColdSplit {
    int fill_free_vram = 0;
    int tail_stream = 0;
};

// Decide how many cold misses in a grouped prefill wave should populate genuinely free persistent
// VRAM slots vs stream directly through the tail bank without evicting any resident VRAM/RAM slot.
inline Glm5ColdSplit glm5_grouped_cold_split(int cold_count, int free_vram_slots, bool cold_stream_enabled) {
    Glm5ColdSplit out;
    if (cold_count <= 0) return out;
    if (!cold_stream_enabled) {
        out.fill_free_vram = cold_count;
        return out;
    }
    const int avail = std::max(0, free_vram_slots);
    out.fill_free_vram = std::min(cold_count, avail);
    out.tail_stream = cold_count - out.fill_free_vram;
    return out;
}

// Host-tier capacity in slots. Exclusive mode keeps the reserve headroom allowed by --moe-host-gb
// (up to `loan_reserve_cap` extra slots) so scratch-loan demotions land in RAM without evicting a
// resident expert.
inline int glm5_host_cap_slots(bool inclusive, int total_stage_experts, int vram_slots,
                               uint64_t host_budget_slots, int loan_reserve_cap = 512) {
    const int base = glm5_host_need_slots(inclusive, total_stage_experts, vram_slots);
    int want = base;
    if (!inclusive && loan_reserve_cap > 0) {
        const uint64_t base_u = (uint64_t)std::max(0, base);
        const uint64_t headroom = host_budget_slots > base_u ? host_budget_slots - base_u : 0;
        want = base + (int)std::min<uint64_t>((uint64_t)loan_reserve_cap, headroom);
    }
    return (int)std::min<uint64_t>((uint64_t)std::max(0, want), host_budget_slots);
}

inline int glm5_loan_reserve_slots(bool inclusive, int total_stage_experts, int vram_slots,
                                   uint64_t host_budget_slots, int loan_reserve_cap = 512) {
    if (inclusive) return 0;
    const int base = glm5_host_need_slots(inclusive, total_stage_experts, vram_slots);
    return glm5_host_cap_slots(inclusive, total_stage_experts, vram_slots, host_budget_slots, loan_reserve_cap) - base;
}

// First-ever load of an expert key is compulsory; any later reload is a repeat cold read.
inline bool glm5_classify_cold_read(std::unordered_set<uint64_t>& ever_resident, uint64_t key) {
    return ever_resident.insert(key).second;
}

// Slots to rehydrate back into VRAM after a prefill loan is released: hottest eligible host slots.
template <class TickOf, class Eligible>
inline std::vector<int> glm5_hottest_slots(int cap, int limit, TickOf&& tick_of, Eligible&& eligible) {
    std::vector<int> out;
    if (limit <= 0) return out;
    std::vector<std::pair<uint64_t, int>> ranked;
    ranked.reserve((size_t)std::max(0, cap));
    for (int s = 0; s < cap; ++s) {
        if (!eligible(s)) continue;
        ranked.emplace_back(tick_of(s), s);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const int n = std::min(limit, (int)ranked.size());
    out.reserve((size_t)n);
    for (int i = 0; i < n; ++i) out.push_back(ranked[(size_t)i].second);
    return out;
}

// Free slots always win over any occupied victim: a genuinely free, non-busy slot is selected first
// across the entire capacity (never a 64-probe shortcut), then the LRU unprotected victim. Returns
// slot -1 when every slot is protected/busy so the caller fails closed instead of silently overwriting.
struct Glm5SlotPick {
    int slot = -1;
    bool evicts = false;
};

template <class BusyOf, class OccupiedOf, class TickOf>
inline Glm5SlotPick glm5_choose_slot(int cap, int cursor, BusyOf&& busy, OccupiedOf&& occupied, TickOf&& tick) {
    Glm5SlotPick out;
    if (cap <= 0) return out;
    for (int p = 0; p < cap; ++p) {
        const int s = (cursor + p) % cap;
        if (busy(s)) continue;
        if (!occupied(s)) {
            out.slot = s;
            out.evicts = false;
            return out;
        }
    }
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    int best = -1;
    for (int p = 0; p < cap; ++p) {
        const int s = (cursor + p) % cap;
        if (busy(s) || !occupied(s)) continue;
        const uint64_t t = tick(s);
        if (t < best_tick) {
            best_tick = t;
            best = s;
        }
    }
    if (best >= 0) {
        out.slot = best;
        out.evicts = true;
    }
    return out;
}

// Shared per-expert decayed LFU table for glm5_next. Indexed by expert_key(layer, e, E).
// Frequency survives VRAM<->host swaps and demotions so hot decode experts are never wiped to 0.
struct Glm5FreqTable {
    static constexpr uint64_t kDefaultDecay = 262144;
    static constexpr uint16_t kMaxFreq = 65000;

    std::vector<uint16_t> freq;
    uint64_t hits_since_decay = 0;
    uint64_t decay_interval = kDefaultDecay;

    void reset(size_t n, uint64_t decay = kDefaultDecay) {
        freq.assign(n, 0);
        hits_since_decay = 0;
        decay_interval = std::max<uint64_t>(1, decay);
    }

    uint16_t get(uint64_t key) const {
        return key < freq.size() ? freq[(size_t)key] : 0u;
    }

    uint16_t note_hit(uint64_t key) {
        if (key >= freq.size()) return 0u;
        uint16_t& f = freq[(size_t)key];
        if (f < kMaxFreq) ++f;
        if (++hits_since_decay >= decay_interval) {
            hits_since_decay = 0;
            for (uint16_t& v : freq) v >>= 1;
        }
        return freq[(size_t)key];
    }
};

// Free-slot-first LFU+LRU victim picker: genuinely free non-busy slots win across full capacity,
// otherwise the unprotected occupied slot with the lowest (freq, tick) pair is evicted.
template <class BusyOf, class OccupiedOf, class FreqOf, class TickOf>
inline Glm5SlotPick glm5_choose_slot_lfu(int cap, int cursor, BusyOf&& busy, OccupiedOf&& occupied,
                                         FreqOf&& freq_of, TickOf&& tick_of) {
    Glm5SlotPick out;
    if (cap <= 0) return out;
    for (int p = 0; p < cap; ++p) {
        const int s = (cursor + p) % cap;
        if (busy(s)) continue;
        if (!occupied(s)) {
            out.slot = s;
            out.evicts = false;
            return out;
        }
    }
    uint32_t best_freq = std::numeric_limits<uint32_t>::max();
    uint64_t best_tick = std::numeric_limits<uint64_t>::max();
    int best = -1;
    for (int p = 0; p < cap; ++p) {
        const int s = (cursor + p) % cap;
        if (busy(s) || !occupied(s)) continue;
        const uint32_t f = (uint32_t)freq_of(s);
        const uint64_t t = tick_of(s);
        if (f < best_freq || (f == best_freq && t < best_tick)) {
            best_freq = f;
            best_tick = t;
            best = s;
        }
    }
    if (best >= 0) {
        out.slot = best;
        out.evicts = true;
    }
    return out;
}

// Minimum frequency among unprotected occupied VRAM slots (returns 0 if any free slot exists, or
// UINT32_MAX if every slot is busy).
template <class BusyOf, class OccupiedOf, class FreqOf>
inline uint32_t glm5_min_vram_freq(int cap, BusyOf&& busy, OccupiedOf&& occupied, FreqOf&& freq_of) {
    uint32_t min_f = std::numeric_limits<uint32_t>::max();
    for (int s = 0; s < cap; ++s) {
        if (busy(s)) continue;
        if (!occupied(s)) return 0u;
        const uint32_t f = (uint32_t)freq_of(s);
        if (f < min_f) {
            min_f = f;
            if (min_f == 0u) return 0u;
        }
    }
    return min_f;
}

// LFU-gated decode promotion:
//  - Free VRAM slot: always fill.
//  - decode_promote_min <= 0: stream-only (never displace VRAM).
//  - decode_promote_min == 1: legacy aggressive promote on first touch.
//  - decode_promote_min >= 2: promote only when cand_freq >= decode_promote_min AND strictly beats
//    the coldest unprotected VRAM resident by at least (decode_promote_min - 1) hits.
inline bool glm5_should_promote_lfu(uint32_t cand_freq, uint32_t min_vram_freq, bool has_free_vram,
                                    int decode_promote_min) {
    if (has_free_vram) return true;
    if (decode_promote_min <= 0) return false;
    if (decode_promote_min == 1) return true;
    if (min_vram_freq == std::numeric_limits<uint32_t>::max()) return false;
    const uint32_t need = (uint32_t)decode_promote_min;
    const uint32_t margin = need - 1u;
    return cand_freq >= need && cand_freq >= min_vram_freq + margin;
}

// Adaptive indexer score tiling: wider tiles amortize key reads; very deep compressed histories
// use narrower row tiles to keep the score scratch hot. Never exceeds the fixed kIxTileRows (64).
inline int glm5_adaptive_indexer_rows(int M, int compressed_rows) {
    if (M <= 0) return 1;
    int tile = 64;
    if (compressed_rows > 32768) tile = 16;
    else if (compressed_rows > 8192) tile = 32;
    return std::max(1, std::min(M, tile));
}

} // namespace xe2
