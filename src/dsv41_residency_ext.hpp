// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1 expert residency helpers for decode on offloading rigs (index and I/O planning only; no device).
// DeepseekV41Model turns them into reads and copies. None of them changes which experts a token routes to or the bytes
// an expert holds, so the model output does not depend on them (ndiff = 0).
//
//   Decode cold-read striping (XE_DSV41_DEC_STRIPE_KB, default auto). A decode wave reads 1..12 checkpoint experts
//   (about 10.6 MiB each on the 1214 2.5 bpw checkpoint). With the fixed 2 MiB stripe one expert is 6 reads, so a
//   wave of one expert never fills the I/O pool. auto: the stripe that splits the wave into about one read per I/O
//   thread, rounded up to 256 KiB and clamped to [512 KiB, 2 MiB]. 0: the fixed 2 MiB stripe. N: N KiB (a multiple
//   of 4, 64..65536).
//   XE_DSPARK_PIN_VRAM (0|1, default 0). 1: the DSpark MTP experts get their own expert pool, sized to hold all of
//   them before the backbone pools share the rest (when the budget allows; else the normal proportional packing).
//   XE_DSV41_LOAN_REHYDRATE (0|1, default 1). The prefill expert loan evicts up to 85% of the slab. When it ends, the
//   hottest RAM-tier experts are copied back into the free persistent VRAM slots (RAM -> VRAM over the copy engine, no
//   checkpoint read), so decode does not refill those slots from NVMe one miss at a time.
#include "moe_link_policy.hpp"
#include "qwen4_moe_tiers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// Prefill expert admission: warm decode residents (true frequency > 0) may demote into free or cold host slots;
// cold prefill victims (freq == 0) may ONLY populate genuinely free (empty) host slots so the RAM tier warms up
// on the first prefill instead of staying empty, and are dropped (0 D2H, 0 evictions) once the host tier is full.
inline constexpr bool dsv41_prefill_demote_allowed(uint16_t ev_freq, bool host_has_free = false) noexcept {
    return ev_freq > 0u || host_has_free;
}


inline constexpr size_t kDsDecStripeMin = 512u << 10;
inline constexpr size_t kDsDecStripeMax = 2u << 20;
inline constexpr size_t kDsDecStripeStep = 256u << 10;

// XE_DSV41_DEC_STRIPE_KB: returns 0 for auto, else the stripe in bytes. Fails closed on anything else.
inline size_t ds_parse_dec_stripe(const char* value) {
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "auto") == 0) return 0;
    if (std::strcmp(value, "0") == 0) return MoeReadPolicy::default_stripe;
    char* end = nullptr;
    const bool digits = value[0] >= '0' && value[0] <= '9';
    const long v = digits ? std::strtol(value, &end, 10) : 0;
    if (!digits || *end != '\0' || v < 64 || v > 65536 || (v % 4) != 0)
        throw std::runtime_error(std::string("Fail-closed: XE_DSV41_DEC_STRIPE_KB must be auto, 0, or a multiple of 4 in "
                                             "[64, 65536] (got '") + value + "')");
    return (size_t)v << 10;
}

// Stripe of one decode cold-read chunk: `fixed` (from ds_parse_dec_stripe) when non-zero, else about one read per
// I/O thread over the chunk's bytes. Always a multiple of kMoeIoAlign (O_DIRECT).
inline size_t ds_decode_cold_stripe(size_t chunk_bytes, int io_threads, size_t fixed) {
    if (fixed != 0) return fixed;
    const size_t t = (size_t)std::max(1, io_threads);
    size_t s = (chunk_bytes + t - 1) / t;
    s = (s + kDsDecStripeStep - 1) / kDsDecStripeStep * kDsDecStripeStep;
    return std::clamp(s, kDsDecStripeMin, kDsDecStripeMax);
}

// Reads of one contiguous expert extent [file_off, file_off + ext_bytes) in `stripe` pieces (the decode / prefill
// cold path of DeepseekV41Model::ensure_resident). fd_dir >= 0: O_DIRECT reads of the 4 KiB aligned superset.
//   zero_bounce: the reads land in host_aligned (the extent then starts at host_aligned + (file_off % 4096)).
//   else:        each read goes through the worker's aligned bounce buffer and its bytes are copied to dst + offset.
// fd_dir < 0: one buffered read straight into dst. dst is where the extent's first byte goes.
inline void ds_stripe_extent_jobs(int fd_dir, int fd_buf, uint64_t file_off, size_t ext_bytes, size_t stripe,
                                  bool zero_bounce, uint8_t* host_aligned, uint8_t* dst,
                                  std::vector<MoePreadPool::Job>& jobs) {
    if (ext_bytes == 0) return;
    if (fd_dir < 0) {
        MoePreadPool::Job j;
        j.fd = fd_buf;
        j.off = file_off;
        j.len = ext_bytes;
        j.dst = dst;
        j.need = ext_bytes;
        jobs.push_back(j);
        return;
    }
    if (stripe == 0 || (stripe % kMoeIoAlign) != 0) throw std::invalid_argument("ds_stripe_extent_jobs: stripe must be a positive multiple of 4 KiB");
    const uint64_t a = file_off & ~(uint64_t)(kMoeIoAlign - 1);
    const size_t skew = (size_t)(file_off - a);
    const size_t tot_len = moe_align_up(skew + ext_bytes);
    for (size_t soff = 0; soff < tot_len; soff += stripe) {
        const size_t slen = std::min(stripe, tot_len - soff);
        const size_t s_skew = (soff == 0) ? skew : 0;
        const size_t log_start = (soff > skew) ? (soff - skew) : 0;
        if (log_start >= ext_bytes) break;
        const size_t sneed = std::min(slen - s_skew, ext_bytes - log_start);
        if (sneed == 0) continue;
        MoePreadPool::Job j;
        j.fd = fd_dir;
        j.fd_buf = fd_buf;
        j.direct = true;
        j.off = a + soff;
        j.skew = s_skew;
        j.len = slen;
        if (zero_bounce) {
            j.dst = host_aligned + soff;
            j.copy_to = nullptr;
        } else {
            j.dst = nullptr;
            j.copy_to = dst + log_start - s_skew;
        }
        j.need = sneed;
        jobs.push_back(j);
    }
}

// XE_DSPARK_PIN_VRAM / XE_DSV41_LOAN_REHYDRATE: 0 or 1; unset or empty keeps the default.
inline bool ds_parse_switch(const char* name, const char* value, bool dflt) {
    if (value == nullptr || value[0] == '\0') return dflt;
    if (std::strcmp(value, "1") == 0) return true;
    if (std::strcmp(value, "0") == 0) return false;
    throw std::runtime_error(std::string("Fail-closed: ") + name + " must be 0 or 1 (got '" + value + "')");
}

// War-Room Track B switches (cold_uring defaults to 1 on Linux with automatic pread fallback when unsupported;
// dec_lookahead stays opt-in default 0; both fail closed on anything other than 0|1 or empty).
inline bool dsv41_parse_cold_uring(const char* value) {
    return ds_parse_switch("XE_DSV41_COLD_URING", value, true);
}
inline bool dsv41_parse_dec_lookahead(const char* value) {
    return ds_parse_switch("XE_DSV41_DEC_LOOKAHEAD", value, false);
}

// Expert slots per pool when pools with pinned[i] set must stay fully resident: they get every expert first when the
// capacity holds them plus one slot of every other pool; `pack` (ds_pack_expert_slots) shares the rest among the
// others. Otherwise `pack` over all pools, as without pinning. pinned_fit (optional) reports which case ran.
template <class Demand, class Pack>
std::vector<int> ds_pack_expert_slots_pinned(const std::vector<Demand>& pools, const std::vector<bool>& pinned,
                                             uint64_t cap_bytes, Pack&& pack, bool* pinned_fit = nullptr) {
    if (pinned_fit) *pinned_fit = false;
    if (pinned.size() != pools.size()) throw std::invalid_argument("ds_pack_expert_slots_pinned: pinned size mismatch");
    uint64_t pin_need = 0, others_min = 0;
    bool any_pin = false, any_other = false;
    for (size_t i = 0; i < pools.size(); ++i) {
        if (pinned[i]) {
            pin_need += pools[i].slot_bytes * (uint64_t)pools[i].total_experts;
            any_pin = true;
        } else {
            others_min += pools[i].slot_bytes;
            any_other = true;
        }
    }
    if (!any_pin || pin_need + others_min > cap_bytes) return pack(pools, cap_bytes);
    std::vector<int> slots(pools.size(), 0);
    if (any_other) {
        std::vector<Demand> rest;
        std::vector<size_t> idx;
        for (size_t i = 0; i < pools.size(); ++i)
            if (!pinned[i]) { rest.push_back(pools[i]); idx.push_back(i); }
        const std::vector<int> r = pack(rest, cap_bytes - pin_need);
        for (size_t j = 0; j < idx.size(); ++j) slots[idx[j]] = r[j];
    }
    for (size_t i = 0; i < pools.size(); ++i) if (pinned[i]) slots[i] = pools[i].total_experts;
    if (pinned_fit) *pinned_fit = true;
    return slots;
}

// One RAM -> VRAM copy of a loan rehydration: the expert `key` moves from host slot `hs` to persistent slot `vs`.
struct DsRehydrateItem { int key = -1; int vs = -1; int hs = -1; };

// Plans the rehydration after a prefill loan: the hottest RAM-tier experts (by the pool's decayed frequency table,
// at least min_freq hits; ties keep the lower key) move into the free persistent slots, at most max_n. Updates both
// indexes like a decode HostPromote (VRAM and RAM stay exclusive): the VRAM slot is mapped and pinned for `epoch`,
// the host slot is released but stays pinned for `epoch`, so nothing rewrites it before the copy has read it.
inline std::vector<DsRehydrateItem> ds_plan_loan_rehydrate(MoeHostTier& vram, MoeHostTier& host, uint64_t epoch,
                                                           int max_n, uint16_t min_freq = 1) {
    std::vector<DsRehydrateItem> out;
    const int n_free = vram.free_count();
    const int want = std::min(max_n, n_free);
    if (want <= 0) return out;
    const auto& f = vram.freq_table();
    std::vector<int> cand;
    for (int s = 0; s < host.slots(); ++s) {
        const int k = host.key_of(s);
        if (k < 0 || k >= (int)f.size() || vram.lookup(k) >= 0) continue;
        if (f[(size_t)k] < min_freq) continue;
        cand.push_back(k);
    }
    const size_t take = std::min(cand.size(), (size_t)want);
    std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t)take, cand.end(), [&](int a, int b) {
        return f[(size_t)a] != f[(size_t)b] ? f[(size_t)a] > f[(size_t)b] : a < b;
    });
    out.reserve(take);
    for (size_t i = 0; i < take; ++i) {
        const int key = cand[i];
        const int vs = vram.take_free();
        if (vs < 0) break;
        const int hs = host.lookup(key);
        vram.assign(vs, key);
        vram.pin(vs, epoch);
        host.evict_key(key);
        host.pin(hs, epoch);
        out.push_back({key, vs, hs});
    }
    return out;
}

} // namespace xe2
