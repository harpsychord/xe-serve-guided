// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU tests for the DeepSeek-V4.1 decode expert residency planner (src/dsv41_decode_residency.hpp): where a routed
// expert that is not in a persistent VRAM slot goes during decode, verify and draft calls.
//  D1  XE_DSV41_DEC_PROMOTE / XE_DSV41_DEC_COLD_PROMOTE / XE_DSV41_DEC_STATS parsing fails closed
//  D2  probation slot counts: carved from an auto-sized pool, added to a forced one, none with both knobs at 1
//  D3  probation slots are unique within an epoch and reused by the next one
//  D4  a RAM-tier hit below the promote threshold streams: no resident evicted, nothing demoted, host copy kept
//  D5  a miss takes a free persistent slot at any hit count
//  D6  a hot RAM-tier hit takes a persistent slot only from a colder resident (N - 1 fewer hits); a tie streams
//  D7  PROMOTE=0 never displaces a resident
//  D8  PROMOTE=1 with COLD_PROMOTE=1 reproduces the planner before probation slots, wave for wave
//  D9  with every probation slot of the epoch taken, a miss falls back to a persistent slot
//  D10 a cold miss streams into a probation slot: no resident evicted; it is saved to the host tier only over an entry
//      that is not hotter; a cold expert that keeps coming back earns a persistent slot; COLD_PROMOTE=1 and =0
//  D11 no host slot written by a wave is one a copy of the same wave still reads
//  D12 4,000 routed waves per policy: every expert's slot holds its own bytes under both copy orders the engine queues,
//      the indexes stay consistent, and against the old planner the default has more persistent-slot hits, fewer
//      VRAM -> RAM copies and no more checkpoint reads than 5% over
//  D13 decode-loop step accounting (steps, emitted tokens, drafted, accepted)
//  D14 the stats line carries the documented fields

#include "../src/dsv41_decode_residency.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace xe2;
using Src = Dsv41MissPlan::Src;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

template <class F>
static bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

// A pool: persistent VRAM index, host index, decode residency state.
struct Pool {
    MoeHostTier vram, host;
    Dsv41DecodeResidency dec;
    Pool(int keys, int vram_slots, int host_slots, int prob_slots, int promote_min, int cold_promote_min = 2, bool host_tie = true)
        : vram(keys, vram_slots), host(keys, host_slots) {
        Dsv41DecodePolicy pol;
        pol.promote_min = promote_min;
        pol.cold_promote_min = cold_promote_min;
        pol.host_tie = host_tie;
        dec.configure(keys, vram_slots, prob_slots, pol);
    }
    // Makes `key` resident in a persistent slot / in the host tier without going through the planner. No slot is
    // pinned by kSeedEpoch (a fresh index pins every slot with epoch 0).
    static constexpr uint64_t kSeedEpoch = ~0ull;
    void seed_vram(int key) { vram.assign(vram.take_victim_lfu(kSeedEpoch), key); }
    void seed_host(int key) { host.assign(host.take_victim_lfu(kSeedEpoch), key); }
    void hits(int key, int n) { for (int r = 0; r < n; ++r) vram.note_hit(key); }
    std::vector<Dsv41MissPlan> plan(const std::vector<int>& keys, uint64_t epoch) {
        std::vector<Dsv41MissPlan> out;
        dsv41_plan_decode_misses(vram, &host, dec, keys.data(), keys.size(), epoch, out);
        return out;
    }
};

static void test_env() {
    std::printf("[D1] environment parsing\n");
    CHECK(dsv41_parse_dec_promote(nullptr) == kDsv41DecPromoteDefault, "unset is the default");
    CHECK(dsv41_parse_dec_promote("") == kDsv41DecPromoteDefault, "empty is the default");
    CHECK(dsv41_parse_dec_promote("0") == 0 && dsv41_parse_dec_promote("1") == 1 && dsv41_parse_dec_promote("16") == 16, "valid values");
    CHECK(dsv41_parse_dec_cold_promote(nullptr) == kDsv41DecColdPromoteDefault && dsv41_parse_dec_cold_promote("0") == 0 &&
              dsv41_parse_dec_cold_promote("16") == 16,
          "cold promote: default and valid values");
    for (const char* bad : {"17", "-1", "abc", "2x", " 2", "1.5"}) {
        CHECK(throws([&] { dsv41_parse_dec_promote(bad); }), "'%s' must fail closed", bad);
        CHECK(throws([&] { dsv41_parse_dec_cold_promote(bad); }), "cold promote '%s' must fail closed", bad);
    }
    CHECK(dsv41_parse_prefill_stream(nullptr) && dsv41_parse_prefill_stream(""), "prefill stream defaults on");
    CHECK(!dsv41_parse_prefill_stream("0") && dsv41_parse_prefill_stream("1"), "prefill stream 0/1");
    CHECK(throws([] { (void)dsv41_parse_prefill_stream("2"); }), "prefill stream fails closed");
    CHECK(dsv41_parse_env_int("XE_DSV41_DEC_STATS", "2", 0, 0, 2) == 2, "stats level 2");
    CHECK(dsv41_parse_env_int("XE_DSV41_DEC_STATS", nullptr, 0, 0, 2) == 0, "stats default off");
    CHECK(throws([] { dsv41_parse_env_int("XE_DSV41_DEC_STATS", "3", 0, 0, 2); }), "stats level 3 must fail closed");
}

static void test_slot_counts() {
    std::printf("[D2] probation slot counts\n");
    CHECK(dsv41_probation_slots(4000, true, 2, 2) == kDsv41DecProbSlots, "a large auto pool carves the full count");
    CHECK(dsv41_probation_slots(64, true, 2, 2) == 8, "an auto pool gives up at most one eighth");
    CHECK(dsv41_probation_slots(7, true, 2, 2) == 0, "a tiny auto pool keeps every persistent slot");
    CHECK(dsv41_probation_slots(4, false, 2, 2) == 2 && dsv41_probation_slots(12, false, 2, 2) == 6, "a forced pool adds half");
    CHECK(dsv41_probation_slots(128, false, 2, 2) == kDsv41DecProbSlots, "a forced pool adds at most the full count");
    CHECK(dsv41_probation_slots(4000, true, 1, 1) == 0 && dsv41_probation_slots(64, false, 1, 1) == 0, "both knobs at 1 reserve none");
    CHECK(dsv41_probation_slots(4000, true, 1, 2) == kDsv41DecProbSlots && dsv41_probation_slots(4000, true, 2, 1) == kDsv41DecProbSlots,
          "one streaming knob is enough to reserve them");
    CHECK(dsv41_probation_slots(4000, true, 0, 0) == kDsv41DecProbSlots, "0 streams, so it reserves them");
}

static void test_probation_slots() {
    std::printf("[D3] probation slot allocator\n");
    Dsv41ProbationSlots p;
    p.configure(100, 3);
    CHECK(p.take(7) == 100 && p.take(7) == 101 && p.take(7) == 102, "in order within an epoch");
    CHECK(p.take(7) == -1 && p.used(7) == 3, "exhausted for the epoch");
    CHECK(p.take(8) == 100 && p.used(8) == 1 && p.used(7) == 0, "the next epoch starts over");
    p.reset();
    CHECK(p.used(8) == 0 && p.take(8) == 100, "reset forgets the epoch");
    Dsv41ProbationSlots none;
    none.configure(5, 0);
    CHECK(none.take(1) == -1, "no slots, no placement");
    CHECK(throws([] { Dsv41ProbationSlots q; q.configure(-1, 2); }), "negative range rejected");
}

static void test_stream_below_threshold() {
    std::printf("[D4] RAM-tier hit below the threshold streams\n");
    Pool p(64, 4, 8, 2, 2);
    for (int k = 0; k < 4; ++k) p.seed_vram(k);
    p.seed_host(10);
    const auto out = p.plan({10}, 1);
    CHECK(out[0].src == Src::HostStream, "first hit streams");
    CHECK(out[0].slot == 4, "into the first probation slot (got %d)", out[0].slot);
    CHECK(out[0].evicted_key == -1 && out[0].demote_to == -1 && out[0].save_to == -1, "no eviction, no demote, no save");
    for (int k = 0; k < 4; ++k) CHECK(p.vram.lookup(k) >= 0, "resident %d stays", k);
    CHECK(p.vram.lookup(10) < 0 && p.host.lookup(10) == out[0].host_src, "the expert keeps its host slot and takes no persistent one");
    CHECK(p.vram.hit_freq(10) == 1, "the hit is counted");
    CHECK(p.dec.n.stream == 1 && p.dec.n.promote == 0 && p.dec.n.demote == 0, "counters");
}

static void test_free_slot() {
    std::printf("[D5] a miss takes a free persistent slot\n");
    Pool p(64, 4, 8, 2, 2);
    for (int k = 0; k < 2; ++k) p.seed_vram(k);   // two persistent slots stay free
    p.seed_host(10);
    const auto out = p.plan({10, 30}, 1);   // a RAM-tier hit and a cold miss
    CHECK(out[0].src == Src::HostPromote && out[0].slot < 4, "the RAM-tier hit takes a free persistent slot");
    CHECK(out[1].src == Src::ColdPromote && out[1].slot < 4 && out[1].slot != out[0].slot, "the cold miss takes the other one");
    CHECK(out[0].evicted_key == -1 && out[1].evicted_key == -1 && out[0].demote_to == -1 && out[1].demote_to == -1, "nothing displaced");
    CHECK(p.vram.lookup(10) == out[0].slot && p.host.lookup(10) < 0, "exclusive: the host copy is released");
    CHECK(p.vram.lookup(30) == out[1].slot && p.host.lookup(30) < 0 && out[1].save_to == -1, "the cold expert lives in VRAM only");
    CHECK(p.dec.prob.used(1) == 0, "no probation slot used");
    Pool z(64, 4, 8, 2, 0, 0);   // 0 also fills free slots
    for (int k = 0; k < 2; ++k) z.seed_vram(k);
    z.seed_host(10);
    const auto oz = z.plan({10, 30}, 1);
    CHECK(oz[0].src == Src::HostPromote && oz[1].src == Src::ColdPromote, "0 takes free slots");
}

static void test_promote_hot() {
    std::printf("[D6] hot RAM-tier hit vs resident frequency\n");
    {
        Pool p(64, 4, 8, 2, 2);
        for (int k = 0; k < 4; ++k) p.seed_vram(k);
        for (int k = 1; k < 4; ++k) p.hits(k, 5);   // key 0 stays at 0 hits
        p.seed_host(10);
        p.hits(10, 1);   // one earlier hit: this one is the second
        const auto out = p.plan({10}, 1);
        CHECK(out[0].src == Src::HostPromote && out[0].evicted_key == 0, "second hit displaces the coldest resident (evicted %d)", out[0].evicted_key);
        CHECK(out[0].demote_to >= 0 && p.host.lookup(0) == out[0].demote_to, "the displaced resident moves to the host tier");
        CHECK(out[0].demote_to != out[0].host_src, "not into the slot the promote still reads");
        CHECK(p.vram.lookup(10) == out[0].slot && p.host.lookup(10) < 0 && p.vram.lookup(0) < 0, "exclusive tiers");
    }
    {
        Pool p(64, 4, 8, 2, 2);
        for (int k = 0; k < 4; ++k) p.seed_vram(k);
        for (int k = 0; k < 4; ++k) p.hits(k, 2);   // every resident at 2 hits
        p.seed_host(10);
        p.hits(10, 1);
        const auto out = p.plan({10}, 1);   // second hit: 2 hits, no resident strictly below
        CHECK(out[0].src == Src::HostStream, "a tie streams");
        const auto out2 = p.plan({10}, 2);  // third hit: 3 > 2
        CHECK(out2[0].src == Src::HostPromote && out2[0].evicted_key >= 0, "one more hit wins the slot");
    }
    {
        Pool p(64, 4, 8, 2, 4);   // PROMOTE=4: four hits, and three more than the resident it displaces
        for (int k = 0; k < 4; ++k) p.seed_vram(k);
        for (int k = 0; k < 4; ++k) p.hits(k, 2);   // every resident at 2 hits
        p.seed_host(10);
        for (int e = 1; e <= 4; ++e) CHECK(p.plan({10}, (uint64_t)e)[0].src == Src::HostStream, "hit %d streams (margin 3 over 2 hits)", e);
        CHECK(p.plan({10}, 5)[0].src == Src::HostPromote, "the fifth hit (5 >= 2 + 3) takes a persistent slot");
    }
}

static void test_promote_zero() {
    std::printf("[D7] PROMOTE=0 never displaces a resident\n");
    Pool p(64, 4, 8, 2, 0);
    for (int k = 0; k < 4; ++k) p.seed_vram(k);
    p.seed_host(10);
    for (int e = 1; e <= 20; ++e) {
        const auto out = p.plan({10}, (uint64_t)e);
        CHECK(out[0].src == Src::HostStream && out[0].evicted_key == -1, "hit %d streams", e);
    }
    for (int k = 0; k < 4; ++k) CHECK(p.vram.lookup(k) >= 0, "resident %d stays", k);
}

// The decode branch of ensure_resident() before the planner existed (shared LFU table, scan 256, decay 32768).
struct LegacyOut { int slot, host_src, evicted, demote_to; };
static void legacy_plan(MoeHostTier& vram, MoeHostTier& host, const std::vector<int>& keys, uint64_t epoch, std::vector<LegacyOut>& out) {
    const int scan = 256;
    std::vector<int> miss_hs(keys.size(), -1);
    for (size_t i = 0; i < keys.size(); ++i) {
        const int hs = host.lookup(keys[i]);
        if (hs >= 0) { host.pin(hs, epoch); miss_hs[i] = hs; }
    }
    const auto& shared_freq = vram.freq_table();
    out.assign(keys.size(), LegacyOut{-1, -1, -1, -1});
    for (size_t i = 0; i < keys.size(); ++i) {
        int ev = -1;
        const int vs = vram.take_victim_lfu(epoch, scan, &ev, &shared_freq);
        if (vs < 0) throw std::runtime_error("pinned");
        vram.assign(vs, keys[i]);
        vram.pin(vs, epoch);
        vram.note_hit(keys[i], 32768);
        if (miss_hs[i] >= 0) host.evict_key(keys[i]);
        int hd = -1;
        if (ev >= 0 && host.lookup(ev) < 0) {
            hd = host.take_victim_lfu(epoch, 2 * scan, nullptr, &shared_freq, 65535u);
            if (hd >= 0) { host.assign(hd, ev); host.pin(hd, epoch); }
        }
        out[i] = {vs, miss_hs[i], ev, hd};
    }
}

// Routed waves: `layers` layers of `E` experts; each wave is one layer's distinct experts for `rows` rows of `k`
// experts, drawn from a per-layer Zipf popularity (exponent 1).
struct Workload {
    int layers, E, rows, k;
    std::mt19937_64 rng;
    std::vector<double> cdf;
    std::vector<std::vector<int>> perm;   // per-layer popularity order
    Workload(int layers_, int E_, int rows_, int k_, uint64_t seed) : layers(layers_), E(E_), rows(rows_), k(k_), rng(seed) {
        double s = 0;
        for (int e = 0; e < E; ++e) { s += 1.0 / (double)(e + 1); cdf.push_back(s); }
        for (double& x : cdf) x /= s;
        perm.resize((size_t)layers);
        for (auto& pm : perm) {
            pm.resize((size_t)E);
            for (int e = 0; e < E; ++e) pm[(size_t)e] = e;
            std::shuffle(pm.begin(), pm.end(), rng);
        }
    }
    std::vector<int> wave(int layer) {
        std::set<int> keys;
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (int r = 0; r < rows; ++r) {
            std::set<int> row;
            while ((int)row.size() < k) {
                const double x = u(rng);
                const int rank = (int)(std::lower_bound(cdf.begin(), cdf.end(), x) - cdf.begin());
                row.insert(perm[(size_t)layer][(size_t)std::min(rank, E - 1)]);
            }
            for (int e : row) keys.insert(layer * E + e);
        }
        return std::vector<int>(keys.begin(), keys.end());   // ascending expert order, like moe()
    }
};

// The hit loop of ensure_resident(): resident experts are touched, pinned and counted; the rest are the misses.
static std::vector<int> take_hits(MoeHostTier& vram, const std::vector<int>& wave, uint64_t epoch, uint64_t decay) {
    std::vector<int> miss;
    for (int key : wave) {
        const int s = vram.lookup(key);
        if (s >= 0) { vram.touch(s); vram.pin(s, epoch); vram.note_hit(key, decay); }
        else miss.push_back(key);
    }
    return miss;
}

static void test_legacy_equivalence() {
    std::printf("[D8] PROMOTE=1 + COLD_PROMOTE=1 equals the planner before probation slots\n");
    const int layers = 6, E = 48, V = 40, H = 70;
    Pool p(layers * E, V, H, 0, 1, 1);
    MoeHostTier lv(layers * E, V), lh(layers * E, H);
    Workload w(layers, E, 3, 6, 0xD5E41ull);
    uint64_t epoch = 0;
    size_t planned = 0, diff = 0;
    for (int step = 0; step < 300; ++step) {
        for (int l = 0; l < layers; ++l) {
            ++epoch;
            const std::vector<int> wave = w.wave(l);
            const std::vector<int> miss_a = take_hits(p.vram, wave, epoch, 32768);
            const std::vector<int> miss_b = take_hits(lv, wave, epoch, 32768);
            if (miss_a != miss_b) { ++diff; continue; }
            const auto a = p.plan(miss_a, epoch);
            std::vector<LegacyOut> b;
            legacy_plan(lv, lh, miss_b, epoch, b);
            for (size_t i = 0; i < a.size(); ++i) {
                ++planned;
                if (a[i].slot != b[i].slot || a[i].host_src != b[i].host_src || a[i].evicted_key != b[i].evicted || a[i].demote_to != b[i].demote_to) ++diff;
                if (a[i].src == Src::HostStream || a[i].src == Src::ColdStream || a[i].save_to >= 0) ++diff;
            }
        }
    }
    CHECK(planned > 2000, "the workload produced misses (%zu)", planned);
    CHECK(diff == 0, "%zu of %zu placements differ from the legacy planner", diff, planned);
    CHECK(p.dec.n.stream == 0 && p.dec.n.cold_stream == 0 && p.dec.n.demote_skip == 0, "it neither streams nor drops a displaced resident");
}

static void test_probation_exhausted() {
    std::printf("[D9] probation slots exhausted in an epoch\n");
    Pool p(64, 8, 16, 2, 2);
    for (int k = 0; k < 8; ++k) p.seed_vram(k);
    for (int k = 10; k < 14; ++k) p.seed_host(k);
    const auto out = p.plan({10, 11, 12, 13}, 1);
    CHECK(out[0].src == Src::HostStream && out[1].src == Src::HostStream, "the first two stream");
    CHECK(out[0].slot == 8 && out[1].slot == 9, "into distinct probation slots");
    CHECK(out[2].src == Src::HostPromote && out[3].src == Src::HostPromote, "the rest take persistent slots");
    CHECK(out[2].slot < 8 && out[3].slot < 8 && out[2].slot != out[3].slot, "distinct persistent slots");
    CHECK(p.dec.n.prob_full == 2, "counted (%llu)", (unsigned long long)p.dec.n.prob_full);
    // Same epoch, second wave of a split: the probation slots stay taken, for a cold miss too.
    const auto out2 = p.plan({40}, 1);
    CHECK(out2[0].src == Src::ColdPromote && out2[0].slot < 8, "no probation slot is handed out twice in one epoch");
    // Next epoch: they are free again, shared by both kinds of miss.
    p.seed_host(21);
    const auto out3 = p.plan({41, 21}, 2);
    CHECK(out3[0].src == Src::ColdStream && out3[0].slot == 8, "the next epoch reuses them (cold)");
    CHECK(out3[1].src == Src::HostStream && out3[1].slot == 9, "the next epoch reuses them (RAM-tier hit)");
}

static void test_cold() {
    std::printf("[D10] cold miss placement and host admission\n");
    {   // First hit, VRAM full: stream; the host tier holds colder entries, so the expert is saved there.
        Pool p(64, 2, 2, 2, 2);
        p.seed_vram(0); p.seed_vram(1);
        p.seed_host(5); p.seed_host(6);
        p.hits(0, 3); p.hits(1, 3);
        const auto out = p.plan({30}, 1);
        CHECK(out[0].src == Src::ColdStream && out[0].slot == 2, "a first-hit cold miss streams into a probation slot");
        CHECK(out[0].evicted_key == -1 && out[0].demote_to == -1, "no resident evicted, nothing demoted");
        CHECK(p.vram.lookup(0) >= 0 && p.vram.lookup(1) >= 0 && p.vram.lookup(30) < 0, "persistent VRAM untouched");
        CHECK(out[0].save_to >= 0 && p.host.lookup(30) == out[0].save_to, "saved over a host entry that is not hotter");
        CHECK(p.host.lookup(5) < 0 || p.host.lookup(6) < 0, "one cold host entry made room");
        CHECK(p.dec.n.cold == 1 && p.dec.n.cold_stream == 1 && p.dec.n.cold_saved == 1 && p.dec.n.demote == 0, "counters");
        // The repeat hit is a RAM-tier hit, not a second checkpoint read.
        const auto again = p.plan({30}, 2);
        CHECK(again[0].src == Src::HostStream || again[0].src == Src::HostPromote, "the repeat hit comes from RAM");
        CHECK(p.dec.n.cold == 1, "no second checkpoint read");
    }
    {   // The host tier holds only hotter entries: the expert is used once and dropped.
        Pool p(64, 2, 2, 2, 2);
        p.seed_vram(0); p.seed_vram(1);
        p.seed_host(5); p.seed_host(6);
        p.hits(0, 3); p.hits(1, 3); p.hits(5, 4); p.hits(6, 4);
        const auto out = p.plan({30}, 1);
        CHECK(out[0].src == Src::ColdStream && out[0].save_to == -1, "streamed, not saved: the host tier is hotter");
        CHECK(p.host.lookup(5) >= 0 && p.host.lookup(6) >= 0 && p.host.lookup(30) < 0, "the hotter host entries stay");
        CHECK(p.dec.n.cold_stream == 1 && p.dec.n.cold_saved == 0, "counters");
        // It comes back: a second read, and now two hits beat the 0-hit... nothing: residents have 3, host has 4.
        const auto again = p.plan({30}, 2);
        CHECK(again[0].src == Src::ColdStream && p.dec.n.cold == 2, "a repeat is a second checkpoint read while everything else is hotter");
    }
    {   // A cold expert that keeps coming back earns a persistent slot from a colder resident.
        Pool p(64, 2, 2, 2, 2);
        p.seed_vram(0); p.seed_vram(1);
        p.seed_host(5); p.seed_host(6);
        p.hits(0, 1); p.hits(1, 3); p.hits(5, 4); p.hits(6, 4);
        p.hits(30, 1);   // one earlier hit in the frequency table (the expert was dropped since)
        const auto out = p.plan({30}, 1);   // second hit: 2 > 1
        CHECK(out[0].src == Src::ColdPromote && out[0].evicted_key == 0, "the second hit displaces the 1-hit resident (evicted %d)", out[0].evicted_key);
        CHECK(out[0].demote_to == -1 && p.dec.n.demote_skip == 1, "the displaced resident is dropped: the host tier is hotter");
    }
    {   // Host admission of a displaced resident, as before: over an entry that is not hotter.
        Pool p(64, 2, 2, 2, 2);
        p.seed_vram(0); p.seed_vram(1);
        p.seed_host(5); p.seed_host(6);
        p.hits(0, 1); p.hits(1, 3);
        p.hits(30, 1);
        const auto out = p.plan({30}, 1);
        CHECK(out[0].src == Src::ColdPromote && out[0].demote_to >= 0 && p.host.lookup(0) == out[0].demote_to, "the displaced resident replaces a colder host entry");
    }
    {   // XE_DSV41_DEC_HOST_TIE=0: an equally cold host entry is kept.
        Pool tie(64, 2, 2, 2, 2, 2, true), strict(64, 2, 2, 2, 2, 2, false);
        for (Pool* p : {&tie, &strict}) {
            p->seed_vram(0); p->seed_vram(1);
            p->seed_host(5); p->seed_host(6);
            p->hits(0, 3); p->hits(1, 3); p->hits(5, 1); p->hits(6, 1);   // host entries at 1 hit, like the incoming expert
        }
        CHECK(tie.plan({30}, 1)[0].save_to >= 0, "tie on: an equally cold host entry is replaced");
        CHECK(strict.plan({30}, 1)[0].save_to == -1, "tie off: it is kept");
        Pool free_slot(64, 2, 3, 2, 2, 2, false);
        free_slot.seed_vram(0); free_slot.seed_vram(1);
        free_slot.seed_host(5); free_slot.seed_host(6);
        free_slot.hits(5, 9); free_slot.hits(6, 9);
        CHECK(free_slot.plan({30}, 1)[0].save_to >= 0, "a free host slot is always taken");
    }
    {   // COLD_PROMOTE=1: every cold miss takes a persistent slot (the placement of the previous release).
        Pool p(64, 2, 2, 2, 2, 1);
        p.seed_vram(0); p.seed_vram(1);
        p.seed_host(5); p.seed_host(6);
        p.hits(0, 3); p.hits(1, 3);
        const auto out = p.plan({30}, 1);
        CHECK(out[0].src == Src::ColdPromote && out[0].evicted_key >= 0 && out[0].save_to == -1, "COLD_PROMOTE=1 displaces a resident");
        CHECK(out[0].demote_to >= 0, "and the resident moves to a colder host entry");
        CHECK(p.dec.n.cold_stream == 0, "no cold stream");
    }
    {   // COLD_PROMOTE=0: a cold miss never displaces a resident, whatever its hit count.
        Pool p(64, 2, 2, 2, 2, 0);
        p.seed_vram(0); p.seed_vram(1);
        p.seed_host(5); p.seed_host(6);
        p.hits(30, 40);
        const auto out = p.plan({30}, 1);
        CHECK(out[0].src == Src::ColdStream && out[0].evicted_key == -1, "COLD_PROMOTE=0 streams a hot cold miss");
        CHECK(p.vram.lookup(0) >= 0 && p.vram.lookup(1) >= 0, "residents stay");
    }
    {   // No host tier: stream and drop; with no probation slot left the miss takes a persistent slot or fails closed.
        MoeHostTier vram(64, 2);
        Dsv41DecodeResidency dec;
        dec.configure(64, 2, 1, Dsv41DecodePolicy{});
        vram.assign(vram.take_victim_lfu(Pool::kSeedEpoch), 0);
        vram.assign(vram.take_victim_lfu(Pool::kSeedEpoch), 1);
        std::vector<Dsv41MissPlan> out;
        const int k2[2] = {30, 31};
        dsv41_plan_decode_misses(vram, nullptr, dec, k2, 2, 1, out);
        CHECK(out[0].src == Src::ColdStream && out[0].save_to == -1, "no host tier: streamed, not saved");
        CHECK(out[1].src == Src::ColdPromote && out[1].demote_to == -1 && dec.n.demote_skip == 1 && dec.n.prob_full == 1,
              "probation exhausted: persistent slot, displaced resident dropped");
        const int k3[2] = {32, 33};
        CHECK(throws([&] { dsv41_plan_decode_misses(vram, nullptr, dec, k3, 2, 1, out); }), "every slot pinned by the wave fails closed");
    }
}

static void test_host_slot_safety() {
    std::printf("[D11] host slots written by a wave vs host slots it reads\n");
    for (int promote : {0, 1, 2}) {
        for (int cold : {0, 1, 2}) {
            const int prob = (promote == 1 && cold == 1) ? 0 : 3;
            Pool p(64, 4, 3, prob, promote, cold);
            for (int k = 0; k < 4; ++k) { p.seed_vram(k); p.hits(k, 3); }
            p.seed_host(5); p.seed_host(6); p.seed_host(7);
            // Two cold misses first: each wants a host slot (its own save, or its displaced resident's demote) while 6
            // and 7 (later hits of the wave) still sit in theirs.
            const auto out = p.plan({30, 31, 6, 7}, 1);
            std::set<int> reads, writes;
            for (const auto& pl : out) {
                if (pl.host_src >= 0) reads.insert(pl.host_src);
                for (int w : {pl.demote_to, pl.save_to}) if (w >= 0) CHECK(writes.insert(w).second, "PROMOTE=%d COLD=%d: host slot %d written twice", promote, cold, w);
            }
            CHECK(reads.size() == 2, "PROMOTE=%d COLD=%d: both later experts are still host hits", promote, cold);
            for (int w : writes) CHECK(reads.count(w) == 0, "PROMOTE=%d COLD=%d: host slot %d is written and read by one wave", promote, cold, w);
        }
    }
}

// One pool with the bytes modelled: slab[slot] and host[slot] hold the key whose bytes are there.
struct ByteModel {
    Pool p;
    std::vector<int> slab, host;
    uint64_t l1_hits = 0, uses = 0, copies_h2d = 0, copies_d2h = 0, cold = 0, errors = 0;
    ByteModel(int keys, int V, int H, int P, int promote, int cold_promote, bool tie)
        : p(keys, V, H, P, promote, cold_promote, tie), slab((size_t)(V + P), -1), host((size_t)H, -1) {}
    // Applies the wave's copies in the order ensure_resident() queues them: demotes (staged: the slab is read into
    // staging now and the host tier is written last; else each demote reads the slab and writes the host tier at
    // once), RAM -> VRAM copies, cold loads, saves of streamed cold experts, then the staged demotes' host writes.
    void run_wave(const std::vector<int>& wave, uint64_t epoch, bool staged) {
        const std::vector<int> miss = take_hits(p.vram, wave, epoch, p.dec.pol.decay);
        uses += wave.size();
        l1_hits += wave.size() - miss.size();
        const auto plan = p.plan(miss, epoch);
        std::vector<std::pair<int, int>> staging;   // (host slot, bytes)
        for (const auto& pl : plan) {
            if (pl.demote_to < 0) continue;
            if (slab[(size_t)pl.slot] != pl.evicted_key) ++errors;
            if (staged) staging.push_back({pl.demote_to, slab[(size_t)pl.slot]});
            else host[(size_t)pl.demote_to] = slab[(size_t)pl.slot];
            ++copies_d2h;
        }
        for (size_t i = 0; i < plan.size(); ++i) {
            const auto& pl = plan[i];
            if (pl.cold()) continue;
            if (host[(size_t)pl.host_src] != miss[i]) ++errors;   // the copy reads the host slot now
            slab[(size_t)pl.slot] = host[(size_t)pl.host_src];
            ++copies_h2d;
        }
        for (size_t i = 0; i < plan.size(); ++i) {
            if (!plan[i].cold()) continue;
            slab[(size_t)plan[i].slot] = miss[i];
            ++cold;
        }
        for (size_t i = 0; i < plan.size(); ++i) {
            if (plan[i].save_to < 0) continue;
            if (plan[i].src != Src::ColdStream) ++errors;
            host[(size_t)plan[i].save_to] = slab[(size_t)plan[i].slot];
            ++copies_d2h;
        }
        for (const auto& st : staging) host[(size_t)st.first] = st.second;
        // Every expert of the wave: one slot, unique in the epoch, holding its bytes.
        std::set<int> used;
        size_t mi = 0;
        for (int key : wave) {
            int slot = p.vram.lookup(key);
            const bool was_miss = mi < miss.size() && miss[mi] == key;
            if (was_miss) slot = plan[mi++].slot;
            if (slot < 0 || slot >= (int)slab.size() || slab[(size_t)slot] != key) ++errors;
            if (!used.insert(slot).second) ++errors;
        }
    }
    // The indexes and the bytes agree: a mapped slot holds its key, and no key sits in both exclusive tiers.
    void check_global(int keys) {
        p.vram.check_invariants();
        p.host.check_invariants();
        for (int k = 0; k < keys; ++k) {
            const int vs = p.vram.lookup(k), hs = p.host.lookup(k);
            if (vs >= 0 && slab[(size_t)vs] != k) ++errors;
            if (hs >= 0 && host[(size_t)hs] != k) ++errors;
            if (vs >= 0 && hs >= 0) ++errors;
            if (vs >= p.vram.slots()) ++errors;
        }
    }
};

static void test_stress() {
    std::printf("[D12] routed-wave stress with modelled bytes\n");
    const int layers = 10, E = 64, keys = layers * E;
    const int V = 120, H = 200, P = 12;   // 320 of 640 experts fit in memory: the rest are checkpoint reads
    struct Run { uint64_t l1, uses, d2h, h2d, cold, stream, cold_stream, saved, errors; };
    auto run = [&](int promote, int cold, bool tie, bool staged) {
        ByteModel m(keys, V, H, (promote == 1 && cold == 1) ? 0 : P, promote, cold, tie);
        Workload w(layers, E, 3, 6, 0x5EEDull);
        uint64_t epoch = 0;
        for (int step = 0; step < 400; ++step) {
            for (int l = 0; l < layers; ++l) m.run_wave(w.wave(l), ++epoch, staged);
            if (step % 50 == 49) m.check_global(keys);
        }
        m.check_global(keys);
        const auto& n = m.p.dec.n;
        return Run{m.l1_hits, m.uses, m.copies_d2h, m.copies_h2d, m.cold, n.stream, n.cold_stream, n.cold_saved, m.errors};
    };
    struct Policy { int promote, cold; bool tie; const char* tag; };
    const Policy policies[] = {
        {1, 1, true, "PROMOTE=1 COLD=1 (before probation slots)"},
        {2, 1, true, "PROMOTE=2 COLD=1 (previous release)"},
        {2, 2, true, "PROMOTE=2 COLD=2 (default)"},
        {2, 2, false, "PROMOTE=2 COLD=2 HOST_TIE=0"},
        {2, 0, true, "PROMOTE=2 COLD=0"},
        {8, 2, true, "PROMOTE=8 COLD=2"},
        {0, 0, true, "PROMOTE=0 COLD=0"},
    };
    Run legacy{}, prev{}, def{};
    std::printf("  %-44s %8s %9s %9s %9s %9s\n", "policy", "L1 hit", "RAM->VRAM", "VRAM->RAM", "ckpt read", "streamed");
    for (const Policy& pol : policies) {
        for (bool staged : {false, true}) {
            const Run r = run(pol.promote, pol.cold, pol.tie, staged);
            CHECK(r.errors == 0, "%s %s: %llu byte or index errors", pol.tag, staged ? "staged" : "unstaged", (unsigned long long)r.errors);
            if (!staged) continue;
            if (pol.promote == 1 && pol.cold == 1) legacy = r;
            if (pol.promote == 2 && pol.cold == 1) prev = r;
            if (pol.promote == 2 && pol.cold == 2 && pol.tie) def = r;
            std::printf("  %-44s %7.2f%% %9llu %9llu %9llu %9llu\n", pol.tag, 100.0 * (double)r.l1 / (double)r.uses,
                        (unsigned long long)r.h2d, (unsigned long long)r.d2h, (unsigned long long)r.cold,
                        (unsigned long long)(r.stream + r.cold_stream));
        }
    }
    CHECK(def.stream > 0 && def.cold_stream > 0 && def.saved > 0, "the default streams RAM-tier hits and cold misses and saves cold experts to RAM");
    CHECK(def.l1 > legacy.l1 && def.l1 > prev.l1, "the default has more persistent-slot hits (%llu vs %llu before, %llu previous)",
          (unsigned long long)def.l1, (unsigned long long)legacy.l1, (unsigned long long)prev.l1);
    CHECK(def.d2h < prev.d2h && prev.d2h < legacy.d2h, "VRAM -> RAM copies fall with each step (%llu < %llu < %llu)",
          (unsigned long long)def.d2h, (unsigned long long)prev.d2h, (unsigned long long)legacy.d2h);
    CHECK(def.cold <= legacy.cold + legacy.cold / 20, "the default adds no more than 5%% checkpoint reads (%llu vs %llu)",
          (unsigned long long)def.cold, (unsigned long long)legacy.cold);
}

static void test_steps() {
    std::printf("[D13] decode-loop step accounting\n");
    Dsv41DecodeSteps s;
    s.begin_step(100, 3);   // verify: 1 real + 2 drafted
    s.commit(102);          // 1 draft accepted: positions 100, 101 stay
    CHECK(s.steps() == 1 && s.emitted() == 2 && s.drafted() == 2 && s.accepted() == 1, "partial accept");
    s.begin_step(102, 3);
    s.commit(105);          // both drafts accepted
    CHECK(s.steps() == 2 && s.emitted() == 5 && s.accepted() == 3, "full accept");
    s.begin_step(105, 3);
    s.commit(106);          // every draft rejected
    CHECK(s.emitted() == 6 && s.accepted() == 3 && s.drafted() == 6, "full reject");
    s.begin_step(106, 1);   // plain decode: no rollback follows
    s.begin_step(107, 1);
    s.settle();
    CHECK(s.steps() == 5 && s.emitted() == 8 && s.drafted() == 6, "plain decode steps settle on the next call");
    CHECK(std::fabs(s.avg_k() - 6.0 / 5.0) < 1e-12 && std::fabs(s.acc_rate() - 0.5) < 1e-12, "avg_k %.3f acc_rate %.3f", s.avg_k(), s.acc_rate());
    Dsv41DecodeSteps pend;
    pend.begin_step(10, 4);
    CHECK(pend.emitted() == 0 && pend.acc_rate() == 0.0, "an unsettled step emits nothing yet");
    pend.commit(10 + 9);
    CHECK(pend.emitted() == 4, "keep_pos past the call is clamped");
    pend.commit(3);
    CHECK(pend.emitted() == 4, "a second commit is a no-op");
    pend.reset();
    CHECK(pend.steps() == 0 && pend.emitted() == 0, "reset");
}

static void test_route_journal() {
    std::printf("[D15] accepted-row-only route journal and verify LFU accounting\n");
    Dsv41RouteJournal j;
    j.begin();
    j.record(0, 5, 0b000111);   // rows 0, 1, 2
    j.record(0, 6, 0b001000);   // row 3 only (rejected draft row)
    j.record(0, 5, 0b001000);   // same (pool, key): masks merge to rows 0..3
    j.record(1, 2, 0b000001);
    j.record(0, 7, 0u);         // zero mask is ignored
    CHECK(j.size() == 3, "dedup by (pool, key) + zero mask ignored (size=%zu)", j.size());
    std::vector<std::pair<int, int>> noted;
    const size_t n1 = j.commit(0b000011, [&](int pool, int key) { noted.push_back({pool, key}); });
    CHECK(n1 == 2 && noted.size() == 2, "accepted rows 0..1 commit 2 experts (got %zu)", n1);
    bool saw5 = false, saw6 = false, saw12 = false;
    for (const auto& pk : noted) {
        saw5 |= pk.first == 0 && pk.second == 5;
        saw6 |= pk.first == 0 && pk.second == 6;
        saw12 |= pk.first == 1 && pk.second == 2;
    }
    CHECK(saw5 && saw12 && !saw6, "rejected-only row 3 never commits key 6");
    CHECK(j.empty(), "commit clears the journal");
    CHECK(j.commit(0b1111, [&](int, int) {}) == 0, "a second commit is a no-op");

    // Durable frequency hookup: only entries touched by an accepted row bump MoeHostTier::note_hit.
    Pool p(8, 4, 4, 2, 2);
    p.seed_vram(1);
    p.seed_vram(2);
    const uint16_t f1 = p.vram.hit_freq(1), f7 = p.vram.hit_freq(7);
    j.begin();
    j.record(0, 1, 0b101);   // hit rows 0 and 2
    j.record(0, 7, 0b100);   // rejected-only draft row 2
    j.commit(0b001, [&](int, int key) { p.vram.note_hit(key); });   // only row 0 accepted
    CHECK(p.vram.hit_freq(1) == f1 + 1, "accepted row bumps its expert once (%u -> %u)", f1, p.vram.hit_freq(1));
    CHECK(p.vram.hit_freq(7) == f7, "rejected-only draft row never bumps durable freq (%u -> %u)", f7, p.vram.hit_freq(7));
    j.begin();
    j.record(0, 1, 0b101);
    j.record(0, 7, 0b100);
    j.commit(0b111, [&](int, int key) { p.vram.note_hit(key); });   // row 2 accepted too
    CHECK(p.vram.hit_freq(7) == f7 + 1, "a row that becomes accepted commits its expert");
}

static void test_verify_planner_no_durable_hits() {
    std::printf("[D16] verify/draft planner never promotes from speculative hits\n");
    {
        // Key 3 has 1 committed hit; a resident with <= 0 committed hits can be displaced at pmin = 2 only if this
        // wave's hit counts. With count_hits=false the miss streams into a probation slot and leaves freq untouched.
        Pool p(4, 2, 4, 2, 2);
        p.seed_vram(1);
        p.seed_vram(2);
        p.vram.seed_freq(3, 1);
        const int key = 3;
        std::vector<Dsv41MissPlan> out;
        dsv41_plan_decode_misses(p.vram, &p.host, p.dec, &key, 1, /*epoch=*/1, out, /*count_hits=*/false);
        CHECK(out.size() == 1 && out[0].src == Src::ColdStream, "speculative verify miss streams, never promotes");
        CHECK(out[0].evicted_key < 0 && out[0].demote_to < 0, "no resident evicted or demoted for a speculative miss");
        CHECK(p.vram.hit_freq(3) == 1, "count_hits=false leaves durable freq at 1 (got %u)", p.vram.hit_freq(3));
    }
    {
        // Same state on a decode call (count_hits=true): freq + this hit reaches promote_min = 2 -> persistent slot.
        Pool p(4, 2, 4, 2, 2);
        p.seed_vram(1);
        p.seed_vram(2);
        p.vram.seed_freq(3, 1);
        const int key = 3;
        std::vector<Dsv41MissPlan> out;
        dsv41_plan_decode_misses(p.vram, &p.host, p.dec, &key, 1, /*epoch=*/1, out, /*count_hits=*/true);
        CHECK(out.size() == 1 && out[0].src == Src::ColdPromote, "durable decode hit promotes at the threshold");
        CHECK(p.vram.hit_freq(3) == 2, "durable decode hit increments freq to 2 (got %u)", p.vram.hit_freq(3));
    }
}

static void test_format() {
    std::printf("[D14] stats line fields\n");
    Dsv41DecodeSteps s;
    s.begin_step(10, 3);
    s.commit(12);
    DsDecodeStageStats a, b;
    a.l1_hits = 40; a.l2_stream = 3; a.l2_prom = 1; a.nvme_cold = 5; a.nvme_stream = 3; a.nvme_to_ram = 2; a.demotes = 2; a.resid_ms = 12.5;
    b.l1_hits = 50; b.l2_stream = 1; b.nvme_cold = 1; b.demote_skips = 1;
    const std::string line = dsv41_format_dec_stats(s, 250.0, {a, b});
    for (const char* f : {"steps=1", "emitted_tok=2", "avg_k=2.00", "acc_rate=0.500", "tok_per_step=2.00", "step_ms=250.00",
                          "l1_hits=90", "l2_stream=4", "l2_prom=1", "nvme_cold=6", "nvme_stream=3", "nvme_prom=3", "nvme_to_ram=2",
                          "demotes=2", "demote_skips=1", "st0: l1_hits=40", "st1: l1_hits=50"})
        CHECK(line.find(f) != std::string::npos, "missing '%s' in: %s", f, line.c_str());
    DsDecodeStageStats later = a;
    later.l1_hits += 7; later.nvme_cold += 2; later.nvme_stream += 1; later.nvme_to_ram += 1; later.resid_ms += 1.5;
    const DsDecodeStageStats d = later.since(a);
    CHECK(d.l1_hits == 7 && d.nvme_cold == 2 && d.nvme_stream == 1 && d.nvme_to_ram == 1 && d.l2_stream == 0 && std::fabs(d.resid_ms - 1.5) < 1e-9,
          "since() is the difference");
    const std::string one = dsv41_format_dec_stats(s, 250.0, {a});
    CHECK(one.find("st0:") == std::string::npos, "a single stage prints no per-stage part");
}

static void test_reject_proof_and_banked_probation() {
    std::printf("[D17] reject-proof speculative host admission & banked probation\n");
    // 1. Verify wave (count_hits == false) with a never-accepted cold expert (freq == 0) must NOT evict a mapped host slot
    // even when host_tie == true, so rejected drafts never pollute the RAM tier.
    {
        Pool p(10, 2, 2, 4, /*promote_min=*/4, /*cold_promote_min=*/6, /*host_tie=*/true);
        p.seed_vram(0); p.seed_vram(1);
        p.seed_host(2); p.seed_host(3);   // mapped host slots with freq == 0
        std::vector<Dsv41MissPlan> out;
        int keys[1] = {7};
        dsv41_plan_decode_misses(p.vram, &p.host, p.dec, keys, 1, 10, out, /*count_hits=*/false);
        CHECK(out.size() == 1 && out[0].src == Src::ColdStream && out[0].save_to == -1,
              "speculative f=0 cold miss does not displace mapped host resident");
        CHECK(p.host.lookup(2) >= 0 && p.host.lookup(3) >= 0 && p.host.lookup(7) < 0, "mapped host residents preserved");
    }
    // 2. Banked probation slots stay strictly disjoint between adjacent ping-pong waves.
    {
        Dsv41ProbationSlots ps;
        ps.configure(100, 32);
        std::vector<int> b0, b1;
        for (int i = 0; i < 12; ++i) b0.push_back(ps.take_bank(0, 12, 1));
        CHECK(ps.take_bank(0, 12, 1) == -1, "bank 0 caps cleanly at 12 slots");
        for (int i = 0; i < 12; ++i) b1.push_back(ps.take_bank(1, 12, 2));
        CHECK(ps.take_bank(1, 12, 2) == -1, "bank 1 caps cleanly at 12 slots");
        CHECK(b0.front() == 100 && b0.back() == 111 && b1.front() == 112 && b1.back() == 123,
              "bank 0 [100..111] and bank 1 [112..123] are strictly disjoint");
        CHECK(ps.take_bank(0, 12, 3) == 100, "bank 0 resets on new epoch without disturbing bank 1");
    }
}

int main() {
    test_env();
    test_slot_counts();
    test_probation_slots();
    test_stream_below_threshold();
    test_free_slot();
    test_promote_hot();
    test_promote_zero();
    test_legacy_equivalence();
    test_probation_exhausted();
    test_cold();
    test_host_slot_safety();
    test_stress();
    test_steps();
    test_route_journal();
    test_verify_planner_no_durable_hits();
    test_format();
    test_reject_proof_and_banked_probation();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
