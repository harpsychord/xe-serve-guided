// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free test of the Q4 Wave 1-4A wait/movement/footprint wins shared by Qwen4 / Qwen3.8-Flash-Next 180B
// (src/qwen4_moe_residency.hpp + src/qwen4_moe_tiers.hpp):
//   - Zero-Belady prefill tail-streaming (XE_QWEN4_PREFILL_STREAM): warm decode residents survive long prefill
//     chunks; the prompt tail is kept when quota has room; legacy LRU is kept as the fail-closed 0 rollback control.
//   - Probation window streaming for decode/verify misses (zero persistent evictions).
//   - LFU victim gate (promote_min >= 1): a 1-hit speculative expert cannot evict a 100-hit resident.
//   - Accepted-row-only route journal: reject-proof verify admission into VRAM and Tier-2 host RAM.
//   - qwen4_prob_slots / qwen4_parse_prefill_stream fail-closed parsing.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_qwen4_moe_stream_cpu.cpp -o test_qwen4_moe_stream_cpu
#include "../src/qwen4_moe_residency.hpp"
#include "../src/qwen4_moe_tiers.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace xe2;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static bool throws(const std::function<void()>& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

// Minimal slot-content model: verifies every routed pair / prefill tile reads the expert its slot was loaded with.
struct Model {
    int L, E, S;
    std::vector<int32_t> content;
    Model(int L_, int E_, int S_) : L(L_), E(E_), S(S_), content((size_t)S_, -1) {}
    void apply_decode(int layer, const int32_t* ids, const uint8_t* skip_pair, int P, int top_k, const MoeDecodePlan& plan) {
        (void)top_k;
        for (const auto& ld : plan.loads) {
            CHECK(ld.slot >= 0 && ld.slot < S);
            content[(size_t)ld.slot] = ld.key;
        }
        for (int p = 0; p < P; ++p) {
            if (skip_pair != nullptr && skip_pair[p] != 0) continue;
            const int s = plan.slot_ids[p];
            CHECK(s >= 0 && s < S);
            CHECK(content[(size_t)s] == layer * E + ids[p]);
        }
    }
    void apply_prefill(int layer, const int32_t* ids, int M, int top_k, const MoePrefillPlan& plan) {
        for (size_t w = 0; w < plan.waves.size(); ++w) {
            const auto& wv = plan.waves[w];
            if (w > 0) CHECK(wv.fence <= (int)w - 1);
            for (const auto& ld : wv.loads) {
                CHECK(ld.slot >= 0 && ld.slot < S);
                content[(size_t)ld.slot] = ld.key;
            }
            for (size_t i = 0; i < wv.experts.size(); ++i) {
                const int s = wv.slots[i];
                CHECK(s >= 0 && s < S);
                CHECK(content[(size_t)s] == layer * E + wv.experts[i]);
            }
        }
        (void)ids; (void)M; (void)top_k;
    }
};

static void test_env_and_sizing() {
    CHECK(qwen4_parse_prefill_stream(nullptr) == true);
    CHECK(qwen4_parse_prefill_stream("") == true);
    CHECK(qwen4_parse_prefill_stream("1") == true);
    CHECK(qwen4_parse_prefill_stream("0") == false);
    CHECK(throws([] { qwen4_parse_prefill_stream("2"); }));
    CHECK(throws([] { qwen4_parse_prefill_stream("1x"); }));
    CHECK(throws([] { qwen4_parse_prefill_stream("true"); }));

    const int W = 16;
    // Global pool: minimum policy pool never yields probation slots.
    const int min_S = 64 + 2 * W + 64;
    CHECK(qwen4_prob_slots(4, min_S, W, true, true) == 0);
    CHECK(qwen4_prob_slots(4, min_S + 16, W, true, true) == 2);   // slack/8 = 2
    CHECK(qwen4_prob_slots(4, 512, W, true, true) == 32);         // min(2W, slack/8, S/16)
    CHECK(qwen4_prob_slots(4, 512, W, true, false) == 0);         // rollback disables the window
    // Per-layer policy: min = 64 * L + F.
    CHECK(qwen4_prob_slots(4, 4 * 64 + 2 * W, W, false, true) == 0);
    CHECK(qwen4_prob_slots(4, 4 * 64 + 2 * W + 80, W, false, true) == 10);
    // Probation carving leaves the persistent pool at least at the policy minimum.
    const int prob = qwen4_prob_slots(4, 512, W, true, true);
    MoeResidency r(4, 256, 512, W, true, -1, false, prob, true, 2);
    CHECK(r.probation_slots() == prob);
    CHECK(r.persistent_slots() == 512 - prob);
    CHECK(r.slots() == 512);
    CHECK(r.promote_min() == 2);
    CHECK(r.prefill_stream());
    r.check_invariants();
    CHECK(throws([&] { r.set_active_slots(400); }));   // elastic window incompatible with probation slots
    std::puts("env/sizing: XE_QWEN4_PREFILL_STREAM fail-closed, probation carve leaves the policy minimum");
}

// Helper: route one layer's distinct expert list through decode P<=64 chunks. The token clock must advance by the
// step's row count between calls (the engine passes the sequence token clock), otherwise stamps go backwards.
static void warm_decode_experts(MoeResidency& r, Model& m, int layer, const std::vector<int>& experts, int top_k,
                                uint64_t& clock) {
    int idx = 0;
    while (idx < (int)experts.size()) {
        int32_t ids[64];
        int P = 0;
        while (P < 64 && idx < (int)experts.size()) ids[P++] = experts[(size_t)idx++];
        while (P % top_k != 0) ids[P++] = ids[0];
        const int rows = P / top_k;
        const auto plan = r.route_decode(layer, ids, P, top_k, clock);
        m.apply_decode(layer, ids, nullptr, P, top_k, plan);
        clock += (uint64_t)rows;
    }
}

// Zero-Belady prefill tail-streaming: a warm decode set survives a long prefill chunk, the prompt tail stays resident,
// and the legacy (stream=false) planner loses the warm working set on the same trace (rollback control).
static void test_prefill_zero_belady() {
    const int L = 4, E = 256, W = 16, S = 512, top_k = 8;
    const int prob = qwen4_prob_slots(L, S, W, true, true);
    CHECK(prob == 32);

    // Long prefill trace: 230 distinct experts (20..249), disjoint from the warm set 0..15.
    const int M = 600, P = M * top_k;
    std::vector<int32_t> pre_ids((size_t)P);
    for (int t = 0; t < M; ++t)
        for (int k = 0; k < top_k; ++k) pre_ids[(size_t)t * top_k + k] = 20 + (t * top_k + k) % 230;

    auto run = [&](bool stream, int& warm_kept, uint64_t& pre_streamed, uint64_t& pre_tail_kept, uint64_t& warm_evicted,
                   uint64_t& hot_miss_after) {
        MoeResidency r(L, E, S, W, true, -1, false, stream ? prob : 0, stream, stream ? 2 : 0);
        Model m(L, E, S);
        const std::vector<int> warm = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        // Warm decode on layer 0 (2 passes so the LFU table has accepted hits).
        uint64_t clock = 0;
        warm_decode_experts(r, m, 0, warm, top_k, clock);
        warm_decode_experts(r, m, 0, warm, top_k, clock);
        const std::vector<int32_t> kept_slots(warm.size());
        for (size_t i = 0; i < warm.size(); ++i) {
            CHECK(r.slot_of(0, warm[i]) >= 0);
            CHECK(r.hit_freq(0, warm[i]) >= 2);
        }
        std::vector<int> slots;
        for (int e : warm) slots.push_back(r.slot_of(0, e));
        const uint64_t pre_clock = clock + 100;
        const auto s0 = r.stats();
        const auto plan = r.plan_prefill(0, pre_ids.data(), P, top_k, pre_clock);
        m.apply_prefill(0, pre_ids.data(), M, top_k, plan);
        r.check_invariants();
        warm_kept = 0;
        for (size_t i = 0; i < warm.size(); ++i) if (r.slot_of(0, warm[i]) == slots[i]) ++warm_kept;
        pre_streamed = r.stats().pre_streamed - s0.pre_streamed;
        pre_tail_kept = r.stats().pre_tail_kept - s0.pre_tail_kept;
        warm_evicted = r.stats().pre_warm_evicted - s0.pre_warm_evicted;
        // Decode of the warm set after the chunk: no loads if all slots survived.
        int32_t ids[64];
        for (int p = 0; p < 64; ++p) ids[p] = warm[(size_t)(p % warm.size())];
        const auto after = r.route_decode(0, ids, 64, top_k, pre_clock + (uint64_t)M);
        m.apply_decode(0, ids, nullptr, 64, top_k, after);
        r.check_invariants();
        hot_miss_after = after.loads.size();
    };

    int warm_kept_s = 0, warm_kept_l = 0;
    uint64_t streamed_s = 0, tail_s = 0, wev_s = 0, miss_s = 0;
    uint64_t streamed_l = 0, tail_l = 0, wev_l = 0, miss_l = 0;
    run(true, warm_kept_s, streamed_s, tail_s, wev_s, miss_s);
    run(false, warm_kept_l, streamed_l, tail_l, wev_l, miss_l);
    CHECK(warm_kept_s == 16);
    CHECK(wev_s == 0);
    CHECK(miss_s == 0);
    CHECK(tail_s > 0);            // free-slot misses kept at the prompt tail when quota has room
    CHECK(streamed_s == 0);       // no reason to touch the probation window while persistent slots are free
    // Legacy control: same trace, LRU planner evicts warm residents when trimming to the layer quota.
    CHECK(warm_kept_l < 16);
    CHECK(miss_l > 0);
    std::printf("prefill zero-Belady: streaming kept %d/16 warm (tail kept %llu, warm evict %llu, post misses %llu) vs legacy %d/16 (post misses %llu)\n",
                warm_kept_s, (unsigned long long)tail_s, (unsigned long long)wev_s, (unsigned long long)miss_s,
                warm_kept_l, (unsigned long long)miss_l);
}

// When every persistent slot is occupied, prefill misses stream through the probation window (two ping-pong banks),
// replacing zero persistent residents and keeping every warm entry (and the four-layer slab invariants).
static void test_prefill_probation_stream_no_eviction() {
    const int L = 4, E = 256, W = 16, S = 512, top_k = 8;
    const int prob = qwen4_prob_slots(L, S, W, true, true);
    CHECK(prob == 32);
    MoeResidency r(L, E, S, W, true, -1, false, prob, true, 2);
    Model m(L, E, S);
    // Fill every persistent slot (480) with distinct residents across the 4 layers (120 each).
    uint64_t clock = 0;
    for (int l = 0; l < L; ++l) {
        std::vector<int> ex;
        for (int e = 0; e < 120; ++e) ex.push_back(e);
        warm_decode_experts(r, m, l, ex, top_k, clock);
    }
    CHECK(r.free_count() == 0);
    CHECK(r.owned(0) == 120);
    std::vector<int> before_slots((size_t)E, -1);
    for (int e = 0; e < 120; ++e) before_slots[(size_t)e] = r.slot_of(0, e);
    // Layer 0 prefill routes 100 new experts (120..219): 16 per wave at most, so each parity bank (16 slots) holds one.
    const int M = 200, P = M * top_k;
    std::vector<int32_t> pre_ids((size_t)P);
    for (int t = 0; t < M; ++t)
        for (int k = 0; k < top_k; ++k) pre_ids[(size_t)t * top_k + k] = 120 + (t * top_k + k) % 100;
    const auto s0 = r.stats();
    const auto plan = r.plan_prefill(0, pre_ids.data(), P, top_k, clock + 1000);
    m.apply_prefill(0, pre_ids.data(), M, top_k, plan);
    r.check_invariants();
    CHECK(r.stats().pre_warm_evicted - s0.pre_warm_evicted == 0);
    CHECK(r.stats().pre_same_slot - s0.pre_same_slot == 0);
    CHECK(r.stats().pre_streamed - s0.pre_streamed > 0);
    CHECK(r.stats().pre_tail_kept - s0.pre_tail_kept == 0);
    int kept = 0;
    for (int e = 0; e < 120; ++e) if (r.slot_of(0, e) == before_slots[(size_t)e]) ++kept;
    CHECK(kept == 120);
    // Probation slots live outside the persistent pool; bank reuse two waves later carries the fence of its reader.
    bool seen_prob[64] = {false};
    bool any_prob = false;
    for (size_t w = 1; w < plan.waves.size(); ++w) {
        const auto& wv = plan.waves[w];
        for (size_t i = 0; i < wv.slots.size(); ++i) {
            const int s = wv.slots[i];
            if (s < r.persistent_slots()) continue;
            any_prob = true;
            const int pidx = s - r.persistent_slots();
            CHECK(pidx < r.probation_slots());
            if (seen_prob[pidx]) CHECK(wv.fence >= (int)w - 2);
            seen_prob[pidx] = true;
        }
    }
    CHECK(any_prob);
    std::printf("prefill probation stream: 100 misses streamed (%llu) with 0 warm evictions, %d/120 residents untouched\n",
                (unsigned long long)(r.stats().pre_streamed - s0.pre_streamed), kept);
}

// Decode/verify LFU victim gate and accepted-row-only route journal.
static void test_lfu_gate_and_journal() {
    const int L = 4, E = 64, W = 16, S = 160, top_k = 8;
    const int prob = qwen4_prob_slots(L, S, W, true, true);
    CHECK(prob == 0);   // S at the global policy minimum: the gate must work without a probation window
    MoeResidency r(L, E, S, W, true, -1, false, 0, true, 2);
    Model m(L, E, S);
    // Fill all 160 persistent slots: 40 distinct experts per layer.
    uint64_t clock = 0;
    for (int l = 0; l < L; ++l) {
        std::vector<int> ex;
        for (int e = 0; e < 40; ++e) ex.push_back(e);
        warm_decode_experts(r, m, l, ex, top_k, clock);
    }
    CHECK(r.free_count() == 0);
    // Hot 100-hit resident (layer 0 expert 0) vs cold 1-hit residents.
    for (int i = 0; i < 99; ++i) r.note_hit_key(0 * E + 0);
    CHECK(r.hit_freq(0, 0) >= 100);
    const int hot_slot = r.slot_of(0, 0);
    // A first-hit miss (f_after = 1 < promote_min 2) falls back to the LFU victim: coldest first, never the hot resident.
    for (int e = 40; e < 50; ++e) {
        int32_t ids[16];
        ids[0] = r.slot_of(0, 0) >= 0 ? 0 : 0;   // keep the hot resident recorded; route it every step (hit)
        for (int k = 1; k < top_k; ++k) ids[k] = 1 + (k - 1);   // cold hits
        int32_t ids2[16];
        for (int k = 0; k < top_k; ++k) ids2[k] = (k == 0) ? e : 0;   // row 1: miss + hot hit
        int32_t P16[16];
        for (int k = 0; k < 8; ++k) { P16[k] = ids[k]; P16[8 + k] = ids2[k]; }
        const auto plan = r.route_decode(0, P16, 16, top_k, clock + 1000 + (uint64_t)e * 8);
        m.apply_decode(0, P16, nullptr, 16, top_k, plan);
        r.check_invariants();
        CHECK(r.slot_of(0, 0) == hot_slot);
        CHECK(r.hit_freq(0, 0) >= 100);
    }
    CHECK(r.stats().dec_lfu_evictions >= 10);

    // Verify-style route (count_hits = false): a journal entry with the row bitmask, no durable freq change, and
    // accepted-row commit through note_hit_key semantics.
    r.seed_freq(0, 20, 50);   // resident cold expert with a seeded history
    r.journal_begin();
    const uint16_t f_before = r.hit_freq(0, 0);
    int32_t vid[16];
    for (int k = 0; k < 8; ++k) vid[k] = 0;
    for (int k = 0; k < 8; ++k) vid[8 + k] = 0;
    const auto vplan = r.route_decode(0, vid, 16, top_k, clock + 2000, /*count_hits=*/false);
    m.apply_decode(0, vid, nullptr, 16, top_k, vplan);
    CHECK(r.hit_freq(0, 0) == f_before);                     // rejected rows never inflate the durable table
    CHECK(r.journal_entries().size() == 1);
    CHECK(r.journal_entries()[0].key == 0);
    CHECK(r.journal_entries()[0].rows == 0x3u);              // both verify rows routed expert 0
    r.journal_clear();
    CHECK(r.journal_entries().empty());
    // Commit only row 0 of the journal: accepted bits increment durable frequency.
    r.journal_begin();
    const auto vplan2 = r.route_decode(0, vid, 16, top_k, clock + 2010, /*count_hits=*/false);
    m.apply_decode(0, vid, nullptr, 16, top_k, vplan2);
    const uint16_t fb = r.hit_freq(0, 0);
    for (const auto& h : r.journal_entries()) {
        if ((h.rows & 0x1u) != 0) r.note_hit_key(h.key);
    }
    r.journal_clear();
    CHECK(r.hit_freq(0, 0) == (uint16_t)(fb + 1));

    // Verify-style journal also works with merged multi-row masks for several experts and a partial accepted mask.
    r.journal_begin();
    int32_t mid[16];
    for (int k = 0; k < 8; ++k) mid[k] = 3;
    for (int k = 0; k < 8; ++k) mid[8 + k] = 4;
    const auto jp = r.route_decode(0, mid, 16, top_k, clock + 2020, /*count_hits=*/false);
    m.apply_decode(0, mid, nullptr, 16, top_k, jp);
    CHECK(r.journal_entries().size() == 2);
    for (const auto& h : r.journal_entries()) CHECK(h.rows == 0x1u || h.rows == 0x2u);
    r.journal_clear();
    r.check_invariants();
    std::puts("LFU victim gate: 1-hit misses never evict a 100-hit resident; route journal commits accepted rows only");
}

// Decode/verify probation streaming: with a probation window, a cold verify miss takes a probation slot and evicts nothing.
static void test_decode_probation_no_evict() {
    const int L = 4, E = 256, W = 16, S = 512, top_k = 8;
    const int prob = qwen4_prob_slots(L, S, W, true, true);
    CHECK(prob == 32);
    MoeResidency r(L, E, S, W, true, -1, false, prob, true, 2);
    Model m(L, E, S);
    uint64_t clock = 0;
    for (int l = 0; l < L; ++l) {
        std::vector<int> ex;
        for (int e = 0; e < 120; ++e) ex.push_back(e);
        warm_decode_experts(r, m, l, ex, top_k, clock);
    }
    CHECK(r.free_count() == 0);
    std::vector<int> beats((size_t)E, -1);
    for (int e = 0; e < 120; ++e) beats[(size_t)e] = r.slot_of(0, e);
    const uint64_t s0 = r.stats().dec_streamed;
    int32_t ids[16];
    for (int k = 0; k < 8; ++k) ids[k] = 250;   // cold verify miss (never seen, f = 0 < promote_min 2)
    for (int k = 0; k < 8; ++k) ids[8 + k] = 3; // warm hit
    const auto plan = r.route_decode(0, ids, 16, top_k, clock + 500, /*count_hits=*/false);
    m.apply_decode(0, ids, nullptr, 16, top_k, plan);
    r.check_invariants();
    CHECK(r.free_count() == 0);
    CHECK(r.stats().dec_streamed - s0 == 1);
    CHECK(r.slot_of(0, 250) < 0);                              // not promoted into the persistent pool
    const int streamed_slot = plan.slot_ids[0];
    CHECK(streamed_slot >= r.persistent_slots());              // probation slot in the slab tail
    for (int e = 0; e < 120; ++e) CHECK(r.slot_of(0, e) == beats[(size_t)e]);
    std::puts("decode probation stream: cold verify miss streams through a probation slot with zero persistent evictions");
}

// Reject-proof Tier-2 host admission: a full host tier streams a cold verify expert through the bounce ring instead
// of evicting a mapped RAM resident.
struct TierShard {
    std::string path;
    std::vector<uint8_t> bytes;
    std::vector<std::vector<MoeColdRow>> cold;
    int L = 1, E = 8, T = 2;
};

static TierShard make_tier_shard(const std::string& dir, int L, int E, std::vector<size_t> per_expert, uint64_t first_off) {
    TierShard s;
    s.L = L; s.E = E; s.T = (int)per_expert.size();
    s.path = dir + "/xe_qwen4_stream_test_shard.bin";
    uint64_t off = first_off;
    s.cold.assign((size_t)L, {});
    for (int l = 0; l < L; ++l)
        for (int t = 0; t < s.T; ++t) {
            s.cold[(size_t)l].push_back({0, off, per_expert[(size_t)t]});
            off += (uint64_t)E * per_expert[(size_t)t] + 40;
        }
    s.bytes.resize((size_t)off);
    std::mt19937_64 rng(23);
    for (auto& b : s.bytes) b = (uint8_t)rng();
    std::ofstream(s.path, std::ios::binary).write(reinterpret_cast<const char*>(s.bytes.data()), (std::streamsize)s.bytes.size());
    return s;
}

static uint8_t* tier_heap_alloc(size_t n) {
    void* p = nullptr;
    CHECK(posix_memalign(&p, kMoeIoAlign, n) == 0);
    std::memset(p, 0xA5, n);
    return static_cast<uint8_t*>(p);
}

static void check_tier_expert(const TierShard& sh, int layer, int e, const uint8_t* const* src) {
    for (int t = 0; t < sh.T; ++t) {
        const auto& row = sh.cold[(size_t)layer][(size_t)t];
        const uint64_t off = row.base_off + (uint64_t)e * row.per_expert;
        CHECK(std::memcmp(src[t], sh.bytes.data() + off, row.per_expert) == 0);
    }
}

static void test_reject_proof_host_admission(const std::string& dir) {
    TierShard sh = make_tier_shard(dir, 1, 8, {4096, 8192}, 777);
    MoeTierStore st(8, sh.cold, {sh.path}, /*host_slots=*/4, /*ring_slots=*/8, tier_heap_alloc, nullptr, 2, "buffered");
    const int warm_ex[4] = {0, 1, 2, 3};
    std::vector<const uint8_t*> out(4 * (size_t)sh.T);
    MoeIoPlan io;
    // Accepted decode fills the 4 host slots and raises their durable LFU frequency.
    st.prepare_decode(0, warm_ex, 4, out.data(), io, /*count_hits=*/true);
    st.run_decode_io(io, 0, 4);
    std::vector<const uint8_t*> warm_out(4 * (size_t)sh.T);
    st.prepare_decode(0, warm_ex, 4, warm_out.data(), io, /*count_hits=*/true);
    CHECK(io.n_t3 == 0);
    CHECK(st.host().resident() == 4);
    for (int e = 0; e < 4; ++e) CHECK(st.host().lookup(e) >= 0);
    for (int e = 0; e < 4; ++e) CHECK(st.host_hit_freq(e) >= 2);

    // Verify-style wave of 3 cold experts with a full host tier: none may evict a mapped resident.
    const int cold_ex[3] = {4, 5, 6};
    std::vector<const uint8_t*> cold_out(3 * (size_t)sh.T);
    MoeIoPlan vio;
    st.prepare_decode(0, cold_ex, 3, cold_out.data(), vio, /*count_hits=*/false);
    CHECK(vio.uses_ring);
    CHECK(!vio.host_mutated);
    CHECK(vio.n_t3 == 3);
    for (int e = 0; e < 4; ++e) CHECK(st.host().lookup(e) >= 0);
    CHECK(st.host().resident() == 4);
    for (int e = 4; e < 7; ++e) CHECK(st.host().lookup(e) < 0);
    for (int e = 0; e < 4; ++e) CHECK(st.host_hit_freq(e) == 2);   // rejected verify rows did not inflate host freq
    st.run_decode_io(vio, 0, 3);
    for (int i = 0; i < 3; ++i) check_tier_expert(sh, 0, cold_ex[i], &cold_out[(size_t)i * sh.T]);
    st.host().check_invariants();
    std::remove(sh.path.c_str());
    std::puts("reject-proof host admission: cold verify misses stream through the bounce ring, 4/4 RAM residents kept");
}

int main() {
    test_env_and_sizing();
    test_prefill_zero_belady();
    test_prefill_probation_stream_no_eviction();
    test_lfu_gate_and_journal();
    test_decode_probation_no_evict();
    const char* d = std::getenv("XE_TIER_TEST_DIR");
    const std::string dir = d && *d ? d : ".";
    test_reject_proof_host_admission(dir);
    std::puts("QWEN4-MOE-STREAM-PASS");
    return 0;
}
