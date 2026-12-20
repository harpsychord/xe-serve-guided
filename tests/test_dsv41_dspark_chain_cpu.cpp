// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for chained DSpark blocks (XE_DSPARK_CHAIN, src/dsv41_spec_hybrid.hpp) and the --dspark 0..15 range: no GPU.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_dsv41_dspark_chain_cpu.cpp src/deepseek_v41_model.cpp
//       src/deepseek_v41_engram.cpp src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread
//
// The proposal loop below is the one DeepseekV41Model::dspark_propose() runs: block 0 drafts min(k, B) tokens under the
// confidence gate; while a block was drafted whole and the running acceptance product holds, the next block drafts
// up to B more. Every drafted token is still verified by the target, so the chain changes how many rows a step
// verifies, never the emitted tokens.
//   T1 --dspark range and XE_DSPARK_CHAIN / XE_DSPARK_CHAIN_CUM parsing (fail closed)
//   T2 ds_dspark_chain_next: full blocks only, the cumulative threshold, unknown confidence, context end, window, cap 15
//   T3 chain off (k <= B or XE_DSPARK_CHAIN=0) drafts exactly what the single-block gate drafts
//   T4 chain on: block sizes, never more than 15, stops on the first refused token or a low product
//   T5 greedy verify of chained drafts equals serial greedy (ndiff = 0) on a toy target, and raises tokens per step
//   T6 the scratch bound covers the chain's ring backup + draft KV
#include "deepseek_v41_model.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) ++g_pass; else { ++g_fail; std::printf("  FAIL %s:%d %s :: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

template <class F>
static bool throws(F&& f) {
    try { f(); } catch (const std::runtime_error&) { return true; }
    return false;
}

static double logit(double p) { return std::log(p / (1.0 - p)); }

struct Proposal { int drafted = 0, blocks = 0; bool gate_stopped = false; };

// dspark_propose()'s drafting rule over per-draft head logits (lg[i] for draft i, as many as could be drafted).
static Proposal propose(DsConfGate gate, const DsDsparkChain& chain, bool has_conf, int draft_k, int B,
                        const std::vector<double>& lg, int pos_next = 1000, int max_seq = 1 << 20, int window = 128) {
    const bool use_conf = gate.active() && has_conf;
    const bool chain_conf = chain.on && has_conf;
    const bool read_conf = use_conf || chain_conf;
    Proposal p;
    auto rows = [&](int gi0, int n) {
        for (int i = 0; i < n; ++i) {
            const int gi = gi0 + i;
            if (read_conf && (gate.reads(gi) || chain_conf) && !gate.admit(gi, lg.at((size_t)gi))) return false;
            ++p.drafted;
        }
        return true;
    };
    bool ok = rows(0, std::max(1, std::min(draft_k, B)));
    p.blocks = 1;
    while (ok) {
        const int n = ds_dspark_chain_next(chain, draft_k, B, p.blocks, p.drafted, chain_conf, gate.cum, pos_next, max_seq, window);
        if (n <= 0) break;
        ok = rows(p.blocks * B, n);
        ++p.blocks;
    }
    p.gate_stopped = !ok;
    return p;
}

// The single-block rule before chaining (dspark_propose with K_out = min(k, B)).
static int single_block(DsConfGate gate, bool has_conf, int draft_k, int B, const std::vector<double>& lg) {
    const bool use_conf = gate.active() && has_conf;
    int n = 0;
    for (int i = 0; i < std::max(1, std::min(draft_k, B)); ++i) {
        if (use_conf && gate.reads(i) && !gate.admit(i, lg[(size_t)i])) break;
        ++n;
    }
    return n;
}

int main() {
    std::mt19937 rng(20261216u);
    std::uniform_real_distribution<double> ud(-1.0, 5.0);

    std::printf("T1 range and variables\n");
    {
        for (int k : {0, 1, 5, 8, 10, 15}) CHECK(!throws([&] { ds_dspark_check_k(k); }), "--dspark %d is valid", k);
        for (int k : {-1, 16, 100}) CHECK(throws([&] { ds_dspark_check_k(k); }), "--dspark %d must fail closed", k);
        DsDsparkChain c = ds_dspark_chain_resolve(nullptr, nullptr, 10, 5);
        CHECK(c.on && c.min_cum == 0.45f, "default: on above one block, cum 0.45");
        CHECK(!ds_dspark_chain_resolve(nullptr, nullptr, 5, 5).on, "k == B: one block, no chain");
        CHECK(!ds_dspark_chain_resolve("1", nullptr, 3, 5).on, "XE_DSPARK_CHAIN=1 with k <= B: nothing to chain");
        CHECK(!ds_dspark_chain_resolve("0", nullptr, 15, 5).on, "XE_DSPARK_CHAIN=0 is the rollback");
        CHECK(ds_dspark_chain_resolve("", "", 8, 5).on, "empty variables are unset");
        CHECK(ds_dspark_chain_resolve(nullptr, "0.2", 8, 5).min_cum == 0.2f, "XE_DSPARK_CHAIN_CUM");
        for (const char* bad : {"2", "yes", "on", " 1", "-1"})
            CHECK(throws([&] { ds_dspark_chain_resolve(bad, nullptr, 8, 5); }), "XE_DSPARK_CHAIN='%s' must fail closed", bad);
        for (const char* bad : {"x", "-0.1", "1.5", "0.2x", "nan", "inf"})
            CHECK(throws([&] { ds_dspark_chain_resolve(nullptr, bad, 8, 5); }), "XE_DSPARK_CHAIN_CUM='%s' must fail closed", bad);
        CHECK(throws([&] { ds_dspark_chain_resolve(nullptr, "bad", 3, 5); }), "parsed even when the chain is off");
        CHECK(ds_dspark_chain_rows(5) == 15 && ds_dspark_chain_rows(4) == 16 && ds_dspark_chain_rows(7) == 21, "chain rows");
    }

    std::printf("T2 ds_dspark_chain_next\n");
    {
        DsDsparkChain c;
        c.on = true;
        c.min_cum = 0.45f;
        CHECK(ds_dspark_chain_next(c, 10, 5, 1, 5, true, 0.5, 100, 4096, 128) == 5, "second block of 5");
        CHECK(ds_dspark_chain_next(c, 8, 5, 1, 5, true, 0.5, 100, 4096, 128) == 3, "k = 8: 3 more");
        CHECK(ds_dspark_chain_next(c, 15, 5, 2, 10, true, 0.5, 100, 4096, 128) == 5, "third block of 5");
        CHECK(ds_dspark_chain_next(c, 15, 5, 3, 15, true, 0.9, 100, 4096, 128) == 0, "15 drafts: stop");
        CHECK(ds_dspark_chain_next(c, 99, 5, 3, 15, true, 0.9, 100, 4096, 128) == 0, "never more than 15");
        CHECK(ds_dspark_chain_next(c, 10, 5, 1, 4, true, 0.9, 100, 4096, 128) == 0, "a short block (gate stop) ends the chain");
        CHECK(ds_dspark_chain_next(c, 10, 5, 1, 5, true, 0.44, 100, 4096, 128) == 0, "product below the threshold");
        CHECK(ds_dspark_chain_next(c, 10, 5, 1, 5, true, 0.45, 100, 4096, 128) == 5, "product at the threshold continues");
        CHECK(ds_dspark_chain_next(c, 10, 5, 1, 5, false, 1.0, 100, 4096, 128) == 0, "no confidence head: no chain");
        CHECK(ds_dspark_chain_next(c, 10, 5, 1, 5, true, 0.9, 4086, 4096, 128) == 5, "rows end exactly at max_seq");
        CHECK(ds_dspark_chain_next(c, 10, 5, 1, 5, true, 0.9, 4087, 4096, 128) == 0, "rows past max_seq");
        CHECK(ds_dspark_chain_next(c, 10, 5, 1, 5, true, 0.9, 100, 4096, 9) == 0, "window smaller than two blocks");
        DsDsparkChain off;
        CHECK(ds_dspark_chain_next(off, 10, 5, 1, 5, true, 0.9, 100, 4096, 128) == 0, "chain off");
    }

    std::printf("T3 chain off drafts what one block drafts\n");
    {
        bool same = true;
        for (int it = 0; it < 20000; ++it) {
            std::vector<double> lg(15);
            for (double& v : lg) v = ud(rng);
            for (float st : {0.0f, 0.35f, 0.6f}) {
                for (float cm : {0.0f, 0.3f}) {
                    DsConfGate g;
                    g.step_min = st;
                    g.cum_min = cm;
                    for (int k = 1; k <= 5; ++k) {
                        const DsDsparkChain ch = ds_dspark_chain_resolve(nullptr, nullptr, k, 5);
                        same &= propose(g, ch, true, k, 5, lg).drafted == single_block(g, true, k, 5, lg);
                    }
                    const DsDsparkChain off = ds_dspark_chain_resolve("0", nullptr, 15, 5);
                    same &= propose(g, off, true, 15, 5, lg).drafted == single_block(g, true, 15, 5, lg);
                }
            }
        }
        CHECK(same, "k <= B, or XE_DSPARK_CHAIN=0: the draft count of the single-block rule");
    }

    std::printf("T4 chained proposals\n");
    {
        const DsDsparkChain ch = ds_dspark_chain_resolve(nullptr, nullptr, 15, 5);
        DsConfGate step;
        step.step_min = 0.35f;
        // p = 0.97 each: products after 5 / 10 tokens 0.859 / 0.737, both above 0.45 -> 3 blocks, 15 drafts
        Proposal p = propose(step, ch, true, 15, 5, std::vector<double>(15, logit(0.97)));
        CHECK(p.drafted == 15 && p.blocks == 3 && !p.gate_stopped, "confident head: 3 blocks, 15 drafts (got %d / %d)", p.drafted, p.blocks);
        // p = 0.9: 0.59 after 5 (chain), 0.349 after 10 (stop) -> 10 drafts
        p = propose(step, ch, true, 15, 5, std::vector<double>(15, logit(0.9)));
        CHECK(p.drafted == 10 && p.blocks == 2 && !p.gate_stopped, "the product ends the chain on a block boundary (%d)", p.drafted);
        // p = 0.8: 0.33 after 5 -> no chain
        p = propose(step, ch, true, 15, 5, std::vector<double>(15, logit(0.8)));
        CHECK(p.drafted == 5 && p.blocks == 1, "a low product keeps one block (%d)", p.drafted);
        // the step rule refuses draft 7 (p = 0.2) in the second block
        std::vector<double> lg(15, logit(0.98));
        lg[7] = logit(0.2);
        p = propose(step, ch, true, 15, 5, lg);
        CHECK(p.drafted == 7 && p.gate_stopped, "a refused token in a chained block stops there (%d)", p.drafted);
        // without the confidence head nothing chains
        p = propose(step, ch, false, 15, 5, std::vector<double>(15, logit(0.99)));
        CHECK(p.drafted == 5 && p.blocks == 1, "no head: one block");
        // resident experts (gate inactive): the chain still reads the head for its product
        p = propose(DsConfGate{}, ch, true, 12, 5, std::vector<double>(15, logit(0.97)));
        CHECK(p.drafted == 12 && p.blocks == 3, "k = 12: blocks of 5, 5, 2 (%d)", p.drafted);
        bool cap = true, monotone = true;
        for (int it = 0; it < 20000; ++it) {
            std::vector<double> l(15);
            for (double& v : l) v = ud(rng);
            for (int k = 6; k <= 15; ++k) {
                const DsDsparkChain c = ds_dspark_chain_resolve(nullptr, nullptr, k, 5);
                const Proposal q = propose(step, c, true, k, 5, l);
                cap &= q.drafted <= k && q.drafted <= kDsDsparkMaxK;
                monotone &= q.drafted >= single_block(step, true, k, 5, l);
            }
        }
        CHECK(cap, "never more than min(k, 15) drafts");
        CHECK(monotone, "a chain never drafts fewer than one block");
    }

    std::printf("T5 greedy verify of chained drafts is serial greedy\n");
    {
        // Toy target: next = f(last two tokens). The drafter copies the target with a 15% chance of a wrong token.
        auto target = [](int a, int b) { return (int)(((uint32_t)a * 2654435761u + (uint32_t)b * 40503u + 7u) % 97u); };
        std::vector<int> serial{3, 5};
        for (int i = 0; i < 400; ++i) serial.push_back(target(serial[serial.size() - 2], serial.back()));
        double tps[2] = {0, 0};
        for (int chain_on = 0; chain_on < 2; ++chain_on) {
            std::mt19937 r(7u);
            std::uniform_real_distribution<double> u(0.0, 1.0);
            std::vector<int> out{3, 5};
            int steps = 0;
            const int k = chain_on ? 15 : 5;
            const DsDsparkChain ch = ds_dspark_chain_resolve(chain_on ? nullptr : "0", nullptr, k, 5);
            while (out.size() < serial.size()) {
                // draft: copy the target with noise; the head is confident (p = 0.95) where the copy is right
                std::vector<int> ctx = out, drafts;
                std::vector<double> lg;
                for (int i = 0; i < 15; ++i) {
                    const int t = target(ctx[ctx.size() - 2], ctx.back());
                    const bool wrong = u(r) < 0.15;
                    const int d = wrong ? (t + 1) % 97 : t;
                    drafts.push_back(d);
                    lg.push_back(logit(wrong ? 0.4 : 0.95));
                    ctx.push_back(d);
                }
                DsConfGate g;
                g.step_min = 0.35f;
                const Proposal p = propose(g, ch, true, k, 5, lg);
                // verify: greedy rows, accept while equal, then the bonus
                std::vector<int> v = out;
                int acc = 0;
                for (; acc < p.drafted; ++acc) {
                    const int t = target(v[v.size() - 2], v.back());
                    if (t != drafts[(size_t)acc]) break;
                    v.push_back(t);
                }
                v.push_back(target(v[v.size() - 2], v.back()));
                out = v;
                ++steps;
            }
            out.resize(serial.size());
            CHECK(out == serial, "chain=%d: emitted stream equals serial greedy", chain_on);
            tps[chain_on] = (double)(serial.size() - 2) / steps;
        }
        std::printf("  tokens per step: one block %.2f, chained %.2f\n", tps[0], tps[1]);
        CHECK(tps[1] > tps[0], "chaining raises tokens per step on a confident drafter");
    }

    std::printf("T6 scratch bound covers the chain scratch\n");
    {
        DeepseekV41Config c;
        c.H = 4096; c.inter = 2048; c.head_dim = 512; c.n_heads = 64; c.q_lora = 1024; c.o_groups = 8; c.o_lora = 1024;
        c.window = 128; c.idx_heads = 64; c.idx_dim = 128; c.idx_topk = 512; c.hc = 4; c.vocab = 129280; c.E = 256;
        c.top_k = 6; c.dspark_block_size = 5; c.dspark_n_layers = 3; c.dspark_markov_rank = 256;
        c.dspark_target_layers = {1, 2, 3};
        DsScratchParams p;
        p.cfg = &c;
        p.rows = 1;
        p.max_top_k = 6;
        p.max_experts = 256;
        p.exl3_moe = true;
        p.dspark_taps = true;
        const uint64_t without = ds_scratch_bound_bytes(p);
        p.dspark_layers = true;
        const uint64_t with = ds_scratch_bound_bytes(p);
        const uint64_t chain = 2ull * 3 * 15 * 512 * 2;
        CHECK(with >= without + chain, "the DSpark layers' bound includes 2 x 3 x 15 x 512 bf16 chain rows");
    }

    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
