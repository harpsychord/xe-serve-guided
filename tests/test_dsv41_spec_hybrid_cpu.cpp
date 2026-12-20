// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for the DeepSeek-V4.1 hybrid drafters (src/dsv41_spec_hybrid.hpp): SoloSpec echo memory with token
// recycling and the Jacobi carry, suffix / echo tail extension after a DSpark proposal, and the run_dsv41_session()
// priority order. Header-only, no GPU.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_dsv41_spec_hybrid_cpu.cpp
//
//   T1 switches (XE_DSV41_SUFFIX_HYBRID / XE_DSV41_SOLOSPEC_EXT) fail closed
//   T2 echo memory: prompt n-grams, longest order wins, newest answer replaces, min_order, reads change nothing
//   T3 learn_pass: rejected verify rows are learned (recycling) and the carry leads a recycled chain
//   T4 tail extension: suffix match over [tok, drafts], echo fallback, cap, no match -> nothing
//   T5 long match and recycling thresholds (> one block, >= 3 tokens)
//   T6 the whole decode loop on a toy target (greedy): every priority path, emitted stream == serial greedy (ndiff = 0),
//      and the hybrid paths raise tokens per verify step
#include "dsv41_spec_hybrid.hpp"

#include <cstdint>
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

int main() {
    std::printf("T1 switches\n");
    {
        CHECK(ds_env_switch("X", nullptr, true) && !ds_env_switch("X", nullptr, false), "unset keeps the default");
        CHECK(ds_env_switch("X", "", true), "empty keeps the default");
        CHECK(!ds_env_switch("X", "0", true) && ds_env_switch("X", "1", false), "0 / 1");
        for (const char* bad : {"2", "true", "on", " 1", "01"})
            CHECK(throws([&] { ds_env_switch("XE_DSV41_SOLOSPEC_EXT", bad, true); }), "'%s' must fail closed", bad);
    }

    std::printf("T2 echo memory\n");
    {
        DsEchoMemory m;
        const std::vector<int> prompt = {10, 11, 12, 13, 14, 15, 10, 11, 12};
        m.ingest_prompt(prompt.data(), (int)prompt.size());
        // tail ... 10 11 12: the prompt continues 12 -> 13 -> 14 -> 15 -> 10
        const int none = 0;
        DsEchoMemory::Chain ch = m.propose(&none, 0, 5, 1, false);
        CHECK(ch.n == 5 && ch.tok[0] == 13 && ch.tok[1] == 14 && ch.tok[2] == 15 && ch.tok[3] == 10 && ch.tok[4] == 11,
              "prompt copy (n=%d first=%d)", ch.n, ch.tok[0]);
        CHECK(ch.min_order >= 3, "the copy comes from long contexts (min order %d)", ch.min_order);
        // a context the memory never saw with order >= 3
        const int odd[3] = {77, 78, 79};
        CHECK(m.propose(odd, 3, 5, 3, false).n == 0, "unseen context of order 3: nothing");
        // newest answer replaces: teach 12 13 -> 99 via a serial row
        DsEchoMemory n;
        const std::vector<int> p2 = {1, 2, 3, 4, 1, 2, 3};
        n.ingest_prompt(p2.data(), (int)p2.size());
        CHECK(n.propose(&none, 0, 1, 1, false).tok[0] == 4, "1 2 3 -> 4 from the prompt");
        n.learn_serial(/*tok=*/4, /*target=*/42);   // context ... 1 2 3 4 -> 42
        const int four = 4;
        CHECK(n.propose(&four, 1, 1, 1, false).tok[0] == 42, "a learned row answers its context");
        // reads change nothing
        const DsEchoMemory::Chain a = m.propose(&none, 0, 8, 1, false), b = m.propose(&none, 0, 8, 1, false);
        CHECK(a.n == b.n && a.tok == b.tok, "propose is read-only");
        CHECK(m.propose(&none, 0, 100, 1, false).n <= kDsDsparkMaxK, "capped at 15");
    }

    std::printf("T3 recycling and carry\n");
    {
        DsEchoMemory m;
        const std::vector<int> prompt = {5, 6, 7, 8};
        m.ingest_prompt(prompt.data(), (int)prompt.size());
        // verify pass: in = [9, 20, 21, 22] (pending 9, drafts 20 21 22); the target said 30 after 9, so draft 20 was
        // rejected; rows after it still answered their (wrong) contexts with 31 and 32.
        const int in[4] = {9, 20, 21, 22};
        const int tgt[4] = {30, 31, 32, 33};
        m.learn_pass(in, 4, tgt);
        const int ctx_rej[2] = {9, 20};
        CHECK(m.propose(ctx_rej, 2, 1, 1, false).tok[0] == 31, "a rejected row's answer is recycled");
        const int ctx_acc = 9;
        CHECK(m.propose(&ctx_acc, 1, 1, 1, false).tok[0] == 30, "the accepted row's answer");
        // commit the accepted path and set the carry (row after the rejected draft)
        m.commit(9);
        m.set_carry(tgt[1]);
        CHECK(m.carry() == 31, "carry");
        // next pending token 30: no context of order >= 3 knows "7 8 9 30", the carry may lead
        const int pend = 30;
        DsEchoMemory::Chain ch = m.propose(&pend, 1, 4, 3, true);
        CHECK(ch.n >= 1 && ch.carry && ch.tok[0] == 31, "the carry leads when no long context matches");
        CHECK(m.propose(&pend, 1, 4, 3, false).n == 0, "without the carry: nothing");
        m.set_carry(-1);
        CHECK(m.propose(&pend, 1, 4, 3, true).n == 0, "no carry: nothing");
    }

    std::printf("T4 tail extension\n");
    {
        SuffixDrafter suf(3, 6);
        const std::vector<int> stream = {1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 51, 52};
        suf.ingest(stream.data(), stream.size());
        int out[kDsDsparkMaxK];
        DsDraftSrc src = DsDraftSrc::DSpark;
        // pending 3, DSpark drafted 4 5: [.. 3 4 5] matches the stream, continues 6 7 8 9 50 51 52
        const int drafts[2] = {4, 5};
        int n = ds_hybrid_tail_extend(&suf, nullptr, 3, drafts, 2, 4, out, src);
        CHECK(n == 4 && out[0] == 6 && out[3] == 9 && src == DsDraftSrc::Suffix, "suffix extension (n=%d)", n);
        n = ds_hybrid_tail_extend(&suf, nullptr, 3, drafts, 2, 0, out, src);
        CHECK(n == 0, "cap 0: nothing");
        const int bad[2] = {4, 77};
        CHECK(ds_hybrid_tail_extend(&suf, nullptr, 3, bad, 2, 4, out, src) == 0, "no 3-token match: nothing");
        // echo fallback
        DsEchoMemory m;
        m.ingest_prompt(stream.data(), (int)stream.size());
        n = ds_hybrid_tail_extend(nullptr, &m, 3, drafts, 2, 3, out, src);
        CHECK(n == 3 && out[0] == 6 && src == DsDraftSrc::Echo, "echo extension (n=%d)", n);
        CHECK(ds_hybrid_tail_extend(nullptr, nullptr, 3, drafts, 2, 3, out, src) == 0, "no drafters: nothing");
    }

    std::printf("T5 long match and recycling thresholds\n");
    {
        SuffixDrafter suf(3, 6);
        std::vector<int> stream;
        for (int r = 0; r < 3; ++r) for (int t = 100; t < 120; ++t) stream.push_back(t);
        stream.push_back(100);
        stream.push_back(101);
        stream.push_back(102);
        suf.ingest(stream.data(), stream.size());
        int out[kDsDsparkMaxK];
        DsDraftSrc src = DsDraftSrc::DSpark;
        // pending 103 after 100 101 102: a long repeat
        int n = ds_hybrid_long_match(&suf, nullptr, 103, 15, 5, out, src);
        CHECK(n == 15 && out[0] == 104 && src == DsDraftSrc::Suffix, "suffix long match (n=%d)", n);
        CHECK(ds_hybrid_long_match(&suf, nullptr, 103, 5, 5, out, src) == 0, "cap <= one block: DSpark drafts");
        DsEchoMemory m;
        m.ingest_prompt(stream.data(), (int)stream.size());
        n = ds_hybrid_long_match(nullptr, &m, 103, 12, 5, out, src);
        CHECK(n == 12 && out[0] == 104 && src == DsDraftSrc::Echo, "echo long match (n=%d)", n);
        DsEchoMemory e;
        const std::vector<int> shortp = {1, 2, 3};
        e.ingest_prompt(shortp.data(), (int)shortp.size());
        CHECK(ds_hybrid_long_match(nullptr, &e, 4, 15, 5, out, src) == 0, "no long context: nothing");
        CHECK(ds_hybrid_recycle(&m, 103, 15, out) >= 3, "recycling takes chains of >= 3");
        CHECK(ds_hybrid_recycle(&e, 4, 15, out) == 0, "recycling never takes a chain shorter than 3");
        CHECK(ds_hybrid_recycle(nullptr, 4, 15, out) == 0, "no memory: nothing");
    }

    std::printf("T6 decode loop on a toy target (greedy)\n");
    {
        // Toy target with copyable structure: a periodic motif with occasional deterministic deviations.
        auto target = [](const std::vector<int>& ctx) {
            const int n = (int)ctx.size();
            const int a = ctx[(size_t)n - 1], b = ctx[(size_t)n - 2];
            if (((uint32_t)a * 31u + (uint32_t)b * 17u) % 11u == 0u) return (a * 7 + 3) % 64;
            return (a + 1) % 24;
        };
        const std::vector<int> prompt = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        std::vector<int> serial = prompt;
        for (int i = 0; i < 600; ++i) serial.push_back(target(serial));
        double tps[2] = {0, 0};
        int seen_long = 0, seen_ext = 0, seen_rec = 0;
        for (int hybrid = 0; hybrid < 2; ++hybrid) {
            std::mt19937 r(11u);
            std::uniform_real_distribution<double> u(0.0, 1.0);
            SuffixDrafter suf(3, 6);
            DsEchoMemory echo;
            suf.ingest(prompt.data(), prompt.size() - 1);
            echo.ingest_prompt(prompt.data(), (int)prompt.size() - 1);
            std::vector<int> out(prompt.begin(), prompt.end());   // out.back() is the pending token
            int steps = 0;
            const int B = 5;
            while (out.size() < serial.size()) {
                const int tok = out.back();
                std::vector<int> drafts;
                int hyb[kDsDsparkMaxK];
                DsDraftSrc src = DsDraftSrc::DSpark;
                const int k_cap = 15;
                int n = hybrid ? ds_hybrid_long_match(&suf, &echo, tok, k_cap, B, hyb, src) : 0;
                if (n > 0) {
                    drafts.assign(hyb, hyb + n);
                    ++seen_long;
                } else {
                    // fake DSpark: copies the target with 30% noise; the gate stops at a low-confidence token
                    std::vector<int> ctx = out;
                    bool stopped = false;
                    for (int i = 0; i < B; ++i) {
                        const int t = target(ctx);
                        const double x = u(r);
                        if (x < 0.12 && i >= 1) { stopped = true; break; }   // gate refuses
                        const int d = x < 0.3 ? (t + 5) % 64 : t;
                        drafts.push_back(d);
                        ctx.push_back(d);
                    }
                    if (hybrid && !stopped && (int)drafts.size() < k_cap) {
                        const int m = ds_hybrid_tail_extend(&suf, &echo, tok, drafts.data(), (int)drafts.size(),
                                                            k_cap - (int)drafts.size(), hyb, src);
                        for (int j = 0; j < m; ++j) drafts.push_back(hyb[j]);
                        if (m > 0) ++seen_ext;
                    } else if (hybrid && stopped && drafts.size() < 2) {
                        const int m = ds_hybrid_recycle(&echo, tok, k_cap, hyb);
                        if (m > 0) {
                            const int keep = (drafts.size() == 1 && hyb[0] == drafts[0]) ? 1 : 0;
                            drafts.resize((size_t)keep);
                            for (int j = keep; j < m; ++j) drafts.push_back(hyb[j]);
                            ++seen_rec;
                        }
                    }
                }
                // verify: rows over [tok, drafts...]
                std::vector<int> in{tok};
                for (int d : drafts) in.push_back(d);
                std::vector<int> row_tgt;
                std::vector<int> ctx = out;
                for (size_t j = 0; j < in.size(); ++j) {
                    if (j > 0) ctx.push_back(in[j]);
                    row_tgt.push_back(target(ctx));
                }
                int acc = 0;
                while (acc < (int)drafts.size() && row_tgt[(size_t)acc] == drafts[(size_t)acc]) ++acc;
                const bool rejected = acc < (int)drafts.size();
                const int next = row_tgt[(size_t)acc];
                // feed history: the pending token and the accepted drafts become committed
                if (hybrid) {
                    echo.learn_pass(in.data(), (int)in.size(), row_tgt.data());
                    echo.commit(tok);
                    for (int j = 0; j < acc; ++j) echo.commit(drafts[(size_t)j]);
                    echo.set_carry(rejected && acc + 1 <= (int)drafts.size() ? row_tgt[(size_t)acc + 1] : -1);
                }
                suf.ingest(&tok, 1);
                if (acc > 0) suf.ingest(drafts.data(), (size_t)acc);
                for (int j = 0; j < acc; ++j) out.push_back(drafts[(size_t)j]);
                out.push_back(next);
                ++steps;
            }
            out.resize(serial.size());
            CHECK(out == serial, "hybrid=%d: emitted stream equals serial greedy", hybrid);
            tps[hybrid] = (double)(serial.size() - prompt.size()) / steps;
        }
        std::printf("  tokens per step: DSpark alone %.2f, hybrid %.2f (long %d, ext %d, recycle %d)\n", tps[0], tps[1],
                    seen_long, seen_ext, seen_rec);
        CHECK(seen_long > 0 && seen_ext > 0, "the long-match and extension paths ran");
        CHECK(tps[1] > tps[0], "the hybrid drafters raise tokens per step");
    }

    std::printf("T7 offloaded hybrid verify-row cap\n");
    {
        // Offloaded routed experts: one DSpark block worth of drafts (S <= 1 + dspark_k) unless explicitly raised.
        const int cap = 16;
        CHECK(ds_solo_max_verify(true, 5, cap, nullptr) == 5, "offload caps S_verify at 1 + dspark_k = 6");
        CHECK(ds_solo_max_verify(true, 5, cap, "") == 5, "empty env keeps the offload cap");
        CHECK(ds_solo_max_verify(true, 3, cap, nullptr) == 3, "offload cap tracks dspark_k");
        CHECK(ds_solo_max_verify(true, 5, cap, "12") == 11, "XE_DSV41_SOLOSPEC_MAX_VERIFY=12 raises the cap");
        CHECK(ds_solo_max_verify(true, 5, cap, "1") == 0, "an explicit 1 allows no drafts");
        CHECK(ds_solo_max_verify(false, 5, cap, nullptr) == 15, "resident experts keep the full verify budget");
        CHECK(ds_solo_max_verify(true, 15, cap, nullptr) == 15, "offload cap never exceeds the budget");
        for (const char* bad : {"0", "17", "-1", "abc", " 6", "6x"})
            CHECK(throws([&] { ds_solo_max_verify(true, 5, cap, bad); }), "'%s' must fail closed", bad);
        // End-to-end: an offloaded step's drafters are capped at dspark_k even when history allows more.
        SuffixDrafter suf(3, 6);
        DsEchoMemory mem;
        std::vector<int> stream;
        for (int i = 0; i < 12; ++i) stream.push_back((i * 7 + 3) % 101);
        suf.ingest(stream.data(), stream.size());
        mem.ingest_prompt(stream.data(), stream.size());
        int out[kDsDsparkMaxK];
        DsDraftSrc src = DsDraftSrc::DSpark;
        const int tok = stream[5];
        const int k_cap = ds_solo_max_verify(true, 5, cap, nullptr);   // 5 drafts -> S <= 6
        const int n = ds_hybrid_long_match(&suf, &mem, tok, k_cap, /*block=*/3, out, src);
        CHECK(n <= k_cap, "long match respects the offload cap (%d <= %d)", n, k_cap);
    }

    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
