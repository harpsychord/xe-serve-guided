// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free tests of the grouped wo_a prefill planner (src/dsv41_woa_group.hpp):
//  W1 path selection and block geometry (G groups as G resident slab experts, 1:1 pair routing, <= 12 MiB strip cap)
//  W2 actq gather tables + per-block I8/Strip tile tables cover every (row, group) pair exactly once
//  W3 host parity: grouped block execution + group scatter equals the per-group reference bit for bit for both the
//     PreI8 and StripI8 families
#include "../src/dsv41_woa_group.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace xe2;

namespace {

int g_pass = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

constexpr Dsv41MoeLimits kLim{4096, 512, 8};
constexpr Dsv41Exl3PathCfg kCfg{true, true};

void test_geometry() {
    const int G = 8, N = 1024, K = 4096;
    // 4 MiB Strip items: at most 3 fit the 12 MiB cap (12 MiB exactly) inside a 512-row tile budget.
    Dsv41WoaPlan sp;
    check(dsv41_woa_group_plan(512, G, N, K, 4, kCfg, kLim, sp), "512-row wo_a plan accepted");
    check(sp.fam == Dsv41MoeFam::Strip, "512 rows takes StripI8");
    check(sp.tiles.size() == (size_t)G && (int)sp.P == 512 * G, "one tile per group in group-major pair order");
    int covered = 0;
    for (size_t bi = 0; bi < sp.blocks.size(); ++bi) {
        const Dsv41WoaBlock& bl = sp.blocks[bi];
        check(bl.n_items >= 1 && bl.n_items <= 3, "strip block item count");
        check((size_t)bl.n_items * (size_t)N * (size_t)K <= kDsv41MoeStripMaxBytes,
              "strip block bytes <= 12 MiB");
        check(bl.np == bl.n_items * 512 && bl.np <= kLim.max_pairs, "strip block pair budget");
        check(bl.p0 == covered, "contiguous block pair offset");
        covered += bl.np;
    }
    check(covered == sp.P && sp.max_items <= 3 && sp.max_items >= 1, "strip blocks cover P under the byte cap");

    // 128-row PreI8: no strip weight scratch, so all G groups share one pair block.
    Dsv41WoaPlan i8;
    check(dsv41_woa_group_plan(128, G, N, K, 4, kCfg, kLim, i8), "128-row wo_a plan accepted");
    check(i8.fam == Dsv41MoeFam::I8, "128 rows takes PreI8");
    check(i8.blocks.size() == 1 && i8.blocks[0].np == 128 * G && i8.max_items == 0, "prefill I8 block covers all groups");

    // Small row tiles / other families fail closed to the per-slice path.
    Dsv41WoaPlan no;
    check(!dsv41_woa_group_plan(16, G, N, K, 4, kCfg, kLim, no), "16 rows is Dec in the per-slice path");
    check(!dsv41_woa_group_plan(512, G, N, K, 12, kCfg, kLim, no), "b12/FP16 family is not grouped");
    check(!dsv41_woa_group_plan(513, G, N, K, 4, kCfg, kLim, no), "rows above the per-tile cap fail closed");
}

// Runs the grouped block tables' arithmetic in a host model and compares against per-group reference dots.
void test_tables_and_parity(int rows, int G, int N, int K, uint32_t seed) {
    Dsv41WoaPlan plan;
    check(dsv41_woa_group_plan(rows, G, N, K, 4, kCfg, kLim, plan), "wo_a plan accepted");
    const int P = rows * G;
    std::vector<int32_t> rows_map, pair_slot;
    dsv41_woa_actq_tables(plan, rows_map, pair_slot);
    check((int)rows_map.size() == P && (int)pair_slot.size() == P, "actq table sizes");
    for (int g = 0; g < G; ++g)
        for (int r = 0; r < rows; ++r) {
            const int p = g * rows + r;
            check(rows_map[(size_t)p] == r * G + g, "actq Rows[p] = row * G + group");
            check(pair_slot[(size_t)p] == g, "actq PairSlot[p] = group");
        }
    // Deterministic small integer input / weights so host dot products are exact.
    std::vector<int32_t> x((size_t)P * (size_t)K), w((size_t)G * (size_t)N * (size_t)K);
    uint32_t st = seed ? seed : 1u;
    auto next = [&] { st = st * 1664525u + 1013904223u; return (int32_t)((st >> 24) % 17) - 8; };
    for (int32_t& v : x) v = next();
    for (int32_t& v : w) v = next();

    auto dot = [&](int g, int r, int n) {
        int64_t acc = 0;
        const int32_t* xp = x.data() + (size_t)(r * G + g) * (size_t)K;
        const int32_t* wp = w.data() + ((size_t)g * (size_t)N + (size_t)n) * (size_t)K;
        for (int k = 0; k < K; ++k) acc += (int64_t)xp[k] * (int64_t)wp[k];
        return acc;
    };
    std::vector<int64_t> ref((size_t)rows * (size_t)G * (size_t)N), got(ref.size(), 0);
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < G; ++g)
            for (int n = 0; n < N; ++n) ref[((size_t)r * G + g) * N + n] = dot(g, r, n);

    // Grouped pair output [P, N], then one slice scatter per group into token-major wa [rows, G*N].
    std::vector<int64_t> yp((size_t)P * N, 0);
    std::vector<int32_t> tab;
    dsv41_woa_actq_tables(plan, rows_map, pair_slot);
    for (size_t bi = 0; bi < plan.blocks.size(); ++bi) {
        const Dsv41WoaBlock& bl = plan.blocks[bi];
        const Dsv41WoaBlockTables tb = dsv41_woa_block_tables(plan, (int)bi, tab);
        if (plan.fam == Dsv41MoeFam::I8) {
            int cover = 0;
            for (int t = 0; t < tb.n_i8t; ++t) {
                const int32_t* d = tab.data() + tb.i8t + 3 * t;
                const int slot = d[0], first = d[1], len = d[2];
                check(slot >= 0 && slot < G && first >= 0 && first + len <= bl.np, "i8 tile bounds");
                for (int rr = 0; rr < len; ++rr) {
                    const int p_global = bl.p0 + first + rr;
                    const int g = p_global / rows, r = p_global % rows;
                    check(pair_slot[(size_t)p_global] == slot && g == slot, "i8 tile slot matches pair group");
                    for (int n = 0; n < N; ++n)
                        yp[(size_t)p_global * N + n] = dot(g, r, n);
                    ++cover;
                }
            }
            check(cover == bl.np, "i8 tiles cover every block pair once");
        } else {
            int cover = 0;
            for (int t = 0; t < tb.n_srt; ++t) {
                const int32_t* d = tab.data() + tb.srt + 4 * t;
                const int item = d[0], slot = d[1], first = d[2], len = d[3];
                check(item >= 0 && item < tb.n_sitem && tab[(size_t)(tb.sitem + item)] == slot, "srt item/slot table");
                check(first >= 0 && first + len <= bl.np && len <= kDsv41MoeStripRowTile, "srt tile bounds");
                for (int rr = 0; rr < len; ++rr) {
                    const int p_global = bl.p0 + first + rr;
                    const int g = p_global / rows, r = p_global % rows;
                    check(pair_slot[(size_t)p_global] == slot && g == slot, "srt tile slot matches pair group");
                    for (int n = 0; n < N; ++n)
                        yp[(size_t)p_global * N + n] = dot(g, r, n);
                    ++cover;
                }
            }
            check(cover == bl.np, "srt tiles cover every block pair once");
        }
    }
    for (int g = 0; g < G; ++g)
        for (int r = 0; r < rows; ++r)
            for (int n = 0; n < N; ++n)
                got[((size_t)r * G + g) * N + n] = yp[((size_t)(g * rows + r)) * N + n];
    check(got == ref, "grouped wo_a tables/scatter parity with per-group reference");
}

}  // namespace

int main() {
    test_geometry();
    test_tables_and_parity(32, 3, 128, 128, 11u);    // PreI8
    test_tables_and_parity(256, 3, 128, 128, 29u);   // StripI8
    std::printf("test_dsv41_woa_group_cpu: %d checks passed\n", g_pass);
    return 0;
}
