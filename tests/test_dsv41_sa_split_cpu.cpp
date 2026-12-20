// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU oracle of the split-KV DeepSeek-V4.1 sparse attention (dsv41_sparse_attn_split + dsv41_sparse_attn_split_s2 in
// kernels/deepseek_v41_ops.cl, planned by src/dsv41_sa_split.hpp). No GPU: the kernels are modelled statement by
// statement in tests/dsv41_sa_split_ref.hpp; tests/test_dsv41_attn_kernels_gpu.cpp runs the same checks on the real
// kernels.
//
//   P1 plan: segment count, grids, partial bytes and the sub-groups stage 1 puts on a 1-row scan.
//   E1 the split kernel model equals the split contract bit for bit (every row, head and dim), for rows 1 / 6 / 16 /
//      64, index lists of 64 .. 2176 (1, 4, 5, 8, 16 and 17 segments), 16 / 24 / 40 / 64 heads (heads past n_heads
//      are masked), window + top-k lists, a DSpark block list, and lists with holes.
//   E2 the result does not depend on the schedule: the 16-head and the 32-head work-group builds agree, and so does
//      stage 1 with its work-groups run in reverse order.
//   E3 row invariance: row r of an S-row call equals the same row launched alone.
//   E4 one segment: the split path equals dsv41_sparse_attn bit for bit. So does a longer list whose indices all sit
//      in one tile, for every tile position.
//   E5 the model of dsv41_sparse_attn equals its own contract (the baseline the split is compared with is right).
//   E6 exact merge: when every segment has the same max, each weight is exactly 1 and the stage 2 result is the
//      ordered fp32 sum of the stage 1 partials.
//   E7 trailing empty slots change nothing: the same indices in a shorter or longer -1 padded list, with fewer or
//      more segments, give the same bits (a verify batch pads every row to the list length of its last row).
//   A1 accuracy against fp64 softmax attention: the split path is as close as dsv41_sparse_attn.
//   S1 sink: an all-empty row gives +0 everywhere; a sink far below the scores changes nothing; a dominant sink
//      scales the output towards 0 without a non-finite value.
//   X1 extreme logits: one-hot attention, segments far below the global max, ties across segments, a single key.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off tests/test_dsv41_sa_split_cpu.cpp -o test_dsv41_sa_split_cpu

#include "dsv41_sa_split_ref.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace dsv41_sa_ref;
using xe2::dsv41_sa_segments;
using xe2::dsv41_sa_split_plan;
using xe2::Dsv41SaSplitPlan;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static std::vector<uint16_t> run_split(const Inputs& in, int rows, int ng = 1, bool reverse = false) {
    std::vector<uint16_t> o((size_t)rows * in.n_heads * AD, 0xDEAD);
    split_kernels(in, rows, ng, o.data(), reverse);
    return o;
}
static std::vector<uint16_t> run_mono(const Inputs& in, int rows, int ng = 1) {
    std::vector<uint16_t> o((size_t)rows * in.n_heads * AD, 0xDEAD);
    mono_kernel(in, rows, ng, o.data());
    return o;
}
static std::vector<uint16_t> run_contract(const Inputs& in, int rows, bool split) {
    std::vector<uint16_t> o((size_t)rows * in.n_heads * AD);
    for (int s = 0; s < rows; ++s)
        for (int h = 0; h < in.n_heads; ++h)
            (split ? split_contract : mono_contract)(in, s, h, &o[((size_t)s * in.n_heads + h) * AD]);
    return o;
}
static size_t ndiff(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    size_t n = a.size() != b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += a[i] != b[i];
    return n;
}
// Largest |a - b| of two bf16 outputs, in bf16 steps at the largest magnitude of b (one step there = max|b| / 256).
static double max_steps(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double d = 0, mag = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, std::fabs((double)bf2f(a[i]) - (double)bf2f(b[i])));
        mag = std::max(mag, std::fabs((double)bf2f(b[i])));
    }
    return mag > 0 ? d * 256.0 / mag : 0.0;
}
static size_t non_finite(const std::vector<uint16_t>& a) {
    size_t n = 0;
    for (uint16_t v : a) n += (v & 0x7F80) == 0x7F80;
    return n;
}
struct Err { double max_abs = 0, cos = 1; };
static Err err_f64(const Inputs& in, int rows, const std::vector<uint16_t>& o) {
    Err e;
    double dot = 0, na = 0, nb = 0;
    std::vector<double> ref(AD);
    for (int s = 0; s < rows; ++s)
        for (int h = 0; h < in.n_heads; ++h) {
            exact_f64(in, s, h, ref.data());
            for (int d = 0; d < AD; ++d) {
                const double g = (double)bf2f(o[((size_t)s * in.n_heads + h) * AD + d]);
                e.max_abs = std::max(e.max_abs, std::fabs(g - ref[(size_t)d]));
                dot += g * ref[(size_t)d]; na += g * g; nb += ref[(size_t)d] * ref[(size_t)d];
            }
        }
    e.cos = na > 0 && nb > 0 ? dot / std::sqrt(na * nb) : 1.0;
    return e;
}

int main() {
    // ----------------------------------------------------------------------------------------------------------
    // P1: plan
    // ----------------------------------------------------------------------------------------------------------
    {
        const struct { int keys, seg; } segs[] = {{1, 1}, {64, 1}, {128, 1}, {129, 2}, {133, 2}, {512, 4}, {640, 5},
                                                  {1024, 8}, {2048, 16}, {2176, 17}};
        for (const auto& c : segs) CHECK(dsv41_sa_segments(c.keys) == c.seg, "segments(%d) = %d, expected %d", c.keys, dsv41_sa_segments(c.keys), c.seg);
        // DeepSeek-V4.1-Flash decode: 64 heads x 512, 128 window + 512 top-k ids.
        const Dsv41SaSplitPlan p1 = dsv41_sa_split_plan(1, 64, 512, 640);
        CHECK(p1.n_seg == 5 && p1.s1_gx == 4 && p1.s1_gy == 1 && p1.s1_gz == 5 && p1.s2_gx == 64 && p1.s2_gy == 1, "decode plan grid");
        CHECK(p1.s1_sub_groups() == 320, "decode: %llu sub-groups on the scan, expected 320 (64 without the split)",
              (unsigned long long)p1.s1_sub_groups());
        CHECK(p1.o_bytes == (size_t)64 * 5 * 512 * 4 && p1.ml_bytes == (size_t)64 * 5 * 8, "decode partial bytes");
        const Dsv41SaSplitPlan p16 = dsv41_sa_split_plan(16, 64, 512, 640);
        CHECK(p16.o_bytes == 16 * p1.o_bytes && p16.ml_bytes == 16 * p1.ml_bytes && p16.s1_gy == 16 && p16.s2_gy == 16,
              "the partials and both grids scale with the rows only");
        CHECK(p16.o_bytes + p16.ml_bytes == 10526720, "16-row partial scratch is %zu bytes", p16.o_bytes + p16.ml_bytes);
        const Dsv41SaSplitPlan pb = dsv41_sa_split_plan(1, 64, 512, 2176);
        CHECK(pb.n_seg == 17 && pb.s1_sub_groups() == 1088, "2176 indices: 17 segments, 1088 sub-groups");
        CHECK(dsv41_sa_split_plan(5, 64, 512, 133).n_seg == 2, "DSpark block list (128 window + 5 block rows): 2 segments");
        CHECK(dsv41_sa_split_plan(1, 24, 512, 640).s1_gx == 2, "24 heads: 2 work-groups of 16 heads per segment");
        // The segment count never depends on the row count.
        bool rows_free = true;
        for (int keys = 1; keys <= 2176; keys += 61)
            for (int rows : {1, 6, 16}) rows_free = rows_free && dsv41_sa_split_plan(rows, 64, 512, keys).n_seg == dsv41_sa_segments(keys);
        CHECK(rows_free, "the segment count must depend on the index count only");
        CHECK(xe2::kDsv41SaSegKeys == TK && xe2::kDsv41SaWgSubGroups == SG, "plan constants match the kernel source");
    }

    // ----------------------------------------------------------------------------------------------------------
    // E1 / E2 / E3 / E5 / A1 over call shapes
    // ----------------------------------------------------------------------------------------------------------
    struct Shape { const char* tag; int rows, nh, nw, nc, n_win, n_topk; float sq, sk; bool mono; };
    const Shape shapes[] = {
        {"decode 128+512", 1, 64, 128, 512, 128, 512, 4.0f, 1.0f, true},
        {"verify 6 rows 128+512", 6, 16, 128, 512, 128, 512, 4.0f, 1.0f, false},
        {"verify 16 rows, 24 heads", 16, 24, 128, 128, 128, 128, 4.0f, 1.0f, false},
        {"64 rows, 64 indices", 64, 16, 64, 0, 64, 0, 4.0f, 1.0f, true},
        {"64 rows, short lists", 64, 16, 16, 48, 9, 30, 4.0f, 1.0f, false},
        {"4 segments (512)", 4, 16, 128, 384, 128, 384, 4.0f, 1.0f, true},
        {"8 segments (1024)", 3, 16, 128, 896, 128, 896, 4.0f, 1.0f, false},
        {"16 segments (2048)", 1, 16, 128, 1920, 128, 1920, 4.0f, 1.0f, true},
        {"17 segments (2176), 24 heads", 1, 24, 128, 2048, 128, 2048, 4.0f, 1.0f, false},
        {"DSpark block 133", 5, 64, 133, 0, 133, 0, 4.0f, 1.0f, true},
        {"early decode, 11 window rows", 1, 64, 128, 0, 11, 0, 4.0f, 1.0f, true},
        {"window short, top-k partial", 2, 16, 128, 512, 70, 301, 4.0f, 1.0f, true},
        {"flat scores", 1, 16, 128, 512, 128, 512, 0.35f, 0.35f, true},
    };
    for (const Shape& sh : shapes) {
        const Data d = make(20261216u + (uint32_t)(&sh - shapes), sh.rows, sh.nh, sh.nw, sh.nc, sh.n_win, sh.n_topk, sh.sq, sh.sk);
        const Inputs in = d.in();
        const int n_seg = dsv41_sa_segments(sh.nw + sh.nc);
        const auto ks = run_split(in, sh.rows, 1);
        const auto cs = run_contract(in, sh.rows, true);
        CHECK(ndiff(ks, cs) == 0, "E1 %s: split kernel model differs from the split contract in %zu values", sh.tag, ndiff(ks, cs));
        CHECK(non_finite(ks) == 0, "E1 %s: %zu non-finite outputs (an unwritten partial was read?)", sh.tag, non_finite(ks));
        const auto k2 = run_split(in, sh.rows, 2);
        CHECK(ndiff(ks, k2) == 0, "E2 %s: the 32-head work-group build differs in %zu values", sh.tag, ndiff(ks, k2));
        const auto kr = run_split(in, sh.rows, 1, /*reverse=*/true);
        CHECK(ndiff(ks, kr) == 0, "E2 %s: reversed stage 1 work-group order differs in %zu values", sh.tag, ndiff(ks, kr));
        size_t bad_rows = 0;
        for (int r = 0; r < sh.rows; r += std::max(1, sh.rows / 4)) {
            const auto one = run_split(d.row(r), 1, 1);
            bad_rows += std::memcmp(one.data(), &ks[(size_t)r * sh.nh * AD], one.size() * 2) != 0;
        }
        CHECK(bad_rows == 0, "E3 %s: %zu rows differ from their single-row launch", sh.tag, bad_rows);
        const Err es = err_f64(in, sh.rows, ks);
        CHECK(es.cos > 0.99999, "A1 %s: split cos %.7f against fp64", sh.tag, es.cos);
        if (sh.mono) {
            const auto km = run_mono(in, sh.rows, 1);
            const auto cm = run_contract(in, sh.rows, false);
            CHECK(ndiff(km, cm) == 0, "E5 %s: dsv41_sparse_attn model differs from its contract in %zu values", sh.tag, ndiff(km, cm));
            const auto km2 = run_mono(in, sh.rows, 2);
            CHECK(ndiff(km, km2) == 0, "E5 %s: dsv41_sparse_attn 32-head build differs in %zu values", sh.tag, ndiff(km, km2));
            const Err em = err_f64(in, sh.rows, km);
            CHECK(es.max_abs <= 1.25 * em.max_abs + 1e-6, "A1 %s: split max error %.3e, dsv41_sparse_attn %.3e", sh.tag, es.max_abs, em.max_abs);
            if (n_seg == 1) CHECK(ndiff(ks, km) == 0, "E4 %s: one segment must equal dsv41_sparse_attn (%zu differ)", sh.tag, ndiff(ks, km));
            // More segments: the two paths round the probabilities against different maxima, so outputs may land on
            // neighbouring bf16 values.
            CHECK(max_steps(ks, km) <= 4.0, "A1 %s: split is %.2f bf16 steps away from dsv41_sparse_attn", sh.tag, max_steps(ks, km));
            std::printf("  %-30s rows=%-2d heads=%-2d keys=%-4d seg=%-2d | fp64 max err: split %.3e mono %.3e | split vs mono: %zu of %zu bf16 differ, at most %.2f step(s)\n",
                        sh.tag, sh.rows, sh.nh, sh.nw + sh.nc, n_seg, es.max_abs, em.max_abs, ndiff(ks, km), ks.size(), max_steps(ks, km));
        } else {
            std::printf("  %-30s rows=%-2d heads=%-2d keys=%-4d seg=%-2d | fp64 max err: split %.3e cos %.7f\n", sh.tag, sh.rows,
                        sh.nh, sh.nw + sh.nc, n_seg, es.max_abs, es.cos);
        }
    }

    // ----------------------------------------------------------------------------------------------------------
    // E4: a list whose indices all sit in one tile equals dsv41_sparse_attn, for every tile position; holes
    // ----------------------------------------------------------------------------------------------------------
    {
        const Data base = make(7u, 1, 16, 128, 512, 128, 512, 4.0f, 1.0f);
        size_t bad = 0;
        for (int tile = 0; tile < 5; ++tile) {
            Data d = base;
            for (int p = 0; p < 640; ++p)
                if (p / TK != tile) (p < 128 ? d.iw[(size_t)p] : d.ic[(size_t)(p - 128)]) = -1;
            bad += ndiff(run_split(d.in(), 1), run_mono(d.in(), 1)) != 0;
        }
        CHECK(bad == 0, "E4: %zu of 5 single-tile lists differ from dsv41_sparse_attn", bad);
        // Holes: every third index empty; first block of a tile empty; a tile with one key.
        Data d = base;
        for (int p = 0; p < 640; p += 3) (p < 128 ? d.iw[(size_t)p] : d.ic[(size_t)(p - 128)]) = -1;
        for (int p = 128; p < 192; ++p) d.ic[(size_t)(p - 128)] = -1;    // tile 1: only its second block
        for (int p = 257; p < 384; ++p) d.ic[(size_t)(p - 128)] = -1;    // tile 2: at most one key
        d.ic[(size_t)(256 - 128)] = d.n_a + 3;
        const auto ks = run_split(d.in(), 1), cs = run_contract(d.in(), 1, true);
        CHECK(ndiff(ks, cs) == 0 && non_finite(ks) == 0, "E1 holes: %zu values differ, %zu non-finite", ndiff(ks, cs), non_finite(ks));
        CHECK(ndiff(ks, run_split(d.in(), 1, 2)) == 0, "E2 holes: 32-head build differs");
    }

    // ----------------------------------------------------------------------------------------------------------
    // E6: equal segment maxima make every weight exactly 1: stage 2 is the ordered fp32 sum of the partials
    // ----------------------------------------------------------------------------------------------------------
    {
        Data d = make(11u, 1, 16, 128, 512, 128, 512, 4.0f, 1.0f);
        // The same key row at one position of every tile gives every segment the same maximum score.
        for (auto& v : d.q) v = f2bf(bf2f(v) * 0.02f);   // every other score is small
        for (int h = 0; h < d.nh; ++h)
            for (int dd = 0; dd < AD; ++dd) d.q[(size_t)h * AD + dd] = f2bf(bf2f(d.q[(size_t)h * AD + dd]) + 0.25f);
        for (int dd = 0; dd < AD; ++dd) d.kv_a[(size_t)5 * AD + dd] = f2bf(1.5f);   // the shared, dominant row
        for (int r = 0; r < d.pool; r += 7)
            for (int dd = 0; dd < AD; ++dd) d.kv_b[(size_t)r * AD + dd] = f2bf(1.5f);
        d.iw[17] = 5;
        for (int t = 1; t < 5; ++t) {
            int32_t& slot = d.ic[(size_t)(t * TK - 128 + 9)];
            slot = d.n_a + ((slot - d.n_a) / 7) * 7;   // a pool row that holds the dominant key
        }
        const Inputs in = d.in();
        std::vector<uint16_t> o((size_t)d.nh * AD);
        std::vector<float> mid_o, mid_ml;
        split_kernels(in, 1, 1, o.data(), false, &mid_o, &mid_ml);
        size_t unequal_max = 0, bad = 0;
        for (int h = 0; h < d.nh; ++h) {
            const float m0 = mid_ml[(size_t)h * 5 * 2];
            float total = 0.0f;
            for (int j = 0; j < 5; ++j) {
                unequal_max += mid_ml[((size_t)h * 5 + j) * 2] != m0;
                total += mid_ml[((size_t)h * 5 + j) * 2 + 1];
            }
            const float se = total + std::exp(in.sink[h] - m0);
            for (int dd = 0; dd < AD; ++dd) {
                float acc = 0.0f;
                for (int j = 0; j < 5; ++j) acc += mid_o[((size_t)h * 5 + j) * AD + dd];
                bad += f2bf(acc / se) != o[(size_t)h * AD + dd];
            }
        }
        CHECK(unequal_max == 0, "E6 setup: %zu segment maxima differ (the case must tie every segment)", unequal_max);
        CHECK(bad == 0, "E6: %zu outputs differ from the ordered fp32 sum of the partials", bad);
        CHECK(ndiff(o, run_contract(in, 1, true)) == 0, "E6: kernel model differs from the contract");
    }

    // ----------------------------------------------------------------------------------------------------------
    // E7: trailing empty slots. In a verify batch every row carries the top-k list length of the last row, so an
    // earlier row has more -1 padding than in serial decode, at times a whole extra segment.
    // ----------------------------------------------------------------------------------------------------------
    {
        const Data d = make(41u, 2, 16, 128, 512, 128, 300, 4.0f, 1.0f);   // 300 top-k ids in a list of 512
        const auto want = run_split(d.in(), 2);
        size_t bad = 0;
        std::string segs;
        for (const int nc : {300, 301, 384, 385, 512, 513, 712}) {   // 4, 4, 4, 5, 5, 6 and 7 segments
            Data t = d;
            t.nc = nc;
            t.ic.assign((size_t)2 * nc, -1);
            for (int s = 0; s < 2; ++s) std::copy_n(d.ic.begin() + (size_t)s * 512, 300, t.ic.begin() + (size_t)s * nc);
            bad += ndiff(run_split(t.in(), 2), want) != 0;
            segs += std::to_string(dsv41_sa_segments(128 + nc)) + " ";
        }
        CHECK(bad == 0, "E7: %zu of 7 list lengths change the output (segments: %s)", bad, segs.c_str());
        CHECK(segs == "4 4 4 5 5 6 7 ", "E7 setup: segment counts are %s", segs.c_str());
    }

    // ----------------------------------------------------------------------------------------------------------
    // S1: sink folding
    // ----------------------------------------------------------------------------------------------------------
    {
        Data d = make(13u, 2, 16, 128, 512, 128, 512, 4.0f, 1.0f);
        // Row 1 has no index at all: every segment is skipped and the sink is the whole denominator.
        for (int j = 0; j < d.nw; ++j) d.iw[(size_t)d.nw + j] = -1;
        for (int j = 0; j < d.nc; ++j) d.ic[(size_t)d.nc + j] = -1;
        for (const float sv : {-5.0f, 0.0f, 3.0f}) {
            for (auto& v : d.sink) v = sv;
            const auto ks = run_split(d.in(), 2);
            size_t nz = 0;
            for (size_t i = (size_t)d.nh * AD; i < ks.size(); ++i) nz += ks[i] != 0;
            CHECK(nz == 0, "S1 sink %.0f: an all-empty row has %zu outputs that are not +0", sv, nz);
            CHECK(ndiff(ks, run_contract(d.in(), 2, true)) == 0, "S1 sink %.0f: kernel model differs from the contract", sv);
            CHECK(ndiff(ks, run_mono(d.in(), 2)) == ndiff(run_split(d.row(0), 1), run_mono(d.row(0), 1)),
                  "S1 sink %.0f: the all-empty row must equal dsv41_sparse_attn", sv);
        }
        // A sink far below every score adds exactly 0 to the denominator.
        for (auto& v : d.sink) v = -1e4f;
        const auto far = run_split(d.row(0), 1);
        for (auto& v : d.sink) v = -INFINITY;
        const auto none = run_split(d.row(0), 1);
        CHECK(ndiff(far, none) == 0, "S1: a sink of -1e4 changed %zu outputs against no sink", ndiff(far, none));
        // A dominant sink: finite outputs, smaller in magnitude than without it, equal to the contract.
        for (auto& v : d.sink) v = 60.0f;
        const auto dom = run_split(d.row(0), 1);
        CHECK(non_finite(dom) == 0 && ndiff(dom, run_contract(d.row(0), 1, true)) == 0, "S1: dominant sink");
        size_t larger = 0;
        for (size_t i = 0; i < dom.size(); ++i) larger += std::fabs(bf2f(dom[i])) > std::fabs(bf2f(none[i]));
        CHECK(larger == 0, "S1: a dominant sink made %zu outputs larger", larger);
        const Err e = err_f64(d.row(0), 1, dom);
        CHECK(e.max_abs < 1e-6, "S1: dominant sink max error %.3e against fp64", e.max_abs);
    }

    // ----------------------------------------------------------------------------------------------------------
    // X1: extreme logits
    // ----------------------------------------------------------------------------------------------------------
    {
        // One-hot attention: scores of a few hundred, so every probability but the largest underflows, and every
        // segment but the one that holds the global max gets weight 0.
        Data d = make(17u, 2, 16, 128, 512, 128, 512, 300.0f, 1.0f);
        for (auto& v : d.sink) v = -3.0f;
        const Inputs in = d.in();
        const auto ks = run_split(in, 2), cs = run_contract(in, 2, true);
        CHECK(ndiff(ks, cs) == 0 && non_finite(ks) == 0, "X1 one-hot: %zu differ, %zu non-finite", ndiff(ks, cs), non_finite(ks));
        const Err es = err_f64(in, 2, ks), em = err_f64(in, 2, run_mono(in, 2));
        CHECK(es.cos > 0.99999 && es.max_abs <= 1.25 * em.max_abs + 1e-6, "X1 one-hot: split err %.3e cos %.7f, mono err %.3e", es.max_abs, es.cos, em.max_abs);
        std::printf("  %-30s fp64 max err: split %.3e mono %.3e\n", "one-hot (scores ~ +-300)", es.max_abs, em.max_abs);

        // Negative extremes: every score far below 0 (the sink dominates unless it is lower still).
        Data n = make(19u, 1, 16, 128, 512, 128, 512, 4.0f, 1.0f);
        for (auto& v : n.q) v = f2bf(-std::fabs(bf2f(v)) * 40.0f);
        for (auto& v : n.kv_a) v = f2bf(std::fabs(bf2f(v)));
        for (auto& v : n.kv_b) v = f2bf(std::fabs(bf2f(v)));
        for (auto& v : n.sink) v = -1e6f;
        const auto kn = run_split(n.in(), 1);
        CHECK(ndiff(kn, run_contract(n.in(), 1, true)) == 0 && non_finite(kn) == 0, "X1 negative scores: differ or non-finite");
        CHECK(err_f64(n.in(), 1, kn).cos > 0.99999, "X1 negative scores: cos against fp64");

        // Ties: every key row identical, so every score ties and the attention is uniform over 640 keys.
        Data t = make(23u, 1, 16, 128, 512, 128, 512, 4.0f, 1.0f);
        for (int r = 1; r < t.n_a; ++r) std::copy(t.kv_a.begin(), t.kv_a.begin() + AD, t.kv_a.begin() + (size_t)r * AD);
        for (int r = 0; r < t.pool; ++r) std::copy(t.kv_a.begin(), t.kv_a.begin() + AD, t.kv_b.begin() + (size_t)r * AD);
        for (auto& v : t.sink) v = -INFINITY;
        const auto kt = run_split(t.in(), 1);
        CHECK(ndiff(kt, run_contract(t.in(), 1, true)) == 0, "X1 ties: kernel model differs from the contract");
        const Err et = err_f64(t.in(), 1, kt);
        CHECK(et.max_abs < 2e-2 && et.cos > 0.99999, "X1 ties: max error %.3e cos %.7f (the output is the shared key row)", et.max_abs, et.cos);

        // A single key in the whole list, in the last segment.
        Data o = make(29u, 1, 16, 128, 512, 0, 0, 4.0f, 1.0f);
        o.ic[(size_t)(639 - 128)] = o.n_a + 2;
        for (auto& v : o.sink) v = -INFINITY;
        const auto ko = run_split(o.in(), 1);
        size_t bad = 0;
        for (int h = 0; h < o.nh; ++h)
            for (int dd = 0; dd < AD; ++dd) bad += ko[(size_t)h * AD + dd] != o.kv_b[(size_t)2 * AD + dd];
        CHECK(bad == 0, "X1 single key: %zu outputs differ from that key row (probability exactly 1)", bad);
        CHECK(ndiff(ko, run_mono(o.in(), 1)) == 0, "X1 single key: differs from dsv41_sparse_attn");
    }

    std::printf("test_dsv41_sa_split_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
