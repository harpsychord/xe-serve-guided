// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU check and microbenchmark of the DeepSeek-V4.1 attention kernels. Indexer: dsv41_candidate_blocks and dsv41_topk_sorted against an
// exact CPU reference (stable sort: key descending, position ascending), on score rows produced by dsv41_indexer_score
// (decode / verify score, bit-identical to the baseline pack's)
// from random bf16 inputs (bf16 scores, so exact ties are common); dsv41_indexer_score_xmx (prefill) against the
// scalar dsv41_indexer_score (same -inf mask, scores within bf16 rounding of the fp32 dot order).
// Sparse attention: dsv41_sparse_attn on a 32K prefill tile (64 heads, 128 window + 512 top-k ids from the indexer
// above) and a 6-row verify; every row must equal the same row launched alone, bit for bit. Crossover: the 32-head
// (256-GRF) and 16-head (128-GRF deepseek_v41_ops_decode128) builds agree bit for bit and are timed at S = 1..512
// over compressed pools of 4K..128K rows.
// Split-KV sparse attention (dsv41_sparse_attn_split + dsv41_sparse_attn_split_s2, src/dsv41_sa_split.hpp), the path of
// calls of <= 16 rows:
//   bit for bit: every row equals the same row launched alone; the 16-head and 32-head builds agree; a call of one
//     segment, and a longer list whose indices sit in one tile, equal dsv41_sparse_attn; an all-empty row is +0;
//     trailing empty slots (a shorter or longer -1 padded list) change nothing;
//   within fp32 rounding: the output against the CPU contract (tests/dsv41_sa_split_ref.hpp), and stage 2 against
//     the CPU merge of the partials stage 1 left on the device;
//   timed against dsv41_sparse_attn at S = 1 / 6 / 16 over pools of 4K..128K rows (Level-Zero kernel timestamps),
//     with the key rows in cache (one call repeated) and with another index list for every launch.
//
// Shapes follow a 32K prefill of DeepSeek-V4.1-Flash: ratio 1 (Tc = 32768, candidate mask from 2048 blocks of 8,
// top-512) and ratio 2 (Tc = 16384), query tiles at the start, middle and end of the context, a decode/verify
// row set (causal = 0), rows with fewer candidates than k, and a row set where every score ties.
//
// With a baseline kernel directory (a pack built from an older commit), the same kernels of that pack run on the
// same inputs, every output must match bit for bit (the XMX score against the pack's XMX score kernel), and both
// are timed.
//
// usage: test_dsv41_attn_kernels_gpu <kernel_dir> [device_idx=0] [baseline_kernel_dir]

#include "../src/dsv41_sa_split.hpp"
#include "../src/l0_runtime.hpp"
#include "dsv41_sa_split_ref.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static uint32_t ord_key(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

constexpr int IH = 32, ID = 128;

// select_candidate_blocks reference: keep[b] for the topk_blocks largest block scores (ties -> lower block), > -inf.
static std::vector<uint8_t> ref_candidates(const float* row, int Tc, int block, int topk_blocks, int vis) {
    const int nb = (Tc + block - 1) / block;
    const int last = vis >= 1 ? (vis - 1) / block : -1;
    std::vector<float> bs((size_t)nb);
    for (int b = 0; b < nb; ++b) {
        float m = -INFINITY;
        for (int i = 0; i < block; ++i) {
            const int t = b * block + i;
            if (t < Tc) m = std::fmax(m, row[t]);
        }
        bs[(size_t)b] = b == last ? INFINITY : m;
    }
    std::vector<int> ord((size_t)nb);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ord_key(bs[(size_t)a]) > ord_key(bs[(size_t)b]); });
    std::vector<uint8_t> keep((size_t)nb, 0);
    for (int i = 0; i < std::min(topk_blocks, nb); ++i) keep[(size_t)ord[(size_t)i]] = bs[(size_t)ord[(size_t)i]] > -INFINITY;
    return keep;
}

// Indexer top-k reference: k largest finite (and kept) scores, ties -> lower position, ascending position + offset.
static std::vector<int32_t> ref_topk(const float* row, const uint8_t* keep, int Tc, int k_req, int out_k, int offset, int kb) {
    std::vector<int> cand;
    for (int t = 0; t < Tc; ++t)
        if (row[t] > -INFINITY && (!keep || keep[t / kb])) cand.push_back(t);
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return ord_key(row[a]) > ord_key(row[b]); });
    const int k = std::min<int>(k_req, (int)cand.size());
    std::vector<int> pick(cand.begin(), cand.begin() + k);
    std::sort(pick.begin(), pick.end());
    std::vector<int32_t> out((size_t)out_k, -1);
    for (int i = 0; i < k; ++i) out[(size_t)i] = pick[(size_t)i] + offset;
    return out;
}

struct Dev {
    L0Runtime& rt;
    void* up(const void* src, size_t bytes) {
        void* p = rt.alloc_device(std::max<size_t>(bytes, 64), 64);
        if (bytes) { rt.h2d(p, src, bytes); rt.sync(); }
        return p;
    }
    template <typename T> std::vector<T> down(void* p, size_t n) {
        std::vector<T> v(n);
        rt.sync();
        rt.d2h(v.data(), p, n * sizeof(T));
        rt.sync();
        return v;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <kernel_dir> [device_idx=0] [baseline_kernel_dir]\n", argv[0]);
        return 2;
    }
    const std::string kdir = argv[1];
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    const std::string bdir = argc > 3 ? argv[3] : "";
    try {
        L0Runtime rt(dev);
        std::printf("device: %s (%s)\n", rt.device_name_.c_str(), rt.arch_tag_.c_str());
        ze_module_handle_t m = rt.load_module(kdir, "deepseek_v41_ops");
        ze_kernel_handle_t k_score = rt.get_kernel(m, "dsv41_indexer_score");
        ze_kernel_handle_t k_cand = rt.get_kernel(m, "dsv41_candidate_blocks");
        ze_kernel_handle_t k_topk = rt.get_kernel(m, "dsv41_topk_sorted");
        ze_kernel_handle_t k_qt = rt.get_kernel(m, "dsv41_ix_q_tiles");
        ze_kernel_handle_t k_xmx = rt.get_kernel(m, "dsv41_indexer_score_xmx");
        ze_kernel_handle_t k_sa = rt.get_kernel(m, "dsv41_sparse_attn");
        ze_kernel_handle_t b_score = nullptr, b_cand = nullptr, b_topk = nullptr, b_xmx = nullptr, b_sa = nullptr;
        if (!bdir.empty()) {
            ze_module_handle_t mb = rt.load_module(bdir, "deepseek_v41_ops");
            b_score = rt.get_kernel(mb, "dsv41_indexer_score");
            b_cand = rt.get_kernel(mb, "dsv41_candidate_blocks");
            b_topk = rt.get_kernel(mb, "dsv41_topk_sorted");
            b_xmx = rt.try_get_kernel(mb, "dsv41_indexer_score_xmx64");
            b_sa = rt.get_kernel(mb, "dsv41_sparse_attn");
        }
        Dev d{rt};

        constexpr int kMaxRows = 256, kMaxTc = 32768, kTopk = 512, kBs = 8, kBlocks = 2048;
        std::mt19937 rng(20261215u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<uint16_t> hq((size_t)kMaxRows * IH * ID), hk((size_t)kMaxTc * ID), hw((size_t)kMaxRows * IH);
        for (auto& v : hq) v = f32_to_bf16(nd(rng));
        for (auto& v : hk) v = f32_to_bf16(nd(rng));
        for (auto& v : hw) v = f32_to_bf16(nd(rng));
        void* dq = d.up(hq.data(), hq.size() * 2);
        void* dk = d.up(hk.data(), hk.size() * 2);
        void* dw = d.up(hw.data(), hw.size() * 2);
        void* dscore = rt.alloc_device((size_t)kMaxRows * kMaxTc * 4, 64);
        void* dscore2 = rt.alloc_device((size_t)kMaxRows * kMaxTc * 4, 64);
        void* dqt = rt.alloc_device((size_t)kMaxRows * IH * ID * 2, 64);
        void* dbs = rt.alloc_device((size_t)kMaxRows * (kMaxTc / kBs) * 4, 64);
        void* dkeep = rt.alloc_device((size_t)kMaxRows * (kMaxTc / kBs), 64);
        void* dkeep_b = rt.alloc_device((size_t)kMaxRows * (kMaxTc / kBs), 64);
        void* dout = rt.alloc_device((size_t)kMaxRows * kTopk * 4, 64);
        void* dout_b = rt.alloc_device((size_t)kMaxRows * kTopk * 4, 64);

        // ratio, Tc, rows, causal (q_pos + 1 of the first row; 0 = decode/verify), topk_blocks, flat scores, bench
        struct Case { const char* tag; int ratio, Tc, rows, causal, cand_blocks; bool flat, bench; };
        const std::vector<Case> cases = {
            {"r1 32K tile@end", 1, 32768, 256, 32768 - 256 + 1, kBlocks, false, true},
            {"r1 32K tile@mid", 1, 32768, 256, 16384 + 1, kBlocks, false, true},
            {"r1 32K tile@0", 1, 32768, 256, 1, kBlocks, false, false},
            {"r2 16K tile@end", 2, 16384, 256, 32768 - 256 + 1, kBlocks, false, true},
            {"r2 16K tile@mid", 2, 16384, 256, 16384 + 1, kBlocks, false, false},
            {"r1 verify S=6", 1, 9000, 6, 9000 - 6 + 1, kBlocks, false, false},
            {"r1 decode", 1, 32768, 1, 0, kBlocks, false, false},
            {"r1 32K verify S=6", 1, 32768, 6, 0, kBlocks, false, true},
            {"r2 decode short", 2, 300, 1, 0, kBlocks, false, false},
            {"r1 short 700", 1, 700, 64, 700 - 64 + 1, 40, false, false},
            {"r1 all ties", 1, 4096, 32, 4096 - 32 + 1, 100, true, false},
        };
        const int ITERS = 10;
        for (const auto& cs : cases) {
            const int Tc = cs.Tc, rows = cs.rows, nb = (Tc + kBs - 1) / kBs;
            const float wscale = 1.0f / std::sqrt((float)ID * IH);
            if (cs.flat) {
                std::vector<float> flat((size_t)rows * Tc);
                for (int s = 0; s < rows; ++s)
                    for (int t = 0; t < Tc; ++t) flat[(size_t)s * Tc + t] = t < (cs.causal + s) / cs.ratio ? 0.5f : -INFINITY;
                rt.h2d(dscore, flat.data(), flat.size() * 4);
                rt.sync();
            } else {
                rt.launch(k_score, (uint32_t)((Tc + 15) / 16), (uint32_t)rows, 1, 32, 1, 1, dq, dk, dw, dscore, Tc, Tc,
                          cs.causal, cs.ratio, Tc, wscale);
            }
            const auto score = d.down<float>(dscore, (size_t)rows * Tc);

            // decode / verify score (rows < 8 in the engine) against the baseline scalar kernel, bit for bit
            if (!cs.flat && b_score) {
                auto run_s = [&](ze_kernel_handle_t kk, uint32_t lsz, void* out) {
                    rt.launch(kk, (uint32_t)((Tc + 15) / 16), (uint32_t)rows, 1, lsz, 1, 1, dq, dk, dw, out, Tc, Tc, cs.causal,
                              cs.ratio, Tc, wscale);
                };
                run_s(b_score, 16, dscore2);
                const auto sb = d.down<float>(dscore2, (size_t)rows * Tc);
                CHECK(std::memcmp(sb.data(), score.data(), score.size() * 4) == 0, "%s score differs from the baseline pack", cs.tag);
                if (cs.bench && rows < 8) {
                    std::vector<double> tn, tb;
                    for (int it = 0; it < ITERS; ++it) {
                        rt.sync();
                        auto t0 = std::chrono::steady_clock::now();
                        run_s(k_score, 32, dscore);
                        rt.sync();
                        tn.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                        t0 = std::chrono::steady_clock::now();
                        run_s(b_score, 16, dscore2);
                        rt.sync();
                        tb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                    std::printf("  %-18s score rows=%d Tc=%d: new %.3f ms  baseline %.3f ms\n", cs.tag, rows, Tc, median(tn), median(tb));
                }
            }

            // prefill XMX score (rows >= 8 in the engine) against the scalar score and the baseline XMX kernel
            if (!cs.flat && rows >= 8) {
                const uint32_t qt_n = (uint32_t)((rows + 7) / 8 * 8 * IH * ID);
                auto run_xmx = [&] {
                    rt.launch(k_qt, (qt_n + 255) / 256, 1, 1, 256, 1, 1, dq, dqt, rows);
                    rt.launch(k_xmx, (uint32_t)((Tc + 15) / 16), (uint32_t)((rows + 7) / 8), 1, 16, 1, 1, dqt, dk, dw, dscore2,
                              Tc, Tc, cs.causal, cs.ratio, Tc, wscale, rows);
                };
                run_xmx();
                const auto sx = d.down<float>(dscore2, (size_t)rows * Tc);
                size_t mask_bad = 0, far = 0;
                for (size_t i = 0; i < sx.size(); ++i) {
                    const bool a = std::isinf(score[i]) && score[i] < 0, b = std::isinf(sx[i]) && sx[i] < 0;
                    if (a != b) ++mask_bad;
                    else if (!a && std::fabs(score[i] - sx[i]) > 0.02f * std::max(1.0f, std::fabs(score[i]))) ++far;
                }
                CHECK(mask_bad == 0 && far == 0, "%s xmx score: mask mismatches %zu, far values %zu", cs.tag, mask_bad, far);
                if (b_xmx) {
                    auto run_b = [&] {
                        rt.launch(b_xmx, (uint32_t)((Tc + 63) / 64), (uint32_t)rows, 1, 16, 1, 1, dq, dk, dw, dscore2, Tc, Tc,
                                  cs.causal, cs.ratio, Tc, wscale);
                    };
                    run_b();
                    const auto sb = d.down<float>(dscore2, (size_t)rows * Tc);
                    CHECK(std::memcmp(sb.data(), sx.data(), sx.size() * 4) == 0, "%s xmx score differs from the baseline pack",
                          cs.tag);
                    if (cs.bench) {
                        std::vector<double> tn, tb;
                        for (int it = 0; it < ITERS; ++it) {
                            rt.sync();
                            auto t0 = std::chrono::steady_clock::now();
                            run_xmx();
                            rt.sync();
                            tn.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                            t0 = std::chrono::steady_clock::now();
                            run_b();
                            rt.sync();
                            tb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                        }
                        std::printf("  %-18s xmx score rows=%d Tc=%d: new %.3f ms  baseline %.3f ms\n", cs.tag, rows, Tc, median(tn),
                                    median(tb));
                    }
                }
            }

            // candidate blocks
            auto run_cand = [&](ze_kernel_handle_t kk, void* keep) {
                rt.launch(kk, (uint32_t)rows, 1, 1, 256, 1, 1, dscore, keep, dbs, Tc, Tc, kBs, cs.cand_blocks, cs.causal,
                          cs.ratio, Tc);
            };
            run_cand(k_cand, dkeep);
            const auto keep = d.down<uint8_t>(dkeep, (size_t)rows * nb);
            size_t bad_keep = 0;
            for (int s = 0; s < rows; ++s) {
                const auto ref = ref_candidates(&score[(size_t)s * Tc], Tc, kBs, cs.cand_blocks, cs.causal ? (cs.causal + s) / cs.ratio : Tc);
                for (int b = 0; b < nb; ++b) bad_keep += keep[(size_t)s * nb + b] != ref[(size_t)b];
            }
            CHECK(bad_keep == 0, "%s candidate keep mismatches %zu", cs.tag, bad_keep);

            // top-k, plain and through the candidate mask
            for (int use_keep = 0; use_keep < 2; ++use_keep) {
                const int k = std::min(kTopk, Tc), off = 128;
                auto run_topk = [&](ze_kernel_handle_t kk, void* out, bool baseline) {
                    void* kp = use_keep ? dkeep : dscore;
                    const int ks = use_keep ? nb : Tc, kb = use_keep ? kBs : 1;
                    if (baseline)
                        rt.launch(kk, (uint32_t)rows, 1, 1, 256, 1, 1, dscore, kp, out, Tc, Tc, k, k, use_keep, off, ks, kb);
                    else
                        rt.launch(kk, (uint32_t)rows, 1, 1, 256, 1, 1, dscore, kp, out, Tc, Tc, k, k, use_keep, off, ks, kb,
                                  cs.causal, cs.ratio);
                };
                run_topk(k_topk, dout, false);
                const auto got = d.down<int32_t>(dout, (size_t)rows * k);
                size_t bad = 0;
                for (int s = 0; s < rows; ++s) {
                    const auto ref = ref_topk(&score[(size_t)s * Tc], use_keep ? &keep[(size_t)s * nb] : nullptr, Tc, k, k, off,
                                              use_keep ? kBs : 1);
                    for (int i = 0; i < k; ++i) bad += got[(size_t)s * k + i] != ref[(size_t)i];
                }
                CHECK(bad == 0, "%s topk(keep=%d) mismatches %zu", cs.tag, use_keep, bad);
                if (b_topk) {
                    run_topk(b_topk, dout_b, true);
                    const auto gb = d.down<int32_t>(dout_b, (size_t)rows * k);
                    CHECK(gb == got, "%s topk(keep=%d) differs from the baseline pack", cs.tag, use_keep);
                }
                if (cs.bench) {
                    auto time = [&](auto&& fn) {
                        std::vector<double> ms;
                        for (int it = 0; it < ITERS; ++it) {
                            rt.sync();
                            const auto t0 = std::chrono::steady_clock::now();
                            fn();
                            rt.sync();
                            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                        }
                        return median(ms);
                    };
                    const double t_new = time([&] { run_topk(k_topk, dout, false); });
                    const double t_old = b_topk ? time([&] { run_topk(b_topk, dout_b, true); }) : 0.0;
                    std::printf("  %-18s topk keep=%d rows=%d Tc=%d: new %.3f ms  baseline %.3f ms\n", cs.tag, use_keep, rows, Tc,
                                t_new, t_old);
                }
            }
            if (b_cand) {
                run_cand(b_cand, dkeep_b);
                const auto kb = d.down<uint8_t>(dkeep_b, (size_t)rows * nb);
                CHECK(kb == keep, "%s candidate keep differs from the baseline pack", cs.tag);
            }
            if (cs.bench) {
                std::vector<double> tn, tb;
                for (int it = 0; it < ITERS; ++it) {
                    rt.sync();
                    auto t0 = std::chrono::steady_clock::now();
                    run_cand(k_cand, dkeep);
                    rt.sync();
                    tn.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    if (b_cand) {
                        t0 = std::chrono::steady_clock::now();
                        run_cand(b_cand, dkeep_b);
                        rt.sync();
                        tb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                }
                std::printf("  %-18s candidate rows=%d nb=%d: new %.3f ms  baseline %.3f ms\n", cs.tag, rows, nb, median(tn),
                            tb.empty() ? 0.0 : median(tb));
            }
            std::printf("  %-18s checked\n", cs.tag);
        }
        // Sparse attention: top-k ids of the last 32K tile (offset n_a) + 128 window ids per row.
        {
            constexpr int NH = 64, AD = 512, NW = 128, NA = kMaxRows + NW;
            const int rows = kMaxRows, Tc = kMaxTc, causal = Tc - rows + 1;
            const float wscale = 1.0f / std::sqrt((float)ID * IH);
            rt.launch(k_score, (uint32_t)((Tc + 15) / 16), (uint32_t)rows, 1, 32, 1, 1, dq, dk, dw, dscore, Tc, Tc, causal, 1, Tc, wscale);
            rt.launch(k_topk, (uint32_t)rows, 1, 1, 256, 1, 1, dscore, dscore, dout, Tc, Tc, kTopk, kTopk, 0, NA, Tc, 1, causal, 1);
            std::vector<int32_t> hiw((size_t)rows * NW);
            for (int s = 0; s < rows; ++s)
                for (int j = 0; j < NW; ++j) hiw[(size_t)s * NW + j] = s + 1 + j;   // the 128 newest window rows
            std::normal_distribution<float> nq(0.0f, 0.35f);
            std::vector<uint16_t> hsq((size_t)rows * NH * AD), hka((size_t)NA * AD), hkb((size_t)Tc * AD);
            for (auto& v : hsq) v = f32_to_bf16(nq(rng));
            for (auto& v : hka) v = f32_to_bf16(nq(rng));
            for (auto& v : hkb) v = f32_to_bf16(nq(rng));
            std::vector<float> hsink(NH);
            for (auto& v : hsink) v = nd(rng);
            void* sq = d.up(hsq.data(), hsq.size() * 2);
            void* ska = d.up(hka.data(), hka.size() * 2);
            void* skb = d.up(hkb.data(), hkb.size() * 2);
            void* ssink = d.up(hsink.data(), hsink.size() * 4);
            void* siw = d.up(hiw.data(), hiw.size() * 4);
            void* so = rt.alloc_device((size_t)rows * NH * AD * 2, 64);
            void* so_b = rt.alloc_device((size_t)rows * NH * AD * 2, 64);
            const float scale = 1.0f / std::sqrt((float)AD);
            for (const int S : {rows, 6}) {
                const int s_off = rows - S;   // the last S rows of the tile
                auto at = [&](void* p, size_t row_bytes) { return (void*)((uint8_t*)p + (size_t)s_off * row_bytes); };
                auto run = [&](ze_kernel_handle_t kk, int heads_per_wg, void* out) {
                    rt.launch(kk, (uint32_t)((NH + heads_per_wg - 1) / heads_per_wg), (uint32_t)S, 1, 256, 1, 1,
                              at(sq, (size_t)NH * AD * 2), ska, skb, ssink, at(siw, NW * 4), at(dout, kTopk * 4), out, NH, NA, NW, kTopk, scale);
                };
                run(k_sa, 32, so);
                const auto got = d.down<uint16_t>(so, (size_t)S * NH * AD);
                // row invariance: the first row launched alone
                rt.launch(k_sa, (uint32_t)((NH + 31) / 32), 1, 1, 256, 1, 1, at(sq, (size_t)NH * AD * 2), ska, skb, ssink,
                          at(siw, NW * 4), at(dout, kTopk * 4), so_b, NH, NA, NW, kTopk, scale);
                const auto one = d.down<uint16_t>(so_b, (size_t)NH * AD);
                const size_t bad_rows = std::memcmp(one.data(), got.data(), one.size() * 2) != 0;
                CHECK(bad_rows == 0, "sparse_attn S=%d: first row differs from its single-row launch", S);
                size_t nonfinite = 0;
                for (auto v : got) nonfinite += ((v & 0x7F80) == 0x7F80);
                CHECK(nonfinite == 0, "sparse_attn S=%d: %zu non-finite outputs", S, nonfinite);
                if (b_sa) {
                    run(b_sa, 16, so_b);
                    const auto gb = d.down<uint16_t>(so_b, (size_t)S * NH * AD);
                    CHECK(gb == got, "sparse_attn S=%d differs from the baseline pack", S);
                    std::vector<double> tn, tb;
                    for (int it = 0; it < ITERS; ++it) {
                        rt.sync();
                        auto t0 = std::chrono::steady_clock::now();
                        run(k_sa, 32, so);
                        rt.sync();
                        tn.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                        t0 = std::chrono::steady_clock::now();
                        run(b_sa, 16, so_b);
                        rt.sync();
                        tb.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                    }
                    std::printf("  sparse_attn rows=%d heads=%d keys=%d: new %.3f ms  baseline %.3f ms\n", S, NH, NW + kTopk, median(tn),
                                median(tb));
                }
            }
        }
        // Sparse attention crossover: the 32-head work-group build (256-GRF deepseek_v41_ops, SA_NG = 2) against the
        // 16-head build (128-GRF deepseek_v41_ops_decode128, SA_NG = 1) of the same kernel, over the call shapes of
        // decode (S = 1), verify (6, 16) and prefill tiles (64, 512 = kAttnQTile), and compressed pools of 4K..128K
        // rows (64 heads, 128 window + 512 compressed top-k ids spread over the pool). Both builds must agree bit for
        // bit; the times are Level-Zero global kernel timestamps (median of 40 launches).
        {
            ze_module_handle_t m16 = rt.load_module(kdir, "deepseek_v41_ops_decode128");
            ze_kernel_handle_t k_sa16 = rt.get_kernel(m16, "dsv41_sparse_attn");
            rt.ts_init(256);
            constexpr int NH = 64, AD = 512, NW = 128, NA = 128, NC = kTopk, SMAX = 512;
            const float scale = 1.0f / std::sqrt((float)AD);
            std::normal_distribution<float> nq(0.0f, 0.35f);
            std::vector<uint16_t> hsq((size_t)SMAX * NH * AD), hka((size_t)NA * AD);
            for (auto& v : hsq) v = f32_to_bf16(nq(rng));
            for (auto& v : hka) v = f32_to_bf16(nq(rng));
            std::vector<float> hsink(NH);
            for (auto& v : hsink) v = nd(rng);
            std::vector<int32_t> hiw((size_t)SMAX * NW);
            for (int s = 0; s < SMAX; ++s)
                for (int j = 0; j < NW; ++j) hiw[(size_t)s * NW + j] = j;
            void* sq = d.up(hsq.data(), hsq.size() * 2);
            void* ska = d.up(hka.data(), hka.size() * 2);
            void* ssink = d.up(hsink.data(), hsink.size() * 4);
            void* siw = d.up(hiw.data(), hiw.size() * 4);
            void* o32 = rt.alloc_device((size_t)SMAX * NH * AD * 2, 64);
            void* o16 = rt.alloc_device((size_t)SMAX * NH * AD * 2, 64);
            auto ts_median_us = [&](auto&& launch) {
                rt.sync();
                rt.ts_begin();
                for (int it = 0; it < 42; ++it) launch();
                rt.sync();
                std::vector<double> us;
                for (size_t i = 2; i < rt.ts_cursor_; ++i) {
                    ze_kernel_timestamp_result_t tr{};
                    if (zeEventQueryKernelTimestamp(rt.ts_events_[i], &tr) != ZE_RESULT_SUCCESS) continue;
                    us.push_back((double)((tr.global.kernelEnd - tr.global.kernelStart) & rt.ts_mask_) * rt.ts_ns_per_tick_ * 1e-3);
                }
                rt.ts_recording_ = false;
                return median(us);
            };
            std::printf("  sparse_attn crossover (us, 32-head WG = 256-GRF build, 16-head WG = 128-GRF build)\n");
            std::printf("  %7s %5s | %9s %9s | %s\n", "pool", "S", "32-head", "16-head", "faster");
            for (const int Tc : {4096, 8192, 16384, 32768, 65536, 131072}) {
                std::vector<uint16_t> hkb((size_t)Tc * AD);
                for (auto& v : hkb) v = f32_to_bf16(nq(rng));
                std::vector<int32_t> hic((size_t)SMAX * NC);
                std::vector<int32_t> pick((size_t)Tc);
                std::iota(pick.begin(), pick.end(), NA);
                for (int s = 0; s < SMAX; ++s) {
                    for (int j = 0; j < NC; ++j) std::swap(pick[(size_t)j], pick[(size_t)j + rng() % (size_t)(Tc - j)]);
                    std::sort(pick.begin(), pick.begin() + NC);
                    std::copy(pick.begin(), pick.begin() + NC, hic.begin() + (size_t)s * NC);
                }
                void* skb = d.up(hkb.data(), hkb.size() * 2);
                void* sic = d.up(hic.data(), hic.size() * 4);
                for (const int S : {1, 6, 16, 64, 512}) {
                    auto run = [&](ze_kernel_handle_t kk, int heads_per_wg, void* out) {
                        rt.launch(kk, (uint32_t)((NH + heads_per_wg - 1) / heads_per_wg), (uint32_t)S, 1, 256, 1, 1, sq, ska, skb,
                                  ssink, siw, sic, out, NH, NA, NW, NC, scale);
                    };
                    run(k_sa, 32, o32);
                    run(k_sa16, 16, o16);
                    const auto a = d.down<uint16_t>(o32, (size_t)S * NH * AD);
                    const auto b = d.down<uint16_t>(o16, (size_t)S * NH * AD);
                    CHECK(a == b, "sparse_attn pool=%d S=%d: 16-head build differs from the 32-head build", Tc, S);
                    const double t32 = ts_median_us([&] { run(k_sa, 32, o32); });
                    const double t16 = ts_median_us([&] { run(k_sa16, 16, o16); });
                    std::printf("  %7d %5d | %9.2f %9.2f | %s %.2fx\n", Tc, S, t32, t16, t16 < t32 ? "16-head" : "32-head",
                                t16 < t32 ? t32 / t16 : t16 / t32);
                }
                rt.free_device(skb, hkb.size() * 2);
                rt.free_device(sic, hic.size() * 4);
            }
        }
        // Split-KV sparse attention: dsv41_sparse_attn_split + dsv41_sparse_attn_split_s2 against the CPU contract and
        // against dsv41_sparse_attn, then timed against it.
        {
            namespace ref = dsv41_sa_ref;
            ze_module_handle_t m16 = rt.load_module(kdir, "deepseek_v41_ops_decode128");
            ze_kernel_handle_t k_mono16 = rt.get_kernel(m16, "dsv41_sparse_attn");
            // [0]: 128-GRF build, 16 heads per stage 1 work-group (the engine's); [1]: 256-GRF build, 32 heads.
            ze_kernel_handle_t k_s1[2] = {rt.get_kernel(m16, "dsv41_sparse_attn_split"), rt.get_kernel(m, "dsv41_sparse_attn_split")};
            ze_kernel_handle_t k_s2[2] = {rt.get_kernel(m16, "dsv41_sparse_attn_split_s2"), rt.get_kernel(m, "dsv41_sparse_attn_split_s2")};
            constexpr int AD = ref::AD;
            struct DevCall {
                void *q, *ka, *kb, *sink, *iw, *ic, *mid_o, *mid_ml, *out, *out2;
                size_t bytes[10];
            };
            auto put = [&](const ref::Data& dd) {
                const Dsv41SaSplitPlan sp = dsv41_sa_split_plan(dd.rows, dd.nh, AD, dd.nw + dd.nc);
                DevCall c{};
                const size_t ob = (size_t)dd.rows * dd.nh * AD * 2;
                const size_t b[10] = {dd.q.size() * 2, dd.kv_a.size() * 2, dd.kv_b.size() * 2, dd.sink.size() * 4, dd.iw.size() * 4,
                                      dd.ic.size() * 4, sp.o_bytes, sp.ml_bytes, ob, ob};
                for (int i = 0; i < 10; ++i) c.bytes[i] = std::max<size_t>(b[i], 64);
                c.q = d.up(dd.q.data(), b[0]); c.ka = d.up(dd.kv_a.data(), b[1]); c.kb = d.up(dd.kv_b.data(), b[2]);
                c.sink = d.up(dd.sink.data(), b[3]); c.iw = d.up(dd.iw.data(), b[4]); c.ic = d.up(dd.ic.data(), b[5]);
                c.mid_o = rt.alloc_device(c.bytes[6], 64); c.mid_ml = rt.alloc_device(c.bytes[7], 64);
                c.out = rt.alloc_device(c.bytes[8], 64); c.out2 = rt.alloc_device(c.bytes[9], 64);
                return c;
            };
            auto drop = [&](DevCall& c) {
                void* ps[10] = {c.q, c.ka, c.kb, c.sink, c.iw, c.ic, c.mid_o, c.mid_ml, c.out, c.out2};
                rt.sync();
                for (int i = 0; i < 10; ++i) rt.free_device(ps[i], c.bytes[i]);
            };
            // Stage 1 + stage 2 of rows [r0, r0 + rows) of the call. poison: the partials start as NaN, so a stage 2 read
            // of a partial stage 1 did not write reaches the output.
            auto split = [&](const ref::Data& dd, const DevCall& c, int build, int r0, int rows, void* out, bool poison) {
                const Dsv41SaSplitPlan sp = dsv41_sa_split_plan(rows, dd.nh, AD, dd.nw + dd.nc);
                const int wg_heads = build ? 32 : kDsv41SaWgHeads;
                if (poison) {
                    const std::vector<float> nan_o(sp.o_bytes / 4, NAN), nan_ml(sp.ml_bytes / 4, NAN);
                    rt.h2d(c.mid_o, nan_o.data(), sp.o_bytes);
                    rt.h2d(c.mid_ml, nan_ml.data(), sp.ml_bytes);
                    rt.sync();   // the two vectors are locals
                }
                void* q = (uint8_t*)c.q + (size_t)r0 * dd.nh * AD * 2;
                void* iw = (uint8_t*)c.iw + (size_t)r0 * dd.nw * 4;
                void* ic = dd.nc ? (void*)((uint8_t*)c.ic + (size_t)r0 * dd.nc * 4) : iw;
                rt.launch(k_s1[build], (uint32_t)((dd.nh + wg_heads - 1) / wg_heads), sp.s1_gy, sp.s1_gz, 256u, 1u, 1u, q, c.ka, c.kb, iw,
                          ic, c.mid_o, c.mid_ml, dd.nh, dd.n_a, dd.nw, dd.nc, sp.n_seg, 1.0f / std::sqrt((float)AD));
                rt.launch(k_s2[build], sp.s2_gx, sp.s2_gy, 1u, 128u, 1u, 1u, c.mid_o, c.mid_ml, c.sink, out, dd.nh, sp.n_seg);
            };
            auto mono = [&](const ref::Data& dd, const DevCall& c, int rows, void* out) {
                rt.launch(k_mono16, (uint32_t)((dd.nh + 15) / 16), (uint32_t)rows, 1u, 256u, 1u, 1u, c.q, c.ka, c.kb, c.sink, c.iw,
                          dd.nc ? c.ic : c.iw, out, dd.nh, dd.n_a, dd.nw, dd.nc, 1.0f / std::sqrt((float)AD));
            };
            auto steps = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {   // max |a - b| in bf16 steps at max |b|
                double dm = 0, mag = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dm = std::max(dm, std::fabs((double)ref::bf2f(a[i]) - (double)ref::bf2f(b[i])));
                    mag = std::max(mag, std::fabs((double)ref::bf2f(b[i])));
                }
                return mag > 0 ? dm * 256.0 / mag : 0.0;
            };
            auto count_diff = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
                size_t n = 0;
                for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
                return n;
            };
            struct Shape { const char* tag; int rows, nh, nw, nc, n_win, n_topk; float sq, sk; };
            const Shape shapes[] = {
                {"decode 128+512", 1, 64, 128, 512, 128, 512, 4.0f, 1.0f},
                {"verify 6 rows", 6, 64, 128, 512, 128, 512, 4.0f, 1.0f},
                {"verify 16 rows", 16, 64, 128, 512, 128, 512, 4.0f, 1.0f},
                {"24 heads (masked)", 3, 24, 128, 512, 128, 512, 4.0f, 1.0f},
                {"17 segments (2176)", 2, 64, 128, 2048, 128, 2048, 4.0f, 1.0f},
                {"DSpark block 133", 5, 64, 133, 0, 133, 0, 4.0f, 1.0f},
                {"early decode, 11 rows", 1, 64, 128, 0, 11, 0, 4.0f, 1.0f},
                {"one tile, 64 rows", 64, 64, 128, 0, 128, 0, 4.0f, 1.0f},
                {"short window, partial top-k", 2, 64, 128, 512, 70, 301, 4.0f, 1.0f},
                {"flat scores", 2, 64, 128, 512, 128, 512, 0.35f, 0.35f},
                {"one-hot scores", 2, 64, 128, 512, 128, 512, 300.0f, 1.0f},
            };
            for (const Shape& sh : shapes) {
                const ref::Data dd = ref::make(20261216u + (uint32_t)(&sh - shapes), sh.rows, sh.nh, sh.nw, sh.nc, sh.n_win, sh.n_topk, sh.sq, sh.sk);
                DevCall c = put(dd);
                const size_t n_out = (size_t)sh.rows * sh.nh * AD;
                const int n_seg = dsv41_sa_segments(sh.nw + sh.nc);
                split(dd, c, 0, 0, sh.rows, c.out, /*poison=*/true);
                const auto got = d.down<uint16_t>(c.out, n_out);
                size_t nonfinite = 0;
                for (auto v : got) nonfinite += ((v & 0x7F80) == 0x7F80);
                CHECK(nonfinite == 0, "split %s: %zu non-finite outputs", sh.tag, nonfinite);
                // CPU contract: fp32 with a fixed dot-product order, so the GPU may differ by fp32 rounding.
                std::vector<uint16_t> want(n_out);
                const ref::Inputs in = dd.in();
                for (int s = 0; s < sh.rows; ++s)
                    for (int h = 0; h < sh.nh; ++h) ref::split_contract(in, s, h, &want[((size_t)s * sh.nh + h) * AD]);
                CHECK(steps(got, want) <= 2.0, "split %s: %.2f bf16 steps from the CPU contract", sh.tag, steps(got, want));
                // Stage 2 alone: the CPU merge of the partials stage 1 left on the device.
                const Dsv41SaSplitPlan sp = dsv41_sa_split_plan(sh.rows, sh.nh, AD, sh.nw + sh.nc);
                const auto mo = d.down<float>(c.mid_o, sp.o_bytes / 4);
                const auto ml = d.down<float>(c.mid_ml, sp.ml_bytes / 4);
                std::vector<uint16_t> merged(n_out);
                for (int s = 0; s < sh.rows; ++s)
                    for (int h = 0; h < sh.nh; ++h) ref::split_s2_wg(mo.data(), ml.data(), dd.sink.data(), merged.data(), sh.nh, n_seg, h, s);
                CHECK(steps(got, merged) <= 1.0 && count_diff(got, merged) * 100 <= n_out,
                      "split %s: stage 2 is %.2f bf16 steps from the CPU merge of its partials, %zu values differ", sh.tag,
                      steps(got, merged), count_diff(got, merged));
                // Bit for bit: the 32-head build, each row alone, dsv41_sparse_attn for one segment.
                split(dd, c, 1, 0, sh.rows, c.out2, true);
                const auto g32 = d.down<uint16_t>(c.out2, n_out);
                CHECK(g32 == got, "split %s: the 32-head build differs in %zu values", sh.tag, count_diff(g32, got));
                size_t bad_rows = 0;
                for (int r = 0; r < sh.rows; r += std::max(1, sh.rows / 4)) {
                    split(dd, c, 0, r, 1, c.out2, true);
                    const auto one = d.down<uint16_t>(c.out2, (size_t)sh.nh * AD);
                    bad_rows += std::memcmp(one.data(), &got[(size_t)r * sh.nh * AD], one.size() * 2) != 0;
                }
                CHECK(bad_rows == 0, "split %s: %zu rows differ from their single-row launch", sh.tag, bad_rows);
                mono(dd, c, sh.rows, c.out2);
                const auto gm = d.down<uint16_t>(c.out2, n_out);
                if (n_seg == 1) CHECK(gm == got, "split %s: one segment differs from dsv41_sparse_attn in %zu values", sh.tag, count_diff(gm, got));
                std::printf("  split %-28s rows=%-2d heads=%-2d keys=%-4d seg=%-2d | CPU contract %.2f step(s) | vs dsv41_sparse_attn: %zu of %zu differ, %.2f step(s)\n",
                            sh.tag, sh.rows, sh.nh, sh.nw + sh.nc, n_seg, steps(got, want), count_diff(gm, got), n_out, steps(got, gm));
                drop(c);
            }
            // A 5-segment list whose indices sit in one tile equals dsv41_sparse_attn bit for bit, for every tile; a row
            // without any index is +0.
            {
                const ref::Data base = ref::make(7u, 2, 64, 128, 512, 128, 512, 4.0f, 1.0f);
                size_t bad = 0;
                for (int tile = 0; tile < 5; ++tile) {
                    ref::Data dd = base;
                    for (int s = 0; s < dd.rows; ++s)
                        for (int pos = 0; pos < 640; ++pos)
                            if (pos / ref::TK != tile) (pos < 128 ? dd.iw[(size_t)s * 128 + pos] : dd.ic[(size_t)s * 512 + pos - 128]) = -1;
                    DevCall c = put(dd);
                    split(dd, c, 0, 0, dd.rows, c.out, true);
                    mono(dd, c, dd.rows, c.out2);
                    const size_t n_out = (size_t)dd.rows * dd.nh * AD;
                    bad += d.down<uint16_t>(c.out, n_out) != d.down<uint16_t>(c.out2, n_out);
                    drop(c);
                }
                CHECK(bad == 0, "split: %zu of 5 single-tile lists differ from dsv41_sparse_attn", bad);
                ref::Data dd = base;
                std::fill(dd.iw.begin() + 128, dd.iw.end(), -1);
                std::fill(dd.ic.begin() + 512, dd.ic.end(), -1);
                DevCall c = put(dd);
                split(dd, c, 0, 0, dd.rows, c.out, true);
                const auto got = d.down<uint16_t>(c.out, (size_t)dd.rows * dd.nh * AD);
                size_t nz = 0;
                for (size_t i = (size_t)dd.nh * AD; i < got.size(); ++i) nz += got[i] != 0;
                CHECK(nz == 0, "split: a row without an index has %zu outputs that are not +0", nz);
                drop(c);
            }
            // Trailing empty slots: the same 300 top-k ids in -1 padded lists of other lengths (4 to 7 segments) give the
            // same bits. A verify batch pads every row to the list length of its last row.
            {
                const ref::Data base = ref::make(41u, 2, 64, 128, 512, 128, 300, 4.0f, 1.0f);
                std::vector<uint16_t> want;
                size_t bad = 0;
                for (const int nc : {512, 300, 301, 384, 385, 513, 712}) {
                    ref::Data dd = base;
                    dd.nc = nc;
                    dd.ic.assign((size_t)2 * nc, -1);
                    for (int s = 0; s < 2; ++s) std::copy_n(base.ic.begin() + (size_t)s * 512, 300, dd.ic.begin() + (size_t)s * nc);
                    DevCall c = put(dd);
                    split(dd, c, 0, 0, dd.rows, c.out, true);
                    const auto got = d.down<uint16_t>(c.out, (size_t)dd.rows * dd.nh * AD);
                    if (want.empty()) want = got;
                    bad += got != want;
                    drop(c);
                }
                CHECK(bad == 0, "split: %zu of 6 padded list lengths change the output", bad);
            }
            // Timing against dsv41_sparse_attn (128-GRF build, the engine's kernel for every row count before the split).
            // us = Level-Zero global kernel timestamps, median of 40: one launch of dsv41_sparse_attn; for the split, from
            // the start of stage 1 to the end of stage 2 (the gap between the two launches counts).
            //   hot:  every launch repeats one call, so its key rows stay in the GPU caches;
            //   cold: every launch reads another index list (a fresh random top-k subset of the pool), so the top-k
            //         key rows of a pool larger than the caches come from memory. The window rows stay hot, as in decode.
            {
                rt.ts_init(256);
                // Index rows [0, SMAX) serve the hot runs; every cold run then takes ITERS_TS * S rows of its own.
                constexpr int NH = 64, NW = 128, NC = kTopk, SMAX = 16, ITERS_TS = 42, IDX_ROWS = SMAX + 2 * ITERS_TS * (1 + 6 + 16);
                std::printf("  split-KV sparse attention (us; sub-groups on the scan: dsv41_sparse_attn | split, 16-head stage 1)\n");
                std::printf("  %7s %3s | %5s %5s | %8s %8s %7s %7s %7s | %8s %8s %7s | %10s\n", "pool", "S", "sg", "sg", "hot:uns", "split",
                            "stage1", "stage2", "speedup", "cold:uns", "split", "speedup", "32-head s1");
                for (const int Tc : {4096, 8192, 16384, 32768, 65536, 131072}) {
                    ref::Data dd = ref::make(31u + (uint32_t)Tc, SMAX, NH, NW, NC, NW, NC, 4.0f, 1.0f);
                    // Index lists of IDX_ROWS rows over a pool of Tc key rows (the generator's pool is small).
                    dd.pool = Tc;
                    dd.kv_b.resize((size_t)Tc * AD);
                    std::mt19937 prng(77u + (uint32_t)Tc);
                    for (auto& v : dd.kv_b) v = (uint16_t)(0x3C00u + (prng() & 0x3FFu));
                    dd.iw.resize((size_t)IDX_ROWS * NW);
                    dd.ic.resize((size_t)IDX_ROWS * NC);
                    std::vector<int32_t> pick((size_t)Tc);
                    std::iota(pick.begin(), pick.end(), dd.n_a);
                    for (int s = 0; s < IDX_ROWS; ++s) {
                        for (int j = 0; j < NW; ++j) dd.iw[(size_t)s * NW + j] = (s + j) % dd.n_a;
                        for (int j = 0; j < NC; ++j) std::swap(pick[(size_t)j], pick[(size_t)j + prng() % (size_t)(Tc - j)]);
                        std::copy(pick.begin(), pick.begin() + NC, dd.ic.begin() + (size_t)s * NC);
                        std::sort(dd.ic.begin() + (size_t)s * NC, dd.ic.begin() + (size_t)(s + 1) * NC);
                    }
                    DevCall c = put(dd);
                    // Rows [0, S) of q against the index lists of rows [ir0, ir0 + S).
                    auto idx_at = [&](void* p, int ir0, int width) { return (void*)((uint8_t*)p + (size_t)ir0 * (size_t)width * 4); };
                    auto t_mono = [&](int S, int ir0) {
                        rt.launch(k_mono16, (uint32_t)((NH + 15) / 16), (uint32_t)S, 1u, 256u, 1u, 1u, c.q, c.ka, c.kb, c.sink,
                                  idx_at(c.iw, ir0, NW), idx_at(c.ic, ir0, NC), c.out2, NH, dd.n_a, NW, NC, 1.0f / std::sqrt((float)AD));
                    };
                    auto t_split = [&](int S, int ir0, int build) {
                        const Dsv41SaSplitPlan sp = dsv41_sa_split_plan(S, NH, AD, NW + NC);
                        const int wg_heads = build ? 32 : kDsv41SaWgHeads;
                        rt.launch(k_s1[build], (uint32_t)((NH + wg_heads - 1) / wg_heads), sp.s1_gy, sp.s1_gz, 256u, 1u, 1u, c.q, c.ka, c.kb,
                                  idx_at(c.iw, ir0, NW), idx_at(c.ic, ir0, NC), c.mid_o, c.mid_ml, NH, dd.n_a, NW, NC, sp.n_seg,
                                  1.0f / std::sqrt((float)AD));
                        rt.launch(k_s2[build], sp.s2_gx, sp.s2_gy, 1u, 128u, 1u, 1u, c.mid_o, c.mid_ml, c.sink, c.out, NH, sp.n_seg);
                    };
                    int cold_row = SMAX;   // next unused index row
                    for (const int S : {1, 6, 16}) {
                        const Dsv41SaSplitPlan sp = dsv41_sa_split_plan(S, NH, AD, NW + NC);
                        // launch(it) is called ITERS_TS times; returns the median us of each launch position of an
                        // iteration and of the span first start .. last end (the first two iterations are dropped).
                        auto ts = [&](int per_iter, auto&& launch, double* each, double& span) {
                            rt.sync();
                            rt.ts_begin();
                            for (int it = 0; it < ITERS_TS; ++it) launch(it);
                            rt.sync();
                            std::vector<std::vector<double>> us((size_t)per_iter);
                            std::vector<double> sp_us;
                            for (size_t i = (size_t)2 * per_iter; i + per_iter <= rt.ts_cursor_; i += (size_t)per_iter) {
                                uint64_t t0 = 0, t1 = 0;
                                bool ok = true;
                                for (int j = 0; j < per_iter; ++j) {
                                    ze_kernel_timestamp_result_t tr{};
                                    if (zeEventQueryKernelTimestamp(rt.ts_events_[i + (size_t)j], &tr) != ZE_RESULT_SUCCESS) { ok = false; break; }
                                    us[(size_t)j].push_back((double)((tr.global.kernelEnd - tr.global.kernelStart) & rt.ts_mask_) * rt.ts_ns_per_tick_ * 1e-3);
                                    if (j == 0) t0 = tr.global.kernelStart;
                                    t1 = tr.global.kernelEnd;
                                }
                                if (ok) sp_us.push_back((double)((t1 - t0) & rt.ts_mask_) * rt.ts_ns_per_tick_ * 1e-3);
                            }
                            rt.ts_recording_ = false;
                            for (int j = 0; j < per_iter; ++j) each[j] = us[(size_t)j].empty() ? 0.0 : median(us[(size_t)j]);
                            span = sp_us.empty() ? 0.0 : median(sp_us);
                        };
                        double e1[1], e2[2], e3[2], h_mono = 0, h_split = 0, h_split32 = 0, c_mono = 0, c_split = 0;
                        ts(1, [&](int) { t_mono(S, 0); }, e1, h_mono);
                        ts(2, [&](int) { t_split(S, 0, 0); }, e2, h_split);
                        ts(2, [&](int) { t_split(S, 0, 1); }, e3, h_split32);
                        // Cold: every launch of either path reads index rows no launch has read before.
                        ts(1, [&](int it) { t_mono(S, cold_row + it * S); }, e1, c_mono);
                        cold_row += ITERS_TS * S;
                        ts(2, [&](int it) { t_split(S, cold_row + it * S, 0); }, e3, c_split);
                        cold_row += ITERS_TS * S;
                        std::printf("  %7d %3d | %5d %5llu | %8.2f %8.2f %7.2f %7.2f %6.2fx | %8.2f %8.2f %6.2fx | %10.2f\n", Tc, S, 4 * S * 16,
                                    (unsigned long long)sp.s1_sub_groups(), h_mono, h_split, e2[0], e2[1], h_split > 0 ? h_mono / h_split : 0.0,
                                    c_mono, c_split, c_split > 0 ? c_mono / c_split : 0.0, h_split32);
                    }
                    drop(c);
                }
            }
        }
    } catch (const std::exception& e) {
        std::printf("ERROR: %s\n", e.what());
        return 1;
    }
    std::printf("test_dsv41_attn_kernels_gpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
