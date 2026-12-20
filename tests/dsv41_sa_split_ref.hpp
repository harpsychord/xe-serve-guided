// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// CPU models of the DeepSeek-V4.1 sparse MQA attention kernels (kernels/deepseek_v41_ops.cl), shared by
// tests/test_dsv41_sa_split_cpu.cpp and tests/test_dsv41_attn_kernels_gpu.cpp.
//
//   mono_kernel / split_kernels   follow the kernel sources statement by statement: the same work-group, sub-group and
//                                 lane roles, the same local-memory arrays, one loop over the sub-groups per barrier.
//   mono_contract / split_contract  compute one (row, head) straight from the arithmetic the kernel comments state,
//                                 with no work-group structure.
//   exact_f64                     the mathematical softmax attention in fp64 (no bf16 rounding of the probabilities).
//
// A kernel model equal to its contract bit for bit shows that the index mapping of the kernel (key chunks, head
// groups, dim slices, segment partials) computes that contract. Three primitives stand in for hardware operations and
// are shared by every model, so the comparisons do not depend on how the hardware orders them:
//   dpas     C[m][n] += sum over k < 16 of A[m][k] * B[k][n], added in k order (each bf16 product is exact in fp32)
//   red16    sub_group_reduce_add: a balanced tree over the 16 lanes
//   std::exp the fp32 exponential
// The GPU test checks the real kernels against these models within fp32 rounding, and against each other bit for bit.

#include "../src/dsv41_sa_split.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace dsv41_sa_ref {

constexpr int AD = 512;   // head dim
constexpr int TK = 128;   // indices per tile / segment
constexpr int SG = 16;    // sub-group size

inline float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f2bf(float f) {   // round to nearest even, as the kernels do
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

struct Inputs {
    const uint16_t* q = nullptr;      // [rows, n_heads, AD] bf16
    const uint16_t* kv_a = nullptr;   // [n_a, AD] bf16 (row 0 must be finite)
    const uint16_t* kv_b = nullptr;   // index id >= n_a reads kv_b[id - n_a]
    const float* sink = nullptr;      // [n_heads]
    const int32_t* idx_w = nullptr;   // [rows, nw], -1 = empty
    const int32_t* idx_c = nullptr;   // [rows, nc]
    int n_heads = 0, n_a = 0, nw = 0, nc = 0;
    float scale = 0.0f;
};

inline int sa_index(const int32_t* iw, const int32_t* ic, int nw, int topk, int pos) {
    return pos < nw ? iw[pos] : (pos < topk ? ic[pos - nw] : -1);
}
inline const uint16_t* sa_row(const Inputs& in, int id) {
    return id < in.n_a ? in.kv_a + (size_t)id * AD : in.kv_b + (size_t)(id - in.n_a) * AD;
}

// intel_sub_group_bf16_bf16_matrix_mad_k16 of one sub-group: a[k][m] (short8 of lane k), b[n][k] (the 16 bf16 of lane
// n), acc[n][m] (float8 of lane n).
inline void dpas(const uint16_t a[SG][8], const uint16_t b[SG][SG], float acc[SG][8]) {
    for (int n = 0; n < SG; ++n)
        for (int m = 0; m < 8; ++m) {
            float c = acc[n][m];
            for (int k = 0; k < SG; ++k) c = std::fma(bf2f(a[k][m]), bf2f(b[n][k]), c);
            acc[n][m] = c;
        }
}
inline float red16(const float v[SG]) {
    float t[SG];
    for (int i = 0; i < SG; ++i) t[i] = v[i];
    for (int w = SG; w > 1; w /= 2)
        for (int i = 0; i < w / 2; ++i) t[i] = t[2 * i] + t[2 * i + 1];
    return t[0];
}

// ---------------------------------------------------------------------------------------------------------------
// Test data of one call.
// ---------------------------------------------------------------------------------------------------------------
struct Data {
    int rows = 1, nh = 64, nw = 128, nc = 0, n_a = 128, pool = 0;
    std::vector<uint16_t> q, kv_a, kv_b;
    std::vector<float> sink;
    std::vector<int32_t> iw, ic;
    Inputs in() const {
        Inputs i;
        i.q = q.data(); i.kv_a = kv_a.data(); i.kv_b = kv_b.data(); i.sink = sink.data();
        i.idx_w = iw.data(); i.idx_c = nc ? ic.data() : iw.data();
        i.n_heads = nh; i.n_a = n_a; i.nw = nw; i.nc = nc;
        i.scale = 1.0f / std::sqrt((float)AD);
        return i;
    }
    // The same data as a call of one row (row r).
    Inputs row(int r) const {
        Inputs i = in();
        i.q = q.data() + (size_t)r * nh * AD;
        i.idx_w = iw.data() + (size_t)r * nw;
        i.idx_c = nc ? ic.data() + (size_t)r * nc : i.idx_w;
        return i;
    }
};

// Window ids fill the list from the front (the newest n_win rows of kv_a, then -1), top-k ids are a sorted random
// subset of the pool (offset n_a), -1 padded at the end. sq / sk: std of the queries / keys (scores have std sq * sk).
inline Data make(uint32_t seed, int rows, int nh, int nw, int nc, int n_win, int n_topk, float sq, float sk) {
    Data d;
    d.rows = rows; d.nh = nh; d.nw = nw; d.nc = nc;
    d.n_a = std::max(nw, 1);
    d.pool = std::max(4 * nc, 16);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    d.q.resize((size_t)rows * nh * AD);
    d.kv_a.resize((size_t)d.n_a * AD);
    d.kv_b.resize((size_t)d.pool * AD);
    for (auto& v : d.q) v = f2bf(nd(rng) * sq);
    for (auto& v : d.kv_a) v = f2bf(nd(rng) * sk);
    for (auto& v : d.kv_b) v = f2bf(nd(rng) * sk);
    d.sink.resize((size_t)nh);
    for (auto& v : d.sink) v = nd(rng);
    d.iw.assign((size_t)rows * nw, -1);
    d.ic.assign((size_t)rows * std::max(nc, 1), -1);
    std::vector<int> pick((size_t)d.pool);
    for (int s = 0; s < rows; ++s) {
        for (int j = 0; j < std::min(n_win, nw); ++j) d.iw[(size_t)s * nw + j] = (s + j) % d.n_a;
        std::iota(pick.begin(), pick.end(), 0);
        const int k = std::min(n_topk, nc);
        for (int j = 0; j < k; ++j) std::swap(pick[(size_t)j], pick[(size_t)j + rng() % (size_t)(d.pool - j)]);
        std::sort(pick.begin(), pick.begin() + k);
        for (int j = 0; j < k; ++j) d.ic[(size_t)s * nc + j] = d.n_a + pick[(size_t)j];
    }
    return d;
}

// ---------------------------------------------------------------------------------------------------------------
// dsv41_sparse_attn, one work-group (gx, s). ng = SA_NG: 1 in the 128-GRF build, 2 in the 256-GRF build.
// ---------------------------------------------------------------------------------------------------------------
inline void mono_wg(const Inputs& in, int ng, int gx, int s, uint16_t* o) {
    const int HG = 2 * ng, wg_h0 = gx * 8 * HG, nh = in.n_heads, topk = in.nw + in.nc;
    const int32_t* iw = in.idx_w + (size_t)s * in.nw;
    const int32_t* ic = in.idx_c + (size_t)s * in.nc;
    std::vector<uint16_t> q_slm((size_t)HG * 32 * SG * 8);               // [head group][16-dim tile][dim][head]
    std::vector<uint16_t> p_slm((size_t)2 * HG * 8 * SG * 8);            // [buffer][head group][chunk][key][head]
    std::vector<float> m_slm((size_t)2 * HG * 8 * 8), ps_slm((size_t)2 * HG * 8 * 8);   // [buffer][head group][chunk][head]
    auto Q = [&](int hg, int dt, int d, int h) -> uint16_t& { return q_slm[(((size_t)hg * 32 + dt) * SG + d) * 8 + h]; };
    auto P = [&](int b, int hg, int c, int k, int h) -> uint16_t& { return p_slm[((((size_t)b * HG + hg) * 8 + c) * SG + k) * 8 + h]; };
    auto M = [&](int b, int hg, int c, int h) -> float& { return m_slm[(((size_t)b * HG + hg) * 8 + c) * 8 + h]; };
    auto PS = [&](int b, int hg, int c, int h) -> float& { return ps_slm[(((size_t)b * HG + hg) * 8 + c) * 8 + h]; };
    for (int i = 0; i < 8 * HG * AD; ++i) {
        const int hh = i >> 9, d = i & (AD - 1), h = wg_h0 + hh;
        Q(hh >> 3, d >> 4, d & 15, hh & 7) = h < nh ? in.q[((size_t)s * nh + h) * AD + d] : (uint16_t)0;
    }
    // Per sub-group registers: acc[sg][g][t][lane][m], softmax state per lane.
    std::vector<float> acc((size_t)SG * ng * 4 * SG * 8, 0.0f), smax((size_t)SG * ng * SG, -1e30f), sum_exp((size_t)SG * ng * SG, 0.0f);
    auto ACC = [&](int sg, int g, int t) { return (float(*)[8]) & acc[(((size_t)sg * ng + g) * 4 + t) * SG * 8]; };
    auto ST = [&](std::vector<float>& v, int sg, int g, int lane) -> float& { return v[((size_t)sg * ng + g) * SG + lane]; };
    std::vector<float> sc((size_t)SG * ng * SG * 8), nm0v((size_t)SG * ng * SG), nm1v((size_t)SG * ng * SG);
    auto SC = [&](int sg, int g) { return (float(*)[8]) & sc[((size_t)sg * ng + g) * SG * 8]; };
    int buf = 0;
    for (int base = 0; base < topk; base += TK) {
        int any0 = 0, any1 = 0;
        for (int i = 0; i < 64; ++i) {
            any0 |= sa_index(iw, ic, in.nw, topk, base + i) >= 0;
            any1 |= sa_index(iw, ic, in.nw, topk, base + 64 + i) >= 0;
        }
        if (!any0 && !any1) continue;
        // 1. Q.K^T (lane = key), chunk max
        for (int sg = 0; sg < SG; ++sg) {
            const int g0 = ng * (sg & 1), part = sg >> 1;
            int idq[SG];
            for (int l = 0; l < SG; ++l) idq[l] = sa_index(iw, ic, in.nw, topk, base + part * SG + l);
            for (int g = 0; g < ng; ++g) {
                float (*c)[8] = SC(sg, g);
                for (int l = 0; l < SG; ++l)
                    for (int m = 0; m < 8; ++m) c[l][m] = 0.0f;
                for (int dt = 0; dt < AD / SG; ++dt) {
                    uint16_t a[SG][8], b[SG][SG];
                    for (int l = 0; l < SG; ++l) {
                        for (int m = 0; m < 8; ++m) a[l][m] = Q(g0 + g, dt, l, m);
                        const uint16_t* kr = idq[l] >= 0 ? sa_row(in, idq[l]) : in.kv_a;
                        for (int k = 0; k < SG; ++k) b[l][k] = idq[l] >= 0 ? kr[dt * SG + k] : (uint16_t)0;
                    }
                    dpas(a, b, c);
                }
                for (int l = 0; l < SG; ++l)
                    for (int m = 0; m < 8; ++m) c[l][m] = idq[l] >= 0 ? c[l][m] * in.scale : -INFINITY;
                for (int r = 0; r < 8; ++r) {
                    float mx = -INFINITY;   // sub_group_reduce_max
                    for (int l = 0; l < SG; ++l) mx = std::fmax(mx, c[l][r]);
                    M(buf, g0 + g, part, r) = mx;
                }
            }
        }
        // 2. running max after each block, probabilities, chunk sums
        for (int sg = 0; sg < SG; ++sg) {
            const int g0 = ng * (sg & 1), part = sg >> 1;
            for (int g = 0; g < ng; ++g) {
                const int hg = g0 + g;
                float (*c)[8] = SC(sg, g);
                float nmb[SG];
                for (int l = 0; l < SG; ++l) {
                    const int r8 = l & 7;
                    const float bmax0 = std::fmax(std::fmax(M(buf, hg, 0, r8), M(buf, hg, 1, r8)), std::fmax(M(buf, hg, 2, r8), M(buf, hg, 3, r8)));
                    const float bmax1 = std::fmax(std::fmax(M(buf, hg, 4, r8), M(buf, hg, 5, r8)), std::fmax(M(buf, hg, 6, r8), M(buf, hg, 7, r8)));
                    const float n0 = std::fmax(ST(smax, sg, g, l), bmax0), n1 = std::fmax(n0, bmax1);
                    ST(nm0v, sg, g, l) = n0;
                    ST(nm1v, sg, g, l) = n1;
                    nmb[l] = part < 4 ? n0 : n1;
                }
                for (int r = 0; r < 8; ++r) {
                    float p[SG];
                    for (int l = 0; l < SG; ++l) {
                        p[l] = std::exp(c[l][r] - nmb[r]);   // sub_group_broadcast(nmb, r)
                        P(buf, hg, part, l, r) = f2bf(p[l]);
                    }
                    PS(buf, hg, part, r) = red16(p);
                }
            }
        }
        // 3. P.V over the two blocks, then the softmax state
        for (int sg = 0; sg < SG; ++sg) {
            const int g0 = ng * (sg & 1), part = sg >> 1;
            for (int blk = 0; blk < 2; ++blk) {
                if (!(blk ? any1 : any0)) continue;
                for (int g = 0; g < ng; ++g)
                    for (int t = 0; t < 4; ++t) {
                        float (*ac)[8] = ACC(sg, g, t);
                        for (int l = 0; l < SG; ++l)
                            for (int m = 0; m < 8; ++m) {
                                const float n0 = ST(nm0v, sg, g, m), n1 = ST(nm1v, sg, g, m);   // lane m holds head m
                                ac[l][m] *= blk ? std::exp(n0 - n1) : std::exp(ST(smax, sg, g, m) - n0);
                            }
                    }
                for (int c = 0; c < 4; ++c) {
                    for (int t = 0; t < 4; ++t) {
                        uint16_t b[SG][SG];
                        for (int l = 0; l < SG; ++l)
                            for (int j = 0; j < SG; ++j) {
                                const int idj = sa_index(iw, ic, in.nw, topk, base + blk * 64 + c * SG + j);
                                b[l][j] = sa_row(in, idj > 0 ? idj : 0)[part * 64 + t * SG + l];
                            }
                        for (int g = 0; g < ng; ++g) {
                            uint16_t a[SG][8];
                            for (int j = 0; j < SG; ++j)
                                for (int m = 0; m < 8; ++m) a[j][m] = P(buf, g0 + g, blk * 4 + c, j, m);
                            dpas(a, b, ACC(sg, g, t));
                        }
                    }
                }
            }
            for (int g = 0; g < ng; ++g) {
                const int hg = g0 + g;
                for (int l = 0; l < SG; ++l) {
                    const int r8 = l & 7;
                    const float ps0 = ((PS(buf, hg, 0, r8) + PS(buf, hg, 1, r8)) + PS(buf, hg, 2, r8)) + PS(buf, hg, 3, r8);
                    const float ps1 = ((PS(buf, hg, 4, r8) + PS(buf, hg, 5, r8)) + PS(buf, hg, 6, r8)) + PS(buf, hg, 7, r8);
                    const float n0 = ST(nm0v, sg, g, l), n1 = ST(nm1v, sg, g, l);
                    const float resc0 = std::exp(ST(smax, sg, g, l) - n0), resc1 = std::exp(n0 - n1);
                    ST(sum_exp, sg, g, l) = (ST(sum_exp, sg, g, l) * resc0 + ps0) * resc1 + ps1;
                }
                for (int l = 0; l < SG; ++l) ST(smax, sg, g, l) = ST(nm1v, sg, g, l);
            }
        }
        buf ^= 1;
    }
    for (int sg = 0; sg < SG; ++sg) {
        const int g0 = ng * (sg & 1), part = sg >> 1;
        for (int g = 0; g < ng; ++g) {
            const int h0 = wg_h0 + 8 * (g0 + g);
            for (int r = 0; r < 8; ++r) {
                if (h0 + r >= nh) break;
                const float se = ST(sum_exp, sg, g, r) + std::exp(in.sink[h0 + r] - ST(smax, sg, g, r));
                for (int t = 0; t < 4; ++t)
                    for (int l = 0; l < SG; ++l)
                        o[((size_t)s * nh + h0 + r) * AD + part * 64 + t * SG + l] = f2bf(ACC(sg, g, t)[l][r] / se);
            }
        }
    }
}

inline void mono_kernel(const Inputs& in, int rows, int ng, uint16_t* o) {
    for (int s = 0; s < rows; ++s)
        for (int gx = 0; gx < (in.n_heads + 16 * ng - 1) / (16 * ng); ++gx) mono_wg(in, ng, gx, s, o);
}

// ---------------------------------------------------------------------------------------------------------------
// dsv41_sparse_attn_split, one work-group (gx, s, seg): writes the partial of its heads for that segment.
// ---------------------------------------------------------------------------------------------------------------
inline void split_s1_wg(const Inputs& in, int ng, int gx, int s, int seg, int n_seg, float* mid_o, float* mid_ml) {
    const int HG = 2 * ng, WH = 8 * HG, wg_h0 = gx * WH, nh = in.n_heads, topk = in.nw + in.nc, base = seg * TK;
    const int32_t* iw = in.idx_w + (size_t)s * in.nw;
    const int32_t* ic = in.idx_c + (size_t)s * in.nc;
    int any0 = 0, any1 = 0;
    for (int i = 0; i < 64; ++i) {
        any0 |= sa_index(iw, ic, in.nw, topk, base + i) >= 0;
        any1 |= sa_index(iw, ic, in.nw, topk, base + 64 + i) >= 0;
    }
    if (!any0 && !any1) {
        for (int lid = 0; lid < WH; ++lid)
            if (wg_h0 + lid < nh) {
                float* ml = mid_ml + (((size_t)s * nh + wg_h0 + lid) * n_seg + seg) * 2;
                ml[0] = -1e30f;
                ml[1] = 0.0f;
            }
        return;
    }
    std::vector<uint32_t> q_slm((size_t)ng * 32 * SG * 8);        // [16-head group][16-dim tile][head][dim pair]
    std::vector<float> sc_slm((size_t)TK * WH);                    // [key][head]
    std::vector<float> m_slm((size_t)WH * SG);                     // [head][8-key chunk]
    std::vector<uint32_t> p_slm((size_t)HG * 8 * SG * 4);          // [head group][16-key chunk][key][head pair]
    std::vector<float> ps_slm((size_t)HG * 8 * 8);                 // [head group][head][16-key chunk]
    auto Q = [&](int g, int dt, int h, int pr) -> uint32_t& { return q_slm[(((size_t)g * 32 + dt) * SG + h) * 8 + pr]; };
    auto P = [&](int hg, int c, int k, int pr) -> uint32_t& { return p_slm[(((size_t)hg * 8 + c) * SG + k) * 4 + pr]; };
    // Staging: sub-group sg block-reads head 16*g + sg; word c*16 + lane of a read is dim pair lane & 7 of tile c*2 + (lane >> 3).
    for (int sg = 0; sg < SG; ++sg)
        for (int g = 0; g < ng; ++g) {
            const int h = wg_h0 + 16 * g + sg;
            const uint16_t* qh = in.q + ((size_t)s * nh + (h < nh ? h : nh - 1)) * AD;
            for (int j = 0; j < 2; ++j)
                for (int c = 0; c < 8; ++c)
                    for (int lane = 0; lane < SG; ++lane) {
                        const int word = j * 128 + c * 16 + lane;
                        const uint32_t w = h < nh ? ((uint32_t)qh[2 * word] | ((uint32_t)qh[2 * word + 1] << 16)) : 0u;
                        Q(g, j * 16 + c * 2 + (lane >> 3), sg, lane & 7) = w;
                    }
        }
    // 1. Q.K^T with the keys as the A operand: sub-group sg owns keys base + sg*8 + r, lane = head 16*g + lane
    for (int sg = 0; sg < SG; ++sg) {
        const int k0 = sg * 8;
        int id[8];
        const uint16_t* kr[8];
        for (int r = 0; r < 8; ++r) {
            id[r] = sa_index(iw, ic, in.nw, topk, base + k0 + r);
            kr[r] = sa_row(in, id[r] > 0 ? id[r] : 0);
        }
        for (int g = 0; g < ng; ++g) {
            float sc[SG][8];
            for (int l = 0; l < SG; ++l)
                for (int m = 0; m < 8; ++m) sc[l][m] = 0.0f;
            for (int dq = 0; dq < AD / 128; ++dq)
                for (int c = 0; c < 8; ++c) {
                    uint16_t a[SG][8], b[SG][SG];
                    for (int l = 0; l < SG; ++l) {
                        for (int r = 0; r < 8; ++r) a[l][r] = kr[r][dq * 128 + c * 16 + l];   // kd[r][c] of lane l
                        for (int pr = 0; pr < 8; ++pr) {
                            const uint32_t w = Q(g, dq * 8 + c, l, pr);
                            b[l][2 * pr] = (uint16_t)w;
                            b[l][2 * pr + 1] = (uint16_t)(w >> 16);
                        }
                    }
                    dpas(a, b, sc);
                }
            for (int l = 0; l < SG; ++l) {
                float mc = -INFINITY;
                for (int r = 0; r < 8; ++r) {
                    const float v = id[r] >= 0 ? sc[l][r] * in.scale : -INFINITY;
                    sc_slm[(size_t)(k0 + r) * WH + 16 * g + l] = v;
                    mc = std::fmax(mc, v);
                }
                m_slm[(size_t)(16 * g + l) * SG + sg] = mc;
            }
        }
    }
    // 2. block maxima, probabilities of the sub-group's 16-key chunk, chunk sums (lane = key base + part*16 + lane)
    std::vector<float> nm0v((size_t)SG * ng * SG), nm1v((size_t)SG * ng * SG);
    auto ST = [&](std::vector<float>& v, int sg, int g, int lane) -> float& { return v[((size_t)sg * ng + g) * SG + lane]; };
    for (int sg = 0; sg < SG; ++sg) {
        const int g0 = ng * (sg & 1), part = sg >> 1;
        for (int g = 0; g < ng; ++g) {
            const int hg = g0 + g;
            float nmb[SG];
            for (int l = 0; l < SG; ++l) {
                const float* mm = &m_slm[(size_t)(8 * hg + (l & 7)) * SG];
                const float bmax0 = std::fmax(std::fmax(std::fmax(mm[0], mm[1]), std::fmax(mm[2], mm[3])), std::fmax(std::fmax(mm[4], mm[5]), std::fmax(mm[6], mm[7])));
                const float bmax1 = std::fmax(std::fmax(std::fmax(mm[8], mm[9]), std::fmax(mm[10], mm[11])), std::fmax(std::fmax(mm[12], mm[13]), std::fmax(mm[14], mm[15])));
                const float n0 = std::fmax(-1e30f, bmax0), n1 = std::fmax(n0, bmax1);
                ST(nm0v, sg, g, l) = n0;
                ST(nm1v, sg, g, l) = n1;
                nmb[l] = part < 4 ? n0 : n1;
            }
            uint16_t pb[SG][8];
            for (int r = 0; r < 8; ++r) {
                float p[SG];
                for (int l = 0; l < SG; ++l) {
                    p[l] = std::exp(sc_slm[(size_t)(part * SG + l) * WH + 8 * hg + r] - nmb[r]);
                    pb[l][r] = f2bf(p[l]);
                }
                ps_slm[((size_t)hg * 8 + r) * 8 + part] = red16(p);   // written by lane r
            }
            for (int l = 0; l < SG; ++l)
                for (int pr = 0; pr < 4; ++pr) P(hg, part, l, pr) = (uint32_t)pb[l][2 * pr] | ((uint32_t)pb[l][2 * pr + 1] << 16);
        }
    }
    // 3. P.V over the two blocks, then the partial
    for (int sg = 0; sg < SG; ++sg) {
        const int g0 = ng * (sg & 1), part = sg >> 1;
        std::vector<float> acc((size_t)ng * 4 * SG * 8, 0.0f);
        auto ACC = [&](int g, int t) { return (float(*)[8]) & acc[((size_t)g * 4 + t) * SG * 8]; };
        for (int blk = 0; blk < 2; ++blk) {
            if (!(blk ? any1 : any0)) continue;
            if (blk)
                for (int g = 0; g < ng; ++g)
                    for (int t = 0; t < 4; ++t)
                        for (int l = 0; l < SG; ++l)
                            for (int m = 0; m < 8; ++m)   // sa_bcast8(resc1): lane m holds head m
                                ACC(g, t)[l][m] *= std::exp(ST(nm0v, sg, g, m) - ST(nm1v, sg, g, m));
            for (int c = 0; c < 4; ++c)
                for (int t = 0; t < 4; ++t) {
                    uint16_t b[SG][SG];
                    for (int l = 0; l < SG; ++l)
                        for (int j = 0; j < SG; ++j) {
                            const int idj = sa_index(iw, ic, in.nw, topk, base + blk * 64 + c * SG + j);
                            b[l][j] = sa_row(in, idj > 0 ? idj : 0)[part * 64 + t * SG + l];
                        }
                    for (int g = 0; g < ng; ++g) {
                        uint16_t a[SG][8];
                        for (int j = 0; j < SG; ++j)
                            for (int pr = 0; pr < 4; ++pr) {
                                const uint32_t w = P(g0 + g, blk * 4 + c, j, pr);
                                a[j][2 * pr] = (uint16_t)w;
                                a[j][2 * pr + 1] = (uint16_t)(w >> 16);
                            }
                        dpas(a, b, ACC(g, t));
                    }
                }
        }
        for (int g = 0; g < ng; ++g) {
            const int hg = g0 + g, h0 = wg_h0 + 8 * hg;
            for (int l = 0; l < 8; ++l) {   // lane l < 8 holds the softmax state of head h0 + l
                const float* pc = &ps_slm[((size_t)hg * 8 + l) * 8];
                const float ps0 = ((pc[0] + pc[1]) + pc[2]) + pc[3];
                const float ps1 = ((pc[4] + pc[5]) + pc[6]) + pc[7];
                const float resc1 = std::exp(ST(nm0v, sg, g, l) - ST(nm1v, sg, g, l));
                const float sum_exp = ps0 * resc1 + ps1;
                if (part == 0 && h0 + l < nh) {
                    float* ml = mid_ml + (((size_t)s * nh + h0 + l) * n_seg + seg) * 2;
                    ml[0] = ST(nm1v, sg, g, l);
                    ml[1] = sum_exp;
                }
            }
            for (int r = 0; r < 8; ++r) {
                if (h0 + r >= nh) break;
                float* ob = mid_o + (((size_t)s * nh + h0 + r) * n_seg + seg) * AD + part * 64;
                for (int t = 0; t < 4; ++t)
                    for (int l = 0; l < SG; ++l) ob[t * SG + l] = ACC(g, t)[l][r];
            }
        }
    }
}

// dsv41_sparse_attn_split_s2, one work-group (h, s).
inline void split_s2_wg(const float* mid_o, const float* mid_ml, const float* sink, uint16_t* o, int n_heads, int n_seg,
                        int h, int s) {
    const size_t hb = (size_t)s * n_heads + h;
    const float* ml = mid_ml + hb * n_seg * 2;
    for (int dp = 0; dp < 8; ++dp) {
        float gm = -1e30f;
        for (int j = 0; j < n_seg; ++j)
            if (ml[2 * j + 1] > 0.0f) gm = std::fmax(gm, ml[2 * j]);
        const float* po = mid_o + hb * n_seg * AD + dp * 64;
        float total = 0.0f;
        float acc[64];
        for (int i = 0; i < 64; ++i) acc[i] = 0.0f;
        for (int j = 0; j < n_seg; ++j) {
            const float l = ml[2 * j + 1];
            if (l > 0.0f) {
                const float m = ml[2 * j];
                const float w = m == gm ? 1.0f : std::exp(m - gm);
                total = std::fma(l, w, total);
                for (int i = 0; i < 64; ++i) acc[i] = std::fma(po[(size_t)j * AD + i], w, acc[i]);
            }
        }
        const float se = total + std::exp(sink[h] - gm);
        for (int i = 0; i < 64; ++i) o[hb * AD + dp * 64 + i] = f2bf(acc[i] / se);
    }
}

// Both launches of the split path. The partial buffers start as NaN, so a read of a partial that stage 1 did not
// write shows up in the output. `reverse` runs the stage 1 work-groups in the opposite order.
inline void split_kernels(const Inputs& in, int rows, int ng, uint16_t* o, bool reverse = false,
                          std::vector<float>* mid_o_out = nullptr, std::vector<float>* mid_ml_out = nullptr) {
    const xe2::Dsv41SaSplitPlan sp = xe2::dsv41_sa_split_plan(rows, in.n_heads, AD, in.nw + in.nc);
    std::vector<float> mid_o(sp.o_bytes / 4, NAN), mid_ml(sp.ml_bytes / 4, NAN);
    const int gxn = (in.n_heads + 16 * ng - 1) / (16 * ng);
    const int n_wg = gxn * rows * sp.n_seg;
    for (int i = 0; i < n_wg; ++i) {
        const int w = reverse ? n_wg - 1 - i : i;
        split_s1_wg(in, ng, w % gxn, (w / gxn) % rows, w / (gxn * rows), sp.n_seg, mid_o.data(), mid_ml.data());
    }
    for (int s = 0; s < rows; ++s)
        for (int h = 0; h < in.n_heads; ++h) split_s2_wg(mid_o.data(), mid_ml.data(), in.sink, o, in.n_heads, sp.n_seg, h, s);
    if (mid_o_out) *mid_o_out = std::move(mid_o);
    if (mid_ml_out) *mid_ml_out = std::move(mid_ml);
}

// ---------------------------------------------------------------------------------------------------------------
// Contracts: one (row, head), no work-group structure.
// ---------------------------------------------------------------------------------------------------------------
struct TileState {   // the three steps of one 128-index tile for one head
    float nm0 = 0, nm1 = 0, ps0 = 0, ps1 = 0;
    uint16_t pb[TK] = {};
    int id[TK] = {};
    bool any0 = false, any1 = false;
};
inline TileState tile_softmax(const Inputs& in, const int32_t* iw, const int32_t* ic, const uint16_t* qh, int base,
                              float smax_in) {
    const int topk = in.nw + in.nc;
    TileState t;
    float sc[TK];
    for (int k = 0; k < TK; ++k) {
        t.id[k] = sa_index(iw, ic, in.nw, topk, base + k);
        (k < 64 ? t.any0 : t.any1) |= t.id[k] >= 0;
        if (t.id[k] < 0) { sc[k] = -INFINITY; continue; }
        const uint16_t* kr = sa_row(in, t.id[k]);
        float c = 0.0f;
        for (int d = 0; d < AD; ++d) c = std::fma(bf2f(qh[d]), bf2f(kr[d]), c);
        sc[k] = c * in.scale;
    }
    float bmax0 = -INFINITY, bmax1 = -INFINITY;
    for (int k = 0; k < 64; ++k) bmax0 = std::fmax(bmax0, sc[k]);
    for (int k = 64; k < TK; ++k) bmax1 = std::fmax(bmax1, sc[k]);
    t.nm0 = std::fmax(smax_in, bmax0);
    t.nm1 = std::fmax(t.nm0, bmax1);
    float pc[8];
    for (int c = 0; c < 8; ++c) {
        float p[SG];
        for (int l = 0; l < SG; ++l) {
            p[l] = std::exp(sc[c * SG + l] - (c < 4 ? t.nm0 : t.nm1));
            t.pb[c * SG + l] = f2bf(p[l]);
        }
        pc[c] = red16(p);
    }
    t.ps0 = ((pc[0] + pc[1]) + pc[2]) + pc[3];
    t.ps1 = ((pc[4] + pc[5]) + pc[6]) + pc[7];
    return t;
}
// acc[d] += P.V of one 64-index block of the tile, in key order
inline void tile_pv_block(const Inputs& in, const TileState& t, int blk, float* acc) {
    for (int d = 0; d < AD; ++d) {
        float a = acc[d];
        for (int k = blk * 64; k < blk * 64 + 64; ++k)
            a = std::fma(bf2f(t.pb[k]), bf2f(sa_row(in, t.id[k] > 0 ? t.id[k] : 0)[d]), a);
        acc[d] = a;
    }
}

// dsv41_sparse_attn contract: online softmax over the tiles, running max seeded at -1e30.
inline void mono_contract(const Inputs& in, int s, int h, uint16_t* out /* [AD] */) {
    const int32_t* iw = in.idx_w + (size_t)s * in.nw;
    const int32_t* ic = in.idx_c + (size_t)s * in.nc;
    const uint16_t* qh = in.q + ((size_t)s * in.n_heads + h) * AD;
    float acc[AD];
    for (int d = 0; d < AD; ++d) acc[d] = 0.0f;
    float smax = -1e30f, sum_exp = 0.0f;
    for (int base = 0; base < in.nw + in.nc; base += TK) {
        const TileState t = tile_softmax(in, iw, ic, qh, base, smax);
        if (!t.any0 && !t.any1) continue;
        const float resc0 = std::exp(smax - t.nm0), resc1 = std::exp(t.nm0 - t.nm1);
        if (t.any0) {
            for (int d = 0; d < AD; ++d) acc[d] *= resc0;
            tile_pv_block(in, t, 0, acc);
        }
        if (t.any1) {
            for (int d = 0; d < AD; ++d) acc[d] *= resc1;
            tile_pv_block(in, t, 1, acc);
        }
        sum_exp = (sum_exp * resc0 + t.ps0) * resc1 + t.ps1;
        smax = t.nm1;
    }
    const float se = sum_exp + std::exp(in.sink[h] - smax);
    for (int d = 0; d < AD; ++d) out[d] = f2bf(acc[d] / se);
}

// Split contract: every tile is a segment computed from a fresh state; the segments merge in order.
inline void split_contract(const Inputs& in, int s, int h, uint16_t* out /* [AD] */) {
    const int32_t* iw = in.idx_w + (size_t)s * in.nw;
    const int32_t* ic = in.idx_c + (size_t)s * in.nc;
    const uint16_t* qh = in.q + ((size_t)s * in.n_heads + h) * AD;
    const int n_seg = xe2::dsv41_sa_segments(in.nw + in.nc);
    std::vector<float> o((size_t)n_seg * AD, 0.0f), m((size_t)n_seg, -1e30f), l((size_t)n_seg, 0.0f);
    for (int seg = 0; seg < n_seg; ++seg) {
        const TileState t = tile_softmax(in, iw, ic, qh, seg * TK, -1e30f);
        if (!t.any0 && !t.any1) continue;
        float* acc = &o[(size_t)seg * AD];
        const float resc1 = std::exp(t.nm0 - t.nm1);
        if (t.any0) tile_pv_block(in, t, 0, acc);
        if (t.any1) {
            for (int d = 0; d < AD; ++d) acc[d] *= resc1;
            tile_pv_block(in, t, 1, acc);
        }
        m[(size_t)seg] = t.nm1;
        l[(size_t)seg] = t.ps0 * resc1 + t.ps1;
    }
    float gm = -1e30f;
    for (int seg = 0; seg < n_seg; ++seg)
        if (l[(size_t)seg] > 0.0f) gm = std::fmax(gm, m[(size_t)seg]);
    float total = 0.0f, acc[AD];
    for (int d = 0; d < AD; ++d) acc[d] = 0.0f;
    for (int seg = 0; seg < n_seg; ++seg) {
        if (!(l[(size_t)seg] > 0.0f)) continue;
        const float w = m[(size_t)seg] == gm ? 1.0f : std::exp(m[(size_t)seg] - gm);
        total = std::fma(l[(size_t)seg], w, total);
        for (int d = 0; d < AD; ++d) acc[d] = std::fma(o[(size_t)seg * AD + d], w, acc[d]);
    }
    const float se = total + std::exp(in.sink[h] - gm);
    for (int d = 0; d < AD; ++d) out[d] = f2bf(acc[d] / se);
}

// Softmax attention with the sink in fp64 on the bf16 inputs: out[d] = sum_k p_k V[k][d], p over the indexed keys and
// the sink (which carries no value). Scores use the fp32 scale, as the kernels do.
inline void exact_f64(const Inputs& in, int s, int h, double* out /* [AD] */) {
    const int32_t* iw = in.idx_w + (size_t)s * in.nw;
    const int32_t* ic = in.idx_c + (size_t)s * in.nc;
    const uint16_t* qh = in.q + ((size_t)s * in.n_heads + h) * AD;
    const int topk = in.nw + in.nc;
    std::vector<double> sc((size_t)topk, -INFINITY);
    double mx = (double)in.sink[h];
    for (int k = 0; k < topk; ++k) {
        const int id = sa_index(iw, ic, in.nw, topk, k);
        if (id < 0) continue;
        const uint16_t* kr = sa_row(in, id);
        double c = 0.0;
        for (int d = 0; d < AD; ++d) c += (double)bf2f(qh[d]) * (double)bf2f(kr[d]);
        sc[(size_t)k] = c * (double)in.scale;
        mx = std::max(mx, sc[(size_t)k]);
    }
    double den = std::exp((double)in.sink[h] - mx);
    for (int d = 0; d < AD; ++d) out[d] = 0.0;
    for (int k = 0; k < topk; ++k) {
        const int id = sa_index(iw, ic, in.nw, topk, k);
        if (id < 0) continue;
        const double p = std::exp(sc[(size_t)k] - mx);
        den += p;
        const uint16_t* kr = sa_row(in, id);
        for (int d = 0; d < AD; ++d) out[d] += p * (double)bf2f(kr[d]);
    }
    for (int d = 0; d < AD; ++d) out[d] /= den;
}

}  // namespace dsv41_sa_ref
