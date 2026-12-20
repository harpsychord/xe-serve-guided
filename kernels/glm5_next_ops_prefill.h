// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// GLM-5.3 prefill-only kernels that need the 256-GRF build: chunkwise WY Kimi delta attention and the batched mHC
// mix. The bodies below are plain C so that tests/test_glm5_kda_chunk_cpu.cpp compiles these same functions
// (G5_CPU_EMULATION) and runs them work-item by work-item against the sequential recurrence. glm5_next_ops.cl
// includes this file outside its GLM5_DECODE128_ONLY build and adds the kernel entry points.
//
// The lane layout is the one every Xe2 kernel of this pack already relies on (lane = column, element = row):
//   intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c): C[8 rows][16 cols] += A[8 x 16] * B[16 x 16], where lane n
//     holds column n: a[e] = A[row e][k = n], b[p] = (B[2 p][n], B[2 p + 1][n]), c[r] = C[row r][n].
//   intel_sub_group_2d_block_read_16b_8r16x2c: 8 rows x 32 BF16 columns of a 2D view (width / pitch in bytes);
//     lane n gets dst[e] = M[y + e][x + n] and dst[8 + e] = M[y + e][x + 16 + n]; rows past the height read as 0.
//   intel_sub_group_block_write8: SLM[base + c * 16 + n] = component c of lane n.
// Nothing here uses a shuffle or a sub-group reduction inside the KDA kernels: between two barriers every work-item
// only reads its own registers and memory, which is what lets the CPU emulator run the lanes one after another.
//
// Precision: a product of two FP32 operands goes through Xe2 XMX as a split, a = a_hi + a_lo with both halves BF16
// (round-to-nearest-even, lo = bf16(a - a_hi)), computed as a_hi b_hi + a_hi b_lo + a_lo b_hi. Each half rounds at
// 2^-8, so the split reproduces the operand to 2^-16 relative and the dropped lo * lo term is below 2^-16 of the
// product: every GEMM keeps FP32-grade accuracy (the oracle pins KDA at 1e-4 against the FP32 step recurrence).
#pragma once

#ifndef G5_CPU_EMULATION
#define G5_GLOBAL global
#define G5_LOCAL local
#define G5_RESTRICT restrict
#define G5_PUT_OUT(p, v) (*(p) = g5_f2bf(v))
#define G5_UNROLL _Pragma("unroll")

// One split GEMM step: c += a * b over a 16-wide contraction.
inline float8 g5_mad3(short8 a_hi, short8 a_lo, int8 b_hi, int8 b_lo, float8 c) {
    c = intel_sub_group_bf16_bf16_matrix_mad_k16(a_hi, b_hi, c);
    c = intel_sub_group_bf16_bf16_matrix_mad_k16(a_hi, b_lo, c);
    return intel_sub_group_bf16_bf16_matrix_mad_k16(a_lo, b_hi, c);
}
inline float8 g5_mad(short8 a, int8 b, float8 c) {
    return intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c);
}
// B operand of the lane's column: 16 consecutive BF16 (32-B aligned) packed as (B[2p], B[2p + 1]).
inline int8 g5_b16c(G5_GLOBAL const ushort* G5_RESTRICT p) {
    const G5_GLOBAL uint4* G5_RESTRICT w = (const G5_GLOBAL uint4* G5_RESTRICT)p;
    return as_int8((uint8)(w[0], w[1]));
}
inline int8 g5_b16s(G5_LOCAL const ushort* G5_RESTRICT p) {
    return as_int8(vload8(0, (G5_LOCAL const uint* G5_RESTRICT)p));
}
inline void g5_read8r32(G5_GLOBAL const void* G5_RESTRICT base, int width, int height, int pitch, int x, int y,
                        short8* h0, short8* h1) {
    ushort t[16];
    intel_sub_group_2d_block_read_16b_8r16x2c((global void*)base, width, height, pitch, (int2)(x, y), t);
    *h0 = as_short8(vload8(0, &t[0]));
    *h1 = as_short8(vload8(0, &t[8]));
}
inline void g5_slm_write8(G5_LOCAL float* p, float8 v) {
    intel_sub_group_block_write8((G5_LOCAL uint*)p, as_uint8(v));
}
inline void g5_barrier() {
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}
inline void g5_slm_barrier() {
    barrier(CLK_LOCAL_MEM_FENCE);
}
inline float g5_reduce_add(float v) {
    return sub_group_reduce_add(v);
}
inline float g5_exp(float x) {
    return native_exp(x);
}
#else
// The CPU emulator defines the vector types and the intrinsics above before including this file.
#define G5_GLOBAL
#define G5_LOCAL
#define G5_RESTRICT
#define G5_PUT_OUT(p, v) g5_cpu_put_out((p), (v))   // test seam: records the FP32 value before rounding
#define G5_UNROLL
inline float g5_exp(float x) {
    return std::exp(x);
}
inline void g5_slm_barrier() {
    g5_barrier();
}
#endif

inline float8 g5_bf8(short8 v) {
#ifdef __OPENCL_VERSION__
    return (float8)(g5_bf2f((ushort)v.s0), g5_bf2f((ushort)v.s1), g5_bf2f((ushort)v.s2), g5_bf2f((ushort)v.s3),
                    g5_bf2f((ushort)v.s4), g5_bf2f((ushort)v.s5), g5_bf2f((ushort)v.s6), g5_bf2f((ushort)v.s7));
#else
    return float8(g5_bf2f((ushort)v[0]), g5_bf2f((ushort)v[1]), g5_bf2f((ushort)v[2]), g5_bf2f((ushort)v[3]),
                  g5_bf2f((ushort)v[4]), g5_bf2f((ushort)v[5]), g5_bf2f((ushort)v[6]), g5_bf2f((ushort)v[7]));
#endif
}
inline void g5_put(G5_GLOBAL ushort* G5_RESTRICT hi, G5_GLOBAL ushort* G5_RESTRICT lo, size_t off, float x) {
    const ushort h = g5_f2bf(x);
    hi[off] = h;
    lo[off] = g5_f2bf(x - g5_bf2f(h));
}

// acc[r] += sum_k A[r0 + r][k] * B[k][lane] over two 16 x 16 SLM blocks (k ascending, one fma per row).
inline void g5_blk_acc_to_slot(G5_LOCAL float* G5_RESTRICT t_slm, int aslot, int bslot, int out, int r0, int nr,
                               int lane, bool add) {
    for (int r = 0; r < nr; ++r) {
        float acc = add ? t_slm[(size_t)out * 256 + (r0 + r) * 16 + lane] : 0.0f;
        G5_UNROLL
        for (int k = 0; k < 16; ++k) {
            acc = fma(t_slm[(size_t)aslot * 256 + (r0 + r) * 16 + k],
                      t_slm[(size_t)bslot * 256 + k * 16 + lane], acc);
        }
        t_slm[(size_t)out * 256 + (r0 + r) * 16 + lane] = acc;
    }
}
// t_slm[out][r0 + r][lane] = -(Dinv[r0 + r][:] . mslot[:][lane]): both operands live in SLM (zero private arrays).
inline void g5_blk_finish_slot(G5_LOCAL float* G5_RESTRICT t_slm, int dslot, int mslot, int out, int r0, int nr,
                               int lane) {
    for (int r = 0; r < nr; ++r) {
        float acc = 0.0f;
        G5_UNROLL
        for (int k = 0; k < 16; ++k) {
            acc = fma(t_slm[(size_t)dslot * 256 + (r0 + r) * 16 + k],
                      t_slm[(size_t)mslot * 256 + k * 16 + lane], acc);
        }
        t_slm[(size_t)out * 256 + (r0 + r) * 16 + lane] = -acc;
    }
}

// Row / column block of the p-th lower 16 x 16 block pair of a 64 x 64 block matrix (p = b (b + 1) / 2 + a).
inline int g5_pair_b(int p) {
    int b = 0;
    while (p >= ((b + 1) * (b + 2)) >> 1) ++b;
    return b;
}
inline int g5_pair_a(int p) {
    const int b = g5_pair_b(p);
    return p - ((b * (b + 1)) >> 1);
}
// Slot of block (bi, jb) after the inversion: X21, X31 and X32 stay in scratch slots 10..12.
inline int g5_slot(int bi, int jb) {
    if (jb == 1 && bi == 2) return 10;
    if (jb == 1 && bi == 3) return 11;
    if (jb == 2 && bi == 3) return 12;
    return ((bi * (bi + 1)) >> 1) + jb;
}

// ------------------------------------------------------------------------------------------------------------
// Chunkwise WY prefill, preparation for one (chunk, head). Grid (n_chunks, H), local 128 (8 sub-groups).
//
// With c_t[j] = sum_{s <= t} log(decay_s[j]) inside the chunk, the chunk writes
//   delta_t = beta_t (v_t - S_0 k_t e^{c_t}) - beta_t sum_{i < t} A[t][i] delta_i,  A[t][i] = k_i . (k_t e^{c_t - c_i})
//   o_t     = S_0 q_t e^{c_t} + sum_{i <= t} QK[t][i] delta_i,                        QK[t][i] = k_i . (q_t e^{c_t - c_i})
//   S       = S_0 e^{c_end} + sum_t delta_t (x) k_t e^{c_end - c_t}
// i.e. delta = T y with T = (I + tril(beta A, -1))^-1 and y_t = beta_t (v_t - S_0 k_t e^{c_t}).
//
// The per-key-dimension decay does not factor out of A's dot product. Every 16-token block is referenced to the
// cumulative log-decay of its 8th token m_a[j]: with k'_i = k_i e^{m_a - c_i} and row factor e^{c_t - m_a}, both
// factors of a causal pair lie within e^{+-40} whatever the decay (16 tokens x |lower_bound| <= 80 for the usual
// -5 bound), so nothing overflows and a factor only underflows when the term itself is negligible.
// ------------------------------------------------------------------------------------------------------------
static inline void g5_kda_chunk_prep_body(
    G5_GLOBAL const float* G5_RESTRICT q_hat,      // [rows, H * 128] L2-normalized queries (times 1 / sqrt(128))
    G5_GLOBAL const float* G5_RESTRICT k_hat,      // [rows, H * 128] L2-normalized keys
    G5_GLOBAL const ushort* G5_RESTRICT a_in,      // [rows, H * 128] raw forget projection (BF16)
    G5_GLOBAL const float* G5_RESTRICT a_log,      // [H]
    G5_GLOBAL const float* G5_RESTRICT dt_bias,    // [H * 128]
    G5_GLOBAL const float* G5_RESTRICT beta_in,    // [rows, H]
    G5_GLOBAL const ushort* G5_RESTRICT v_rows,    // [rows, 3 * H * 128] convolved q | k | v (v rows read)
    G5_GLOBAL float* G5_RESTRICT c_end,            // [H * n_chunks, 128] cumulative log-decay of the chunk's last token
    G5_GLOBAL ushort* G5_RESTRICT kp_hi, G5_GLOBAL ushort* G5_RESTRICT kp_lo,   // [H * n_chunks, 64, 128] k' split
    G5_GLOBAL ushort* G5_RESTRICT kc_hi, G5_GLOBAL ushort* G5_RESTRICT kc_lo,   // [H * n_chunks, 64, 128] beta k e^{c} split
    G5_GLOBAL ushort* G5_RESTRICT vv_hi, G5_GLOBAL ushort* G5_RESTRICT vv_lo,   // [H * n_chunks, 64, 128] beta v split
    G5_GLOBAL ushort* G5_RESTRICT qd_hi, G5_GLOBAL ushort* G5_RESTRICT qd_lo,   // [H * n_chunks, 64, 128] q e^{c} split
    G5_GLOBAL ushort* G5_RESTRICT kd_hi, G5_GLOBAL ushort* G5_RESTRICT kd_lo,   // [H * n_chunks, 128, 64] k e^{c_end - c}, transposed
    G5_GLOBAL ushort* G5_RESTRICT qk_hi, G5_GLOBAL ushort* G5_RESTRICT qk_lo,   // [H * n_chunks, 64, 64] QK split (causal)
    G5_GLOBAL float* G5_RESTRICT t_mat,            // [H * n_chunks, 64, 64] T, lower unit-triangular, row-major
    G5_GLOBAL const float* G5_RESTRICT s_state,    // [H, 128, 128] FP32 state
    G5_GLOBAL ushort* G5_RESTRICT s_hi, G5_GLOBAL ushort* G5_RESTRICT s_lo,     // [H, 128, 128] state images, refreshed at chunk 0
    G5_LOCAL float* c_slm,                         // [64][128]
    G5_LOCAL float* t_slm,                         // [15][16][16]
    const float lower_bound,
    const int rows, const int H, const int n_chunks, const int c, const int hv, const int lid)
{
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int qd = H * 128;
    const int t0 = c * 64;
    const int L = min(64, rows - t0);
    const size_t ch = (size_t)(hv * n_chunks + c);
    const size_t e128 = ch * (size_t)(64 * 128);   // element base of the [64][128] tiles
    const size_t e64t = ch * (size_t)(128 * 64);   // [128][64] transposed tile
    const size_t e64 = ch * (size_t)(64 * 64);     // [64][64] tiles

    // 1. Cumulative log-decay per key dimension: thread j owns column j. Past the tail c stays at c_{L-1}.
    {
        const float a_exp = g5_exp(a_log[hv]);
        const int j = lid;
        float acc = 0.0f;
        for (int t = 0; t < 64; ++t) {
            if (t < L) {
                const float xv = g5_bf2f(a_in[(size_t)(t0 + t) * qd + hv * 128 + j]) + dt_bias[hv * 128 + j];
                const float sig = 1.0f / (1.0f + g5_exp(-a_exp * xv));
                acc += lower_bound * sig;          // the step kernel applies exp(lower_bound * sigmoid(.))
            }
            c_slm[t * 128 + j] = acc;
        }
        c_end[ch * 128 + j] = acc;
        (void)s_state;
        (void)s_hi;
        (void)s_lo;
    }
    g5_slm_barrier();

    // 2. Elementwise tiles.
    for (int idx = lid; idx < 64 * 128; idx += 128) {
        const int t = idx >> 7;
        const int j = idx & 127;
        const bool live = t < L;
        const int row = t0 + t;
        const float kk = live ? k_hat[(size_t)row * qd + hv * 128 + j] : 0.0f;
        const float qq = live ? q_hat[(size_t)row * qd + hv * 128 + j] : 0.0f;
        const float bt = live ? beta_in[(size_t)row * H + hv] : 0.0f;
        const float ct = c_slm[t * 128 + j];
        const float ma = c_slm[((t & ~15) + 8) * 128 + j];   // reference of this token's own block
        const float ce = c_slm[(L - 1) * 128 + j];
        const float ect = g5_exp(ct);
        g5_put(kp_hi, kp_lo, e128 + idx, kk * g5_exp(ma - ct));
        g5_put(kc_hi, kc_lo, e128 + idx, bt * kk * ect);
        g5_put(qd_hi, qd_lo, e128 + idx, qq * ect);
        g5_put(kd_hi, kd_lo, e64t + (size_t)j * 64 + t, kk * g5_exp(ce - ct));
    }
    for (int idx = lid; idx < 64 * 128; idx += 128) {
        const int t = idx >> 7;
        const int v = idx & 127;
        const int row = t0 + t;
        const float vv = (t < L)
            ? beta_in[(size_t)row * H + hv] * g5_bf2f(v_rows[(size_t)row * (3 * qd) + 2 * qd + hv * 128 + v])
            : 0.0f;
        g5_put(vv_hi, vv_lo, e128 + idx, vv);
    }
    g5_barrier();

    // 3. A and QK, one 16 x 16 block pair per sub-group (pairs p and p + 8). The B operand is k' of column
    //    i = 16 a + lane; the A operand re-scales the row tokens of block b by e^{c_t - m_a}.
    for (int p = sg; p < 10; p += 8) {
        const int b = g5_pair_b(p);
        const int a = g5_pair_a(p);
        const int mid_a = 16 * a + 8;
        float8 acc_a[2], acc_q[2];
        const size_t brow = e128 + (size_t)(16 * a + lane) * 128;
        G5_UNROLL
        for (int f = 0; f < 2; ++f) {
            acc_a[f] = (float8)(0.0f);
            acc_q[f] = (float8)(0.0f);
        }
#ifdef __OPENCL_VERSION__
        __attribute__((opencl_unroll_hint(1)))
#endif
        for (int kt = 0; kt < 8; ++kt) {
            const int8 bh = g5_b16c(kp_hi + brow + kt * 16);
            const int8 bl = g5_b16c(kp_lo + brow + kt * 16);
            const int k0 = kt * 16 + lane;
            const float c_mid = c_slm[mid_a * 128 + k0];
            for (int f = 0; f < 2; ++f) {
                const int t = 16 * b + 8 * f;
                ushort8 kh, kl, qh, ql;
                G5_UNROLL
                for (int e = 0; e < 8; ++e) {
                    const bool live = (t + e) < L;
                    const float rf = g5_exp(c_slm[(t + e) * 128 + k0] - c_mid);
                    const float kv = live ? k_hat[(size_t)(t0 + t + e) * qd + hv * 128 + k0] * rf : 0.0f;
                    const float qv = live ? q_hat[(size_t)(t0 + t + e) * qd + hv * 128 + k0] * rf : 0.0f;
                    kh[e] = g5_f2bf(kv);
                    kl[e] = g5_f2bf(kv - g5_bf2f(kh[e]));
                    qh[e] = g5_f2bf(qv);
                    ql[e] = g5_f2bf(qv - g5_bf2f(qh[e]));
                }
                acc_a[f] = g5_mad3(as_short8(kh), as_short8(kl), bh, bl, acc_a[f]);
                acc_q[f] = g5_mad3(as_short8(qh), as_short8(ql), bh, bl, acc_q[f]);
            }
        }
        // Strict lower A scaled by beta goes to its natural SLM slot for the inversion; causal QK goes to global.
        G5_UNROLL
        for (int f = 0; f < 2; ++f) {
            float8 lm;
            ushort8 qh8, ql8;
            G5_UNROLL
            for (int e = 0; e < 8; ++e) {
                const int t = 16 * b + 8 * f + e;
                const int i = 16 * a + lane;
                const float bt = (t < L) ? beta_in[(size_t)(t0 + t) * H + hv] : 0.0f;
                lm[e] = (t < L && i < t) ? bt * acc_a[f][e] : 0.0f;
                const float qv = (t < L && i <= t) ? acc_q[f][e] : 0.0f;
                qh8[e] = g5_f2bf(qv);
                ql8[e] = g5_f2bf(qv - g5_bf2f(qh8[e]));
            }
            g5_slm_write8(t_slm + (((b * (b + 1)) >> 1) + a) * 256 + (8 * f) * 16, lm);
            const size_t qo = e64 + (size_t)(16 * b + 8 * f) * 64 + 16 * a + lane;
            G5_UNROLL
            for (int e = 0; e < 8; ++e) {
                qk_hi[qo + (size_t)e * 64] = qh8[e];
                qk_lo[qo + (size_t)e * 64] = ql8[e];
            }
        }
    }
    g5_slm_barrier();

    // 4. T = (I + L)^-1: exact FP32 block-16 inversion in SLM (zero private arrays to stay 0-spill on Xe2).
    if (sg < 4) {
        G5_LOCAL float* diag = t_slm + ((sg * (sg + 3)) >> 1) * 256;
        G5_LOCAL float* out_d = t_slm + (10 + sg) * 256;
        out_d[lane] = (lane == 0) ? 1.0f : diag[lane];
        for (int i = 1; i < 16; ++i) {
            float s = (lane < i) ? -diag[i * 16 + lane] : ((lane == i) ? 1.0f : 0.0f);
            for (int m = 0; m < i; ++m) {
                const float a_im = diag[i * 16 + m];
                if (lane < m) s = fma(-a_im, out_d[m * 16 + lane], s);
            }
            out_d[i * 16 + lane] = s;
        }
    }
    g5_slm_barrier();
    if (sg < 4) {
        G5_LOCAL float* diag = t_slm + ((sg * (sg + 3)) >> 1) * 256;
        G5_LOCAL float* out_d = t_slm + (10 + sg) * 256;
        for (int r = 0; r < 16; ++r) diag[r * 16 + lane] = out_d[r * 16 + lane];
    }
    g5_slm_barrier();
    if (sg < 3) {
        // Scratch slots 11, 13, 14 are unused during this stage; finish writes to 1, 10, 12 after a barrier.
        if (sg == 0) g5_blk_acc_to_slot(t_slm, 1, 0, 11, 0, 16, lane, false);
        else if (sg == 1) g5_blk_acc_to_slot(t_slm, 4, 2, 13, 0, 16, lane, false);
        else g5_blk_acc_to_slot(t_slm, 8, 5, 14, 0, 16, lane, false);
    }
    g5_slm_barrier();
    if (sg < 3) {
        if (sg == 0) g5_blk_finish_slot(t_slm, 2, 11, 1, 0, 16, lane);       // X10 = -X11^-1 T10 X00 -> slot 1
        else if (sg == 1) g5_blk_finish_slot(t_slm, 5, 13, 10, 0, 16, lane); // X21 = -X22^-1 T21 X11 -> slot 10
        else g5_blk_finish_slot(t_slm, 9, 14, 12, 0, 16, lane);              // X32 = -X33^-1 T32 X22 -> slot 12
    }
    g5_slm_barrier();
    {
        // X20 rows (sg < 4) and X31 rows (sg >= 4): T20 X00 + T21 X10, resp. T31 X11 + T32 X21, into scratch 13/14.
        const int r0 = (sg < 4 ? sg : sg - 4) * 4;
        if (sg < 4) {
            g5_blk_acc_to_slot(t_slm, 3, 0, 13, r0, 4, lane, false);
            g5_blk_acc_to_slot(t_slm, 4, 1, 13, r0, 4, lane, true);
        } else {
            g5_blk_acc_to_slot(t_slm, 7, 2, 14, r0, 4, lane, false);
            g5_blk_acc_to_slot(t_slm, 8, 10, 14, r0, 4, lane, true);
        }
    }
    g5_slm_barrier();
    if (sg < 4) g5_blk_finish_slot(t_slm, 5, 13, 3, sg * 4, 4, lane);      // X20 = -X22^-1 (T20 X00 + T21 X10) -> slot 3
    else g5_blk_finish_slot(t_slm, 9, 14, 11, (sg - 4) * 4, 4, lane);     // X31 = -X33^-1 (T31 X11 + T32 X21) -> slot 11
    g5_slm_barrier();
    {
        // X30 rows sg * 2..: T30 X00 + T31 X10 + T32 X20 into scratch 13.
        g5_blk_acc_to_slot(t_slm, 6, 0, 13, sg * 2, 2, lane, false);
        g5_blk_acc_to_slot(t_slm, 7, 1, 13, sg * 2, 2, lane, true);
        g5_blk_acc_to_slot(t_slm, 8, 3, 13, sg * 2, 2, lane, true);
    }
    g5_slm_barrier();
    g5_blk_finish_slot(t_slm, 9, 13, 6, sg * 2, 2, lane);            // X30 = -X33^-1 (...) -> slot 6
    g5_slm_barrier();

    // 5. Dense T: lower blocks from their slots, upper blocks zero.
    for (int p = sg; p < 16; p += 8) {
        const int b = p >> 2;
        const int a = p & 3;
        G5_UNROLL
        for (int r = 0; r < 16; ++r) {
            const float v = (a <= b) ? t_slm[(size_t)g5_slot(b, a) * 256 + r * 16 + lane] : 0.0f;
            t_mat[e64 + (size_t)(16 * b + r) * 64 + 16 * a + lane] = v;
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// Chunkwise WY prefill, recurrence over the chunks of one 512-row strip. Grid (4, H), local 128.
// Work-group vblk owns value rows [32 vblk, 32 vblk + 32) of the head: every GEMM below contracts over keys or
// tokens and is column-wise in v, so a work-group only ever reads and writes its own 32 state rows.
// Sub-group sg computes token rows [8 sg, 8 sg + 8) of y, delta and o, and updates key columns [16 sg, 16 sg + 16).
// ------------------------------------------------------------------------------------------------------------
static inline void g5_kda_chunk_recur_body(
    G5_GLOBAL const ushort* G5_RESTRICT kc_hi, G5_GLOBAL const ushort* G5_RESTRICT kc_lo,
    G5_GLOBAL const ushort* G5_RESTRICT vv_hi, G5_GLOBAL const ushort* G5_RESTRICT vv_lo,
    G5_GLOBAL const ushort* G5_RESTRICT qd_hi, G5_GLOBAL const ushort* G5_RESTRICT qd_lo,
    G5_GLOBAL const ushort* G5_RESTRICT kd_hi, G5_GLOBAL const ushort* G5_RESTRICT kd_lo,
    G5_GLOBAL const ushort* G5_RESTRICT qk_hi, G5_GLOBAL const ushort* G5_RESTRICT qk_lo,
    G5_GLOBAL const float* G5_RESTRICT t_mat,
    G5_GLOBAL const float* G5_RESTRICT c_end,
    G5_GLOBAL float* G5_RESTRICT s_state,         // [H, 128, 128] FP32, in/out
    G5_GLOBAL ushort* G5_RESTRICT s_hi, G5_GLOBAL ushort* G5_RESTRICT s_lo,   // [H, 128, 128] BF16 split of the state, in/out
    G5_GLOBAL ushort* G5_RESTRICT o_out,          // [rows, H * 128] BF16
    G5_LOCAL ushort* y_hi, G5_LOCAL ushort* y_lo, // [32][72] y transposed, split (token pairs contiguous)
    G5_LOCAL ushort* d_hi, G5_LOCAL ushort* d_lo, // [32][72] delta transposed, split
    G5_LOCAL float* s_f32_slm,                    // [32][128] FP32 state slice resident in SLM across all strip chunks
    G5_LOCAL ushort* s_hi_slm, G5_LOCAL ushort* s_lo_slm, // [32][128] BF16 split state images in SLM
    const int rows, const int H, const int n_chunks, const int vblk, const int hv, const int lid)
{
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int i0 = sg * 8;
    const int va = vblk * 32 + lane;          // state / output rows of this lane (global)
    const int vb = vblk * 32 + 16 + lane;
    const int la = lane;                     // the same rows inside the 32-row SLM tiles
    const int lb = 16 + lane;
    const int qd = H * 128;
    const size_t simg = (size_t)hv * (128 * 128);
    (void)s_hi;
    (void)s_lo;

    // Load this work-group's 32x128 FP32 state slice ONCE into SLM and build its BF16 hi/lo images.
    for (int idx = lid; idx < 32 * 128; idx += 128) {
        const int lv = idx >> 7;
        const int k = idx & 127;
        const float sv = s_state[simg + (size_t)(vblk * 32 + lv) * 128 + k];
        s_f32_slm[idx] = sv;
        const ushort sh = g5_f2bf(sv);
        s_hi_slm[idx] = sh;
        s_lo_slm[idx] = g5_f2bf(sv - g5_bf2f(sh));
    }
    g5_slm_barrier();

    for (int c = 0; c < n_chunks; ++c) {
        const int L = min(64, rows - c * 64);
        const size_t ch = (size_t)(hv * n_chunks + c);
        const size_t e128 = ch * (size_t)(64 * 128);
        const size_t e64t = ch * (size_t)(128 * 64);
        const size_t e64 = ch * (size_t)(64 * 64);

        // 1. Kc S and Qd S over one pass of the SLM-resident state images (rows la and lb).
        float8 ws_a = (float8)(0.0f), ws_b = (float8)(0.0f), o_a = (float8)(0.0f), o_b = (float8)(0.0f);
        for (int jt = 0; jt < 4; ++jt) {
            short8 c0h, c1h, c0l, c1l, d0h, d1h, d0l, d1l;
            g5_read8r32(kc_hi + e128, 256, 64, 256, jt * 32, i0, &c0h, &c1h);
            g5_read8r32(kc_lo + e128, 256, 64, 256, jt * 32, i0, &c0l, &c1l);
            g5_read8r32(qd_hi + e128, 256, 64, 256, jt * 32, i0, &d0h, &d1h);
            g5_read8r32(qd_lo + e128, 256, 64, 256, jt * 32, i0, &d0l, &d1l);
            const int8 sah0 = g5_b16s(s_hi_slm + (size_t)la * 128 + jt * 32);
            const int8 sah1 = g5_b16s(s_hi_slm + (size_t)la * 128 + jt * 32 + 16);
            const int8 sal0 = g5_b16s(s_lo_slm + (size_t)la * 128 + jt * 32);
            const int8 sal1 = g5_b16s(s_lo_slm + (size_t)la * 128 + jt * 32 + 16);
            const int8 sbh0 = g5_b16s(s_hi_slm + (size_t)lb * 128 + jt * 32);
            const int8 sbh1 = g5_b16s(s_hi_slm + (size_t)lb * 128 + jt * 32 + 16);
            const int8 sbl0 = g5_b16s(s_lo_slm + (size_t)lb * 128 + jt * 32);
            const int8 sbl1 = g5_b16s(s_lo_slm + (size_t)lb * 128 + jt * 32 + 16);
            ws_a = g5_mad3(c0h, c0l, sah0, sal0, ws_a);
            ws_a = g5_mad3(c1h, c1l, sah1, sal1, ws_a);
            ws_b = g5_mad3(c0h, c0l, sbh0, sbl0, ws_b);
            ws_b = g5_mad3(c1h, c1l, sbh1, sbl1, ws_b);
            o_a = g5_mad3(d0h, d0l, sah0, sal0, o_a);
            o_a = g5_mad3(d1h, d1l, sah1, sal1, o_a);
            o_b = g5_mad3(d0h, d0l, sbh0, sbl0, o_b);
            o_b = g5_mad3(d1h, d1l, sbh1, sbl1, o_b);
        }

        // 2. y = beta (v - Kc S): the tiles already carry beta. Transposed into SLM for the T product.
        {
            short8 vh0, vh1, vl0, vl1;
            g5_read8r32(vv_hi + e128, 256, 64, 256, vblk * 32, i0, &vh0, &vh1);
            g5_read8r32(vv_lo + e128, 256, 64, 256, vblk * 32, i0, &vl0, &vl1);
            G5_UNROLL
            for (int e = 0; e < 8; ++e) {
                const float ya = (g5_bf2f((ushort)vh0[e]) + g5_bf2f((ushort)vl0[e])) - ws_a[e];
                const float yb = (g5_bf2f((ushort)vh1[e]) + g5_bf2f((ushort)vl1[e])) - ws_b[e];
                const ushort yah = g5_f2bf(ya);
                const ushort ybh = g5_f2bf(yb);
                y_hi[(size_t)la * 72 + i0 + e] = yah;
                y_lo[(size_t)la * 72 + i0 + e] = g5_f2bf(ya - g5_bf2f(yah));
                y_hi[(size_t)lb * 72 + i0 + e] = ybh;
                y_lo[(size_t)lb * 72 + i0 + e] = g5_f2bf(yb - g5_bf2f(ybh));
            }
        }
        g5_slm_barrier();

        // 3. delta = T y for this sub-group's 8 token rows: 32-token tiles (two 16-wide blocks each) up to row i0 + 7;
        //    T is zero above the diagonal, so the tail of the last tile contributes nothing.
        const int nt32 = (i0 + 8 + 31) >> 5;
        float8 d_a = (float8)(0.0f), d_b = (float8)(0.0f);
        for (int it = 0; it < nt32; ++it) {
            ushort8 th0, th1, tl0, tl1;
            G5_UNROLL
            for (int e = 0; e < 8; ++e) {
                const size_t to = e64 + (size_t)(i0 + e) * 64 + it * 32 + lane;
                const float x0 = t_mat[to];
                const float x1 = t_mat[to + 16];
                th0[e] = g5_f2bf(x0);
                tl0[e] = g5_f2bf(x0 - g5_bf2f(th0[e]));
                th1[e] = g5_f2bf(x1);
                tl1[e] = g5_f2bf(x1 - g5_bf2f(th1[e]));
            }
            const int8 yah0 = g5_b16s(y_hi + (size_t)la * 72 + it * 32);
            const int8 yal0 = g5_b16s(y_lo + (size_t)la * 72 + it * 32);
            const int8 yah1 = g5_b16s(y_hi + (size_t)la * 72 + it * 32 + 16);
            const int8 yal1 = g5_b16s(y_lo + (size_t)la * 72 + it * 32 + 16);
            const int8 ybh0 = g5_b16s(y_hi + (size_t)lb * 72 + it * 32);
            const int8 ybl0 = g5_b16s(y_lo + (size_t)lb * 72 + it * 32);
            const int8 ybh1 = g5_b16s(y_hi + (size_t)lb * 72 + it * 32 + 16);
            const int8 ybl1 = g5_b16s(y_lo + (size_t)lb * 72 + it * 32 + 16);
            d_a = g5_mad3(as_short8(th0), as_short8(tl0), yah0, yal0, d_a);
            d_a = g5_mad3(as_short8(th1), as_short8(tl1), yah1, yal1, d_a);
            d_b = g5_mad3(as_short8(th0), as_short8(tl0), ybh0, ybl0, d_b);
            d_b = g5_mad3(as_short8(th1), as_short8(tl1), ybh1, ybl1, d_b);
        }
        G5_UNROLL
        for (int e = 0; e < 8; ++e) {
            const ushort dah = g5_f2bf(d_a[e]);
            const ushort dbh = g5_f2bf(d_b[e]);
            d_hi[(size_t)la * 72 + i0 + e] = dah;
            d_lo[(size_t)la * 72 + i0 + e] = g5_f2bf(d_a[e] - g5_bf2f(dah));
            d_hi[(size_t)lb * 72 + i0 + e] = dbh;
            d_lo[(size_t)lb * 72 + i0 + e] = g5_f2bf(d_b[e] - g5_bf2f(dbh));
        }
        g5_slm_barrier();

        // 4. o += QK delta over the token tiles that reach these rows (one 2D read covers two tiles).
        const int nt = (i0 + 8 + 15) / 16;
        for (int it = 0; it < nt; it += 2) {
            short8 kh0, kh1, kl0, kl1;
            g5_read8r32(qk_hi + e64, 128, 64, 128, it * 16, i0, &kh0, &kh1);
            g5_read8r32(qk_lo + e64, 128, 64, 128, it * 16, i0, &kl0, &kl1);
            const int8 dah0 = g5_b16s(d_hi + (size_t)la * 72 + it * 16);
            const int8 dal0 = g5_b16s(d_lo + (size_t)la * 72 + it * 16);
            const int8 dbh0 = g5_b16s(d_hi + (size_t)lb * 72 + it * 16);
            const int8 dbl0 = g5_b16s(d_lo + (size_t)lb * 72 + it * 16);
            o_a = g5_mad3(kh0, kl0, dah0, dal0, o_a);
            o_b = g5_mad3(kh0, kl0, dbh0, dbl0, o_b);
            if (it + 1 < nt) {
                const int8 dah1 = g5_b16s(d_hi + (size_t)la * 72 + it * 16 + 16);
                const int8 dal1 = g5_b16s(d_lo + (size_t)la * 72 + it * 16 + 16);
                const int8 dbh1 = g5_b16s(d_hi + (size_t)lb * 72 + it * 16 + 16);
                const int8 dbl1 = g5_b16s(d_lo + (size_t)lb * 72 + it * 16 + 16);
                o_a = g5_mad3(kh1, kl1, dah1, dal1, o_a);
                o_b = g5_mad3(kh1, kl1, dbh1, dbl1, o_b);
            }
        }
        G5_UNROLL
        for (int e = 0; e < 8; ++e) {
            if (i0 + e < L) {
                G5_PUT_OUT(o_out + (size_t)(c * 64 + i0 + e) * qd + hv * 128 + va, o_a[e]);
                G5_PUT_OUT(o_out + (size_t)(c * 64 + i0 + e) * qd + hv * 128 + vb, o_b[e]);
            }
        }

        // 5. S = S e^{c_end} + Kd^T delta for this sub-group's 16 key columns (rows sg * 16 .. + 16 of Kd^T).
        float8 u_a0 = (float8)(0.0f), u_a1 = (float8)(0.0f), u_b0 = (float8)(0.0f), u_b1 = (float8)(0.0f);
        for (int tt = 0; tt < 2; ++tt) {
            short8 k00h, k01h, k10h, k11h, k00l, k01l, k10l, k11l;
            g5_read8r32(kd_hi + e64t, 128, 128, 128, tt * 32, sg * 16, &k00h, &k01h);
            g5_read8r32(kd_hi + e64t, 128, 128, 128, tt * 32, sg * 16 + 8, &k10h, &k11h);
            g5_read8r32(kd_lo + e64t, 128, 128, 128, tt * 32, sg * 16, &k00l, &k01l);
            g5_read8r32(kd_lo + e64t, 128, 128, 128, tt * 32, sg * 16 + 8, &k10l, &k11l);
            const int8 dah0 = g5_b16s(d_hi + (size_t)la * 72 + tt * 32);
            const int8 dal0 = g5_b16s(d_lo + (size_t)la * 72 + tt * 32);
            const int8 dah1 = g5_b16s(d_hi + (size_t)la * 72 + tt * 32 + 16);
            const int8 dal1 = g5_b16s(d_lo + (size_t)la * 72 + tt * 32 + 16);
            const int8 dbh0 = g5_b16s(d_hi + (size_t)lb * 72 + tt * 32);
            const int8 dbl0 = g5_b16s(d_lo + (size_t)lb * 72 + tt * 32);
            const int8 dbh1 = g5_b16s(d_hi + (size_t)lb * 72 + tt * 32 + 16);
            const int8 dbl1 = g5_b16s(d_lo + (size_t)lb * 72 + tt * 32 + 16);
            u_a0 = g5_mad3(k00h, k00l, dah0, dal0, u_a0);
            u_a0 = g5_mad3(k01h, k01l, dah1, dal1, u_a0);
            u_a1 = g5_mad3(k10h, k10l, dah0, dal0, u_a1);
            u_a1 = g5_mad3(k11h, k11l, dah1, dal1, u_a1);
            u_b0 = g5_mad3(k00h, k00l, dbh0, dbl0, u_b0);
            u_b0 = g5_mad3(k01h, k01l, dbh1, dbl1, u_b0);
            u_b1 = g5_mad3(k10h, k10l, dbh0, dbl0, u_b1);
            u_b1 = g5_mad3(k11h, k11l, dbh1, dbl1, u_b1);
        }
        G5_UNROLL
        for (int e = 0; e < 8; ++e) {
            const int k0 = sg * 16 + e;
            const int k1 = k0 + 8;
            const float de0 = g5_exp(c_end[ch * 128 + k0]);
            const float de1 = g5_exp(c_end[ch * 128 + k1]);
            const size_t ba = (size_t)la * 128;
            const size_t bb = (size_t)lb * 128;
            const float x00 = fma(s_f32_slm[ba + k0], de0, u_a0[e]);
            const float x01 = fma(s_f32_slm[ba + k1], de1, u_a1[e]);
            const float x10 = fma(s_f32_slm[bb + k0], de0, u_b0[e]);
            const float x11 = fma(s_f32_slm[bb + k1], de1, u_b1[e]);
            s_f32_slm[ba + k0] = x00;
            s_f32_slm[ba + k1] = x01;
            s_f32_slm[bb + k0] = x10;
            s_f32_slm[bb + k1] = x11;
            const ushort h00 = g5_f2bf(x00);
            const ushort h01 = g5_f2bf(x01);
            const ushort h10 = g5_f2bf(x10);
            const ushort h11 = g5_f2bf(x11);
            s_hi_slm[ba + k0] = h00;
            s_lo_slm[ba + k0] = g5_f2bf(x00 - g5_bf2f(h00));
            s_hi_slm[ba + k1] = h01;
            s_lo_slm[ba + k1] = g5_f2bf(x01 - g5_bf2f(h01));
            s_hi_slm[bb + k0] = h10;
            s_lo_slm[bb + k0] = g5_f2bf(x10 - g5_bf2f(h10));
            s_hi_slm[bb + k1] = h11;
            s_lo_slm[bb + k1] = g5_f2bf(x11 - g5_bf2f(h11));
        }
        g5_slm_barrier();
    }

    // Store the updated 32x128 FP32 state slice back to global VRAM ONCE per strip.
    for (int idx = lid; idx < 32 * 128; idx += 128) {
        const int lv = idx >> 7;
        const int k = idx & 127;
        s_state[simg + (size_t)(vblk * 32 + lv) * 128 + k] = s_f32_slm[idx];
    }
}

// ------------------------------------------------------------------------------------------------------------
// mHC mix matrix split for the XMX GEMM: rows [0, nrow) of the FP32 matrix as BF16 hi + lo, rows [nrow, 32) zero.
// Grid (D / 256), local 256.
// ------------------------------------------------------------------------------------------------------------
static inline void g5_hc_fn_split_body(G5_GLOBAL const float* G5_RESTRICT fn, G5_GLOBAL ushort* G5_RESTRICT fn_hi,
                                       G5_GLOBAL ushort* G5_RESTRICT fn_lo, const int nrow, const int D,
                                       const int gid, const int gsize) {
    for (int idx = gid; idx < 32 * D; idx += gsize) {
        const int r = idx / D;
        ushort h = 0;
        ushort l = 0;
        if (r < nrow) {
            const float f = fn[idx];
            h = g5_f2bf(f);
            l = g5_f2bf(f - g5_bf2f(h));
        }
        fn_hi[idx] = h;
        fn_lo[idx] = l;
    }
}

// ------------------------------------------------------------------------------------------------------------
// Batched mHC mix, XMX GEMM. Grid (ceil(rows / 128), 1), local 128. Work-group g covers rows [128 g, 128 g + 128):
// sub-group (sg >> 1) owns 32 of them in four 8-row fragments, column group (sg & 1) owns 16 of the 32 padded mix
// rows (24 real, fn rows 24..31 zero). mixes[row][n] = x[row] . (fn_hi[n] + fn_lo[n]) and sq[row] = |x[row]|^2,
// both in FP32. Grid (ceil(rows / 128), 1), local 128; D = hc * hidden is a multiple of 32.
// ------------------------------------------------------------------------------------------------------------
static inline void g5_hc_mix_xmx_body(
    G5_GLOBAL const ushort* G5_RESTRICT x,        // [rows, D] BF16
    G5_GLOBAL const ushort* G5_RESTRICT fn_hi,    // [32][D] BF16 split of the FP32 mix matrix
    G5_GLOBAL const ushort* G5_RESTRICT fn_lo,
    G5_GLOBAL float* G5_RESTRICT mixes,           // [rows][32] FP32
    G5_GLOBAL float* G5_RESTRICT sq,              // [rows] FP32
    const int D, const int rows, const int g, const int lid)
{
    const int sg = lid >> 4;
    const int lane = lid & 15;
    const int r0 = g * 128 + (sg >> 1) * 32;
    const int n = (sg & 1) * 16 + lane;
    float8 acc[4], sqacc[4];
    G5_UNROLL
    for (int f = 0; f < 4; ++f) {
        acc[f] = (float8)(0.0f);
        sqacc[f] = (float8)(0.0f);
    }
    for (int kt = 0; kt < (D >> 5); ++kt) {
        const int8 bh0 = g5_b16c(fn_hi + (size_t)n * D + kt * 32);
        const int8 bh1 = g5_b16c(fn_hi + (size_t)n * D + kt * 32 + 16);
        const int8 bl0 = g5_b16c(fn_lo + (size_t)n * D + kt * 32);
        const int8 bl1 = g5_b16c(fn_lo + (size_t)n * D + kt * 32 + 16);
        G5_UNROLL
        for (int f = 0; f < 4; ++f) {
            short8 a0, a1;
            g5_read8r32(x, D * 2, rows, D * 2, kt * 32, r0 + 8 * f, &a0, &a1);
            acc[f] = g5_mad(a0, bh0, acc[f]);
            acc[f] = g5_mad(a1, bh1, acc[f]);
            acc[f] = g5_mad(a0, bl0, acc[f]);
            acc[f] = g5_mad(a1, bl1, acc[f]);
            const float8 f0 = g5_bf8(a0);
            const float8 f1 = g5_bf8(a1);
            sqacc[f] += f0 * f0 + f1 * f1;
        }
    }
    G5_UNROLL
    for (int f = 0; f < 4; ++f) {
        G5_UNROLL
        for (int e = 0; e < 8; ++e) {
            const int row = r0 + 8 * f + e;
            if (row < rows && n < 24) mixes[(size_t)row * 32 + n] = acc[f][e];
        }
    }
    if ((sg & 1) == 0) {
        G5_UNROLL
        for (int f = 0; f < 4; ++f) {
            G5_UNROLL
            for (int e = 0; e < 8; ++e) {
                const int row = r0 + 8 * f + e;
                if (row < rows) {
                    const float s = g5_reduce_add(sqacc[f][e]);
                    if (lane == 0) sq[row] = s;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------
// mHC Sinkhorn epilogue of the XMX mix: one work-item per token, same operation order as dsv41_sinkhorn_sg.
// Grid (ceil(rows / 128), 1), local 128.
// ------------------------------------------------------------------------------------------------------------
static inline void g5_hc_sinkhorn_body(
    G5_GLOBAL const float* G5_RESTRICT mixes,    // [rows][32]
    G5_GLOBAL const float* G5_RESTRICT sq,       // [rows]
    G5_GLOBAL const float* G5_RESTRICT scale,    // [3]
    G5_GLOBAL const float* G5_RESTRICT base,     // [24]
    G5_GLOBAL float* G5_RESTRICT pre,            // [rows][4]
    G5_GLOBAL float* G5_RESTRICT post,           // [rows][4]
    G5_GLOBAL float* G5_RESTRICT comb,           // [rows][4][4]
    const int D, const float norm_eps, const float hc_eps, const int iters,
    const int rows, const int gid, const int gsize)
{
    for (int t = gid; t < rows; t += gsize) {
        const float rs = 1.0f / sqrt(sq[t] / (float)D + norm_eps);
        const float m[24] = {
            mixes[(size_t)t * 32 + 0],  mixes[(size_t)t * 32 + 1],  mixes[(size_t)t * 32 + 2],  mixes[(size_t)t * 32 + 3],
            mixes[(size_t)t * 32 + 4],  mixes[(size_t)t * 32 + 5],  mixes[(size_t)t * 32 + 6],  mixes[(size_t)t * 32 + 7],
            mixes[(size_t)t * 32 + 8],  mixes[(size_t)t * 32 + 9],  mixes[(size_t)t * 32 + 10], mixes[(size_t)t * 32 + 11],
            mixes[(size_t)t * 32 + 12], mixes[(size_t)t * 32 + 13], mixes[(size_t)t * 32 + 14], mixes[(size_t)t * 32 + 15],
            mixes[(size_t)t * 32 + 16], mixes[(size_t)t * 32 + 17], mixes[(size_t)t * 32 + 18], mixes[(size_t)t * 32 + 19],
            mixes[(size_t)t * 32 + 20], mixes[(size_t)t * 32 + 21], mixes[(size_t)t * 32 + 22], mixes[(size_t)t * 32 + 23],
        };
        for (int l = 0; l < 4; ++l) {
            pre[t * 4 + l] = 1.0f / (1.0f + exp(-((m[l] * rs) * scale[0] + base[l]))) + hc_eps;
            post[t * 4 + l] = 2.0f * (1.0f / (1.0f + exp(-((m[l + 4] * rs) * scale[1] + base[l + 4]))));
        }
        float c[4][4];
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) c[j][k] = (m[8 + 4 * j + k] * rs) * scale[2] + base[8 + 4 * j + k];
        for (int j = 0; j < 4; ++j) {
            float mx = -INFINITY;
            for (int k = 0; k < 4; ++k) mx = fmax(mx, c[j][k]);
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) {
                c[j][k] = exp(c[j][k] - mx);
                s += c[j][k];
            }
            for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / s + hc_eps;
        }
        for (int k = 0; k < 4; ++k) {
            float s = 0.0f;
            for (int j = 0; j < 4; ++j) s += c[j][k];
            for (int j = 0; j < 4; ++j) c[j][k] = c[j][k] / (s + hc_eps);
        }
        for (int it = 1; it < iters; ++it) {
            for (int j = 0; j < 4; ++j) {
                float s = 0.0f;
                for (int k = 0; k < 4; ++k) s += c[j][k];
                for (int k = 0; k < 4; ++k) c[j][k] = c[j][k] / (s + hc_eps);
            }
            for (int k = 0; k < 4; ++k) {
                float s = 0.0f;
                for (int j = 0; j < 4; ++j) s += c[j][k];
                for (int j = 0; j < 4; ++j) c[j][k] = c[j][k] / (s + hc_eps);
            }
        }
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) comb[(size_t)t * 16 + 4 * j + k] = c[j][k];
    }
}
