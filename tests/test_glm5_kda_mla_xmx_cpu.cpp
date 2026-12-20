// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors
//
// CPU mathematical oracle for the GLM-5.3 KDA prep/step_prepped kernels and the batched MLA qback/vproj
// XMX kernels. No GPU or OpenCL runtime is needed: the kernel indexing, subgroup lane layout and tile
// geometry are emulated in scalar C++ and compared against the original glm5_kda_step_f32 and scalar MLA
// formulas.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void require(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        std::exit(1);
    }
    ++g_checks;
}

float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (uint32_t)(state >> 32);
    }
    float uniform() {
        return ((next() & 0xFFFFFFu) / 16777216.0f) * 2.0f - 1.0f;
    }
    uint16_t bf16(float scale = 0.5f) { return f2bf(uniform() * scale); }
};

// Subgroup math matching kernels/glm5_next_ops.cl: lane l owns key dimensions j*16+l (j = 0..7).
float dot8(const float* a, const float* b) {
    float p[8];
    for (int j = 0; j < 8; ++j) p[j] = a[j] * b[j];
    return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

float sg_sum(const float lane_vals[16]) {
    float s = 0.0f;
    for (int l = 0; l < 16; ++l) s += lane_vals[l];
    return s;
}

float reduce_dot8(const float x[16][8], const float y[16][8]) {
    float lane_vals[16];
    for (int l = 0; l < 16; ++l) lane_vals[l] = dot8(x[l], y[l]);
    return sg_sum(lane_vals);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "compared buffers have equal size");
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

struct KdaPrepOut {
    std::vector<float> q_hat; // [M, H, 128]
    std::vector<float> k_hat; // [M, H, 128]
    std::vector<float> decay; // [M, H, 128]
    std::vector<float> beta;  // [M, H]
};

// Emulates glm5_kda_prep_f32: one subgroup per (head, token), natural-order FP32 outputs.
KdaPrepOut run_prep(const std::vector<uint16_t>& qkv, const std::vector<uint16_t>& a_in,
                    const std::vector<uint16_t>& b_in, const std::vector<float>& A_log,
                    const std::vector<float>& dt_bias, int M, int H, float lower_bound) {
    const int qd = H * 128;
    const int cd = 3 * qd;
    const float q_scale = 0.08838834764831845f;
    KdaPrepOut out;
    out.q_hat.assign((size_t)M * H * 128, 0.0f);
    out.k_hat.assign((size_t)M * H * 128, 0.0f);
    out.decay.assign((size_t)M * H * 128, 0.0f);
    out.beta.assign((size_t)M * H, 0.0f);
    for (int hv = 0; hv < H; ++hv) {
        const float a_exp = std::exp(A_log[hv]);
        for (int t = 0; t < M; ++t) {
            const long row = (long)t * cd;
            float qv[16][8], kv[16][8];
            for (int l = 0; l < 16; ++l) {
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 16 + l;
                    qv[l][j] = bf2f(qkv[row + hv * 128 + d]);
                    kv[l][j] = bf2f(qkv[row + qd + hv * 128 + d]);
                }
            }
            const float q_inv = (1.0f / std::sqrt(reduce_dot8(qv, qv) + 1e-6f)) * q_scale;
            const float k_inv = 1.0f / std::sqrt(reduce_dot8(kv, kv) + 1e-6f);
            const long off = ((long)t * H + hv) * 128;
            for (int l = 0; l < 16; ++l) {
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 16 + l;
                    out.q_hat[off + d] = qv[l][j] * q_inv;
                    out.k_hat[off + d] = kv[l][j] * k_inv;
                    const float xv = bf2f(a_in[(long)t * qd + hv * 128 + d]) + dt_bias[hv * 128 + d];
                    const float sig = 1.0f / (1.0f + std::exp(-a_exp * xv));
                    out.decay[off + d] = std::exp(lower_bound * sig);
                }
            }
            out.beta[(long)t * H + hv] =
                1.0f / (1.0f + std::exp(-bf2f(b_in[(long)t * H + hv])));
        }
    }
    return out;
}

struct KdaStepOut {
    std::vector<float> state;  // [H, 128, 128]
    std::vector<float> o_f32;  // [M, H, 128]
    std::vector<uint16_t> o_bf16;
};

// Emulates the original glm5_kda_step_f32 (recomputing q/k normalization, decay and beta per value row).
KdaStepOut run_step_oracle(const std::vector<uint16_t>& qkv, const std::vector<uint16_t>& a_in,
                           const std::vector<uint16_t>& b_in, const std::vector<float>& A_log,
                           const std::vector<float>& dt_bias, std::vector<float> state,
                           int M, int H, float lower_bound, int commit_state, int write_out) {
    const int qd = H * 128;
    const int cd = 3 * qd;
    const float q_scale = 0.08838834764831845f;
    KdaStepOut out;
    out.state = std::move(state);
    out.o_f32.assign((size_t)M * qd, 0.0f);
    out.o_bf16.assign((size_t)M * qd, 0);
    for (int hv = 0; hv < H; ++hv) {
        const float a_exp = std::exp(A_log[hv]);
        for (int v = 0; v < 128; ++v) {
            const long s_off = ((long)hv * 128 + v) * 128;
            float s[16][8];
            for (int l = 0; l < 16; ++l)
                for (int j = 0; j < 8; ++j) s[l][j] = out.state[s_off + j * 16 + l];
            for (int t = 0; t < M; ++t) {
                const long row = (long)t * cd;
                float qv[16][8], kv[16][8], dec[16][8];
                for (int l = 0; l < 16; ++l) {
                    for (int j = 0; j < 8; ++j) {
                        const int d = j * 16 + l;
                        qv[l][j] = bf2f(qkv[row + hv * 128 + d]);
                        kv[l][j] = bf2f(qkv[row + qd + hv * 128 + d]);
                    }
                }
                const float q_inv = (1.0f / std::sqrt(reduce_dot8(qv, qv) + 1e-6f)) * q_scale;
                const float k_inv = 1.0f / std::sqrt(reduce_dot8(kv, kv) + 1e-6f);
                for (int l = 0; l < 16; ++l) {
                    for (int j = 0; j < 8; ++j) {
                        const int d = j * 16 + l;
                        qv[l][j] *= q_inv;
                        kv[l][j] *= k_inv;
                        const float xv =
                            bf2f(a_in[(long)t * qd + hv * 128 + d]) + dt_bias[hv * 128 + d];
                        const float sig = 1.0f / (1.0f + std::exp(-a_exp * xv));
                        dec[l][j] = std::exp(lower_bound * sig);
                    }
                }
                const float beta = 1.0f / (1.0f + std::exp(-bf2f(b_in[(long)t * H + hv])));
                const float v_val = bf2f(qkv[row + 2 * qd + hv * 128 + v]);
                for (int l = 0; l < 16; ++l)
                    for (int j = 0; j < 8; ++j) s[l][j] *= dec[l][j];
                const float kv_mem = reduce_dot8(s, kv);
                const float delta = (v_val - kv_mem) * beta;
                for (int l = 0; l < 16; ++l)
                    for (int j = 0; j < 8; ++j) s[l][j] = std::fma(delta, kv[l][j], s[l][j]);
                if (write_out) {
                    const float o_val = reduce_dot8(s, qv);
                    out.o_f32[(long)t * qd + hv * 128 + v] = o_val;
                    out.o_bf16[(long)t * qd + hv * 128 + v] = f2bf(o_val);
                }
            }
            if (commit_state) {
                for (int l = 0; l < 16; ++l)
                    for (int j = 0; j < 8; ++j) out.state[s_off + j * 16 + l] = s[l][j];
            }
        }
    }
    return out;
}

// Emulates glm5_kda_step_prepped_f32: 16 value rows per work-group sharing the precomputed q/k/decay/beta.
KdaStepOut run_step_prepped(const std::vector<uint16_t>& qkv, const KdaPrepOut& prep,
                            std::vector<float> state, int M, int H, int commit_state, int write_out) {
    const int qd = H * 128;
    const int cd = 3 * qd;
    KdaStepOut out;
    out.state = std::move(state);
    out.o_f32.assign((size_t)M * qd, 0.0f);
    out.o_bf16.assign((size_t)M * qd, 0);
    for (int hv = 0; hv < H; ++hv) {
        for (int vblk = 0; vblk < 8; ++vblk) {
            for (int sg = 0; sg < 16; ++sg) {
                const int v = vblk * 16 + sg;
                const long s_off = ((long)hv * 128 + v) * 128;
                float s[16][8];
                for (int l = 0; l < 16; ++l)
                    for (int j = 0; j < 8; ++j) s[l][j] = out.state[s_off + j * 16 + l];
                for (int t = 0; t < M; ++t) {
                    const long off = ((long)t * H + hv) * 128;
                    float qv[16][8], kv[16][8], dec[16][8];
                    for (int l = 0; l < 16; ++l) {
                        for (int j = 0; j < 8; ++j) {
                            const int d = j * 16 + l;
                            qv[l][j] = prep.q_hat[off + d];
                            kv[l][j] = prep.k_hat[off + d];
                            dec[l][j] = prep.decay[off + d];
                        }
                    }
                    const float beta = prep.beta[(long)t * H + hv];
                    const float v_val = bf2f(qkv[(long)t * cd + 2 * qd + hv * 128 + v]);
                    for (int l = 0; l < 16; ++l)
                        for (int j = 0; j < 8; ++j) s[l][j] *= dec[l][j];
                    const float kv_mem = reduce_dot8(s, kv);
                    const float delta = (v_val - kv_mem) * beta;
                    for (int l = 0; l < 16; ++l)
                        for (int j = 0; j < 8; ++j) s[l][j] = std::fma(delta, kv[l][j], s[l][j]);
                    if (write_out) {
                        const float o_val = reduce_dot8(s, qv);
                        out.o_f32[(long)t * qd + hv * 128 + v] = o_val;
                        out.o_bf16[(long)t * qd + hv * 128 + v] = f2bf(o_val);
                    }
                }
                if (commit_state) {
                    for (int l = 0; l < 16; ++l)
                        for (int j = 0; j < 8; ++j) out.state[s_off + j * 16 + l] = s[l][j];
                }
            }
        }
    }
    return out;
}

void test_kda_prep_step_parity() {
    constexpr int M = 7;
    constexpr int H = 3;
    const int qd = H * 128;
    const int cd = 3 * qd;
    const float lower_bound = -5.0f;
    Rng rng(0x9E3779B97F4A7C15ull);
    std::vector<uint16_t> qkv((size_t)M * cd);
    for (auto& x : qkv) x = rng.bf16(0.5f);
    std::vector<uint16_t> a_in((size_t)M * qd);
    for (auto& x : a_in) x = rng.bf16(0.5f);
    std::vector<uint16_t> b_in((size_t)M * H);
    for (auto& x : b_in) x = rng.bf16(0.5f);
    std::vector<float> A_log(H), dt_bias((size_t)H * 128);
    for (auto& x : A_log) x = rng.uniform() * 0.5f;
    for (auto& x : dt_bias) x = rng.uniform() * 0.5f;
    std::vector<float> state0((size_t)H * 128 * 128);
    for (auto& x : state0) x = rng.uniform() * 0.25f;

    const KdaPrepOut prep = run_prep(qkv, a_in, b_in, A_log, dt_bias, M, H, lower_bound);
    // The prep outputs must be finite and in the valid decay/beta ranges.
    for (float d : prep.decay) require(d > 0.0f && d <= 1.0f, "KDA decay in (0, 1]");
    for (float b : prep.beta) require(b > 0.0f && b < 1.0f, "KDA beta in (0, 1)");

    const KdaStepOut oracle = run_step_oracle(qkv, a_in, b_in, A_log, dt_bias, state0, M, H,
                                              lower_bound, 1, 1);
    const KdaStepOut prepped = run_step_prepped(qkv, prep, state0, M, H, 1, 1);
    const float state_err = max_abs_diff(oracle.state, prepped.state);
    const float o_err = max_abs_diff(oracle.o_f32, prepped.o_f32);
    require(state_err < 1e-5f, "prep+step_prepped state matches step_f32 oracle (max_err < 1e-5)");
    require(o_err < 1e-5f, "prep+step_prepped output matches step_f32 oracle (max_err < 1e-5)");
    require(oracle.o_bf16 == prepped.o_bf16, "prep+step_prepped BF16 outputs match oracle bit for bit");

    // commit_state=0 and write_out=0 must leave state and output untouched.
    const KdaStepOut noc = run_step_prepped(qkv, prep, state0, M, H, 0, 0);
    require(noc.state == state0, "commit_state=0 preserves S_state");
    require(max_abs_diff(noc.o_f32, std::vector<float>((size_t)M * qd, 0.0f)) == 0.0f,
            "write_out=0 leaves o_out zero");
    std::printf("  KDA prep+step_prepped vs step_f32: state max_err=%.3e o max_err=%.3e\n",
                state_err, o_err);
}

// Scalar reference for glm5_mla_qback_bf16.
std::vector<float> qback_ref(const std::vector<uint16_t>& q, const std::vector<uint16_t>& kvb,
                             int M, int H) {
    std::vector<float> out((size_t)M * H * 512, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            for (int j = 0; j < 512; ++j) {
                float acc = 0.0f;
                for (int i = 0; i < 256; ++i) {
                    acc = std::fma(bf2f(q[((long)m * H + h) * 256 + i]),
                                   bf2f(kvb[((long)h * 512 + i) * 512 + j]), acc);
                }
                out[((long)m * H + h) * 512 + j] = acc;
            }
        }
    }
    return out;
}

// Scalar reference for glm5_mla_vproj_bf16.
std::vector<float> vproj_ref(const std::vector<uint16_t>& lat, const std::vector<uint16_t>& kvb,
                             int M, int H) {
    std::vector<float> out((size_t)M * H * 256, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < 256; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < 512; ++j) {
                    acc = std::fma(bf2f(lat[((long)m * H + h) * 512 + j]),
                                   bf2f(kvb[((long)h * 512 + 256 + i) * 512 + j]), acc);
                }
                out[((long)m * H + h) * 256 + i] = acc;
            }
        }
    }
    return out;
}

// Emulates the glm5_mla_qback_xmx_bf16 tiling: 32x128 work-groups, 16x32 subgroup tiles, 8-row blocks,
// gathered strided k_nope columns, and head-indexed input/output strides.
std::vector<float> qback_xmx_emul(const std::vector<uint16_t>& q, const std::vector<uint16_t>& kvb,
                                  int M, int H, std::vector<int>& hits) {
    const int m_groups = (M + 31) / 32;
    std::vector<float> out((size_t)M * H * 512, 0.0f);
    hits.assign((size_t)M * H * 512, 0);
    for (int h = 0; h < H; ++h) {
        for (int lin = 0; lin < m_groups * 4; ++lin) {
            const int mb = lin % m_groups;
            const int nb = lin / m_groups;
            for (int sg = 0; sg < 8; ++sg) {
                const int m0 = mb * 32 + (sg >> 2) * 16;
                const int n0 = nb * 128 + (sg & 3) * 32;
                if (m0 >= M || n0 >= 512) continue;
                const bool has_m1 = m0 + 8 < M;
                for (int lane = 0; lane < 16; ++lane) {
                    const int col0 = n0 + lane;
                    const int col1 = n0 + 16 + lane;
                    float c00[8] = {}, c10[8] = {}, c01[8] = {}, c11[8] = {};
                    for (int k0 = 0; k0 < 256; k0 += 32) {
                        for (int r = 0; r < 8; ++r) {
                            const int row = m0 + r;
                            if (row >= M) continue;
                            for (int kk = 0; kk < 32; ++kk) {
                                const int k = k0 + kk;
                                const float x = bf2f(q[((long)row * H + h) * 256 + k]);
                                const float w0 = bf2f(kvb[((long)h * 512 + k) * 512 + col0]);
                                const float w1 = bf2f(kvb[((long)h * 512 + k) * 512 + col1]);
                                c00[r] = std::fma(x, w0, c00[r]);
                                c01[r] = std::fma(x, w1, c01[r]);
                            }
                        }
                        if (has_m1) {
                            for (int r = 0; r < 8; ++r) {
                                const int row = m0 + 8 + r;
                                if (row >= M) continue;
                                for (int kk = 0; kk < 32; ++kk) {
                                    const int k = k0 + kk;
                                    const float x = bf2f(q[((long)row * H + h) * 256 + k]);
                                    const float w0 = bf2f(kvb[((long)h * 512 + k) * 512 + col0]);
                                    const float w1 = bf2f(kvb[((long)h * 512 + k) * 512 + col1]);
                                    c10[r] = std::fma(x, w0, c10[r]);
                                    c11[r] = std::fma(x, w1, c11[r]);
                                }
                            }
                        }
                    }
                    for (int r = 0; r < 8; ++r) {
                        const int row = m0 + r;
                        if (row < M) {
                            const long o = ((long)row * H + h) * 512;
                            out[o + col0] = c00[r];
                            ++hits[o + col0];
                            out[o + col1] = c01[r];
                            ++hits[o + col1];
                        }
                        const int row1 = row + 8;
                        if (has_m1 && row1 < M) {
                            const long o = ((long)row1 * H + h) * 512;
                            out[o + col0] = c10[r];
                            ++hits[o + col0];
                            out[o + col1] = c11[r];
                            ++hits[o + col1];
                        }
                    }
                }
            }
        }
    }
    return out;
}

// Emulates the glm5_mla_vproj_xmx_bf16 tiling: 32x128 work-groups, 16x32 subgroup tiles, contiguous
// v-row loads from kv_b_proj, and head-indexed input/output strides.
std::vector<float> vproj_xmx_emul(const std::vector<uint16_t>& lat, const std::vector<uint16_t>& kvb,
                                  int M, int H, std::vector<int>& hits) {
    const int m_groups = (M + 31) / 32;
    std::vector<float> out((size_t)M * H * 256, 0.0f);
    hits.assign((size_t)M * H * 256, 0);
    for (int h = 0; h < H; ++h) {
        for (int lin = 0; lin < m_groups * 2; ++lin) {
            const int mb = lin % m_groups;
            const int nb = lin / m_groups;
            for (int sg = 0; sg < 8; ++sg) {
                const int m0 = mb * 32 + (sg >> 2) * 16;
                const int n0 = nb * 128 + (sg & 3) * 32;
                if (m0 >= M || n0 >= 256) continue;
                const bool has_m1 = m0 + 8 < M;
                for (int lane = 0; lane < 16; ++lane) {
                    const int col0 = n0 + lane;
                    const int col1 = n0 + 16 + lane;
                    float c00[8] = {}, c10[8] = {}, c01[8] = {}, c11[8] = {};
                    for (int k0 = 0; k0 < 512; k0 += 32) {
                        for (int r = 0; r < 8; ++r) {
                            const int row = m0 + r;
                            if (row >= M) continue;
                            for (int kk = 0; kk < 32; ++kk) {
                                const int k = k0 + kk;
                                const float x = bf2f(lat[((long)row * H + h) * 512 + k]);
                                const float w0 = bf2f(kvb[((long)h * 512 + 256 + col0) * 512 + k]);
                                const float w1 = bf2f(kvb[((long)h * 512 + 256 + col1) * 512 + k]);
                                c00[r] = std::fma(x, w0, c00[r]);
                                c01[r] = std::fma(x, w1, c01[r]);
                            }
                        }
                        if (has_m1) {
                            for (int r = 0; r < 8; ++r) {
                                const int row = m0 + 8 + r;
                                if (row >= M) continue;
                                for (int kk = 0; kk < 32; ++kk) {
                                    const int k = k0 + kk;
                                    const float x = bf2f(lat[((long)row * H + h) * 512 + k]);
                                    const float w0 = bf2f(kvb[((long)h * 512 + 256 + col0) * 512 + k]);
                                    const float w1 = bf2f(kvb[((long)h * 512 + 256 + col1) * 512 + k]);
                                    c10[r] = std::fma(x, w0, c10[r]);
                                    c11[r] = std::fma(x, w1, c11[r]);
                                }
                            }
                        }
                    }
                    for (int r = 0; r < 8; ++r) {
                        const int row = m0 + r;
                        if (row < M) {
                            const long o = ((long)row * H + h) * 256;
                            out[o + col0] = c00[r];
                            ++hits[o + col0];
                            out[o + col1] = c01[r];
                            ++hits[o + col1];
                        }
                        const int row1 = row + 8;
                        if (has_m1 && row1 < M) {
                            const long o = ((long)row1 * H + h) * 256;
                            out[o + col0] = c10[r];
                            ++hits[o + col0];
                            out[o + col1] = c11[r];
                            ++hits[o + col1];
                        }
                    }
                }
            }
        }
    }
    return out;
}

// Emulates the coalesced glm5_mla_vproj_bf16: one 16-lane subgroup per (m, h, i), each lane reduces two
// contiguous K values per step (k = lane*2 + 32*t) and sub_group_reduce_add folds the lanes.
std::vector<float> vproj_coalesced_emul(const std::vector<uint16_t>& lat, const std::vector<uint16_t>& kvb,
                                        int M, int H, std::vector<int>& hits) {
    std::vector<float> out((size_t)M * H * 256, 0.0f);
    hits.assign((size_t)M * H * 256, 0);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            for (int gx = 0; gx < 16; ++gx) {
                for (int sg = 0; sg < 16; ++sg) {
                    const int i = gx * 16 + sg;
                    if (i >= 256) continue;
                    float lane_acc[16] = {};
                    for (int lane = 0; lane < 16; ++lane) {
                        float acc = 0.0f;
                        for (int k = lane * 2; k < 512; k += 32) {
                            const float a0 = bf2f(lat[((long)m * H + h) * 512 + k]);
                            const float w0 = bf2f(kvb[((long)h * 512 + 256 + i) * 512 + k]);
                            acc = std::fma(a0, w0, acc);
                            const float a1 = bf2f(lat[((long)m * H + h) * 512 + k + 1]);
                            const float w1 = bf2f(kvb[((long)h * 512 + 256 + i) * 512 + k + 1]);
                            acc = std::fma(a1, w1, acc);
                        }
                        lane_acc[lane] = acc;
                    }
                    float total = 0.0f;
                    for (int lane = 0; lane < 16; ++lane) total += lane_acc[lane];
                    const long o = ((long)m * H + h) * 256 + i;
                    out[(size_t)o] = total;
                    hits[(size_t)o] = 1;
                }
            }
        }
    }
    return out;
}

void test_mla_vproj_coalesced() {
    for (const int M : {1, 5, 7}) {
        constexpr int H = 3;
        Rng rng(0x94D049BB133111EBull + (uint64_t)M);
        std::vector<uint16_t> lat((size_t)M * H * 512);
        for (auto& x : lat) x = rng.bf16(0.25f);
        std::vector<uint16_t> kvb((size_t)H * 512 * 512);
        for (auto& x : kvb) x = rng.bf16(0.25f);
        const std::vector<float> ref = vproj_ref(lat, kvb, M, H);
        std::vector<int> hits;
        const std::vector<float> got = vproj_coalesced_emul(lat, kvb, M, H, hits);
        const float err = max_abs_diff(ref, got);
        require(err < 1e-5f, "coalesced vproj matches scalar reference (max_err < 1e-5)");
        require(std::all_of(hits.begin(), hits.end(), [](int c) { return c == 1; }),
                "coalesced vproj writes every output element exactly once");
        bool bf_ok = true;
        for (size_t i = 0; i < ref.size(); ++i) bf_ok &= f2bf(ref[i]) == f2bf(got[i]);
        require(bf_ok, "coalesced vproj BF16 outputs match scalar reference bit for bit");
        std::printf("  MLA vproj coalesced M=%d H=%d: max_err=%.3e (all outputs written once, BF16 exact)\n", M, H, err);
    }
}

void test_mla_qback_vproj_layout() {
    for (const int M : {1, 5, 7}) {
        constexpr int H = 3;
        Rng rng(0x94D049BB133111EBull + (uint64_t)M);
        std::vector<uint16_t> q((size_t)M * H * 256);
        for (auto& x : q) x = rng.bf16(0.25f);
        std::vector<uint16_t> lat((size_t)M * H * 512);
        for (auto& x : lat) x = rng.bf16(0.25f);
        std::vector<uint16_t> kvb((size_t)H * 512 * 512);
        for (auto& x : kvb) x = rng.bf16(0.25f);

        const std::vector<float> qref = qback_ref(q, kvb, M, H);
        std::vector<int> qhits;
        const std::vector<float> qxmx = qback_xmx_emul(q, kvb, M, H, qhits);
        const float qerr = max_abs_diff(qref, qxmx);
        require(qerr < 1e-5f, "XMX qback tile/layout math matches scalar reference (max_err < 1e-5)");
        require(std::all_of(qhits.begin(), qhits.end(), [](int c) { return c == 1; }),
                "XMX qback writes every output element exactly once");
        // BF16 outputs must agree after rounding.
        bool qbf_ok = true;
        for (size_t i = 0; i < qref.size(); ++i)
            qbf_ok &= f2bf(qref[i]) == f2bf(qxmx[i]);
        require(qbf_ok, "XMX qback BF16 outputs match scalar reference");

        const std::vector<float> vref = vproj_ref(lat, kvb, M, H);
        std::vector<int> vhits;
        const std::vector<float> vxmx = vproj_xmx_emul(lat, kvb, M, H, vhits);
        const float verr = max_abs_diff(vref, vxmx);
        require(verr < 1e-5f, "XMX vproj tile/layout math matches scalar reference (max_err < 1e-5)");
        require(std::all_of(vhits.begin(), vhits.end(), [](int c) { return c == 1; }),
                "XMX vproj writes every output element exactly once");
        bool vbf_ok = true;
        for (size_t i = 0; i < vref.size(); ++i)
            vbf_ok &= f2bf(vref[i]) == f2bf(vxmx[i]);
        require(vbf_ok, "XMX vproj BF16 outputs match scalar reference");
        std::printf("  MLA M=%d H=%d: qback max_err=%.3e vproj max_err=%.3e (all outputs written once)\n",
                    M, H, qerr, verr);
    }
}

// glm5_kda_step_nobar_f32 must stay a barrier-free drop-in for glm5_kda_step_prepped_f32: same launch geometry,
// same arguments, same arithmetic (so run_step_prepped above is also its oracle), and no SLM or barrier. This reads
// the kernel source because the CPU suite has no OpenCL runtime.
std::string kernel_text(const std::string& src, const std::string& name) {
    const size_t at = src.find("kernel void " + name + "(");
    require(at != std::string::npos, "kernel present in glm5_next_ops.cl");
    size_t i = src.find('{', at);
    int depth = 0;
    size_t end = i;
    for (; end < src.size(); ++end) {
        if (src[end] == '{') ++depth;
        if (src[end] == '}' && --depth == 0) break;
    }
    return src.substr(at, end - at + 1);
}

std::string params_of(const std::string& kernel) {
    const size_t a = kernel.find('(');
    const size_t b = kernel.find(") {");
    require(a != std::string::npos && b != std::string::npos, "kernel parameter list found");
    std::string p = kernel.substr(a, b - a);
    // Drop line comments so only the typed parameter list is compared.
    std::string out;
    std::istringstream in(p);
    for (std::string line; std::getline(in, line);) {
        const size_t c = line.find("//");
        if (c != std::string::npos) line.erase(c);
        out += line;
    }
    return out;
}

void test_nobar_kernel_contract() {
    std::ifstream in("kernels/glm5_next_ops.cl", std::ios::binary);
    require((bool)in, "kernels/glm5_next_ops.cl readable from repo root");
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    const std::string prepped = kernel_text(src, "glm5_kda_step_prepped_f32");
    const std::string nobar = kernel_text(src, "glm5_kda_step_nobar_f32");
    require(nobar.find("barrier(") == std::string::npos, "nobar kernel has no barrier");
    require(nobar.find("local ") == std::string::npos, "nobar kernel declares no SLM");
    require(params_of(nobar) == params_of(prepped), "nobar kernel takes exactly the prepped kernel's arguments");
    for (const char* stmt : {"s_row *= dec;", "sub_group_reduce_add(g5_dot8(s_row, kv))",
                             "fma((float8)(delta), kv, s_row)", "sub_group_reduce_add(g5_dot8(s_row, qv))",
                             "(v_val - kv_mem) * beta", "intel_sub_group_block_read8(s_ptr)",
                             "intel_sub_group_block_write8(s_ptr, as_uint8(s_row))"}) {
        require(prepped.find(stmt) != std::string::npos, "prepped kernel carries the reference statement");
        require(nobar.find(stmt) != std::string::npos, "nobar kernel carries the same statement");
    }
    // Launch geometry: both are 256-thread work-groups with 16-lane subgroups, 16 value rows per group.
    for (const char* attr : {"reqd_work_group_size(256, 1, 1)", "intel_reqd_sub_group_size(16)"}) {
        const size_t pa = src.rfind(attr, src.find("kernel void glm5_kda_step_prepped_f32("));
        const size_t pn = src.rfind(attr, src.find("kernel void glm5_kda_step_nobar_f32("));
        require(pa != std::string::npos && pn != std::string::npos, "both KDA step kernels carry the launch attributes");
    }
    require(nobar.find("vblk * 16 + sg") != std::string::npos && prepped.find("vblk * 16 + sg") != std::string::npos,
            "both kernels map value row v = vblk*16 + sg");
}

// ---------------------------------------------------------------------------------------------
// glm5_router_topk_sigmoid vs glm5_router_topk_sigmoid_par (kernels/glm5_next_ops.cl): both kernels emulated
// statement for statement in scalar C++. The serial oracle is lane 0's loop; the parallel one runs the 256 threads
// (16 subgroups x 16 lanes) through the per-thread stride scan, the shuffle reductions and the SLM passes in launch
// order. Ids and FP32 weights must be bit-identical.
// ---------------------------------------------------------------------------------------------

struct RouterOut {
    std::vector<int> ids;
    std::vector<float> w;
};

float router_sig(float z) { return 1.0f / (1.0f + std::exp(-z)); }

// logits: F32 scores [S, E] (bf16 ones are pre-rounded by the caller).
RouterOut router_serial(const std::vector<float>& logits, const std::vector<float>& bias, int S, int E, int topk,
                        float route_scale) {
    RouterOut r;
    r.ids.assign((size_t)S * topk, 0);
    r.w.assign((size_t)S * topk, 0.0f);
    std::vector<float> sel(512);
    for (int s = 0; s < S; ++s) {
        for (int e = 0; e < E; ++e) sel[e] = router_sig(logits[(size_t)s * E + e]) + bias[e];
        float wsum = 0.0f;
        int ids[16];
        float ws[16];
        for (int k = 0; k < topk; ++k) {
            float best = -INFINITY;
            int bi = 0;
            for (int e = 0; e < E; ++e) {
                const float v = sel[e];
                if (v > best || (v == best && e < bi)) { best = v; bi = e; }
            }
            ids[k] = bi;
            ws[k] = router_sig(logits[(size_t)s * E + bi]);
            wsum += ws[k];
            sel[bi] = -INFINITY;
        }
        for (int k = 0; k < topk; ++k) {
            r.ids[(size_t)s * topk + k] = ids[k];
            r.w[(size_t)s * topk + k] = route_scale * ws[k] / (wsum + 1e-20f);
        }
    }
    return r;
}

bool router_better(float v, int i, float best, int bi) { return v > best || (v == best && i < bi); }

RouterOut router_parallel(const std::vector<float>& logits, const std::vector<float>& bias, int S, int E, int topk,
                          float route_scale) {
    RouterOut r;
    r.ids.assign((size_t)S * topk, 0);
    r.w.assign((size_t)S * topk, 0.0f);
    std::vector<float> s_sig(512), s_sc(512), s_red(16);
    std::vector<int> s_rid(16), sel_id(16);
    std::vector<float> sel_sig(16);
    const int NT = 256;
    for (int s = 0; s < S; ++s) {
        for (int lid = 0; lid < NT; ++lid) {
            for (int e = lid; e < E; e += NT) {
                const float sig = router_sig(logits[(size_t)s * E + e]);
                s_sig[e] = sig;
                s_sc[e] = sig + bias[e];
            }
        }
        // barrier
        std::vector<float> best(NT);
        std::vector<int> bi(NT);
        for (int k = 0; k < topk; ++k) {
            for (int lid = 0; lid < NT; ++lid) {
                best[lid] = -INFINITY;
                bi[lid] = 0;
                for (int e = lid; e < E; e += NT) {
                    if (router_better(s_sc[e], e, best[lid], bi[lid])) { best[lid] = s_sc[e]; bi[lid] = e; }
                }
            }
            // subgroup shuffle-xor reduction: every lane sees the same reduced pair per step
            for (int d = 8; d > 0; d >>= 1) {
                std::vector<float> nb(NT);
                std::vector<int> ni(NT);
                for (int lid = 0; lid < NT; ++lid) {
                    const int src = lid ^ d;
                    nb[lid] = router_better(best[src], bi[src], best[lid], bi[lid]) ? best[src] : best[lid];
                    ni[lid] = router_better(best[src], bi[src], best[lid], bi[lid]) ? bi[src] : bi[lid];
                }
                best.swap(nb);
                bi.swap(ni);
            }
            for (int sg = 0; sg < 16; ++sg) { s_red[sg] = best[sg * 16]; s_rid[sg] = bi[sg * 16]; }
            // barrier
            {
                float b[16];
                int i[16];
                for (int lane = 0; lane < 16; ++lane) { b[lane] = s_red[lane]; i[lane] = s_rid[lane]; }
                for (int d = 8; d > 0; d >>= 1) {
                    float nb[16];
                    int ni[16];
                    for (int lane = 0; lane < 16; ++lane) {
                        const int src = lane ^ d;
                        const bool take = router_better(b[src], i[src], b[lane], i[lane]);
                        nb[lane] = take ? b[src] : b[lane];
                        ni[lane] = take ? i[src] : i[lane];
                    }
                    for (int lane = 0; lane < 16; ++lane) { b[lane] = nb[lane]; i[lane] = ni[lane]; }
                }
                s_red[0] = b[0];
                s_rid[0] = i[0];
                sel_id[k] = i[0];
                sel_sig[k] = s_sig[i[0]];
            }
            // barrier
            s_sc[s_rid[0]] = -INFINITY;
            // barrier
        }
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) wsum += sel_sig[k];
        for (int k = 0; k < topk; ++k) {
            r.ids[(size_t)s * topk + k] = sel_id[k];
            r.w[(size_t)s * topk + k] = route_scale * sel_sig[k] / (wsum + 1e-20f);
        }
    }
    return r;
}

uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

void check_router_pair(const char* what, const std::vector<float>& logits, const std::vector<float>& bias, int S, int E,
                       int topk, float route_scale) {
    const RouterOut a = router_serial(logits, bias, S, E, topk, route_scale);
    const RouterOut b = router_parallel(logits, bias, S, E, topk, route_scale);
    char msg[256];
    for (size_t i = 0; i < a.ids.size(); ++i) {
        if (a.ids[i] != b.ids[i]) {
            std::snprintf(msg, sizeof msg, "%s: out_idx[%zu] serial %d parallel %d", what, i, a.ids[i], b.ids[i]);
            require(false, msg);
        }
        if (fbits(a.w[i]) != fbits(b.w[i])) {
            std::snprintf(msg, sizeof msg, "%s: out_w[%zu] serial %.9g (0x%08x) parallel %.9g (0x%08x)", what, i,
                          (double)a.w[i], fbits(a.w[i]), (double)b.w[i], fbits(b.w[i]));
            require(false, msg);
        }
    }
    ++g_checks;
}

void fill_case(std::vector<float>& logits, std::vector<float>& bias, int S, int E, int kind, uint64_t seed) {
    Rng rng(seed);
    logits.assign((size_t)S * E, 0.0f);
    bias.assign(E, 0.0f);
    for (int e = 0; e < E; ++e) bias[e] = rng.uniform() * 0.05f;
    for (int s = 0; s < S; ++s) {
        for (int e = 0; e < E; ++e) {
            float z = rng.uniform() * 6.0f;
            if (kind == 1) z = (float)(rng.next() % 5) - 2.0f;                       // coarse values: many exact ties
            if (kind == 2) z = -std::fabs(z) - 1.0f;                                  // all negative logits
            if (kind == 3) z = (e & 1) ? 80.0f : -80.0f;                              // saturated sigmoids
            if (kind == 4) z = (e % 7 == 0) ? 0.0f : z;                               // exact sigmoid 0.5 among random
            logits[(size_t)s * E + e] = z;
        }
    }
    if (kind == 5) {  // bf16-rounded logits, as the BF16 path delivers them
        for (auto& z : logits) z = bf2f(f2bf(z));
    }
    if (kind == 1) std::fill(bias.begin(), bias.end(), 0.0f);  // ties in the score itself
}

void test_router_topk_parallel_parity() {
    std::ifstream in("kernels/glm5_next_ops.cl", std::ios::binary);
    require((bool)in, "kernels/glm5_next_ops.cl readable from repo root");
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    const std::string ser = kernel_text(src, "glm5_router_topk_sigmoid");
    const std::string par = kernel_text(src, "glm5_router_topk_sigmoid_par");
    require(params_of(par) == params_of(ser), "parallel top-k kernel takes exactly the serial kernel's arguments");
    const size_t pk = src.find("kernel void glm5_router_topk_sigmoid_par(");
    require(src.rfind("reqd_work_group_size(256, 1, 1)", pk) != std::string::npos &&
                src.rfind("intel_reqd_sub_group_size(16)", pk) != std::string::npos,
            "parallel top-k kernel carries the 256-thread / 16-lane launch attributes");
    for (const char* stmt : {"s_sc[s_rid[0]] = -INFINITY", "sub_group_shuffle_xor(best, d)",
                             "route_scale * sel_sig[k] / (wsum + 1e-20f)", "if (sg == 0)"}) {
        require(par.find(stmt) != std::string::npos, "parallel top-k kernel carries the reduction / retire statement");
    }
    require(par.find("select(") == std::string::npos, "parallel top-k kernel has no select()");
    // The sum is formed in pick order from the stored sigmoids: same statements as the serial weight loop.
    require(par.find("wsum += sel_sig[k]") != std::string::npos && ser.find("wsum += ws[k]") != std::string::npos,
            "both top-k kernels accumulate the weight sum in pick order");

    std::vector<float> logits, bias;
    struct Shape { int E, topk; };
    const Shape shapes[] = {{288, 8}, {384, 6}, {160, 6}, {256, 8}, {512, 16}, {64, 8}, {17, 4}, {100, 1}, {300, 16}};
    for (const Shape& sh : shapes) {
        for (int kind = 0; kind <= 5; ++kind) {
            for (uint64_t seed = 1; seed <= 6; ++seed) {
                fill_case(logits, bias, 4, sh.E, kind, seed * 7919u + (uint64_t)sh.E * 31u + (uint64_t)kind);
                check_router_pair("router parity", logits, bias, 4, sh.E, sh.topk, 2.5f);
            }
        }
    }
    // Fully tied experts: every pick falls to the lowest remaining id.
    logits.assign(288 * 2, 0.0f);
    bias.assign(288, 0.25f);
    check_router_pair("all-tied experts", logits, bias, 2, 288, 8, 1.0f);
    // Saturated positive logits: every sigmoid is exactly 1.0f, so bias alone orders the picks.
    logits.assign(384, 60.0f);
    bias.assign(384, 0.0f);
    for (int e = 0; e < 384; ++e) bias[e] = (e % 11 == 3) ? 0.5f : -0.5f;
    check_router_pair("saturated logits + tied bias", logits, bias, 1, 384, 6, 3.0f);
    // Huge negative logits: every sigmoid underflows to 0, weights come out of the 1e-20f guard identically.
    logits.assign(288 * 4, -200.0f);
    bias.assign(288, 0.1f);
    check_router_pair("underflowed sigmoids", logits, bias, 4, 288, 8, 1.0f);
    // Tie across the stride boundary: expert 0 and expert 256 share the top score, 256 must never win.
    Rng rng(4242);
    logits.assign(288 * 4, 0.0f);
    bias.assign(288, 0.0f);
    for (auto& z : logits) z = rng.uniform() * 2.0f;
    for (int s = 0; s < 4; ++s) {
        logits[(size_t)s * 288 + 0] = 3.0f;
        logits[(size_t)s * 288 + 256] = 3.0f;
        logits[(size_t)s * 288 + 17] = 3.0f;
    }
    check_router_pair("cross-stride tie", logits, bias, 4, 288, 8, 1.5f);
}

} // namespace

int main() {
    std::printf("[glm5_kda_mla_xmx_cpu] KDA prep + step_prepped oracle parity\n");
    test_kda_prep_step_parity();
    std::printf("[glm5_kda_mla_xmx_cpu] router top-k serial vs parallel parity\n");
    test_router_topk_parallel_parity();
    std::printf("[glm5_kda_mla_xmx_cpu] nobar KDA kernel contract\n");
    test_nobar_kernel_contract();
    std::printf("[glm5_kda_mla_xmx_cpu] MLA qback/vproj XMX tiling and layout math\n");
    test_mla_qback_vproj_layout();
    std::printf("[glm5_kda_mla_xmx_cpu] MLA coalesced vproj parity\n");
    test_mla_vproj_coalesced();
    std::printf("test_glm5_kda_mla_xmx_cpu: %d checks passed\n", g_checks);
    return 0;
}
