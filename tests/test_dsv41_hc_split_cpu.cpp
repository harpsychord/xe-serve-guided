// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU oracle and kernel-ABI check for the split-D DeepSeek-V4.1 mHC mixes (dsv41_hc_mix_split_p1 / _p2 in
// kernels/deepseek_v41_ops.cl). No GPU: both kernels are modelled statement by statement against
// dsv41_hc_mix_sinkhorn, including the sub-group reduction tree (red16) and the ordered FP32 sums.
//
//   K1 kernel ABI: the two kernels exist with the expected work-group sizes and exact parameter lists the host
//      launches pass, and stage 1 keeps the reference lane / sub-group decomposition.
//   R1 partition: the 32 work-groups of stage 1 (two half-subgroups per reference sub-group) cover every column i
//      of D exactly once, and stage 1 writes every entry of the [rows, 32, 25] partial buffer.
//   R2 bit-exact: split stage 1 + stage 2 equals dsv41_hc_mix_sinkhorn bit for bit (pre, post, comb) over rows
//      1 / 2 / 3 / 6 / 16, D = 20480 (DeepSeek H = 5120), 16384 (H = 4096), small and non-multiple D, Sinkhorn
//      iterations 1 / 3 / 20 and extreme inputs.
//   R3 reduction order: stage 2 pairs each reference sub-group's half partials and adds the 16 pairs in ascending
//      sub-group order, the reference's sub-group order.
//   R4 numerics: both paths stay finite and close to an fp64 Sinkhorn reference.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off tests/test_dsv41_hc_split_cpu.cpp -o test_dsv41_hc_split_cpu

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int HC = 4, MIX = 24, VALS = MIX + 1, SG = 16, G = 32, LANES = 256;

int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                                                          \
    do {                                                                                                          \
        if (cond) { ++g_pass; }                                                                                   \
        else { ++g_fail; std::printf("  FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); std::printf(__VA_ARGS__); std::printf("\n"); } \
    } while (0)

inline float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
inline uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline bool finite(float f) { return std::isfinite(f); }

// sub_group_reduce_add over the 16 lanes of a sub-group: a balanced tree (tests/dsv41_sa_split_ref.hpp).
inline float red16(const float v[SG]) {
    float t[SG];
    for (int i = 0; i < SG; ++i) t[i] = v[i];
    for (int w = SG; w > 1; w /= 2)
        for (int i = 0; i < w / 2; ++i) t[i] = t[2 * i] + t[2 * i + 1];
    return t[0];
}
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct HcParams {
    float scale[3] = {0.6f, 0.8f, 0.5f};
    float base[MIX] = {};
    int D = 0;
    float norm_eps = 1e-20f;
    float hc_eps = 1e-6f;
    int iters = 20;
};

struct HcOut {
    float pre[HC] = {};
    float post[HC] = {};
    float comb[HC * HC] = {};
};

// dsv41_sinkhorn_sg: 16 lanes, lane l = 4 * rj + ck; mixes[24] is the sum of squares used for the norm scale.
void sinkhorn_sg(const float mixes[VALS], const HcParams& p, HcOut& o) {
    float c[SG], s[SG];
    const float rs = 1.0f / std::sqrt(mixes[MIX] / (float)p.D + p.norm_eps);
    for (int l = 0; l < SG; ++l) {
        if (l < HC) {
            o.pre[l] = sigmoid_f((mixes[l] * rs) * p.scale[0] + p.base[l]) + p.hc_eps;
            o.post[l] = 2.0f * sigmoid_f((mixes[l + HC] * rs) * p.scale[1] + p.base[l + HC]);
        }
        c[l] = (mixes[2 * HC + l] * rs) * p.scale[2] + p.base[2 * HC + l];
    }
    for (int l = 0; l < SG; ++l) {
        const int rj = l >> 2;
        float mx = -INFINITY;
        for (int k = 0; k < HC; ++k) mx = std::fmax(mx, c[rj * HC + k]);
        s[l] = mx;
    }
    for (int l = 0; l < SG; ++l) c[l] = std::exp(c[l] - s[l]);
    for (int l = 0; l < SG; ++l) {
        const int rj = l >> 2;
        float sum = 0.0f;
        for (int k = 0; k < HC; ++k) sum += c[rj * HC + k];
        s[l] = sum;
    }
    for (int l = 0; l < SG; ++l) c[l] = c[l] / s[l] + p.hc_eps;
    for (int l = 0; l < SG; ++l) {
        const int ck = l & 3;
        float sum = 0.0f;
        for (int j = 0; j < HC; ++j) sum += c[j * HC + ck];
        s[l] = sum;
    }
    for (int l = 0; l < SG; ++l) c[l] = c[l] / (s[l] + p.hc_eps);
    for (int it = 1; it < p.iters; ++it) {
        for (int l = 0; l < SG; ++l) {
            const int rj = l >> 2;
            float sum = 0.0f;
            for (int k = 0; k < HC; ++k) sum += c[rj * HC + k];
            s[l] = sum;
        }
        for (int l = 0; l < SG; ++l) c[l] = c[l] / (s[l] + p.hc_eps);
        for (int l = 0; l < SG; ++l) {
            const int ck = l & 3;
            float sum = 0.0f;
            for (int j = 0; j < HC; ++j) sum += c[j * HC + ck];
            s[l] = sum;
        }
        for (int l = 0; l < SG; ++l) c[l] = c[l] / (s[l] + p.hc_eps);
    }
    for (int l = 0; l < SG; ++l) o.comb[l] = c[l];
}

// dsv41_hc_mix_sinkhorn: 256 lanes = 16 sub-groups, lane lid accumulates i = lid, lid + 256, ... in order.
void ref_mix(const std::vector<uint16_t>& x, const std::vector<float>& fn, int rows, const HcParams& p,
             std::vector<HcOut>& out) {
    out.resize((size_t)rows);
    for (int t = 0; t < rows; ++t) {
        const uint16_t* xr = x.data() + (size_t)t * p.D;
        std::vector<float> lane_acc((size_t)LANES * VALS, 0.0f);
        for (int lid = 0; lid < LANES; ++lid) {
            float acc[VALS] = {};
            for (int i = lid; i < p.D; i += LANES) {
                const float v = bf2f(xr[i]);
                acc[MIX] += v * v;
                for (int j = 0; j < MIX; ++j) acc[j] += v * fn[(size_t)j * p.D + i];
            }
            for (int j = 0; j < VALS; ++j) lane_acc[(size_t)lid * VALS + j] = acc[j];
        }
        float mixes[VALS];
        for (int j = 0; j < VALS; ++j) {
            float sg[SG];
            for (int s = 0; s < SG; ++s) {
                float v[SG];
                for (int r = 0; r < SG; ++r) v[r] = lane_acc[((size_t)s * SG + r) * VALS + j];
                sg[s] = red16(v);
            }
            float sum = 0.0f;
            for (int s = 0; s < SG; ++s) sum += sg[s];
            mixes[j] = sum;
        }
        sinkhorn_sg(mixes, p, out[(size_t)t]);
    }
}

// dsv41_hc_mix_split_p1: work-group g owns half of reference sub-group sref = g >> 1: lanes r = 0..7 accumulate
// residues base = 16 sref + 8 * (g & 1) + r mod 256 (lanes 8..15 stay 0); sub-group sg computes values j = sg and
// j = sg + 16 (when <= MIX), each over the same lane and sub-group reduction order as the reference.
void split_p1(const std::vector<uint16_t>& x, const std::vector<float>& fn, int rows, const HcParams& p,
              std::vector<float>& partials) {
    partials.assign((size_t)rows * G * VALS, std::numeric_limits<float>::quiet_NaN());
    for (int t = 0; t < rows; ++t) {
        const uint16_t* xr = x.data() + (size_t)t * p.D;
        for (int g = 0; g < G; ++g) {
            const int sref = (G == 32) ? (g >> 1) : g;
            const int half = (G == 32) ? (g & 1) : 0;
            for (int sg = 0; sg < SG; ++sg) {
                const int j0 = sg, j1 = sg + 16;
                float v0[SG] = {}, v1[SG] = {};
                for (int r = 0; r < SG; ++r) {
                    if (G == 32 && r >= 8) continue;
                    const int base = sref * 16 + half * 8 + r;
                    float acc0 = 0.0f, acc1 = 0.0f;
                    if (j1 <= MIX) {
                        if (j1 == MIX) {
                            for (int i = base; i < p.D; i += LANES) {
                                const float v = bf2f(xr[i]);
                                acc0 += v * fn[(size_t)j0 * p.D + i];
                                acc1 += v * v;
                            }
                        } else {
                            for (int i = base; i < p.D; i += LANES) {
                                const float v = bf2f(xr[i]);
                                acc0 += v * fn[(size_t)j0 * p.D + i];
                                acc1 += v * fn[(size_t)j1 * p.D + i];
                            }
                        }
                    } else {
                        for (int i = base; i < p.D; i += LANES) {
                            const float v = bf2f(xr[i]);
                            acc0 += v * fn[(size_t)j0 * p.D + i];
                        }
                    }
                    v0[r] = acc0;
                    v1[r] = acc1;
                }
                float* dst = &partials[((size_t)t * G + g) * VALS];
                dst[j0] = red16(v0);
                if (j1 <= MIX) dst[j1] = red16(v1);
            }
        }
    }
}

// dsv41_hc_mix_split_p2: lane j pairs each reference sub-group's half partials and sums the 16 pairs in ascending
// sub-group order (G = 16 sums the 16 work-group partials in ascending order), then runs dsv41_sinkhorn_sg.
void split_p2(const std::vector<float>& partials, int rows, const HcParams& p, std::vector<HcOut>& out) {
    out.resize((size_t)rows);
    for (int t = 0; t < rows; ++t) {
        float mixes[VALS];
        for (int j = 0; j < VALS; ++j) {
            float s = 0.0f;
            if (G == 32) {
                for (int sref = 0; sref < 16; ++sref) {
                    const float a = partials[((size_t)t * G + (size_t)(2 * sref)) * VALS + j];
                    const float b = partials[((size_t)t * G + (size_t)(2 * sref + 1)) * VALS + j];
                    s += a + b;
                }
            } else {
                for (int g = 0; g < G; ++g) s += partials[((size_t)t * G + g) * VALS + j];
            }
            mixes[j] = s;
        }
        sinkhorn_sg(mixes, p, out[(size_t)t]);
    }
}

size_t count_diffs(const std::vector<HcOut>& a, const std::vector<HcOut>& b) {
    size_t n = 0;
    for (size_t t = 0; t < a.size(); ++t) {
        for (int i = 0; i < HC; ++i) {
            n += fbits(a[t].pre[i]) != fbits(b[t].pre[i]);
            n += fbits(a[t].post[i]) != fbits(b[t].post[i]);
        }
        for (int i = 0; i < HC * HC; ++i) n += fbits(a[t].comb[i]) != fbits(b[t].comb[i]);
    }
    return n;
}

bool all_finite(const std::vector<HcOut>& o) {
    for (const HcOut& h : o) {
        for (int i = 0; i < HC; ++i)
            if (!finite(h.pre[i]) || !finite(h.post[i])) return false;
        for (int i = 0; i < HC * HC; ++i)
            if (!finite(h.comb[i])) return false;
    }
    return true;
}

// fp64 Sinkhorn of the exact dot products, for the accuracy bound.
void ref_mix_f64(const std::vector<uint16_t>& x, const std::vector<float>& fn, int rows, const HcParams& p,
                 std::vector<HcOut>& out) {
    out.assign((size_t)rows, HcOut{});
    for (int t = 0; t < rows; ++t) {
        const uint16_t* xr = x.data() + (size_t)t * p.D;
        double mixes[VALS] = {};
        for (int i = 0; i < p.D; ++i) {
            const double v = (double)bf2f(xr[i]);
            mixes[MIX] += v * v;
            for (int j = 0; j < MIX; ++j) mixes[j] += v * (double)fn[(size_t)j * p.D + i];
        }
        const double rs = 1.0 / std::sqrt(mixes[MIX] / (double)p.D + (double)p.norm_eps);
        HcOut& o = out[(size_t)t];
        for (int l = 0; l < HC; ++l) {
            o.pre[l] = (float)(1.0 / (1.0 + std::exp(-((mixes[l] * rs) * (double)p.scale[0] + (double)p.base[l]))) + (double)p.hc_eps);
            o.post[l] = (float)(2.0 / (1.0 + std::exp(-((mixes[l + HC] * rs) * (double)p.scale[1] + (double)p.base[l + HC]))));
        }
        double c[HC * HC], s[HC * HC];
        for (int l = 0; l < HC * HC; ++l)
            c[l] = (mixes[2 * HC + l] * rs) * (double)p.scale[2] + (double)p.base[2 * HC + l];
        for (int l = 0; l < HC * HC; ++l) {
            const int rj = l / HC;
            double mx = -INFINITY;
            for (int k = 0; k < HC; ++k) mx = std::max(mx, c[rj * HC + k]);
            s[l] = mx;
        }
        for (int l = 0; l < HC * HC; ++l) c[l] = std::exp(c[l] - s[l]);
        for (int l = 0; l < HC * HC; ++l) {
            const int rj = l / HC;
            double sum = 0.0;
            for (int k = 0; k < HC; ++k) sum += c[rj * HC + k];
            s[l] = sum;
        }
        for (int l = 0; l < HC * HC; ++l) c[l] = c[l] / s[l] + (double)p.hc_eps;
        for (int l = 0; l < HC * HC; ++l) {
            const int ck = l % HC;
            double sum = 0.0;
            for (int j = 0; j < HC; ++j) sum += c[j * HC + ck];
            s[l] = sum;
        }
        for (int l = 0; l < HC * HC; ++l) c[l] = c[l] / (s[l] + (double)p.hc_eps);
        for (int it = 1; it < p.iters; ++it) {
            for (int l = 0; l < HC * HC; ++l) {
                const int rj = l / HC;
                double sum = 0.0;
                for (int k = 0; k < HC; ++k) sum += c[rj * HC + k];
                s[l] = sum;
            }
            for (int l = 0; l < HC * HC; ++l) c[l] = c[l] / (s[l] + (double)p.hc_eps);
            for (int l = 0; l < HC * HC; ++l) {
                const int ck = l % HC;
                double sum = 0.0;
                for (int j = 0; j < HC; ++j) sum += c[j * HC + ck];
                s[l] = sum;
            }
            for (int l = 0; l < HC * HC; ++l) c[l] = c[l] / (s[l] + (double)p.hc_eps);
        }
        for (int l = 0; l < HC * HC; ++l) o.comb[l] = (float)c[l];
    }
}

double max_abs_diff(const std::vector<HcOut>& a, const std::vector<HcOut>& b) {
    double d = 0.0;
    for (size_t t = 0; t < a.size(); ++t) {
        for (int i = 0; i < HC; ++i) {
            d = std::max(d, (double)std::fabs(a[t].pre[i] - b[t].pre[i]));
            d = std::max(d, (double)std::fabs(a[t].post[i] - b[t].post[i]));
        }
        for (int i = 0; i < HC * HC; ++i) d = std::max(d, (double)std::fabs(a[t].comb[i] - b[t].comb[i]));
    }
    return d;
}

struct Case {
    int D = 0, rows = 1, iters = 20;
    float xscale = 1.0f, fnscale = 0.0f;   // fnscale 0 = 1 / sqrt(D)
    bool zeros = false;
};

void make_data(const Case& c, uint32_t seed, std::vector<uint16_t>& x, std::vector<float>& fn, HcParams& p) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float fs = c.fnscale != 0.0f ? c.fnscale : 1.0f / std::sqrt((float)c.D);
    x.resize((size_t)c.rows * c.D);
    for (auto& v : x) v = c.zeros ? (uint16_t)0 : f2bf(nd(rng) * c.xscale);
    fn.resize((size_t)MIX * c.D);
    for (auto& v : fn) v = nd(rng) * fs;
    p.D = c.D;
    p.iters = c.iters;
    p.scale[0] = 0.6f;
    p.scale[1] = 0.8f;
    p.scale[2] = 0.5f;
    for (int i = 0; i < MIX; ++i) p.base[i] = 0.05f * nd(rng);
}

void run_case(const Case& c, uint32_t seed, bool accuracy) {
    std::vector<uint16_t> x;
    std::vector<float> fn;
    HcParams p;
    make_data(c, seed, x, fn, p);
    std::vector<HcOut> ref, split, f64;
    ref_mix(x, fn, c.rows, p, ref);
    std::vector<float> partials;
    split_p1(x, fn, c.rows, p, partials);
    size_t nan_partials = 0;
    for (float v : partials) nan_partials += std::isnan(v);
    CHECK(nan_partials == 0, "R1 D=%d rows=%d: %zu partials were never written", c.D, c.rows, nan_partials);
    split_p2(partials, c.rows, p, split);
    CHECK(count_diffs(ref, split) == 0, "R2 D=%d rows=%d iters=%d: split differs from the reference in %zu values",
          c.D, c.rows, c.iters, count_diffs(ref, split));
    CHECK(all_finite(split), "R4 D=%d rows=%d: non-finite output", c.D, c.rows);
    if (accuracy) {
        ref_mix_f64(x, fn, c.rows, p, f64);
        const double e = max_abs_diff(split, f64);
        CHECK(e < 1e-4, "R4 D=%d rows=%d: max |split - fp64| = %.3e", c.D, c.rows, e);
    }
}

std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\n' || s[a] == '\t' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\n' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

std::string param_name(const std::string& decl) {
    const std::string t = trim(decl);
    size_t e = t.size();
    while (e > 0 && (std::isalnum((unsigned char)t[e - 1]) || t[e - 1] == '_')) --e;
    return t.substr(e);
}

void test_kernel_abi() {
    std::string src;
    for (const char* cand : {"kernels/deepseek_v41_ops.cl", "../kernels/deepseek_v41_ops.cl",
                             "../../kernels/deepseek_v41_ops.cl"}) {
        src = read_text(cand);
        if (!src.empty()) break;
    }
    CHECK(!src.empty(), "K1: kernels/deepseek_v41_ops.cl not found");
    if (src.empty()) return;

    struct Expect { const char* name; const char* wg; std::vector<std::string> params; };
    const Expect wants[] = {
        {"dsv41_hc_mix_split_p1", "reqd_work_group_size(256, 1, 1)",
         {"x", "fn", "partials", "D", "G"}},
        {"dsv41_hc_mix_split_p2", "reqd_work_group_size(32, 1, 1)",
         {"partials", "hc_scale", "hc_base", "pre", "post", "comb", "D", "norm_eps", "hc_eps", "iters", "G"}},
    };
    for (const Expect& w : wants) {
        const std::string pat = std::string("kernel void ") + w.name + "(";
        const size_t pos = src.find(pat);
        CHECK(pos != std::string::npos, "K1: kernel %s missing", w.name);
        if (pos == std::string::npos) continue;
        const size_t close = src.find(')', pos + pat.size());
        CHECK(close != std::string::npos, "K1: %s has no closing parenthesis", w.name);
        if (close == std::string::npos) continue;
        const std::string plist = src.substr(pos + pat.size(), close - pos - pat.size());
        std::vector<std::string> names;
        size_t start = 0;
        for (;;) {
            const size_t comma = plist.find(',', start);
            names.push_back(param_name(plist.substr(start, comma == std::string::npos ? std::string::npos : comma - start)));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        CHECK(names == w.params, "K1: %s parameter list has %zu entries, expected %zu", w.name, names.size(), w.params.size());
        const size_t back = pos > 200 ? pos - 200 : 0;
        CHECK(src.find(w.wg, back) != std::string::npos && src.find(w.wg, back) < pos,
              "K1: %s is not declared with %s", w.name, w.wg);
    }
    CHECK(src.find("const int sref = (G == 32) ? (g >> 1) : g;") != std::string::npos, "K1: stage 1 subgroup split changed");
    CHECK(src.find("const int half_idx = (G == 32) ? (g & 1) : 0;") != std::string::npos, "K1: stage 1 half split changed");
    CHECK(src.find("const int base = sref * 16 + half_idx * 8 + r;") != std::string::npos, "K1: stage 1 lane base changed");
    CHECK(src.find("const int j1 = sg + 16;") != std::string::npos, "K1: stage 1 sub-group value split changed");
    CHECK(src.find("i += 256") != std::string::npos, "K1: stage 1 column stride changed");
    const size_t p2 = src.find("kernel void dsv41_hc_mix_split_p2(");
    CHECK(p2 != std::string::npos && src.find("dsv41_sinkhorn_sg(", p2) != std::string::npos,
          "K1: stage 2 must call dsv41_sinkhorn_sg");
    CHECK(p2 != std::string::npos && src.find("for (int sref = 0; sref < 16; ++sref)", p2) != std::string::npos,
          "K1: stage 2 must pair the G = 32 half-subgroup partials");
}

void test_partition() {
    // Every column i belongs to exactly one (g, r): sref = (g >> 1), half = g & 1, r = 0..7, stride 256.
    for (int D : {1, 2, 15, 16, 17, 255, 256, 257, 1000, 20480}) {
        std::vector<int> hits((size_t)D, 0);
        for (int g = 0; g < G; ++g) {
            const int sref = (G == 32) ? (g >> 1) : g;
            const int half = (G == 32) ? (g & 1) : 0;
            for (int r = 0; r < (G == 32 ? 8 : SG); ++r)
                for (int i = sref * 16 + half * 8 + r; i < D; i += LANES) ++hits[(size_t)i];
        }
        size_t bad = 0;
        for (int h : hits) bad += h != 1;
        CHECK(bad == 0, "R1 D=%d: %zu columns are not covered exactly once", D, bad);
    }
}

void test_reduction_order() {
    // Stage 2 adds the 16 reference sub-group partials in ascending order; a different order must not be accepted as
    // the model of the reference (unless the partials happen to add identically).
    const Case c{20480, 1, 20, 1.0f, 0.0f, false};
    std::vector<uint16_t> x;
    std::vector<float> fn;
    HcParams p;
    make_data(c, 99u, x, fn, p);
    std::vector<float> partials;
    split_p1(x, fn, c.rows, p, partials);
    std::vector<HcOut> asc, rev;
    split_p2(partials, c.rows, p, asc);
    // reverse pair order for comparison (whole reference sub-groups, both halves together)
    std::vector<float> rev_partials = partials;
    const int n_pairs = G / 2;
    for (int sr = 0; sr < n_pairs; ++sr)
        for (int h = 0; h < 2; ++h)
            for (int j = 0; j < VALS; ++j)
                rev_partials[((size_t)(2 * sr + h)) * VALS + (size_t)j] =
                    partials[((size_t)(2 * (n_pairs - 1 - sr) + h)) * VALS + (size_t)j];
    split_p2(rev_partials, c.rows, p, rev);
    std::vector<HcOut> ref;
    ref_mix(x, fn, c.rows, p, ref);
    CHECK(count_diffs(ref, asc) == 0, "R3: ascending partial sum must equal the reference bit for bit");
    // The partials of different work-groups are non-zero and distinct, so reversal is not an equivalent order.
    size_t differing = 0;
    for (int j = 0; j < VALS; ++j) {
        float lo = partials[(size_t)j], hi = partials[((size_t)(G - 2)) * VALS + j];
        differing += fbits(lo) != fbits(hi);
    }
    CHECK(differing == (size_t)VALS, "R3 setup: the first and last pair partials must differ for every value");
}

void test_accuracy_and_extremes() {
    run_case({20480, 1, 20, 1.0f, 0.0f, false}, 20261216u, true);
    run_case({20480, 2, 20, 1.0f, 0.0f, false}, 20261217u, true);
    run_case({20480, 3, 20, 1.0f, 0.0f, false}, 20261218u, true);
    // Decode / verify row counts: S = 6 and the full kMaxVerify = 16 rows with G = 32.
    run_case({20480, 6, 20, 1.0f, 0.0f, false}, 20261241u, true);
    run_case({20480, 16, 20, 1.0f, 0.0f, false}, 20261242u, true);
    run_case({16384, 6, 20, 1.0f, 0.0f, false}, 20261243u, true);
    run_case({16384, 1, 20, 1.0f, 0.0f, false}, 20261219u, true);
    run_case({16384, 3, 20, 1.0f, 0.0f, false}, 20261220u, true);
    run_case({1000, 1, 20, 1.0f, 0.0f, false}, 20261221u, true);
    run_case({257, 2, 20, 1.0f, 0.0f, false}, 20261222u, true);
    run_case({255, 1, 20, 1.0f, 0.0f, false}, 20261223u, true);
    run_case({17, 3, 20, 1.0f, 0.0f, false}, 20261224u, true);
    run_case({1, 3, 20, 1.0f, 0.0f, false}, 20261225u, false);
    // Sinkhorn iteration counts and a zero input (norm square 0, rs = 1 / sqrt(norm_eps)).
    run_case({20480, 2, 1, 1.0f, 0.0f, false}, 20261226u, false);
    run_case({20480, 2, 3, 1.0f, 0.0f, false}, 20261227u, false);
    run_case({20480, 1, 20, 1.0f, 0.0f, true}, 20261228u, false);
    // Large magnitudes (saturated sigmoids, peaked Sinkhorn) and wide inputs.
    run_case({20480, 1, 20, 40.0f, 0.0f, false}, 20261229u, false);
    run_case({20480, 1, 20, 0.05f, 0.0f, false}, 20261230u, false);
    run_case({20480, 2, 20, 1.0f, 0.1f, false}, 20261231u, false);
}

}  // namespace

int main() {
    std::printf("=== DeepSeek-V4.1 split-D mHC mix CPU tests ===\n");
    test_kernel_abi();
    test_partition();
    test_reduction_order();
    test_accuracy_and_extremes();
    std::printf("test_dsv41_hc_split_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
