// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU parity suite for the GLM-5.3-Flash prefill paths that have a scalar or host-relay fallback:
//   1. every run is deterministic (bit-identical logits and tokens on a rerun)
//   2. chunkwise WY KDA (XE_GLM5_KDA_CHUNK=1) vs the token-serial recurrence (XE_GLM5_KDA_CHUNK=0)
//   3. XMX mHC mix (XE_GLM5_HC_XMX=1) vs the per-token mix (XE_GLM5_HC_XMX=0)
//   4. a wide chunk that runs the layers strip by strip vs chunks that fit one strip, including prompts that end
//      one and three rows behind a strip boundary
//   5. with two devices, the P2P stage hand-off vs the pinned host relay (XE_PP_NO_P2P=1): bit-identical
// 2-4 change only the rounding of intermediate math (the CPU oracle of kernels/glm5_next_ops_prefill.h pins the
// kernels at 1e-4 against the FP32 recurrence), so they are compared on the prefill logits within a tolerance and
// the greedy continuation is reported; 1 and 5 must match bit for bit. The suite fails when the loaded kernel pack
// lacks the new kernels, so it cannot pass by comparing a fallback against itself.
//
// Build on a Level-Zero host:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc -o /tmp/test_glm53_prefill_gpu tests/test_glm53_prefill_gpu.cpp
//       src/glm5_next_engine.cpp src/glm5_next_model.cpp src/safetensors.cpp src/l0_runtime.cpp -lze_loader -lpthread
//   python3 tools/glm53_make_fixture.py /tmp/glm53fix exl3      (or: fp8)
//   flock -x /tmp/xe-gpu1.lock env ZE_AFFINITY_MASK=1 /tmp/test_glm53_prefill_gpu kernels /tmp/glm53fix [rows]

#include "../src/glm5_next_engine.hpp"
#include "../src/l0_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...) do { \
    if (cond) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } \
} while (0)

namespace {

// Rows of one strip of the wide-chunk layer flow (Glm5NextModel::kLayerStripRows); a prompt wider than this runs
// every layer strip by strip.
constexpr int kStripRows = 2048;

struct RunOut {
    std::vector<int> tokens;           // prefill token, then 8 greedy decode tokens
    std::vector<float> prefill_logits;
    std::string describe;
};

// Greedy prefill of `rows` tokens in chunks of `chunk` rows (0 = as wide as the engine allows), then 8 decode steps.
RunOut run(const std::string& dir, const std::string& kernel_dir, const std::vector<int>& devices, int pp, int rows,
           int chunk) {
    Glm5NextPipelineOptions po;
    po.pp = pp;
    po.devices = devices;
    po.host_budget_bytes = 64ull << 20;
    po.model.kernel_dir = kernel_dir;
    po.model.max_seq_len = rows + 64;
    po.model.expert_vram_slots = 8;
    po.model.expert_host_bytes = 64ull << 20;
    Glm5NextPipeline pipe(dir, po);
    std::vector<int32_t> prompt;
    for (int i = 0; i < rows; ++i) prompt.push_back((17 + i * 11) % 499 + 1);
    RunOut out;
    std::vector<float> logits;
    int tok = pipe.prefill(prompt, chunk, &logits);
    out.prefill_logits = logits;
    out.tokens.push_back(tok);
    int pos = rows;
    for (int step = 0; step < 8; ++step) {
        tok = pipe.forward({tok}, pos, &logits);
        ++pos;
        out.tokens.push_back(tok);
    }
    out.describe = pipe.describe();
    return out;
}

template <typename F>
void with_env(const char* name, const char* value, F&& fn) {
    setenv(name, value, 1);
    fn();
    unsetenv(name);
}

bool finite(const std::vector<float>& x) {
    if (x.empty()) return false;
    for (float v : x) if (!std::isfinite(v)) return false;
    return true;
}

int ndiff_tokens(const std::vector<int>& a, const std::vector<int>& b) {
    if (a.size() != b.size()) return (int)std::max(a.size(), b.size());
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

int ndiff_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return (int)std::max(a.size(), b.size());
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
    return n;
}

double max_abs(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) d = std::max(d, (double)std::fabs(a[i] - b[i]));
    return d;
}

double max_abs_value(const std::vector<float>& a) {
    double d = 0.0;
    for (float v : a) d = std::max(d, (double)std::fabs(v));
    return d;
}

// Same path, different rounding: the prefill logits must agree within a small fraction of their scale.
void compare_rounding(const char* what, const RunOut& ref, const RunOut& got) {
    const double diff = max_abs(ref.prefill_logits, got.prefill_logits);
    const double scale = std::max(1.0, max_abs_value(ref.prefill_logits));
    const int tok_nd = ndiff_tokens(ref.tokens, got.tokens);
    std::printf("  %-34s prefill logits max|d| = %.3e (scale %.3e, %.1e relative), greedy token ndiff = %d of %zu\n",
                what, diff, scale, diff / scale, tok_nd, ref.tokens.size());
    CHECK(finite(got.prefill_logits), "%s: prefill logits finite", what);
    CHECK(diff <= 0.05 * scale, "%s: prefill logits differ by %.3e (scale %.3e)", what, diff, scale);
}

// Same arithmetic, different transport or ordering: must be bit-identical.
void compare_exact(const char* what, const RunOut& ref, const RunOut& got) {
    const int bits = ndiff_bits(ref.prefill_logits, got.prefill_logits);
    const int tok_nd = ndiff_tokens(ref.tokens, got.tokens);
    std::printf("  %-34s prefill logits bit ndiff = %d of %zu, greedy token ndiff = %d\n", what, bits,
                ref.prefill_logits.size(), tok_nd);
    CHECK(bits == 0 && tok_nd == 0, "%s: not bit-identical (%d logit words, %d tokens)", what, bits, tok_nd);
}

bool reports(const RunOut& r, const char* text) { return r.describe.find(text) != std::string::npos; }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <kernel_dir> <fixture_dir> [prompt_rows >= 64]\n", argv[0]);
        return 2;
    }
    const std::string kernel_dir = argv[1], dir = argv[2];
    // 300 rows: chunkwise KDA in four 64-row chunks with a tail of 44, every other path in its wide form.
    const int rows = argc > 3 ? std::atoi(argv[3]) : 300;
    const std::vector<int> one = {0};
    try {
        if (rows < 64) throw std::runtime_error("prompt_rows must be at least 64 (the chunkwise KDA threshold)");
        std::printf("[glm5_next prefill gpu] baseline, %d rows\n", rows);
        const RunOut base = run(dir, kernel_dir, one, 1, rows, 0);
        const RunOut again = run(dir, kernel_dir, one, 1, rows, 0);
        std::printf("  %s\n", base.describe.c_str());
        CHECK(finite(base.prefill_logits), "baseline prefill logits finite");
        // Fail-closed on a stale kernel pack: the comparisons below are only meaningful with the new paths live.
        CHECK(reports(base, "kda=chunkwise"), "chunkwise KDA is live (rebuild the kernel pack with kernels/build_all.sh)");
        CHECK(reports(base, "mhc=xmx"), "XMX mHC mix is live (rebuild the kernel pack with kernels/build_all.sh)");
        compare_exact("deterministic rerun", base, again);

        std::printf("[glm5_next prefill gpu] chunkwise KDA vs token-serial\n");
        RunOut kda_step;
        with_env("XE_GLM5_KDA_CHUNK", "0", [&] { kda_step = run(dir, kernel_dir, one, 1, rows, 0); });
        CHECK(reports(kda_step, "kda=serial"), "XE_GLM5_KDA_CHUNK=0 selects the token-serial recurrence");
        compare_rounding("XE_GLM5_KDA_CHUNK=0", base, kda_step);

        std::printf("[glm5_next prefill gpu] XMX mHC mix vs per-token mix\n");
        RunOut hc_scalar;
        with_env("XE_GLM5_HC_XMX", "0", [&] { hc_scalar = run(dir, kernel_dir, one, 1, rows, 0); });
        CHECK(reports(hc_scalar, "mhc=scalar"), "XE_GLM5_HC_XMX=0 selects the per-token mix");
        compare_rounding("XE_GLM5_HC_XMX=0", base, hc_scalar);

        std::printf("[glm5_next prefill gpu] one wide chunk vs chunks of one strip\n");
        // Rows above the strip width run each layer strip by strip and the whole prompt's experts in one grouped
        // pass; chunks of kStripRows rows take the single-strip flow with a grouped pass per chunk.
        const int wide = std::max(rows, kStripRows + 300);
        const RunOut one_chunk = run(dir, kernel_dir, one, 1, wide, 0);
        const RunOut strip_chunks = run(dir, kernel_dir, one, 1, wide, kStripRows);
        CHECK(finite(one_chunk.prefill_logits), "wide-chunk prefill logits finite");
        compare_rounding("chunk 2048 vs one chunk", one_chunk, strip_chunks);

        // The last row right behind a strip boundary is where the rows that reach back across it end up: its
        // KDA convolution history (positions), its mHC tables and the residual rows the collapse reads.
        for (const int n : {1, 3}) {
            const RunOut whole = run(dir, kernel_dir, one, 1, kStripRows + n, 0);
            const RunOut split = run(dir, kernel_dir, one, 1, kStripRows + n, kStripRows);
            char label[64];
            std::snprintf(label, sizeof(label), "%d rows: one chunk vs 2048+%d", kStripRows + n, n);
            compare_rounding(label, whole, split);
        }

        const auto visible = L0Runtime::probe_devices();
        if (visible.size() >= 2) {
            std::printf("[glm5_next prefill gpu] pp=2: P2P hand-off vs pinned host relay\n");
            const std::vector<int> two = {0, 1};
            const RunOut p2p = run(dir, kernel_dir, two, 2, wide, 0);
            RunOut relay;
            with_env("XE_PP_NO_P2P", "1", [&] { relay = run(dir, kernel_dir, two, 2, wide, 0); });
            std::printf("  %s\n  %s\n", p2p.describe.c_str(), relay.describe.c_str());
            CHECK(reports(relay, "stage hand-off: pinned host"), "XE_PP_NO_P2P=1 keeps the pinned host relay");
            CHECK(reports(p2p, "stage hand-off: P2P"),
                  "both cards can reach each other and the consumer stage has an inbox (otherwise the relay is used)");
            compare_exact("P2P vs pinned relay", relay, p2p);
            // The hand-off must not change the result of the single-card pipeline either.
            compare_rounding("pp=2 vs pp=1", one_chunk, p2p);
        } else {
            std::printf("  pp=2 checks skipped: only %zu visible GPU(s)\n", visible.size());
        }

        std::printf("test_glm53_prefill_gpu: %d passed, %d failed\n", g_pass, g_fail);
        return g_fail ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
}
