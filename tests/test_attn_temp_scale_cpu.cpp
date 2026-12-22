// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Tests for --attn-temp-scale (Approach #2: attention temperature scaling).
//
// The feature: a CLI flag / env var that multiplies the QSA attention scale factor
// (currently 1/sqrt(256) = 0.0625) by a user-supplied factor >= 1.0, flattening the
// attention distribution to reduce repetition loops.
//
// Build & run (no GPU, no model):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_attn_temp_scale_cpu.cpp -o /tmp/t_at
//   /tmp/t_at

#include "../src/attn_temp_scale.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace xe2;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    } else {
        ++g_pass;
    }
}

template <class Fn>
static void expect_throw(Fn&& fn, const char* what) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (expected throw): %s\n", what);
        ++g_fail;
    } catch (const std::runtime_error&) {
        ++g_pass;
    }
}

int main() {
    // -------------------------------------------------------------------------
    // 1. Default: no flag, no env => factor is 1.0, enabled() is false.
    // -------------------------------------------------------------------------
    {
        auto cfg = AttnTempScale::parse(nullptr, nullptr);
        check(cfg.factor() == 1.0f, "default factor is 1.0");
        check(!cfg.enabled(), "default is not enabled");
    }

    // -------------------------------------------------------------------------
    // 2. Empty strings => default.
    // -------------------------------------------------------------------------
    {
        auto cfg = AttnTempScale::parse("", "");
        check(cfg.factor() == 1.0f, "empty strings give default 1.0");
    }

    // -------------------------------------------------------------------------
    // 3. Valid CLI value: "1.5" => factor 1.5.
    // -------------------------------------------------------------------------
    {
        auto cfg = AttnTempScale::parse("1.5", nullptr);
        check(cfg.factor() == 1.5f, "--attn-temp-scale 1.5 parses to 1.5");
        check(cfg.enabled(), "1.5 is enabled");
    }

    // -------------------------------------------------------------------------
    // 4. Valid env value: "2.0" => factor 2.0.
    // -------------------------------------------------------------------------
    {
        auto cfg = AttnTempScale::parse(nullptr, "2.0");
        check(cfg.factor() == 2.0f, "XE_ATTN_TEMP_SCALE=2.0 parses to 2.0");
        check(cfg.enabled(), "2.0 is enabled");
    }

    // -------------------------------------------------------------------------
    // 5. CLI overrides env: CLI "3.0" with env "2.0" => 3.0.
    // -------------------------------------------------------------------------
    {
        auto cfg = AttnTempScale::parse("3.0", "2.0");
        check(cfg.factor() == 3.0f, "CLI overrides env var");
    }

    // -------------------------------------------------------------------------
    // 6. Boundary: 1.0 is valid (explicit no-op).
    // -------------------------------------------------------------------------
    {
        auto cfg = AttnTempScale::parse("1.0", nullptr);
        check(cfg.factor() == 1.0f, "1.0 is accepted");
        check(!cfg.enabled(), "1.0 is not enabled (no-op)");
    }

    // -------------------------------------------------------------------------
    // 7. Boundary: 10.0 is valid (max).
    // -------------------------------------------------------------------------
    {
        auto cfg = AttnTempScale::parse("10.0", nullptr);
        check(cfg.factor() == 10.0f, "10.0 is accepted");
    }

    // -------------------------------------------------------------------------
    // 8. Fail-closed: 0.05 < 0.1 is rejected.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale::parse("0.05", nullptr); }, "0.05 is rejected");
    }

    // -------------------------------------------------------------------------
    // 9. Fail-closed: 0.0 is rejected.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale::parse("0.0", nullptr); }, "0.0 is rejected");
    }

    // -------------------------------------------------------------------------
    // 10. Fail-closed: 10.1 > 10.0 is rejected.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale::parse("10.1", nullptr); }, "10.1 is rejected");
    }

    // -------------------------------------------------------------------------
    // 11. Fail-closed: 100.0 is rejected.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale::parse("100.0", nullptr); }, "100.0 is rejected");
    }

    // -------------------------------------------------------------------------
    // 12. Fail-closed: non-numeric "abc" is rejected.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale::parse("abc", nullptr); }, "abc is rejected");
    }

    // -------------------------------------------------------------------------
    // 13. Fail-closed: trailing garbage "1.5x" is rejected.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale::parse("1.5x", nullptr); }, "1.5x is rejected");
    }

    // -------------------------------------------------------------------------
    // 14. Fail-closed: NaN is rejected.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale::parse("nan", nullptr); }, "nan is rejected");
    }

    // -------------------------------------------------------------------------
    // 15. Fail-closed: inf is rejected.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale::parse("inf", nullptr); }, "inf is rejected");
    }

    // -------------------------------------------------------------------------
    // 16. Fail-closed: negative value is rejected.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale::parse("-1.0", nullptr); }, "-1.0 is rejected");
    }

    // -------------------------------------------------------------------------
    // 17. Scaled attention scale: head_dim=256, factor=2.0 => 0.0625 * 2.0 = 0.125.
    // -------------------------------------------------------------------------
    {
        float s = AttnTempScale::scaled_attention_scale(256, 2.0f);
        float expected = (1.0f / std::sqrt(256.0f)) * 2.0f;
        check(s == expected, "scaled_attention_scale(256, 2.0) == 0.125");
    }

    // -------------------------------------------------------------------------
    // 18. Scaled attention scale: factor=1.0 => unchanged 1/sqrt(256).
    // -------------------------------------------------------------------------
    {
        float s = AttnTempScale::scaled_attention_scale(256, 1.0f);
        float expected = 1.0f / std::sqrt(256.0f);
        check(s == expected, "factor 1.0 gives unchanged scale");
    }

    // -------------------------------------------------------------------------
    // 19. Instance method matches static.
    // -------------------------------------------------------------------------
    {
        AttnTempScale cfg{3.0f};
        float s = cfg.scaled_attention_scale(256);
        float expected = AttnTempScale::scaled_attention_scale(256, 3.0f);
        check(s == expected, "instance method matches static");
    }

    // -------------------------------------------------------------------------
    // 20. Constructor validates: AttnTempScale(0.05f) throws.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale cfg{0.05f}; }, "constructor rejects 0.05");
    }

    // -------------------------------------------------------------------------
    // 21. Constructor validates: AttnTempScale(100.0f) throws.
    // -------------------------------------------------------------------------
    {
        expect_throw([&]() { AttnTempScale cfg{100.0f}; }, "constructor rejects 100.0");
    }

    // -------------------------------------------------------------------------
    // 22. Env var via getenv: set XE_ATTN_TEMP_SCALE, read it back.
    // -------------------------------------------------------------------------
    {
        setenv("XE_ATTN_TEMP_SCALE", "4.0", 1);
        auto cfg = attn_temp_scale_from_env();
        check(cfg.factor() == 4.0f, "attn_temp_scale_from_env reads XE_ATTN_TEMP_SCALE");
        unsetenv("XE_ATTN_TEMP_SCALE");
    }

    // -------------------------------------------------------------------------
    // 23. Env var unset => default.
    // -------------------------------------------------------------------------
    {
        unsetenv("XE_ATTN_TEMP_SCALE");
        auto cfg = attn_temp_scale_from_env();
        check(cfg.factor() == 1.0f, "unset env gives default 1.0");
    }

    // -------------------------------------------------------------------------
    // Summary
    // -------------------------------------------------------------------------
    if (g_fail > 0) {
        std::fprintf(stderr, "\n%d passed, %d FAILED.\n", g_pass, g_fail);
        return 1;
    }
    std::printf("All %d checks passed.\n", g_pass);
    return 0;
}