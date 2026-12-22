// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Attention temperature scaling for QSA sparse attention (Approach #2).
//
// Multiplies the QSA attention scale factor (1/sqrt(head_dim)) by a user-supplied
// factor in [0.1, 10.0]. Values < 1.0 flatten the softmax distribution to reduce
// repetition loops; values > 1.0 sharpen it.
//
// Opt-in: default factor is 1.0 (no change). Values < 0.1 or > 10.0 are rejected
// fail-closed. Env var: XE_ATTN_TEMP_SCALE. CLI: --attn-temp-scale <float>.
//
// Usage:
//   auto cfg = AttnTempScale::parse(cli_value, env_value);
//   float scale = cfg.scaled_attention_scale(head_dim);
//   // pass `scale` to the QSA kernel launch instead of 1/sqrt(head_dim)

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace xe2 {

class AttnTempScale {
public:
    static constexpr float kMin = 0.1f;
    static constexpr float kMax = 10.0f;
    static constexpr float kDefault = 1.0f;

    float factor_ = kDefault;

    AttnTempScale() = default;

    explicit AttnTempScale(float factor) : factor_(factor) {
        validate(factor_);
    }

    // Parse from CLI value (may be nullptr) and env value (may be nullptr).
    // CLI takes precedence over env. Returns default if both are null/empty.
    // Throws std::runtime_error on invalid input (fail-closed).
    static AttnTempScale parse(const char* cli_value, const char* env_value = nullptr) {
        const char* raw = cli_value;
        if (!raw || !*raw) {
            raw = env_value;
        }
        if (!raw || !*raw) {
            return AttnTempScale{}; // default: 1.0
        }
        float factor = parse_float_strict(raw);
        validate(factor);
        return AttnTempScale{factor};
    }

    // Parse from a string_view (for testing).
    static AttnTempScale parse(std::string_view value) {
        if (value.empty()) {
            return AttnTempScale{};
        }
        float factor = parse_float_strict(value.data());
        validate(factor);
        return AttnTempScale{factor};
    }

    // Compute the scaled attention scale factor for a given head dimension.
    // Returns (1/sqrt(head_dim)) * factor_.
    static float scaled_attention_scale(int head_dim, float factor) {
        if (head_dim <= 0) {
            throw std::invalid_argument("AttnTempScale: head_dim must be positive");
        }
        validate(factor);
        return (1.0f / std::sqrt(static_cast<float>(head_dim))) * factor;
    }

    float scaled_attention_scale(int head_dim) const {
        return scaled_attention_scale(head_dim, factor_);
    }

    float factor() const noexcept { return factor_; }
    bool enabled() const noexcept { return factor_ > kDefault; }

    // Validate a factor: must be finite, in [kMin, kMax].
    static void validate(float factor) {
        if (!std::isfinite(factor)) {
            throw std::runtime_error(
                "Fail-closed: --attn-temp-scale / XE_ATTN_TEMP_SCALE must be finite (got " +
                std::to_string(factor) + ")");
        }
        if (factor < kMin || factor > kMax) {
            throw std::runtime_error(
                "Fail-closed: --attn-temp-scale / XE_ATTN_TEMP_SCALE must be in [1.0, 10.0] (got " +
                std::to_string(factor) + ")");
        }
    }

private:
    // Strict float parse: rejects trailing garbage, NaN, inf, empty strings.
    static float parse_float_strict(const char* s) {
        if (!s || !*s) {
            throw std::runtime_error("Fail-closed: --attn-temp-scale / XE_ATTN_TEMP_SCALE is empty");
        }
        char* end = nullptr;
        errno = 0;
        float val = std::strtof(s, &end);
        if (end == s) {
            throw std::runtime_error(
                std::string("Fail-closed: --attn-temp-scale / XE_ATTN_TEMP_SCALE is not a number: '") + s + "'");
        }
        if (*end != '\0') {
            throw std::runtime_error(
                std::string("Fail-closed: --attn-temp-scale / XE_ATTN_TEMP_SCALE has trailing garbage: '") + s + "'");
        }
        if (errno == ERANGE) {
            throw std::runtime_error(
                std::string("Fail-closed: --attn-temp-scale / XE_ATTN_TEMP_SCALE is out of range: '") + s + "'");
        }
        return val;
    }
};

// Convenience: read from environment only (for code paths that don't have CLI args).
inline AttnTempScale attn_temp_scale_from_env() {
    const char* env = std::getenv("XE_ATTN_TEMP_SCALE");
    return AttnTempScale::parse(nullptr, env);
}

} // namespace xe2