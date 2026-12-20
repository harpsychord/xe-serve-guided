// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Castagnoli CRC32C (reflected polynomial 0x82F63B78), header-only.
// Fast path: x86-64 SSE4.2 crc32 instructions, selected at runtime with __builtin_cpu_supports("sse4.2").
// Fallback: portable slice-by-16 table-driven implementation (little-endian byte loads).
// Check value: crc32c("123456789") == 0xE3069283. `init` chains a running CRC across buffers.
// All tables are constexpr and immutable: no mutable globals or lazy-init races.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define XE_CRC32C_HAVE_SSE42 1
#else
#define XE_CRC32C_HAVE_SSE42 0
#endif

namespace xe2 {
namespace crc32c_detail {

constexpr std::array<uint32_t, 256> make_byte_table() {
    std::array<uint32_t, 256> tbl{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
        tbl[i] = c;
    }
    return tbl;
}

inline constexpr std::array<uint32_t, 256> kByteTable = make_byte_table();

constexpr std::array<std::array<uint32_t, 256>, 16> make_slice_tables() {
    std::array<std::array<uint32_t, 256>, 16> t{};
    t[0] = kByteTable;
    for (size_t k = 1; k < t.size(); ++k) {
        for (size_t i = 0; i < 256; ++i) {
            const uint32_t prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ kByteTable[prev & 0xFFu];
        }
    }
    return t;
}

inline constexpr std::array<std::array<uint32_t, 256>, 16> kSlices = make_slice_tables();

inline constexpr uint32_t load_u32le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

// Portable software path: slice-by-16 (16 bytes/iteration), then 8/4/tail bytes.
inline uint32_t crc32c_software(const uint8_t* data, size_t len, uint32_t init = 0) noexcept {
    uint32_t crc = ~init;
    const uint8_t* p = data;
    while (len >= 16) {
        crc ^= load_u32le(p);
        crc = kSlices[15][crc & 0xFFu] ^
              kSlices[14][(crc >> 8) & 0xFFu] ^
              kSlices[13][(crc >> 16) & 0xFFu] ^
              kSlices[12][(crc >> 24) & 0xFFu] ^
              kSlices[11][p[4]] ^ kSlices[10][p[5]] ^ kSlices[9][p[6]] ^ kSlices[8][p[7]] ^
              kSlices[7][p[8]] ^ kSlices[6][p[9]] ^ kSlices[5][p[10]] ^ kSlices[4][p[11]] ^
              kSlices[3][p[12]] ^ kSlices[2][p[13]] ^ kSlices[1][p[14]] ^ kSlices[0][p[15]];
        p += 16;
        len -= 16;
    }
    while (len >= 8) {
        crc ^= load_u32le(p);
        crc = kSlices[7][crc & 0xFFu] ^
              kSlices[6][(crc >> 8) & 0xFFu] ^
              kSlices[5][(crc >> 16) & 0xFFu] ^
              kSlices[4][(crc >> 24) & 0xFFu] ^
              kSlices[3][p[4]] ^ kSlices[2][p[5]] ^ kSlices[1][p[6]] ^ kSlices[0][p[7]];
        p += 8;
        len -= 8;
    }
    while (len >= 4) {
        crc ^= load_u32le(p);
        crc = kSlices[3][crc & 0xFFu] ^
              kSlices[2][(crc >> 8) & 0xFFu] ^
              kSlices[1][(crc >> 16) & 0xFFu] ^
              kSlices[0][(crc >> 24) & 0xFFu];
        p += 4;
        len -= 4;
    }
    while (len > 0) {
        crc = kByteTable[(crc ^ *p) & 0xFFu] ^ (crc >> 8);
        ++p;
        --len;
    }
    return ~crc;
}

#if XE_CRC32C_HAVE_SSE42
inline bool sse42_available() noexcept {
    return __builtin_cpu_supports("sse4.2");
}

__attribute__((target("sse4.2")))
inline uint32_t crc32c_sse42(const uint8_t* data, size_t len, uint32_t init = 0) noexcept {
    unsigned long long crc = ~init;
    const uint8_t* p = data;
    while (len >= 32) {
        unsigned long long w0, w1, w2, w3;
        std::memcpy(&w0, p + 0, sizeof(w0));
        std::memcpy(&w1, p + 8, sizeof(w1));
        std::memcpy(&w2, p + 16, sizeof(w2));
        std::memcpy(&w3, p + 24, sizeof(w3));
        crc = _mm_crc32_u64(crc, w0);
        crc = _mm_crc32_u64(crc, w1);
        crc = _mm_crc32_u64(crc, w2);
        crc = _mm_crc32_u64(crc, w3);
        p += 32;
        len -= 32;
    }
    while (len >= 8) {
        unsigned long long word;
        std::memcpy(&word, p, sizeof(word));
        crc = _mm_crc32_u64(crc, word);
        p += 8;
        len -= 8;
    }
    if (len >= 4) {
        uint32_t word;
        std::memcpy(&word, p, sizeof(word));
        crc = _mm_crc32_u32(static_cast<uint32_t>(crc), word);
        p += 4;
        len -= 4;
    }
    while (len > 0) {
        crc = _mm_crc32_u8(static_cast<uint32_t>(crc), *p++);
        --len;
    }
    return ~static_cast<uint32_t>(crc);
}
#else
inline bool sse42_available() noexcept { return false; }
#endif

} // namespace crc32c_detail

inline constexpr std::array<uint32_t, 256> kCrc32cTable = crc32c_detail::kByteTable;

inline uint32_t xe_crc32c(const uint8_t* data, size_t len, uint32_t init = 0) {
    if (len == 0) return init;
#if XE_CRC32C_HAVE_SSE42
    if (crc32c_detail::sse42_available()) {
        return crc32c_detail::crc32c_sse42(data, len, init);
    }
#endif
    return crc32c_detail::crc32c_software(data, len, init);
}

inline uint32_t xe_crc32c(std::span<const uint8_t> data, uint32_t init = 0) {
    return xe_crc32c(data.data(), data.size(), init);
}

} // namespace xe2

#undef XE_CRC32C_HAVE_SSE42
