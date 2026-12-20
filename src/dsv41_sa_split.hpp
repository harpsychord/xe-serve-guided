// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Split-KV plan of the DeepSeek-V4.1 sparse MQA attention (kernels/deepseek_v41_ops.cl), for calls of at most
// kDsv41SaSplitMaxRows rows: decode, verify, DSpark blocks.
//
// dsv41_sparse_attn runs one 256-lane work-group per (row, 16 heads) that walks the index list tile by tile. A 1-row
// call of 64 heads is 4 work-groups, 64 of the 2048 sub-groups a B70 runs at once. dsv41_sparse_attn_split gives every
// 128-index tile (a segment) its own work-groups and leaves one FP32 partial per (row, head, segment);
// dsv41_sparse_attn_split_s2 merges the partials of a head in segment order.
//
// The segment count depends on the index count only, and every segment is computed from its own row. A row therefore
// gets the same bits at any row count, so serial decode and a verify batch agree (ndiff = 0). Against
// dsv41_sparse_attn only the softmax merge differs, and a call of one segment is bit-identical to it.
// XE_DSV41_SA_SPLIT=0 runs dsv41_sparse_attn for every row count.

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace xe2 {

inline constexpr int kDsv41SaSegKeys = 128;        // indices per segment (SA_TK in the kernel source)
inline constexpr int kDsv41SaWgHeads = 16;         // heads per stage 1 work-group in the 128-GRF build (16 * SA_NG)
inline constexpr int kDsv41SaWgSubGroups = 16;     // 256 lanes of 16
inline constexpr int kDsv41SaSplitMaxRows = 16;    // DeepseekV41Model::kMaxVerify: rows above this are prefill

constexpr int dsv41_sa_segments(int n_keys) noexcept {
    return std::max(1, (n_keys + kDsv41SaSegKeys - 1) / kDsv41SaSegKeys);
}

struct Dsv41SaSplitPlan {
    int n_seg = 1;
    uint32_t s1_gx = 0, s1_gy = 0, s1_gz = 0;   // dsv41_sparse_attn_split grid, local (256, 1, 1)
    uint32_t s2_gx = 0, s2_gy = 0;              // dsv41_sparse_attn_split_s2 grid, local (128, 1, 1)
    size_t o_bytes = 0;                         // partials [rows, n_heads, n_seg, head_dim] fp32
    size_t ml_bytes = 0;                        // (max, sum) [rows, n_heads, n_seg, 2] fp32
    // Sub-groups stage 1 puts on the scan, against one segment's worth for dsv41_sparse_attn.
    constexpr uint64_t s1_sub_groups() const noexcept { return (uint64_t)s1_gx * s1_gy * s1_gz * kDsv41SaWgSubGroups; }
};

// n_keys = nw + nc, the length of a row's index list (window ids, then top-k ids; -1 marks an empty slot).
constexpr Dsv41SaSplitPlan dsv41_sa_split_plan(int rows, int n_heads, int head_dim, int n_keys) noexcept {
    Dsv41SaSplitPlan p;
    p.n_seg = dsv41_sa_segments(n_keys);
    p.s1_gx = (uint32_t)((n_heads + kDsv41SaWgHeads - 1) / kDsv41SaWgHeads);
    p.s1_gy = (uint32_t)rows;
    p.s1_gz = (uint32_t)p.n_seg;
    p.s2_gx = (uint32_t)n_heads;
    p.s2_gy = (uint32_t)rows;
    const size_t parts = (size_t)rows * (size_t)n_heads * (size_t)p.n_seg;
    p.o_bytes = parts * (size_t)head_dim * sizeof(float);
    p.ml_bytes = parts * 2 * sizeof(float);
    return p;
}

}  // namespace xe2
