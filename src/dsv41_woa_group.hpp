// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Grouped EXL3 wo_a prefill planner for DeepSeek-V4.1 (pure host policy, no Level Zero).
//
// wo_a maps the o_groups head blocks of o [rows, n_heads * head_dim] to o_lora output columns per group:
// wa[row, g * N + n] = sum_k o[row, g * K + k] * W_g[n, k]. At prefill row counts (17..512) the per-slice path
// copies every group's input and output slice and launches one linear per group. The grouped path treats the G
// groups as G resident slab experts and routes each (row, group) pair 1:1:
//   pair p = group * rows + row   (group-major, so one group's rows are contiguous for the INT8/strip kernels)
//   actq Rows[p] = row * G + group  (reads o viewed as [rows * G, K] flat rows without any slice copy)
//   PairSlot[p] = group             (the group's slab slot holds its suh/svh/w_pack)
//   output temp [P, N] -> wa [rows, G * N] via one slice scatter per group
// Blocks stay within the pair budget and the same <= 12 MiB Strip byte cap as the routed-MoE planner.

#include "dsv41_moe_prefill_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace xe2 {

struct Dsv41WoaTile {
    int group = 0;
    int p0 = 0;     // first pair in group-major pair order (= group * rows + row0)
    int rows = 0;
    Dsv41MoeFam fam = Dsv41MoeFam::I8;
};

struct Dsv41WoaBlock {
    int t0 = 0, t1 = 0;   // tiles [t0, t1)
    int p0 = 0, np = 0;   // pairs [p0, p0 + np)
    int n_items = 0;      // Strip items (groups) in the block; 0 for I8 blocks
};

struct Dsv41WoaPlan {
    int rows = 0, G = 0, N = 0, K = 0, P = 0;
    Dsv41MoeFam fam = Dsv41MoeFam::I8;
    std::vector<Dsv41WoaTile> tiles;
    std::vector<Dsv41WoaBlock> blocks;
    int max_np = 0, max_items = 0;
};

// Plans the grouped INT8 or INT8-strip path for one wo_a call. Returns false when the row count is outside the
// per-tile prefill range or picks another kernel family (Dec / FP16 prefill / FP16 strips), so the caller keeps the
// per-slice path (fail closed, never silently changes arithmetic family).
inline bool dsv41_woa_group_plan(int rows, int G, int N, int K, int bits2, const Dsv41Exl3PathCfg& cfg,
                                 const Dsv41MoeLimits& lim, Dsv41WoaPlan& plan) {
    plan.tiles.clear();
    plan.blocks.clear();
    plan.max_np = 0;
    plan.max_items = 0;
    plan.rows = plan.G = plan.N = plan.K = plan.P = 0;
    if (rows < 1 || G < 1 || N < 1 || K < 1 || rows > kDsv41MoeRowTile) return false;
    if (lim.max_pairs < rows) return false;
    const Dsv41Exl3Path path = dsv41_exl3_path(cfg, rows, N, K, bits2, false);
    Dsv41MoeFam fam = Dsv41MoeFam::I8;
    if (path == Dsv41Exl3Path::PreI8) fam = Dsv41MoeFam::I8;
    else if (path == Dsv41Exl3Path::StripI8) fam = Dsv41MoeFam::Strip;
    else return false;
    if (exl3_i8_bits2_index(bits2) < 0 || N % 128 != 0 || K % 128 != 0) return false;
    if (fam == Dsv41MoeFam::Strip && lim.max_strip_items < 1) return false;
    plan.rows = rows;
    plan.G = G;
    plan.N = N;
    plan.K = K;
    plan.P = rows * G;
    plan.fam = fam;
    const size_t item_bytes = (size_t)N * (size_t)K;
    int t0 = 0;
    while (t0 < G) {
        Dsv41WoaBlock b;
        b.t0 = (int)plan.tiles.size();
        b.p0 = t0 * rows;
        for (int g = t0; g < G; ++g) {
            const int items_after = b.n_items + (fam == Dsv41MoeFam::Strip ? 1 : 0);
            const bool strip_ok = fam != Dsv41MoeFam::Strip ||
                                  (b.n_items < lim.max_strip_items &&
                                   (items_after <= 1 || (size_t)items_after * item_bytes <= kDsv41MoeStripMaxBytes));
            if ((int)plan.tiles.size() > b.t0 &&
                (b.np + rows > lim.max_pairs || !strip_ok))
                break;
            if (!strip_ok) break;
            plan.tiles.push_back({g, g * rows, rows, fam});
            b.np += rows;
            if (fam == Dsv41MoeFam::Strip) ++b.n_items;
        }
        if ((int)plan.tiles.size() == b.t0) return false;
        b.t1 = (int)plan.tiles.size();
        plan.blocks.push_back(b);
        plan.max_np = std::max(plan.max_np, b.np);
        plan.max_items = std::max(plan.max_items, b.n_items);
        t0 = b.t1 > b.t0 ? plan.tiles[(size_t)(b.t1 - 1)].group + 1 : G;
    }
    return !plan.tiles.empty();
}

// Actq gather tables (global, before per-block offsets):
//   rows_map[p] = row * G + group   (flat row of o viewed as [rows * G, K])
//   pair_slot[p] = group
inline void dsv41_woa_actq_tables(const Dsv41WoaPlan& p, std::vector<int32_t>& rows_map,
                                  std::vector<int32_t>& pair_slot) {
    rows_map.resize((size_t)p.P);
    pair_slot.resize((size_t)p.P);
    for (int g = 0; g < p.G; ++g) {
        for (int r = 0; r < p.rows; ++r) {
            const size_t idx = (size_t)(g * p.rows + r);
            rows_map[idx] = r * p.G + g;
            pair_slot[idx] = g;
        }
    }
}

// Device tables for one block, appended to `out` (offsets into out, int32 elements):
//   i8t  : 3 ints per I8 work-group row tile  {slot, first block-local row, rows}
//   sitem: 1 int per Strip item               {slot}
//   srt  : 4 ints per Strip work-group row tile {item, slot, first block-local row, rows}
struct Dsv41WoaBlockTables {
    int i8t = 0, n_i8t = 0;
    int sitem = 0, n_sitem = 0;
    int srt = 0, n_srt = 0;
};

inline Dsv41WoaBlockTables dsv41_woa_block_tables(const Dsv41WoaPlan& p, int bi, std::vector<int32_t>& out) {
    const Dsv41WoaBlock& blk = p.blocks[(size_t)bi];
    Dsv41WoaBlockTables tb;
    tb.i8t = (int)out.size();
    if (p.fam == Dsv41MoeFam::I8) {
        for (int ti = blk.t0; ti < blk.t1; ++ti) {
            const Dsv41WoaTile& t = p.tiles[(size_t)ti];
            const int local0 = t.p0 - blk.p0;
            for (int r = 0; r < t.rows; r += kDsv41MoeI8RowTile) {
                out.insert(out.end(), {t.group, local0 + r, std::min(kDsv41MoeI8RowTile, t.rows - r)});
                ++tb.n_i8t;
            }
        }
    } else {
        tb.sitem = (int)out.size();
        tb.srt = (int)out.size();   // fixed below after sitem entries
        std::vector<int32_t> srt;
        int item = -1;
        for (int ti = blk.t0; ti < blk.t1; ++ti) {
            const Dsv41WoaTile& t = p.tiles[(size_t)ti];
            if (t.fam != Dsv41MoeFam::Strip) continue;
            ++item;
            out.push_back(t.group);
            ++tb.n_sitem;
            const int local0 = t.p0 - blk.p0;
            for (int r = 0; r < t.rows; r += kDsv41MoeStripRowTile) {
                srt.insert(srt.end(), {item, t.group, local0 + r, std::min(kDsv41MoeStripRowTile, t.rows - r)});
                ++tb.n_srt;
            }
        }
        tb.srt = (int)out.size();
        out.insert(out.end(), srt.begin(), srt.end());
    }
    return tb;
}

// Conservative device table bytes for one wo_a call at rows <= kDsv41MoeRowTile.
inline size_t dsv41_woa_table_capacity(int G) noexcept {
    const size_t pairs = (size_t)G * (size_t)kDsv41MoeRowTile;
    const size_t actq = pairs * 2 * sizeof(int32_t);
    const size_t tiles = (size_t)G * (kDsv41MoeRowTile / kDsv41MoeI8RowTile) * 3 * sizeof(int32_t) +
                         (size_t)G * (kDsv41MoeRowTile / kDsv41MoeStripRowTile) * 4 * sizeof(int32_t) +
                         (size_t)G * sizeof(int32_t);
    return dsv41_moe_align256(actq + tiles + 512);
}

}  // namespace xe2
