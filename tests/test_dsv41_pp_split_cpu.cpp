// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU test for XE_DSV41_PP_SPLIT: the opt-in cut of a two-stage DeepSeek-V4.1 pipeline (ds_plan_pipeline with a
// forced split) and the YOCO row-plan dry run that guards it (ds_yoco_check_stages). No GPU.
//  P1  without a split the plan is the planner's own cut, unchanged
//  P2  a split puts layers [0, split) on stage 0 and [split, L) on stage 1, with --pp 2 and with --pp auto
//  P3  moving the cut moves the expert bytes each stage needs
//  P4  fail closed: split outside [1, L - 1], a pipeline that is not two stages, one device, unparsable values
//  P5  the dense-weight check still refuses a split a card cannot hold
//  P6  the YOCO dry run accepts every cut of the released layout and refuses a layout whose stages disagree on rows
// Shapes follow tests/test_dsv41_pp_plan.cpp (40 layers, 5.1 GiB of routed experts and 0.36 GiB dense per layer).
#include "deepseek_v41_model.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) ++g_pass; else { ++g_fail; std::printf("  FAIL %s:%d %s :: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

template <class F>
static bool throws(F&& f) {
    try { f(); } catch (const std::runtime_error&) { return true; }
    return false;
}

static constexpr uint64_t GiB = 1ull << 30;

static DsPipelinePlanInput model_in(std::vector<uint64_t> caps, double expert_gib = 5.1, double dense_gib = 0.36) {
    DsPipelinePlanInput in;
    for (int l = 0; l < 40; ++l) {
        in.layer_dense.push_back((uint64_t)(dense_gib * GiB));
        in.layer_bytes.push_back((uint64_t)((dense_gib + expert_gib) * GiB));
    }
    in.first_extra = (uint64_t)(1.3 * GiB);
    in.last_extra = (uint64_t)(1.3 * GiB);
    in.device_cap = std::move(caps);
    return in;
}

// DeepSeek-V4.1-Flash 1017 / 1214 (config.json text_config): the fields the row plan reads.
static DeepseekV41Config released() {
    DeepseekV41Config c;
    c.n_layers = 40;
    c.window = 128;
    c.compress_ratios.assign(40, 1);
    c.compress_ratios[0] = c.compress_ratios[1] = 0;
    for (int l = 2; l < 20; ++l) c.compress_ratios[(size_t)l] = 2;
    c.kv_src = {2, 8, 14, 20};
    c.idx_src = {2, 8, 14, 20, 24, 28, 32, 36};
    c.cand_src = 20;
    c.engram_layers = {1, 14};
    c.dspark_target_layers = {37, 38, 39};
    return c;
}

int main() {
    const uint64_t B70 = 30 * GiB;   // usable after the 2 GiB reserve
    {
        std::printf("[P1] no split: the planner's own cut\n");
        for (int pp : {0, 2}) {
            const DsPipelinePlan a = ds_plan_pipeline(model_in({B70, B70}), pp), b = ds_plan_pipeline(model_in({B70, B70}), pp, 0);
            CHECK(a.stages == b.stages && a.begin == b.begin && a.end == b.end && a.need == b.need, "--pp %d: split 0 changes nothing", pp);
        }
        const DsPipelinePlan one = ds_plan_pipeline(model_in({B70}), 1, 0);
        CHECK(one.stages == 1 && one.begin[0] == 0 && one.end[0] == 40, "one stage stays one stage");
    }
    {
        std::printf("[P2] a split sets the cut\n");
        for (int pp : {0, 2}) {
            for (int split : {1, 17, 18, 20, 39}) {
                const DsPipelinePlan p = ds_plan_pipeline(model_in({B70, B70}), pp, split);
                CHECK(p.stages == 2 && p.begin == std::vector<int>({0, split}) && p.end == std::vector<int>({split, 40}),
                      "--pp %d split %d: stage 0 = [0, %d), stage 1 = [%d, 40)", pp, split, split, split);
                CHECK(p.need.size() == 2 && p.cap.size() == 2 && p.resident.size() == 2, "--pp %d split %d: per-stage accounting", pp, split);
            }
        }
        const DsPipelinePlan many = ds_plan_pipeline(model_in({B70, B70, B70, B70}), 0, 17);
        CHECK(many.stages == 2 && many.end[0] == 17, "--pp auto with four devices: a split still means two stages");
        const DsPipelinePlan def = ds_plan_pipeline(model_in({B70, B70}), 2);
        std::printf("  planner cut on 2x B70: layer %d\n", def.end[0]);
    }
    {
        std::printf("[P3] the cut moves the bytes each stage needs\n");
        const DsPipelinePlan a = ds_plan_pipeline(model_in({B70, B70}), 2, 20), b = ds_plan_pipeline(model_in({B70, B70}), 2, 17);
        const uint64_t layer = (uint64_t)((0.36 + 5.1) * GiB);
        CHECK(a.need[0] - b.need[0] == 3 * layer, "stage 0 needs three layers less at 17 than at 20");
        CHECK(b.need[1] - a.need[1] == 3 * layer, "stage 1 needs three layers more");
        CHECK(a.need[0] + a.need[1] == b.need[0] + b.need[1], "the total is the same");
    }
    {
        std::printf("[P4] fail closed\n");
        for (int split : {-1, 40, 41, 1000})
            CHECK(throws([&] { ds_plan_pipeline(model_in({B70, B70}), 2, split); }), "split %d is outside [1, 39]", split);
        for (int pp : {1, 3})
            CHECK(throws([&] { ds_plan_pipeline(model_in({B70, B70, B70}), pp, 17); }), "--pp %d is not a two-stage pipeline", pp);
        CHECK(throws([] { ds_plan_pipeline(model_in({B70}), 0, 17); }), "one device cannot run two stages");
        // The variable: unset keeps the planner, digits in [1, L - 1] set the cut, anything else is refused.
        CHECK(dsv41_parse_env_int("XE_DSV41_PP_SPLIT", nullptr, 0, 1, 39) == 0, "unset: no split");
        CHECK(dsv41_parse_env_int("XE_DSV41_PP_SPLIT", "17", 0, 1, 39) == 17, "17");
        for (const char* bad : {"0", "40", "-3", "17.5", "auto", " 17"})
            CHECK(throws([&] { dsv41_parse_env_int("XE_DSV41_PP_SPLIT", bad, 0, 1, 39); }), "'%s' must fail closed", bad);
    }
    {
        std::printf("[P5] the dense-weight check still applies\n");
        // 20 layers of dense weights (7.2 GiB) plus the embedding do not fit a 4 GiB card.
        CHECK(throws([&] { ds_plan_pipeline(model_in({4 * GiB, B70}), 2, 20); }), "stage 0 too small for its dense weights");
        CHECK(!throws([&] { ds_plan_pipeline(model_in({4 * GiB, B70}), 2, 5); }), "five layers of dense weights fit");
    }
    {
        std::printf("[P6] YOCO row-plan dry run\n");
        const DeepseekV41Config c = released();
        int refused = 0;
        for (const DsYocoMode mode : {DsYocoMode::Exact, DsYocoMode::Compact}) {
            DsYocoOptions o;
            o.keep = 140;
            o.mode = mode;
            for (int split = 1; split < 40; ++split)
                if (throws([&] { ds_yoco_check_stages(c, o, {0, split}, {split, 40}, 32768); })) ++refused;
        }
        CHECK(refused == 0, "%d of 78 cuts of the released layout are refused under YOCO keep 140", refused);
        DsYocoOptions on;
        on.keep = 140;
        // Stages that overlap (stage 0 ends at 24, stage 1 starts at 22): they disagree on the first row handed over.
        CHECK(throws([&] { ds_yoco_check_stages(c, on, {0, 22}, {24, 40}, 32768); }), "stages that disagree on the hand-off row are refused");
        CHECK(throws([&] { ds_yoco_check_stages(c, on, {0, 20}, {20}, 32768); }), "a stage list with a missing end is refused");
        DsYocoOptions off;   // keep 0: every layer runs every row, nothing to check
        CHECK(!throws([&] { ds_yoco_check_stages(c, off, {0, 22}, {24, 40}, 32768); }), "no row plan, no row check");
    }
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
