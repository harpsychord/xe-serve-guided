// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for DeepSeek-V4.1 YOCO prefill truncation (--yoco-prefill-keep / --yoco-prefill-mode): no GPU.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_dsv41_yoco_prefill_cpu.cpp src/deepseek_v41_model.cpp
//       src/deepseek_v41_engram.cpp src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread
//
// The engine takes every row decision from four functions, and this test drives exactly those:
//   ds_yoco_resolve / ds_yoco_check   flags and environment, fail closed
//   ds_yoco_bind                      "auto" -> the model's sliding window
//   ds_yoco_boundary                  first decoder layer
//   ds_yoco_layer_from                first prompt position each layer runs
//   ds_yoco_stage_rows                rows of one prefill call on one pipeline stage
//
// What a row needs (src/deepseek_v41_model.cpp, attention()): a layer's output at position p reads its own input at
// p, the layer's own sliding-window keys of positions p - window + 1 .. p, and caches written at or before the last
// kv-source layer. The test models only that: a value is "right" when every input it read is right and present.
//   T1 boundary on the released layout and on layouts with no decoder
//   T2 option resolution and fail-closed checks
//   T3 rows per layer, exact and compact, short prompts
//   T4 exact mode: window ring, last-row logits and DSpark taps are right, and one row less per layer is wrong;
//      compact mode: the first decoder layer is right, deeper layers are not
//   T5 every chunk size and stage split: each layer runs its rows once and in order, a kv-source layer projects
//      every prompt row once, stage hand-offs agree, the ring holds what a continuing chunk reads, DSpark seed rows
//      cover the last window
//   T6 decoder work in layer-rows at 4K / 16K / 32K
#include "deepseek_v41_model.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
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

// A small layout with the same structure: 2 window layers, 3 compressed layers, 4 decoder layers.
static DeepseekV41Config small(int window = 8) {
    DeepseekV41Config c;
    c.n_layers = 9;
    c.window = window;
    c.compress_ratios = {0, 0, 2, 2, 2, 1, 1, 1, 1};
    c.kv_src = {2, 5};
    c.idx_src = {2, 5, 7};
    c.cand_src = 5;
    c.engram_layers = {1};
    c.dspark_target_layers = {7, 8};
    return c;
}

static DsYocoOptions opt(int keep, DsYocoMode mode) {
    DsYocoOptions o;
    o.keep = keep;
    o.mode = mode;
    return o;
}

// ---------------------------------------------------------------------------------------------------------------
// T4 model. right[l][p]: the input of layer l at position p is the one a full prefill computes. A layer that starts
// at position f sees no key before f, so its output at p is right when its inputs at max(0, p - window + 1) .. p
// are right and all at or after f (or the true window starts at 0).
// ---------------------------------------------------------------------------------------------------------------
struct Rightness {
    std::vector<std::vector<char>> in;    // [layer][pos] input of the layer
    std::vector<char> out_last;           // output of the last layer
};

static Rightness model_rightness(const DeepseekV41Config& c, const std::vector<int>& from, int L) {
    Rightness r;
    r.in.assign((size_t)c.n_layers, std::vector<char>((size_t)L, 0));
    std::vector<char> cur((size_t)L, 1);   // embeddings
    for (int l = 0; l < c.n_layers; ++l) {
        const int f = from.empty() ? 0 : from[(size_t)l];
        for (int p = 0; p < L; ++p) r.in[(size_t)l][(size_t)p] = cur[(size_t)p] && p >= f;
        std::vector<char> out((size_t)L, 0);
        int bad_before = -1;   // newest position <= p whose key is wrong
        for (int p = 0; p < L; ++p) {
            if (!r.in[(size_t)l][(size_t)p]) bad_before = p;
            const int lo = std::max(0, p - c.window + 1);
            // rows before f are absent: wrong unless the window never reaches them
            const bool window_right = bad_before < lo && (f == 0 || lo >= f);
            out[(size_t)p] = p >= f && window_right;
        }
        cur = out;
    }
    r.out_last = cur;
    return r;
}

// Everything a decode step or the DSpark drafter reads after the prefill.
static bool decode_state_right(const DeepseekV41Config& c, const std::vector<int>& from, int L, std::string* why = nullptr) {
    const Rightness r = model_rightness(c, from, L);
    const int w0 = std::max(0, L - c.window);
    for (int l = 0; l < c.n_layers; ++l)
        for (int p = w0; p < L; ++p)
            if (!r.in[(size_t)l][(size_t)p]) {
                if (why) *why = "window key of layer " + std::to_string(l) + " at " + std::to_string(p);
                return false;
            }
    if (!r.out_last[(size_t)(L - 1)]) {
        if (why) *why = "last-row output";
        return false;
    }
    return true;   // DSpark taps are the inputs of the target layers over the same window
}

static void t1_boundary() {
    std::printf("T1 boundary\n");
    const DeepseekV41Config c = released();
    const int b = ds_yoco_boundary(c);
    CHECK(b == 20, "released layout: first decoder layer %d, want 20", b);
    // DeepInfer names the same layer differently: the first layer with compress ratio 1.
    int first_r1 = -1;
    for (int l = 0; l < c.n_layers && first_r1 < 0; ++l) if (c.compress_ratios[(size_t)l] == 1) first_r1 = l;
    CHECK(b == first_r1, "boundary %d must be the first ratio-1 layer %d", b, first_r1);
    CHECK(ds_yoco_boundary(small()) == 5, "small layout: boundary %d, want 5", ds_yoco_boundary(small()));

    DeepseekV41Config e = released();
    e.engram_layers = {1, 20};
    CHECK(ds_yoco_boundary(e) == 40, "an Engram layer at the boundary leaves no decoder layer");
    CHECK(ds_yoco_layer_from(e, 32768, opt(140, DsYocoMode::Exact)).empty(), "no decoder layer: no row is skipped");
    e.engram_layers = {1, 31};
    CHECK(ds_yoco_boundary(e) == 40, "an Engram layer after the boundary leaves no decoder layer");

    DeepseekV41Config w = released();   // window-only model: every layer is a decoder layer
    w.kv_src.clear();
    w.engram_layers.clear();
    CHECK(ds_yoco_boundary(w) == 0, "no kv-source layer: boundary 0");
    w.engram_layers = {0};
    CHECK(ds_yoco_boundary(w) == 40, "window-only model with an Engram layer: no decoder layer");
}

static void t2_options() {
    std::printf("T2 options\n");
    const DeepseekV41Config c = released();
    DsYocoOptions o = ds_yoco_resolve("", nullptr, "", nullptr);
    CHECK(o.keep == kDsYocoKeepDefault && o.mode == DsYocoMode::Exact && !o.auto_keep, "default: keep %d, exact", o.keep);
    CHECK(kDsYocoKeepDefault == 0, "nothing set: every layer runs every prompt token (keep %d)", kDsYocoKeepDefault);
    CHECK(!throws([&] { ds_yoco_check(c, o); }), "the default must pass the window check");
    o = ds_yoco_resolve("", "256", "", "compact");
    CHECK(o.keep == 256 && o.mode == DsYocoMode::Compact, "environment: keep %d", o.keep);
    o = ds_yoco_resolve("0", "256", "exact", "compact");
    CHECK(o.keep == 0 && o.mode == DsYocoMode::Exact, "a flag wins over its variable");
    o = ds_yoco_resolve("140", nullptr, "", nullptr);
    CHECK(o.keep == 140 && !o.auto_keep, "flag: keep %d", o.keep);
    o = ds_yoco_resolve("", "0", "", "");
    CHECK(o.keep == 0, "XE_DSV41_YOCO_KEEP=0 turns truncation off");
    o = ds_yoco_resolve("", "", "", "");
    CHECK(o.keep == kDsYocoKeepDefault, "an empty variable is unset");
    for (const char* bad : {"abc", "12x", "-1", " 140", "1e3", "99999999999", "Auto", "auto "}) {
        CHECK(throws([&] { ds_yoco_resolve("", bad, "", nullptr); }), "XE_DSV41_YOCO_KEEP='%s' must fail closed", bad);
        CHECK(throws([&] { ds_yoco_resolve(bad, nullptr, "", nullptr); }), "--yoco-prefill-keep '%s' must fail closed", bad);
    }
    CHECK(throws([&] { ds_yoco_resolve("", nullptr, "mask", nullptr); }), "an unknown mode must fail closed");
    CHECK(throws([&] { ds_yoco_resolve("", nullptr, "", "Compact"); }), "modes are lower case");

    // "auto": the one-word opt-in. It stays unset until ds_yoco_bind() reads the model's sliding window, and the
    // default (nothing set) stays 0.
    for (int from_env = 0; from_env < 2; ++from_env) {
        o = from_env ? ds_yoco_resolve("", "auto", "", nullptr) : ds_yoco_resolve("auto", "0", "", nullptr);
        CHECK(o.auto_keep && o.mode == DsYocoMode::Exact, "auto (%s): exact mode, keep unset", from_env ? "variable" : "flag");
        CHECK(throws([&] { ds_yoco_check(c, o); }), "an unbound auto must fail closed");
        CHECK(throws([&] { ds_yoco_layer_from(c, 4096, o); }), "a row plan from an unbound auto must fail closed");
        const DsYocoOptions b = ds_yoco_bind(c, o);
        CHECK(b.keep == c.window && !b.auto_keep && b.mode == DsYocoMode::Exact, "auto binds to the sliding window (%d)", b.keep);
        CHECK(ds_yoco_layer_from(c, 32768, b) == ds_yoco_layer_from(c, 32768, opt(c.window, DsYocoMode::Exact)),
              "auto runs the rows of exact keep = sliding_window");
        CHECK(ds_yoco_layer_from(c, c.window, b).empty(), "auto: a prompt no longer than the window runs every row");
    }
    o = ds_yoco_bind(c, ds_yoco_resolve("auto", nullptr, "compact", nullptr));
    CHECK(o.keep == c.window && o.mode == DsYocoMode::Compact, "auto keeps an explicit mode");
    o = ds_yoco_bind(c, ds_yoco_resolve("0", "auto", "", nullptr));
    CHECK(o.keep == 0 && !o.auto_keep, "--yoco-prefill-keep 0 wins over XE_DSV41_YOCO_KEEP=auto");
    CHECK(ds_yoco_bind(c, opt(256, DsYocoMode::Exact)).keep == 256, "bind leaves a number alone");
    CHECK(throws([&] { ds_yoco_bind(c, opt(64, DsYocoMode::Exact)); }), "bind checks keep against the window");
    {
        // No decoder layer (an Engram layer after the last kv-source layer): auto binds, and nothing is truncated.
        DeepseekV41Config w = released();
        w.engram_layers.push_back(39);
        CHECK(ds_yoco_layer_from(w, 32768, ds_yoco_bind(w, ds_yoco_resolve("auto", nullptr, "", nullptr))).empty(),
              "auto on a layout with no decoder layer runs every row");
    }

    CHECK(!throws([&] { ds_yoco_check(c, opt(0, DsYocoMode::Exact)); }), "keep 0 is valid");
    CHECK(!throws([&] { ds_yoco_check(c, opt(128, DsYocoMode::Compact)); }), "keep == sliding_window is valid");
    CHECK(throws([&] { ds_yoco_check(c, opt(127, DsYocoMode::Compact)); }), "keep below the window must fail closed");
    CHECK(throws([&] { ds_yoco_check(c, opt(1, DsYocoMode::Exact)); }), "keep 1 must fail closed");
    CHECK(throws([&] { ds_yoco_check(c, opt(-5, DsYocoMode::Exact)); }), "negative keep must fail closed");
    CHECK(throws([&] { ds_yoco_layer_from(c, 4096, opt(64, DsYocoMode::Exact)); }), "the plan checks its options");
}

static void t3_layer_from() {
    std::printf("T3 rows per layer\n");
    const DeepseekV41Config c = released();
    {
        // Stage hand-off skip: the next stage recomputes top-k at an index source and the candidate mask at or
        // before the candidate source.
        CHECK(ds_stage_recomputes_topk(c, 2) && ds_stage_recomputes_topk(c, 14) && ds_stage_recomputes_topk(c, 20) &&
              ds_stage_recomputes_topk(c, 24) && ds_stage_recomputes_topk(c, 36), "released: index sources recompute top-k");
        CHECK(!ds_stage_recomputes_topk(c, 1) && !ds_stage_recomputes_topk(c, 3) && !ds_stage_recomputes_topk(c, 21) &&
              !ds_stage_recomputes_topk(c, 40), "released: non-index starts keep the handed-on top-k");
        CHECK(ds_stage_recomputes_keep(c, 0) && ds_stage_recomputes_keep(c, 19) && ds_stage_recomputes_keep(c, 20),
              "released: a stage starting at or before the candidate source recomputes the mask");
        CHECK(!ds_stage_recomputes_keep(c, 21) && !ds_stage_recomputes_keep(c, 24), "released: later stages need the mask");
        CHECK(ds_stage_starts_kv_src(c, 2) && ds_stage_starts_kv_src(c, 20) && !ds_stage_starts_kv_src(c, 19) &&
              !ds_stage_starts_kv_src(c, 21), "released: a kv source starting a stage owns its compressed KV");
        CHECK(ds_stage_starts_owns_idx(c, 2) && ds_stage_starts_owns_idx(c, 20) && !ds_stage_starts_owns_idx(c, 24),
              "released: only a kv+index source starting a stage owns its index keys");
        const DeepseekV41Config s = small();
        CHECK(ds_stage_recomputes_keep(s, 5) && !ds_stage_recomputes_keep(s, 6), "small: candidate source boundary");
    }
    const int L = 32768;
    const auto ex = ds_yoco_layer_from(c, L, opt(140, DsYocoMode::Exact));
    const auto co = ds_yoco_layer_from(c, L, opt(140, DsYocoMode::Compact));
    CHECK((int)ex.size() == 40 && (int)co.size() == 40, "one entry per layer");
    bool enc0 = true, mono = true;
    for (int l = 0; l < 20; ++l) enc0 &= ex[(size_t)l] == 0 && co[(size_t)l] == 0;
    for (int l = 1; l < 40; ++l) mono &= ex[(size_t)l] >= ex[(size_t)l - 1] && co[(size_t)l] >= co[(size_t)l - 1];
    CHECK(enc0, "layers before the boundary run every row");
    CHECK(mono, "the first row never decreases with depth");
    CHECK(L - ex[20] == 140 + 19 * 127, "exact: layer 20 runs %d rows, want 2553", L - ex[20]);
    CHECK(L - ex[39] == 140, "exact: layer 39 runs %d rows, want 140", L - ex[39]);
    bool step = true, flat = true;
    for (int l = 21; l < 40; ++l) step &= ex[(size_t)l] - ex[(size_t)l - 1] == 127;
    for (int l = 20; l < 40; ++l) flat &= co[(size_t)l] == L - 140;
    CHECK(step, "exact: each decoder layer runs window - 1 rows fewer than the one before");
    CHECK(flat, "compact: every decoder layer runs the last keep rows");

    for (int n : {1, 100, 139, 140}) {
        CHECK(ds_yoco_layer_from(c, n, opt(140, DsYocoMode::Exact)).empty(), "exact, %d tokens: nothing to skip", n);
        CHECK(ds_yoco_layer_from(c, n, opt(140, DsYocoMode::Compact)).empty(), "compact, %d tokens: nothing to skip", n);
    }
    CHECK(ds_yoco_layer_from(c, L, opt(0, DsYocoMode::Exact)).empty(), "keep 0: every layer runs every row");
    // 141 tokens: only the last layer drops a row in exact mode, every decoder layer in compact mode.
    const auto e141 = ds_yoco_layer_from(c, 141, opt(140, DsYocoMode::Exact));
    const auto c141 = ds_yoco_layer_from(c, 141, opt(140, DsYocoMode::Compact));
    CHECK(!e141.empty() && e141[39] == 1 && e141[38] == 0, "exact, 141 tokens: layer 39 starts at %d", e141.empty() ? -1 : e141[39]);
    CHECK(!c141.empty() && c141[20] == 1 && c141[39] == 1 && c141[19] == 0, "compact, 141 tokens");
    // 2553 tokens is the longest prompt where exact mode keeps layer 20 whole.
    CHECK(ds_yoco_layer_from(c, 2553, opt(140, DsYocoMode::Exact))[20] == 0, "exact, 2553 tokens: layer 20 runs every row");
    CHECK(ds_yoco_layer_from(c, 2554, opt(140, DsYocoMode::Exact))[20] == 1, "exact, 2554 tokens: layer 20 drops one row");
}

static void t4_rightness() {
    std::printf("T4 what stays right\n");
    for (const DeepseekV41Config& c : {small(8), small(5), released()}) {
        const int b = ds_yoco_boundary(c), D = c.n_layers - b, win = c.window;
        const bool big = c.n_layers == 40;
        const std::vector<int> keeps = big ? std::vector<int>{128, 140} : std::vector<int>{win, win + 3, 2 * win};
        const std::vector<int> lens = big ? std::vector<int>{141, 2000, 2553, 2554, 6000}
                                          : std::vector<int>{win + 1, 3 * win, D * win + 7, 20 * win + 1};
        for (int keep : keeps) {
            for (int L : lens) {
                std::string why;
                const auto none = ds_yoco_layer_from(c, L, opt(0, DsYocoMode::Exact));
                CHECK(decode_state_right(c, none, L, &why), "full prefill must be right (%s)", why.c_str());
                const auto ex = ds_yoco_layer_from(c, L, opt(keep, DsYocoMode::Exact));
                CHECK(decode_state_right(c, ex, L, &why), "exact keep %d, %d tokens: wrong %s", keep, L, why.c_str());
                // DSpark taps: inputs of the target layers over the last window.
                const Rightness r = model_rightness(c, ex, L);
                bool taps = true;
                for (int tl : c.dspark_target_layers)
                    for (int p = std::max(0, L - win); p < L; ++p) taps &= r.in[(size_t)tl][(size_t)p] != 0;
                CHECK(taps, "exact keep %d, %d tokens: DSpark taps", keep, L);
                // Tight at the smallest keep: one row less on any decoder layer breaks something.
                if (keep == win && !ex.empty()) {
                    bool tight = true;
                    for (int l = b; l < c.n_layers; ++l) {
                        if (ex[(size_t)l] == 0) continue;
                        std::vector<int> fewer = ex;
                        for (int k = l; k < c.n_layers; ++k) fewer[(size_t)k] = std::max(fewer[(size_t)k], ex[(size_t)l] + 1);
                        tight &= !decode_state_right(c, fewer, L);
                    }
                    CHECK(tight, "exact keep %d, %d tokens: every layer needs each of its rows", keep, L);
                }
                // Compact: the first decoder layer reads right inputs. With a second decoder layer and a prompt past
                // the kept rows, its window holds keys made from clipped windows.
                const auto co = ds_yoco_layer_from(c, L, opt(keep, DsYocoMode::Compact));
                if (co.empty()) continue;
                const Rightness rc = model_rightness(c, co, L);
                bool first_right = true;
                for (int p = std::max(0, L - win); p < L; ++p) first_right &= rc.in[(size_t)b][(size_t)p] != 0;
                CHECK(first_right, "compact keep %d, %d tokens: first decoder layer window", keep, L);
                if (D >= 2 && keep < 2 * win - 1 && L > keep) {
                    CHECK(!decode_state_right(c, co, L), "compact keep %d, %d tokens must differ from a full prefill", keep, L);
                    // right rows of layer b + 1: those whose whole window layer b ran
                    int n_right = 0;
                    for (int p = 0; p < L; ++p) n_right += rc.in[(size_t)b + 1][(size_t)p] != 0;
                    CHECK(n_right == keep - win + 1, "compact keep %d: layer %d has %d right rows, want %d", keep, b + 1,
                          n_right, keep - win + 1);
                }
            }
        }
    }
}

// One layer's sliding-window ring (attention(): ring_store): the newest `window` rows at slot position % window.
struct Ring {
    std::vector<int> pos;
    explicit Ring(int win) : pos((size_t)win, -1) {}
    void store(int first, int end) {
        const int win = (int)pos.size();
        for (int p = std::max(first, end - win); p < end; ++p) pos[(size_t)(p % win)] = p;
    }
};

static void walk(const DeepseekV41Config& c, const DsYocoOptions& o, int L, int chunk, const std::vector<int>& cuts,
                 const char* tag) {
    const int win = c.window, n = c.n_layers;
    const std::vector<int> from = ds_yoco_layer_from(c, L, o);
    auto from_of = [&](int l) { return from.empty() ? 0 : from[(size_t)l]; };
    std::vector<int> bounds{0};
    for (int x : cuts) bounds.push_back(x);
    bounds.push_back(n);
    std::vector<int> next_q((size_t)n), next_x((size_t)n, 0);   // next position each layer must run / project
    for (int l = 0; l < n; ++l) next_q[(size_t)l] = from_of(l);
    std::vector<Ring> ring((size_t)n, Ring(win));
    std::vector<char> seeded((size_t)L, 0);
    bool ok_order = true, ok_handoff = true, ok_ring = true, ok_fresh = true, ok_taps = true, ok_shrink = true;
    for (int a = 0; a < L; a += chunk) {
        const int S = std::min(chunk, L - a), end = a + S;
        int prev_out = 0;
        for (size_t k = 0; k + 1 < bounds.size(); ++k) {
            const int lb = bounds[k], le = bounds[k + 1];
            const DsYocoStageRows r = ds_yoco_stage_rows(c, from, lb, le, a, S);
            // the engine checks io.row0 against rows.in: both sides must derive the same row
            if (k > 0) ok_handoff &= r.in == prev_out;
            else ok_handoff &= r.in == std::clamp(ds_yoco_stage_from(c, from, 0) - a, 0, S);
            prev_out = r.out;
            int cur = r.in;
            for (int l = lb; l < le; ++l) {
                const DsYocoStageRows::Layer& y = r.layers[(size_t)(l - lb)];
                ok_shrink &= y.q >= cur && y.x >= cur && y.x <= y.q;
                // only a kv-source layer runs rows that are not queries
                if (!c.is_kv_src(l)) ok_order &= y.x == y.q;
                // rows [x, S) are projected, [q, S) queried, each prompt position once and in order
                if (c.is_kv_src(l) && y.x < S) { ok_order &= a + y.x == next_x[(size_t)l]; next_x[(size_t)l] = end; }
                if (y.q < S) {
                    const int q_pos = a + y.q;
                    ok_order &= q_pos == next_q[(size_t)l];
                    next_q[(size_t)l] = end;
                    // fresh exactly in the chunk where the layer first runs
                    ok_fresh &= y.fresh == (q_pos == from_of(l));
                    // a continuing layer reads keys of positions [q_pos - win + 1, q_pos) from its ring
                    if (!y.fresh)
                        for (int p = std::max(from_of(l), q_pos - win + 1); p < q_pos; ++p) ok_ring &= ring[(size_t)l].pos[(size_t)(p % win)] == p;
                    ring[(size_t)l].store(q_pos, end);
                }
                cur = y.q;
            }
            ok_shrink &= r.out >= cur;
            if (le == n) {
                // DSpark target taps: rows [S - tap_rows, S) of every target layer's input; the pipeline seeds the
                // drafter with them when the chunk reaches into the last window
                if (r.tap_rows > 0)
                    for (int tl : c.dspark_target_layers) ok_taps &= from_of(tl) <= end - r.tap_rows;
                ok_taps &= r.tap_rows == std::min(S - std::clamp(from_of(n - 1) - a, 0, S), win);
                if (end > L - win) {
                    ok_taps &= r.tap_rows > 0;
                    for (int p = end - r.tap_rows; p < end; ++p) seeded[(size_t)p] = 1;
                }
            }
        }
    }
    bool done = true, kv_all = true, ring_final = true, seed_all = true;
    for (int l = 0; l < n; ++l) {
        done &= next_q[(size_t)l] == L;
        if (c.is_kv_src(l)) kv_all &= next_x[(size_t)l] == L;
        for (int p = std::max(from_of(l), L - win); p < L; ++p) ring_final &= ring[(size_t)l].pos[(size_t)(p % win)] == p;
        // with keep >= window every layer holds the whole last window
        if (o.keep >= win || o.keep == 0) ring_final &= from_of(l) <= std::max(0, L - win);
    }
    for (int p = std::max(0, L - win); p < L; ++p) seed_all &= seeded[(size_t)p] != 0;
    CHECK(ok_order && done, "%s: every layer runs rows [from, L) once and in order", tag);
    CHECK(kv_all, "%s: a kv-source layer projects every prompt row", tag);
    CHECK(ok_handoff, "%s: a stage reads the rows the stage before it hands on", tag);
    CHECK(ok_shrink, "%s: rows only leave the stream, never come back", tag);
    CHECK(ok_fresh, "%s: a layer starts its window in the chunk of its first row", tag);
    CHECK(ok_ring && ring_final, "%s: the window ring holds the keys a later call reads", tag);
    CHECK(ok_taps && seed_all, "%s: DSpark taps cover the last window", tag);
}

static void t5_chunks_and_stages() {
    std::printf("T5 chunks and stages\n");
    const DeepseekV41Config c = released();
    const std::vector<std::vector<int>> splits = {{}, {18}, {20}, {21}, {24}, {13, 27}, {10, 20, 30}, {20, 21, 22}};
    struct Shape { int L, chunk; };
    const std::vector<Shape> shapes = {{4096, 4096}, {32768, 8192}, {32768, 32768}, {16384, 2048}, {5000, 100},
                                       {141, 141}, {140, 140}, {2554, 1277}, {8242, 8192}, {8193, 8192}, {300, 1}};
    int n = 0;
    for (DsYocoMode mode : {DsYocoMode::Exact, DsYocoMode::Compact})
        for (int keep : {0, 128, 140})
            for (const Shape& sh : shapes)
                for (const auto& cuts : splits) {
                    char tag[160];
                    std::snprintf(tag, sizeof(tag), "%s keep %d, %d tokens in chunks of %d, %zu stage(s)",
                                  mode == DsYocoMode::Exact ? "exact" : "compact", keep, sh.L, sh.chunk, cuts.size() + 1);
                    walk(c, opt(keep, mode), sh.L, sh.chunk, cuts, tag);
                    ++n;
                }
    const DeepseekV41Config s = small(8);
    for (DsYocoMode mode : {DsYocoMode::Exact, DsYocoMode::Compact})
        for (int keep : {8, 11, 24})
            for (int L : {9, 23, 64, 201})
                for (int chunk : {1, 5, 16, 64, 201})
                    for (const auto& cuts : std::vector<std::vector<int>>{{}, {5}, {6}, {3, 7}, {1, 2, 3, 4, 5, 6, 7, 8}}) {
                        walk(s, opt(keep, mode), L, chunk, cuts, "small layout");
                        ++n;
                    }
    std::printf("  %d walks\n", n);

    // Rows on a 2-stage split of a 32768-token prompt, exact mode: the stage after the boundary reads only the tail.
    const auto from = ds_yoco_layer_from(c, 32768, opt(140, DsYocoMode::Exact));
    const DsYocoStageRows s1 = ds_yoco_stage_rows(c, from, 21, 40, 0, 32768);
    CHECK(32768 - s1.in == 140 + 18 * 127, "stage of layers 21-39 reads %d rows, want 2426", 32768 - s1.in);
    const DsYocoStageRows s0 = ds_yoco_stage_rows(c, from, 0, 21, 0, 32768);
    CHECK(s0.in == 0 && s0.out == s1.in, "stage of layers 0-20 hands on exactly those rows");
    CHECK(s0.layers[20].x == 0 && 32768 - s0.layers[20].q == 2553, "layer 20 projects 32768 rows and queries 2553");
    // A stage that starts at the boundary layer reads every row: that layer still projects them.
    CHECK(ds_yoco_stage_rows(c, from, 20, 40, 0, 32768).in == 0, "a stage that starts at layer 20 reads every row");
    // Chunked: a stage after the boundary reads nothing from the chunks before its rows.
    const DsYocoStageRows early = ds_yoco_stage_rows(c, from, 21, 40, 8192, 8192);
    bool none = early.in == 8192 && early.tap_rows == 0;
    for (const auto& y : early.layers) none &= y.x == 8192 && y.q == 8192;
    CHECK(none, "chunk 8192..16383 of 32768: the stage of layers 21-39 runs no row");
    // A plan that puts a later layer before an earlier one cannot be run.
    std::vector<int> bad = from;
    bad[30] = bad[29] - 1;
    CHECK(throws([&] { ds_yoco_stage_rows(c, bad, 0, 40, 0, 32768); }), "a plan that decreases must fail closed");
    CHECK(throws([&] { ds_yoco_stage_rows(c, std::vector<int>(39, 0), 0, 40, 0, 16); }), "a plan of the wrong size must fail closed");
}

static void t6_work() {
    std::printf("T6 decoder work (layer-rows; a full prefill runs 20 * L)\n");
    const DeepseekV41Config c = released();
    for (int L : {4096, 16384, 32768}) {
        long rows[2] = {0, 0};
        for (int m = 0; m < 2; ++m) {
            const auto from = ds_yoco_layer_from(c, L, opt(140, m == 0 ? DsYocoMode::Exact : DsYocoMode::Compact));
            for (int l = 20; l < 40; ++l) rows[m] += L - from[(size_t)l];
        }
        CHECK(rows[0] == 20L * 140 + 127L * 190, "exact, %d tokens: %ld decoder layer-rows, want 26930", L, rows[0]);
        CHECK(rows[1] == 20L * 140, "compact, %d tokens: %ld decoder layer-rows, want 2800", L, rows[1]);
        const double full = 40.0 * L;
        std::printf("  %6d tokens: all layer-rows full %.0f, exact %.0f (%.2fx fewer), compact %.0f (%.2fx fewer)\n", L, full,
                    20.0 * L + rows[0], full / (20.0 * L + rows[0]), 20.0 * L + rows[1], full / (20.0 * L + rows[1]));
    }
}

int main() {
    t1_boundary();
    t2_options();
    t3_layer_from();
    t4_rightness();
    t5_chunks_and_stages();
    t6_work();
    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
