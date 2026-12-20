// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the Gemma-4 routed-expert cache policy (src/gemma4_model.hpp):
//   - LFU victim selection protects the slots of the current step and picks the lowest decayed frequency,
//     older stamp, lower slot (never plain LRU: a prefill miss must not evict a hot decode resident).
//   - Frequency decay halving, saturation and multi-weight updates.
//   - Prefill cold ordering is LFU-then-LRU.
//   - Split-K partial scratch sizing only allocates the deepest reachable position bucket.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_gemma4_moe_cache_cpu.cpp -o /tmp/t_g4_moe && /tmp/t_g4_moe
#include "gemma4_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    } else {
        ++g_pass;
    }
}

static void test_victim_lfu() {
    std::vector<uint64_t> stamp = {10, 20, 5, 3};
    std::vector<int32_t> expert_of = {7, 4, 6, 9};
    std::vector<uint16_t> freq(16, 0);
    freq[7] = 9;  // hot, old stamp
    freq[4] = 2;  // cold, newest stamp
    freq[6] = 2;  // cold, older than slot 1
    freq[9] = 6;
    // No slot protected at tick 100: lowest freq (2), older stamp picks slot 2 (not plain LRU slot 3 with freq 6).
    check(gemma4_moe_lfu_victim(stamp, expert_of, freq, 4, 100) == 2, "LFU picks lowest frequency then oldest stamp");
    // Protecting the current step's slots (stamp >= protect tick) must skip them.
    stamp[2] = 100;
    check(gemma4_moe_lfu_victim(stamp, expert_of, freq, 4, 100) == 1, "protected current-step slot is not a victim");
    // Every slot touched in the current step -> no victim (caller fails closed).
    stamp.assign({100, 101, 100, 102});
    check(gemma4_moe_lfu_victim(stamp, expert_of, freq, 4, 100) == -1, "all-protected cache returns no victim");
    // Free slot (expert -1, frequency 0) is the coldest.
    stamp.assign({1, 1, 1, 1});
    expert_of = {1, 2, -1, 3};
    freq[1] = freq[2] = freq[3] = 5;
    check(gemma4_moe_lfu_victim(stamp, expert_of, freq, 4, 100) == 2, "unmapped slot is chosen first");
    // Equal frequency and equal stamp tie-break deterministically on slot index.
    stamp.assign({7, 7});
    expert_of = {1, 2};
    freq[1] = freq[2] = 3;
    check(gemma4_moe_lfu_victim(stamp, expert_of, freq, 2, 100) == 0, "equal frequency/stamp picks lower slot");
    check(gemma4_moe_lfu_colder(0, 1, stamp, expert_of, freq), "colder() matches victim tie-break");
    check(!gemma4_moe_lfu_colder(1, 0, stamp, expert_of, freq), "colder() is irreflexive across ties");
}

static void test_frequency_decay() {
    std::vector<uint16_t> f(4, 0);
    uint32_t ops = 0;
    for (int i = 0; i < 5; ++i) gemma4_moe_lfu_add(f, ops, 1, 1, 8);
    check(f[1] == 5 && ops == 5, "five hits counted");
    gemma4_moe_lfu_add(f, ops, 2, 3, 8);  // ops 8 -> decay: 5->2, 3->1
    check(f[1] == 2 && f[2] == 1 && ops == 0, "decay halves every entry at the interval");
    gemma4_moe_lfu_add(f, ops, 1, 70000, 0);
    check(f[1] == kGemma4MoeLfuCap, "frequency saturates at the cap");
    std::vector<uint16_t> empty;
    uint32_t eops = 0;
    gemma4_moe_lfu_add(empty, eops, 0, 1, 8);  // out-of-range expert is ignored (fail-safe)
    check(eops == 0, "out-of-range expert does not touch counters");
}

static void test_prefill_cold_order() {
    std::vector<uint64_t> stamp = {1, 50, 2};
    std::vector<int32_t> expert_of = {1, 2, 3};
    std::vector<uint16_t> freq(4, 0);
    freq[1] = 8;  // hottest, oldest stamp
    freq[2] = 1;
    freq[3] = 1;
    std::vector<int> order = {0, 1, 2};
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return gemma4_moe_lfu_colder(a, b, stamp, expert_of, freq);
    });
    check(order == (std::vector<int>{2, 1, 0}), "prefill order evicts coldest first, then oldest stamp");
}

static void test_split_scratch_sizing() {
    check(gemma4_decode_alloc_splits(1024) == 16, "1K context needs at most 16 splits");
    check(gemma4_decode_alloc_splits(32768) == 32, "32K context needs 32 full-attention splits, not 128");
    check(gemma4_decode_alloc_splits(65536) == 64, "64K context needs 64 splits");
    check(gemma4_decode_alloc_splits(131072) == 128, "128K context needs 128 splits");
    check(gemma4_decode_alloc_splits(0) == 16, "zero max_seq keeps the sliding floor");
    // The allocated split count is never smaller than the shape used by any reachable bucket.
    for (int seq : {128, 2048, 8192, 32768, 65536, 131072, 1048576}) {
        const int alloc = gemma4_decode_alloc_splits(seq);
        const auto shape = gemma4_decode_split_shape(seq - 1);
        check(alloc >= shape.ns_full && alloc >= shape.ns_sliding, "alloc covers the deepest reachable bucket");
    }
}

int main() {
    test_victim_lfu();
    test_frequency_decay();
    test_prefill_cold_order();
    test_split_scratch_sizing();
    std::printf("test_gemma4_moe_cache_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
