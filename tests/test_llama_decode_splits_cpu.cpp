// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for the Llama/Qwen dense split-KV scratch sizing (src/llama_model.hpp):
//   - Bucket boundaries and split counts match the decode kernels' launch shapes.
//   - The allocated partial scratch only tracks the deepest bucket reachable up to max_seq, never less than
//     what any reachable position needs.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_llama_decode_splits_cpu.cpp -o /tmp/t_llama_splits && /tmp/t_llama_splits
#include "llama_model.hpp"

#include <cstdio>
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

int main() {
    check(llama_split_bucket_for_pos(0) == 0 && llama_split_bucket_for_pos(127) == 0, "bucket 0 boundary");
    check(llama_split_bucket_for_pos(128) == 1 && llama_split_bucket_for_pos(1023) == 1, "bucket 1 boundary");
    check(llama_split_bucket_for_pos(1024) == 2 && llama_split_bucket_for_pos(4095) == 2, "bucket 2 boundary");
    check(llama_split_bucket_for_pos(4096) == 3 && llama_split_bucket_for_pos(16383) == 3, "bucket 3 boundary");
    check(llama_split_bucket_for_pos(16384) == 4 && llama_split_bucket_for_pos(65535) == 4, "bucket 4 boundary");
    check(llama_split_bucket_for_pos(65536) == 5 && llama_split_bucket_for_pos(1048576) == 5, "bucket 5 boundary");

    const int expect[6] = {1, 16, 32, 64, 128, 128};
    for (int b = 0; b < 6; ++b) check(llama_num_splits_for_bucket(b) == expect[b], "split count per bucket");

    check(llama_decode_alloc_splits(128) == 1, "128-token context allocates 1 split");
    check(llama_decode_alloc_splits(1024) == 16, "1K context allocates 16 splits");
    check(llama_decode_alloc_splits(4096) == 32, "4K context allocates 32 splits");
    check(llama_decode_alloc_splits(16384) == 64, "16K context allocates 64 splits");
    check(llama_decode_alloc_splits(32768) == 128, "32K context allocates 128 splits");

    // Allocation covers every reachable bucket: never under-allocate for any position < max_seq.
    for (int seq : {128, 1024, 4096, 16384, 32768, 131072, 1048576}) {
        const int alloc = llama_decode_alloc_splits(seq);
        bool ok = alloc >= llama_num_splits_for_bucket(llama_split_bucket_for_pos(seq - 1));
        for (int p = 0; p < seq; p += 127) {
            ok = ok && alloc >= llama_num_splits_for_bucket(llama_split_bucket_for_pos(p));
        }
        check(ok, "allocated splits cover all reachable positions");
    }

    std::printf("test_llama_decode_splits_cpu: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
