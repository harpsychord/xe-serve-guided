// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/glm5_cold_read_pool.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace xe2;

static int g_pass = 0;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        std::exit(1);
    }
    ++g_pass;
}

int main() {
    // Every index runs exactly once, across many batches, on the same fixed set of threads.
    {
        ColdReadPool pool(4);
        std::set<std::thread::id> ids;
        std::mutex mu;
        for (int batch = 0; batch < 200; ++batch) {
            const size_t n = 1 + (size_t)(batch % 9);
            std::vector<std::atomic<int>> hits(n);
            for (auto& h : hits) h = 0;
            pool.run(n, [&](size_t i) {
                hits[i].fetch_add(1);
                std::lock_guard<std::mutex> g(mu);
                ids.insert(std::this_thread::get_id());
            });
            bool once = true;
            for (auto& h : hits) once = once && h.load() == 1;
            check(once, "each task index runs exactly once per batch");
        }
        check(ids.size() <= 4, "workers are reused: no thread is spawned per batch");
    }
    // An empty batch returns immediately.
    {
        ColdReadPool pool(2);
        pool.run(0, [](size_t) { std::abort(); });
        check(true, "empty batch is a no-op");
    }
    // First error is rethrown, unstarted tasks are skipped, and the pool stays usable.
    {
        ColdReadPool pool(1);  // one worker makes "unstarted tasks are skipped" deterministic
        std::atomic<int> ran{0};
        bool threw = false;
        try {
            pool.run(8, [&](size_t i) {
                ++ran;
                if (i == 2) throw std::runtime_error("boom");
            });
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()) == "boom";
        }
        check(threw, "task error is rethrown to the caller");
        check(ran.load() == 3, "tasks after the failing one are skipped");
        std::atomic<int> after{0};
        pool.run(5, [&](size_t) { ++after; });
        check(after.load() == 5, "pool runs a new batch after an error");
    }
    std::printf("test_glm5_cold_read_pool_cpu: %d passed, 0 failed\n", g_pass);
    return 0;
}
