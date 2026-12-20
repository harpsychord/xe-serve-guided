// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if __has_include(<level_zero/ze_api.h>)
#include "l0_runtime.hpp"

namespace {

int g_group_size_calls = 0;
int g_set_arg_calls = 0;
int g_launch_calls = 0;

struct RecordedArg {
    ze_kernel_handle_t k;
    uint32_t idx;
    size_t size;
    uint64_t val;
};
std::vector<RecordedArg> g_args;

}  // namespace

extern "C" {

ze_result_t zeKernelSetGroupSize(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) {
    ++g_group_size_calls;
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeKernelSetArgumentValue(ze_kernel_handle_t hKernel, uint32_t argIndex, size_t argSize, const void* pArgValue) {
    ++g_set_arg_calls;
    uint64_t bits = 0;
    if (pArgValue && argSize <= sizeof(bits)) std::memcpy(&bits, pArgValue, argSize);
    g_args.push_back({hKernel, argIndex, argSize, bits});
    return ZE_RESULT_SUCCESS;
}

ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t*,
                                            ze_event_handle_t, uint32_t, ze_event_handle_t*) {
    ++g_launch_calls;
    return ZE_RESULT_SUCCESS;
}

}  // extern "C"

namespace xe2 {
L0Runtime::L0Runtime(int, ze_context_handle_t) {}
void L0Runtime::validate_kernel_dispatch(ze_kernel_handle_t) const {}
void L0Runtime::sync_queue() { synced_seq_ = submit_seq_; }
L0Runtime::~L0Runtime() {}
}  // namespace xe2

int main() {
    using namespace xe2;
    L0Runtime rt;
    rt.arg_cache_enabled_ = true;

    auto k1 = reinterpret_cast<ze_kernel_handle_t>(0x1001);
    auto k2 = reinterpret_cast<ze_kernel_handle_t>(0x1002);
    void* pA = reinterpret_cast<void*>(0xAAAA0000ULL);
    void* pB = reinterpret_cast<void*>(0xBBBB0000ULL);
    void* pC = reinterpret_cast<void*>(0xCCCC0000ULL);
    int N = 4096, K = 2048;
    float scale = 0.125f;

    // 1. Cold launch: all 6 args + group size set.
    rt.launch(k1, 64, 1, 1, 16, 1, 1, pA, pB, pC, N, K, scale);
    if (g_group_size_calls != 1 || g_set_arg_calls != 6 || g_launch_calls != 1) {
        std::fprintf(stderr, "FAIL cold launch: gs=%d arg=%d launch=%d\n", g_group_size_calls, g_set_arg_calls, g_launch_calls);
        return 1;
    }

    // 2. Identical repeat launch: 0 group-size calls, 0 set-arg calls!
    rt.launch(k1, 64, 1, 1, 16, 1, 1, pA, pB, pC, N, K, scale);
    if (g_group_size_calls != 1 || g_set_arg_calls != 6 || g_launch_calls != 2 || rt.arg_cache_hits_ != 6) {
        std::fprintf(stderr, "FAIL identical repeat: gs=%d arg=%d hits=%llu\n",
                     g_group_size_calls, g_set_arg_calls, (unsigned long long)rt.arg_cache_hits_);
        return 1;
    }

    // 3. Mutate 1 pointer + 1 scalar: only those 2 args re-bound!
    void* pB2 = reinterpret_cast<void*>(0xBBBB1000ULL);
    float scale2 = 0.25f;
    rt.launch(k1, 64, 1, 1, 16, 1, 1, pA, pB2, pC, N, K, scale2);
    if (g_set_arg_calls != 8 || rt.arg_cache_hits_ != 10) {
        std::fprintf(stderr, "FAIL partial mutate: arg=%d hits=%llu\n",
                     g_set_arg_calls, (unsigned long long)rt.arg_cache_hits_);
        return 1;
    }

    // 4. Separate kernel handle k2 has independent cache.
    rt.launch(k2, 32, 1, 1, 16, 1, 1, pA, pB2, pC, N, K, scale2);
    if (g_group_size_calls != 2 || g_set_arg_calls != 14) {
        std::fprintf(stderr, "FAIL independent kernel: gs=%d arg=%d\n", g_group_size_calls, g_set_arg_calls);
        return 1;
    }

    // 5. Realistic 10-step simulation (100 kernels x 12 args, 2 varying args/step):
    // measure exact call reduction vs arg_cache_enabled_ = false.
    const int kSteps = 10, kKernels = 100;
    auto run_sim = [&](bool cache_on) -> int {
        L0Runtime sim;
        sim.arg_cache_enabled_ = cache_on;
        g_set_arg_calls = 0;
        for (int step = 0; step < kSteps; ++step) {
            for (int ki = 0; ki < kKernels; ++ki) {
                auto kh = reinterpret_cast<ze_kernel_handle_t>(static_cast<uintptr_t>(0x2000 + ki));
                void* w = reinterpret_cast<void*>(static_cast<uintptr_t>(0x100000 + ki * 4096));
                void* x = reinterpret_cast<void*>(static_cast<uintptr_t>(0x200000 + (step & 1) * 64));
                sim.launch(kh, 64, 1, 1, 16, 1, 1, w, x, pC, N, K, 128, 32, 16, 1, 0, scale, step);
            }
        }
        return g_set_arg_calls;
    };
    const int calls_off = run_sim(false);
    const int calls_on = run_sim(true);
    const double reduction_pct = 100.0 * (double)(calls_off - calls_on) / (double)calls_off;
    if (calls_off != kSteps * kKernels * 12 || calls_on >= calls_off / 3) {
        std::fprintf(stderr, "FAIL sim reduction: off=%d on=%d\n", calls_off, calls_on);
        return 1;
    }

    std::printf("[PASS] test_l0_arg_cache_cpu: zeKernelSetArgumentValue %d -> %d (-%.1f%%, %.2fx fewer driver calls)\n",
                calls_off, calls_on, reduction_pct, (double)calls_off / (double)calls_on);
    return 0;
}
#else
int main() {
    std::printf("[SKIP] test_l0_arg_cache_cpu: level_zero/ze_api.h not present\n");
    return 0;
}
#endif
