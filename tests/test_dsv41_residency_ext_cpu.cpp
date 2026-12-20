// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for the DeepSeek-V4.1 decode residency helpers (src/dsv41_residency_ext.hpp). Header-only, no GPU.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_dsv41_residency_ext_cpu.cpp -lpthread
//
//   T1 XE_DSV41_DEC_STRIPE_KB parsing and the decode cold-read stripe (one read per I/O thread, 256 KiB steps)
//   T2 striped cold-read assembly is bit-exact: every (offset, size, stripe, bounce mode) reassembles the expert bytes
//      a single read returns, through MoePreadPool with several threads (O_DIRECT when the file system allows it)
//   T3 XE_DSPARK_PIN_VRAM pool sizing: pinned pools fully resident when they fit, else the unpinned packing
//   T4 prefill-loan rehydration planner: hottest RAM experts into free VRAM slots, exclusive tiers, pins, limits
//   T5 XE_DSPARK_PIN_VRAM / XE_DSV41_LOAN_REHYDRATE switches fail closed
#include "dsv41_residency_ext.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) ++g_pass; else { ++g_fail; std::printf("  FAIL %s:%d %s :: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

template <class F>
static bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

struct Demand { uint64_t slot_bytes = 0; int total_experts = 0; };

// The proportional packer's contract, enough for the pinning wrapper: whole slots, never above the capacity.
static std::vector<int> pack_ref(const std::vector<Demand>& pools, uint64_t cap) {
    std::vector<int> s(pools.size(), 0);
    uint64_t used = 0;
    bool grew = true;
    while (grew) {
        grew = false;
        for (size_t i = 0; i < pools.size(); ++i) {
            if (s[i] < pools[i].total_experts && used + pools[i].slot_bytes <= cap) {
                ++s[i];
                used += pools[i].slot_bytes;
                grew = true;
            }
        }
    }
    return s;
}

int main() {
    std::printf("T1 decode stripe\n");
    {
        CHECK(ds_parse_dec_stripe(nullptr) == 0 && ds_parse_dec_stripe("") == 0 && ds_parse_dec_stripe("auto") == 0, "auto");
        CHECK(ds_parse_dec_stripe("0") == MoeReadPolicy::default_stripe, "0 = the fixed 2 MiB stripe");
        CHECK(ds_parse_dec_stripe("1024") == (1u << 20) && ds_parse_dec_stripe("64") == (64u << 10), "N KiB");
        for (const char* bad : {"63", "65540", "1023", "-4", "1k", "x", " 64"})
            CHECK(throws([&] { ds_parse_dec_stripe(bad); }), "XE_DSV41_DEC_STRIPE_KB='%s' must fail closed", bad);
        const size_t expert = (size_t)(10.59 * 1048576.0);
        const size_t s1 = ds_decode_cold_stripe(expert, 12, 0);
        CHECK(s1 == (1u << 20), "one 10.6 MiB expert, 12 threads: 1 MiB stripe (%zu)", s1);
        CHECK((expert + s1 - 1) / s1 >= 3, "a single cold expert keeps >= 3 reads in flight");
        CHECK(ds_decode_cold_stripe(2 * expert, 12, 0) == (2u << 20), "two experts: 2 MiB");
        CHECK(ds_decode_cold_stripe(12 * expert, 12, 0) == (2u << 20), "a full chunk keeps the 2 MiB maximum");
        CHECK(ds_decode_cold_stripe(4096, 12, 0) == (512u << 10), "tiny: the 512 KiB minimum");
        CHECK(ds_decode_cold_stripe(expert, 4, 0) == (2u << 20), "4 threads: 2 MiB");
        CHECK(ds_decode_cold_stripe(expert, 12, 256u << 10) == (256u << 10), "a fixed stripe wins");
        bool aligned = true;
        for (size_t b = 1; b < (64u << 20); b = b * 3 + 4097)
            for (int t : {1, 3, 8, 12, 32}) aligned &= ds_decode_cold_stripe(b, t, 0) % kMoeIoAlign == 0;
        CHECK(aligned, "every stripe is O_DIRECT aligned");
    }

    std::printf("T2 striped cold-read assembly\n");
    {
        char path[] = "/tmp/xe_dsv41_stripe_XXXXXX";
        const int wfd = ::mkstemp(path);
        CHECK(wfd >= 0, "temp file");
        const size_t file_bytes = (24u << 20) + 12345;   // ends in a partial 4 KiB block
        std::vector<uint8_t> data(file_bytes);
        std::mt19937 rng(42u);
        for (auto& b : data) b = (uint8_t)rng();
        CHECK(::write(wfd, data.data(), data.size()) == (ssize_t)data.size(), "write");
        ::fsync(wfd);
        ::close(wfd);
        const int fd_buf = ::open(path, O_RDONLY);
        int fd_dir = ::open(path, O_RDONLY | O_DIRECT);
        const bool direct = fd_dir >= 0;
        if (!direct) fd_dir = ::open(path, O_RDONLY);   // tmpfs: same job layout on a buffered fd
        std::printf("  O_DIRECT %s\n", direct ? "on" : "unavailable (buffered fd, same job layout)");
        MoePreadPool pool(8);
        const size_t cap = 32u << 20;
        void* hp = nullptr;
        CHECK(posix_memalign(&hp, kMoeIoAlign, cap + 2 * kMoeIoAlign) == 0, "aligned host lane");
        uint8_t* host = (uint8_t*)hp;
        struct Case { uint64_t off; size_t bytes; };
        std::vector<Case> cases = {{0, 10u << 20}, {4096, (10u << 20) + 7}, {777, 11104829}, {4095, 1},
                                   {file_bytes - 9000, 9000}, {file_bytes - (3u << 20) - 5, (3u << 20) + 5},
                                   {123456789 % (16u << 20), 4u << 20}};
        for (int r = 0; r < 12; ++r) {
            const size_t bytes = 1 + rng() % (12u << 20);
            const uint64_t off = rng() % (file_bytes - bytes);
            cases.push_back({off, bytes});
        }
        bool exact = true;
        int n_jobs_max = 0;
        for (const Case& cs : cases) {
            for (size_t stripe : {(size_t)4096, (size_t)(256u << 10), (size_t)(1u << 20), MoeReadPolicy::default_stripe,
                                  ds_decode_cold_stripe(cs.bytes, 12, 0)}) {
                for (int zb = 0; zb < 2; ++zb) {
                    for (int use_dir = 0; use_dir < 2; ++use_dir) {
                        std::memset(host, 0xCD, cap + 2 * kMoeIoAlign);
                        const size_t host_aligned_off = kMoeIoAlign;
                        const size_t skew = use_dir ? (size_t)(cs.off & (kMoeIoAlign - 1)) : 0;
                        uint8_t* dst = host + host_aligned_off + skew;
                        std::vector<MoePreadPool::Job> jobs;
                        ds_stripe_extent_jobs(use_dir ? fd_dir : -1, fd_buf, cs.off, cs.bytes, stripe, zb != 0,
                                              host + host_aligned_off, dst, jobs);
                        n_jobs_max = std::max(n_jobs_max, (int)jobs.size());
                        pool.run(jobs);
                        exact &= std::memcmp(dst, data.data() + cs.off, cs.bytes) == 0;
                    }
                }
            }
        }
        CHECK(exact, "every striped read reassembles the expert bytes exactly");
        std::vector<MoePreadPool::Job> jobs;
        ds_stripe_extent_jobs(fd_dir, fd_buf, 4096, (size_t)(10.59 * 1048576.0), ds_decode_cold_stripe((size_t)(10.59 * 1048576.0), 12, 0),
                              true, host, host, jobs);
        CHECK(jobs.size() == 11, "one 10.6 MiB expert -> 11 reads (got %zu)", jobs.size());
        CHECK(throws([&] { std::vector<MoePreadPool::Job> j; ds_stripe_extent_jobs(fd_dir, fd_buf, 0, 100, 1000, true, host, host, j); }),
              "an unaligned stripe fails closed");
        std::free(hp);
        ::close(fd_dir);
        ::close(fd_buf);
        ::unlink(path);
    }

    std::printf("T3 XE_DSPARK_PIN_VRAM pool sizing\n");
    {
        // backbone pool: 2 x 256 experts of 10 MiB; DSpark pool: 3 x 128 = 384 experts of 10 MiB
        const uint64_t mib = 1ull << 20;
        const std::vector<Demand> pools = {{10 * mib, 43 * 256}, {10 * mib, 384}};
        bool fit = false;
        auto pack = [](const std::vector<Demand>& d, uint64_t b) { return pack_ref(d, b); };
        std::vector<int> s = ds_pack_expert_slots_pinned(pools, {false, true}, 20000 * mib, pack, &fit);
        CHECK(fit && s[1] == 384 && s[0] == (int)((20000 - 3840) / 10), "pinned pool fully resident, backbone gets the rest (%d, %d)", s[0], s[1]);
        uint64_t used = (uint64_t)s[0] * 10 * mib + (uint64_t)s[1] * 10 * mib;
        CHECK(used <= 20000 * mib, "never above the capacity");
        s = ds_pack_expert_slots_pinned(pools, {false, true}, 3000 * mib, pack, &fit);
        CHECK(!fit && s == pack_ref(pools, 3000 * mib), "pinned pool does not fit: the unpinned packing");
        s = ds_pack_expert_slots_pinned(pools, {false, true}, 3840 * mib, pack, &fit);
        CHECK(!fit, "pinned pool plus one backbone slot must fit");
        s = ds_pack_expert_slots_pinned(pools, {false, true}, 3850 * mib, pack, &fit);
        CHECK(fit && s[1] == 384 && s[0] == 1, "exact fit leaves the backbone one slot");
        s = ds_pack_expert_slots_pinned(pools, {false, false}, 20000 * mib, pack, &fit);
        CHECK(!fit && s == pack_ref(pools, 20000 * mib), "nothing pinned: unchanged");
        s = ds_pack_expert_slots_pinned(std::vector<Demand>{{10 * mib, 384}}, {true}, 4000 * mib, pack, &fit);
        CHECK(fit && s[0] == 384, "only a pinned pool");
        CHECK(throws([&] { ds_pack_expert_slots_pinned(pools, {true}, 1, pack); }), "size mismatch fails closed");
    }

    std::printf("T4 loan rehydration planner\n");
    {
        const int n_keys = 1000;
        MoeHostTier vram(n_keys, 64), host(n_keys, 200);
        // VRAM: 40 slots mapped (keys 0..39), 24 free (the loan's slots)
        for (int k = 0; k < 40; ++k) vram.assign(vram.take_free(), k);
        // host: keys 100..299 with frequencies; key 150 also hot
        for (int k = 100; k < 300; ++k) host.assign(host.take_free(), k);
        for (int k = 0; k < n_keys; ++k) vram.seed_freq(k, (uint16_t)(k % 37));
        vram.seed_freq(150, 900);
        vram.seed_freq(151, 800);
        const uint64_t epoch = 77;
        const std::vector<DsRehydrateItem> plan = ds_plan_loan_rehydrate(vram, host, epoch, 1000);
        CHECK(plan.size() == 24, "fills every free VRAM slot (%zu)", plan.size());
        CHECK(!plan.empty() && plan[0].key == 150 && plan[1].key == 151, "hottest first");
        bool desc = true, exclusive = true, mapped = true;
        for (size_t i = 0; i < plan.size(); ++i) {
            if (i > 0) desc &= vram.hit_freq(plan[i - 1].key) >= vram.hit_freq(plan[i].key);
            exclusive &= host.lookup(plan[i].key) < 0;
            mapped &= vram.lookup(plan[i].key) == plan[i].vs && plan[i].hs >= 0;
        }
        CHECK(desc, "frequency order");
        CHECK(exclusive && mapped, "VRAM and RAM stay exclusive; each key is mapped to its slot");
        CHECK(vram.free_count() == 0, "no free VRAM slot left");
        // the freed host slots are pinned for the epoch: a victim scan of the same epoch never returns them
        bool pinned_ok = true;
        for (int i = 0; i < 24; ++i) {
            const int v = host.take_victim_lfu(epoch, 4096, nullptr, &vram.freq_table(), 65535u);
            for (const auto& it : plan) pinned_ok &= v != it.hs;
            if (v >= 0) host.assign(v, 500 + i);
        }
        CHECK(pinned_ok, "rehydrated host slots stay pinned for the epoch");
        vram.check_invariants();
        host.check_invariants();
        // limits: max_n, min_freq, nothing free
        MoeHostTier v2(n_keys, 16), h2(n_keys, 16);
        for (int k = 0; k < 16; ++k) h2.assign(h2.take_free(), 200 + k);
        for (int k = 0; k < 16; ++k) v2.seed_freq(200 + k, (uint16_t)(k == 3 ? 0 : 5));
        CHECK(ds_plan_loan_rehydrate(v2, h2, 1, 4).size() == 4, "max_n caps the plan");
        CHECK(ds_plan_loan_rehydrate(v2, h2, 2, 100).size() == 11, "frequency-0 experts stay (11 of 12 left)");
        CHECK(ds_plan_loan_rehydrate(v2, h2, 3, 100).empty(), "only a frequency-0 expert left: empty plan");
        CHECK(ds_plan_loan_rehydrate(v2, h2, 4, 100, 0).size() == 1, "min_freq 0 takes it into the last free slot");
        CHECK(ds_plan_loan_rehydrate(v2, h2, 5, 100, 0).empty(), "nothing free: empty plan");
        v2.check_invariants();
        h2.check_invariants();
    }

    std::printf("T5 switches\n");
    {
        CHECK(!ds_parse_switch("XE_DSPARK_PIN_VRAM", nullptr, false) && ds_parse_switch("XE_DSV41_LOAN_REHYDRATE", nullptr, true), "defaults");
        CHECK(ds_parse_switch("XE_DSPARK_PIN_VRAM", "1", false) && !ds_parse_switch("XE_DSV41_LOAN_REHYDRATE", "0", true), "0 / 1");
        for (const char* bad : {"2", "yes", "true", " 1", "1 "})
            CHECK(throws([&] { ds_parse_switch("XE_DSPARK_PIN_VRAM", bad, false); }), "'%s' must fail closed", bad);
    }

    std::printf("T6 prefill cold-demotion guard\n");
    {
        // Cold victims (freq == 0) never evict mapped host RAM residents when full, but may populate
        // genuinely free (empty) host slots so the RAM tier warms up on the first prefill.
        CHECK(!dsv41_prefill_demote_allowed(0, false), "freq 0 cold prefill victim must not demote when host tier is full");
        CHECK(dsv41_prefill_demote_allowed(0, true), "freq 0 cold victim may fill a genuinely free host slot");
        CHECK(dsv41_prefill_demote_allowed(1, false) && dsv41_prefill_demote_allowed(65000, false),
              "warm decode residents may be demoted to free/cold host slots");
        MoeHostTier host(64, 64);
        CHECK(host.free_count() == 64 && host.take_free_unpinned(1) >= 0,
              "free host tier returns an unpinned empty slot");
        for (int k = 0; k < 64; ++k) {
            int s = host.take_free_unpinned(1);
            CHECK(s >= 0, "fill free host slot");
            host.assign(s, k);
        }
        CHECK(host.free_count() == 0 && host.take_free_unpinned(2) < 0,
              "full host tier returns -1 for take_free_unpinned (0 evictions)");
    }

    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
