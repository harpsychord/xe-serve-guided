// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free checks for Qwen4 speculative commit-to-stop helpers (src/qwen4_spec_commit.hpp)
// and live-slot boundary alignment with Q4LiveSlotState (src/qwen4_prefix_cache.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_qwen4_spec_commit_cpu.cpp -o /tmp/test_q4_spec_commit && /tmp/test_q4_spec_commit
//
// Covers the pure helpers directly: no-stop, accepted==0, EOS at d==0 / mid / last / bonus / past accepted,
// stop_on_eos==false, defensive synthetic max_tokens, earliest stop wins, MTP accepted-tail alignment,
// XE_DFLASH_COMMIT_TO_STOP=0 mid-span invalidation vs bonus-EOS reuse preservation, cb_stop invalidation,
// and issue #174 live-slot strict-prefix round-trips.
#include "qwen4_spec_commit.hpp"
#include "qwen4_prefix_cache.hpp"

#include <cstdio>
#include <span>
#include <string>
#include <vector>

static int g_failed = 0;

static void check(const std::string& name, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++g_failed;
}

using namespace xe2;

static constexpr int kEos = 248046;  // <|im_end|> example EOS token

static void check_commit_count() {
    auto is_eos = [](int t) { return t == kEos; };
    auto never_eos = [](int) { return false; };

    // 1. No stop & accepted == 0 (nullptr safe)
    check("accepted==0 with nullptr commits 1 row (cur_tok/bonus only)",
          q4_spec_commit_count(nullptr, 0, 10, 100, is_eos) == 1);
    const int plain3[] = {10, 20, 30, 40};
    check("no EOS with accepted==3 commits 1+3=4 rows",
          q4_spec_commit_count(plain3, 3, 10, 100, is_eos) == 4);
    const int plain7[] = {1, 2, 3, 4, 5, 6, 7};
    check("no EOS with accepted==7 commits 1+7=8 rows",
          q4_spec_commit_count(plain7, 7, 10, 100, is_eos) == 8);

    // 2. Mid-span accepted EOS at d==0, d==1 (mid), d==accepted-1 (last)
    const int eos_d0[] = {kEos, 99, 100};
    check("accepted EOS at d==0 commits 1 row (stops before draft[0])",
          q4_spec_commit_count(eos_d0, 3, 10, 100, is_eos) == 1);
    const int eos_d1[] = {11, kEos, 198, 22};
    check("accepted EOS at d==1 with accepted==3 commits 2 rows (omits <|im_end|> and newline)",
          q4_spec_commit_count(eos_d1, 3, 10, 100, is_eos) == 2);
    const int eos_last[] = {11, 12, kEos};
    check("accepted EOS at d==accepted-1 commits d+1=3 rows instead of 4",
          q4_spec_commit_count(eos_last, 3, 10, 100, is_eos) == 3);

    // 3. EOS past accepted (rejected draft) is ignored
    const int eos_rejected[] = {11, 12, kEos, 99};
    check("rejected EOS at index==accepted is ignored -> 1+2=3 rows",
          q4_spec_commit_count(eos_rejected, 2, 10, 100, is_eos) == 3);

    // 4. stop_on_eos == false ignores EOS draft token
    check("stop_on_eos==false ignores EOS draft -> commits 1+3=4 rows",
          q4_spec_commit_count(eos_d1, 3, 10, 100, never_eos) == 4);

    // 5. Defensive synthetic max_tokens cases (unreachable at runtime when K <= remaining - 1)
    check("defensive max_tokens at d==0 commits 1 row",
          q4_spec_commit_count(plain3, 3, 99, 100, never_eos) == 1);
    check("defensive max_tokens at d==1 commits 2 rows",
          q4_spec_commit_count(plain3, 3, 98, 100, never_eos) == 2);
    check("bonus landing at max_tokens (completion+accepted+1==max_tokens) commits 1+accepted",
          q4_spec_commit_count(plain3, 3, 96, 100, never_eos) == 4);

    // 6. Earlier of EOS and max_tokens wins
    const int eos_at_2[] = {11, 12, kEos, 14};
    check("earlier max_tokens (d==1) wins over later EOS (d==2)",
          q4_spec_commit_count(eos_at_2, 4, 98, 100, is_eos) == 2);
    check("earlier EOS (d==0) wins over later max_tokens (d==2)",
          q4_spec_commit_count(eos_d0, 3, 97, 100, is_eos) == 1);
}

static void check_live_slot_invalidate() {
    // Commit-to-stop EOS at draft d: n_commit == d + 1 -> preserve reuse
    check("commit-to-stop mid-span EOS preserves live slot (n_commit == d + 1)",
          !q4_spec_live_slot_invalidate(/*n_commit=*/2, /*stop_emit_idx=*/1, /*eos_stop=*/true, /*cb_stop=*/false));

    // Rollback (XE_DFLASH_COMMIT_TO_STOP=0): committed 1+accepted > d+1 -> must invalidate fail-closed
    check("XE_DFLASH_COMMIT_TO_STOP=0 mid-span EOS invalidates fail-closed (n_commit > d + 1)",
          q4_spec_live_slot_invalidate(/*n_commit=*/4, /*stop_emit_idx=*/1, /*eos_stop=*/true, /*cb_stop=*/false));

    // Rollback (XE_DFLASH_COMMIT_TO_STOP=0) on bonus EOS (stop_emit_idx == accepted): n_commit == 1+accepted == d+1 -> reuse OK!
    check("XE_DFLASH_COMMIT_TO_STOP=0 bonus EOS preserves Tier-1 live reuse",
          !q4_spec_live_slot_invalidate(/*n_commit=*/4, /*stop_emit_idx=*/3, /*eos_stop=*/true, /*cb_stop=*/false));

    // Callback / stop-string / guard stop (cb_stop && !eos_stop) invalidates fail-closed on draft or bonus
    check("cb_stop on draft d invalidates fail-closed even when n_commit <= d + 1",
          q4_spec_live_slot_invalidate(/*n_commit=*/2, /*stop_emit_idx=*/1, /*eos_stop=*/false, /*cb_stop=*/true));
    check("cb_stop on bonus invalidates fail-closed",
          q4_spec_live_slot_invalidate(/*n_commit=*/4, /*stop_emit_idx=*/3, /*eos_stop=*/false, /*cb_stop=*/true));

    // Synthetic length stop at budget boundary without EOS when n_commit == d + 1 does not invalidate
    check("length boundary without EOS and exact commit preserves live slot",
          !q4_spec_live_slot_invalidate(/*n_commit=*/4, /*stop_emit_idx=*/3, /*eos_stop=*/false, /*cb_stop=*/false));
}

static void check_mtp_tail_and_env() {
    const int drafts[] = {101, 102, kEos, 198};
    const int bonus = 198;
    std::vector<int> toks, pos;

    // Mid-span EOS at d=2 -> n_commit=3 -> [101, 102, kEos] at [50, 51, 52]
    q4_mtp_fill_accepted_tail(drafts, /*accepted=*/3, bonus, /*pos0=*/50, /*n_commit=*/3, toks, pos);
    check("MTP tail slices to n_commit=3 ending at EOS token and last committed pos",
          toks == std::vector<int>({101, 102, kEos}) && pos == std::vector<int>({50, 51, 52}));

    // Full commit n_commit=4 -> includes bonus at end
    q4_mtp_fill_accepted_tail(drafts, /*accepted=*/3, bonus, /*pos0=*/50, /*n_commit=*/4, toks, pos);
    check("MTP full tail commits 1+accepted ending at bonus",
          toks == std::vector<int>({101, 102, kEos, 198}) && pos == std::vector<int>({50, 51, 52, 53}));

    // accepted == 0 -> n_commit == 1 commits only bonus
    q4_mtp_fill_accepted_tail(nullptr, /*accepted=*/0, bonus, /*pos0=*/50, /*n_commit=*/1, toks, pos);
    check("MTP tail with accepted==0 commits [bonus] at [pos0]",
          toks == std::vector<int>({198}) && pos == std::vector<int>({50}));

    // n_commit <= 0 clears safely
    q4_mtp_fill_accepted_tail(drafts, 3, bonus, 50, 0, toks, pos);
    check("MTP tail with n_commit<=0 produces empty vectors", toks.empty() && pos.empty());

    // Env toggle parsing
    check("XE_DFLASH_COMMIT_TO_STOP defaults true and disables only on exact 0",
          q4_dflash_commit_to_stop_from_env(nullptr) &&
          q4_dflash_commit_to_stop_from_env("") &&
          q4_dflash_commit_to_stop_from_env("1") &&
          q4_dflash_commit_to_stop_from_env("true") &&
          q4_dflash_commit_to_stop_from_env("00") &&
          !q4_dflash_commit_to_stop_from_env("0"));
}

static void check_live_slot_roundtrip_issue174() {
    auto is_eos = [](int t) { return t == kEos; };
    const int kNewline = 198;
    const int kImStart = 248045;
    const int kUser = 872;
    // Prior turn N: prompt {10, 11, 12, 13, 14}, cur_tok=15 (pos=5), drafts=[16, kEos, kNewline] (n_acc=3, bonus=999).
    // Generated tokens after prompt end at kEos (`15, 16, kEos`), so total N + G = 8; plain decode live len = 7.
    const std::vector<int> base_live = {10, 11, 12, 13, 14};
    const int v_toks[] = {15, 16, kEos, kNewline, 999};
    const int* drafts = v_toks + 1;  // [16, kEos, kNewline], n_acc=3
    const int n_acc = 3;
    const int bonus = 999;
    const int pos = 5;

    // Next turn prompt shares ChatML closing suffix (<|im_end|>, newline, <|im_start|>, user, ...)
    const std::vector<int> next_prompt = {10, 11, 12, 13, 14, 15, 16, kEos, kNewline, kImStart, kUser};
    const std::span<const Qwen4ImageKey> no_imgs;

    // 1. Unpatched run_qwen4_dflash2_session bug model: commits 1+n_acc=4 ([15, 16, kEos, kNewline]) -> +2 overshoot
    {
        Q4LiveSlotState unpatched;
        unpatched.tokens = base_live;
        unpatched.valid = true;
        unpatched.has_dflash = true;
        for (int cc = 0; cc < 1 + n_acc; ++cc) unpatched.tokens.push_back(v_toks[cc]);
        const int hit = unpatched.match_strict_prefix(next_prompt, /*need_mtp=*/false, /*need_dflash=*/true, no_imgs);
        check("unpatched run_qwen4_dflash2_session model reproduces +2 cached_tokens overshoot (9 vs 7)", hit == 9);
    }

    // 2. Patched run_qwen4_dflash2_session commit-to-stop: n_commit=2 ([15, 16]) -> exact plain boundary 7
    {
        Q4LiveSlotState patched;
        patched.tokens = base_live;
        patched.valid = true;
        patched.has_dflash = true;
        const int n_commit = q4_spec_commit_count(drafts, n_acc, /*completion_tokens=*/5, /*max_tokens=*/100, is_eos);
        for (int cc = 0; cc < n_commit; ++cc) patched.tokens.push_back(v_toks[cc]);
        // Emission hits EOS at draft d=1
        if (q4_spec_live_slot_invalidate(n_commit, /*d=*/1, /*eos_stop=*/true, /*cb_stop=*/false)) {
            patched.invalidate();
        }
        const int hit = patched.match_strict_prefix(next_prompt, /*need_mtp=*/false, /*need_dflash=*/true, no_imgs);
        check("patched run_qwen4_dflash2_session commit-to-stop matches exact plain boundary (7) with live hit",
              n_commit == 2 && patched.valid && hit == 7);
    }

    // 3. XE_DFLASH_COMMIT_TO_STOP=0: mid-span EOS fails closed, bonus EOS keeps live hit
    {
        Q4LiveSlotState rollback_mid;
        rollback_mid.tokens = base_live;
        rollback_mid.valid = true;
        rollback_mid.has_dflash = true;
        const int n_commit = 1 + n_acc;
        for (int cc = 0; cc < n_commit; ++cc) rollback_mid.tokens.push_back(v_toks[cc]);
        if (q4_spec_live_slot_invalidate(n_commit, /*d=*/1, /*eos_stop=*/true, /*cb_stop=*/false)) {
            rollback_mid.invalidate();
        }
        check("XE_DFLASH_COMMIT_TO_STOP=0 mid-span EOS invalidates fail-closed (miss == 0)",
              !rollback_mid.valid && rollback_mid.match_strict_prefix(next_prompt, false, true, no_imgs) == 0);

        // Bonus EOS case: cur_tok=15, drafts=[16] (n_acc=1), bonus=kEos
        const int bonus_eos_v[] = {15, 16, kEos};
        Q4LiveSlotState rollback_bonus;
        rollback_bonus.tokens = base_live;
        rollback_bonus.valid = true;
        rollback_bonus.has_dflash = true;
        const int nb = 1 + 1;
        for (int cc = 0; cc < nb; ++cc) rollback_bonus.tokens.push_back(bonus_eos_v[cc]);
        if (q4_spec_live_slot_invalidate(nb, /*d=*/1, /*eos_stop=*/true, /*cb_stop=*/false)) {
            rollback_bonus.invalidate();
        }
        check("XE_DFLASH_COMMIT_TO_STOP=0 bonus EOS preserves Tier-1 live reuse (hit == 7)",
              rollback_bonus.valid && rollback_bonus.match_strict_prefix(next_prompt, false, true, no_imgs) == 7);
    }

    // 4. Unpatched run_loop single-job MTP vs patched MTP (run_qwen4_session, run_mtp_round, run_loop)
    {
        // Unpatched run_loop committed 4 tokens [15, 16, kEos, kNewline], but broke mtp_last_toks at d=1 -> [16, kEos] at [5, 6]
        Q4LiveSlotState unpatched_run_loop;
        unpatched_run_loop.tokens = base_live;
        unpatched_run_loop.valid = true;
        unpatched_run_loop.has_mtp = true;
        for (int cc = 0; cc < 1 + n_acc; ++cc) unpatched_run_loop.tokens.push_back(v_toks[cc]);
        std::vector<int> broken_toks = {16, kEos}, broken_pos = {5, 6};
        unpatched_run_loop.mtp_next_token =
            (broken_pos.back() + 1 == static_cast<int>(unpatched_run_loop.tokens.size())) ? broken_toks.back() : -1;
        int miss_pos = 0;
        std::string miss_reason;
        unpatched_run_loop.diagnose_mtp_miss(next_prompt, no_imgs, GdnStateDtype::F32, miss_pos, miss_reason);
        check("unpatched run_loop single-job MTP yields mtp_next_token==-1 and live_mtp_lookahead_missing",
              unpatched_run_loop.mtp_next_token == -1 &&
              unpatched_run_loop.match_strict_prefix(next_prompt, /*need_mtp=*/true, false, no_imgs) == 0 &&
              miss_reason == "live_mtp_lookahead_missing");

        // Patched MTP (run_qwen4_session / run_mtp_round / run_loop): n_commit=2, mtp_last_toks=[16, kEos] at [5, 6] -> pos.back()+1 == 7 == tokens.size()
        Q4LiveSlotState patched_mtp;
        patched_mtp.tokens = base_live;
        patched_mtp.valid = true;
        patched_mtp.has_mtp = true;
        const int n_commit = q4_spec_commit_count(drafts, n_acc, 5, 100, is_eos);
        for (int cc = 0; cc < n_commit; ++cc) patched_mtp.tokens.push_back(v_toks[cc]);
        std::vector<int> mtp_toks, mtp_pos;
        q4_mtp_fill_accepted_tail(drafts, n_acc, bonus, pos, n_commit, mtp_toks, mtp_pos);
        patched_mtp.mtp_next_token =
            (mtp_pos.back() + 1 == static_cast<int>(patched_mtp.tokens.size())) ? mtp_toks.back() : -1;
        const int hit = patched_mtp.match_strict_prefix(next_prompt, /*need_mtp=*/true, false, no_imgs);
        check("patched MTP aligns tail pos.back()+1 == tokens.size() with mtp_next_token==EOS -> live hit == 7",
              patched_mtp.mtp_next_token == kEos && hit == 7);
    }
}

int main() {
    check_commit_count();
    check_live_slot_invalidate();
    check_mtp_tail_and_env();
    check_live_slot_roundtrip_issue174();
    std::printf("%s\n", g_failed ? "FAILED" : "all passed");
    return g_failed ? 1 : 0;
}
