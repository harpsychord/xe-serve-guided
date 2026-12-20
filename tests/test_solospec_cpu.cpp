// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// GPU-free oracle for SoloSpec (src/solospec.hpp) and lossless draft-tree verification (src/spec_tree_verify.hpp).
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_solospec_cpu.cpp -o t_solospec && ./t_solospec
//
// A mock target stands in for the engine. Its logits after a token sequence are a fixed function of that sequence,
// so a verify row holds exactly what a serial step at that position would hold (the engine's M-invariance
// contract, by construction). The serial reference is tests/sampler_reference.hpp run one token at a time.
//
//   1. Chain sessions (the control flow of run_qwen4_session): the emitted stream and the sampler's RNG position
//      equal the serial reference for greedy and sampled decoding, with penalties, top-k readback, EOS, a thinking
//      budget that fires inside a drafted span, and the QSA dense/sparse boundary cap.
//   2. A mock engine checks the state contract of every round: a verify writes no committed state, a commit keeps
//      exactly the accepted rows in causal order, and no rejected row survives at a committed position.
//   3. Tree sessions: the same stream identity through fuse_spec_branches + spec_tree_verify, with the commit rows
//      checked by replay_commit_rows.
//   4. A tree node with one sampled child keeps the target distribution (two-sample chi-square against serial
//      sampling), and a control that misreports the draft law fails the same test.
//   5. Drafter, cost model, fuse shape and the fail-closed command-line rules.
#include "../src/qwen4_qsa_score_stride.hpp"
#include "../src/replay_ssm_commit.hpp"
#include "../src/solospec.hpp"
#include "sampler_reference.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace xe2;

static int g_failed = 0;
static int g_checks = 0;
// A control run breaks the session on purpose: its failed checks are counted here, not as test failures.
static bool g_control = false;
static int g_control_hits = 0;
static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    if (g_control) {
        ++g_control_hits;
        return;
    }
    ++g_failed;
    std::printf("[FAIL] %s\n", what.c_str());
}
static void pass(const std::string& what) { std::printf("[PASS] %s\n", what.c_str()); }

template <class Fn>
static bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------------------
// Mock target
// ---------------------------------------------------------------------------------------------------------------

constexpr int V = 96;  // above 64, so the top-64 readback is a real cut
constexpr int kEos = 5;
constexpr int kThinkClose = V - 1;
constexpr int kFavourite0 = 8;  // the target's favourite tokens are ids 8 .. 19

static uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

// Logits after `seq`: one favourite token out of twelve, and noise over the whole vocabulary. The favourite depends
// on the last two tokens, for a quarter of the contexts on three and for a ninth on five, and the mapping rotates
// with the sequence length every 41 tokens. Short contexts therefore predict it often but not always, and what the
// memory learned goes stale: rounds accept nothing, a part or everything.
static void target_logits(const std::vector<int>& seq, float* out) {
    const size_t n = seq.size();
    const auto at = [&](size_t back) -> uint64_t { return back < n ? (uint64_t)seq[n - 1 - back] : 977u; };
    const uint64_t h2 = mix(at(0) * 131u + at(1) * 7919u + 17u);
    const uint64_t h3 = mix(h2 ^ (at(2) * 104729u));
    const uint64_t h5 = mix(h3 ^ (at(3) * 1299709u) ^ (at(4) * 15485863u));
    uint64_t favourite = h2;
    if (h3 % 4 == 0) favourite = h3;
    if (h5 % 9 == 0) favourite = h5;
    favourite = (favourite % 12u + ((uint64_t)n / 41u) % 3u * 5u) % 12u;
    for (int i = 0; i < V; ++i) {
        out[i] = -1.5f + 3.0f * (float)(mix(h2 * 6364136223846793005ULL + (uint64_t)i) % 1000u) / 999.0f;
    }
    out[kFavourite0 + (int)favourite] = 5.5f;
}

// What the engine returns as next_toks: the finite maximum, lowest id first.
static int argmax_row(const float* row, int vocab = V) {
    int best = 0;
    for (int i = 1; i < vocab; ++i) {
        if (row[i] > row[best]) best = i;
    }
    return best;
}

// GPU top-64 pairs of a row: value descending, then id ascending.
static void top64(const float* row, float* vals, int* ids) {
    int order[V];
    for (int i = 0; i < V; ++i) order[i] = i;
    std::sort(order, order + V, [&](int a, int b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
    for (int i = 0; i < 64; ++i) {
        ids[i] = order[i];
        vals[i] = row[order[i]];
    }
}

// The engine's state contract. `committed` and `state` stand for the GDN recurrent state, the conv ring and the PLE
// ring: only a serial step or a commit may advance them. `kv` is the attention cache by position; rows past the
// committed length are scratch a later pass overwrites.
struct MockEngine {
    std::vector<int> committed;
    std::vector<int> kv;
    uint64_t state = 0x5851F42D4C957F2DULL;
    std::vector<int> pass_tok, pass_pos;

    static uint64_t chain(uint64_t s, int tok) { return mix(s * 1099511628211ULL + (uint64_t)tok + 1u); }

    void forward(int tok) {
        check(pass_tok.empty(), "serial step while a verify pass is uncommitted");
        put_kv((int)committed.size(), tok);
        committed.push_back(tok);
        state = chain(state, tok);
    }
    void verify(const int* toks, const int* pos, int rows) {
        check(rows >= 1 && rows <= kQ4ExactVerifyRows, "verify pass holds 1..16 rows");
        check(pos[0] == (int)committed.size(), "verify pass starts at the first uncommitted position");
        const uint64_t state_before = state;
        const size_t committed_before = committed.size();
        pass_tok.assign(toks, toks + rows);
        pass_pos.assign(pos, pos + rows);
        for (int r = 0; r < rows; ++r) {
            check(pos[r] >= (int)committed_before, "verify row sits past the committed prefix");
            put_kv(pos[r], toks[r]);
        }
        check(state == state_before && committed.size() == committed_before, "verify pass left the committed state alone");
    }
    // rows: accepted rows of the pass in flight, causal order.
    void commit(const int* rows, int n) {
        check(n >= 1 && n <= (int)pass_tok.size(), "commit keeps 1..rows of the pass");
        for (int j = 0; j < n; ++j) {
            const int r = rows[j];
            check(pass_pos[(size_t)r] == (int)committed.size(), "committed rows are contiguous positions");
            put_kv((int)committed.size(), pass_tok[(size_t)r]);
            committed.push_back(pass_tok[(size_t)r]);
            state = chain(state, pass_tok[(size_t)r]);
        }
        pass_tok.clear();
        pass_pos.clear();
    }
    void put_kv(int pos, int tok) {
        if ((int)kv.size() <= pos) kv.resize((size_t)pos + 1, -1);
        kv[(size_t)pos] = tok;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------------------------------------------

enum class Mode { Greedy, Full, TopK };

struct Opts {
    int k = 7;
    bool adaptive = false;
    bool tree = false;
    Mode mode = Mode::Greedy;
    SamplingParams sp;
    int n_tokens = 400;
    std::set<int> eos;
    int budget = -1;   // thinking tokens before a forced close; -1 = no budget
    bool qsa = false;  // cap drafts at the dense/sparse attention boundary
    // Controls (chain sessions): a defect the oracle must catch.
    enum class Defect { None, AcceptUnchecked, CommitRejectedRow, DrawPastRejection };
    Defect defect = Defect::None;
};

struct Run {
    std::vector<int> tokens;
    int rounds = 0, drafted = 0, accepted = 0;
    int none = 0, part = 0, all = 0;  // rounds by how much of the draft was accepted
    int max_rows = 0;
    bool forced_in_span = false;  // the thinking budget fired on a verify row after the first
    bool eos_drafted = false;     // a draft equal to EOS was selected: the span ends there
    int probe = -1;               // one more draw on a fixed row: the sampler's RNG position after the run
    uint64_t state = 0;
    std::vector<int> committed;
};

// A small indexer geometry, so a short run crosses the first sparse position (67).
constexpr Q4QsaIndexGeometry kQsa{4, 64};

static std::vector<float> probe_row() {
    std::vector<float> row(V);
    for (int i = 0; i < V; ++i) row[(size_t)i] = 0.03f * (float)((i * 37) % V);
    return row;
}

static ThinkingBudget make_budget(int tokens) {
    return tokens >= 0 ? ThinkingBudget(tokens, /*starts_in_thinking=*/true, /*open_id=*/V - 2, kThinkClose) : ThinkingBudget();
}

// Serial decoding, one token per step: the stream every other session must reproduce. S is the reference sampler
// (tests/sampler_reference.hpp), or the production Sampler for the one setting the reference predates: presence
// and frequency penalties over a window (penalty_last_n > 0).
template <class S>
static Run serial_run(const std::vector<int>& prompt, const Opts& o) {
    S ref(o.sp, prompt);
    ThinkingBudget budget = make_budget(o.budget);
    std::vector<int> seq = prompt;
    std::vector<float> row(V);
    Run r;
    while ((int)r.tokens.size() < o.n_tokens) {
        target_logits(seq, row.data());
        bool forced = false;
        const int tok = budget.step([&] { return ref.sample_one(row.data(), V, o.sp); }, forced);
        r.tokens.push_back(tok);
        seq.push_back(tok);
        if (o.eos.contains(tok)) break;
    }
    const auto probe = probe_row();
    r.probe = ref.sample_one(probe.data(), V, o.sp);
    return r;
}
static bool windowed_penalties(const SamplingParams& sp) {
    return sp.penalty_last_n > 0 && (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f);
}
static Run serial_reference(const std::vector<int>& prompt, const Opts& o) {
    return windowed_penalties(o.sp) ? serial_run<Sampler>(prompt, o) : serial_run<ReferenceSampler>(prompt, o);
}

// One request the way run_qwen4_session drives it: propose, one verify pass, exact accept, commit, observe.
static Run solo_session(const std::vector<int>& prompt, const Opts& o) {
    Sampler sampler(o.sp, prompt);
    ThinkingBudget budget = make_budget(o.budget);
    SoloSpecDrafter solo(o.k, o.adaptive, o.sp.temperature > 0.0f);
    solo.ingest_prompt(prompt.data(), (int)prompt.size());
    MockEngine eng;
    std::vector<int> seq = prompt;  // committed text, the pending token last
    std::vector<float> rows((size_t)kQ4ExactVerifyRows * V);
    int argmax[kQ4ExactVerifyRows] = {};
    float tk_vals[64];
    int tk_ids[64];
    Run r;

    // The call serial decoding makes on a row of the most recent pass.
    const auto pick = [&](int row) -> int {
        const float* logits = rows.data() + (size_t)row * V;
        if (o.mode == Mode::Greedy) return argmax[row];
        if (o.mode == Mode::Full) return sampler.sample_one(logits, V, o.sp);
        top64(logits, tk_vals, tk_ids);
        return sampler.sample_from_topk(tk_vals, tk_ids, 64, o.sp);
    };
    const auto emit = [&](int tok) {
        r.tokens.push_back(tok);
        seq.push_back(tok);
    };
    // A synthetic step time: 8 ms plus 0.7 ms per verify row.
    const auto ms_of = [](int n_rows) { return 8.0 + 0.7 * (double)(n_rows - 1); };

    for (size_t i = 0; i + 1 < prompt.size(); ++i) eng.forward(prompt[i]);
    target_logits(seq, rows.data());
    argmax[0] = argmax_row(rows.data());
    eng.forward(prompt.back());
    {
        bool forced = false;
        const int first = budget.step([&] { return pick(0); }, forced);
        solo.observe_step(argmax[0], first, forced);
        emit(first);
    }

    while ((int)r.tokens.size() < o.n_tokens && !o.eos.contains(r.tokens.back())) {
        check(solo.generated() == (long long)r.tokens.size(), "drafter context is in step with the session");
        const int cur = r.tokens.back();
        const int pos = (int)seq.size() - 1;
        const int remaining = o.n_tokens - (int)r.tokens.size();
        int k_cap = std::min(o.k, remaining - 1);
        if (o.qsa) k_cap = kQsa.cap_verify_draft(pos, k_cap);
        SoloDraft d;
        if (k_cap > 0) d = o.tree ? solo.propose_tree(k_cap, kMaxDraftNodes) : solo.propose(k_cap);
        const DraftTree& t = d.tree;
        const int n = t.num_draft;
        if (n == 0) {
            target_logits(seq, rows.data());
            argmax[0] = argmax_row(rows.data());
            eng.forward(cur);
            bool forced = false;
            const int tok = budget.step([&] { return pick(0); }, forced);
            solo.observe_step(argmax[0], tok, forced);
            solo.observe_ms(1, ms_of(1));
            emit(tok);
            continue;
        }

        // Verify pass: row i runs on the committed text plus the drafts on its path.
        int v_tok[kQ4ExactVerifyRows], v_pos[kQ4ExactVerifyRows];
        v_tok[0] = cur;
        v_pos[0] = pos;
        for (int i = 0; i <= n; ++i) {
            const GdnTreePath route = gdn_tree_path(t, i);
            std::vector<int> ctx = seq;
            for (int j = 1; j < route.n; ++j) ctx.push_back(t.tokens[(size_t)route.rows[(size_t)j]]);
            target_logits(ctx, rows.data() + (size_t)i * V);
            argmax[i] = argmax_row(rows.data() + (size_t)i * V);
            if (i > 0) {
                v_tok[i] = t.tokens[(size_t)i];
                v_pos[i] = pos + t.depth[(size_t)i];
            }
        }
        eng.verify(v_tok, v_pos, 1 + n);
        if (o.qsa && pos < kQsa.first_sparse_pos()) {
            for (int i = 0; i <= n; ++i) check(v_pos[i] < kQsa.first_sparse_pos(), "a dense verify pass stays below the first sparse position");
        }
        r.max_rows = std::max(r.max_rows, 1 + n);

        int accepted = 0, bonus = 0;
        bool forced = false;
        int commit_rows[kQ4ExactVerifyRows] = {};
        if (o.tree) {
            const SpecTreeVerdict v = spec_tree_verify(
                t, nullptr, pick,
                [](int, int, const SpecNodeLaw&, int&) -> bool { throw std::logic_error("no sampled child in this tree"); },
                o.eos, &budget);
            accepted = v.fb.num_accepted;
            bonus = v.bonus;
            forced = v.forced;
            for (int j = 0; j <= accepted; ++j) commit_rows[j] = v.fb.accepted_nodes[(size_t)j];
            const GdnTreePath route = gdn_tree_path(t, commit_rows[accepted]);
            check(route.n == 1 + accepted, "accepted path length matches the walk");
            for (int j = 0; j < route.n; ++j) check(route.rows[(size_t)j] == commit_rows[j], "accepted path is the root-first tree path");
            const std::vector<int> replay = replay_commit_rows(1 + accepted, commit_rows, 1 + accepted, 1 + n, t.parent.data());
            check((int)replay.size() == 1 + accepted, "ReplaySSM accepts the commit rows");
            solo.observe_pass(d, argmax, commit_rows + 1, accepted, bonus, forced);
        } else {
            const SoloVerdict v = solospec_verify(t.tokens.data() + 1, n, pick, o.eos, &budget);
            accepted = v.accepted;
            bonus = v.bonus;
            forced = v.forced;
            if (accepted < n && o.defect == Opts::Defect::AcceptUnchecked) {
                accepted += 1;  // emits a draft the target did not select
                bonus = argmax[accepted];
            }
            if (accepted < n && o.defect == Opts::Defect::DrawPastRejection) (void)pick(accepted + 1);  // one draw too many
            for (int j = 0; j <= accepted; ++j) commit_rows[j] = j;
            solo.observe_chain(d, argmax, accepted, bonus, forced);
        }
        if (accepted < n && o.defect == Opts::Defect::CommitRejectedRow) {
            commit_rows[accepted + 1] = accepted + 1;
            eng.commit(commit_rows, 2 + accepted);  // a rejected row reaches the committed state
        } else {
            eng.commit(commit_rows, 1 + accepted);
        }
        solo.observe_ms(1 + n, ms_of(1 + n));

        r.rounds += 1;
        r.drafted += n;
        r.accepted += accepted;
        if (forced && accepted > 0) r.forced_in_span = true;
        if (!o.tree && accepted < n && t.tokens[(size_t)accepted + 1] == bonus && o.eos.contains(bonus)) r.eos_drafted = true;
        if (accepted == 0) r.none += 1;
        else if (!o.tree && accepted == n) r.all += 1;
        else r.part += 1;
        for (int j = 1; j <= accepted; ++j) emit(t.tokens[(size_t)commit_rows[j]]);
        emit(bonus);
    }

    const auto probe = probe_row();
    r.probe = o.mode == Mode::Greedy ? argmax_row(probe.data()) : sampler.sample_one(probe.data(), V, o.sp);
    r.state = eng.state;
    r.committed = eng.committed;
    for (size_t i = 0; i < eng.committed.size(); ++i) {
        if (eng.kv[i] != eng.committed[i]) {
            check(false, "a rejected row survived at committed position " + std::to_string(i));
            break;
        }
    }
    return r;
}

static std::vector<int> make_prompt(uint64_t seed, int n) {
    std::vector<int> p((size_t)n);
    for (int i = 0; i < n; ++i) p[(size_t)i] = 6 + (int)(mix(seed * 1000003ULL + (uint64_t)i) % (uint64_t)(V - 8));
    return p;
}

struct Totals {
    int sessions = 0, rounds = 0, drafted = 0, accepted = 0, tokens = 0;
    int none = 0, part = 0, all = 0, max_rows = 0;
    bool forced_in_span = false, eos_drafted = false;
};

// Runs one configuration against the serial reference. Returns true when the stream and the RNG position match.
static bool same_as_serial(const std::string& label, const std::vector<int>& prompt, const Opts& o, Totals& tot) {
    const Run ref = serial_reference(prompt, o);
    const Run got = solo_session(prompt, o);
    int ndiff = (int)std::max(ref.tokens.size(), got.tokens.size()) - (int)std::min(ref.tokens.size(), got.tokens.size());
    for (size_t i = 0; i < std::min(ref.tokens.size(), got.tokens.size()); ++i) ndiff += ref.tokens[i] != got.tokens[i];
    bool ok = ndiff == 0;
    if (o.mode != Mode::Greedy) ok = ok && ref.probe == got.probe;  // greedy draws nothing
    // The mock engine committed the prompt and every emitted token but the pending one, in order.
    std::vector<int> want = prompt;
    want.insert(want.end(), got.tokens.begin(), got.tokens.end() - 1);
    uint64_t state = MockEngine().state;
    for (const int tok : want) state = MockEngine::chain(state, tok);
    ok = ok && got.committed == want && got.state == state;
    check(ok, label + ": ndiff=" + std::to_string(ndiff) + " probe " + std::to_string(ref.probe) + "/" + std::to_string(got.probe));
    tot.sessions += 1;
    tot.rounds += got.rounds;
    tot.drafted += got.drafted;
    tot.accepted += got.accepted;
    tot.tokens += (int)got.tokens.size();
    tot.none += got.none;
    tot.part += got.part;
    tot.all += got.all;
    tot.max_rows = std::max(tot.max_rows, got.max_rows);
    tot.forced_in_span = tot.forced_in_span || got.forced_in_span;
    tot.eos_drafted = tot.eos_drafted || got.eos_drafted;
    return ok;
}

static SamplingParams model_card(uint64_t seed) {
    SamplingParams sp;
    sp.temperature = 1.0f;
    sp.top_p = 0.95f;
    sp.top_k = 20;
    sp.seed = seed;
    return sp;
}

static void report(const std::string& name, const Totals& t, bool ok) {
    std::printf("[%s] %s: %d sessions, %d tokens, %d rounds (accepted none/part/all = %d/%d/%d), "
                "%d of %d drafts accepted, %.2f tokens per pass, widest pass %d rows\n",
                ok ? "PASS" : "FAIL", name.c_str(), t.sessions, t.tokens, t.rounds, t.none, t.part, t.all, t.accepted,
                t.drafted, t.rounds > 0 ? (double)(t.accepted + t.rounds) / (double)t.rounds : 0.0, t.max_rows);
}

static void test_chain_sessions() {
    // Greedy: ndiff = 0 for every depth, fixed and adaptive.
    {
        Totals tot;
        bool ok = true;
        for (const int k : {1, 2, 3, 7, 8, 15}) {
            for (const bool adaptive : {false, true}) {
                for (uint64_t seed = 1; seed <= 4; ++seed) {
                    Opts o;
                    o.k = k;
                    o.adaptive = adaptive;
                    o.n_tokens = 500;
                    ok = same_as_serial("greedy k=" + std::to_string(k), make_prompt(seed, 40 + 7 * (int)seed), o, tot) && ok;
                }
            }
        }
        check(tot.none > 0 && tot.part > 0 && tot.all > 0, "greedy sessions cover rounds that accept nothing, a part and everything");
        check(tot.max_rows == kQ4ExactVerifyRows, "greedy sessions reach a 16-row verify pass");
        report("greedy chain sessions equal serial greedy (ndiff = 0)", tot, ok);
    }
    // Sampled, model-card settings: the stream of the same seed, through the full-vocabulary and the top-64 path.
    for (const Mode mode : {Mode::Full, Mode::TopK}) {
        Totals tot;
        bool ok = true;
        for (const int k : {1, 3, 7, 15}) {
            for (const bool adaptive : {false, true}) {
                for (uint64_t seed = 1; seed <= 4; ++seed) {
                    Opts o;
                    o.k = k;
                    o.adaptive = adaptive;
                    o.mode = mode;
                    o.sp = model_card(40 + seed);
                    o.n_tokens = 500;
                    ok = same_as_serial("sampled k=" + std::to_string(k), make_prompt(seed + 10, 64), o, tot) && ok;
                }
            }
        }
        check(tot.none > 0 && tot.part > 0 && tot.all > 0, "sampled sessions cover rounds that accept nothing, a part and everything");
        report(std::string("sampled chain sessions (T=1.0, P=0.95, K=20, ") + (mode == Mode::Full ? "full logits" : "top-64 readback") +
                   ") equal the serial stream of the same seed",
               tot, ok);
    }
    // Other sampling settings: top-p alone, min-p, temperature, penalties (they change the law after every token).
    {
        Totals tot;
        bool ok = true;
        std::vector<SamplingParams> settings;
        SamplingParams sp;
        sp.temperature = 0.8f;
        sp.top_p = 0.9f;
        sp.top_k = 0;
        settings.push_back(sp);
        sp = SamplingParams{};
        sp.temperature = 1.3f;
        sp.min_p = 0.02f;
        settings.push_back(sp);
        sp = model_card(7);
        sp.repetition_penalty = 1.15f;
        sp.presence_penalty = 0.4f;
        sp.frequency_penalty = 0.2f;
        sp.penalty_last_n = 0;  // the whole response: the history the reference sampler keeps
        settings.push_back(sp);
        sp.penalty_last_n = 64;  // the default window
        settings.push_back(sp);
        sp = SamplingParams{};  // greedy with penalties: selected on the CPU from the full row
        sp.temperature = 0.0f;
        sp.repetition_penalty = 1.2f;
        sp.frequency_penalty = 0.3f;
        sp.penalty_last_n = 0;
        settings.push_back(sp);
        for (size_t s = 0; s < settings.size(); ++s) {
            for (const int k : {3, 7, 15}) {
                Opts o;
                o.k = k;
                o.adaptive = (s + (size_t)k) % 2 == 0;
                o.mode = Mode::Full;
                o.sp = settings[s];
                o.sp.seed = 900 + s;
                o.n_tokens = 400;
                ok = same_as_serial("sampling setting " + std::to_string(s), make_prompt(20 + s, 48), o, tot) && ok;
            }
        }
        report("top-p, min-p, temperature and penalty sessions equal the serial stream", tot, ok);
    }
    // EOS ends the span and the request exactly where serial decoding stops.
    {
        Totals tot;
        bool ok = true;
        for (uint64_t seed = 1; seed <= 12; ++seed) {
            Opts o;
            o.k = 7;
            o.mode = seed % 2 ? Mode::Full : Mode::Greedy;
            if (o.mode == Mode::Full) o.sp = model_card(seed);
            o.n_tokens = 600;
            for (int e = 6; e < V; e += 9) o.eos.insert(e);
            o.eos.insert(kEos);
            ok = same_as_serial("eos", make_prompt(30 + seed, 32), o, tot) && ok;
        }
        check(tot.eos_drafted, "an EOS draft was selected inside a span in at least one session");
        report("EOS inside a drafted span stops at the serial token", tot, ok);
    }
    // A thinking budget that runs out inside a drafted span closes at the serial token and draws nothing for it.
    {
        Totals tot;
        bool ok = true;
        for (int budget = 0; budget <= 60; budget += 3) {
            for (const Mode mode : {Mode::Greedy, Mode::Full}) {
                Opts o;
                o.k = 7;
                o.mode = mode;
                if (mode == Mode::Full) o.sp = model_card(70 + (uint64_t)budget);
                o.n_tokens = 200;
                o.budget = budget;
                ok = same_as_serial("budget " + std::to_string(budget), make_prompt(3, 96), o, tot) && ok;
            }
        }
        check(tot.forced_in_span, "a thinking budget fired after an accepted draft in at least one session");
        report("thinking-budget sessions equal serial decoding", tot, ok);
    }
    // The dense/sparse attention boundary: a draft never crosses it, and decoding continues past it.
    {
        Totals tot;
        bool ok = true;
        for (uint64_t seed = 1; seed <= 6; ++seed) {
            Opts o;
            o.k = seed % 2 ? 15 : 7;
            o.mode = seed % 3 ? Mode::Greedy : Mode::TopK;
            if (o.mode == Mode::TopK) o.sp = model_card(seed);
            o.n_tokens = 220;
            o.qsa = true;
            ok = same_as_serial("qsa", make_prompt(50 + seed, 20 + (int)seed), o, tot) && ok;
        }
        report("QSA boundary sessions equal serial decoding", tot, ok);
    }
}

// The oracle above is only worth something if it fails for a broken session. Each control breaks one rule of the
// round and must be caught: by the token stream, the RNG position, or the mock engine's state checks.
static void test_controls() {
    struct Control {
        const char* name;
        Opts::Defect defect;
        Mode mode;
    };
    const Control controls[] = {
        {"a draft emitted without the target selecting it", Opts::Defect::AcceptUnchecked, Mode::Greedy},
        {"a draft emitted without the target selecting it (sampled)", Opts::Defect::AcceptUnchecked, Mode::Full},
        {"a rejected row committed", Opts::Defect::CommitRejectedRow, Mode::Greedy},
        {"a sampler draw after the rejection", Opts::Defect::DrawPastRejection, Mode::Full},
    };
    for (const Control& c : controls) {
        Opts o;
        o.k = 7;
        o.mode = c.mode;
        if (c.mode != Mode::Greedy) o.sp = model_card(5);
        o.n_tokens = 300;
        o.defect = c.defect;
        Totals tot;
        g_control = true;
        g_control_hits = 0;
        same_as_serial("control", make_prompt(4, 48), o, tot);
        g_control = false;
        const bool caught = g_control_hits > 0;
        check(caught, std::string("control is caught: ") + c.name);
        std::printf("[%s] control: %s is caught (%d failed checks)\n", caught ? "PASS" : "FAIL", c.name, g_control_hits);
    }
}

static void test_tree_sessions() {
    Totals tot;
    bool ok = true;
    for (const Mode mode : {Mode::Greedy, Mode::Full, Mode::TopK}) {
        for (const int k : {3, 7, 15}) {
            for (const bool adaptive : {false, true}) {
                for (uint64_t seed = 1; seed <= 3; ++seed) {
                    Opts o;
                    o.k = k;
                    o.adaptive = adaptive;
                    o.tree = true;
                    o.mode = mode;
                    if (mode != Mode::Greedy) o.sp = model_card(200 + seed);
                    o.n_tokens = 400;
                    if (seed == 3) o.budget = 37;
                    if (seed == 2) o.eos = {kEos, 23, 61};
                    ok = same_as_serial("tree k=" + std::to_string(k), make_prompt(60 + seed, 56), o, tot) && ok;
                }
            }
        }
    }
    check(tot.accepted > 0 && tot.none > 0, "tree sessions accept some drafts and reject some");
    report("tree sessions (greedy and sampled) equal the serial stream", tot, ok);

    // The same requests as chains: a tree spends rows on alternative first tokens. Printed, not asserted: how
    // the two compare depends on the target.
    Totals chain, tree;
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        Opts o;
        o.k = 7;
        o.mode = Mode::Full;
        o.sp = model_card(300 + seed);
        o.n_tokens = 400;
        same_as_serial("chain", make_prompt(80 + seed, 56), o, chain);
        o.tree = true;
        same_as_serial("tree", make_prompt(80 + seed, 56), o, tree);
    }
    std::printf("       mock target, sampled, 8 rows: chain %.2f tokens per pass, tree %.2f tokens per pass\n",
                (double)(chain.accepted + chain.rounds) / (double)std::max(1, chain.rounds),
                (double)(tree.accepted + tree.rounds) / (double)std::max(1, tree.rounds));
}

// ---------------------------------------------------------------------------------------------------------------
// solospec_verify and spec_tree_verify units
// ---------------------------------------------------------------------------------------------------------------

static void test_verify_units() {
    const std::set<int> none;
    // Rows as tokens: row i selects sel[i].
    {
        const int drafts[4] = {10, 11, 12, 13};
        int calls = 0;
        const int sel[5] = {10, 11, 99, 13, 14};
        const SoloVerdict v = solospec_verify(drafts, 4, [&](int row) { ++calls; return sel[row]; }, none);
        check(v.accepted == 2 && v.bonus == 99 && !v.forced, "chain: stops at the first row that differs");
        check(calls == 3, "chain: rows after the rejection are never selected from");
    }
    {
        const int drafts[3] = {10, 11, 12};
        const int sel[4] = {10, 11, 12, 77};
        const SoloVerdict v = solospec_verify(drafts, 3, [&](int row) { return sel[row]; }, none);
        check(v.accepted == 3 && v.bonus == 77, "chain: a full accept takes the bonus from the last row");
    }
    {
        const int sel[1] = {42};
        const SoloVerdict v = solospec_verify(nullptr, 0, [&](int row) { return sel[row]; }, none);
        check(v.accepted == 0 && v.bonus == 42, "chain: no drafts is one serial selection");
    }
    {
        const int drafts[3] = {10, kEos, 12};
        const int sel[4] = {10, kEos, 12, 13};
        int calls = 0;
        const SoloVerdict v = solospec_verify(drafts, 3, [&](int row) { ++calls; return sel[row]; }, {kEos});
        check(v.accepted == 1 && v.bonus == kEos && calls == 2, "chain: an accepted EOS ends the span as its bonus");
    }
    {
        ThinkingBudget budget(2, true, V - 2, kThinkClose);
        const int drafts[4] = {10, 11, 12, 13};
        const int sel[5] = {10, 11, 12, 13, 14};
        int calls = 0;
        const SoloVerdict v = solospec_verify(drafts, 4, [&](int row) { ++calls; return sel[row]; }, none, &budget);
        check(v.accepted == 2 && v.bonus == kThinkClose && v.forced && calls == 2,
              "chain: a spent thinking budget closes the block without a selection");
        check(budget.phase() == ThinkingBudget::Phase::Closed, "chain: the budget is closed after the forced token");
    }

    // A hand-built tree: root -> {20 -> 21 -> {22, 23}, 30 -> 31, 40}.
    DraftTree t;
    t.parent[0] = -1;
    t.mask[0] = 1u;
    const auto add = [&](int tok, int parent) {
        const int row = ++t.num_draft;
        t.tokens[(size_t)row] = tok;
        t.parent[(size_t)row] = parent;
        t.depth[(size_t)row] = t.depth[(size_t)parent] + 1;
        t.mask[(size_t)row] = (uint16_t)(t.mask[(size_t)parent] | (1u << row));
        return row;
    };
    const int a = add(20, 0), b = add(21, a), c = add(22, b), d = add(23, b), e = add(30, 0), f = add(31, e), g = add(40, 0);
    validate_gdn_draft_tree(t);
    const auto never = [](int, int, const SpecNodeLaw&, int&) -> bool { throw std::logic_error("unexpected sampled child"); };
    const auto walk = [&](const std::vector<int>& sel, const std::set<int>& eos = {}) {
        return spec_tree_verify(t, nullptr, [&](int row) { return sel[(size_t)row]; }, never, eos);
    };
    {
        std::vector<int> sel(8, 99);
        sel[0] = 20;
        sel[(size_t)a] = 21;
        sel[(size_t)b] = 23;
        sel[(size_t)d] = 55;
        const SpecTreeVerdict v = walk(sel);
        check(v.fb.num_accepted == 3 && v.fb.accepted_nodes[1] == a && v.fb.accepted_nodes[2] == b && v.fb.accepted_nodes[3] == d && v.bonus == 55,
              "tree: the walk follows the fan leaf the target selected");
        const GdnTreePath route = gdn_tree_path(t, d);
        check(route.n == 4 && route.rows[0] == 0 && route.rows[3] == d, "tree: commit path is root first");
        (void)c;
    }
    {
        std::vector<int> sel(8, 99);
        sel[0] = 30;
        sel[(size_t)e] = 31;
        sel[(size_t)f] = 9;
        const SpecTreeVerdict v = walk(sel);
        check(v.fb.num_accepted == 2 && v.fb.accepted_nodes[1] == e && v.fb.accepted_nodes[2] == f && v.bonus == 9,
              "tree: a restart chain is accepted from the root");
    }
    {
        std::vector<int> sel(8, 99);
        sel[0] = 40;
        sel[(size_t)g] = 3;
        const SpecTreeVerdict v = walk(sel);
        check(v.fb.num_accepted == 1 && v.fb.accepted_nodes[1] == g && v.bonus == 3, "tree: a root leaf is accepted");
    }
    {
        const SpecTreeVerdict v = walk(std::vector<int>(8, 99));
        check(v.fb.num_accepted == 0 && v.bonus == 99, "tree: no child holds the token, the bonus is the root selection");
    }
    {
        std::vector<int> sel(8, 99);
        sel[0] = 20;
        sel[(size_t)a] = 21;
        const SpecTreeVerdict v = walk(sel, {20});
        check(v.fb.num_accepted == 0 && v.bonus == 20, "tree: EOS ends the walk even when a child holds it");
    }
    {
        // Two sampled children of one node are refused.
        const int ids[2] = {20, 30};
        const float probs[2] = {0.5f, 0.5f};
        SpecNodeLaw laws[kMaxDraftNodes];
        laws[a] = {ids, probs, 2};
        laws[e] = {ids, probs, 2};
        check(throws([&] {
                  spec_tree_verify(t, laws, [](int) { return 0; }, [](int, int, const SpecNodeLaw&, int&) { return false; }, {});
              }),
              "tree: two sampled children at one node fail closed");
    }
    {
        // A shape a GDN walk cannot run (fork below the root that continues) is refused before any selection.
        DraftTree bad = t;
        const int row = ++bad.num_draft;
        bad.tokens[(size_t)row] = 24;
        bad.parent[(size_t)row] = c;
        bad.depth[(size_t)row] = bad.depth[(size_t)c] + 1;
        bad.mask[(size_t)row] = (uint16_t)(bad.mask[(size_t)c] | (1u << row));
        int calls = 0;
        check(throws([&] { spec_tree_verify(bad, nullptr, [&](int) { ++calls; return 0; }, never, {}); }) && calls == 0,
              "tree: a shape outside the GDN contract fails closed before the walk");
    }
    pass("solospec_verify and spec_tree_verify unit cases");
}

// ---------------------------------------------------------------------------------------------------------------
// One sampled child: the emitted distribution is the target distribution
// ---------------------------------------------------------------------------------------------------------------

constexpr int VD = 10;
#if defined(XE_SOLOSPEC_TRIALS)
constexpr int kTrials = XE_SOLOSPEC_TRIALS;  // -DXE_SOLOSPEC_TRIALS=3000000 for a deeper statistical run
#elif defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
constexpr int kTrials = 40000;  // the sanitizer run checks memory safety; the -O2 run carries the statistics
#else
constexpr int kTrials = 300000;
#endif

static const std::vector<float> kFirst = {2.1f, 1.9f, 0.4f, 1.2f, -0.5f, 0.8f, 1.95f, -1.0f, 0.1f, 1.0f};
static std::vector<float> logits_after(int t1) {
    std::vector<float> l(VD);
    for (int i = 0; i < VD; ++i) l[(size_t)i] = 1.7f * std::sin(0.9f * (float)i + 0.37f * (float)t1) + 0.15f * (float)(i % 3);
    return l;
}

using Joint = std::vector<double>;

static Joint serial_joint(const SamplingParams& p, uint64_t seed) {
    Joint h((size_t)VD * VD, 0.0);
    for (int trial = 0; trial < kTrials; ++trial) {
        SamplingParams ps = p;
        ps.seed = seed * 1000003ULL + (uint64_t)trial;
        ReferenceSampler r(ps, {3});
        const int t1 = r.sample_one(kFirst.data(), VD, ps);
        const auto l2 = logits_after(t1);
        const int t2 = r.sample_one(l2.data(), VD, ps);
        h[(size_t)t1 * VD + (size_t)t2] += 1.0;
    }
    return h;
}

// Each trial verifies a tree: one child of the root drawn from the draft law, two fixed children, and under every
// child the argmax of its own row. honest = false reports a uniform law for a draft drawn from a skewed one.
static Joint tree_joint(const SamplingParams& p, uint64_t seed, bool honest) {
    Joint h((size_t)VD * VD, 0.0);
    const int q_ids[5] = {1, 4, 6, 7, 9};
    const float q_true[5] = {0.35f, 0.25f, 0.2f, 0.15f, 0.05f};
    const float q_flat[5] = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f};
    std::mt19937_64 draft_rng(seed ^ 0xA5A5A5A5ULL);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (int trial = 0; trial < kTrials; ++trial) {
        SamplingParams ps = p;
        ps.seed = seed * 7919ULL + (uint64_t)trial;
        Sampler r(ps, {3});
        int sampled = q_ids[4];
        double u = uni(draft_rng), acc = 0.0;
        for (int i = 0; i < 5; ++i) {
            acc += q_true[i];
            if (u < acc) { sampled = q_ids[i]; break; }
        }
        SpecBranch br[3];
        const int firsts[3] = {sampled, 0, 6};
        for (int b = 0; b < 3; ++b) {
            const auto l2 = logits_after(firsts[b]);
            br[b].n = 2;
            br[b].tok = {firsts[b], argmax_row(l2.data(), VD)};
            br[b].p = {0.5f, 0.5f};
        }
        const SpecTree st = fuse_spec_branches(br, 3, kMaxDraftNodes);
        const DraftTree& t = st.tree;
        SpecNodeLaw laws[kMaxDraftNodes];
        std::vector<std::vector<float>> rows((size_t)t.num_draft + 1);
        rows[0] = kFirst;
        for (int i = 1; i <= t.num_draft; ++i) {
            rows[(size_t)i] = logits_after(t.tokens[(size_t)i]);
            if (t.parent[(size_t)i] == 0 && t.tokens[(size_t)i] == sampled) laws[i] = {q_ids, honest ? q_true : q_flat, 5};
        }
        const SpecTreeVerdict v = spec_tree_verify(
            t, laws, [&](int row) { return r.sample_one(rows[(size_t)row].data(), VD, ps); },
            [&](int row, int draft, const SpecNodeLaw& law, int& replacement) {
                return r.verify_draft_token_dist(rows[(size_t)row].data(), VD, draft, law.ids, law.probs, law.n, ps, replacement);
            },
            {});
        int t1 = 0, t2 = 0;
        if (v.fb.num_accepted == 0) {
            t1 = v.bonus;
            const auto l2 = logits_after(t1);
            t2 = r.sample_one(l2.data(), VD, ps);
        } else {
            t1 = t.tokens[(size_t)v.fb.accepted_nodes[1]];
            t2 = v.fb.num_accepted >= 2 ? t.tokens[(size_t)v.fb.accepted_nodes[2]] : v.bonus;
        }
        h[(size_t)t1 * VD + (size_t)t2] += 1.0;
    }
    return h;
}

static double two_sample_chi2(const Joint& a, const Joint& b, int& df) {
    double chi2 = 0.0;
    df = -1;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] + b[i] < 20.0) continue;
        chi2 += (a[i] - b[i]) * (a[i] - b[i]) / (a[i] + b[i]);
        ++df;
    }
    return chi2;
}

// 99.9% chi-square quantile, Wilson-Hilferty.
static double chi2_limit(int df) {
    const double z = 3.09, k = (double)df;
    return k * std::pow(1.0 - 2.0 / (9.0 * k) + z * std::sqrt(2.0 / (9.0 * k)), 3.0);
}

static void test_sampled_child_distribution() {
    std::vector<std::pair<std::string, SamplingParams>> cases;
    SamplingParams sp;
    sp.temperature = 1.0f;
    cases.emplace_back("T=1.0", sp);
    sp.top_k = 5;
    cases.emplace_back("T=1.0 top_k=5", sp);
    sp.top_k = 0;
    sp.temperature = 0.7f;
    sp.top_p = 0.9f;
    cases.emplace_back("T=0.7 top_p=0.9", sp);
    uint64_t seed = 11;
    for (const auto& [name, params] : cases) {
        const Joint serial = serial_joint(params, seed);
        int df = 0;
        const double fair = two_sample_chi2(serial, tree_joint(params, seed + 1, /*honest=*/true), df);
        const bool ok = df > 0 && fair <= chi2_limit(df);
        check(ok, "sampled child keeps the target distribution, " + name);
        std::printf("[%s] sampled child + fixed children keep the target law, %s (chi2 %.1f, df %d, limit %.1f, %d trials)\n",
                    ok ? "PASS" : "FAIL", name.c_str(), fair, df, chi2_limit(df), kTrials);
        const double biased = two_sample_chi2(serial, tree_joint(params, seed + 2, /*honest=*/false), df);
        const bool seen = df > 0 && biased > chi2_limit(df);
        check(seen, "control with a misreported draft law is detected, " + name);
        std::printf("[%s] control: a misreported draft law fails the same test, %s (chi2 %.1f, limit %.1f)\n",
                    seen ? "PASS" : "FAIL", name.c_str(), biased, chi2_limit(df));
        seed += 10;
    }
    // Greedy with a sampled child is serial greedy: the Leviathan step degenerates to an argmax compare.
    {
        SamplingParams greedy;
        greedy.temperature = 0.0f;
        Sampler r(greedy, {3});
        const int ids[1] = {0};
        const float probs[1] = {1.0f};
        DraftTree t;
        t.parent[0] = -1;
        t.mask[0] = 1u;
        t.num_draft = 1;
        t.tokens[1] = argmax_row(kFirst.data(), VD);
        t.parent[1] = 0;
        t.depth[1] = 1;
        t.mask[1] = 3u;
        SpecNodeLaw laws[kMaxDraftNodes];
        laws[1] = {ids, probs, 1};
        const auto l2 = logits_after(t.tokens[1]);
        const SpecTreeVerdict v = spec_tree_verify(
            t, laws, [&](int row) { return r.sample_one(row == 0 ? kFirst.data() : l2.data(), VD, greedy); },
            [&](int row, int draft, const SpecNodeLaw& law, int& replacement) {
                return r.verify_draft_token_dist(row == 0 ? kFirst.data() : l2.data(), VD, draft, law.ids, law.probs, law.n, greedy, replacement);
            },
            {});
        check(v.fb.num_accepted == 1 && v.bonus == argmax_row(l2.data(), VD), "greedy tree with a sampled child equals serial greedy");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Fuse shape
// ---------------------------------------------------------------------------------------------------------------

static SpecBranch branch(std::initializer_list<int> toks, float p, uint8_t tag = 0) {
    SpecBranch b;
    for (const int tok : toks) {
        b.tok[(size_t)b.n] = tok;
        b.p[(size_t)b.n] = p;
        b.tag[(size_t)b.n] = tag;
        ++b.n;
    }
    return b;
}

static void test_fuse() {
    {
        const SpecBranch one[1] = {branch({1, 2, 3, 4}, 0.9f, 7)};
        const SpecTree st = fuse_spec_branches(one, 1, kMaxDraftNodes);
        bool chain = st.tree.num_draft == 4;
        for (int i = 1; i <= 4 && chain; ++i) chain = st.tree.tokens[(size_t)i] == i && st.tree.parent[(size_t)i] == i - 1 && st.tag[(size_t)i] == 7;
        check(chain, "fuse: one branch is its chain, tags kept");
        check(st.tree.mask[4] == 0x1Fu && std::fabs(st.tree.score[4] - 0.6561f) < 1e-5f, "fuse: ancestor mask and reach of the deepest row");
    }
    {
        // Shared prefix, then two long tails: below the root only one chain may continue.
        const SpecBranch two[2] = {branch({1, 2, 3, 4, 5}, 0.9f), branch({1, 2, 8, 9}, 0.5f)};
        const SpecTree st = fuse_spec_branches(two, 2, kMaxDraftNodes);
        bool has8 = false;
        for (int i = 1; i <= st.tree.num_draft; ++i) has8 = has8 || st.tree.tokens[(size_t)i] == 8;
        check(st.tree.num_draft == 5 && !has8, "fuse: a mid-chain fork keeps the chain with more reach");
    }
    {
        // Shared prefix, then two leaves: a fan keeps both.
        const SpecBranch two[2] = {branch({1, 2, 3}, 0.8f), branch({1, 2, 8}, 0.8f)};
        const SpecTree st = fuse_spec_branches(two, 2, kMaxDraftNodes);
        check(st.tree.num_draft == 4 && st.tree.parent[3] == 2 && st.tree.parent[4] == 2, "fuse: a fork into leaves is a fan");
    }
    {
        // Forks at the root restart: both chains survive whole.
        const SpecBranch two[2] = {branch({1, 2, 3}, 0.9f), branch({7, 8, 9}, 0.6f)};
        const SpecTree st = fuse_spec_branches(two, 2, kMaxDraftNodes);
        check(st.tree.num_draft == 6 && st.tree.parent[1] == 0 && st.tree.parent[4] == 0 && st.tree.tokens[4] == 7,
              "fuse: branches that differ at the first token restart at the root");
        const SpecTree cut = fuse_spec_branches(two, 2, 5);
        check(cut.tree.num_draft == 4 && cut.tree.tokens[4] == 7 && cut.tree.parent[4] == 0, "fuse: the row budget keeps the rows with the largest reach");
    }
    check(throws([] { fuse_spec_branches(nullptr, 1, 16); }), "fuse: a null branch list fails closed");
    check(throws([] { const SpecBranch b[1] = {branch({1}, 0.5f)}; fuse_spec_branches(b, 1, 17); }), "fuse: more than 16 rows fail closed");
    check(throws([] { const SpecBranch b[1] = {branch({-1}, 0.5f)}; fuse_spec_branches(b, 1, 16); }), "fuse: a negative token fails closed");
    check(throws([] { const SpecBranch b[1] = {branch({1}, 1.5f)}; fuse_spec_branches(b, 1, 16); }), "fuse: an estimate above 1 fails closed");
    check(throws([] { const SpecBranch b[1] = {branch({1}, std::nanf(""))}; fuse_spec_branches(b, 1, 16); }), "fuse: a NaN estimate fails closed");

    // Random branch sets: every result is a GDN-walkable tree (the fuse validates it and throws otherwise), fits the
    // budget, holds no duplicate sibling, and every root-to-node path is a prefix of some branch.
    std::mt19937_64 rng(2026);
    bool ok = true;
    for (int iter = 0; iter < 4000 && ok; ++iter) {
        SpecBranch br[6];
        const int nb = 1 + (int)(rng() % 6);
        for (int b = 0; b < nb; ++b) {
            br[b].n = (int)(rng() % 16);
            for (int i = 0; i < br[b].n; ++i) {
                br[b].tok[(size_t)i] = (int)(rng() % 3);  // a tiny alphabet forces shared prefixes
                br[b].p[(size_t)i] = (float)(rng() % 101) / 100.0f;
            }
        }
        const int max_rows = 1 + (int)(rng() % 16);
        const SpecTree st = fuse_spec_branches(br, nb, max_rows);
        const DraftTree& t = st.tree;
        ok = ok && t.num_draft <= max_rows - 1;
        for (int i = 1; i <= t.num_draft && ok; ++i) {
            for (int j = i + 1; j <= t.num_draft; ++j) {
                ok = ok && !(t.parent[(size_t)i] == t.parent[(size_t)j] && t.tokens[(size_t)i] == t.tokens[(size_t)j]);
            }
            ok = ok && t.score[(size_t)i] <= t.score[(size_t)t.parent[(size_t)i]] + 1e-6f;
            const GdnTreePath route = gdn_tree_path(t, i);
            bool prefix = false;
            for (int b = 0; b < nb && !prefix; ++b) {
                prefix = br[b].n >= route.n - 1;
                for (int d = 1; d < route.n && prefix; ++d) prefix = br[b].tok[(size_t)d - 1] == t.tokens[(size_t)route.rows[(size_t)d]];
            }
            ok = ok && prefix;
        }
    }
    check(ok, "fuse: 4000 random branch sets give valid, budgeted, duplicate-free trees");
    pass("fuse_spec_branches shape, budget and fail-closed cases");
}

// ---------------------------------------------------------------------------------------------------------------
// Drafter, cost model, command line
// ---------------------------------------------------------------------------------------------------------------

static void test_drafter() {
    check(SoloSpecDrafter::table_bytes() == (12u << 20), "echo memory is 12 MiB of host RAM");
    check(kSoloSpecMaxDraft == 15 && kSoloSpecDefaultDraft == 7, "draft depth limits: 15 fills the exact rows, 7 the default decode batch");
    {
        // A periodic prompt is drafted from the first round, to the full depth.
        std::vector<int> prompt;
        for (int rep = 0; rep < 6; ++rep) {
            for (const int tok : {11, 12, 13, 14, 15}) prompt.push_back(tok);
        }
        SoloSpecDrafter solo(15, /*adaptive=*/false, /*sampled=*/false);
        solo.ingest_prompt(prompt.data(), (int)prompt.size());
        const SoloDraft d = solo.propose(15);
        bool periodic = d.tree.num_draft == 15;
        for (int i = 1; i <= d.tree.num_draft && periodic; ++i) periodic = d.tree.tokens[(size_t)i] == 11 + (i - 1) % 5;
        check(periodic, "drafter: a repeating prompt is continued for 15 tokens");
        const SoloDraft again = solo.propose(15);
        check(again.tree.num_draft == d.tree.num_draft && again.tree.tokens == d.tree.tokens, "drafter: propose reads history only and changes nothing");
        check(solo.propose(4).tree.num_draft == 4 && solo.propose(0).tree.num_draft == 0, "drafter: the caller's cap bounds the draft");
        validate_gdn_draft_tree(d.tree);
    }
    {
        // Only the prompt tail is indexed.
        std::vector<int> prompt((size_t)kSoloSpecPromptWindow + 300, 7);
        for (int i = 0; i < 200; i += 2) prompt[(size_t)i] = 8 + i;  // a pattern only before the window
        prompt.back() = 8;
        SoloSpecDrafter solo(7, false, false);
        solo.ingest_prompt(prompt.data(), (int)prompt.size());
        check(solo.propose(7).tree.num_draft == 0, "drafter: tokens before the prompt window are not indexed");
    }
    {
        // The carry: the target's token on the row after a rejection becomes the first draft when the memory has
        // nothing for the new context.
        SoloSpecDrafter solo(7, false, false);
        const int prompt[4] = {1, 2, 3, 4};
        solo.ingest_prompt(prompt, 4);
        const int drafts[2] = {50, 51};
        const SoloDraft d = SoloSpecDrafter::foreign_chain(drafts, 2);
        const int row_argmax[3] = {60, 70, 71};  // row 0 rejects 50 with 60; row 1 ran after 50 and answered 70
        solo.observe_chain(d, row_argmax, 0, 60, false);
        const SoloDraft next = solo.propose(7);
        check(next.tree.num_draft >= 1 && next.tree.tokens[1] == 70 && next.tag[1] == SoloSpecDrafter::kCarryClass,
              "drafter: the carry is the first draft after a rejection");
        check(solo.generated() == 1 && solo.rounds() == 0, "drafter: a foreign chain is learned from but is not a SoloSpec round");
        solo.observe_step(88, 88);
        check(solo.propose(7).tree.num_draft == 0 || solo.propose(7).tag[1] != SoloSpecDrafter::kCarryClass,
              "drafter: the carry lasts one round");
    }
    {
        // Rejected rows teach the memory: the answer for a context the stream never committed is drafted later.
        SoloSpecDrafter solo(7, false, false);
        const int prompt[3] = {1, 2, 3};
        solo.ingest_prompt(prompt, 3);
        const int drafts[3] = {40, 41, 42};
        const SoloDraft d = SoloSpecDrafter::foreign_chain(drafts, 3);
        const int row_argmax[4] = {9, 41, 45, 46};  // 40 is rejected; after "40 41" the target said 45
        solo.observe_chain(d, row_argmax, 0, 9, false);
        solo.observe_step(40, 40);
        solo.observe_step(41, 41);
        const SoloDraft next = solo.propose(7);
        check(next.tree.num_draft >= 1 && next.tree.tokens[1] == 45, "drafter: a rejected row's answer is drafted when its context returns");
    }
    {
        // Adaptive depth: unpredictable text stops the drafting, predictable text restarts it. Serial steps grade
        // the memory too, so the estimate cannot freeze while nothing is drafted.
        SoloSpecDrafter solo(7, /*adaptive=*/true, false);
        const int prompt[2] = {1, 2};
        solo.ingest_prompt(prompt, 2);
        std::mt19937_64 rng(5);
        for (int i = 0; i < 400; ++i) {
            const int tok = 6 + (int)(rng() % 12);  // a small alphabet: contexts repeat, their answers do not
            solo.observe_step(tok, tok);
            solo.observe_ms(1, 8.0);
        }
        check(solo.propose(7).tree.num_draft == 0, "drafter: adaptive depth stops drafting on unpredictable text");
        for (int i = 0; i < 400; ++i) {
            const int tok = 30 + i % 4;
            solo.observe_step(tok, tok);
            solo.observe_ms(1, 8.0);
        }
        check(solo.propose(7).tree.num_draft == 7, "drafter: adaptive depth resumes on predictable text without a drafted round");
    }
    {
        // The adaptive rule verifies only the listed draft counts.
        SoloSpecDrafter solo(15, true, false);
        std::vector<int> prompt;
        for (int rep = 0; rep < 12; ++rep) {
            for (const int tok : {21, 22, 23}) prompt.push_back(tok);
        }
        solo.ingest_prompt(prompt.data(), (int)prompt.size());
        bool listed = true;
        for (int cap = 1; cap <= 15; ++cap) {
            const int n = solo.propose(cap).tree.num_draft;
            listed = listed && n <= cap && (n == 0 || ((SoloSpecDrafter::kCandidates >> n) & 1u));
        }
        check(listed, "drafter: adaptive rounds verify 1, 2, 3, 5, 7, 9, 11, 13 or 15 drafts");
    }
    {
        // A more expensive alternative step raises the bar; a cheaper serial step lowers it.
        SoloSpecDrafter solo(7, true, /*sampled=*/true);
        const int prompt[3] = {1, 2, 3};
        solo.ingest_prompt(prompt, 3);
        for (int i = 0; i < 60; ++i) {
            const int tok = 30 + i % 3;
            solo.observe_step(tok, tok);
            solo.observe_ms(1, 8.0);
        }
        const int base = solo.propose(7).tree.num_draft;
        for (int i = 0; i < 8; ++i) solo.observe_alt(40, 8.0);  // an alternative that emits 5 tokens per ms
        check(base > 0 && solo.propose(7).tree.num_draft == 0, "drafter: a faster alternative round wins the step");
    }
    {
        // A tree proposal holds the chain's first token and alternatives, inside the row budget.
        SoloSpecDrafter solo(7, false, true);
        std::vector<int> prompt = {1, 2, 3, 4, 9, 2, 3, 5, 9, 3, 6, 1, 2, 3};
        solo.ingest_prompt(prompt.data(), (int)prompt.size());
        const SoloDraft chain = solo.propose(7);
        const SoloDraft tree = solo.propose_tree(7, 8);
        validate_gdn_draft_tree(tree.tree);
        int roots = 0;
        for (int i = 1; i <= tree.tree.num_draft; ++i) roots += tree.tree.parent[(size_t)i] == 0;
        check(chain.tree.num_draft >= 1 && tree.tree.num_draft <= 7 && roots >= 2 && tree.tree.tokens[1] == chain.tree.tokens[1],
              "drafter: a tree proposal starts with the chain's first token and adds alternatives");
    }
    {
        SoloSpecCost cost;
        check(!cost.calibrated() && cost.ms(1) == 1.0 && std::fabs(cost.ms(8) - (1.0 + 7 * SoloSpecCost::kRowRatio)) < 1e-12,
              "cost: the prior is one serial step plus 8.6% per row");
        for (int i = 0; i < 3; ++i) cost.observe(1, 10.0);
        check(cost.calibrated() && cost.ms(1) == 10.0 && std::fabs(cost.ms(8) - 10.0 * (1.0 + 7 * SoloSpecCost::kRowRatio)) < 1e-9,
              "cost: one measured row count scales the prior shape");
        for (int i = 0; i < 3; ++i) cost.observe(8, 24.0);
        check(std::fabs(cost.ms(4) - (10.0 + 14.0 * 3.0 / 7.0)) < 1e-9, "cost: unmeasured row counts interpolate between measured ones");
        cost.observe(8, 500.0);  // one recorded-graph round
        check(std::fabs(cost.ms(8) - 24.0) < 1e-9, "cost: one slow round does not move a row count");
        cost.observe(0, 5.0);
        cost.observe(17, 5.0);
        cost.observe(4, std::nan(""));
        cost.observe(4, -1.0);
        check(std::fabs(cost.ms(4) - (10.0 + 14.0 * 3.0 / 7.0)) < 1e-9, "cost: invalid samples are ignored");
    }
    pass("drafter, carry, adaptive depth and cost model");
}

static void test_cli() {
    SoloSpecCli ok;
    ok.flag = true;
    ok.qwen4_moe = true;
    {
        const SoloSpecPlan p = resolve_solospec(ok, nullptr, nullptr);
        check(p.on() && p.k == kSoloSpecDefaultDraft && p.adaptive, "--solospec alone: depth 7, adaptive");
    }
    {
        SoloSpecCli c = ok;
        c.k_set = true;
        c.k = 15;
        check(resolve_solospec(c, nullptr, "0").k == 15 && !resolve_solospec(c, nullptr, "0").adaptive, "--solospec-k 15 with XE_SOLOSPEC_ADAPTIVE_K=0");
        c.k = 1;
        check(resolve_solospec(c, "", "").k == 1, "empty environment values keep the defaults");
    }
    check(!resolve_solospec(SoloSpecCli{}, nullptr, nullptr).on(), "off without the flag");
    check(!resolve_solospec(ok, "0", nullptr).on(), "XE_SOLOSPEC=0 rolls the flag back");
    {
        SoloSpecCli env_only;
        env_only.qwen4_moe = true;
        check(resolve_solospec(env_only, "1", nullptr).on(), "XE_SOLOSPEC=1 turns it on without the flag");
        env_only.qwen4_moe = false;
        check(throws([&] { resolve_solospec(env_only, "1", nullptr); }), "XE_SOLOSPEC=1 on another model family fails closed");
    }
    const auto rejects = [&](const char* what, const std::function<void(SoloSpecCli&)>& edit, const char* env_on = nullptr,
                             const char* env_adaptive = nullptr) {
        SoloSpecCli c = ok;
        edit(c);
        check(throws([&] { resolve_solospec(c, env_on, env_adaptive); }), std::string("fails closed: ") + what);
    };
    rejects("--solospec-k 0", [](SoloSpecCli& c) { c.k_set = true; c.k = 0; });
    rejects("--solospec-k 16", [](SoloSpecCli& c) { c.k_set = true; c.k = 16; });
    rejects("--solospec-k -3", [](SoloSpecCli& c) { c.k_set = true; c.k = -3; });
    rejects("--solospec-k without --solospec", [](SoloSpecCli& c) { c.flag = false; c.k_set = true; c.k = 7; });
    rejects("a model that is not Qwen4 MoE", [](SoloSpecCli& c) { c.qwen4_moe = false; });
    rejects("--dflash", [](SoloSpecCli& c) { c.dflash = true; });
    rejects("--pp", [](SoloSpecCli& c) { c.pipeline = true; });
    rejects("--loop", [](SoloSpecCli& c) { c.loop = true; });
    rejects("serve with --max-concurrent > 1", [](SoloSpecCli& c) { c.multi_slot = true; });
    rejects("XE_SOLOSPEC=yes", [](SoloSpecCli&) {}, "yes");
    rejects("XE_SOLOSPEC=2", [](SoloSpecCli&) {}, "2");
    rejects("XE_SOLOSPEC=' 1'", [](SoloSpecCli&) {}, " 1");
    rejects("XE_SOLOSPEC_ADAPTIVE_K=off", [](SoloSpecCli&) {}, nullptr, "off");
    // A rollback never hides an invalid command line.
    rejects("--dflash under XE_SOLOSPEC=0", [](SoloSpecCli& c) { c.dflash = true; }, "0");
    rejects("--solospec-k 99 under XE_SOLOSPEC=0", [](SoloSpecCli& c) { c.k_set = true; c.k = 99; }, "0");
    check(throws([] { resolve_solospec(SoloSpecCli{}, "maybe", nullptr); }), "fails closed: a bad XE_SOLOSPEC without the flag");
    pass("command-line and environment rules fail closed");
}

int main() {
    test_cli();
    test_verify_units();
    test_fuse();
    test_drafter();
    test_chain_sessions();
    test_controls();
    test_tree_sessions();
    test_sampled_child_distribution();
    std::printf("%s: %d checks, %d failed\n", g_failed == 0 ? "ALL PASS" : "FAILED", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
