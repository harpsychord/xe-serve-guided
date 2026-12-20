// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// CPU unit test for the DeepSeek-V4.1 DSpark draft gate (DsConfGate, ds_conf_gate): no GPU.
//   g++ -std=c++20 -O2 -Wall -Wextra -Isrc tests/test_dsv41_dspark_gate_cpu.cpp src/deepseek_v41_model.cpp
//       src/deepseek_v41_engram.cpp src/l0_runtime.cpp src/safetensors.cpp -lze_loader -lpthread
//
// The gate decides how many draft tokens one step verifies. Every drafted token is still verified by the backbone, so
// the gate cannot change which tokens are accepted: greedy drafting stays token-identical to serial decode.
//   T1 the per-step rule alone drafts exactly what the rule before DsConfGate drafted
//   T2 the cumulative rule: stops on the product, counts the first draft, never drafts more than the step rule alone
//   T3 temperature: one value, a list per position, the last value repeats
//   T4 defaults and fail-closed parsing of XE_DSPARK_CONF_CUM / XE_DSPARK_CONF_TEMP
//   T5 expected verified rows and accepted tokens of both rules on confidences that decay slowly
#include "deepseek_v41_model.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace xe2;

static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) ++g_pass; else { ++g_fail; std::printf("  FAIL %s:%d %s :: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

template <class F>
static bool throws(F&& f) {
    try { f(); } catch (const std::runtime_error&) { return true; }
    return false;
}

// The draft loop of dspark_propose(): the head logit of draft i is read only when the gate needs it.
static int drafted(DsConfGate g, const std::vector<double>& logits) {
    int n = 0;
    for (int i = 0; i < (int)logits.size(); ++i) {
        if (g.active() && g.reads(i) && !g.admit(i, logits[(size_t)i])) break;
        ++n;
    }
    return n;
}

// The rule the engine used before the gate struct: stop at the first draft after the first whose probability is low.
static int drafted_step_rule(float thresh, const std::vector<double>& logits) {
    int n = 0;
    for (int i = 0; i < (int)logits.size(); ++i) {
        if (thresh > 0.0f && i >= 1) {
            const float prob = (float)(1.0 / (1.0 + std::exp(-logits[(size_t)i])));
            if (prob < thresh) break;
        }
        ++n;
    }
    return n;
}

static double logit(double p) { return std::log(p / (1.0 - p)); }

int main() {
    std::mt19937 rng(20261216u);
    std::uniform_real_distribution<double> ud(-4.0, 4.0);

    std::printf("T1 step rule\n");
    {
        bool same = true;
        for (int it = 0; it < 20000; ++it) {
            std::vector<double> lg(5);
            for (double& v : lg) v = ud(rng);
            for (float th : {0.0f, 0.1f, 0.35f, 0.5f, 0.9f}) {
                DsConfGate g;
                g.step_min = th;
                same &= drafted(g, lg) == drafted_step_rule(th, lg);
            }
        }
        CHECK(same, "step rule alone must draft what the old rule drafted");
        DsConfGate g;
        g.step_min = 0.35f;
        CHECK(drafted(g, {-9.0, 3.0, 3.0}) == 3, "the step rule never gates the first draft");
        CHECK(!g.reads(0) && g.reads(1), "the step rule reads the head from the second draft on");
        CHECK(!DsConfGate{}.active(), "no rule: the head is not read");
        // threshold boundary: p == step_min is kept
        DsConfGate h;
        h.step_min = 0.5f;
        CHECK(drafted(h, {0.0, 0.0, -1e-3}) == 2, "p == step_min stays, p below it stops");
    }

    std::printf("T2 cumulative rule\n");
    {
        DsConfGate g;
        g.cum_min = 0.5f;
        CHECK(g.reads(0), "the cumulative rule reads the head of the first draft");
        // p = 0.9 each: products 0.9, 0.81, 0.729, 0.656, 0.590
        CHECK(drafted(g, std::vector<double>(5, logit(0.9))) == 5, "0.9^5 = 0.59 stays above 0.5");
        // p = 0.8 each: 0.8, 0.64, 0.512, 0.41 -> 3 drafts
        CHECK(drafted(g, std::vector<double>(5, logit(0.8))) == 3, "0.8^4 = 0.41 is below 0.5: 3 drafts");
        CHECK(drafted(g, {logit(0.4), 9.0, 9.0}) == 0, "a first draft below the cutoff drafts nothing");
        DsConfGate both;
        both.step_min = 0.35f;
        both.cum_min = 0.3f;
        bool never_more = true, monotone = true;
        for (int it = 0; it < 20000; ++it) {
            std::vector<double> lg(5);
            for (double& v : lg) v = ud(rng);
            DsConfGate step;
            step.step_min = 0.35f;
            never_more &= drafted(both, lg) <= drafted(step, lg);
            int prev = 5;
            for (float cm : {0.05f, 0.2f, 0.5f, 0.8f}) {
                DsConfGate c;
                c.cum_min = cm;
                const int n = drafted(c, lg);
                monotone &= n <= prev;
                prev = n;
            }
        }
        CHECK(never_more, "adding the cumulative rule never drafts more");
        CHECK(monotone, "a higher cutoff never drafts more");
        DsConfGate t;
        t.cum_min = 0.5f;
        t.admit(0, logit(0.9));
        t.admit(1, logit(0.5));
        CHECK(std::fabs(t.cum - 0.45) < 1e-6, "cum is the product of the probabilities so far (%.6f)", t.cum);
    }

    std::printf("T3 temperature\n");
    {
        DsConfGate g;
        g.step_min = 0.6f;
        const std::vector<double> lg = {0.0, logit(0.7), logit(0.7), logit(0.7)};
        CHECK(drafted(g, lg) == 4, "T = 1: p = 0.7 passes 0.6");
        g.temp = {4.0f};   // sigmoid(0.847 / 4) = 0.553
        CHECK(drafted(g, lg) == 1, "T = 4 pulls p to 0.55: stops at the second draft");
        g.temp = {1.0f, 1.0f, 4.0f};   // the last value repeats
        CHECK(drafted(g, lg) == 2, "a per-position list: the third draft is the first cooled one");
        g.temp = {1.0f, 0.25f};
        CHECK(drafted(g, {0.0, logit(0.55), logit(0.55)}) == 3, "T < 1 sharpens: 0.55 becomes 0.69");
    }

    std::printf("T4 variables\n");
    {
        DsConfGate g = ds_conf_gate(true, nullptr, nullptr, nullptr);
        CHECK(g.step_min == 0.15f && g.cum_min == kDsConfCumOffloadDefault && g.cum_min == 0.35f && g.temp.empty(),
              "offloaded experts: step 0.15, cumulative cutoff 0.35");
        g = ds_conf_gate(false, nullptr, nullptr, nullptr);
        CHECK(!g.active(), "resident experts: no gate");
        g = ds_conf_gate(true, "0", nullptr, nullptr);
        CHECK(g.step_min == 0.0f && g.cum_min == 0.35f && g.active(), "XE_DSPARK_CONF=0 turns only the step rule off");
        g = ds_conf_gate(true, nullptr, "0", nullptr);
        CHECK(g.step_min == 0.15f && g.cum_min == 0.0f, "XE_DSPARK_CONF_CUM=0 is the cutoff's rollback");
        g = ds_conf_gate(true, "0", "0", nullptr);
        CHECK(!g.active(), "both 0: no gate");
        g = ds_conf_gate(true, nullptr, "", nullptr);
        CHECK(g.cum_min == 0.35f, "an empty XE_DSPARK_CONF_CUM keeps the offload default");
        g = ds_conf_gate(false, "0.5", "0.25", "1.5,1,0.8");
        CHECK(g.step_min == 0.5f && g.cum_min == 0.25f && g.temp.size() == 3 && g.temp[2] == 0.8f, "all three variables");
        g = ds_conf_gate(false, nullptr, "", "");
        CHECK(!g.active() && g.temp.empty(), "empty variables are unset");
        for (const char* bad : {"x", "-0.1", "1.5", "0.2x", "nan", "inf"})
            CHECK(throws([&] { ds_conf_gate(false, nullptr, bad, nullptr); }), "XE_DSPARK_CONF_CUM='%s' must fail closed", bad);
        for (const char* bad : {"0", "-1", "1,,2", "1,", ",1", "a", "1;2", "inf"})
            CHECK(throws([&] { ds_conf_gate(false, nullptr, nullptr, bad); }), "XE_DSPARK_CONF_TEMP='%s' must fail closed", bad);
    }

    std::printf("T5 rows verified per accepted token (model: draft i is accepted with probability p_i given the ones before)\n");
    {
        // Five drafts at p = 0.45 each. The step rule (0.35) keeps all five; the product after three is 0.09.
        const std::vector<double> lg(5, logit(0.45));
        auto cost = [&](const DsConfGate& g, const char* name) {
            const int k = drafted(g, lg);
            double exp_acc = 0.0, prod = 1.0;
            for (int i = 0; i < k; ++i) { prod *= 0.45; exp_acc += prod; }
            // one step verifies 1 + k rows and yields 1 + accepted tokens
            const double rows_per_tok = (1.0 + k) / (1.0 + exp_acc);
            std::printf("  %-22s drafts %d, expected tokens per step %.3f, rows verified per token %.3f\n", name, k, 1.0 + exp_acc,
                        rows_per_tok);
            return rows_per_tok;
        };
        DsConfGate step;
        step.step_min = 0.35f;
        DsConfGate cum = step;
        cum.cum_min = 0.2f;
        const double a = cost(step, "step 0.35"), b = cost(cum, "step 0.35 + cum 0.20");
        CHECK(drafted(step, lg) == 5 && drafted(cum, lg) == 2, "step rule drafts 5, cumulative cutoff 0.2 drafts 2");
        CHECK(b < a, "the cutoff verifies fewer rows per token (%.3f vs %.3f)", b, a);
    }

    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
