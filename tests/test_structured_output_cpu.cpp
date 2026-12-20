// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/json_mini.hpp"
#include "../src/sampler.hpp"
#include "../src/structured_output.hpp"
#include "../src/tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <latch>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace xe2;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
        ++g_failed;
    }
}

void pass(const std::string& name) {
    std::printf("[PASS] %s\n", name.c_str());
    ++g_passed;
}

bool logits_bit_identical(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Build a synthetic BPE tokenizer with ~2,048 tokens covering JSON punctuation, keys, numbers,
// string bodies, closing-quote suffixes, escapes, reasoning delimiters, and special EOS ids.
void build_rich_tokenizer(Tokenizer& tok, int permute_offset, int& eos_id, int& think_end_id) {
    const auto dir = std::filesystem::temp_directory_path() /
                     ("xe-struct-cpu-" + std::to_string(getpid()) + "-" + std::to_string(permute_offset));
    std::filesystem::create_directories(dir);

    std::vector<std::string> pieces = {
        "{", "}", "[", "]", ":", ",", "\"", " ", "\n", "true", "false", "null",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "-", ".", "e+",
        "\"tool\":", "\"args\":", "\"mode\":", "\"items\":", "\"note\":",
        "\"search\"", "\"fetch\"", "\"left\"", "\"right\"", "\"both\"",
        "\"alpha", "beta", "gamma", "delta", "epsilon",
        "\",", "\"}", "\"]", "hello\",", "world\"}", "\\u0041", "\\n", "\\\"",
        "</think>{", "</think>garbage", "</th", "ink>{"
    };
    // Pad out to 2,040 realistic identifier/string-body subwords so mask walks exercise a multi-thousand-node trie.
    for (int i = 0; (int)pieces.size() < 2040; ++i) {
        pieces.push_back("tok_" + std::to_string(i));
    }

    std::ostringstream oss;
    oss << "{\"model\":{\"type\":\"BPE\",\"vocab\":{";
    const int n = (int)pieces.size();
    for (int i = 0; i < n; ++i) {
        const int id = (i + permute_offset) % n;
        if (i > 0) oss << ",";
        oss << json_escape(pieces[(size_t)i]) << ":" << id;
    }
    think_end_id = n;
    eos_id = n + 1;
    oss << "},\"merges\":[]},\"added_tokens\":["
        << "{\"id\":" << think_end_id << ",\"content\":\"</think>\",\"special\":true},"
        << "{\"id\":" << eos_id << ",\"content\":\"<eos>\",\"special\":true}"
        << "]}";

    {
        std::ofstream out(dir / "tokenizer.json");
        out << oss.str();
    }
    const bool ok = tok.load(dir.string());
    std::filesystem::remove_all(dir);
    check(ok, "load synthetic BPE tokenizer");
}

std::vector<float> make_base_logits(size_t n, uint32_t seed) {
    std::vector<float> row(n);
    uint32_t x = seed ? seed : 1u;
    for (size_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        row[i] = static_cast<float>(static_cast<int>(x % 2001u) - 1000) * 0.01f;
    }
    return row;
}

struct TrajectoryResult {
    std::vector<std::vector<float>> masks;
    std::vector<std::vector<int>> forced_runs;
    bool completed = false;
};

TrajectoryResult run_trajectory(const StructuredConstraintSpec& spec,
                                const Tokenizer& tok,
                                const std::shared_ptr<const StructuredVocabulary>& vocab,
                                int eos_id,
                                const std::vector<std::string>& token_pieces) {
    TrajectoryResult res;
    const std::set<int> eos{eos_id};
    StructuredOutput out(spec, tok, vocab, /*starts_in_thinking=*/false);
    const size_t V = tok.vocab_size();

    for (size_t step = 0; step < token_pieces.size(); ++step) {
        res.forced_runs.push_back(out.probe_forced_run(8, eos));
        std::vector<float> logits = make_base_logits(V, static_cast<uint32_t>(100 + step));
        out.mask(logits.data(), static_cast<int>(V), eos);
        const int tid = tok.token_to_id(token_pieces[step]);
        check(tid >= 0, "lookup token id for piece " + token_pieces[step]);
        check(tid >= 0 && std::isfinite(logits[(size_t)tid]),
              "expected piece allowed at step " + std::to_string(step) + ": " + token_pieces[step]);
        res.masks.push_back(std::move(logits));
        out.accept(tid);
    }

    // Final mask after document completion (EOS allowed).
    std::vector<float> end_logits = make_base_logits(V, 999u);
    out.mask(end_logits.data(), static_cast<int>(V), eos);
    res.masks.push_back(std::move(end_logits));
    res.completed = out.complete();
    return res;
}

void test_grammar_and_mask_cache_reuse() {
    const int before = g_failed;
    Tokenizer tok;
    int eos_id = -1, think_end_id = -1;
    build_rich_tokenizer(tok, /*permute_offset=*/0, eos_id, think_end_id);
    const auto vocab = build_structured_vocabulary(tok);

    // 1. json_object and canonicalized json_schema share the same compiled JsonGrammar across requests.
    const auto obj1 = parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_object"}})"));
    const auto obj2 = parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_object"}})"));
    check(obj1.grammar != nullptr && obj1.grammar.get() == obj2.grammar.get(),
          "json_object requests share one JsonGrammar");

    const std::string body_a = R"({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "tool_req_a",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "args": {
                            "type": "object",
                            "properties": {
                                "items": {"type": "array", "items": {"type": "integer"}},
                                "mode": {"oneOf": [{"enum": ["left", "both"]}, {"enum": ["right", "both"]}]},
                                "note": {"type": "string"}
                            },
                            "required": ["items", "mode", "note"],
                            "additionalProperties": false
                        },
                        "tool": {"enum": ["search", "fetch"]}
                    },
                    "required": ["tool", "args"],
                    "additionalProperties": false
                }
            }
        }
    })";
    // Same schema with shuffled JSON object key ordering and a different wrapper name.
    const std::string body_b = R"({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "tool_req_b",
                "schema": {
                    "additionalProperties": false,
                    "required": ["tool", "args"],
                    "properties": {
                        "tool": {"enum": ["search", "fetch"]},
                        "args": {
                            "additionalProperties": false,
                            "required": ["items", "mode", "note"],
                            "properties": {
                                "note": {"type": "string"},
                                "mode": {"oneOf": [{"enum": ["left", "both"]}, {"enum": ["right", "both"]}]},
                                "items": {"items": {"type": "integer"}, "type": "array"}
                            },
                            "type": "object"
                        }
                    },
                    "type": "object"
                }
            }
        }
    })";

    const auto spec_a = parse_response_format(JsonParser::parse(body_a));
    const auto spec_b = parse_response_format(JsonParser::parse(body_b));
    check(spec_a.grammar != nullptr && spec_a.grammar.get() == spec_b.grammar.get(),
          "canonical json_schema requests share the exact same JsonGrammar");

    const std::vector<std::string> pieces = {
        "{", "\"args\":", "{", "\"items\":", "[", "1", ",", "2", "]", ",",
        "\"mode\":", "\"left\"", ",", "\"note\":", "\"alpha", "beta", "world\"}", ",",
        "\"tool\":", "\"search\"", "}"
    };

    const auto r1 = run_trajectory(spec_a, tok, vocab, eos_id, pieces);
    check(r1.completed, "first trajectory completes valid schema document");
    const auto st1 = grammar_cache_stats(spec_a);
    check(st1.dfa_states > 2 && st1.cached_masks > 0 && st1.mask_misses > 0,
          "first request populates shared DFA and CachedMask table");

    // 2. Second request through spec_b hits 100% cached masks (zero new vocab-trie walks) and is bit-identical.
    const auto t0 = std::chrono::steady_clock::now();
    const auto r2 = run_trajectory(spec_b, tok, vocab, eos_id, pieces);
    const double hot_us_per_step =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
        static_cast<double>(r2.masks.size());
    const auto st2 = grammar_cache_stats(spec_b);

    check(r2.completed, "second trajectory completes valid schema document");
    check(st2.mask_misses == st1.mask_misses,
          "second request incurs 0 new mask_cache misses (" + std::to_string(st2.mask_misses) +
          " vs " + std::to_string(st1.mask_misses) + ")");
    check(st2.mask_hits > st1.mask_hits, "second request increments shared mask_cache hits");
    check(r1.masks.size() == r2.masks.size(), "mask step counts match");
    for (size_t i = 0; i < r1.masks.size(); ++i) {
        check(logits_bit_identical(r1.masks[i], r2.masks[i]),
              "bit-identical logits mask on warm request at step " + std::to_string(i));
    }
    check(r1.forced_runs == r2.forced_runs, "bit-identical probe_forced_run tokens on warm request");
    std::printf("  [info] shared CachedMask warm trajectory: %.2f us/mask across %zu states (0 misses)\n",
                hot_us_per_step, r2.masks.size());

    if (g_failed == before) pass("cross-request JsonGrammar, DFA, CachedMask & ForcedSummary reuse");
}

void test_multithreaded_concurrent_mask_parity() {
    const int before = g_failed;
    Tokenizer tok;
    int eos_id = -1, think_end_id = -1;
    build_rich_tokenizer(tok, /*permute_offset=*/0, eos_id, think_end_id);
    const auto vocab = build_structured_vocabulary(tok);

    // Distinct schema so all worker threads race on a completely cold JsonGrammar simultaneously,
    // including status==2 terminal document validation where per-request `text` differs across threads.
    const std::string cold_schema_body = R"({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "concurrent_cold_race",
                "strict": true,
                "schema": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "mode": {"const": "left"},
                                "note": {"type": "string"},
                                "tool": {"const": "search"}
                            },
                            "required": ["mode", "note", "tool"],
                            "additionalProperties": false
                        },
                        {
                            "type": "object",
                            "properties": {
                                "mode": {"const": "right"},
                                "note": {"type": "string"},
                                "tool": {"const": "fetch"}
                            },
                            "required": ["mode", "note", "tool"],
                            "additionalProperties": false
                        }
                    ]
                }
            }
        }
    })";

    const std::vector<std::string> left_pieces = {
        "{", "\"mode\":", "\"left\"", ",", "\"note\":", "\"alpha", "gamma", "\",", "\"tool\":", "\"search\"", "}"
    };
    const std::vector<std::string> right_pieces = {
        "{", "\"mode\":", "\"right\"", ",", "\"note\":", "\"alpha", "delta", "\",", "\"tool\":", "\"fetch\"", "}"
    };

    // Single-threaded reference on an independent schema copy with an extra unused `$defs` tag so
    // `cold_schema_body` remains completely cold for the multi-threaded race below.
    const std::string ref_schema_body = R"({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "concurrent_ref",
                "strict": true,
                "schema": {
                    "$comment": "single-thread-reference",
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "mode": {"const": "left"},
                                "note": {"type": "string"},
                                "tool": {"const": "search"}
                            },
                            "required": ["mode", "note", "tool"],
                            "additionalProperties": false
                        },
                        {
                            "type": "object",
                            "properties": {
                                "mode": {"const": "right"},
                                "note": {"type": "string"},
                                "tool": {"const": "fetch"}
                            },
                            "required": ["mode", "note", "tool"],
                            "additionalProperties": false
                        }
                    ]
                }
            }
        }
    })";

    const auto ref_spec = parse_response_format(JsonParser::parse(ref_schema_body));
    const auto ref_left = run_trajectory(ref_spec, tok, vocab, eos_id, left_pieces);
    const auto ref_right = run_trajectory(ref_spec, tok, vocab, eos_id, right_pieces);
    check(ref_left.completed && ref_right.completed, "single-threaded reference trajectories complete");

    constexpr int kThreads = 8;
    constexpr int kItersPerThread = 6;
    std::latch start_gate(kThreads);
    std::vector<std::thread> workers;
    std::atomic<int> thread_mismatches{0};
    const JsonGrammar* shared_ptr = nullptr;
    std::mutex ptr_mu;

    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            const JsonVal parsed = JsonParser::parse(cold_schema_body);
            start_gate.arrive_and_wait();
            const auto spec = parse_response_format(parsed);
            {
                std::lock_guard<std::mutex> lk(ptr_mu);
                if (shared_ptr == nullptr) shared_ptr = spec.grammar.get();
                else if (shared_ptr != spec.grammar.get()) ++thread_mismatches;
            }
            for (int iter = 0; iter < kItersPerThread; ++iter) {
                const bool use_left = ((t + iter) % 2 == 0);
                const auto& pieces = use_left ? left_pieces : right_pieces;
                const auto& expected = use_left ? ref_left : ref_right;
                const auto got = run_trajectory(spec, tok, vocab, eos_id, pieces);
                if (!got.completed || got.masks.size() != expected.masks.size() ||
                    got.forced_runs != expected.forced_runs) {
                    ++thread_mismatches;
                    return;
                }
                for (size_t s = 0; s < expected.masks.size(); ++s) {
                    if (!logits_bit_identical(got.masks[s], expected.masks[s])) {
                        ++thread_mismatches;
                        return;
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    check(thread_mismatches.load() == 0,
          "8 concurrent threads x 6 requests produce bit-identical masks & forced runs with zero races");
    if (g_failed == before) pass("multi-threaded concurrent cold/warm mask & oneOf parity");
}

void test_multi_vocabulary_isolation() {
    const int before = g_failed;
    Tokenizer tok_a, tok_b;
    int eos_a = -1, think_a = -1;
    int eos_b = -1, think_b = -1;
    build_rich_tokenizer(tok_a, /*permute_offset=*/0, eos_a, think_a);
    build_rich_tokenizer(tok_b, /*permute_offset=*/137, eos_b, think_b);

    const int brace_a = tok_a.token_to_id("{");
    const int brace_b = tok_b.token_to_id("{");
    check(brace_a >= 0 && brace_b >= 0 && brace_a != brace_b, "permuted tokenizers assign distinct token IDs");

    const auto spec = parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_object"}})"));
    auto vocab_a = build_structured_vocabulary(tok_a);
    auto vocab_b = build_structured_vocabulary(tok_b);

    StructuredOutput out_a(spec, tok_a, vocab_a, false);
    StructuredOutput out_b(spec, tok_b, vocab_b, false);

    std::vector<float> logits_a(tok_a.vocab_size(), 0.0f);
    std::vector<float> logits_b(tok_b.vocab_size(), 0.0f);
    out_a.mask(logits_a.data(), (int)logits_a.size(), {eos_a});
    out_b.mask(logits_b.data(), (int)logits_b.size(), {eos_b});

    for (int id = 0; id < (int)tok_a.vocab_size(); ++id) {
        if (!tok_a.is_special_token(id)) {
            check(std::isfinite(logits_a[(size_t)id]) == out_a.prefix_is_valid(tok_a.decode_token_raw(id, true)),
                  "vocab_a initial mask matches prefix_is_valid at id " + std::to_string(id));
        }
    }
    for (int id = 0; id < (int)tok_b.vocab_size(); ++id) {
        if (!tok_b.is_special_token(id)) {
            check(std::isfinite(logits_b[(size_t)id]) == out_b.prefix_is_valid(tok_b.decode_token_raw(id, true)),
                  "vocab_b initial mask matches prefix_is_valid at id " + std::to_string(id));
        }
    }

    if (g_failed == before) pass("per-StructuredVocabulary cache isolation on shared JsonGrammar");
}

} // namespace

int main() {
    test_grammar_and_mask_cache_reuse();
    test_multithreaded_concurrent_mask_parity();
    test_multi_vocabulary_isolation();
    if (g_failed != 0) {
        std::fprintf(stderr, "test_structured_output_cpu: %d failure(s)\n", g_failed);
        return 1;
    }
    std::printf("test_structured_output_cpu: all %d suite(s) passed\n", g_passed);
    return 0;
}
