// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Opt-in hard token budget for model reasoning blocks (RFC #24: --thinking-token-budget).
//
// Zero-overhead when disabled (budget < 0 or no single-token close tag).
// When active and the model has emitted `budget` tokens inside a reasoning block without closing it
// naturally, forces the model-family closing token (e.g. `</think>`, `<channel|>`, `<|content_text|>`)
// and transitions to Closed so visible answer / tool-call / JSON generation continues. That happens once,
// except on families whose model may open a new block later (ReasoningBlock::reopens): there every block
// counts toward one budget, and a block opened after the budget is spent is closed right after its open tag.
// Speculative paths (MTP & DFlash-2) call apply_verify() before commit_verify() to guarantee
// token-for-token and KV-state parity (ndiff = 0) with serial decoding.

#include "json_mini.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace xe2 {

// Default wrap-up cue injected right before the closing reasoning tag when a positive thinking budget is hit.
// Pass --thinking-budget-message "" (or "none") / JSON "thinking_budget_message": "" to force-close immediately.
inline constexpr const char* kDefaultThinkingBudgetMessage =
    "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";

inline std::string normalize_thinking_budget_message(const std::string& raw) {
    std::string lower;
    lower.reserve(raw.size());
    for (unsigned char c : raw) lower.push_back(static_cast<char>(std::tolower(c)));
    if (lower == "none" || lower == "off") return "";
    if (lower == "default") return kDefaultThinkingBudgetMessage;
    return raw;
}

// The control tokens that delimit one model family's reasoning block (Tokenizer::reasoning_block).
struct ReasoningBlock {
    int open_id = -1;     // first token of the open tag; -1 = the tag is not led by a control token
    int open_tail = 0;    // tokens of the open tag after open_id ("thought\n" on Gemma-4): never replaced, never counted
    int close_id = -1;    // the single-token close tag; -1 = none, so no budget can close the block
    bool reopens = false; // a later open starts a new reasoning block (Gemma-4): the budget covers all blocks together
};

class ThinkingBudget {
public:
    enum class Phase { Disabled, BeforeThink, InThink, Closed };

    ThinkingBudget() = default;

    // tool_call_id (optional, tool requests): a tool-call start token inside the block ends it too, so
    // the budget never forces close_id_ into the middle of a tool call.
    // close_prefix_tokens (optional): tokenized wrap-up message emitted before close_id_ when budget_ > 0 is hit.
    ThinkingBudget(int budget_tokens, bool starts_in_thinking, int open_id, int close_id, int tool_call_id = -1,
                   std::vector<int> close_prefix_tokens = {})
        : ThinkingBudget(budget_tokens, starts_in_thinking, ReasoningBlock{open_id, 0, close_id, false}, tool_call_id,
                         std::move(close_prefix_tokens)) {}

    ThinkingBudget(int budget_tokens, bool starts_in_thinking, const ReasoningBlock& block, int tool_call_id = -1,
                   std::vector<int> close_prefix_tokens = {})
        : budget_(budget_tokens), open_id_(block.open_id), close_id_(block.close_id), tool_call_id_(tool_call_id),
          open_tail_(block.open_tail), reopens_(block.reopens) {
        if (budget_ < 0 || close_id_ < 0) {
            phase_ = Phase::Disabled;
        } else if (starts_in_thinking) {
            phase_ = Phase::InThink;
        } else if (open_id_ >= 0) {
            phase_ = Phase::BeforeThink;
        } else {
            phase_ = Phase::Disabled;
        }
        if (phase_ != Phase::Disabled) {
            if (budget_ > 0) {
                force_seq_.reserve(close_prefix_tokens.size() + 1);
                for (int tid : close_prefix_tokens) {
                    if (tid >= 0 && tid != close_id_ && tid != open_id_ &&
                        (tool_call_id_ < 0 || tid != tool_call_id_)) {
                        force_seq_.push_back(tid);
                    }
                }
            }
            force_seq_.push_back(close_id_);
        }
    }

    bool enabled() const { return phase_ != Phase::Disabled; }
    Phase phase() const { return phase_; }
    int budget() const { return budget_; }
    int thinking_tokens() const { return thinking_tokens_; }
    bool forced() const { return forced_; }
    bool has_close_prefix() const { return force_seq_.size() > 1; }
    size_t force_seq_len() const { return force_seq_.size(); }

    // No later token can change what the budget does, so drafted tokens may pass without it.
    bool settled() const { return phase_ == Phase::Disabled || (phase_ == Phase::Closed && !reopens_); }

    bool must_force_close() const {
        return phase_ == Phase::InThink && tail_left_ == 0 && (thinking_tokens_ >= budget_ || force_idx_ > 0);
    }

    int forced_close_token() const { return close_id_; }

    int next_forced_token() const {
        if (force_seq_.empty()) return close_id_;
        if (injected_once_ && force_idx_ == 0) return close_id_;
        return force_idx_ < force_seq_.size() ? force_seq_[force_idx_] : close_id_;
    }

    void on_token(int tok) {
        if (phase_ == Phase::Disabled) return;
        if (phase_ == Phase::Closed && !reopens_) return;
        if (phase_ != Phase::InThink) {
            if (tok == open_id_) {
                // A reopened block keeps the count of the blocks before it.
                if (phase_ == Phase::BeforeThink) thinking_tokens_ = 0;
                phase_ = Phase::InThink;
                tail_left_ = open_tail_;
                force_idx_ = 0;
            }
            return;
        }
        // Phase::InThink
        if (tok == close_id_ || (tool_call_id_ >= 0 && tok == tool_call_id_)) {
            phase_ = Phase::Closed;
            tail_left_ = 0;
            force_idx_ = 0;
        } else if (tail_left_ > 0) {
            --tail_left_;
        } else {
            ++thinking_tokens_;
        }
    }

    // How many verify rows in [0 .. k] may be sampled from target logits before a forced token occupies a row.
    // Probing does not mutate state, so callers can stop sampling before forced rows and keep penalty/RNG history exact.
    int sampleable_rows(const int* draft_toks, int k) const {
        if (phase_ == Phase::Disabled) return k + 1;
        ThinkingBudget probe = *this;
        for (int d = 0; d < k; ++d) {
            if (probe.must_force_close()) return d;
            probe.on_token(draft_toks[d]);
        }
        return probe.must_force_close() ? k : (k + 1);
    }

    // One serial decode step: once the budget is spent, emits the next forced token (wrap-up message then close_id_)
    // without calling pick() (forced = true); otherwise pick() selects the token and the budget counts it.
    template <class PickFn>
    int step(PickFn&& pick, bool& forced) {
        forced = must_force_close();
        if (forced) return consume_forced();
        const int tok = pick();
        on_token(tok);
        return tok;
    }

    // Serial / prefill first-token step: forces next wrap-up/close token if the budget is already reached.
    int apply_step(int tok) {
        if (phase_ == Phase::Disabled) return tok;
        if (must_force_close()) return consume_forced();
        on_token(tok);
        return tok;
    }

    // Speculative verify step (MTP & DFlash-2): call BEFORE commit_verify(v_toks, pos, 1 + n_acc).
    // Truncates n_acc at the exact draft index where the budget fires and replaces bonus with the next forced token,
    // matching serial decode token-for-token and KV-for-KV.
    void apply_verify(const int* draft_toks, int& n_acc, int& bonus) {
        if (phase_ == Phase::Disabled) return;
        for (int d = 0; d < n_acc; ++d) {
            if (must_force_close()) {
                n_acc = d;
                bonus = consume_forced();
                return;
            }
            on_token(draft_toks[d]);
        }
        if (must_force_close()) {
            bonus = consume_forced();
            return;
        }
        on_token(bonus);
    }

private:
    int consume_forced() {
        forced_ = true;
        // Reopened blocks after the wrap-up message already fired close immediately with close_id_.
        if (force_seq_.empty() || (injected_once_ && force_idx_ == 0)) {
            phase_ = Phase::Closed;
            tail_left_ = 0;
            force_idx_ = 0;
            return close_id_;
        }
        const int tok = force_seq_[force_idx_++];
        if (force_idx_ >= force_seq_.size()) {
            phase_ = Phase::Closed;
            tail_left_ = 0;
            force_idx_ = 0;
            injected_once_ = true;
        }
        return tok;
    }

    Phase phase_ = Phase::Disabled;
    int budget_ = -1;
    int open_id_ = -1;
    int close_id_ = -1;
    int tool_call_id_ = -1;
    int open_tail_ = 0;
    bool reopens_ = false;
    int tail_left_ = 0;
    int thinking_tokens_ = 0;
    bool forced_ = false;
    std::vector<int> force_seq_;
    size_t force_idx_ = 0;
    bool injected_once_ = false;
};

// The serve-path half of the rule for whether a request's budget can be honoured (request_thinking_budget in
// src/http_server.hpp runs it after refusing every budget >= 0, 0 included, on a prompt that stops inside the open
// tag). false sets err, which the server sends as HTTP 400 before any response header. Here -1 asks for nothing and 0
// turns thinking off in the prompt, so both pass. A positive budget needs a serve path that applies budgets
// (HttpServerConfig::thinking_budget_enforced) and a reasoning block the engine can close with one token (`budget` is
// enabled); otherwise it would be ignored.
inline bool thinking_budget_supported(const ThinkingBudget& budget, bool path_enforces, const std::string& family,
                                      std::string& err) {
    if (budget.budget() <= 0 || (path_enforces && budget.enabled())) return true;
    err = path_enforces
        ? "thinking budget " + std::to_string(budget.budget()) + " cannot be enforced: model family '" + family +
              "' has no reasoning block this server can close; omit the budget, or send 0 or -1"
        : "thinking budget " + std::to_string(budget.budget()) + " is not supported by the '" + family +
              "' serve path; omit the budget, or send 0 or -1";
    return false;
}

// Parses thinking_token_budget (or aliases reasoning_budget / reasoning.budget_tokens / reasoning.max_tokens)
// from an OpenAI-shaped request body. Rejects non-integers or values < -1 with a field-specific error.
inline bool parse_thinking_token_budget(const JsonVal& body, int default_budget,
                                        int& out_budget, std::string& err) {
    out_budget = default_budget;
    const JsonVal* ctk = (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").type == JsonVal::Object)
                             ? &body.at("chat_template_kwargs") : nullptr;
    const JsonVal* r = (body.has("reasoning") && body.at("reasoning").type == JsonVal::Object)
                           ? &body.at("reasoning") : nullptr;

    const JsonVal* val = nullptr;
    const char* field = nullptr;
    if (body.has("thinking_token_budget") && body.at("thinking_token_budget").type != JsonVal::Null) {
        val = &body.at("thinking_token_budget"); field = "thinking_token_budget";
    } else if (body.has("reasoning_budget") && body.at("reasoning_budget").type != JsonVal::Null) {
        val = &body.at("reasoning_budget"); field = "reasoning_budget";
    } else if (r && r->has("budget_tokens") && r->at("budget_tokens").type != JsonVal::Null) {
        val = &r->at("budget_tokens"); field = "reasoning.budget_tokens";
    } else if (r && r->has("max_tokens") && r->at("max_tokens").type != JsonVal::Null) {
        val = &r->at("max_tokens"); field = "reasoning.max_tokens";
    } else if (ctk && ctk->has("thinking_token_budget") && ctk->at("thinking_token_budget").type != JsonVal::Null) {
        val = &ctk->at("thinking_token_budget"); field = "chat_template_kwargs.thinking_token_budget";
    } else if (ctk && ctk->has("reasoning_budget") && ctk->at("reasoning_budget").type != JsonVal::Null) {
        val = &ctk->at("reasoning_budget"); field = "chat_template_kwargs.reasoning_budget";
    }

    if (!val) return true;
    if (val->type != JsonVal::Number || !std::isfinite(val->num) || std::floor(val->num) != val->num) {
        err = std::string(field) + " must be an integer >= -1";
        return false;
    }
    const int64_t iv = static_cast<int64_t>(val->num);
    if (iv < -1 || iv > std::numeric_limits<int>::max()) {
        err = std::string(field) + " must be an integer >= -1";
        return false;
    }
    out_budget = static_cast<int>(iv);
    return true;
}

// Parses optional thinking_budget_message (or reasoning.budget_message / chat_template_kwargs.thinking_budget_message).
// Empty string, "none", or "off" disables message injection (raw single-token force close); null inherits default_msg.
inline bool parse_thinking_budget_message(const JsonVal& body, const std::string& default_msg,
                                          std::string& out_msg, std::string& err) {
    out_msg = normalize_thinking_budget_message(default_msg);
    const JsonVal* ctk = (body.has("chat_template_kwargs") && body.at("chat_template_kwargs").type == JsonVal::Object)
                             ? &body.at("chat_template_kwargs") : nullptr;
    const JsonVal* r = (body.has("reasoning") && body.at("reasoning").type == JsonVal::Object)
                           ? &body.at("reasoning") : nullptr;

    const JsonVal* val = nullptr;
    const char* field = nullptr;
    if (body.has("thinking_budget_message") && body.at("thinking_budget_message").type != JsonVal::Null) {
        val = &body.at("thinking_budget_message"); field = "thinking_budget_message";
    } else if (r && r->has("budget_message") && r->at("budget_message").type != JsonVal::Null) {
        val = &r->at("budget_message"); field = "reasoning.budget_message";
    } else if (ctk && ctk->has("thinking_budget_message") && ctk->at("thinking_budget_message").type != JsonVal::Null) {
        val = &ctk->at("thinking_budget_message"); field = "chat_template_kwargs.thinking_budget_message";
    }

    if (!val) return true;
    if (val->type != JsonVal::String) {
        err = std::string(field) + " must be a string";
        return false;
    }
    out_msg = normalize_thinking_budget_message(val->str);
    return true;
}

} // namespace xe2
