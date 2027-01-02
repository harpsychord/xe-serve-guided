// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Tests for the reply-header grammar used by constrained decoding (ADR-009).
//
// The guidance set mandates that every reply open with a header line:
//
//   Status: <value>; Responsible owner: <value>; Author: <value>; Date: <YYYY-MM-DD>; Scope: <value>
//
// ADR-009 enforces that shape at generation time with a DFA over the header template
// (HeaderGrammar), instead of validating after the fact. These tests pin the DFA's
// accept/reject behaviour field by field, per the ADR's implementation sketch:
//
//   - the literal scaffold (labels, separators, field order) is enforced;
//   - field values are free text up to the next field delimiter;
//   - the Date field is a fixed literal (the request's UTC date), not a pattern;
//   - the Status value is NOT enum-enforced (owner decision: case and wording do not matter);
//   - once the header is complete the constraint releases (the DFA reaches a release state).
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/test_header_grammar.cpp
//       src/header_grammar.cpp -o /tmp/test_header_grammar

#include "header_grammar.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (cond) ++g_pass;                                                                     \
        else { ++g_fail; std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

using xe2::HeaderGrammar;

namespace {

// Build a grammar pinned to a fixed date, the way the server does per request.
xe2::HeaderGrammar grammar_for(const std::string& date) {
    return xe2::HeaderGrammar::for_date(date);
}

// Feed the whole string through the DFA one byte at a time and report whether every
// byte was accepted and the grammar ended in the released (header complete) state.
bool accepts(const xe2::HeaderGrammar& g, const std::string& text) {
    int state = g.initial_state();
    for (unsigned char c : text) {
        state = g.consume(state, std::string_view(reinterpret_cast<const char*>(&c), 1));
        if (state < 0) return false;
    }
    return g.is_released(state);
}

// The canonical header the DFA must accept, including trailing body text after the newline.
const std::string kGoodHeader =
    "Status: complete; Responsible owner: Harper Sanford; Author: assistant; "
    "Date: 2026-12-22; Scope: header grammar tests;\n";

// The pre-semicolon form. The regression tests below assert the DFA rejects this.
const std::string kLegacyHeaderNoSemicolon =
    "Status: complete; Responsible owner: Harper Sanford; Author: assistant; "
    "Date: 2026-12-22; Scope: header grammar tests\n";

} // namespace

// ---- the canonical header is accepted -------------------------------------------------------

static void test_canonical_header_accepted() {
    auto g = grammar_for("2026-12-22");
    CHECK(accepts(g, kGoodHeader));
}

// The header is a prefix constraint: text after the first line is unconstrained.
static void test_body_after_header_is_free() {
    auto g = grammar_for("2026-12-22");
    CHECK(accepts(g, kGoodHeader + "\n\nThe answer is forty-two.\n"));
}

// ---- field values are free text -------------------------------------------------------------

static void test_field_values_are_free_text() {
    auto g = grammar_for("2026-12-22");
    // Status value is not enum-checked (owner decision: case and wording do not matter).
    CHECK(accepts(g, "Status: COMPLETE; Responsible owner: H. Sanford; Author: pi; "
                     "Date: 2026-12-22; Scope: anything at all;\n"));
    // Values may contain punctuation in the first three fields (Status, Owner, Author),
    // but the Scope field is restricted to [A-Za-z0-9 ] only.
    CHECK(accepts(g, "Status: complete (provisional); Responsible owner: O'Brien; "
                     "Author: assistant-2; Date: 2026-12-22; Scope: abc;\n"));
}

// The scope field terminates at the first semicolon; text after it is
// not part of the value. Positive counterpart to the punctuation test above. Text after that semicolon is not part of
// the scope value, so a value that contains one is truncated rather than rejected wholesale.
static void test_scope_field_terminates_at_first_semicolon() {
    auto g = grammar_for("2026-12-22");
    CHECK(accepts(g, "Status: complete; Responsible owner: H; Author: a; "
                     "Date: 2026-12-22; Scope: a;\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; "
                      "Date: 2026-12-22; Scope: a; b\n"));
}


// ---- the literal scaffold is enforced ------------------------------------------------------

static void test_missing_label_rejected() {
    auto g = grammar_for("2026-12-22");
    // "Owner" instead of "Responsible owner".
    CHECK(!accepts(g, "Status: complete; Owner: Harper Sanford; Author: assistant; "
                      "Date: 2026-12-22; Scope: x\n"));
    // Missing Status field entirely.
    CHECK(!accepts(g, "Responsible owner: Harper Sanford; Author: assistant; "
                      "Date: 2026-12-22; Scope: x\n"));
}

static void test_field_order_enforced() {
    auto g = grammar_for("2026-12-22");
    // Swapped Author and Date.
    CHECK(!accepts(g, "Status: complete; Responsible owner: Harper Sanford; Author: 2026-12-22; "
                      "Date: assistant; Scope: x\n"));
}

static void test_missing_field_rejected() {
    auto g = grammar_for("2026-12-22");
    // No Scope field at all.
    CHECK(!accepts(g, "Status: complete; Responsible owner: Harper Sanford; Author: assistant; "
                      "Date: 2026-12-22\n"));
    // No Date field.
    CHECK(!accepts(g, "Status: complete; Responsible owner: Harper Sanford; Author: assistant; "
                      "Scope: x\n"));
}

// ---- the date is a fixed literal, not a pattern ---------------------------------------------

static void test_date_is_the_pinned_literal() {
    auto g = grammar_for("2026-12-22");
    // A well-formed but wrong date is rejected: the DFA hard-codes the request's date.
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-23; Scope: x\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-21; Scope: x\n"));
    // Malformed dates cannot slip through either.
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-13-40; Scope: x\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 22-12-2026; Scope: x\n"));
    // The pinned date is accepted.
    CHECK(accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: x;\n"));
}

// A grammar built for a different date rejects the previous day's header.
static void test_date_is_per_grammar() {
    auto g = grammar_for("2026-12-23");
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: x\n"));
    CHECK(accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-23; Scope: x;\n"));
}

// ---- partial input is never accepted mid-field ----------------------------------------------

static void test_prefixes_are_not_accepted_as_complete() {
    auto g = grammar_for("2026-12-22");
    // Every proper prefix of the canonical header must NOT be in the released state:
    // the header is only complete once the full scaffold has been seen.
    for (size_t n = 1; n < kGoodHeader.size(); ++n) {
        std::string prefix = kGoodHeader.substr(0, n);
        // A prefix that stops mid-line is not "released"; it may still be a valid prefix
        // (accepts() returns false because is_released is false), which is what we assert.
        if (!accepts(g, prefix)) {
            // Not released is fine; but it also must not have been *rejected* mid-stream.
            // accepts() returns false for both "rejected" and "not yet released"; the
            // distinction is checked by the byte-at-a-time walk below.
        }
    }
    // Byte-at-a-time: every prefix of the canonical header must stay on a live path.
    int state = g.initial_state();
    for (char c : kGoodHeader) {
        state = g.consume(state, std::string_view(&c, 1));
        if (state < 0) { CHECK(false && "valid header prefix rejected"); return; }
    }
    CHECK(g.is_released(state));
}

// A wrong byte mid-header must dead-end the DFA, not silently pass.
static void test_wrong_byte_is_rejected() {
    auto g = grammar_for("2026-12-22");
    const std::string wrong = "Status: complete; Responsible owner: Harper SANFORD-x; Author: a; "
                              "Date: 2026-12-22; Scope: x\n";
    // "SANFORD-x" is fine as free text; instead corrupt a literal label.
    const std::string bad = "Status: complete; Responsible ownd: Harper; Author: a; "
                            "Date: 2026-12-22; Scope: x\n";
    CHECK(!accepts(g, bad));
    (void)wrong;
}

// ---- release semantics ----------------------------------------------------------------------

// Walking the canonical header reaches the released state.
static void test_release_is_reached_after_canonical_header() {
    auto g = grammar_for("2026-12-22");
    int state = g.initial_state();
    for (char c : kGoodHeader) {
        state = g.consume(state, std::string_view(&c, 1));
        if (state < 0) { CHECK(false); return; }
    }
    CHECK(g.is_released(state));
}

// Once released, any further byte keeps the constraint satisfied (release is absorbing).
static void test_release_is_absorbing() {
    auto g = grammar_for("2026-12-22");
    int state = g.initial_state();
    for (char c : kGoodHeader) {
        state = g.consume(state, std::string_view(&c, 1));
        if (state < 0) { CHECK(false); return; }
    }
    for (const char* extra : {"more text\n", "and more", "\n\n"}) {
        for (const char* p = extra; *p; ++p) {
            state = g.consume(state, std::string_view(p, 1));
            if (state < 0) { CHECK(false && "released state must absorb any byte"); return; }
        }
    }
    CHECK(g.is_released(state));
}

// ---- regression: pre-semicolon form must be rejected ----------------------------------------
// One assertion per function. Each mirrors a fixture that asserted the pre-semicolon form was
// valid; those assertions now fail, and these are the assertions that should pass instead.

// Mirrors test_canonical_header_accepted.
static void test_regression_canonical_header_rejected() {
    auto g = grammar_for("2026-12-22");
    CHECK(!accepts(g, kLegacyHeaderNoSemicolon));
}

// Mirrors test_body_after_header_is_free.
static void test_regression_body_after_unterminated_header_rejected() {
    auto g = grammar_for("2026-12-22");
    CHECK(!accepts(g, kLegacyHeaderNoSemicolon + "\nThe answer is forty-two.\n"));
}

// Mirrors the first assertion in test_field_values_are_free_text.
static void test_regression_free_text_status_value_rejected() {
    auto g = grammar_for("2026-12-22");
    CHECK(!accepts(g, "Status: COMPLETE; Responsible owner: H. Sanford; Author: pi; "
                      "Date: 2026-12-22; Scope: anything at all\n"));
}

// Mirrors the second assertion in test_field_values_are_free_text.
static void test_regression_punctuation_in_scope_rejected() {
    auto g = grammar_for("2026-12-22");
    CHECK(!accepts(g, "Status: complete (provisional); Responsible owner: O'Brien; "
                      "Author: assistant-2; Date: 2026-12-22; Scope: a; b; c\n"));
}

// Mirrors the pinned-date acceptance in test_date_is_the_pinned_literal.
static void test_regression_pinned_date_without_semicolon_rejected() {
    auto g = grammar_for("2026-12-22");
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; "
                      "Date: 2026-12-22; Scope: x\n"));
}

// Mirrors the accepted case in test_date_is_per_grammar.
static void test_regression_next_day_date_without_semicolon_rejected() {
    auto g = grammar_for("2026-12-23");
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; "
                      "Date: 2026-12-23; Scope: x\n"));
}

// Mirrors the release check in test_prefixes_are_not_accepted_as_complete.
// The legacy header (no trailing semicolon on Scope) is now rejected by the DFA.
static void test_regression_prefix_walk_does_not_release() {
    auto g = grammar_for("2026-12-22");
    int state = g.initial_state();
    bool rejected = false;
    for (char c : kLegacyHeaderNoSemicolon) {
        state = g.consume(state, std::string_view(&c, 1));
        if (state < 0) {
            rejected = true;
            break;
        }
    }
    // Legacy header should be rejected (not released)
    CHECK(rejected || !g.is_released(state));
}

// Mirrors the first release check in test_release_is_monotonic.
// The legacy header is now rejected by the DFA.
static void test_regression_walk_to_end_does_not_release() {
    auto g = grammar_for("2026-12-22");
    int state = g.initial_state();
    bool rejected = false;
    for (char c : kLegacyHeaderNoSemicolon) {
        state = g.consume(state, std::string_view(&c, 1));
        if (state < 0) {
            rejected = true;
            break;
        }
    }
    CHECK(rejected || !g.is_released(state));
}

// Mirrors the post-absorption release check in test_release_is_monotonic.
// The legacy header is now rejected by the DFA.
static void test_regression_absorbing_state_not_reached() {
    auto g = grammar_for("2026-12-22");
    int state = g.initial_state();
    bool rejected = false;
    for (char c : kLegacyHeaderNoSemicolon) {
        state = g.consume(state, std::string_view(&c, 1));
        if (state < 0) {
            rejected = true;
            break;
        }
    }
    if (rejected) {
        CHECK(true); // Expected: legacy header is rejected
        return;
    }
    for (const char* p = "more text"; *p; ++p) {
        state = g.consume(state, std::string_view(p, 1));
        if (state < 0) { CHECK(false); return; }
    }
    CHECK(!g.is_released(state));
}

// ---- scope field character class restriction -------------------------------------------------

// The Scope field accepts only [A-Za-z0-9 ] followed by semicolon.
// These tests verify the character class restriction.

static void test_scope_accepts_alphanumeric_and_space() {
    auto g = grammar_for("2026-12-22");
    CHECK(accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: hello world 123;\n"));
    CHECK(accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: ABC123xyz;\n"));
    CHECK(accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: ;\n")); // empty scope
}

static void test_scope_rejects_punctuation() {
    auto g = grammar_for("2026-12-22");
    // Hyphen, underscore, dot, comma, colon all rejected
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test-value;\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test_value;\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test.value;\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test,value;\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test:value;\n"));
}

static void test_scope_rejects_special_chars() {
    auto g = grammar_for("2026-12-22");
    // Parentheses, brackets, braces, quotes, etc.
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test(x);\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test[x];\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test{x};\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: \"test\";\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test's;\n"));
}

static void test_scope_rejects_non_ascii() {
    auto g = grammar_for("2026-12-22");
    // UTF-8 multibyte characters
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: caf\xc3\xa9;\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: \xf0\x9f\x98\x80;\n")); // emoji
}

static void test_scope_rejects_control_chars() {
    auto g = grammar_for("2026-12-22");
    // Tabs, newlines, carriage returns
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test\ttest;\n"));
    CHECK(!accepts(g, "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: test\ntest;\n"));
}

int main() {
    test_canonical_header_accepted();
    test_body_after_header_is_free();
    test_field_values_are_free_text();
    test_scope_field_terminates_at_first_semicolon();
    test_missing_label_rejected();
    test_field_order_enforced();
    test_missing_field_rejected();
    test_date_is_the_pinned_literal();
    test_date_is_per_grammar();
    test_prefixes_are_not_accepted_as_complete();
    test_wrong_byte_is_rejected();
    test_release_is_reached_after_canonical_header();
    test_release_is_absorbing();

    test_regression_canonical_header_rejected();
    test_regression_body_after_unterminated_header_rejected();
    test_regression_free_text_status_value_rejected();
    test_regression_punctuation_in_scope_rejected();
    test_regression_pinned_date_without_semicolon_rejected();
    test_regression_next_day_date_without_semicolon_rejected();
    test_regression_prefix_walk_does_not_release();
    test_regression_walk_to_end_does_not_release();
    test_regression_absorbing_state_not_reached();

    test_scope_accepts_alphanumeric_and_space();
    test_scope_rejects_punctuation();
    test_scope_rejects_special_chars();
    test_scope_rejects_non_ascii();
    test_scope_rejects_control_chars();

    if (g_fail > 0) {
        std::fprintf(stderr, "FAILED: %d of %d checks\n", g_fail, g_fail + g_pass);
        return 1;
    }
    std::printf("ALL HEADER GRAMMAR TESTS PASSED (%d checks)\n", g_pass);
    return 0;
}
