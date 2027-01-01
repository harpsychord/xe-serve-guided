// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 xe-serve contributors

#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace xe2 {

// DFA for the guidance reply header (ADR-009). The guidance set mandates that every
// reply open with a header line:
//
//   Status: <value>; Responsible owner: <value>; Author: <value>; Date: <YYYY-MM-DD>; Scope: <value>
//
// The grammar enforces that shape at generation time instead of validating after the
// fact: literal scaffold is matched byte for byte, field values are free text up to
// the next field delimiter, and the Date field is a fixed literal chosen per request
// (the server's current UTC date). Once the header line is complete the grammar
// reaches a released state that absorbs any further bytes, so the constraint is a
// prefix constraint on the reply, not a whole-response constraint.
//
// Usage: build one grammar per request (the date is pinned per request), feed decoded
// bytes through consume() as they are generated, and treat a -1 return as a dead end.
class HeaderGrammar {
public:
    // Build a grammar whose Date field is the literal `utc_date` (YYYY-MM-DD).
    static HeaderGrammar for_date(const std::string& utc_date);

    // Build a grammar that also constrains the post-header region to a tool call.
    // After the header releases, the DFA requires:
    //   <open_delim> ... any bytes ... <close_delim>
    // The close delimiter must appear exactly once; the grammar dead-ends otherwise.
    // Pass empty strings to skip the tool call constraint (equivalent to for_date()).
    static HeaderGrammar for_date_with_tool_call(
        const std::string& utc_date,
        const std::string& open_delim,
        const std::string& close_delim);

    // Opaque DFA state. -1 is the dead state. States are dense integers in
    // [0, state_count()); callers must not interpret them. The initial state is
    // whatever the build produced (see for_date()); it is not necessarily 0.
    int initial_state() const { return initial_; }

    // Consume bytes (typically one) and return the next state, or -1 when no valid
    // header can continue. Longer views are consumed left to right.
    int consume(int state, std::string_view bytes) const;

    // True once the header line is complete and the constraint is lifted.
    // When a tool call constraint is active, "released" means the header is done but
    // the tool call constraint is still active; use is_done() to check if the entire
    // constraint (header + tool call) is satisfied.
    bool is_released(int state) const;

    // True when the entire constraint (header + optional tool call) is satisfied.
    // Without a tool call constraint, this is the same as is_released().
    bool is_done(int state) const;

    // Number of DFA states (valid states are [0, state_count()); -1 is the dead state).
    int state_count() const { return static_cast<int>(states_.size()); }

private:
    // One DFA state.
    struct State {
        enum class Kind { Literal, Free, Released } kind;
        // Literal: the single byte this state matches.
        unsigned char byte = 0;
        // Free: the terminator being scanned for, how many of its bytes are matched
        // so far (the substate index), and where to go on a mismatch (KMP failure).
        std::string term;
        unsigned matched = 0;
        int fail = 0;
        // Successor: the next state on a match (Literal/Free) or on terminator
        // completion (Free, matched == term.size()).
        int next = -1;
    };

    std::vector<State> states_;
    int released_ = -1;
    int done_ = -1;  // -1 means no tool call constraint; otherwise the final absorbing state.
    int initial_ = -1;

    int add_state() {
        states_.push_back(State{});
        return static_cast<int>(states_.size()) - 1;
    }
};

} // namespace xe2