// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 xe-serve contributors

#include "header_grammar.hpp"

#include <cassert>
#include <cstring>
#include <string>
#include <vector>

namespace xe2 {
namespace {

// The header template, in order. Literal segments match byte for byte; free segments
// scan for their terminator. The Date field is a literal pinned per request.
struct Seg {
    enum Kind { Literal, Free } kind;
    std::string text; // literal text, or the terminator for a free segment
};

} // namespace

// HeaderGrammar ---------------------------------------------------------------------------

HeaderGrammar HeaderGrammar::for_date(const std::string& utc_date) {
    HeaderGrammar g;

    // Segment list, in order. Each free segment scans for the *next* field's label,
    // so the field value is whatever precedes it; literals are the fixed labels and
    // the pinned date. Built so each segment can link to its successor.
    std::vector<Seg> segs = {
        {Seg::Literal, "Status: "},
        {Seg::Free, "; Responsible owner: "}, // status value
        {Seg::Free, "; Author: "},            // owner value
        {Seg::Free, "; Date: "},              // author value
        {Seg::Literal, utc_date},             // date (pinned literal)
        {Seg::Literal, "; Scope: "},
        {Seg::Free, ";"},                     // scope value, terminated by semicolon
        {Seg::Literal, "\n"},
    };

    // Build backwards from the released state so every segment knows its successor.
    int released = g.add_state();
    g.states_[released].kind = State::Kind::Released;
    g.released_ = released;

    int cur = released;
    for (auto it = segs.rbegin(); it != segs.rend(); ++it) {
        const Seg& seg = *it;
        if (seg.kind == Seg::Literal) {
            // One state per byte, chained; the last links to the successor.
            int first = -1, prev = -1;
            for (char c : seg.text) {
                int s = g.add_state();
                g.states_[s].kind = State::Kind::Literal;
                g.states_[s].byte = static_cast<unsigned char>(c);
                if (prev >= 0) g.states_[prev].next = s;
                else first = s;
                prev = s;
            }
            g.states_[prev].next = cur;
            cur = first;
        } else {
            // Free segment: a chain of substates, one per partial-match length.
            // Substate p (0 <= p <= n) means "p bytes of the terminator matched".
            // Substate n is terminal-complete and links to the successor segment;
            // substates 0..n-1 advance on term[p] and fall back via the KMP failure
            // function on a mismatch. Keeping the partial match in the state index
            // is what makes byte-at-a-time feeding work: the DFA state *is* the
            // partial match, so nothing is lost between consume() calls.
            const std::string& term = seg.text;
            const size_t n = term.size();
            assert(n > 0);
            const int base = g.add_state(); // substate 0
            for (size_t p = 1; p <= n; ++p) g.add_state();
            // KMP failure function: fail[i] = length of the longest proper prefix
            // of term[0..i-1] that is also a suffix of it.
            std::vector<size_t> fail(n + 1, 0);
            for (size_t i = 1; i < n; ++i) {
                size_t k = fail[i];
                while (k > 0 && term[i] != term[k]) k = fail[k];
                if (term[i] == term[k]) ++k;
                fail[i] = k;
            }
            for (size_t p = 0; p <= n; ++p) {
                State& st = g.states_[base + static_cast<int>(p)];
                st.kind = State::Kind::Free;
                st.term = term;
                st.matched = static_cast<unsigned>(p);
                st.fail = static_cast<int>(p == 0 ? 0 : fail[p - 1]);
                st.next = (p + 1 == n) ? cur : base + static_cast<int>(p) + 1;
            }
            cur = base;
        }
    }
    g.initial_ = cur; // head of the first segment ("Status: ")
    return g;
}

int HeaderGrammar::consume(int state, std::string_view bytes) const {
    if (state < 0 || state >= static_cast<int>(states_.size())) return -1;
    for (unsigned char c : bytes) {
        const State& st = states_[state];
        switch (st.kind) {
        case State::Kind::Literal:
            if (c != st.byte) return -1;
            state = st.next;
            break;
        case State::Kind::Free: {
            const std::string& term = st.term;
            size_t p = st.matched;
            // KMP step: while the byte cannot extend the current partial match,
            // fall back to the longest border of the matched prefix (fail link).
            while (p > 0 && c != static_cast<unsigned char>(term[p])) {
                p = static_cast<size_t>(
                    states_[state - static_cast<int>(st.matched) + static_cast<int>(p) - 1].fail);
            }
            if (p < term.size() && c == static_cast<unsigned char>(term[p])) {
                state = st.next; // advance the partial match (or complete it)
            }
            // Else: byte is field content; stay in substate p.
            break;
        }
        case State::Kind::Released:
            // If this is the final done state, it's absorbing.
            if (state == done_) {
                return state;
            }
            // Otherwise, this is the header-released state transitioning into tool call.
            // Follow the next pointer.
            if (st.next >= 0) {
                state = st.next;
            } else {
                return state; // absorbing if no next
            }
            break;
        default:
            return -1;
        }
    }
    return state;
}

bool HeaderGrammar::is_released(int state) const {
    return state == released_;
}

bool HeaderGrammar::is_done(int state) const {
    // Without a tool call constraint, done == released.
    if (released_ < 0) return false;
    if (done_ < 0) return state == released_;
    return state == done_;
}

HeaderGrammar HeaderGrammar::for_date_with_tool_call(
    const std::string& utc_date,
    const std::string& open_delim,
    const std::string& close_delim) {
    
    // If no tool call constraint, just build the plain header grammar.
    if (open_delim.empty() || close_delim.empty()) {
        return for_date(utc_date);
    }
    
    HeaderGrammar g;
    
    // Build the header segments (same as for_date).
    std::vector<Seg> segs = {
        {Seg::Literal, "Status: "},
        {Seg::Free, "; Responsible owner: "},
        {Seg::Free, "; Author: "},
        {Seg::Free, "; Date: "},
        {Seg::Literal, utc_date},
        {Seg::Literal, "; Scope: "},
        {Seg::Free, ";"},
        {Seg::Literal, "\n"},
    };
    
    // Build backwards from the done state (after tool call completes).
    // We'll build: header segments -> tool call open -> tool call body scan -> tool call close -> done
    
    // Step 1: Create the done state (absorbing).
    int done = g.add_state();
    g.states_[done].kind = State::Kind::Released;
    g.done_ = done;
    
    int cur = done;
    
    // Step 2: Build the close_delim matcher (scan backwards from done).
    // This is a KMP-based free segment that scans for close_delim.
    const std::string& term = close_delim;
    const size_t n = term.size();
    const int base = g.add_state(); // substate 0
    for (size_t p = 1; p <= n; ++p) g.add_state();
    
    // KMP failure function.
    std::vector<size_t> fail(n + 1, 0);
    for (size_t i = 1; i < n; ++i) {
        size_t k = fail[i];
        while (k > 0 && term[i] != term[k]) k = fail[k];
        if (term[i] == term[k]) ++k;
        fail[i] = k;
    }
    
    for (size_t p = 0; p <= n; ++p) {
        State& st = g.states_[base + static_cast<int>(p)];
        st.kind = State::Kind::Free;
        st.term = term;
        st.matched = static_cast<unsigned>(p);
        st.fail = static_cast<int>(p == 0 ? 0 : fail[p - 1]);
        st.next = (p + 1 == n) ? done : base + static_cast<int>(p) + 1;
    }
    cur = base;
    
    // Step 3: Build the open_delim literal chain (before the close_delim scanner).
    int open_first = -1, open_prev = -1;
    for (char c : open_delim) {
        int s = g.add_state();
        g.states_[s].kind = State::Kind::Literal;
        g.states_[s].byte = static_cast<unsigned char>(c);
        if (open_prev >= 0) g.states_[open_prev].next = s;
        else open_first = s;
        open_prev = s;
    }
    // Link open_delim end -> close_delim scan start.
    g.states_[open_prev].next = cur;
    cur = open_first;
    
    // Step 4: Build the header segments (same as for_date).
    for (auto it = segs.rbegin(); it != segs.rend(); ++it) {
        const Seg& seg = *it;
        if (seg.kind == Seg::Literal) {
            int first = -1, prev = -1;
            for (char c : seg.text) {
                int s = g.add_state();
                g.states_[s].kind = State::Kind::Literal;
                g.states_[s].byte = static_cast<unsigned char>(c);
                if (prev >= 0) g.states_[prev].next = s;
                else first = s;
                prev = s;
            }
            g.states_[prev].next = cur;
            cur = first;
        } else {
            const std::string& term = seg.text;
            const size_t n = term.size();
            assert(n > 0);
            const int base = g.add_state();
            for (size_t p = 1; p <= n; ++p) g.add_state();
            std::vector<size_t> fail(n + 1, 0);
            for (size_t i = 1; i < n; ++i) {
                size_t k = fail[i];
                while (k > 0 && term[i] != term[k]) k = fail[k];
                if (term[i] == term[k]) ++k;
                fail[i] = k;
            }
            for (size_t p = 0; p <= n; ++p) {
                State& st = g.states_[base + static_cast<int>(p)];
                st.kind = State::Kind::Free;
                st.term = term;
                st.matched = static_cast<unsigned>(p);
                st.fail = static_cast<int>(p == 0 ? 0 : fail[p - 1]);
                st.next = (p + 1 == n) ? cur : base + static_cast<int>(p) + 1;
            }
            cur = base;
        }
    }
    
    g.initial_ = cur;
    g.released_ = cur; // For is_released(), we need to track where the header ends.
    // Actually, released_ should be the state AFTER the header, which is open_first.
    // But we need to find it. The last header segment ends at some state, and that
    // state's next should be open_first. Let me find it by walking back.
    // Actually, the last segment's final state points to cur (which was open_first before we built the header).
    // So released_ should be open_first.
    g.released_ = open_first;
    
    return g;
}

} // namespace xe2