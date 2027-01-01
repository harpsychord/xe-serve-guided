// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/json_mini.hpp"
#include "../src/structured_output.hpp"
#include "../src/sampler.hpp"
#include "../src/tokenizer.hpp"

#include <cassert>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>
#include <sstream>
#include <limits>
#include <numeric>

using namespace xe2;

int main() {
    const auto dir = std::filesystem::temp_directory_path() / ("xe-structured-" + std::to_string(getpid()));
    std::filesystem::create_directory(dir);
    std::ofstream(dir / "tokenizer.json") << R"({
      "model":{"type":"BPE","vocab":{"{":0,"}":1,"garbage":2,"\"x\":":3,"1":4,"-":5,"a":6,"\"":9,"\\u0041":10,"\\q":11,
        "</think>garbage":12,"</think>{":13,"</th":14,"ink>garbage":15,"ink>{":16,"</think> \n":19},"merges":[]},
      "added_tokens":[{"id":7,"content":"</think>","special":true},{"id":8,"content":"<eos>","special":true},
        {"id":17,"content":"<|content_thinking|>","special":true},{"id":18,"content":"<|content_text|>","special":true}]
    })";
    Tokenizer tok;
    assert(tok.load(dir.string()));
    std::filesystem::remove_all(dir);
    const auto vocab = build_structured_vocabulary(tok);

    const auto object = parse_response_format(JsonParser::parse(R"({"response_format":{"type":"json_object"}})"));
    StructuredOutput out(object, tok, vocab, true);
    std::vector<float> logits(tok.vocab_size());
    out.mask(logits.data(), logits.size(), {8});
    assert(std::isfinite(logits[2]) && !std::isfinite(logits[8]));
    out.accept(2);
    out.accept(7);
    out.mask(logits.data(), logits.size(), {8});
    assert(std::isfinite(logits[0]) && !std::isfinite(logits[2]));
    assert(!out.complete());
    out.accept(0);
    out.accept(3);
    out.accept(4);
    out.accept(1);
    assert(out.complete());
    std::ranges::fill(logits, 0.0f);
    out.mask(logits.data(), logits.size(), {8});
    assert(!std::isfinite(logits[0]) && std::isfinite(logits[8]));

    // A masked distribution without a finite logit must surface an error to the scheduler.
    std::ranges::fill(logits, -std::numeric_limits<float>::infinity());
    Sampler greedy;
    bool no_token = false;
    try {
        sample_structured_target(greedy, logits.data(), (int)logits.size(), SamplingParams{}, &out, {8});
    } catch (const std::runtime_error&) {
        no_token = true;
    }
    assert(no_token);

    StructuredOutput joined(object, tok, vocab, true);
    std::ranges::fill(logits, 0.0f);
    joined.mask(logits.data(), logits.size(), {8});
    assert(!std::isfinite(logits[12]) && std::isfinite(logits[13]));
    assert(std::isfinite(logits[15]) && std::isfinite(logits[19]));
    joined.accept(13);
    joined.accept(1);
    assert(joined.complete());

    StructuredOutput split(object, tok, vocab, true);
    split.accept(14);
    std::ranges::fill(logits, 0.0f);
    split.mask(logits.data(), logits.size(), {8});
    assert(!std::isfinite(logits[15]) && std::isfinite(logits[16]));
    split.accept(16);
    split.accept(1);
    assert(split.complete());

    for (const char* family : {"inkling2", "inkling2_loop"}) {
        Tokenizer::ReasoningSplitter splitter(family, PromptReasoning::None);
        const int start = tok.token_to_id(splitter.start_tag());
        const int end = tok.token_to_id(splitter.end_tag());
        assert(start == 17 && end == 18);
        StructuredOutput inkling(object, tok, vocab, false, splitter.end_tag(), start);
        std::ranges::fill(logits, 0.0f);
        inkling.mask(logits.data(), logits.size(), {8});
        assert(std::isfinite(logits[start]) && std::isfinite(logits[0]) && !std::isfinite(logits[2]));
        inkling.accept(start);
        splitter.push(start, splitter.start_tag());
        inkling.accept(2);
        assert(splitter.push(2, "garbage").reasoning == "garbage");
        inkling.accept(end);
        splitter.push(end, splitter.end_tag());
        std::ranges::fill(logits, 0.0f);
        inkling.mask(logits.data(), logits.size(), {8});
        assert(!std::isfinite(logits[start]) && !std::isfinite(logits[2]) && std::isfinite(logits[0]));
        inkling.accept(0);
        inkling.accept(1);
        assert(inkling.complete() && splitter.push(1, "{}").content == "{}");
    }

    StructuredOutput syntax(object, tok, vocab, false);
    for (const char* good : {"{", " {\"value\": [true, null, -1.2e+3]}", R"({"key":"ü \uD83D\uDE02 \" \\"})"})
        assert(syntax.prefix_is_valid(good));
    for (const char* bad : {"[]", "{\"x\":01}", "{\"x\":1.}", "{\"x\":true,}", "{\"x\":\"\xff\"}"})
        assert(!syntax.prefix_is_valid(bad));

    const auto schema = [](std::string inner) {
        return parse_response_format(JsonParser::parse(
            R"({"response_format":{"type":"json_schema","json_schema":{"name":"case","strict":true,"schema":)" +
            inner + "}}}"));
    };
    const auto strict = schema(R"({
        "type":"object","properties":{
            "a":{"$ref":"#/$defs/data"},"b":{"const":false},"c":{"oneOf":[{"type":"number"},{"type":"null"}]}
        },
        "required":["a","b","c"],"additionalProperties":false,
        "$defs":{"data":{"type":"array","items":{"anyOf":[{"enum":["a","b"]},{"type":"integer"}]}}}
    })");
    StructuredOutput nested(strict, tok, vocab, false);
    assert(nested.prefix_is_valid(R"({"a":["a",-3],"b":false,"c":0.5})"));
    assert(nested.prefix_is_valid(R"({"a":[],"b":false,"c":null})"));
    for (const char* bad : {R"({"a":[false],"b":false,"c":0})", R"({"a":[],"c":null})",
                            R"({"a":[],"b":true,"c":null})", R"({"a":[],"b":false,"c":null,"x":1})"})
        assert(!nested.prefix_is_valid(bad));
    const auto extra = schema(R"({"type":"object","additionalProperties":{"type":["string","null"]}})");
    StructuredOutput extra_out(extra, tok, vocab, false);
    assert(extra_out.prefix_is_valid(R"({"abc":null,"xyz":"word"})"));
    assert(!extra_out.prefix_is_valid(R"({"abc":23})"));
    assert(!extra_out.prefix_is_valid(R"({"abc":null,"abc":"second"})"));

    const auto free_then_close = schema(R"({"type":"string"})");
    StructuredOutput free_string(free_then_close, tok, vocab, false);
    free_string.accept(9);
    std::ranges::fill(logits, 0.0f);
    free_string.mask(logits.data(), logits.size(), {8});
    for (int id = 0; id < (int)tok.vocab_size(); ++id) {
        if (!tok.is_special_token(id))
            assert(std::isfinite(logits[id]) == free_string.prefix_is_valid(tok.decode_token_raw(id, true)));
    }
    assert(std::isfinite(logits[10]) && !std::isfinite(logits[11]));

    const auto exclusive = schema(R"({"oneOf":[{"enum":["a","x"]},{"enum":["b","x"]}]})");
    StructuredOutput exclusive_out(exclusive, tok, vocab, false);
    assert(exclusive_out.prefix_is_valid(R"("a")"));
    assert(!exclusive_out.prefix_is_valid(R"("x")"));
    assert(!exclusive_out.prefix_is_valid(R"("x)"));

    const auto nested_exclusive = schema(R"({
        "type":"object","properties":{
            "x":{"oneOf":[{"$ref":"#/$defs/left"},{"enum":["b","shared"]}]}
        },"required":["x"],"additionalProperties":false,
        "$defs":{"left":{"enum":["a","shared"]}}
    })");
    StructuredOutput nested_choice(nested_exclusive, tok, vocab, false);
    assert(nested_choice.prefix_is_valid(R"({"x":"b"})"));
    assert(!nested_choice.prefix_is_valid(R"({"x":"shared)"));

    // ---- ADR-009 reply-header constraint (Mode::HeaderPrefix) ---------------------------
    // The header DFA itself is covered by tests/test_header_grammar.cpp; here we verify the
    // StructuredOutput integration on a purpose-built character-level tokenizer: masked
    // sampling can only emit a valid header, and the constraint lifts once it completes.
    {
        // A header the constraint must force. Field values are free text; the date is pinned.
        const std::string header_text =
            "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: s;\n";
        // Build a character-level tokenizer fixture whose vocabulary is exactly the header's
        // alphabet, so the header can be spelled one token per character.
        std::string chars;
        for (char c : header_text) if (chars.find(c) == std::string::npos) chars.push_back(c);
        std::ostringstream vocab_json;
        vocab_json << '{';
        for (size_t i = 0; i < chars.size(); ++i) {
            if (i) vocab_json << ',';
            const char c = chars[i];
            vocab_json << '"';
            if (c == '"') vocab_json << "\\\"";
            else if (c == '\\') vocab_json << "\\\\";
            else if (c == '\n') vocab_json << "\\n";
            else vocab_json << c;
            vocab_json << '"' << ':' << i;
        }
        vocab_json << '}';
        const auto dir = std::filesystem::temp_directory_path() /
                         ("xe-header-" + std::to_string(getpid()));
        std::filesystem::create_directories(dir);
        {
            std::ofstream f(dir / "tokenizer.json");
            f << R"({"model":{"type":"BPE","vocab":)" << vocab_json.str()
              << R"(,"merges":[]},"added_tokens":[]})";
        }
        Tokenizer htok;
        assert(htok.load(dir.string()));
        std::filesystem::remove_all(dir);
        const auto hvocab = build_structured_vocabulary(htok);

        StructuredConstraintSpec header_spec;
        header_spec.mode = StructuredConstraintSpec::Mode::HeaderPrefix;
        header_spec.header_date = "2026-12-22";
        StructuredOutput header(header_spec, htok, hvocab, false);
        assert(header.header_constrained());
        assert(!header.complete());

        // Before any input, the mask must reject tokens that cannot begin the header and
        // allow at least one (the first character 'S').
        std::vector<float> logits(htok.vocab_size(), 0.0f);
        header.mask(logits.data(), (int)logits.size(), {});
        const int id_S = htok.token_to_id(std::string(1, 'S'));
        assert(std::isfinite(logits[id_S]));
        // A character that cannot start the header (e.g. 'z') must be blocked.
        const int id_z = htok.token_to_id(std::string(1, 'z'));
        if (id_z >= 0) assert(!std::isfinite(logits[id_z]));

        // Feed the header one character at a time; each accept must keep the DFA alive and
        // the constraint must hold until the final newline.
        for (size_t i = 0; i < header_text.size(); ++i) {
            const int id = htok.token_to_id(std::string(1, header_text[i]));
            assert(id >= 0);
            header.accept(id);
            // The header is only complete once the trailing newline of the well-formed
            // "... Scope: s;\n" line has been consumed.
            assert(header.complete() == (i + 1 == header_text.size()));
        }
        assert(header.complete());
        // Released: mask() is a no-op, so a sentinel value must survive untouched.
        std::ranges::fill(logits, 1.0f);
        header.mask(logits.data(), (int)logits.size(), {});
        for (float v : logits) assert(v == 1.0f);
    }

    // ---- ADR-012 (--no-prose): after release, only a literal tool call may follow --------
    // Same character-level fixture, but the tool-call opening delimiter is added to the
    // vocabulary as an ordinary (non-special) token so the gate can be exercised without a
    // real model tokenizer. The delimiter here is "<TC>"; the gate is delimiter-agnostic.
    {
        const std::string header_text =
            "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: s;\n";
        const std::string tool_delim = "<TC>";
        std::string chars;
        for (char c : header_text) if (chars.find(c) == std::string::npos) chars.push_back(c);
        for (char c : tool_delim) if (chars.find(c) == std::string::npos) chars.push_back(c);
        std::ostringstream vocab_json;
        vocab_json << '{';
        for (size_t i = 0; i < chars.size(); ++i) {
            if (i) vocab_json << ',';
            const char c = chars[i];
            vocab_json << '"';
            if (c == '"') vocab_json << "\\\"";
            else if (c == '\\') vocab_json << "\\\\";
            else if (c == '\n') vocab_json << "\\n";
            else vocab_json << c;
            vocab_json << '"' << ':' << i;
        }
        vocab_json << '}';
        const auto dir = std::filesystem::temp_directory_path() /
                         ("xe-noprose-" + std::to_string(getpid()));
        std::filesystem::create_directories(dir);
        {
            std::ofstream f(dir / "tokenizer.json");
            f << R"({"model":{"type":"BPE","vocab":)" << vocab_json.str()
              << R"(,"merges":[]},"added_tokens":[]})";
        }
        Tokenizer htok;
        assert(htok.load(dir.string()));
        std::filesystem::remove_all(dir);
        const auto hvocab = build_structured_vocabulary(htok);

        StructuredConstraintSpec header_spec;
        header_spec.mode = StructuredConstraintSpec::Mode::HeaderPrefix;
        header_spec.header_date = "2026-12-22";
        header_spec.no_prose_tool_open = tool_delim;
        StructuredOutput header(header_spec, htok, hvocab, false);

        // Drive the header to completion.
        for (char c : header_text) {
            const int id = htok.token_to_id(std::string(1, c));
            assert(id >= 0);
            header.accept(id);
        }
        assert(header.complete());

        // Post-release: a prose character must be blocked; the tool-delimiter's first byte
        // ('<') must be allowed.
        std::vector<float> logits(htok.vocab_size(), 0.0f);
        header.mask(logits.data(), (int)logits.size(), {});
        const int id_space = htok.token_to_id(" ");
        if (id_space >= 0) assert(!std::isfinite(logits[id_space])); // prose blocked
        const int id_lt = htok.token_to_id("<");
        assert(id_lt >= 0 && std::isfinite(logits[id_lt]));          // delimiter start allowed

        // Emit the full delimiter one char at a time; each must be accepted.
        for (char c : tool_delim) {
            const int id = htok.token_to_id(std::string(1, c));
            assert(id >= 0);
            header.accept(id);
        }
        // Delimiter complete: the body is now constrained to a well-formed call. Prose must
        // be blocked; the start of a well-formed body (JSON '{' or XML '<') must be allowed.
        std::ranges::fill(logits, 1.0f);
        header.mask(logits.data(), (int)logits.size(), {});
        const int id_lbrace = htok.token_to_id("{");
        const int id_langle = htok.token_to_id("<");
        if (id_lbrace >= 0) assert(std::isfinite(logits[id_lbrace]));   // JSON body start
        if (id_langle >= 0) assert(std::isfinite(logits[id_langle]));   // XML body start
        // Prose letters must be blocked. Whitespace is allowed: the model emits
        // "<tool_call>\n<function=...", so a leading newline/space is a viable prefix of a
        // well-formed body, not prose. A letter, however, can never grow into a call.
        const int id_letter = htok.token_to_id("a");
        if (id_letter >= 0) assert(!std::isfinite(logits[id_letter]));
        const int id_space2 = htok.token_to_id(" ");
        if (id_space2 >= 0) assert(std::isfinite(logits[id_space2])); // whitespace prefix OK
    }

    // --no-prose fail-closed: an empty tool_open with the constraint active must reject
    // everything post-release rather than silently allowing prose.
    {
        const std::string header_text =
            "Status: complete; Responsible owner: H; Author: a; Date: 2026-12-22; Scope: s;\n";
        std::string chars;
        for (char c : header_text) if (chars.find(c) == std::string::npos) chars.push_back(c);
        std::ostringstream vocab_json;
        vocab_json << '{';
        for (size_t i = 0; i < chars.size(); ++i) {
            if (i) vocab_json << ',';
            const char c = chars[i];
            vocab_json << '"';
            if (c == '"') vocab_json << "\\\"";
            else if (c == '\\') vocab_json << "\\\\";
            else if (c == '\n') vocab_json << "\\n";
            else vocab_json << c;
            vocab_json << '"' << ':' << i;
        }
        vocab_json << '}';
        const auto dir = std::filesystem::temp_directory_path() /
                         ("xe-noprose-fail-" + std::to_string(getpid()));
        std::filesystem::create_directories(dir);
        {
            std::ofstream f(dir / "tokenizer.json");
            f << R"({"model":{"type":"BPE","vocab":)" << vocab_json.str()
              << R"(,"merges":[]},"added_tokens":[]})";
        }
        Tokenizer htok;
        assert(htok.load(dir.string()));
        std::filesystem::remove_all(dir);
        const auto hvocab = build_structured_vocabulary(htok);

        StructuredConstraintSpec header_spec;
        header_spec.mode = StructuredConstraintSpec::Mode::HeaderPrefix;
        header_spec.header_date = "2026-12-22";
        header_spec.no_prose_tool_open = ""; // fail-closed: no delimiter configured
        StructuredOutput header(header_spec, htok, hvocab, false);

        for (char c : header_text) {
            const int id = htok.token_to_id(std::string(1, c));
            assert(id >= 0);
            header.accept(id);
        }
        assert(header.complete());
        // Post-release with no delimiter: every token must be blocked (fail closed).
        std::vector<float> logits(htok.vocab_size(), 0.0f);
        bool threw = false;
        try {
            header.mask(logits.data(), (int)logits.size(), {});
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw); // no admissible token -> fail closed
    }

    for (const char* invalid : {R"({"pattern":"x"})", R"({"$ref":"https://example.test/x"})",
                                R"({"$defs":{"x":{"$ref":"#/$defs/x"}},"$ref":"#/$defs/x"})",
                                R"({"type":3})", R"({"oneOf":[{"const":"duplicate"},{"const":"duplicate"}]})", "false"}) {
        bool rejected = false;
        try { schema(invalid); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }

    // Issue #297: bounded JSON whitespace prevents infinite ws* loops while keeping compact and
    // pretty-printed JSON valid.
    const auto ws_schema = schema(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a","b"],"additionalProperties":false})");
    StructuredOutput ws_out(ws_schema, tok, vocab, false);
    assert(ws_out.prefix_is_valid(R"({"a":1,"b":"hi"})"));
    assert(ws_out.prefix_is_valid(R"({"a": 1, "b": "hi"})"));
    assert(ws_out.prefix_is_valid("{\n  \"a\": 1,\n    \"b\": \"hi\"\n}"));
    assert(ws_out.prefix_is_valid("{\n                \"a\": 1, \"b\": \"hi\"}"));   // 16 spaces after newline: OK
    assert(!ws_out.prefix_is_valid("{\n                 \"a\": 1, \"b\": \"hi\"}")); // 17 spaces after newline: blocked
    assert(!ws_out.prefix_is_valid(R"({"a":  1})"));                  // 2+ inline spaces: blocked
    assert(!ws_out.prefix_is_valid("{\n\n\"a\": 1}"));                // repeated blank lines: blocked
}
