// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Regression: a repeated opening delimiter in a tool call.
//
// Captured from a live pi RPC session against Qwen4-35B-A3B. The model emitted four
// opening delimiters, one body, one closer:
//
//   <tool_call><tool_call><tool_call><tool_call>
//   {"name": "bash", "arguments": {"command": "find . -type f | head -50"}}
//   </tool_call>
//
// The whole thing reached the client as text rather than as a tool call.
//
// An earlier attempt tested this in StructuredOutput (the constrained-decoding gate)
// and found no difference between fixed and unfixed builds. That was the wrong layer:
// the gate was never the thing producing this output. This test targets
// ToolCallStreamParser, which is what turns model text into tool calls.
//
// Build & run (see tests/cpu_suites.py; the suite supplies the link flags):
//   python3 tests/cpu_suites.py --only test_repeated_tool_call_opener_cpu

#include "../src/http_server.cpp"

#include <cstdio>
#include <string>

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) { ++g_pass; printf("  ok   %s\n", what.c_str()); }
    else    { ++g_fail; printf("  FAIL %s\n", what.c_str()); }
}

} // namespace

int main() {
    // Exactly what came off the wire.
    const std::string captured =
        "<tool_call><tool_call><tool_call><tool_call>\n"
        "{\"name\": \"bash\", \"arguments\": {\"command\": \"find . -type f | head -50\"}}\n"
        "</tool_call>";

    const std::unordered_map<std::string, ToolParamSchema> schemas{
        {"bash", {}}};

    ToolCallStreamParser parser(schemas, ToolFormat::Qwen);
    auto out = parser.push(captured);

    printf("captured input:\n%s\n\n", captured.c_str());
    printf("parsed content: '%s'\n", out.content.c_str());
    printf("parsed calls : %zu\n", out.calls.size());
    for (const auto& c : out.calls) {
        printf("  name='%s' args='%s'\n", c.name.c_str(), c.arguments_json.c_str());
    }

    // A correct parse yields exactly one call. Three openers must not yield three calls,
    // and the raw delimiters must not survive as text.
    check(out.calls.size() == 1, "exactly one tool call parsed");
    check(out.content.empty(), "no delimiter text leaked into content");
    if (!out.calls.empty()) {
        check(out.calls[0].name == "bash", "tool name is 'bash'");
    }

    printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}