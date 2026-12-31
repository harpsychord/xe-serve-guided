// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 xe-serve contributors

#pragma once

#include "tokenizer.hpp"

#include <string>
#include <string_view>

namespace xe2 {

// How a model family opens a tool call in its output. Shared so the decode-time constraint
// (ADR-012 --no-prose: after the reply header, only a literal tool call may follow) and the
// response parser agree on the same literal, instead of each side hard-coding its own copy.
enum class ToolCallFormat {
    Qwen,        // <tool_call>...</tool_call>
    Gemma,       // <|tool_call>call:name{...}<tool_call|>
    GemmaLegacy, // <|call>call:name{...}<call|>
    DeepSeekDsml,// <｜DSML｜ calls>...
    Glm,         // <tool_call>name<arg_key>...
    MistralV15,  // [TOOL_CALLS]name[ARGS]{...}
    MuseAtem,    // <atem:function_calls>...
};

// The literal bytes that open a tool call for a model family. Returns std::nullopt when the
// family's tool-call syntax has no single fixed opening delimiter (MuseAtem opens with a
// multi-token sequence that is ordinary BPE text, not one literal), in which case a
// tool-call-only decode constraint cannot be expressed as a literal prefix.
inline std::string_view tool_call_open_delimiter(ToolCallFormat fmt) {
    switch (fmt) {
        case ToolCallFormat::Qwen: return "<tool_call>";
        case ToolCallFormat::Gemma: return "<|tool_call>";
        case ToolCallFormat::GemmaLegacy: return "<|call>";
        case ToolCallFormat::DeepSeekDsml: return "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
        case ToolCallFormat::Glm: return "<tool_call>";
        case ToolCallFormat::MistralV15: return "[TOOL_CALLS]";
        case ToolCallFormat::MuseAtem: return {};
    }
    return {};
}

// Map a model family name to its tool-call format. Mirrors the routing in http_server.cpp's
// tool_format_for(); keep the two in sync when adding families. Note gemma4's legacy-vs-new
// delimiter split needs the tokenizer (see tool_call_open_delimiter); this maps the family
// name only, defaulting gemma4 to the modern delimiter.
inline ToolCallFormat tool_call_format_for_family(const std::string& model_family) {
    if (model_family == "gemma4" || model_family == "gemma4_text") return ToolCallFormat::Gemma;
    if (model_family == "deepseek_v41" || model_family == "deepseek_v41_text") return ToolCallFormat::DeepSeekDsml;
    if (model_family == "glm5_next" || model_family == "glm5_next_text") return ToolCallFormat::Glm;
    if (model_family == "nemochonk" || model_family == "nemochonk_text" ||
        model_family == "mistral5" || model_family == "mistral_large5") return ToolCallFormat::MistralV15;
    if (model_family == "muse_glimmer" || model_family == "muse_glimmer_text") return ToolCallFormat::MuseAtem;
    return ToolCallFormat::Qwen; // default: Qwen / NemotronH / unknown families
}

// The literal tool-call opening delimiter for a family, resolving gemma4's legacy-vs-modern
// split the same way tool_format_for() does. Returns empty when the family has no single
// literal opener (MuseAtem), which callers must treat as fail-closed.
inline std::string_view tool_call_open_delimiter(const std::string& model_family, const Tokenizer& tok) {
    ToolCallFormat fmt = tool_call_format_for_family(model_family);
    if (fmt == ToolCallFormat::Gemma && tok.token_to_id("<|tool_call>") < 0 &&
        tok.token_to_id("<|call>") >= 0)
        fmt = ToolCallFormat::GemmaLegacy;
    return tool_call_open_delimiter(fmt);
}


// The literal bytes that close a tool call for a model family, mirroring the open
// delimiter. Returns empty when the family has no single literal closer (MuseAtem), in
// which case the decode-time constraint cannot express a well-formed call end and the
// caller must fail closed.
inline std::string_view tool_call_close_delimiter(ToolCallFormat fmt) {
    switch (fmt) {
        case ToolCallFormat::Qwen: return "</tool_call>";
        case ToolCallFormat::Gemma: return "<tool_call|>";
        case ToolCallFormat::GemmaLegacy: return "<call|>";
        case ToolCallFormat::DeepSeekDsml: return "\xEF\xBD\x9C/DSML\xEF\xBD\x9E";
        case ToolCallFormat::Glm: return "</tool_call>";
        case ToolCallFormat::MistralV15: return "[TOOL_CALLS]";
        case ToolCallFormat::MuseAtem: return {};
    }
    return {};
}

// The literal tool-call closing delimiter for a family, resolving the same gemma4
// legacy-vs-modern split as tool_call_open_delimiter().
inline std::string_view tool_call_close_delimiter(const std::string& model_family, const Tokenizer& tok) {
    ToolCallFormat fmt = tool_call_format_for_family(model_family);
    if (fmt == ToolCallFormat::Gemma && tok.token_to_id("<|tool_call>") < 0 &&
        tok.token_to_id("<|call>") >= 0)
        fmt = ToolCallFormat::GemmaLegacy;
    return tool_call_close_delimiter(fmt);
}

} // namespace xe2
