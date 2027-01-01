// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "structured_output.hpp"

#include "json_mini.hpp"
#include "live_repo_bitmask.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <limits>
#include <list>
#include <filesystem>
#include <functional>
#include <optional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xe2 {
namespace {

using Rule = std::vector<int>;
using Rules = std::vector<Rule>;
using Stacks = std::vector<Rule>;

[[noreturn]] void bad_schema(const std::string& reason) {
    throw std::invalid_argument("response_format JSON schema: " + reason);
}

bool is_type(const JsonVal& value, std::string_view type) {
    if (type == "object") return value.type == JsonVal::Object;
    if (type == "array") return value.type == JsonVal::Array;
    if (type == "string") return value.type == JsonVal::String;
    if (type == "integer") return value.type == JsonVal::Number && std::isfinite(value.num) &&
                                  std::trunc(value.num) == value.num;
    if (type == "number") return value.type == JsonVal::Number;
    if (type == "boolean") return value.type == JsonVal::Bool;
    return type == "null" && value.type == JsonVal::Null;
}

bool json_equal(const JsonVal& a, const JsonVal& b) {
    if (a.type != b.type) return false;
    switch (a.type) {
        case JsonVal::Null: return true;
        case JsonVal::Bool: return a.b == b.b;
        case JsonVal::Number: return a.is_int && b.is_int ? a.i64 == b.i64 : a.num == b.num;
        case JsonVal::String: return a.str == b.str;
        case JsonVal::Array: return std::ranges::equal(a.arr, b.arr, json_equal);
        case JsonVal::Object:
            return std::ranges::equal(a.obj, b.obj, [](const auto& x, const auto& y) {
                return x.first == y.first && json_equal(x.second, y.second);
            });
    }
    return false;
}

const JsonVal& resolve(const JsonVal& root, const std::string& ref) {
    if (!ref.starts_with("#/")) bad_schema("only nonrecursive local JSON Pointer references are supported");
    const JsonVal* node = &root;
    for (size_t start = 2; start <= ref.size();) {
        const size_t end = ref.find('/', start);
        const auto key = std::string_view(ref).substr(start, end - start);
        std::string decoded;
        for (size_t i = 0; i < key.size(); ++i) {
            if (key[i] != '~') decoded += key[i];
            else if (++i == key.size() || (key[i] != '0' && key[i] != '1')) bad_schema("invalid $ref escape");
            else decoded += key[i] == '0' ? '~' : '/';
        }
        if (!node->has(decoded)) bad_schema("unresolved $ref " + ref);
        node = &node->at(decoded);
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return *node;
}

bool matches(const JsonVal& value, const JsonVal& schema, const JsonVal& root) {
    if (schema.type == JsonVal::Bool) return schema.b;
    if (schema.has("$ref") && !matches(value, resolve(root, schema.at("$ref").str), root)) return false;
    if (schema.has("type")) {
        const auto& type = schema.at("type");
        if (type.type == JsonVal::String) {
            if (!is_type(value, type.str)) return false;
        } else if (std::ranges::none_of(type.arr, [&](const JsonVal& t) { return is_type(value, t.str); })) {
            return false;
        }
    }
    if (schema.has("const") && !json_equal(value, schema.at("const"))) return false;
    if (schema.has("enum") && std::ranges::none_of(schema.at("enum").arr, [&](const JsonVal& v) {
            return json_equal(value, v);
        })) return false;
    for (const char* keyword : {"anyOf", "oneOf"}) {
        if (!schema.has(keyword)) continue;
        const auto n = std::ranges::count_if(schema.at(keyword).arr, [&](const JsonVal& alt) {
            return matches(value, alt, root);
        });
        if (n == 0 || (std::string_view(keyword) == "oneOf" && n != 1)) return false;
    }
    if (value.type == JsonVal::Object) {
        if (schema.has("required")) {
            for (const auto& key : schema.at("required").arr)
                if (!value.has(key.str)) return false;
        }
        for (const auto& [key, val] : value.obj) {
            if (schema.has("properties") && schema.at("properties").has(key)) {
                if (!matches(val, schema.at("properties").at(key), root)) return false;
            } else if (schema.has("additionalProperties") &&
                       !matches(val, schema.at("additionalProperties"), root)) return false;
        }
    }
    if (value.type == JsonVal::Array && schema.has("items")) {
        for (const auto& val : value.arr)
            if (!matches(val, schema.at("items"), root)) return false;
    }
    return true;
}

// Collect a finite superset of the values before filtering them through the whole
// schema. This keeps ambiguous oneOf literals out of the grammar even when the
// choice sits inside an object or array and its closing delimiter is still ahead.
bool collect_literals(const JsonVal& spec, const JsonVal& root, std::vector<const JsonVal*>& values,
                      size_t& remaining_work) {
    if (remaining_work == 0) return false;
    --remaining_work;
    if (spec.type == JsonVal::Bool) return !spec.b;
    if (spec.has("const")) {
        values.push_back(&spec.at("const"));
        return true;
    }
    if (spec.has("enum")) {
        const auto& options = spec.at("enum").arr;
        if (options.size() > remaining_work) return false;
        remaining_work -= options.size();
        for (const auto& value : options) values.push_back(&value);
        return true;
    }
    if (spec.has("$ref"))
        return collect_literals(resolve(root, spec.at("$ref").str), root, values, remaining_work);
    for (const char* key : {"anyOf", "oneOf"}) {
        if (!spec.has(key)) continue;
        for (const auto& alt : spec.at(key).arr) {
            if (!collect_literals(alt, root, values, remaining_work)) return false;
        }
        return true;
    }
    return false;
}

void check_schema(const JsonVal& schema, const JsonVal& root, std::set<const JsonVal*>& active,
                  std::set<const JsonVal*>& checked) {
    if (checked.contains(&schema)) return;
    if (schema.type == JsonVal::Bool) return;
    if (schema.type != JsonVal::Object) bad_schema("each subschema must be an object or boolean");
    if (active.size() >= 48 || !active.insert(&schema).second) bad_schema("recursive or excessively nested schema");
    if (checked.size() > 1024) bad_schema("schema is too large");
    const auto visit = [&](const JsonVal& child) { check_schema(child, root, active, checked); };
    const auto check_type = [](const JsonVal& t) {
        static constexpr std::array types{"object", "array", "string", "integer", "number", "boolean", "null"};
        if (t.type != JsonVal::String || std::ranges::find(types, t.str) == types.end())
            bad_schema("unsupported type");
    };
    for (const auto& [key, val] : schema.obj) {
        if (key == "title" || key == "description" || key == "$schema" || key == "$comment" ||
            key == "default" || key == "examples" || key == "const") continue;
        if (key == "x-xe-live-path" || key == "x-xe-live-substring" || key == "x-xe-require-unique-close") {
            if (val.type != JsonVal::Bool) bad_schema(key + " must be boolean");
            continue;
        }
        if (key == "x-xe-line-window") {
            if (val.type != JsonVal::Array || val.arr.size() != 2 ||
                !val.arr[0].is_integral_number() || !val.arr[1].is_integral_number())
                bad_schema("x-xe-line-window must be [start_line,end_line]");
            continue;
        }
        if (key == "type") {
            if (val.type == JsonVal::Array && !val.arr.empty()) {
                for (const auto& t : val.arr) check_type(t);
            } else check_type(val);
        } else if (key == "properties" || key == "$defs" || key == "definitions") {
            if (val.type != JsonVal::Object) bad_schema(key + " must be an object");
            for (const auto& [_, child] : val.obj) visit(child);
        } else if (key == "items" || key == "additionalProperties") {
            visit(val);
        } else if (key == "required") {
            if (val.type != JsonVal::Array) bad_schema("required must be an array of unique strings");
            std::set<std::string> names;
            for (const auto& name : val.arr)
                if (name.type != JsonVal::String || !names.insert(name.str).second)
                    bad_schema("required must be an array of unique strings");
        } else if (key == "$ref") {
            if (val.type != JsonVal::String) bad_schema("$ref must be a string");
            visit(resolve(root, val.str));
        } else if (key == "anyOf" || key == "oneOf" || key == "enum") {
            if (val.type != JsonVal::Array || val.arr.empty() || val.arr.size() > 64)
                bad_schema(key + " must contain between 1 and 64 entries");
            if (key != "enum") for (const auto& child : val.arr) visit(child);
        } else bad_schema("unsupported keyword " + key);
    }
    active.erase(&schema);
    checked.insert(&schema);
}

// Starting in a free JSON string, classify a token as invalid, still in that string,
// or closing it at the returned byte offset. The suffix after a close is schema-specific.
int string_token_end(std::string_view bytes) {
    for (size_t i = 0; i < bytes.size();) {
        const auto c = (unsigned char)bytes[i++];
        if (c == '"') return (int)i;
        if (c < 0x20) return -1;
        if (c == '\\') {
            if (i == bytes.size()) return 0;
            const auto escape = bytes[i++];
            if (escape == 'u') {
                for (int digit = 0; digit < 4 && i < bytes.size(); ++digit, ++i) {
                    const char h = bytes[i];
                    if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return -1;
                }
            } else if (std::string_view("\"\\/bfnrt").find(escape) == std::string_view::npos) return -1;
        } else if (c >= 0x80) {
            int trailing;
            if (c >= 0xc2 && c <= 0xdf) trailing = 1;
            else if (c >= 0xe0 && c <= 0xef) trailing = 2;
            else if (c >= 0xf0 && c <= 0xf4) trailing = 3;
            else return -1;
            for (int j = 0; j < trailing && i < bytes.size(); ++j) {
                const auto b = (unsigned char)bytes[i++];
                const auto lo = j == 0 && c == 0xe0 ? 0xa0 : j == 0 && c == 0xf0 ? 0x90 : 0x80;
                const auto hi = j == 0 && c == 0xed ? 0x9f : j == 0 && c == 0xf4 ? 0x8f : 0xbf;
                if (b < lo || b > hi) return -1;
            }
        }
    }
    return 0;
}

} // namespace

class JsonGrammar {
public:
    struct DfaState {
        Stacks stacks;
        std::array<int, 256> transitions;
        explicit DfaState(Stacks s) : stacks(std::move(s)) { transitions.fill(-1); }
    };
    struct StateFlags {
        bool accepting = false;
        bool single_stack = false;
    };
    struct CachedMask {
        enum class Kind : uint8_t { Sparse, FreeString, Dense };
        Kind kind = Kind::Sparse;
        // Sparse: all allowed (token, status). FreeString: allowed closing_strings (token, status).
        std::vector<std::pair<int, uint8_t>> entries;
        // Dense: full vocabulary status mask (only for non-free-string states with >kSparseLimit allowed).
        std::vector<uint8_t> dense;
        std::vector<uint32_t> packed;
        std::vector<int> conditional;
    };
    static constexpr size_t kSparseLimit = 4096;
    static constexpr size_t kMaxCompactMasks = 4096;
    static constexpr size_t kMaxDenseMasks = 64;
    static constexpr size_t kForcedTopK = 64;
    struct ForcedSummary {
        int plain = 0;                             // status-1 candidates: allowed unless they are EOS
        bool wide = false;                         // more than kForcedTopK candidates
        std::vector<std::pair<int, uint8_t>> few;  // every candidate when !wide
    };

    JsonVal schema;
    bool object_only;
    int start;
    int string_body;
    int string_plain;
    std::vector<Rules> rules;
    std::vector<std::bitset<256>> terms;

    JsonGrammar(JsonVal s, bool object);
    bool documents_match(std::string_view text) const {
        if (object_only) return true;
        JsonVal value;
        return JsonParser::try_parse_strict(std::string(text), value, /*unique_fields=*/true) && matches(value, schema, schema);
    }

    int initial_state() const { return initial_state_; }
    StateFlags state_flags(int state) const;
    int consume(int state, std::string_view bytes) const;
    std::shared_ptr<const CachedMask> candidates(const std::shared_ptr<const StructuredVocabulary>& vocab, int state) const;
    std::shared_ptr<const ForcedSummary> forced_summary(const std::shared_ptr<const StructuredVocabulary>& vocab, int state) const;
    StructuredGrammarStats cache_stats() const;

private:
    struct VocabMaskCache {
        std::weak_ptr<const StructuredVocabulary> vocab;
        std::unordered_map<int, std::shared_ptr<const CachedMask>> mask_cache;
        size_t dense_mask_count = 0;
        std::unordered_map<int, std::shared_ptr<const ForcedSummary>> forced_summaries;
    };

    int any_, string_, number_, integer_, generic_object_, generic_array_, ws_;
    int initial_state_ = 0;
    std::array<int, 256> chars_{};
    std::map<const JsonVal*, int> compiled_;

    mutable std::mutex cache_mu_;
    mutable std::map<Stacks, int> state_ids_;
    mutable std::vector<DfaState> dfa_;
    mutable std::vector<VocabMaskCache> vocab_caches_;
    mutable uint64_t mask_hits_ = 0;
    mutable uint64_t mask_misses_ = 0;

    int term(std::initializer_list<std::pair<int, int>> ranges) {
        auto& bytes = terms.emplace_back();
        for (const auto& [low, high] : ranges) for (int i = low; i <= high; ++i) bytes.set(i);
        return -(int)terms.size();
    }
    int ch(unsigned char c) {
        if (!chars_[c]) chars_[c] = term({{c, c}});
        return chars_[c];
    }
    int node(Rules alternatives = {}) {
        if (rules.size() >= 8192) bad_schema("compiled grammar is too large");
        rules.push_back(std::move(alternatives));
        return (int)rules.size() - 1;
    }
    int literal(std::string_view str) {
        if (str.size() > 2048) bad_schema("literal is too long");
        Rule rule;
        for (unsigned char c : str) rule.push_back(ch(c));
        return node({std::move(rule)});
    }
    int with_space(int value) { return node({{ws_, value}}); }
    int list(int item, int close) {
        const int tail = node();
        rules[tail] = {{ws_, close}, {ws_, ch(','), ws_, item, tail}};
        return node({{ws_, close}, {ws_, item, tail}});
    }
    int compile(const JsonVal& spec);
    int compile_type(std::string_view type, const JsonVal& spec);

    int intern_locked(Stacks pending_stacks) const;
    int transit_locked(int state, unsigned char byte) const;
    bool accepting_locked(int state) const {
        return !dfa_[state].stacks.empty() && dfa_[state].stacks.front().empty();
    }
    int consume_locked(int state, std::string_view bytes) const;
    bool free_string_locked(int state) const;
    VocabMaskCache& vocab_cache_locked(const std::shared_ptr<const StructuredVocabulary>& vocab) const;
    std::shared_ptr<const CachedMask> candidates_locked(VocabMaskCache& vc, const StructuredVocabulary& vocab, int state) const;
};

JsonGrammar::JsonGrammar(JsonVal s, bool object) : schema(std::move(s)), object_only(object) {
    // Bounded JSON whitespace (#297): allows compact JSON (""), a single inline space (" "),
    // or a newline (\n / \r\n) followed by up to 16 spaces/tabs for pretty-printed output.
    // Prevents unbounded ws* self-loops under response_format: json_schema.
    const int sp = ch(' ');
    const int opt_sp = node({{}, {sp}});
    const int indent_ch = term({{9, 9}, {32, 32}});
    int indent = node({{}});
    for (int i = 0; i < 16; ++i) indent = node({{}, {indent_ch, indent}});
    const int nl = node({{ch('\n')}, {ch('\r'), ch('\n')}});
    ws_ = node({{}, {sp}, {opt_sp, nl, indent}});
    const int hex = term({{'0', '9'}, {'a', 'f'}, {'A', 'F'}});
    const int cont = term({{0x80, 0xbf}});
    string_plain = term({{32, 33}, {35, 91}, {93, 127}});
    string_body = node();
    rules[string_body] = {{ch('"')}, {string_plain, string_body},
        {ch('\\'), term({{'"', '"'}, {'/', '/'}, {'\\', '\\'}, {'b', 'b'}, {'f', 'f'},
                        {'n', 'n'}, {'r', 'r'}, {'t', 't'}}), string_body},
        {ch('\\'), ch('u'), hex, hex, hex, hex, string_body},
        {term({{0xc2, 0xdf}}), cont, string_body},
        {ch(0xe0), term({{0xa0, 0xbf}}), cont, string_body},
        {term({{0xe1, 0xec}, {0xee, 0xef}}), cont, cont, string_body},
        {ch(0xed), term({{0x80, 0x9f}}), cont, string_body},
        {ch(0xf0), term({{0x90, 0xbf}}), cont, cont, string_body},
        {term({{0xf1, 0xf3}}), cont, cont, cont, string_body},
        {ch(0xf4), term({{0x80, 0x8f}}), cont, cont, string_body}};
    string_ = node({{ch('"'), string_body}});

    const int digit = term({{'0', '9'}}), nonzero = term({{'1', '9'}});
    const int digits = node();
    rules[digits] = {{}, {digit, digits}};
    const int minus = node({{}, {ch('-')}});
    integer_ = node({{minus, ch('0')}, {minus, nonzero, digits}});
    const int frac = node({{}, {ch('.'), digit, digits}});
    const int expsign = node({{}, {ch('+')}, {ch('-')}});
    const int exp = node({{}, {term({{'e', 'e'}, {'E', 'E'}}), expsign, digit, digits}});
    number_ = node({{integer_, frac, exp}});

    any_ = node();
    int member = node({{string_, ws_, ch(':'), ws_, any_}});
    generic_object_ = node({{ch('{'), list(member, ch('}'))}});
    generic_array_ = node({{ch('['), list(any_, ch(']'))}});
    rules[any_] = {{generic_object_}, {generic_array_}, {string_}, {number_},
                   {literal("true")}, {literal("false")}, {literal("null")}};
    int root = generic_object_;
    if (!object) {
        std::set<const JsonVal*> active, checked;
        check_schema(schema, schema, active, checked);
        root = compile(schema);
    }
    start = with_space(root);
    std::vector<bool> productive(rules.size(), false);
    bool changed;
    do {
        changed = false;
        for (size_t i = 0; i < rules.size(); ++i) {
            if (productive[i]) continue;
            if (std::ranges::any_of(rules[i], [&](const Rule& alt) {
                return std::ranges::all_of(alt, [&](int sym) { return sym < 0 || productive[sym]; });
            })) {
                productive[i] = true;
                changed = true;
            }
        }
    } while (changed);
    if (!productive[start]) bad_schema("schema has no valid production");
    for (auto& alts : rules) {
        std::erase_if(alts, [&](const Rule& alt) {
            return std::ranges::any_of(alt, [&](int sym) { return sym >= 0 && !productive[sym]; });
        });
    }
    intern_locked({});
    initial_state_ = intern_locked({{start}});
    if (!initial_state_) bad_schema("schema has no valid initial production");
}

int JsonGrammar::compile_type(std::string_view type, const JsonVal& spec) {
    if (type == "string") return string_;
    if (type == "integer") return integer_;
    if (type == "number") return number_;
    if (type == "boolean") return node({{literal("true")}, {literal("false")}});
    if (type == "null") return literal("null");
    if (type == "array") return spec.has("items")
        ? node({{ch('['), list(compile(spec.at("items")), ch(']'))}}) : generic_array_;
    const JsonVal* additional = spec.has("additionalProperties") ? &spec.at("additionalProperties") : nullptr;
    int empty = node({{ws_, ch('}')}});
    int nonempty = empty;
    if (!additional || additional->type != JsonVal::Bool || additional->b) {
        const int val = additional ? compile(*additional) : any_;
        const int member = node({{string_, ws_, ch(':'), ws_, val}});
        empty = list(member, ch('}'));
        nonempty = node();
        rules[nonempty] = {{ws_, ch('}')}, {ws_, ch(','), ws_, member, nonempty}};
    }
    std::map<std::string, const JsonVal*> keys;
    if (spec.has("properties"))
        for (const auto& [key, sub] : spec.at("properties").obj) keys.emplace(key, &sub);
    std::set<std::string> required;
    if (spec.has("required"))
        for (const auto& val : spec.at("required").arr) {
            required.insert(val.str);
            keys.try_emplace(val.str, additional);
        }
    // A stable order keeps the grammar linear in the number of schema properties.
    for (auto it = keys.rbegin(); it != keys.rend(); ++it) {
        const auto& [key, sub] = *it;
        const int value = sub ? compile(*sub) : any_;
        int member = node({{literal(json_escape(key)), ws_, ch(':'), ws_, value, nonempty}});
        Rules first_rules{{ws_, member}};
        Rules next_rules{{ws_, ch(','), ws_, member}};
        if (!required.contains(key)) {
            first_rules.push_back({empty});
            next_rules.push_back({nonempty});
        }
        empty = node(std::move(first_rules));
        nonempty = node(std::move(next_rules));
    }
    return node({{ch('{'), empty}});
}

int JsonGrammar::compile(const JsonVal& spec) {
    if (spec.type == JsonVal::Bool) return spec.b ? any_ : node();
    if (const auto it = compiled_.find(&spec); it != compiled_.end()) return it->second;
    Rules alts;
    std::vector<const JsonVal*> literals;
    size_t literal_budget = 256;
    if (collect_literals(spec, schema, literals, literal_budget)) {
        std::set<std::string> seen;
        for (const auto* value : literals) {
            if (!matches(*value, spec, schema)) continue;
            const auto repr = json_stringify(*value);
            if (seen.insert(repr).second) alts.push_back({literal(repr)});
        }
    } else if (spec.has("$ref")) {
        alts.push_back({compile(resolve(schema, spec.at("$ref").str))});
    } else if (spec.has("anyOf") || spec.has("oneOf")) {
        for (const auto& child : spec.at(spec.has("anyOf") ? "anyOf" : "oneOf").arr)
            alts.push_back({compile(child)});
    } else if (spec.has("type")) {
        const auto& type = spec.at("type");
        if (type.type == JsonVal::String) alts.push_back({compile_type(type.str, spec)});
        else for (const auto& t : type.arr) alts.push_back({compile_type(t.str, spec)});
    } else {
        const bool has_object_keywords = spec.has("properties") || spec.has("required") ||
                                         spec.has("additionalProperties");
        alts = {{has_object_keywords ? compile_type("object", spec) : generic_object_},
                {spec.has("items") ? compile_type("array", spec) : generic_array_},
                {string_}, {number_}, {literal("true")}, {literal("false")}, {literal("null")}};
    }
    const int result = node(std::move(alts));
    compiled_.emplace(&spec, result);
    return result;
}

std::string_view trim_json_ws_right(std::string_view sv) {
    while (!sv.empty()) {
        const char c = sv.back();
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') sv.remove_suffix(1);
        else break;
    }
    return sv;
}

class StructuredVocabulary {
public:
    struct Node { int edge = -1; std::vector<int> tokens; };
    struct Edge { unsigned char byte; int next; int sibling; };
    std::vector<Node> nodes{1};
    std::vector<Edge> edges;
    std::vector<std::string> raw_tokens;
    std::vector<uint8_t> string_body_mask;
    std::vector<uint32_t> string_body_words;
    std::vector<int> non_string_body_ids;
    std::vector<std::pair<int, std::string>> closing_strings;
    std::vector<std::pair<int, std::string>> reasoning_tails;
    std::unordered_map<int, std::string_view> reasoning_tail_by_id;

    explicit StructuredVocabulary(const Tokenizer& tok)
        : raw_tokens(tok.vocab_size()), string_body_mask(tok.vocab_size()),
          string_body_words((tok.vocab_size() + 31) / 32, 0) {
        non_string_body_ids.reserve(tok.vocab_size() / 4);
        for (int i = 0; i < (int)tok.vocab_size(); ++i) {
            if (tok.is_special_token(i)) {
                non_string_body_ids.push_back(i);
                continue;
            }
            const auto bytes = tok.decode_token_raw(i, true);
            if (bytes.empty()) {
                non_string_body_ids.push_back(i);
                continue;
            }
            raw_tokens[i] = bytes;
            // All supported reasoning end tags close with '>'. Only tokens with
            // bytes after that character can include an invalid JSON suffix.
            if (bytes.find('>') < bytes.size() - 1) reasoning_tails.emplace_back(i, bytes);
            const int end_of_string = string_token_end(bytes);
            if (end_of_string == 0) {
                string_body_mask[i] = 1;
                string_body_words[i >> 5] |= 1u << (i & 31);
            } else {
                non_string_body_ids.push_back(i);
                if (end_of_string > 0) closing_strings.emplace_back(i, bytes.substr(end_of_string));
            }
            int n = 0;
            for (const unsigned char byte : bytes) {
                int e = nodes[n].edge;
                while (e >= 0 && edges[e].byte != byte) e = edges[e].sibling;
                if (e < 0) {
                    e = (int)edges.size();
                    edges.push_back({byte, (int)nodes.size(), nodes[n].edge});
                    nodes[n].edge = e;
                    nodes.emplace_back();
                }
                n = edges[e].next;
            }
            nodes[n].tokens.push_back(i);
        }
        reasoning_tail_by_id.reserve(reasoning_tails.size() * 2 + 1);
        for (const auto& [id, bytes] : reasoning_tails) {
            reasoning_tail_by_id.emplace(id, std::string_view(bytes));
        }
    }
};

int JsonGrammar::intern_locked(Stacks pending_stacks) const {
    std::set<Rule> ready, visited;
    while (!pending_stacks.empty()) {
        Rule path = std::move(pending_stacks.back());
        pending_stacks.pop_back();
        if (path.size() > 4096 || visited.size() > 4096) bad_schema("grammar state is too complex");
        if (path.empty() || path.back() < 0) {
            ready.insert(std::move(path));
            continue;
        }
        if (!visited.insert(path).second) continue;
        const int rule = path.back();
        path.pop_back();
        for (const auto& alt : rules[rule]) {
            Rule next = path;
            next.insert(next.end(), alt.rbegin(), alt.rend());
            pending_stacks.push_back(std::move(next));
        }
    }
    Stacks normalized(ready.begin(), ready.end());
    const auto existing = state_ids_.find(normalized);
    if (existing != state_ids_.end()) return existing->second;
    if (dfa_.size() >= 8192) bad_schema("too many grammar states");
    const int id = (int)dfa_.size();
    state_ids_.emplace(normalized, id);
    dfa_.emplace_back(std::move(normalized));
    return id;
}

int JsonGrammar::transit_locked(int state, unsigned char byte) const {
    int result = dfa_[state].transitions[byte];
    if (result >= 0) return result;
    Stacks next;
    for (const Rule& path : dfa_[state].stacks) {
        if (!path.empty() && terms[-path.back() - 1].test(byte)) {
            Rule rest = path;
            rest.pop_back();
            next.push_back(std::move(rest));
        }
    }
    result = intern_locked(std::move(next));
    dfa_[state].transitions[byte] = result;
    return result;
}

int JsonGrammar::consume_locked(int s, std::string_view bytes) const {
    if (dfa_[s].stacks.empty()) return -1;
    for (const unsigned char byte : bytes) {
        s = transit_locked(s, byte);
        if (dfa_[s].stacks.empty()) return -1;
    }
    return s;
}

bool JsonGrammar::free_string_locked(int state) const {
    for (const Rule& path : dfa_[state].stacks) {
        if (path.size() < 2 || path.back() != string_plain ||
            path[path.size() - 2] != string_body) continue;
        Rule body = path;
        body.pop_back();
        // The same closure proves there are no other active alternatives (e.g. an enum).
        return intern_locked({std::move(body)}) == state;
    }
    return false;
}

JsonGrammar::StateFlags JsonGrammar::state_flags(int state) const {
    std::lock_guard<std::mutex> lock(cache_mu_);
    const auto& stacks = dfa_[state].stacks;
    return {!stacks.empty() && stacks.front().empty(), stacks.size() == 1};
}

int JsonGrammar::consume(int state, std::string_view bytes) const {
    std::lock_guard<std::mutex> lock(cache_mu_);
    return consume_locked(state, bytes);
}

JsonGrammar::VocabMaskCache& JsonGrammar::vocab_cache_locked(
    const std::shared_ptr<const StructuredVocabulary>& vocab) const {
    for (auto& entry : vocab_caches_) {
        if (!entry.vocab.owner_before(vocab) && !vocab.owner_before(entry.vocab)) return entry;
    }
    std::erase_if(vocab_caches_, [](const VocabMaskCache& entry) { return entry.vocab.expired(); });
    auto& created = vocab_caches_.emplace_back();
    created.vocab = vocab;
    return created;
}

// Only the syntax-derived mask is cached. Schema equality and oneOf checks use the per-request text.
std::shared_ptr<const JsonGrammar::CachedMask> JsonGrammar::candidates_locked(
    VocabMaskCache& vc, const StructuredVocabulary& vocabulary, int state) const {
    if (const auto found = vc.mask_cache.find(state); found != vc.mask_cache.end()) {
        ++mask_hits_;
        return found->second;
    }
    ++mask_misses_;
    if (vc.mask_cache.size() >= kMaxCompactMasks) {
        vc.mask_cache.clear();
        vc.dense_mask_count = 0;
    }
    auto entry = std::make_shared<CachedMask>();
    const auto mark = [&](int s) -> uint8_t {
        return (!object_only && accepting_locked(s) && dfa_[s].stacks.size() == 1) ? 2 : 1;
    };
    if (free_string_locked(state)) {
        entry->kind = CachedMask::Kind::FreeString;
        const int closing = transit_locked(state, '"');
        entry->entries.reserve(vocabulary.closing_strings.size());
        for (const auto& [token, tail] : vocabulary.closing_strings) {
            const int next = consume_locked(closing, tail);
            if (next >= 0) entry->entries.emplace_back(token, mark(next));
        }
        return vc.mask_cache.emplace(state, std::move(entry)).first->second;
    }
    std::vector<std::pair<int, uint8_t>> sparse;
    sparse.reserve(256);
    std::vector<uint8_t> dense;
    bool is_dense = false;
    std::vector<std::pair<int, int>> pending_walk{{0, state}};
    while (!pending_walk.empty()) {
        const auto [n, s] = pending_walk.back();
        pending_walk.pop_back();
        const auto& node = vocabulary.nodes[n];
        const uint8_t status = mark(s);
        for (int token : node.tokens) {
            if (!is_dense) {
                if (sparse.size() < kSparseLimit) {
                    sparse.emplace_back(token, status);
                } else {
                    dense.assign(vocabulary.string_body_mask.size(), 0);
                    for (const auto& [t, st] : sparse) dense[t] = st;
                    sparse.clear();
                    sparse.shrink_to_fit();
                    dense[token] = status;
                    is_dense = true;
                }
            } else {
                dense[token] = status;
            }
        }
        for (int e = node.edge; e >= 0; e = vocabulary.edges[e].sibling) {
            const auto& edge = vocabulary.edges[e];
            const int next = transit_locked(s, edge.byte);
            if (!dfa_[next].stacks.empty()) pending_walk.emplace_back(edge.next, next);
        }
    }
    if (is_dense) {
        size_t dense_total = 0;
        for (const auto& cache : vocab_caches_) dense_total += cache.dense_mask_count;
        if (dense_total >= kMaxDenseMasks) {
            for (auto& cache : vocab_caches_) {
                for (auto it = cache.mask_cache.begin(); it != cache.mask_cache.end();) {
                    if (it->second->kind == CachedMask::Kind::Dense) it = cache.mask_cache.erase(it);
                    else ++it;
                }
                cache.dense_mask_count = 0;
            }
        }
        entry->kind = CachedMask::Kind::Dense;
        entry->dense = std::move(dense);
        entry->packed.resize((entry->dense.size() + 31) / 32);
        for (int id = 0; id < (int)entry->dense.size(); ++id) {
            if (entry->dense[id] == 1) entry->packed[id >> 5] |= 1u << (id & 31);
            if (entry->dense[id] == 2) entry->conditional.push_back(id);
        }
        ++vc.dense_mask_count;
    } else {
        entry->kind = CachedMask::Kind::Sparse;
        entry->entries = std::move(sparse);
    }
    return vc.mask_cache.emplace(state, std::move(entry)).first->second;
}

std::shared_ptr<const JsonGrammar::CachedMask> JsonGrammar::candidates(
    const std::shared_ptr<const StructuredVocabulary>& vocab, int state) const {
    std::lock_guard<std::mutex> lock(cache_mu_);
    auto& vc = vocab_cache_locked(vocab);
    return candidates_locked(vc, *vocab, state);
}

// Jump-forward reads the candidate set of a DFA state through this summary, so a state seen before answers
// |A| == 1 from at most kForcedTopK entries instead of a vocabulary scan. The first query of a state pays
// one candidates() walk, which a following mask() of that state reuses from mask_cache. A state's candidates
// depend only on the state, so a summary never expires; the schema check of status-2 candidates reads the
// current per-request text and runs on every query.
std::shared_ptr<const JsonGrammar::ForcedSummary> JsonGrammar::forced_summary(
    const std::shared_ptr<const StructuredVocabulary>& vocab, int state) const {
    std::lock_guard<std::mutex> lock(cache_mu_);
    auto& vc = vocab_cache_locked(vocab);
    if (const auto found = vc.forced_summaries.find(state); found != vc.forced_summaries.end()) {
        return found->second;
    }
    const auto cm_ptr = candidates_locked(vc, *vocab, state);
    const auto& cm = *cm_ptr;
    const auto& vocabulary = *vocab;
    auto summary = std::make_shared<ForcedSummary>();
    size_t total = 0;
    if (cm.kind == CachedMask::Kind::Sparse) {
        for (const auto& [tok_id, st] : cm.entries) {
            summary->plain += (st == 1);
            if (++total <= kForcedTopK) summary->few.emplace_back(tok_id, st);
        }
    } else if (cm.kind == CachedMask::Kind::FreeString) {
        const int body_plain = (int)vocabulary.string_body_mask.size() - (int)vocabulary.non_string_body_ids.size();
        summary->plain = body_plain;
        total = (size_t)body_plain;
        for (const auto& [tok_id, st] : cm.entries) {
            summary->plain += (st == 1);
            ++total;
        }
        if (total <= kForcedTopK) {
            for (int i = 0; i < (int)vocabulary.string_body_mask.size(); ++i)
                if (vocabulary.string_body_mask[i]) summary->few.emplace_back(i, uint8_t{1});
            for (const auto& [tok_id, st] : cm.entries) summary->few.emplace_back(tok_id, st);
        }
    } else {
        for (int i = 0; i < (int)cm.dense.size(); ++i) {
            if (!cm.dense[i]) continue;
            summary->plain += cm.dense[i] == 1;
            if (++total <= kForcedTopK) summary->few.emplace_back(i, cm.dense[i]);
        }
    }
    if (total > kForcedTopK) {
        summary->wide = true;
        summary->few = {};
    }
    return vc.forced_summaries.emplace(state, std::move(summary)).first->second;
}

StructuredGrammarStats JsonGrammar::cache_stats() const {
    std::lock_guard<std::mutex> lock(cache_mu_);
    size_t masks = 0;
    for (const auto& entry : vocab_caches_) {
        if (!entry.vocab.expired()) masks += entry.mask_cache.size();
    }
    return {dfa_.size(), masks, mask_hits_, mask_misses_};
}


// ============================================================================
// Live-repository constrained string integration
// ============================================================================

struct LiveFieldConstraint {
    bool path = false;
    bool substring = false;
    bool require_unique_close = false;
    m5::XeLineWindow window{};
    bool annotated() const noexcept { return path || substring; }
};

struct LiveSchemaInfo {
    bool uses = false;
    LiveFieldConstraint root;
    std::unordered_map<std::string, LiveFieldConstraint> fields;
};

inline bool live_annotation_bool(const JsonVal& schema, const char* key, bool& present) {
    present = schema.has(key);
    if (!present) return false;
    const auto& v = schema.at(key);
    if (v.type != JsonVal::Bool) bad_schema(std::string(key) + " must be boolean");
    return v.b;
}

inline m5::XeLineWindow live_annotation_window(const JsonVal& schema) {
    m5::XeLineWindow out;
    if (!schema.has("x-xe-line-window")) return out;
    const auto& v = schema.at("x-xe-line-window");
    if (v.type != JsonVal::Array || v.arr.size() != 2 ||
        !v.arr[0].is_integral_number() || !v.arr[1].is_integral_number()) {
        bad_schema("x-xe-line-window must be [start_line,end_line]");
    }
    const int64_t a = v.arr[0].i64, b = v.arr[1].i64;
    if (a < 1 || b < a || b > std::numeric_limits<uint32_t>::max()) {
        bad_schema("x-xe-line-window must be a positive nondecreasing uint32 range");
    }
    out.start_line = static_cast<uint32_t>(a);
    out.end_line = static_cast<uint32_t>(b);
    return out;
}

inline bool schema_has_live_annotation_recursive(const JsonVal& v, size_t depth = 0) {
    if (depth > 64) bad_schema("live-repository annotation search is too deep");
    if (v.type == JsonVal::Object) {
        for (const auto& [key, child] : v.obj) {
            if (key == "x-xe-live-path" || key == "x-xe-live-substring" ||
                key == "x-xe-require-unique-close" || key == "x-xe-line-window") return true;
            if (schema_has_live_annotation_recursive(child, depth + 1)) return true;
        }
    } else if (v.type == JsonVal::Array) {
        for (const auto& child : v.arr)
            if (schema_has_live_annotation_recursive(child, depth + 1)) return true;
    }
    return false;
}

inline bool schema_type_is_string(const JsonVal& schema) {
    return schema.has("type") && schema.at("type").type == JsonVal::String && schema.at("type").str == "string";
}

inline LiveSchemaInfo analyze_live_schema(const JsonVal& schema) {
    LiveSchemaInfo info;
    if (!schema_has_live_annotation_recursive(schema)) return info;
    std::set<const JsonVal*> supported;
    const auto read_field = [&](const JsonVal& node) {
        LiveFieldConstraint f;
        bool present = false;
        f.path = live_annotation_bool(node, "x-xe-live-path", present);
        f.substring = live_annotation_bool(node, "x-xe-live-substring", present);
        f.require_unique_close = live_annotation_bool(node, "x-xe-require-unique-close", present);
        f.window = live_annotation_window(node);
        if (f.path && f.substring) bad_schema("x-xe-live-path and x-xe-live-substring are mutually exclusive");
        if ((f.require_unique_close || f.window.active()) && !f.substring)
            bad_schema("unique-close and line-window annotations require x-xe-live-substring");
        if (f.annotated() && !schema_type_is_string(node))
            bad_schema("live-repository annotations are supported only on type:string schemas");
        return f;
    };

    if (schema_type_is_string(schema)) {
        info.root = read_field(schema);
        if (info.root.annotated()) supported.insert(&schema);
    } else if (schema.has("type") && schema.at("type").type == JsonVal::String && schema.at("type").str == "object" &&
               schema.has("properties")) {
        for (const auto& [name, child] : schema.at("properties").obj) {
            auto f = read_field(child);
            if (!f.annotated()) continue;
            supported.insert(&child);
            info.fields.emplace(name, f);
        }
    }

    std::function<void(const JsonVal&, size_t)> validate_placement = [&](const JsonVal& node, size_t depth) {
        if (depth > 64) bad_schema("live-repository annotation placement is too deep");
        if (node.type == JsonVal::Object) {
            const auto true_flag = [&](const char* key) {
                return node.has(key) && node.at(key).type == JsonVal::Bool && node.at(key).b;
            };
            const bool annotated = true_flag("x-xe-live-path") || true_flag("x-xe-live-substring") ||
                                   true_flag("x-xe-require-unique-close") || node.has("x-xe-line-window");
            if (annotated && !supported.contains(&node)) {
                bad_schema("live-repository annotations must be on the root string or direct object string properties");
            }
            for (const auto& [_, child] : node.obj) validate_placement(child, depth + 1);
        } else if (node.type == JsonVal::Array) {
            for (const auto& child : node.arr) validate_placement(child, depth + 1);
        }
    };
    validate_placement(schema, 0);

    info.uses = info.root.annotated() || !info.fields.empty();
    if (!info.uses) return info;
    if (info.root.substring) bad_schema("x-xe-live-substring on a root string has no sibling live path field");

    std::optional<std::string> path_key;
    for (const auto& [name, f] : info.fields) {
        if (f.path) {
            if (path_key) bad_schema("exactly one x-xe-live-path string property is supported per schema");
            path_key = name;
        }
    }
    const bool path_required = schema.has("required") &&
        std::ranges::any_of(schema.at("required").arr, [&](const JsonVal& v) {
            return v.type == JsonVal::String && path_key && v.str == *path_key;
        });
    for (const auto& [name, f] : info.fields) {
        if (!f.substring) continue;
        if (!path_key) bad_schema("x-xe-live-substring requires a sibling x-xe-live-path string property");
        if (!path_required) bad_schema("the x-xe-live-path property must be required when x-xe-live-substring is used");
        // compile() emits object properties in lexicographic order. Requiring the path
        // first makes target activation deterministic instead of silently unconstrained.
        if (!(*path_key < name)) {
            bad_schema("the x-xe-live-path property must sort before every x-xe-live-substring property");
        }
    }
    return info;
}

inline std::string decode_json_key_bytes(std::string_view encoded) {
    std::string out;
    const auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < encoded.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(encoded[i]);
        if (c != '\\') {
            out.push_back(static_cast<char>(c));
            continue;
        }
        if (++i >= encoded.size()) throw std::runtime_error("truncated JSON key escape");
        const char e = encoded[i];
        switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (i + 4 >= encoded.size()) throw std::runtime_error("truncated JSON key unicode escape");
                uint32_t cp = 0;
                for (int k = 0; k < 4; ++k) {
                    const int h = hex(encoded[++i]);
                    if (h < 0) throw std::runtime_error("invalid JSON key unicode escape");
                    cp = (cp << 4) | static_cast<uint32_t>(h);
                }
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 < encoded.size() && encoded[i + 1] == '\\' && encoded[i + 2] == 'u') {
                    uint32_t lo = 0;
                    bool ok = true;
                    for (int k = 0; k < 4; ++k) {
                        const int h = hex(encoded[i + 3 + k]);
                        if (h < 0) { ok = false; break; }
                        lo = (lo << 4) | static_cast<uint32_t>(h);
                    }
                    if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        i += 6;
                    }
                }
                json_append_utf8(out, cp);
                break;
            }
            default: throw std::runtime_error("invalid JSON key escape");
        }
    }
    return out;
}

inline std::vector<std::string> scan_live_repo_paths(const std::filesystem::path& root) {
    struct Item { std::filesystem::path abs; std::string rel; unsigned depth; };
    std::vector<Item> stack{{root, "", 0}};
    std::vector<std::string> paths;
    size_t visited = 0;
    while (!stack.empty()) {
        auto item = std::move(stack.back());
        stack.pop_back();
        if (++visited > 20000 || item.depth > 32) break;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(item.abs, std::filesystem::directory_options::skip_permission_denied, ec), end;
             !ec && it != end; it.increment(ec)) {
            const auto& entry = *it;
            std::error_code sec;
            if (entry.is_symlink(sec) || sec) continue;
            const std::string name = entry.path().filename().string();
            const std::string rel = item.rel.empty() ? name : item.rel + "/" + name;
            if (name == ".git") continue;
            if (entry.is_directory(sec) && !sec) {
                stack.push_back({entry.path(), rel, item.depth + 1});
            } else if (entry.is_regular_file(sec) && !sec &&
                       !m5::forbidden_repo_component_or_secret(std::filesystem::path(rel), false)) {
                paths.push_back(rel);
            }
        }
    }
    std::sort(paths.begin(), paths.end());
    paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
    return paths;
}

class LiveRepoConstraintRuntimeImpl final : public LiveRepoConstraintRuntime {
public:
    LiveRepoConstraintRuntimeImpl(const Tokenizer& tokenizer, const std::string& root)
        : gate(root),
          vocab(m5::TargetVocabIndex::build(tokenizer)),
          paths(m5::LiveRepoPathIndex::build(scan_live_repo_paths(gate.root()))),
          cache(gate, vocab, {}, 256ull * 1024ull * 1024ull, 4ull * 1024ull * 1024ull, 1) {}

    // Path inventory is refreshed once per structured request. Existing requests keep
    // their immutable shared snapshot; a replacement or deletion can only fail closed
    // later because every file read is independently descriptor-confined and fingerprinted.
    void refresh_paths() {
        auto fresh = m5::LiveRepoPathIndex::build(scan_live_repo_paths(gate.root()));
        std::lock_guard<std::mutex> lock(paths_mu);
        if (fresh->paths != paths->paths) paths = std::move(fresh);
    }

    std::shared_ptr<const m5::LiveRepoPathIndex> current_paths() const {
        std::lock_guard<std::mutex> lock(paths_mu);
        return paths;
    }

    m5::RepoGroundingRoot gate;
    std::shared_ptr<m5::TargetVocabIndex> vocab;
    mutable std::mutex paths_mu;
    std::shared_ptr<m5::LiveRepoPathIndex> paths;
    m5::RepoIndexCache cache;
};

struct LiveController {
    struct Frame {
        char kind = '{';
        int phase = 0; // object: key,colon,value,comma; array: value,comma
    };

    enum class DelegateKind : uint8_t { None, Path, Substring };

    LiveSchemaInfo info;
    std::shared_ptr<LiveRepoConstraintRuntimeImpl> runtime;
    const JsonGrammar* grammar = nullptr;
    std::vector<Frame> frames;
    bool in_string = false;
    bool string_escape = false;
    bool string_is_key = false;
    bool root_value_started = false;
    std::string encoded_key;
    std::string current_key;
    std::string active_key;
    DelegateKind active = DelegateKind::None;
    std::unique_ptr<m5::RepoPathMasker> path_masker;
    std::unique_ptr<m5::TargetSubstringMasker> substring_masker;
    std::string selected_path;
    std::optional<m5::RepoIndexKey> selected_path_key;

    LiveController() = default;
    LiveController(LiveSchemaInfo schema_info, std::shared_ptr<LiveRepoConstraintRuntimeImpl> rt,
                   const JsonGrammar* g)
        : info(std::move(schema_info)), runtime(std::move(rt)), grammar(g) {}
    LiveController(const LiveController& other)
        : info(other.info), runtime(other.runtime), grammar(other.grammar), frames(other.frames),
          in_string(other.in_string), string_escape(other.string_escape), string_is_key(other.string_is_key),
          root_value_started(other.root_value_started),
          encoded_key(other.encoded_key), current_key(other.current_key), active_key(other.active_key),
          active(other.active), selected_path(other.selected_path), selected_path_key(other.selected_path_key) {
        if (other.path_masker) path_masker = std::make_unique<m5::RepoPathMasker>(*other.path_masker);
        if (other.substring_masker) substring_masker = std::make_unique<m5::TargetSubstringMasker>(*other.substring_masker);
    }
    LiveController& operator=(const LiveController& other) {
        if (this == &other) return *this;
        info = other.info;
        runtime = other.runtime;
        grammar = other.grammar;
        frames = other.frames;
        in_string = other.in_string;
        string_escape = other.string_escape;
        string_is_key = other.string_is_key;
        root_value_started = other.root_value_started;
        encoded_key = other.encoded_key;
        current_key = other.current_key;
        active_key = other.active_key;
        active = other.active;
        selected_path = other.selected_path;
        selected_path_key = other.selected_path_key;
        path_masker.reset();
        substring_masker.reset();
        if (other.path_masker) path_masker = std::make_unique<m5::RepoPathMasker>(*other.path_masker);
        if (other.substring_masker) substring_masker = std::make_unique<m5::TargetSubstringMasker>(*other.substring_masker);
        return *this;
    }

    const LiveFieldConstraint* constraint_for_key(const std::string& key) const {
        const auto it = info.fields.find(key);
        return it == info.fields.end() ? nullptr : &it->second;
    }

    void finish_value() {
        if (frames.empty()) return;
        if (frames.back().kind == '{') frames.back().phase = 3;
        else frames.back().phase = 1;
    }

    bool at_constrained_value_start() const {
        if (active != DelegateKind::None || in_string) return false;
        if (frames.empty()) return info.root.annotated() && !root_value_started;
        if (frames.size() != 1 || frames.back().kind != '{' || frames.back().phase != 2) return false;
        const auto* f = constraint_for_key(current_key);
        return f && f->annotated();
    }

    // Consumes plain outer JSON bytes until the end or until a constrained string opens.
    // The returned count includes the opening quote when entry is true; content bytes are left to the delegate.
    std::pair<size_t, bool> scan_until_entry(std::string_view bytes) {
        for (size_t i = 0; i < bytes.size(); ++i) {
            const unsigned char c = static_cast<unsigned char>(bytes[i]);
            if (in_string) {
                if (string_escape) {
                    if (string_is_key) encoded_key.push_back(static_cast<char>(c));
                    string_escape = false;
                } else if (c == '\\') {
                    if (string_is_key) encoded_key.push_back(static_cast<char>(c));
                    string_escape = true;
                } else if (c == '"') {
                    in_string = false;
                    if (string_is_key) {
                        current_key = decode_json_key_bytes(encoded_key);
                        if (!frames.empty() && frames.back().kind == '{') frames.back().phase = 1;
                    } else {
                        finish_value();
                    }
                } else if (string_is_key) {
                    encoded_key.push_back(static_cast<char>(c));
                }
                continue;
            }
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            if (c == '"') {
                const bool object_key = !frames.empty() && frames.back().kind == '{' && frames.back().phase == 0;
                string_is_key = object_key;
                encoded_key.clear();
                if (!object_key) {
                    bool constrained = false;
                    if (frames.empty()) constrained = info.root.annotated() && !root_value_started;
                    else if (frames.size() == 1 && frames.back().kind == '{' && frames.back().phase == 2) {
                        const auto* f = constraint_for_key(current_key);
                        constrained = f && f->annotated();
                    }
                    if (constrained) {
                        if (frames.empty()) root_value_started = true;
                        active_key = frames.empty() ? std::string() : current_key;
                        in_string = true;
                        string_escape = false;
                        return {i + 1, true};
                    }
                }
                in_string = true;
                string_escape = false;
                continue;
            }
            if (c == '{' || c == '[') {
                frames.push_back({static_cast<char>(c), 0});
                continue;
            }
            if (c == '}' || c == ']') {
                if (!frames.empty()) frames.pop_back();
                finish_value();
                continue;
            }
            if (c == ':' && !frames.empty() && frames.back().kind == '{') {
                frames.back().phase = 2;
                continue;
            }
            if (c == ',' && !frames.empty()) {
                frames.back().phase = 0;
                continue;
            }
        }
        return {bytes.size(), false};
    }

    m5::OuterFollowMask outer_follow_for(int grammar_start, const std::string& outer_bytes,
                                         const std::string& committed_text) const {
        const int after_open = grammar->consume(grammar_start, outer_bytes);
        if (after_open < 0) throw std::runtime_error("live-repository opening quote is not grammar-valid");
        const std::string text_at_open = committed_text + outer_bytes;
        const JsonGrammar* g = grammar;
        return runtime->vocab->build_outer_follow_mask([g, after_open, text_at_open](std::string_view suffix) {
            std::string close;
            close.reserve(suffix.size() + 1);
            close.push_back('"');
            close.append(suffix);
            const int next = g->consume(after_open, close);
            if (next < 0) return false;
            const auto flags = g->state_flags(next);
            return !flags.accepting || g->documents_match(text_at_open + close);
        });
    }

    void activate(const std::string& key, int grammar_start, const std::string& outer_bytes,
                  const std::string& committed_text) {
        const LiveFieldConstraint* f = nullptr;
        if (frames.empty()) f = &info.root;
        else {
            const auto it = info.fields.find(key);
            if (it != info.fields.end()) f = &it->second;
        }
        if (!f || !f->annotated()) throw std::runtime_error("live-repository activation without annotation");
        auto outer = outer_follow_for(grammar_start, outer_bytes, committed_text);
        if (f->path) {
            path_masker = std::make_unique<m5::RepoPathMasker>(runtime->current_paths(), runtime->vocab, std::move(outer));
            active = DelegateKind::Path;
            return;
        }
        if (selected_path.empty()) throw std::runtime_error("live substring target has no captured repository path");
        std::shared_ptr<const m5::LiveFileSamIndex> sam;
        if (selected_path_key) sam = runtime->cache.wait_ready(*selected_path_key, std::chrono::milliseconds(2));
        if (!sam) sam = runtime->cache.get_or_build(selected_path, f->window);
        m5::TargetSubstringOptions opts;
        opts.require_unique_close = f->require_unique_close;
        opts.terminal_policy = m5::UniqueCloseTerminalPolicy::FailClosed;
        substring_masker = std::make_unique<m5::TargetSubstringMasker>(sam, std::move(outer), 1, opts);
        active = DelegateKind::Substring;
    }

    bool delegate_closed() const noexcept {
        if (active == DelegateKind::Path) return path_masker && path_masker->closed();
        if (active == DelegateKind::Substring) return substring_masker && substring_masker->closed();
        return false;
    }

    std::string delegate_suffix() const {
        if (active == DelegateKind::Path && path_masker) return path_masker->outer_suffix_emitted();
        if (active == DelegateKind::Substring && substring_masker) return substring_masker->outer_suffix_emitted();
        return {};
    }

    bool accept_delegate_bytes(std::string_view bytes) {
        if (active == DelegateKind::Path) return path_masker && path_masker->accept_bytes(bytes);
        if (active == DelegateKind::Substring) return substring_masker && substring_masker->accept_bytes(bytes);
        return false;
    }

    // Transactionally consume one tokenizer fragment. Controlled string content is removed
    // from outer_bytes; opening/closing quotes and ordinary JSON syntax remain in exact order.
    bool process_token(std::string_view bytes, std::string& outer_bytes,
                       int grammar_start, const std::string& committed_text) {
        size_t pos = 0;
        while (pos < bytes.size()) {
            if (active != DelegateKind::None) {
                const std::string_view rem = bytes.substr(pos);
                if (!accept_delegate_bytes(rem)) return false;
                if (!delegate_closed()) return true;
                const std::string suffix = delegate_suffix();
                const size_t through_quote = rem.size() - suffix.size();
                if (through_quote == 0) return false;
                pos += through_quote;
                outer_bytes.push_back('"');
                if (active == DelegateKind::Path && path_masker) {
                    selected_path = path_masker->raw_path_emitted();
                    try {
                        selected_path_key = runtime->cache.prefetch_async(selected_path);
                    } catch (...) {
                        return false;
                    }
                }
                active = DelegateKind::None;
                path_masker.reset();
                substring_masker.reset();
                in_string = false;
                finish_value();
                continue;
            }
            const auto [n, entry] = scan_until_entry(bytes.substr(pos));
            if (n == 0) return false;
            const size_t scan_pos = pos;
            outer_bytes.append(bytes.substr(pos, n));
            pos += n;
            if (entry) {
                try {
                    activate(active_key, grammar_start, outer_bytes, committed_text);
                } catch (...) {
                    return false;
                }
            }
            if (pos == scan_pos) return false;
        }
        return true;
    }
};


struct StructuredOutput::State {
    std::shared_ptr<const JsonGrammar> owner;
    const JsonGrammar& grammar;
    const Tokenizer& tok;
    std::shared_ptr<const StructuredVocabulary> vocabulary;
    bool thinking;
    int thinking_start;
    std::string delimiter;
    std::string pending;
    std::string text;
    mutable std::string status2_scratch_;
    int current;
    std::shared_ptr<LiveRepoConstraintRuntimeImpl> live_runtime;
    std::unique_ptr<LiveController> live;
    std::vector<uint32_t> gpu_base, gpu_words;
    // A resolved base belongs to one prefix on this request, not merely to its syntax DFA state:
    // text-dependent schema validation and reasoning suffixes make the same DFA prefix-specific.
    int gpu_base_vocab = -1;
    bool gpu_done = false;
    std::string gpu_joined;

    State(std::shared_ptr<const JsonGrammar> g, const Tokenizer& t, std::shared_ptr<const StructuredVocabulary> v,
          bool think, std::string_view end, int start, std::shared_ptr<LiveRepoConstraintRuntime> live_repo)
        : owner(std::move(g)), grammar(*owner), tok(t),
          vocabulary(v ? std::move(v) : build_structured_vocabulary(t)),
          thinking(think), thinking_start(start), delimiter(end),
          current(grammar.initial_state()),
          gpu_base((vocabulary->raw_tokens.size() + 31) / 32),
          gpu_words((vocabulary->raw_tokens.size() + 31) / 32) {
        const LiveSchemaInfo live_info = analyze_live_schema(grammar.schema);
        if (!live_info.uses) return;
        live_runtime = std::dynamic_pointer_cast<LiveRepoConstraintRuntimeImpl>(live_repo);
        if (!live_runtime) {
            throw std::invalid_argument(
                "response_format uses live-repository annotations but --repo-grounding-root is disabled");
        }
        live_runtime->refresh_paths();
        live = std::make_unique<LiveController>(live_info, live_runtime, &grammar);
    }

    bool live_boundary_allows(int token) const {
        if (!live || token < 0 || token >= static_cast<int>(vocabulary->raw_tokens.size())) return true;
        try {
            LiveController probe(*live);
            std::string outer;
            return probe.process_token(vocabulary->raw_tokens[token], outer, current, text);
        } catch (...) {
            return false;
        }
    }

    void apply_live_boundary(float* logits, int size) {
        if (!live || !live->at_constrained_value_start()) return;
        constexpr float blocked = -std::numeric_limits<float>::infinity();
        bool any = false;
        for (int id = 0; id < size; ++id) {
            if (!std::isfinite(logits[id])) continue;
            if (!live_boundary_allows(id)) logits[id] = blocked;
            else any = true;
        }
        if (!any) throw std::runtime_error("no valid token can enter the live-repository constrained string");
    }

    bool status2_matches(int token, std::unordered_map<std::string_view, bool>& memo) const {
        const std::string_view trimmed = trim_json_ws_right(vocabulary->raw_tokens[token]);
        if (const auto it = memo.find(trimmed); it != memo.end()) return it->second;
        if (status2_scratch_.size() < text.size() ||
            std::memcmp(status2_scratch_.data(), text.data(), text.size()) != 0) {
            status2_scratch_.assign(text);
        } else {
            status2_scratch_.resize(text.size());
        }
        status2_scratch_.append(trimmed);
        const bool ok = grammar.documents_match(status2_scratch_);
        memo.emplace(trimmed, ok);
        return ok;
    }

    // The single token mask() leaves finite in this state when it is not EOS, else -1. Mirrors mask() line by
    // line for a logits row of at least vocabulary size.
    int forced_token(const std::set<int>& eos) {
        // Dynamic file-content constraints are intentionally outside Agentic Turbo's
        // static forced-summary proof. Disable jump-forward rather than approximate it.
        if (live) return -1;
        if (thinking || thinking_start >= 0) return -1;
        const auto flags = grammar.state_flags(current);
        const bool done = flags.accepting && grammar.documents_match(text);
        // A complete document keeps every EOS id allowed (EOS is in A); a terminal one allows nothing else.
        if (done && (flags.single_stack || std::ranges::any_of(eos, [](int id) { return id >= 0; })))
            return -1;
        int found = -1, count = 0;
        std::unordered_map<std::string_view, bool> doc_memo;
        const auto visit = [&](int token, uint8_t status) {
            if (eos.contains(token)) return true;
            if (status == 2 && !status2_matches(token, doc_memo)) return true;
            found = token;
            return ++count < 2;
        };
        const auto summary_ptr = grammar.forced_summary(vocabulary, current);
        const auto& summary = *summary_ptr;
        if (!summary.wide) {
            for (const auto& [token, status] : summary.few)
                if (!visit(token, status)) return -1;
        } else {
            // Each EOS id removes at most one status-1 candidate.
            if (summary.plain - (int)eos.size() >= 2) return -1;
            const auto cm_ptr = grammar.candidates(vocabulary, current);
            const auto& cm = *cm_ptr;
            if (cm.kind == JsonGrammar::CachedMask::Kind::Sparse) {
                for (const auto& [token, status] : cm.entries)
                    if (!visit(token, status)) return -1;
            } else if (cm.kind == JsonGrammar::CachedMask::Kind::FreeString) {
                for (int i = 0; i < (int)vocabulary->string_body_mask.size(); ++i)
                    if (vocabulary->string_body_mask[i] && !visit(i, 1)) return -1;
                for (const auto& [token, status] : cm.entries)
                    if (!visit(token, status)) return -1;
            } else {
                for (int i = 0; i < (int)cm.dense.size(); ++i)
                    if (cm.dense[i] && !visit(i, cm.dense[i])) return -1;
            }
        }
        return count == 1 ? found : -1;
    }
};

namespace {

std::shared_ptr<const JsonGrammar> cached_schema_grammar(const JsonVal& schema) {
    static constexpr size_t kMaxCachedGrammars = 64;
    struct SchemaGrammarCache {
        std::mutex mu;
        std::list<std::pair<std::string, std::shared_ptr<const JsonGrammar>>> lru;
        std::unordered_map<std::string,
                           std::list<std::pair<std::string, std::shared_ptr<const JsonGrammar>>>::iterator> index;
    };
    static SchemaGrammarCache cache;
    const std::string key = json_stringify_py(schema);
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        if (const auto it = cache.index.find(key); it != cache.index.end()) {
            cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
            return it->second->second;
        }
    }
    auto compiled = std::make_shared<const JsonGrammar>(schema, false);
    std::lock_guard<std::mutex> lock(cache.mu);
    if (const auto it = cache.index.find(key); it != cache.index.end()) {
        cache.lru.splice(cache.lru.begin(), cache.lru, it->second);
        return it->second->second;
    }
    if (cache.lru.size() >= kMaxCachedGrammars) {
        cache.index.erase(cache.lru.back().first);
        cache.lru.pop_back();
    }
    cache.lru.emplace_front(key, std::move(compiled));
    cache.index.emplace(cache.lru.front().first, cache.lru.begin());
    return cache.lru.front().second;
}

} // namespace

StructuredConstraintSpec parse_response_format(const JsonVal& body) {
    if (!body.has("response_format") || body.at("response_format").type == JsonVal::Null) return {};
    const auto& format = body.at("response_format");
    if (!format.has("type") || format.at("type").type != JsonVal::String)
        throw std::invalid_argument("response_format.type must be a string");
    const auto& type = format.at("type").str;
    if (type == "text") return {};
    if (type == "json_object") {
        static const auto kJsonObjectGrammar = std::make_shared<const JsonGrammar>(JsonVal{}, true);
        return {StructuredConstraintSpec::Mode::JsonObject, kJsonObjectGrammar, std::string{}, std::nullopt, std::nullopt};
    }
    if (type != "json_schema") throw std::invalid_argument("unsupported response_format.type " + type);
    if (!format.has("json_schema")) bad_schema("missing json_schema field");
    const auto& wrapper = format.at("json_schema");
    if (!wrapper.has("name") || wrapper.at("name").type != JsonVal::String || wrapper.at("name").str.empty())
        bad_schema("name must be a non-empty string");
    if (wrapper.has("strict") && wrapper.at("strict").type != JsonVal::Bool) bad_schema("strict must be boolean");
    if (!wrapper.has("schema")) bad_schema("missing schema");
    return {StructuredConstraintSpec::Mode::JsonSchema, cached_schema_grammar(wrapper.at("schema")), std::string{}, std::nullopt, std::nullopt};
}

StructuredGrammarStats grammar_cache_stats(const StructuredConstraintSpec& spec) {
    return spec.grammar ? spec.grammar->cache_stats() : StructuredGrammarStats{};
}

std::shared_ptr<const StructuredVocabulary> build_structured_vocabulary(const Tokenizer& tokenizer) {
    return std::make_shared<const StructuredVocabulary>(tokenizer);
}

// ADR-009 reply-header constraint state (ADR-009). Held instead of the JSON `State` when a
// request is constrained to open with the guidance header line. The DFA state *is* the partial
// match, so byte-at-a-time feeding works; `released` latches once the header line is complete.
// ADR-012: is `buf` a viable prefix of a well-formed Qwen tool-call body followed by the
// family's close delimiter? The body is JSON ({name, arguments}) or XML (function tag with
// parameter tags). `close` is the family's literal closing delimiter. Returns true iff `buf`
// can still grow into <body><close> (or already is one). Single source of truth for the gate.
static bool body_allows(const std::string& buf, std::string_view close) {
    if (buf.empty()) return true;
    // Skip leading whitespace: the model emits "<tool_call>\n<function=...", so the body
    // begins with a newline (or spaces) before the '{' or '<' that opens the call body.
    size_t start = 0;
    while (start < buf.size() && (buf[start] == ' ' || buf[start] == '\t' ||
                                  buf[start] == '\n' || buf[start] == '\r')) ++start;
    if (start >= buf.size()) return true; // only whitespace so far: still a viable prefix
    char c0 = buf[start];
    if (c0 != 0x7B && c0 != 0x3C) return false; // must start with { or <

    // JSON body: an object with a string name, optionally followed by the close delimiter.
    if (buf[start] == 0x7B) {
        if (!close.empty() && buf.size() >= close.size() &&
            buf.compare(buf.size() - close.size(), close.size(), close) == 0) {
            std::string inner = buf.substr(0, buf.size() - close.size());
            JsonVal jv;
            if (JsonParser::try_parse_strict(inner, jv, true, JsonParser::Order::Arguments))
                return jv.type == JsonVal::Object && jv.has("name") &&
                       jv.at("name").type == JsonVal::String;
            return false;
        }
        // Walk the object as a prefix: it must be able to grow into
        // {"name": <string> , ...} . Return false the moment it cannot.
        size_t i = start;
        auto ws = [&]() { while (i < buf.size() && (buf[i]==' '||buf[i]=='\t'||buf[i]=='\n'||buf[i]=='\r')) ++i; };
        ++i;                       // consume the '{'
        ws();
        if (i >= buf.size()) return true;            // just '{' so far
        if (buf[i] != '"') return false;             // first key must be a string
        ++i;
        std::string key;
        bool key_closed = false;
        while (i < buf.size()) {
            char c = buf[i];
            if (c == '\\') { if (i + 1 >= buf.size()) return true; i += 2; continue; }
            if (c == '"') { ++i; key_closed = true; break; }
            key.push_back(c);
            if (key.size() > 16) return false;       // "name" is 4 chars; longer is dead
            ++i;
        }
        if (key.size() > 4) return false;
        if (!std::string_view("name").starts_with(key)) return false;
        if (!key_closed) return true;                // key string still open: viable
        if (key != "name") return false;             // a full but wrong key is dead
        ws();
        if (i >= buf.size()) return true;            // {"name"  -> viable
        if (buf[i] != ':') return false;             // must be colon
        ++i; ws();
        if (i >= buf.size()) return true;            // {"name":  -> viable
        if (buf[i] != '"') return false;             // value must be the tool-name string
        ++i;
        bool val_closed = false;
        while (i < buf.size()) {
            char c = buf[i];
            if (c == '\\') { if (i + 1 >= buf.size()) return true; i += 2; continue; }
            if (c == '"') { ++i; val_closed = true; break; }
            ++i;
        }
        if (!val_closed) return true;                // name string still open: viable
        ws();
        if (i >= buf.size()) return true;            // complete name value: viable
        if (buf[i] == '}') return true;              // complete object, no arguments
        if (buf[i] == ',') return true;              // more keys may follow
        return false;                                // anything else is dead
    }

    // XML body: function tag ... close tag, then the close delimiter.
    static constexpr std::string_view fn_open = "<function=";
    if (buf.starts_with(fn_open)) {
        if (!close.empty() && buf.size() >= close.size() &&
            buf.compare(buf.size() - close.size(), close.size(), close) == 0) {
            std::string inner = buf.substr(0, buf.size() - close.size());
            return inner.find("</function>") != std::string::npos;
        }
        for (size_t p = buf.find('<', fn_open.size()); p != std::string::npos; p = buf.find('<', p + 1)) {
            std::string_view rest{buf.data() + p, buf.size() - p};
            if (rest.starts_with("<parameter=") || rest.starts_with("</parameter>") ||
                rest.starts_with("</function>") ||
                (!close.empty() && rest.starts_with(close))) continue;
            return false;
        }
        return true;
    }
    for (size_t k = 0; k < buf.size() && k < fn_open.size(); ++k) {
        if (buf[k] != fn_open[k]) return false;
    }
    return true;
}

struct StructuredOutput::HeaderState {
    std::shared_ptr<const HeaderGrammar> grammar;
    int state = 0;
    const Tokenizer& tok;
    std::shared_ptr<const StructuredVocabulary> vocabulary;
    bool thinking;
    int thinking_start;
    std::string delimiter;
    std::string pending;
    std::string text;
    std::vector<uint32_t> gpu_base, gpu_words;
    int gpu_base_vocab = -1;
    bool gpu_done = false;
    std::string gpu_joined;
    // ADR-012 (--no-prose): once the header releases, only a well-formed tool call may follow.
    // `tool_open` is the family's literal tool-call opening delimiter. `tool_open_configured`
    // distinguishes "--no-prose not requested" (false → post-header unconstrained) from
    // "requested but no literal opener exists" (true + empty → fail closed). `tool_match` is
    // the KMP prefix-match length into `tool_open` reached by the bytes emitted since release;
    // -1 means the opening delimiter completed and the call body has begun.
    std::string tool_open;
    int tool_match = 0;
    bool tool_open_configured = false;
    // Tool-call body tracking (only meaningful once tool_match < 0). `tool_body` accumulates
    // the call body between the opening delimiter and the close delimiter; `tool_body_dead`
    // latches true once the body can no longer complete a well-formed call (fail closed).
    // `tool_close` is the family's literal closing delimiter; once the accumulated body ends
    // with it, `tool_call_done` latches and any further bytes are rejected (no trailing prose).
    std::string tool_body;
    bool tool_body_dead = false;
    std::string tool_close;
    bool tool_call_done = false;
    // Latches true the moment the opening delimiter begins, and never resets. Unlike
    // tool_match (which returns to -1 once the delimiter completes) and tool_body (empty until
    // the first body byte), this distinguishes "no call ever started" from "delimiter done,"
    // so EOS may be admitted only before any call has begun.
    bool tool_call_started = false;
    // First EOS id seen by the mask paths, cached so the done-state can force a clean stop
    // even when a particular prepare_gpu_bitmask() overload is called without an EOS set.
    int cached_eos_id = -1;

    HeaderState(std::shared_ptr<const HeaderGrammar> g, const Tokenizer& t,
                std::shared_ptr<const StructuredVocabulary> v, bool think, std::string_view end, int start,
                std::optional<std::string> tool_open = std::nullopt,
                std::optional<std::string> tool_close = std::nullopt)
        : grammar(std::move(g)), state(grammar->initial_state()), tok(t),
          vocabulary(v ? std::move(v) : build_structured_vocabulary(t)),
          thinking(think), thinking_start(start), delimiter(end),
          gpu_base((vocabulary->raw_tokens.size() + 31) / 32),
          gpu_words((vocabulary->raw_tokens.size() + 31) / 32),
          tool_open(tool_open.value_or("")), tool_match(0),
          tool_open_configured(tool_open.has_value()),
          tool_close(tool_close.value_or("")) {}

    // ADR-012: post-release token gate. Returns false when the token may not be emitted after
    // the header released under --no-prose. `released` is the caller's pre-accept released
    // flag; while the header is still being written this returns true unconditionally.
    bool post_header_allows(int token, bool released) const {
        if (!header_no_prose_active(*this) || !released) return true;
        if (tool_open.empty()) return false; // configured but no literal opener: fail closed
        if (tool_match >= 0) {
            // Still matching the opening delimiter: the token must continue the *remaining*
            // delimiter, not the whole delimiter. After '<' is consumed (tool_match=1), the
            // next token must be a prefix of "TC>", not "<TC>".
            return token_is_tool_open_prefix(tok, token,
                                             std::string_view(tool_open).substr(tool_match));
        }
        if (tool_body_dead) return false; // body already failed to be well-formed
        if (tool_call_done) return false;  // a well-formed call already completed: no trailing bytes
        const std::string bytes = tok.decode_token_raw(token, false);
        if (bytes.empty()) return false;
        // The token's bytes must keep the accumulated body a viable prefix of a well-formed
        // call that ends with the close delimiter. body_allows() is the single source of truth.
        return body_allows(tool_body + bytes, tool_close);
    }

    // Advance the tool-call tracker with the bytes a just-accepted token contributed.
    // Only called for tokens that passed post_header_allows().
    void note_accepted_bytes(std::string_view bytes) {
        if (!header_no_prose_active(*this)) return;
        if (tool_match >= 0) {
            tool_call_started = true; // the opening delimiter is being emitted
            // Still matching the opening delimiter.
            if (bytes == tool_open) { tool_match = -1; return; }
            for (unsigned char c : bytes) {
                if (tool_match < 0) return;
                if (c == (unsigned char)tool_open[tool_match]) {
                    if (++tool_match == (int)tool_open.size()) { tool_match = -1; return; }
                    continue;
                }
                if (c == (unsigned char)tool_open[0]) { tool_match = 1; continue; }
                tool_match = 0;
                return;
            }
            return;
        }
        // Body phase: accumulate. body_allows() already vetted these bytes in
        // post_header_allows(), so this cannot newly fail; latch dead defensively if it does.
        tool_body.append(bytes);
        if (!body_allows(tool_body, tool_close)) { tool_body_dead = true; return; }
        // Once the buffer is a complete call (body + close delimiter), latch the terminal
        // state so any further byte is rejected (no trailing prose).
        if (!tool_close.empty() && tool_body.size() >= tool_close.size() &&
            tool_body.compare(tool_body.size() - tool_close.size(), tool_close.size(),
                              tool_close) == 0) {
            tool_call_done = true;
        }
    }
};

// ADR-012 (--no-prose): once the header releases, only a literal tool call may follow. The
// tool-call opening delimiter is a special token, which the structured vocabulary trie skips,
// so the gate works on token ids resolved through the tokenizer rather than the trie.
bool StructuredOutput::header_no_prose_active(const HeaderState& h) {
    return h.tool_open_configured;
}

// True when token `id`'s raw bytes are a prefix of the tool-call opening delimiter, or the
// delimiter itself. Two cases matter:
//   - byte-prefix: the token's bytes are a strict prefix of the delimiter (multi-token
//     delimiters like "<tool_call>" split across tokens);
//   - whole delimiter: the token *is* the delimiter (special tokens like "<|tool_call>" are
//     single tokens; the trie never sees them, so this is the common case).
// Special tokens decode verbatim, so this sees delimiters the trie cannot represent.
// ADR-012: is buf a viable prefix of a well-formed Qwen tool-call body? Two shapes,
// mirroring parse_tool_call_body in http_server.cpp: an XML form (function tag,
// parameter tags, close tag) or a JSON form ({name, arguments}). Returns true iff buf
// can still be extended to a well-formed body (or already is one). Single source of
// truth for the body gate: post_header_allows() calls it per candidate token;
// note_accepted_bytes() latches tool_body_dead when it returns false.
bool StructuredOutput::token_is_tool_open_prefix(const Tokenizer& tok, int id, std::string_view open) {
    const std::string bytes = tok.decode_token_raw(id, false);
    if (bytes.empty()) return false;
    if (bytes == open) return true;
    if (bytes.size() > open.size()) return false;
    return open.compare(0, bytes.size(), bytes) == 0;
}

// Mark every token whose bytes keep the header DFA alive from `state`. Shared by mask() and
// prepare_gpu_bitmask() so the CPU and GPU paths cannot drift. DFS over the token trie carries
// the DFA state; a node's tokens are allowed iff the path there kept the DFA alive.
static void header_allowed_tokens(const HeaderGrammar& grammar, const StructuredVocabulary& vocab,
                                  int state, std::vector<uint8_t>& allowed) {
    allowed.assign(vocab.raw_tokens.size(), 0);
    std::vector<std::pair<int, int>> stack{{0, state}}; // {trie node, dfa state}
    while (!stack.empty()) {
        auto [node, dfa] = stack.back();
        stack.pop_back();
        for (int token : vocab.nodes[node].tokens) allowed[token] = 1;
        for (int e = vocab.nodes[node].edge; e >= 0; e = vocab.edges[e].sibling) {
            const int next = grammar.consume(dfa, std::string_view(
                                         reinterpret_cast<const char*>(&vocab.edges[e].byte), 1));
            if (next >= 0) stack.push_back({vocab.edges[e].next, next});
        }
    }
}

std::shared_ptr<LiveRepoConstraintRuntime> create_live_repo_runtime(const Tokenizer& tokenizer,
                                                                    const std::string& root) {
    return std::make_shared<LiveRepoConstraintRuntimeImpl>(tokenizer, root);
}

StructuredOutput::StructuredOutput(const StructuredConstraintSpec& spec, const Tokenizer& tokenizer,
                                   std::shared_ptr<const StructuredVocabulary> vocab, bool thinking,
                                   std::string_view thinking_end, int thinking_start,
                                   std::shared_ptr<LiveRepoConstraintRuntime> live_repo) {
    if (spec.mode == StructuredConstraintSpec::Mode::HeaderPrefix) {
        // ADR-009: constrain the reply to open with the guidance header line instead of a
        // JSON grammar. The JSON machinery below is bypassed entirely.
        // ADR-012 (--no-prose): after the header releases, only a literal tool call may
        // follow. An empty tool_open with no_prose requested fails closed at the first
        // post-header token (the caller supplies the family's delimiter via the spec).
        header_ = std::make_unique<HeaderState>(
            std::make_shared<const HeaderGrammar>(HeaderGrammar::for_date(spec.header_date)), tokenizer,
            std::move(vocab), thinking, thinking_end, thinking_start, spec.no_prose_tool_open,
            spec.no_prose_tool_close);
        return;
    }
    state_ = std::make_unique<State>(spec.grammar, tokenizer, std::move(vocab), thinking, thinking_end,
                                     thinking_start, std::move(live_repo));
}
StructuredOutput::~StructuredOutput() = default;

// The DFA and mask caches only grow or are recomputed, so they stay valid across a restore.
StructuredOutput::Checkpoint StructuredOutput::save_state() const {
    if (header_) {
        const auto& h = *header_;
        return {h.thinking, h.thinking_start, h.state, h.pending, h.text, nullptr};
    }
    const auto& s = *state_;
    Checkpoint out{s.thinking, s.thinking_start, s.current, s.pending, s.text, nullptr};
    if (s.live) out.live_state = std::make_shared<LiveController>(*s.live);
    return out;
}

void StructuredOutput::restore_state(const Checkpoint& checkpoint) {
    if (header_) {
        auto& h = *header_;
        h.gpu_base_vocab = -1;
        h.thinking = checkpoint.thinking;
        h.thinking_start = checkpoint.thinking_start;
        h.state = checkpoint.current;
        h.pending = checkpoint.pending;
        h.text = checkpoint.text;
        return;
    }
    auto& s = *state_;
    s.gpu_base_vocab = -1;
    s.thinking = checkpoint.thinking;
    s.thinking_start = checkpoint.thinking_start;
    s.current = checkpoint.current;
    s.pending = checkpoint.pending;
    s.text = checkpoint.text;
    if (checkpoint.live_state && s.live) {
        const auto* copy = static_cast<const LiveController*>(checkpoint.live_state.get());
        *s.live = *copy;
    } else if (s.live) {
        s.live = std::make_unique<LiveController>(s.live->info, s.live_runtime, &s.grammar);
    }
}

bool StructuredOutput::complete() const {
    if (header_) {
        const auto& h = *header_;
        return !h.thinking && h.grammar->is_released(h.state);
    }
    const auto& s = *state_;
    return !s.thinking && s.grammar.state_flags(s.current).accepting && s.grammar.documents_match(s.text);
}

bool StructuredOutput::is_thinking() const {
    return header_ ? header_->thinking : state_->thinking;
}

bool StructuredOutput::thinking_topk_unblocked(const float* vals, const int* ids, int k, const std::set<int>& eos) {
    if (header_) {
        auto& h = *header_;
        if (!h.thinking || k <= 0) return false;
        std::string joined;
        for (int j = 0; j < k; ++j) {
            if (!std::isfinite(vals[j])) return false;
            const int id = ids[j];
            if (eos.contains(id)) return false;
            const auto it = h.vocabulary->reasoning_tail_by_id.find(id);
            if (it == h.vocabulary->reasoning_tail_by_id.end()) continue;
            std::string_view span = it->second;
            if (!h.pending.empty()) {
                joined = h.pending;
                joined += it->second;
                span = joined;
            }
            const auto end = span.find(h.delimiter);
            if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + h.delimiter.size())))
                return false;
        }
        return true;
    }
    auto& s = *state_;
    if (!s.thinking || k <= 0) return false;
    std::string joined;
    for (int j = 0; j < k; ++j) {
        if (!std::isfinite(vals[j])) return false;
        const int id = ids[j];
        if (eos.contains(id)) return false;
        const auto it = s.vocabulary->reasoning_tail_by_id.find(id);
        if (it == s.vocabulary->reasoning_tail_by_id.end()) continue;
        std::string_view span = it->second;
        if (!s.pending.empty()) {
            joined = s.pending;
            joined += it->second;
            span = joined;
        }
        const auto end = span.find(s.delimiter);
        if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + s.delimiter.size())))
            return false;
    }
    return true;
}

bool StructuredOutput::prefix_is_valid(std::string_view bytes) {
    if (header_) {
        // Header mode: valid iff the bytes can continue the header DFA (no document check).
        return header_->grammar->consume(header_->state, bytes) >= 0;
    }
    auto& s = *state_;
    std::string grammar_bytes(bytes);
    std::string full_text = s.text + std::string(bytes);
    if (s.live) {
        LiveController probe(*s.live);
        std::string outer;
        if (!probe.process_token(bytes, outer, s.current, s.text)) return false;
        grammar_bytes = std::move(outer);
        full_text = s.text + std::string(bytes);
    }
    const int next = s.grammar.consume(s.current, grammar_bytes);
    if (next < 0) return false;
    const auto flags = s.grammar.state_flags(next);
    return !flags.accepting || !flags.single_stack || s.grammar.documents_match(full_text);
}

void StructuredOutput::mask(float* logits, int size, const std::set<int>& eos) {
    if (header_) {
        // ADR-009 reply-header constraint. While the header is incomplete, keep only tokens
        // whose bytes keep the DFA alive; once released, lift the constraint entirely.
        auto& h = *header_;
        constexpr float blocked = -std::numeric_limits<float>::infinity();
        if (h.thinking) {
            // Reasoning is unconstrained; only the transition back into the answer matters.
            // Mirror the JSON path: block EOS and validate reasoning tails against the DFA.
            for (int id : eos) if (id >= 0 && id < size) logits[id] = blocked;
            std::string joined;
            for (const auto& [id, bytes] : h.vocabulary->reasoning_tails) {
                if (id >= size || !std::isfinite(logits[id])) continue;
                std::string_view span = bytes;
                if (!h.pending.empty()) {
                    joined = h.pending;
                    joined += bytes;
                    span = joined;
                }
                const auto end = span.find(h.delimiter);
                if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + h.delimiter.size())))
                    logits[id] = blocked;
            }
            if (std::none_of(logits, logits + size, [](float v) { return std::isfinite(v); }))
                throw std::runtime_error("no valid token can continue the structured response");
            return;
        }
        if (h.grammar->is_released(h.state)) {
            // ADR-012 (--no-prose): after release, only a well-formed tool call may follow.
            // The tool-call delimiters are special tokens and never enter the trie, so the
            // gate is token-level: post_header_allows() admits a token only while its bytes
            // keep the opening-delimiter prefix or the call body a viable well-formed call.
            if (!header_no_prose_active(h)) return; // header complete, no constraint: allow all
            // A well-formed call has completed: allow only EOS so generation stops cleanly
            // instead of running to max_tokens with every token blocked. Fall back to the
            // cached EOS id when the caller supplies none, so a clean stop is always possible.
            if (h.tool_call_done) {
                for (int i = 0; i < size; ++i) logits[i] = blocked;
                bool any_eos = false;
                for (int id : eos) if (id >= 0 && id < size) { logits[id] = 0.0f; any_eos = true; }
                if (!any_eos && h.cached_eos_id >= 0 && h.cached_eos_id < size) {
                    logits[h.cached_eos_id] = 0.0f;
                    any_eos = true;
                }
                if (!any_eos)
                    throw std::runtime_error("no-prose: tool call complete but no EOS token available");
                return;
            }
            bool any = false;
            for (int i = 0; i < size; ++i) {
                if (h.post_header_allows(i, true) && std::isfinite(logits[i])) {
                    any = true;
                } else {
                    logits[i] = blocked;
                }
            }
            // Let the model decline to call a tool: while no call is in progress and none has
            // completed, EOS stays admissible so it can simply stop after the header.
            const bool may_decline = !h.tool_call_started && !h.tool_call_done;
            for (int id : eos) if (id >= 0 && id < size) logits[id] = blocked;
            if (may_decline) {
                for (int id : eos) if (id >= 0 && id < size) logits[id] = 0.0f;
            }
            // Cache the first EOS id seen so the done-state can force a clean stop later.
            if (h.cached_eos_id < 0) {
                for (int id : eos) if (id >= 0 && id < size) { h.cached_eos_id = id; break; }
            }
            if (!any)
                throw std::runtime_error("no valid token can continue the structured response");
            return;
        }
        // Keep only tokens whose bytes keep the DFA alive (see header_allowed_tokens).
        const auto& vocab = *h.vocabulary;
        std::vector<uint8_t> allowed;
        header_allowed_tokens(*h.grammar, vocab, h.state, allowed);
        bool any = false;
        const int n_allowed = (int)allowed.size();
        for (int i = 0; i < size; ++i) {
            if (i < n_allowed && allowed[i]) {
                if (std::isfinite(logits[i])) any = true;
            } else {
                logits[i] = blocked; // includes the tail beyond the vocabulary
            }
        }
        // EOS before the header completes would end the reply without it: block until released.
        for (int id : eos) if (id >= 0 && id < size) logits[id] = blocked;
        if (!any)
            throw std::runtime_error("no valid token can continue the structured response");
        return;
    }
    auto& s = *state_;
    constexpr float blocked = -std::numeric_limits<float>::infinity();
    if (s.live && s.live->active != LiveController::DelegateKind::None) {
        const auto mv = prepare_gpu_bitmask(eos, -1, size);
        if (mv.kind == GrammarGpuMaskView::Kind::Passthrough) return;
        for (int id = 0; id < size; ++id) {
            const bool allow = mv.kind == GrammarGpuMaskView::Kind::ForcedSingle
                                   ? id == mv.forced_token_id
                                   : (mv.bitmask_words && (mv.bitmask_words[id >> 5] & (1u << (id & 31))));
            if (!allow) logits[id] = blocked;
        }
        return;
    }
    if (s.thinking) {
        for (int id : eos) if (id >= 0 && id < size) logits[id] = blocked;
        // A token can finish the reasoning tag and start the answer at once.
        // Validate that suffix before sampling, including tags split across tokens.
        std::string joined;
        for (const auto& [id, bytes] : s.vocabulary->reasoning_tails) {
            if (id >= size || !std::isfinite(logits[id])) continue;
            std::string_view span = bytes;
            if (!s.pending.empty()) {
                joined = s.pending;
                joined += bytes;
                span = joined;
            }
            const auto end = span.find(s.delimiter);
            if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + s.delimiter.size())))
                logits[id] = blocked;
        }
        if (std::none_of(logits, logits + size, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("no valid token can finish or continue structured reasoning");
        return;
    }
    const auto flags = s.grammar.state_flags(s.current);
    const bool done = flags.accepting && s.grammar.documents_match(s.text);
    const bool terminal = flags.accepting && flags.single_stack;
    const auto cm = (terminal && done) ? nullptr : s.grammar.candidates(s.vocabulary, s.current);
    // EOS probabilities come from the target model and are masked until the document is complete.
    std::vector<std::pair<int, float>> end_logits;
    if (done) {
        for (int i : eos) if (i >= 0 && i < size) end_logits.emplace_back(i, logits[i]);
    }
    bool any_valid = false;
    const int vocab_n = (int)s.vocabulary->string_body_mask.size();
    const int known = std::min(size, vocab_n);
    if (!cm) {
        std::fill(logits, logits + size, blocked);
    } else if (cm->kind == JsonGrammar::CachedMask::Kind::Sparse) {
        std::vector<std::pair<int, float>> kept;
        kept.reserve(cm->entries.size() + 1);
        std::unordered_map<std::string_view, bool> doc_memo;
        for (const auto& [i, status] : cm->entries) {
            if (i >= known || !std::isfinite(logits[i])) continue;
            if (i != s.thinking_start && status == 2 && !s.status2_matches(i, doc_memo)) continue;
            kept.emplace_back(i, logits[i]);
        }
        if (s.thinking_start >= 0 && s.thinking_start < known && std::isfinite(logits[s.thinking_start])) {
            kept.emplace_back(s.thinking_start, logits[s.thinking_start]);
        }
        std::fill(logits, logits + size, blocked);
        for (const auto& [i, val] : kept) logits[i] = val;
        if (!done) for (int i : eos) if (i >= 0 && i < size) logits[i] = blocked;
        for (const auto& [i, logit] : end_logits) logits[i] = logit;
        for (const auto& [i, _] : kept) {
            if (std::isfinite(logits[i])) { any_valid = true; break; }
        }
        if (!any_valid) {
            for (const auto& [i, _] : end_logits) {
                if (std::isfinite(logits[i])) { any_valid = true; break; }
            }
        }
        if (!any_valid) throw std::runtime_error("no valid token can continue the structured response");
        s.apply_live_boundary(logits, size);
        return;
    } else if (cm->kind == JsonGrammar::CachedMask::Kind::FreeString) {
        const float ts_logit = (s.thinking_start >= 0 && s.thinking_start < known)
                                   ? logits[s.thinking_start]
                                   : blocked;
        std::vector<std::pair<int, float>> kept_closing;
        kept_closing.reserve(cm->entries.size());
        std::unordered_map<std::string_view, bool> doc_memo;
        for (const auto& [i, status] : cm->entries) {
            if (i >= known || !std::isfinite(logits[i])) continue;
            if (i != s.thinking_start && status == 2 && !s.status2_matches(i, doc_memo)) continue;
            kept_closing.emplace_back(i, logits[i]);
        }
        for (int i : s.vocabulary->non_string_body_ids) {
            if (i < known) logits[i] = blocked;
        }
        std::fill(logits + known, logits + size, blocked);
        for (const auto& [i, val] : kept_closing) logits[i] = val;
        if (s.thinking_start >= 0 && s.thinking_start < known) logits[s.thinking_start] = ts_logit;
    } else {
        std::unordered_map<std::string_view, bool> doc_memo;
        for (int i = 0; i < known; ++i) {
            if (i == s.thinking_start) continue;
            const uint8_t status = cm->dense[i];
            if (status == 0) {
                logits[i] = blocked;
            } else if (status == 2 && std::isfinite(logits[i]) && !s.status2_matches(i, doc_memo)) {
                logits[i] = blocked;
            }
        }
        std::fill(logits + known, logits + size, blocked);
    }
    for (const auto& [i, logit] : end_logits) logits[i] = logit;
    if (!done) for (int i : eos) if (i >= 0 && i < size) logits[i] = blocked;
    if (std::none_of(logits, logits + size, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("no valid token can continue the structured response");
    s.apply_live_boundary(logits, size);
}

GrammarGpuMaskView StructuredOutput::prepare_gpu_bitmask(int suppressed) {
    if (header_) {
        const auto& h = *header_;
        // ADR-012: under --no-prose a released header must NOT pass through; the post-header
        // window still needs a real mask (only tool-call-opening tokens are admissible).
        if (h.thinking || (h.grammar->is_released(h.state) && !header_no_prose_active(h)))
            return {GrammarGpuMaskView::Kind::Passthrough, -1, suppressed};
        return prepare_gpu_bitmask(std::set<int>{}, suppressed, 0);
    }
    if (state_->thinking) return {GrammarGpuMaskView::Kind::Passthrough, -1, suppressed};
    return prepare_gpu_bitmask(std::set<int>{}, suppressed);
}

GrammarGpuMaskView StructuredOutput::prepare_gpu_bitmask(const std::set<int>& eos, int suppressed, int vocab_size) {
    using Kind = GrammarGpuMaskView::Kind;
    if (header_) {
        auto& h = *header_;
        const int V = vocab_size > 0 ? vocab_size : (int)h.vocabulary->raw_tokens.size();
        const size_t words = (static_cast<size_t>(V) + 31) / 32;
        // ADR-012 (--no-prose): after release, only a well-formed tool call may follow. The
        // allowed set is built per-token via post_header_allows(), the same gate the CPU mask
        // path uses, so the two cannot drift: opening-delimiter prefixes first, then body
        // bytes that keep the call well-formed.
        const bool no_prose_post = header_no_prose_active(h) && h.grammar->is_released(h.state);
        if ((h.thinking || h.grammar->is_released(h.state)) && !no_prose_post)
            return {Kind::Passthrough, -1, suppressed, nullptr, 0, V};
        h.gpu_base.assign(words, 0);
        // Cache the first EOS id seen from the caller so the done-state can force a clean
        // stop even when a later call arrives without an EOS set.
        if (h.cached_eos_id < 0) {
            for (int id : eos) if (id >= 0 && id < V) { h.cached_eos_id = id; break; }
        }
        if (no_prose_post && h.tool_call_done) {
            // A well-formed call completed: force a clean stop. Prefer the EOS ids supplied
            // by the caller; if none are available, fall back to the first EOS id cached from
            // an earlier mask call so generation still terminates instead of running on.
            bool any_eos = false;
            for (int id : eos) if (id >= 0 && id < V) { h.gpu_base[id >> 5] |= 1u << (id & 31); any_eos = true; }
            if (!any_eos && h.cached_eos_id >= 0 && h.cached_eos_id < V)
                h.gpu_base[h.cached_eos_id >> 5] |= 1u << (h.cached_eos_id & 31);
        } else if (no_prose_post) {
            for (int id = 0; id < V; ++id)
                if (h.post_header_allows(id, true))
                    h.gpu_base[id >> 5] |= 1u << (id & 31);
            // Let the model decline to call a tool: while no call is in progress and none has
            // completed, EOS stays admissible so it can simply stop after the header.
            if (!h.tool_call_started && !h.tool_call_done) {
                for (int id : eos) if (id >= 0 && id < V) h.gpu_base[id >> 5] |= 1u << (id & 31);
            }
        } else {
            // Build the allowed set into the persistent gpu_base, then copy to gpu_words (the
            // returned view points at gpu_words, mirroring the JSON path's lifetime contract).
            std::vector<uint8_t> allowed;
            header_allowed_tokens(*h.grammar, *h.vocabulary, h.state, allowed);
            for (int id = 0; id < V && id < (int)allowed.size(); ++id) {
                if (allowed[id]) h.gpu_base[id >> 5] |= 1u << (id & 31);
            }
        }
        h.gpu_words = h.gpu_base;
        // EOS before the header completes would end the reply without it; suppress it here.
        // Under --no-prose post-release, EOS would also end the reply mid-tool-call: suppress.
        // Exceptions where EOS is the intended stop and must NOT be suppressed:
        //   - a well-formed call has completed (tool_call_done): EOS is the clean stop, or
        //   - no call is in progress and none has completed: the model may decline to call a
        //     tool and simply stop after the header.
        const bool may_stop_with_eos = no_prose_post &&
            (h.tool_call_done || !h.tool_call_started);
        if (!may_stop_with_eos) {
            for (int id : eos) if (id >= 0 && id < V) h.gpu_words[id >> 5] &= ~(1u << (id & 31));
        }
        if (suppressed >= 0 && suppressed < V) h.gpu_words[suppressed >> 5] &= ~(1u << (suppressed & 31));
        int count = 0, found = -1;
        for (size_t w = 0; w < words; ++w) {
            uint32_t word = h.gpu_words[w];
            while (word) {
                const int b = std::countr_zero(word);
                ++count;
                found = (int)(w * 32 + b);
                word &= word - 1;
            }
        }
        if (!count) throw std::runtime_error("no valid token can continue the structured response");
        return {count == 1 ? Kind::ForcedSingle : Kind::Bitmask, count == 1 ? found : -1, suppressed,
                h.gpu_words.data(), (int)words, V};
    }
    auto& s = *state_;
    if (s.live && s.live->active != LiveController::DelegateKind::None) {
        if (s.live->active == LiveController::DelegateKind::Path)
            return s.live->path_masker->prepare_gpu_bitmask(eos, suppressed, vocab_size);
        return s.live->substring_masker->prepare_gpu_bitmask(eos, suppressed, vocab_size);
    }
    const int V = vocab_size > 0 ? vocab_size : (int)s.vocabulary->raw_tokens.size();
    const size_t words = (static_cast<size_t>(V) + 31) / 32;
    const auto put = [V](auto& dst, int id, bool allow) {
        if (id < 0 || id >= V) return;
        const uint32_t bit = 1u << (id & 31);
        if (allow) dst[id >> 5] |= bit;
        else dst[id >> 5] &= ~bit;
    };
    if (s.gpu_base_vocab != V) {
        s.gpu_base_vocab = -1;
        s.gpu_base.assign(words, s.thinking ? ~0u : 0u);
        s.gpu_done = false;
        if (s.thinking) {
            for (const auto& [id, bytes] : s.vocabulary->reasoning_tails) {
                if (id >= V) continue;
                std::string_view span = bytes;
                if (!s.pending.empty()) {
                    s.gpu_joined.assign(s.pending).append(bytes);
                    span = s.gpu_joined;
                }
                const auto end = span.find(s.delimiter);
                if (end != std::string_view::npos && !prefix_is_valid(span.substr(end + s.delimiter.size())))
                    put(s.gpu_base, id, false);
            }
        } else {
            const auto flags = s.grammar.state_flags(s.current);
            s.gpu_done = flags.accepting && s.grammar.documents_match(s.text);
            if (!s.gpu_done || !flags.single_stack) {
                const auto cm = s.grammar.candidates(s.vocabulary, s.current);
                const auto copy_base = [&](const auto& packed) {
                    std::copy_n(packed.begin(), std::min(words, packed.size()), s.gpu_base.begin());
                };
                std::unordered_map<std::string_view, bool> doc_memo;
                const auto allow = [&](int id, uint8_t status) {
                    if (id < V && (status == 1 || id == s.thinking_start || s.status2_matches(id, doc_memo)))
                        put(s.gpu_base, id, true);
                };
                if (cm->kind == JsonGrammar::CachedMask::Kind::Dense) {
                    copy_base(cm->packed);
                    for (int id : cm->conditional) allow(id, 2);
                } else {
                    if (cm->kind == JsonGrammar::CachedMask::Kind::FreeString)
                        copy_base(s.vocabulary->string_body_words);
                    for (const auto& [id, status] : cm->entries) allow(id, status);
                }
                if (s.thinking_start < (int)s.vocabulary->raw_tokens.size()) put(s.gpu_base, s.thinking_start, true);
            }
        }
        if (V & 31) s.gpu_base.back() &= (1u << (V & 31)) - 1u;
        s.gpu_base_vocab = V;
    }
    s.gpu_words = s.gpu_base;
    for (int id : eos) put(s.gpu_words, id, s.gpu_done);
    put(s.gpu_words, suppressed, false);
    if (!s.thinking && s.live && s.live->at_constrained_value_start()) {
        for (size_t w = 0; w < words; ++w) {
            uint32_t bits = s.gpu_words[w];
            while (bits) {
                const unsigned bit = static_cast<unsigned>(std::countr_zero(bits));
                const int id = static_cast<int>(w * 32 + bit);
                if (!s.live_boundary_allows(id)) s.gpu_words[w] &= ~(1u << bit);
                bits &= bits - 1u;
            }
        }
    }
    int n = 0, last = -1;
    for (size_t i = 0; i < words; ++i) {
        const uint32_t word = s.gpu_words[i];
        if (!word) continue;
        last = (int)(i * 32 + std::countr_zero(word));
        n += std::popcount(word);
        if (!s.thinking && n > 1) break;
    }
    if (!n) throw std::runtime_error("no valid token can continue the structured response");
    if (s.thinking && n > 1 && n >= V - 1) {
        int veto = -1;
        if (n == V - 1) {
            for (size_t i = 0; i < words; ++i) {
                if (~s.gpu_words[i]) {
                    veto = (int)(i * 32 + std::countr_zero(~s.gpu_words[i]));
                    break;
                }
            }
        }
        return {Kind::Passthrough, -1, veto, nullptr, 0, V};
    }
    return {n == 1 ? Kind::ForcedSingle : Kind::Bitmask, n == 1 ? last : -1, suppressed,
            s.gpu_words.data(), (int)words, V};
}

bool StructuredOutput::can_jump_forward(bool reports_logprobs) const {
    // Jump-forward is a JSON-grammar optimization; the header constraint does not implement it.
    if (header_) return false;
    return !reports_logprobs && !state_->thinking && state_->thinking_start < 0 && !state_->live;
}

std::vector<int> StructuredOutput::probe_forced_run(int max_run, const std::set<int>& eos) {
    std::vector<int> run;
    if (max_run <= 0 || !can_jump_forward(false)) return run;
    const auto committed = save_state();
    try {
        for (int token; (int)run.size() < max_run && (token = state_->forced_token(eos)) >= 0;) {
            run.push_back(token);
            accept(token);
        }
    } catch (...) {
        restore_state(committed);
        throw;
    }
    restore_state(committed);
    return run;
}

void StructuredOutput::commit_forced_run(std::span<const int> tokens, const std::set<int>& eos) {
    const auto committed = save_state();
    try {
        for (const int token : tokens) {
            if (state_->forced_token(eos) != token)
                throw std::logic_error("jump-forward token is not forced by the committed grammar state");
            accept(token);
        }
    } catch (...) {
        restore_state(committed);
        throw;
    }
}

void StructuredOutput::accept(int token) {
    if (header_) {
        auto& h = *header_;
        h.gpu_base_vocab = -1;
        const int thinking_start = std::exchange(h.thinking_start, -1);
        if (thinking_start >= 0 && token == thinking_start) {
            h.thinking = true;
            return;
        }
        std::string bytes = h.tok.decode_token_raw(token, !h.thinking);
        if (h.thinking) {
            h.pending += bytes;
            const auto end = h.pending.find(h.delimiter);
            if (end == std::string::npos) {
                if (h.pending.size() >= h.delimiter.size())
                    h.pending.erase(0, h.pending.size() - h.delimiter.size() + 1);
                return;
            }
            bytes = h.pending.substr(end + h.delimiter.size());
            h.pending.clear();
            h.thinking = false;
        }
        if (bytes.empty()) return;
        // ADR-012 (--no-prose): once the header has released, only a literal tool call may
        // follow. The mask paths normally prevent this; the gate here is the fail-closed
        // backstop for any path that reaches accept() without going through mask().
        const bool released = h.grammar->is_released(h.state);
        if (released && header_no_prose_active(h) && !h.post_header_allows(token, true)) {
            throw std::runtime_error("token is not a valid structured response continuation");
        }
        if (released) {
            // Post-header: the header DFA is exhausted (its released state is absorbing but
            // consume() still rejects foreign bytes), so tool-call bytes bypass it entirely.
            // Track the tool-call prefix for the gate; the text is kept for observability.
            h.text += bytes;
            if (header_no_prose_active(h)) h.note_accepted_bytes(bytes);
            return;
        }
        const int next = h.grammar->consume(h.state, bytes);
        if (next < 0) throw std::runtime_error("token is not a valid structured response continuation");
        h.state = next;
        h.text += bytes;
        // Advance the tool-call prefix tracker only once the token is accepted.
        if (header_no_prose_active(h) && h.grammar->is_released(h.state))
            h.note_accepted_bytes(bytes);
        return;
    }
    auto& s = *state_;
    s.gpu_base_vocab = -1;
    const int thinking_start = std::exchange(s.thinking_start, -1);
    if (thinking_start >= 0 && token == thinking_start) {
        s.thinking = true;
        return;
    }
    std::string bytes = s.tok.decode_token_raw(token, !s.thinking);
    if (s.thinking) {
        s.pending += bytes;
        const auto end = s.pending.find(s.delimiter);
        if (end == std::string::npos) {
            if (s.pending.size() >= s.delimiter.size())
                s.pending.erase(0, s.pending.size() - s.delimiter.size() + 1);
            return;
        }
        bytes = s.pending.substr(end + s.delimiter.size());
        s.pending.clear();
        s.thinking = false;
    }
    if (bytes.empty()) return;
    if (s.live) {
        LiveController probe(*s.live);
        std::string outer_bytes;
        if (!probe.process_token(bytes, outer_bytes, s.current, s.text)) {
            throw std::runtime_error("token is not a valid live-repository constrained continuation");
        }
        const int next = s.grammar.consume(s.current, outer_bytes);
        if (next < 0) throw std::runtime_error("token is not a valid structured response continuation");
        *s.live = probe;
        s.current = next;
        s.text += bytes;
        return;
    }
    const int next = s.grammar.consume(s.current, bytes);
    if (next < 0) throw std::runtime_error("token is not a valid structured response continuation");
    s.current = next;
    s.text += bytes;
}

int sample_structured_target(Sampler& sampler, float* row, int size, const SamplingParams& params,
                             StructuredOutput* structured, const std::set<int>& eos) {
    if (structured) structured->mask(row, size, eos);
    const int token = sampler.sample_one(row, size, params);
    if (structured && !eos.contains(token)) structured->accept(token);
    return token;
}

} // namespace xe2
