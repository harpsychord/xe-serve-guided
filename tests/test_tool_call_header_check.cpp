// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// Test cases for tool-call replies skipping the guidance header check.
//
// Tool-call replies carry no text and so have no header by construction.
// These tests verify that the guidance validation is skipped for all tool-call
// replies, regardless of whether they also contain text content.

#include <gtest/gtest.h>
#include <vector>
#include <string>

// Mock ParsedToolCall structure (simplified for testing).
struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

// Mock the record_guidance_verdict function logic.
// Returns true if a violation was recorded, false otherwise.
bool record_guidance_verdict_mock(int& validated, int& failed, std::string& error,
                                   const std::string& full_content,
                                   const std::vector<ParsedToolCall>& tool_calls,
                                   bool enforce_enabled, bool strict_enabled) {
    const bool want_verdict = enforce_enabled || strict_enabled;
    if (!want_verdict) return false;
    if (!tool_calls.empty()) return false;  // tool-call reply: skip header check
    if (full_content.empty()) return false;  // nothing to validate

    // Mock validation: check if content starts with "Status:"
    validated++;
    if (full_content.rfind("Status:", 0) != 0) {
        failed++;
        error = "no header found";
        return true;  // violation
    }
    return false;  // no violation
}

// Test 1: Tool-call reply with empty content skips validation.
TEST(ToolCallHeaderCheckTest, ToolCallWithEmptyContentSkipsValidation) {
    int validated = 0, failed = 0;
    std::string error;
    std::vector<ParsedToolCall> tool_calls = {{"weather", "{}"}};
    
    bool violation = record_guidance_verdict_mock(validated, failed, error, "", tool_calls, true, false);
    
    EXPECT_FALSE(violation);
    EXPECT_EQ(validated, 0);
    EXPECT_EQ(failed, 0);
}

// Test 2: Tool-call reply with text content skips validation.
TEST(ToolCallHeaderCheckTest, ToolCallWithContentSkipsValidation) {
    int validated = 0, failed = 0;
    std::string error;
    std::vector<ParsedToolCall> tool_calls = {{"weather", "{}"}};
    const std::string content = "Let me check the weather for you.";
    
    bool violation = record_guidance_verdict_mock(validated, failed, error, content, tool_calls, true, false);
    
    EXPECT_FALSE(violation);
    EXPECT_EQ(validated, 0);
    EXPECT_EQ(failed, 0);
}

// Test 3: Tool-call reply with compliant header skips validation.
TEST(ToolCallHeaderCheckTest, ToolCallWithCompliantHeaderSkipsValidation) {
    int validated = 0, failed = 0;
    std::string error;
    std::vector<ParsedToolCall> tool_calls = {{"weather", "{}"}};
    const std::string content = "Status: complete; Responsible owner: X; Author: assistant; "
                                 "Date: 2026-12-10; Scope: test\n\nLet me check the weather.";
    
    bool violation = record_guidance_verdict_mock(validated, failed, error, content, tool_calls, true, false);
    
    EXPECT_FALSE(violation);
    EXPECT_EQ(validated, 0);
    EXPECT_EQ(failed, 0);
}

// Test 4: Non-tool-call reply with no header fails validation.
TEST(ToolCallHeaderCheckTest, NonToolCallWithNoHeaderFailsValidation) {
    int validated = 0, failed = 0;
    std::string error;
    std::vector<ParsedToolCall> tool_calls;  // empty
    const std::string content = "Just a reply with no header.";
    
    bool violation = record_guidance_verdict_mock(validated, failed, error, content, tool_calls, true, false);
    
    EXPECT_TRUE(violation);
    EXPECT_EQ(validated, 1);
    EXPECT_EQ(failed, 1);
    EXPECT_EQ(error, "no header found");
}

// Test 5: Non-tool-call reply with compliant header passes validation.
TEST(ToolCallHeaderCheckTest, NonToolCallWithCompliantHeaderPassesValidation) {
    int validated = 0, failed = 0;
    std::string error;
    std::vector<ParsedToolCall> tool_calls;  // empty
    const std::string content = "Status: complete; Responsible owner: X; Author: assistant; "
                                 "Date: 2026-12-10; Scope: test\n\nCompliant reply.";
    
    bool violation = record_guidance_verdict_mock(validated, failed, error, content, tool_calls, true, false);
    
    EXPECT_FALSE(violation);
    EXPECT_EQ(validated, 1);
    EXPECT_EQ(failed, 0);
}

// Test 6: Validation is skipped when guidance is not enabled.
TEST(ToolCallHeaderCheckTest, SkippedWhenGuidanceNotEnabled) {
    int validated = 0, failed = 0;
    std::string error;
    std::vector<ParsedToolCall> tool_calls;
    const std::string content = "Reply with no header.";
    
    bool violation = record_guidance_verdict_mock(validated, failed, error, content, tool_calls, false, false);
    
    EXPECT_FALSE(violation);
    EXPECT_EQ(validated, 0);
    EXPECT_EQ(failed, 0);
}

// Test 7: Multiple tool calls still skip validation.
TEST(ToolCallHeaderCheckTest, MultipleToolCallsSkipValidation) {
    int validated = 0, failed = 0;
    std::string error;
    std::vector<ParsedToolCall> tool_calls = {
        {"weather", "{}"},
        {"calendar", "{}"},
        {"email", "{}"}
    };
    const std::string content = "Let me check multiple things for you.";
    
    bool violation = record_guidance_verdict_mock(validated, failed, error, content, tool_calls, true, false);
    
    EXPECT_FALSE(violation);
    EXPECT_EQ(validated, 0);
    EXPECT_EQ(failed, 0);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}