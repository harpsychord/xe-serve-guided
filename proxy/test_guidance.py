# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Tests for the guidance loader and injector."""

import unittest
from guidance import (
    load_guidance,
    inject_guidance,
    format_for_injection,
    default_guidance_set,
    date_directive,
)


class TestGuidance(unittest.TestCase):
    def test_default_guidance_set(self):
        """Test that the default guidance set is created."""
        guidance_set = default_guidance_set()
        self.assertEqual(guidance_set.version, "1.0.0")
        self.assertEqual(len(guidance_set.documents), 1)
        self.assertIn("header", guidance_set.documents[0].content.lower())

    def test_format_for_injection(self):
        """Test that a guidance set is formatted correctly."""
        guidance_set = default_guidance_set()
        injection = format_for_injection(guidance_set)
        self.assertIn("# Active Guidance Set", injection)
        self.assertIn("Status:", injection)
        self.assertIn("Responsible owner:", injection)
        self.assertIn("Current UTC date:", injection)

    def test_inject_guidance_no_system_message(self):
        """Test injecting guidance when there's no system message."""
        messages = [{"role": "user", "content": "Hello"}]
        guidance_set = default_guidance_set()
        new_messages = inject_guidance(messages, guidance_set)

        self.assertEqual(len(new_messages), 2)
        self.assertEqual(new_messages[0]["role"], "system")
        self.assertIn("# Active Guidance Set", new_messages[0]["content"])
        self.assertEqual(new_messages[1]["role"], "user")

    def test_inject_guidance_with_system_message(self):
        """Test injecting guidance when there's already a system message."""
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
        ]
        guidance_set = default_guidance_set()
        new_messages = inject_guidance(messages, guidance_set)

        self.assertEqual(len(new_messages), 2)
        self.assertEqual(new_messages[0]["role"], "system")
        self.assertIn("# Active Guidance Set", new_messages[0]["content"])
        self.assertIn("You are helpful.", new_messages[0]["content"])
        self.assertEqual(new_messages[1]["role"], "user")

    def test_inject_guidance_with_developer_message(self):
        """Test injecting guidance with a developer message (Anthropic style)."""
        messages = [
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ]
        guidance_set = default_guidance_set()
        new_messages = inject_guidance(messages, guidance_set)

        self.assertEqual(len(new_messages), 2)
        self.assertEqual(new_messages[0]["role"], "developer")
        self.assertIn("# Active Guidance Set", new_messages[0]["content"])
        self.assertIn("Be concise.", new_messages[0]["content"])

    def test_date_directive_format(self):
        """Test that the date directive is correctly formatted."""
        directive = date_directive()
        self.assertIn("Current UTC date:", directive)
        self.assertRegex(directive, r"\d{4}-\d{2}-\d{2}")

    def test_load_guidance_inline_text(self):
        """Test loading guidance from inline text."""
        guidance_set = load_guidance(guidance_text="Custom guidance here.")
        self.assertEqual(len(guidance_set.documents), 1)
        self.assertIn("Custom guidance here.", guidance_set.documents[0].content)

    def test_inject_does_not_mutate_original(self):
        """Test that injection does not mutate the original messages list."""
        messages = [{"role": "user", "content": "Hello"}]
        original_len = len(messages)
        guidance_set = default_guidance_set()
        _ = inject_guidance(messages, guidance_set)

        # Original should be unchanged.
        self.assertEqual(len(messages), original_len)
        self.assertEqual(messages[0]["role"], "user")


if __name__ == "__main__":
    unittest.main()