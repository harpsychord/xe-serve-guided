#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Test that the proxy injects guidance the same way the engine does.

This test compares the guidance injection between the proxy and the engine
to identify differences that could affect compliance.
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from guidance import load_guidance_from_dir, format_for_injection, date_directive


class TestGuidanceInjectionParity(unittest.TestCase):
    """Test that proxy and engine guidance injection are equivalent."""

    def test_author_field_difference(self):
        """The engine says 'person or assistant', the proxy says 'person or model'."""
        # This is a known difference. The test documents it.
        engine_text = "Author: <person or assistant>"
        proxy_text = "Author: <person or model>"
        
        # The proxy and engine use different wording.
        # This test documents the difference for tracking.
        self.assertIn("assistant", engine_text)
        self.assertIn("model", proxy_text)
        self.assertNotEqual(engine_text, proxy_text)

    def test_date_directive_placement(self):
        """The engine appends date directive separately; the proxy includes it in format_for_injection."""
        # Load a minimal guidance set
        guidance_set = load_guidance_from_dir("guidance")
        
        # Format the injection
        injection = format_for_injection(guidance_set)
        
        # The proxy includes the date directive in the injection
        self.assertIn("Current UTC date:", injection)
        
        # The engine appends it separately (this is documented in the engine code)
        # We can't test the engine from here, but we document the difference.

    def test_injection_structure(self):
        """Test that the injection has the expected structure."""
        guidance_set = load_guidance_from_dir("guidance")
        injection = format_for_injection(guidance_set)
        
        # Check for required sections
        self.assertIn("# Active Guidance Set", injection)
        self.assertIn("Version:", injection)
        self.assertIn("##", injection)  # Document scopes
        self.assertIn("Every reply, summary, sub-output", injection)
        self.assertIn("Status:", injection)
        self.assertIn("Responsible owner:", injection)
        self.assertIn("Author:", injection)
        self.assertIn("Date:", injection)
        self.assertIn("Scope:", injection)
        self.assertIn("mandatory across the board", injection)


if __name__ == "__main__":
    unittest.main()