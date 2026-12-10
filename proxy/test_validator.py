# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Unit tests for the guidance reply-header validator."""

import unittest

from validate import validate_reply_header, strip_header, STATUSES


class TestValidator(unittest.TestCase):
    def test_valid_header(self):
        text = (
            "Status: complete; Responsible owner: Harper Sanford; Author: assistant; "
            "Date: 2026-12-10; Scope: test\n\nBody text here."
        )
        result = validate_reply_header(text)
        self.assertTrue(result.ok)
        self.assertEqual(result.verdict, "pass")
        self.assertEqual(result.fields["Status"], "complete")
        self.assertEqual(result.fields["Date"], "2026-12-10")

    def test_wrapped_header(self):
        text = (
            "Status: complete; Responsible\n"
            "owner: Harper Sanford; Author: assistant; Date: 2026-12-10; Scope: test\n\n"
            "Body."
        )
        result = validate_reply_header(text)
        self.assertTrue(result.ok)

    def test_missing_header(self):
        text = "Just a reply with no header."
        result = validate_reply_header(text)
        self.assertFalse(result.ok)
        self.assertEqual(result.verdict, "fail")

    def test_empty_reply(self):
        result = validate_reply_header("")
        self.assertFalse(result.ok)

    def test_unknown_status(self):
        text = (
            "Status: maybe; Responsible owner: Harper Sanford; Author: assistant; "
            "Date: 2026-12-10; Scope: test\n\nBody."
        )
        result = validate_reply_header(text)
        self.assertFalse(result.ok)
        self.assertIn("unknown status", result.reason)

    def test_bad_date(self):
        text = (
            "Status: complete; Responsible owner: Harper Sanford; Author: assistant; "
            "Date: 2026/12/10; Scope: test\n\nBody."
        )
        result = validate_reply_header(text)
        self.assertFalse(result.ok)
        self.assertIn("malformed date", result.reason)

    def test_missing_field(self):
        text = (
            "Status: complete; Responsible owner: Harper Sanford; Author: assistant; "
            "Date: 2026-12-10\n\nBody."
        )
        result = validate_reply_header(text)
        self.assertFalse(result.ok)
        self.assertIn("missing field", result.reason)

    def test_empty_field(self):
        text = (
            "Status: complete; Responsible owner: ; Author: assistant; "
            "Date: 2026-12-10; Scope: test\n\nBody."
        )
        result = validate_reply_header(text)
        self.assertFalse(result.ok)
        self.assertIn("empty field", result.reason)

    def test_all_statuses_valid(self):
        for status in STATUSES:
            text = (
                f"Status: {status}; Responsible owner: Harper Sanford; Author: assistant; "
                "Date: 2026-12-10; Scope: test\n\nBody."
            )
            result = validate_reply_header(text)
            self.assertTrue(result.ok, f"status '{status}' should be valid")

    def test_strip_header(self):
        text = (
            "Status: complete; Responsible owner: Harper Sanford; Author: assistant; "
            "Date: 2026-12-10; Scope: test\n\nBody text here."
        )
        body = strip_header(text)
        self.assertIn("Body text here.", body)
        self.assertNotIn("Status:", body)

    def test_no_header_strip(self):
        text = "Just a reply."
        body = strip_header(text)
        self.assertEqual(body, text)


if __name__ == "__main__":
    unittest.main()