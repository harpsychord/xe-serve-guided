# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Guidance reply-header validator.

Checks the five-field header shape required by the guidance set:

    Status: <complete | pending input | incomplete | cannot verify>; Responsible
    owner: <person>; Author: <person or model>; Date: <YYYY-MM-DD>; Scope: <task
    or subject>

The validator checks shape only. It does not interpret field values, and it does
not apply content or voice rules. A reply that omits the header fails; a reader
who sees no header knows the set was not applied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

STATUSES = {"complete", "pending input", "incomplete", "cannot verify"}
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# The header is the first non-empty line of the reply. It may wrap across lines
# (the guidance README shows a wrapped example); the validator joins wrapped
# lines until it has seen all five fields or runs out of lines.
FIELD_NAMES = ("Status", "Responsible owner", "Author", "Date", "Scope")
FIELD_SEP = ";"


@dataclass
class ValidationResult:
    ok: bool
    # One of: pass, fail, error
    verdict: str
    # The header text the validator extracted (empty when no header found).
    header: str = ""
    # Parsed fields, in order, when present.
    fields: dict[str, str] = field(default_factory=dict)
    # Human-readable reason on failure.
    reason: str = ""


def _join_header_lines(text: str, max_lines: int = 6) -> tuple[str, list[str]]:
    """Return (joined_header, remaining_lines).

    Joins leading non-empty lines until all five field names have been seen or
    max_lines is reached. Lines are joined with a single space (the guidance
    README wraps the header across lines).
    """
    lines = text.splitlines()
    # Skip leading blank lines.
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    if i >= len(lines):
        return "", lines

    joined_parts: list[str] = []
    seen: set[str] = set()
    for _ in range(max_lines):
        if i >= len(lines):
            break
        line = lines[i].strip()
        if not line:
            break
        joined_parts.append(line)
        i += 1
        for name in FIELD_NAMES:
            if name + ":" in line or name + " :" in line:
                seen.add(name)
        if seen >= set(FIELD_NAMES):
            break

    joined = " ".join(joined_parts)
    return joined, lines[i:]


def _parse_fields(header: str) -> dict[str, str]:
    """Parse 'Name: value; Name: value; ...' into an ordered dict."""
    fields: dict[str, str] = {}
    # Split on the field separator, but only at top level (the values here do
    # not contain semicolons in practice; the guidance set does not use them).
    for part in header.split(FIELD_SEP):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            continue
        name, _, value = part.partition(":")
        name = name.strip()
        value = value.strip()
        if name in FIELD_NAMES:
            fields[name] = value
    return fields


def validate_reply_header(text: str) -> ValidationResult:
    """Validate the reply header shape. Returns a ValidationResult."""
    if not text or not text.strip():
        return ValidationResult(ok=False, verdict="fail", reason="empty reply text")

    header, _ = _join_header_lines(text)
    if not header:
        return ValidationResult(ok=False, verdict="fail", reason="no header line found")

    fields = _parse_fields(header)

    missing = [name for name in FIELD_NAMES if name not in fields]
    if missing:
        return ValidationResult(
            ok=False,
            verdict="fail",
            header=header,
            fields=fields,
            reason="missing field(s): " + ", ".join(missing),
        )

    empty = [name for name, value in fields.items() if not value]
    if empty:
        return ValidationResult(
            ok=False,
            verdict="fail",
            header=header,
            fields=fields,
            reason="empty field(s): " + ", ".join(empty),
        )

    status = fields["Status"]
    if status not in STATUSES:
        return ValidationResult(
            ok=False,
            verdict="fail",
            header=header,
            fields=fields,
            reason=f"unknown status '{status}'",
        )

    date = fields["Date"]
    if not DATE_RE.match(date):
        return ValidationResult(
            ok=False,
            verdict="fail",
            header=header,
            fields=fields,
            reason=f"malformed date '{date}'",
        )

    return ValidationResult(ok=True, verdict="pass", header=header, fields=fields)


def strip_header(text: str) -> str:
    """Remove the header lines from the reply, returning the body only.

    If no valid header is found, returns the text unchanged.
    """
    header, remaining = _join_header_lines(text)
    if not header:
        return text
    # Check if the header is actually valid; if not, don't strip.
    result = validate_reply_header(text)
    if not result.ok:
        return text
    # Re-join the remaining lines, dropping leading blanks.
    body_lines = [line for line in remaining]
    # Drop leading blank lines.
    i = 0
    while i < len(body_lines) and not body_lines[i].strip():
        i += 1
    return "\n".join(body_lines[i:])