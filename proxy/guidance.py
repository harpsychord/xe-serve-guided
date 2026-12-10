# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Guidance loader and injector for the reply validator proxy.

Loads the guidance set from a directory or uses inline text, and injects it
into the system prompt before forwarding requests to the engine.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class GuidanceDocument:
    """A single guidance document."""
    path: str
    scope: str
    content: str


@dataclass
class GuidanceSet:
    """A loaded guidance set."""
    version: str
    documents: list[GuidanceDocument]


def current_utc_date() -> str:
    """Return the current UTC date in YYYY-MM-DD format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def date_directive() -> str:
    """Return the date directive for the guidance injection."""
    date = current_utc_date()
    return (
        f"Current UTC date: {date}\n"
        "Use this value, and no other, for the Date field of the reply header. "
        "It is the only date source in the request; if it were absent the field "
        "would have to be reported as unavailable rather than guessed."
    )


def parse_document_header(content: str) -> tuple[str, str]:
    """Extract scope from a document's header.

    Looks for a line like 'Scope: <text>' or '## <scope>'.
    Returns (scope, body) where body is the content without the header.
    """
    lines = content.splitlines()
    scope = "General"
    body_start = 0

    # Look for the first few lines that might be a header.
    for i, line in enumerate(lines[:10]):
        # Try "Scope: <text>"
        match = re.match(r"^Scope:\s*(.+)$", line.strip())
        if match:
            scope = match.group(1).strip()
            body_start = i + 1
            break

        # Try "## <scope>"
        match = re.match(r"^##\s+(.+)$", line.strip())
        if match:
            scope = match.group(1).strip()
            body_start = i + 1
            break

    body = "\n".join(lines[body_start:]).strip()
    return scope, body


def load_guidance_from_dir(guidance_dir: str | Path) -> GuidanceSet:
    """Load a guidance set from a directory.

    Expects a README.md with the index and the referenced documents.
    """
    guidance_path = Path(guidance_dir)
    readme_path = guidance_path / "README.md"

    if not readme_path.exists():
        raise FileNotFoundError(f"Guidance directory {guidance_dir} has no README.md")

    readme_content = readme_path.read_text()

    # Extract version from the README.
    version_match = re.search(r"\*\*Version:\*\*\s*([^\n]+)", readme_content)
    version = version_match.group(1).strip() if version_match else "1.0.0"

    # Extract document paths from the README.
    # Look for lines like "- [Title](path.md)" or "- [Title](./path.md)"
    doc_matches = re.findall(r"^-\s+\[[^\]]+\]\(([^)]+)\)", readme_content, re.MULTILINE)

    documents = []
    for doc_path in doc_matches:
        # Clean the path (remove ./ if present).
        doc_path = doc_path.lstrip("./")
        full_path = guidance_path / doc_path

        if not full_path.exists():
            # Document referenced but doesn't exist; skip it.
            continue

        content = full_path.read_text()
        scope, body = parse_document_header(content)
        documents.append(GuidanceDocument(path=doc_path, scope=scope, content=body))

    return GuidanceSet(version=version, documents=documents)


def format_for_injection(guidance_set: GuidanceSet) -> str:
    """Format a guidance set for injection into the system prompt."""
    parts = [
        "# Active Guidance Set",
        "",
        f"Version: {guidance_set.version}",
        "",
    ]

    for doc in guidance_set.documents:
        parts.append(f"## {doc.scope}")
        parts.append("")
        parts.append(doc.content)
        parts.append("")

    # Add the header rule directive.
    parts.extend([
        "---",
        "",
        "Every reply, summary, sub-output, and derived view under this guidance set begins with a "
        "compact header carrying five fields:",
        "",
        "Status: <complete | pending input | incomplete | cannot verify>; "
        "Responsible owner: <person>; Author: <person or model>; "
        "Date: <date>; Scope: <task or subject>",
        "",
        "This header is mandatory across the board, not just on consequential items.",
        "",
        date_directive(),
    ])

    return "\n".join(parts)


def default_guidance_set() -> GuidanceSet:
    """Return a minimal default guidance set with just the header rule."""
    doc = GuidanceDocument(
        path="default",
        scope="Reply Header",
        content=(
            "Every reply must begin with a five-field header:\n\n"
            "Status: <complete | pending input | incomplete | cannot verify>; "
            "Responsible owner: <person>; Author: <person or model>; "
            "Date: <date>; Scope: <task or subject>\n\n"
            "This header is mandatory."
        ),
    )
    return GuidanceSet(version="1.0.0", documents=[doc])


def load_guidance(guidance_dir: Optional[str] = None, guidance_text: Optional[str] = None) -> GuidanceSet:
    """Load guidance from a directory or inline text, or use the default.

    Args:
        guidance_dir: Path to a guidance directory with README.md and documents.
        guidance_text: Inline guidance text (overrides guidance_dir).

    Returns:
        A GuidanceSet ready for injection.
    """
    if guidance_text:
        # Inline text: use it as a single document.
        doc = GuidanceDocument(path="inline", scope="Guidance", content=guidance_text)
        return GuidanceSet(version="1.0.0", documents=[doc])

    if guidance_dir:
        return load_guidance_from_dir(guidance_dir)

    # Default: minimal set with just the header rule.
    return default_guidance_set()


def inject_guidance(messages: list[dict], guidance_set: GuidanceSet) -> list[dict]:
    """Inject the guidance into the leading system/developer message.

    Args:
        messages: List of chat messages (OpenAI format).
        guidance_set: The guidance set to inject.

    Returns:
        A new list of messages with the guidance injected.
    """
    injection = format_for_injection(guidance_set)

    # Find the leading system/developer messages.
    lead_count = 0
    while lead_count < len(messages) and messages[lead_count].get("role") in ("system", "developer"):
        lead_count += 1

    if lead_count == 0:
        # No system/developer message; insert one at the front.
        return [{"role": "system", "content": injection}] + messages
    else:
        # Prepend the guidance to the first system/developer message.
        new_messages = messages.copy()
        first = new_messages[0]
        new_content = injection
        if first.get("content"):
            new_content += "\n\n" + first["content"]
        new_messages[0] = {**first, "content": new_content}
        return new_messages