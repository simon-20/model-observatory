"""JSONC parsing: JSON with comments and trailing commas."""

from __future__ import annotations

import json


def loads(text: str) -> object:
    """Parse JSONC: JSON extended with // and /* */ comments and trailing commas."""
    return json.loads(_strip_trailing_commas(_strip_comments(text)))


def _skip_string(text: str, start: int) -> int:
    """Return the index just past the string literal that starts at ``start``."""
    i = start + 1
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            return i + 1
        i += 1
    return n


def _strip_comments(text: str) -> str:
    """Remove // and /* */ comments, leaving strings untouched.

    Comment characters are replaced with spaces (newlines are preserved) so that
    error positions stay meaningful.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            j = _skip_string(text, i)
            out.append(text[i:j])
            i = j
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_trailing_commas(text: str) -> str:
    """Blank out commas that are followed only by whitespace and } or ]."""
    out: list[str] = []
    pending: int | None = None  # index in ``out`` of the last candidate comma
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            j = _skip_string(text, i)
            out.append(text[i:j])
            i = j
            pending = None
            continue
        if ch == ",":
            pending = len(out)
        elif ch in "}]":
            if pending is not None:
                out[pending] = " "
            pending = None
        elif not ch.isspace():
            pending = None
        out.append(ch)
        i += 1
    return "".join(out)
