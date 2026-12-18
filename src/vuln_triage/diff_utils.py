"""Utilities for decoding, stripping, and bounding git patch diffs."""

from __future__ import annotations

import base64
import re

_GIT_DIFF_HEADER = re.compile(r"^diff --git ", re.MULTILINE)
_BINARY_LINE = re.compile(r"^(?:Binary files |GIT binary patch)", re.MULTILINE)
_INDEX_LINE = re.compile(r"^index [0-9a-f]+\.\.[0-9a-f]+(?: \d+)?$")


def decode_patch_b64(patch_text_b64: str) -> str:
    """Decode base64-encoded patch text safely as UTF-8."""
    if not patch_text_b64:
        return ""
    raw = base64.b64decode(patch_text_b64)
    return raw.decode("utf-8", errors="replace")


def extract_unified_diff(
    patch_text: str,
    *,
    max_chars: int = 4500,
    max_files: int = 6,
    strip_mailbox_headers: bool = True,
) -> str:
    """Strip git email/stat headers, drop binary noise, and bound total diff size.

    Preserves ``diff --git`` headers, file markers, ``@@`` hunk headers, and changed lines
    so model inputs stay under the configured context budget without slicing mid-header.
    """
    if not patch_text:
        return ""

    text = patch_text.replace("\r\n", "\n")

    if strip_mailbox_headers:
        match = _GIT_DIFF_HEADER.search(text)
        if match:
            text = text[match.start() :]

    chunks = re.split(r"(?=^diff --git )", text, flags=re.MULTILINE)
    kept_chunks: list[str] = []
    skipped_files = 0

    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        if _BINARY_LINE.search(chunk):
            skipped_files += 1
            continue
        if len(kept_chunks) >= max_files:
            skipped_files += 1
            continue

        lines = [line for line in chunk.splitlines() if not _INDEX_LINE.match(line)]
        kept_chunks.append("\n".join(lines))

    combined = "\n\n".join(kept_chunks).strip()
    if not combined:
        combined = text.strip()

    if skipped_files:
        combined = f"{combined}\n\n[... {skipped_files} additional/binary file(s) omitted ...]"

    if len(combined) > max_chars:
        suffix = "\n[... diff truncated ...]"
        budget = max(0, max_chars - len(suffix))
        cut = combined.rfind("\n", 0, budget)
        if cut < budget // 2:
            cut = budget
        combined = combined[:cut].rstrip() + suffix

    return combined


def extract_commit_subject(commit_message: str, max_chars: int = 500) -> str:
    """Trim git stat trailers from commit messages and cap length."""
    if not commit_message:
        return ""
    msg = commit_message.strip()
    # Strip trailing diffstat summaries like " foo.py | 6 +++---"
    msg = re.sub(r"\s+\S+\s+\|\s+\d+\s+[+\-]+.*$", "", msg, flags=re.DOTALL).strip()
    if len(msg) > max_chars:
        msg = msg[: max_chars - 3].rstrip() + "..."
    return msg
