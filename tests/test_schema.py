"""Unit tests for strict Pydantic triage schemas and patch-diff cleanup."""

from __future__ import annotations

import base64

from vuln_triage.diff_utils import (
    decode_patch_b64,
    extract_commit_subject,
    extract_unified_diff,
)
from vuln_triage.schema import (
    cvss_to_severity,
    format_user_prompt,
    parse_model_output,
    serialize_target_json,
)


def test_cvss_to_severity_tiers() -> None:
    assert cvss_to_severity(None) is None
    assert cvss_to_severity(0.0) == "Low"
    assert cvss_to_severity(3.9) == "Low"
    assert cvss_to_severity(4.0) == "Medium"
    assert cvss_to_severity(6.9) == "Medium"
    assert cvss_to_severity(7.0) == "High"
    assert cvss_to_severity(8.9) == "High"
    assert cvss_to_severity(9.0) == "Critical"
    assert cvss_to_severity(10.0) == "Critical"


def test_task_scoped_schema_accepts_and_canonicalizes() -> None:
    raw = serialize_target_json(["cwe"], {"cwe_ids": ["cwe-89", "CWE-20", "CWE-89"]})
    assert raw == '{"cwe_ids":["CWE-20","CWE-89"]}'

    parsed, err = parse_model_output(raw, ["cwe"])
    assert err is None
    assert parsed == {"cwe_ids": ["CWE-20", "CWE-89"]}


def test_task_scoped_schema_rejects_extra_keys_and_bad_ids() -> None:
    parsed, err = parse_model_output('{"severity":"High","cwe_ids":["CWE-79"]}', ["severity"])
    assert parsed is None
    assert err == "schema_validation_error"

    parsed, err = parse_model_output('{"attack_techniques":["T1190.001"]}', ["attack"])
    assert parsed is None
    assert err == "schema_validation_error"

    parsed, err = parse_model_output("not json", ["severity"])
    assert parsed is None
    assert err == "json_parse_error"


def test_joint_schema_and_prompt_modes() -> None:
    payload = {
        "severity": "Critical",
        "cwe_ids": ["CWE-94"],
        "attack_techniques": ["T1190", "T1059"],
    }
    raw = serialize_target_json(["severity", "cwe", "attack"], payload)
    parsed, err = parse_model_output(raw, ["severity", "cwe", "attack"])
    assert err is None
    assert parsed == {
        "severity": "Critical",
        "cwe_ids": ["CWE-94"],
        "attack_techniques": ["T1059", "T1190"],
    }

    prompt_diff_only = format_user_prompt(
        ["cwe"],
        description="SHOULD NOT APPEAR",
        commit_message="Fixes SQL injection",
        patch_diff="diff --git a/app.py b/app.py\n-bad\n+good",
        mode="diff_only",
    )
    assert "SHOULD NOT APPEAR" not in prompt_diff_only
    assert "Fixes SQL injection" not in prompt_diff_only
    assert "diff --git a/app.py b/app.py" in prompt_diff_only


def test_diff_utils_strip_headers_and_truncate() -> None:
    raw_patch = (
        "From abc123 Mon Sep 17 00:00:00 2001\n"
        "From: Dev <dev@example.com>\n"
        "Subject: [PATCH] Fix check\n\n---\n"
        "diff --git a/src/a.py b/src/a.py\n"
        "index 1111111..2222222 100644\n"
        "--- a/src/a.py\n+++ b/src/a.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-if x:\n+if x and y:\n"
        "diff --git a/img.png b/img.png\n"
        "Binary files a/img.png and b/img.png differ\n"
    )
    b64 = base64.b64encode(raw_patch.encode("utf-8")).decode("ascii")
    cleaned = extract_unified_diff(decode_patch_b64(b64), max_chars=200)
    assert not cleaned.startswith("From abc123")
    assert "index 1111111..2222222" not in cleaned
    assert "Binary files" not in cleaned
    assert len(cleaned) <= 200
    assert "additional/binary file(s) omitted" in cleaned or "diff truncated" in cleaned

    subject = extract_commit_subject(
        "[PATCH] Require xsrf token (#123) web.py | 6 ++++++ requirements.txt | 2 +-"
    )
    assert subject == "[PATCH] Require xsrf token (#123)"
