"""Unit tests for data normalization, difficulty tagging, and leakage verification."""

from __future__ import annotations

import pytest

from vuln_triage.data import (
    is_easy_cwe,
    is_vuldb_boilerplate,
    normalize_text,
    parse_cwes,
    pick_cvss,
    to_parent_attack_ids,
    verify_zero_leakage,
)


def test_parse_cwes_and_parent_attack_ids() -> None:
    assert parse_cwes("CWE-89, cwe-20, CWE-89") == ["CWE-20", "CWE-89"]
    assert parse_cwes(["information disclosure vulnerability"]) == []
    assert to_parent_attack_ids(["T1078.001", "T1078.004", "T1005", "bad"]) == ["T1005", "T1078"]


def test_easy_hard_and_vuldb_tagging() -> None:
    assert is_easy_cwe("A SQL injection flaw allows remote execution.")
    assert not is_easy_cwe("Missing authorization check allows reading another tenant record.")
    assert is_vuldb_boilerplate(normalize_text("  A vulnerability\n was found in Foo. "))


def test_pick_cvss_priority() -> None:
    score, ver, tier = pick_cvss(
        {"cvss_v4_0": None, "cvss_v3_1": 9.1, "cvss_v3_0": 7.5, "cvss_v2_0": 5.0},
        ["cvss_v4_0", "cvss_v3_1", "cvss_v3_0", "cvss_v2_0"],
    )
    assert (score, ver, tier) == (9.1, "3.1", "Critical")


def test_verify_zero_leakage_catches_alias_and_desc_overlap() -> None:
    splits_clean = {
        "train": [{"vuln_id": "CVE-1", "meta": {"norm_desc": "desc one"}}],
        "test": [{"vuln_id": "CVE-2", "meta": {"norm_desc": "desc two"}}],
    }
    res = verify_zero_leakage(splits_clean, {"CVE-1": ["GHSA-1"], "CVE-2": ["GHSA-2"]})
    assert res["shared_vuln_ids_across_splits"] == 0
    assert res["shared_aliases_across_splits"] == 0
    assert res["shared_norm_descs_across_splits"] == 0

    with pytest.raises(AssertionError, match="alias/entity leakage"):
        verify_zero_leakage(splits_clean, {"CVE-1": ["GHSA-SHARED"], "CVE-2": ["GHSA-SHARED"]})

    with pytest.raises(AssertionError, match="alias/entity leakage"):
        verify_zero_leakage(splits_clean, {"CVE-1": ["CVE-2"], "CVE-2": []})

    splits_desc_leak = {
        "train": [{"vuln_id": "CVE-1", "meta": {"norm_desc": "same desc"}}],
        "test": [{"vuln_id": "CVE-2", "meta": {"norm_desc": "same desc"}}],
    }
    with pytest.raises(AssertionError, match="norm_desc leakage"):
        verify_zero_leakage(splits_desc_leak, {})
