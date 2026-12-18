"""Unit tests for deterministic triage evaluation metrics."""

from __future__ import annotations

from vuln_triage.eval import clean_generation, evaluate_rows
from vuln_triage.train import truncate_prompt_preserving_tail


def test_truncate_prompt_preserving_tail() -> None:
    class _FakeTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(range(len(text)))

    tok = _FakeTok()
    short_ids = truncate_prompt_preserving_tail(tok, "abcdef", max_length=20, tail_tokens=4)
    assert short_ids == [0, 1, 2, 3, 4, 5]

    long_ids = truncate_prompt_preserving_tail(tok, "x" * 100, max_length=20, tail_tokens=5)
    assert len(long_ids) == 20
    assert long_ids[:15] == list(range(15))
    assert long_ids[-5:] == [95, 96, 97, 98, 99]


def test_clean_generation_strips_thinking_tags_and_optional_fences() -> None:
    raw = (
        "<|content_thinking|>Let me guess CWE-999<|end_message|>"
        '<|content_text|>{"cwe_ids":["CWE-89"]}<|end_message|><|content_model_end_sampling|>'
    )
    assert clean_generation(raw) == '{"cwe_ids":["CWE-89"]}'

    fenced = '```json\n{"severity":"High"}\n```'
    assert clean_generation(fenced, strip_fences=False).startswith("```")
    assert clean_generation(fenced, strip_fences=True) == '{"severity":"High"}'

    padded = '["T1190"]<|end_message|><|endoftext|><|endoftext|>'
    assert clean_generation(padded) == '["T1190"]'


def test_evaluate_rows_scores_all_tasks_and_slices() -> None:
    gold = [
        {
            "example_id": "s1",
            "vuln_id": "CVE-1",
            "task": "severity",
            "fields": ["severity"],
            "target": {"severity": "High"},
            "meta": {"cvss_version": "3.1"},
        },
        {
            "example_id": "s2",
            "vuln_id": "CVE-2",
            "task": "severity",
            "fields": ["severity"],
            "target": {"severity": "Low"},
            "meta": {"cvss_version": "3.1"},
        },
        {
            "example_id": "c1",
            "vuln_id": "CVE-3",
            "task": "cwe",
            "fields": ["cwe"],
            "target": {"cwe_ids": ["CWE-89"]},
            "meta": {"cwe_difficulty": "easy", "has_conflict_dup": False},
        },
        {
            "example_id": "c2",
            "vuln_id": "CVE-4",
            "task": "cwe",
            "fields": ["cwe"],
            "target": {"cwe_ids": ["CWE-862"]},
            "meta": {"cwe_difficulty": "hard", "has_conflict_dup": False},
        },
        {
            "example_id": "a1",
            "vuln_id": "CVE-5",
            "task": "attack",
            "fields": ["attack"],
            "target": {"attack_techniques": ["T1059", "T1190"]},
            "meta": {},
        },
        {
            "example_id": "j1",
            "vuln_id": "CVE-3",
            "task": "joint_sev_cwe",
            "fields": ["severity", "cwe"],
            "target": {"severity": "High", "cwe_ids": ["CWE-89"]},
            "meta": {"cwe_difficulty": "easy", "cvss_version": "3.1"},
        },
        {
            "example_id": "pd1",
            "vuln_id": "CVE-6",
            "task": "patch_diff_only",
            "fields": ["cwe"],
            "target": {"cwe_ids": ["CWE-79"]},
            "meta": {"cwe_source": "cwe_patch"},
        },
        {
            "example_id": "pf1",
            "vuln_id": "CVE-6",
            "task": "patch_full",
            "fields": ["severity", "cwe"],
            "target": {"severity": "Medium", "cwe_ids": ["CWE-79"]},
            "meta": {"cwe_source": "cwe_patch", "cvss_version": "3.1"},
        },
    ]
    preds = [
        {"example_id": "s1", "raw_output": '{"severity":"High"}', "latency_ms": 100.0},
        {"example_id": "s2", "raw_output": '{"severity":"Medium"}', "latency_ms": 120.0},
        {"example_id": "c1", "raw_output": '{"cwe_ids":["CWE-89"]}'},
        {"example_id": "c2", "raw_output": '{"cwe_ids":["CWE-999"]}'},  # OOV wrong
        {"example_id": "a1", "raw_output": '{"attack_techniques":["T1190"]}'},
        {"example_id": "j1", "raw_output": '{"severity":"High","cwe_ids":["CWE-89"]}'},
        {"example_id": "pd1", "raw_output": "```json\n{\"cwe_ids\":[\"CWE-79\"]}\n```"},
        {"example_id": "pf1", "raw_output": '{"severity":"Medium","cwe_ids":["CWE-79"]}'},
    ]
    metrics, errors = evaluate_rows(
        gold,
        preds,
        train_cwe_vocab={"CWE-79", "CWE-89", "CWE-862"},
        train_atk_vocab={"T1059", "T1190"},
        n_resamples=200,
    )

    assert metrics["severity"]["accuracy"] == 0.5
    assert metrics["severity"]["ordinal_mae_on_valid"] == 0.5
    assert metrics["cwe"]["by_difficulty"]["easy"]["exact_match"] == 1.0
    assert metrics["cwe"]["by_difficulty"]["hard"]["exact_match"] == 0.0
    assert metrics["cwe"]["oov_pred_count"] == 1
    assert metrics["attack"]["sample_recall"] == 0.5
    assert "micro_f1_ci95" in metrics["attack"]
    assert metrics["joint_sev_cwe"]["all_fields_exact_match"] == 1.0
    # pd1 failed strict raw JSON parse due to markdown fences, passed diagnostic fence strip
    assert metrics["format_health"]["by_task"]["patch_diff_only"]["raw_schema_pass_rate"] == 0.0
    assert (
        metrics["format_health"]["by_task"]["patch_diff_only"][
            "fence_stripped_schema_pass_rate"
        ]
        == 1.0
    )
    assert metrics["patch_full"]["paired_diff_only_vs_full_cwe"]["n"] == 1
    assert "severity" in errors and len(errors["severity"]) == 1
