"""Deterministic evaluation harness for vuln-triage-slm.

Evaluates JSONL predictions (joined to gold split records by ``example_id``) with:
- Strict format health (raw JSON parse rate + Pydantic schema pass rate, plus diagnostic
  fence-stripped parse rate for zero-shot baselines).
- Severity: accuracy, macro-F1, per-class P/R/F1, ordinal MAE, CVSS-version breakdown.
- CWE (View-1003): exact-match, micro-F1, macro-F1 (union of gold/pred, matching
  exploitintel/cve-cwe-consensus/evaluate.py), Easy vs. Hard strata, conflict-free slice.
- ATT&CK (parent Txxxx): exact-match, micro/macro-F1, sample precision/recall with
  bootstrap 95% CIs (default 1,000 resamples).
- Joint calls (``joint_sev_cwe``): all-keys exact match + paired delta vs. single-task.
- Patch tasks (``patch_diff_only`` vs. ``patch_full``): CWE/severity metrics + paired delta.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from vuln_triage.schema import parse_model_output

SEVERITY_TIERS = ("Low", "Medium", "High", "Critical")
SEVERITY_TO_ORD = {tier: idx for idx, tier in enumerate(SEVERITY_TIERS)}

_THINK_BLOCK_RE = re.compile(r"<\|content_thinking\|>.*?(?:<\|end_message\|>|$)", re.DOTALL)
_SPECIAL_TAG_RE = re.compile(
    r"<\|(?:content_text|end_message|content_model_end_sampling|message_model|endoftext)\|>"
)
_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def clean_generation(text: str, *, strip_fences: bool = False) -> str:
    """Strip Inkling-2-Mini special markers, padding tokens, and any leaked thinking block."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    for stop in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
        if stop in cleaned:
            cleaned = cleaned.split(stop, 1)[0]
    cleaned = _SPECIAL_TAG_RE.sub("", cleaned).strip()
    if strip_fences:
        match = _FENCE_RE.match(cleaned)
        if match:
            cleaned = match.group(1).strip()
    return cleaned


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def _bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci_level) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean": round(float(arr.mean()), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
    }


def _bootstrap_micro_f1_ci(
    tp_fp_fn: list[tuple[int, int, int]],
    *,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    if not tp_fp_fn:
        return {"value": 0.0, "low": 0.0, "high": 0.0}
    arr = np.asarray(tp_fp_fn, dtype=np.float64)
    base_f1 = _prf(int(arr[:, 0].sum()), int(arr[:, 1].sum()), int(arr[:, 2].sum()))[2]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    sums = arr[idx].sum(axis=1)
    tp = sums[:, 0]
    fp = sums[:, 1]
    fn = sums[:, 2]
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0, (2.0 * tp) / denom, 0.0)
    alpha = (1.0 - ci_level) / 2.0
    low, high = np.quantile(f1s, [alpha, 1.0 - alpha])
    return {
        "value": round(float(base_f1), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
    }


def score_severity_rows(
    pairs: list[tuple[dict[str, Any], dict[str, Any] | None]],
) -> dict[str, Any]:
    """Compute severity classification metrics from ``(gold_row, parsed_pred_or_none)``."""
    n = len(pairs)
    if n == 0:
        return {"n": 0}

    correct = 0
    valid = 0
    abs_errors: list[int] = []
    per_class: dict[str, list[int]] = {t: [0, 0, 0] for t in SEVERITY_TIERS}  # tp, fp, fn
    confusion: dict[str, dict[str, int]] = {
        t: {p: 0 for p in (*SEVERITY_TIERS, "INVALID")} for t in SEVERITY_TIERS
    }
    by_cvss_ver: dict[str, list[int]] = defaultdict(list)

    for gold_row, parsed in pairs:
        true_sev = gold_row["target"]["severity"]
        ver = gold_row.get("meta", {}).get("cvss_version") or "unknown"
        pred_sev = parsed.get("severity") if parsed is not None else None

        if pred_sev in SEVERITY_TO_ORD:
            valid += 1
            hit = int(pred_sev == true_sev)
            correct += hit
            abs_errors.append(abs(SEVERITY_TO_ORD[pred_sev] - SEVERITY_TO_ORD[true_sev]))
            confusion[true_sev][pred_sev] += 1
            by_cvss_ver[ver].append(hit)
            if pred_sev == true_sev:
                per_class[true_sev][0] += 1
            else:
                per_class[pred_sev][1] += 1
                per_class[true_sev][2] += 1
        else:
            confusion[true_sev]["INVALID"] += 1
            per_class[true_sev][2] += 1
            by_cvss_ver[ver].append(0)

    class_metrics: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for tier in SEVERITY_TIERS:
        tp, fp, fn = per_class[tier]
        p, r, f1 = _prf(tp, fp, fn)
        support = tp + fn
        class_metrics[tier] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0 or fp > 0:
            f1s.append(f1)

    return {
        "n": n,
        "valid_pred_rate": round(valid / n, 4),
        "accuracy": round(correct / n, 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "ordinal_mae_on_valid": round(float(np.mean(abs_errors)), 4) if abs_errors else None,
        "per_class": class_metrics,
        "by_cvss_version_acc": {
            ver: {"n": len(hits), "accuracy": round(sum(hits) / len(hits), 4)}
            for ver, hits in sorted(by_cvss_ver.items())
        },
        "confusion": confusion,
    }


def score_multilabel_rows(
    pairs: list[tuple[dict[str, Any], dict[str, Any] | None]],
    key: str,
    *,
    train_vocab: set[str] | None = None,
    bootstrap: bool = False,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact-match, micro/macro F1 (union vocab), and optional bootstrap CIs."""
    n = len(pairs)
    if n == 0:
        return {"n": 0}

    micro_tp = micro_fp = micro_fn = 0
    exact = 0
    per_label: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    row_tp_fp_fn: list[tuple[int, int, int]] = []
    sample_recalls: list[float] = []
    sample_precisions: list[float] = []
    exact_hits: list[float] = []
    total_preds = 0
    oov_preds = 0

    for gold_row, parsed in pairs:
        true_set = set(gold_row["target"][key])
        pred_list = parsed.get(key, []) if parsed is not None else []
        pred_set = set(pred_list)

        if train_vocab is not None:
            for item in pred_set:
                total_preds += 1
                if item not in train_vocab:
                    oov_preds += 1

        tp = len(pred_set & true_set)
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
        row_tp_fp_fn.append((tp, fp, fn))

        hit = int(pred_set == true_set)
        exact += hit
        exact_hits.append(float(hit))
        if true_set:
            sample_recalls.append(tp / len(true_set))
        if pred_set:
            sample_precisions.append(tp / len(pred_set))
        else:
            sample_precisions.append(0.0)

        for lab in true_set | pred_set:
            if lab in true_set and lab in pred_set:
                per_label[lab][0] += 1
            elif lab in pred_set:
                per_label[lab][1] += 1
            else:
                per_label[lab][2] += 1

    micro_p, micro_r, micro_f1 = _prf(micro_tp, micro_fp, micro_fn)
    macro_f1 = (
        sum(_prf(*counts)[2] for counts in per_label.values()) / len(per_label)
        if per_label
        else 0.0
    )

    out: dict[str, Any] = {
        "n": n,
        "exact_match": round(exact / n, 4),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "num_labels_in_union": len(per_label),
        "sample_precision": round(float(np.mean(sample_precisions)), 4),
        "sample_recall": round(float(np.mean(sample_recalls)), 4) if sample_recalls else 0.0,
    }
    if train_vocab is not None:
        out["oov_pred_rate"] = round(oov_preds / total_preds, 4) if total_preds else 0.0
        out["oov_pred_count"] = oov_preds
    if bootstrap:
        out["exact_match_ci95"] = _bootstrap_ci(exact_hits, n_resamples=n_resamples, seed=seed)
        out["micro_f1_ci95"] = _bootstrap_micro_f1_ci(
            row_tp_fp_fn, n_resamples=n_resamples, seed=seed
        )
        out["sample_recall_ci95"] = _bootstrap_ci(
            sample_recalls, n_resamples=n_resamples, seed=seed
        )
    return out


def _extract_train_vocabs(train_path: Path | None) -> tuple[set[str] | None, set[str] | None]:
    if train_path is None or not train_path.exists():
        return None, None
    cwe_vocab: set[str] = set()
    atk_vocab: set[str] = set()
    for row in load_jsonl(train_path):
        tgt = row.get("target", {})
        cwe_vocab.update(tgt.get("cwe_ids", ()))
        atk_vocab.update(tgt.get("attack_techniques", ()))
    return cwe_vocab, atk_vocab


def evaluate_rows(
    gold_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    *,
    train_cwe_vocab: set[str] | None = None,
    train_atk_vocab: set[str] | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
    max_errors_per_task: int = 10,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Score prediction rows against gold rows and return ``(metrics, error_samples)``."""
    pred_by_id = {r["example_id"]: r for r in pred_rows}

    parsed_by_task: dict[str, list[tuple[dict[str, Any], dict[str, Any] | None]]] = defaultdict(
        list
    )
    format_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n": 0,
            "raw_json_ok": 0,
            "raw_schema_ok": 0,
            "fence_stripped_schema_ok": 0,
            "errors": Counter(),
        }
    )
    error_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    latencies_ms: list[float] = []
    output_tokens: list[int] = []
    missing_preds = 0

    for gold in gold_rows:
        ex_id = gold["example_id"]
        task = gold["task"]
        fields = gold["fields"]
        pred_rec = pred_by_id.get(ex_id)
        if pred_rec is None:
            missing_preds += 1
            raw_text = ""
        else:
            raw_text = pred_rec.get("raw_output", "")
            if pred_rec.get("latency_ms") is not None:
                latencies_ms.append(float(pred_rec["latency_ms"]))
            if pred_rec.get("output_tokens") is not None:
                output_tokens.append(int(pred_rec["output_tokens"]))

        cleaned_strict = clean_generation(raw_text, strip_fences=False)
        parsed, err = parse_model_output(cleaned_strict, fields)

        st = format_stats[task]
        st["n"] += 1
        if err is None:
            st["raw_json_ok"] += 1
            st["raw_schema_ok"] += 1
            st["fence_stripped_schema_ok"] += 1
        else:
            if err == "schema_validation_error":
                st["raw_json_ok"] += 1
            st["errors"][err] += 1
            cleaned_fenced = clean_generation(raw_text, strip_fences=True)
            _, err_f = parse_model_output(cleaned_fenced, fields)
            if err_f is None:
                st["fence_stripped_schema_ok"] += 1

        parsed_by_task[task].append((gold, parsed))

        if (parsed is None or parsed != gold["target"]) and len(
            error_samples[task]
        ) < max_errors_per_task:
            error_samples[task].append(
                {
                    "example_id": ex_id,
                    "vuln_id": gold["vuln_id"],
                    "fields": fields,
                    "gold": gold["target"],
                    "pred": parsed,
                    "error": err,
                    "raw_output": raw_text[:400],
                    "meta": {
                        k: v
                        for k, v in gold.get("meta", {}).items()
                        if k != "norm_desc"
                    },
                }
            )

    def _fmt(st: dict[str, Any]) -> dict[str, Any]:
        n = st["n"] or 1
        return {
            "n": st["n"],
            "raw_json_parse_rate": round(st["raw_json_ok"] / n, 4),
            "raw_schema_pass_rate": round(st["raw_schema_ok"] / n, 4),
            "fence_stripped_schema_pass_rate": round(st["fence_stripped_schema_ok"] / n, 4),
            "errors": dict(st["errors"]),
        }

    total_n = sum(st["n"] for st in format_stats.values()) or 1
    overall_format = {
        "n": sum(st["n"] for st in format_stats.values()),
        "missing_predictions": missing_preds,
        "raw_json_parse_rate": round(
            sum(st["raw_json_ok"] for st in format_stats.values()) / total_n, 4
        ),
        "raw_schema_pass_rate": round(
            sum(st["raw_schema_ok"] for st in format_stats.values()) / total_n, 4
        ),
        "fence_stripped_schema_pass_rate": round(
            sum(st["fence_stripped_schema_ok"] for st in format_stats.values()) / total_n, 4
        ),
        "by_task": {t: _fmt(st) for t, st in sorted(format_stats.items())},
    }

    metrics: dict[str, Any] = {"format_health": overall_format}

    if "severity" in parsed_by_task:
        metrics["severity"] = score_severity_rows(parsed_by_task["severity"])

    if "cwe" in parsed_by_task:
        cwe_pairs = parsed_by_task["cwe"]
        cwe_res = score_multilabel_rows(cwe_pairs, "cwe_ids", train_vocab=train_cwe_vocab)
        cwe_res["by_difficulty"] = {
            diff: score_multilabel_rows(
                [p for p in cwe_pairs if p[0].get("meta", {}).get("cwe_difficulty") == diff],
                "cwe_ids",
                train_vocab=train_cwe_vocab,
            )
            for diff in ("easy", "hard")
        }
        cwe_res["conflict_free"] = score_multilabel_rows(
            [p for p in cwe_pairs if not p[0].get("meta", {}).get("has_conflict_dup", False)],
            "cwe_ids",
            train_vocab=train_cwe_vocab,
        )
        metrics["cwe"] = cwe_res

    if "attack" in parsed_by_task:
        metrics["attack"] = score_multilabel_rows(
            parsed_by_task["attack"],
            "attack_techniques",
            train_vocab=train_atk_vocab,
            bootstrap=True,
            n_resamples=n_resamples,
            seed=seed,
        )

    if "joint_sev_cwe" in parsed_by_task:
        joint_pairs = parsed_by_task["joint_sev_cwe"]
        all_match = sum(1 for g, p in joint_pairs if p is not None and p == g["target"])
        metrics["joint_sev_cwe"] = {
            "n": len(joint_pairs),
            "all_fields_exact_match": round(all_match / len(joint_pairs), 4),
            "severity": score_severity_rows(joint_pairs),
            "cwe": score_multilabel_rows(joint_pairs, "cwe_ids", train_vocab=train_cwe_vocab),
        }
        # Compare directly against single-task cwe on the exact same vuln_ids
        single_cwe_map = {
            g["vuln_id"]: (g, p)
            for g, p in parsed_by_task.get("cwe", [])
            if not g.get("meta", {}).get("has_conflict_dup", False)
        }
        paired_single = [
            single_cwe_map[g["vuln_id"]]
            for g, _ in joint_pairs
            if g["vuln_id"] in single_cwe_map
        ]
        if paired_single:
            metrics["joint_sev_cwe"]["paired_single_cwe"] = score_multilabel_rows(
                paired_single, "cwe_ids", train_vocab=train_cwe_vocab
            )

    if "patch_diff_only" in parsed_by_task:
        pdiff_pairs = parsed_by_task["patch_diff_only"]
        pdiff_res = score_multilabel_rows(
            pdiff_pairs, "cwe_ids", train_vocab=train_cwe_vocab
        )
        pdiff_res["by_cwe_source"] = {
            src: score_multilabel_rows(
                [p for p in pdiff_pairs if p[0].get("meta", {}).get("cwe_source") == src],
                "cwe_ids",
                train_vocab=train_cwe_vocab,
            )
            for src in ("cwe_patch", "consensus")
        }
        metrics["patch_diff_only"] = pdiff_res

    if "patch_full" in parsed_by_task:
        pfull_pairs = parsed_by_task["patch_full"]
        pfull_sev = [(g, p) for g, p in pfull_pairs if "severity" in g["target"]]
        pfull_cwe = [(g, p) for g, p in pfull_pairs if "cwe_ids" in g["target"]]
        metrics["patch_full"] = {
            "n": len(pfull_pairs),
            "severity": score_severity_rows(pfull_sev),
            "cwe": score_multilabel_rows(pfull_cwe, "cwe_ids", train_vocab=train_cwe_vocab),
        }
        # Paired Semantic Trap check: diff-only vs. advisory+commit+diff on same vuln_ids
        pdiff_map = {g["vuln_id"]: (g, p) for g, p in parsed_by_task.get("patch_diff_only", [])}
        paired_full = [(g, p) for g, p in pfull_cwe if g["vuln_id"] in pdiff_map]
        paired_diff = [pdiff_map[g["vuln_id"]] for g, _ in paired_full]
        if paired_full:
            metrics["patch_full"]["paired_diff_only_vs_full_cwe"] = {
                "n": len(paired_full),
                "diff_only": score_multilabel_rows(
                    paired_diff, "cwe_ids", train_vocab=train_cwe_vocab
                ),
                "full_context": score_multilabel_rows(
                    paired_full, "cwe_ids", train_vocab=train_cwe_vocab
                ),
            }

    if latencies_ms:
        metrics["latency_ms"] = {
            "n": len(latencies_ms),
            "mean": round(float(np.mean(latencies_ms)), 2),
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
        }
    if output_tokens:
        metrics["output_tokens"] = {
            "mean": round(float(np.mean(output_tokens)), 2),
            "p95": round(float(np.percentile(output_tokens, 95)), 2),
        }

    return metrics, dict(error_samples)


def evaluate_predictions(
    gold_path: Path,
    predictions_path: Path,
    output_path: Path,
    *,
    train_path: Path | None = None,
    errors_path: Path | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    gold_rows = load_jsonl(gold_path)
    pred_rows = load_jsonl(predictions_path)
    train_cwe_vocab, train_atk_vocab = _extract_train_vocabs(train_path)
    metrics, errors = evaluate_rows(
        gold_rows,
        pred_rows,
        train_cwe_vocab=train_cwe_vocab,
        train_atk_vocab=train_atk_vocab,
        n_resamples=n_resamples,
        seed=seed,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    if errors_path is not None:
        errors_path.parent.mkdir(parents=True, exist_ok=True)
        with errors_path.open("w", encoding="utf-8") as f:
            json.dump(errors, f, indent=2, ensure_ascii=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate JSONL triage predictions.")
    parser.add_argument("--gold", type=Path, default=Path("data/processed/test.jsonl"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("reports/eval_results.json"))
    parser.add_argument("--errors-out", type=Path, default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metrics = evaluate_predictions(
        args.gold,
        args.predictions,
        args.output,
        train_path=args.train,
        errors_path=args.errors_out,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
