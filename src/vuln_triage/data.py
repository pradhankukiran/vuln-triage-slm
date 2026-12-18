"""Build the leak-free multi-source dataset anchored to CIRCL/vulnerability-scores.

Downloads the 4 configured Hugging Face parquet datasets into ``data/raw/``,
measures upstream cross-dataset split leakage, re-assigns every row onto the
``CIRCL/vulnerability-scores`` master group-split, enriches patch records,
writes ``data/processed/{train,val,test}.jsonl``, and emits ``reports/data_audit.json``
after running strict post-export zero-leakage assertions.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import duckdb
import yaml
from huggingface_hub import HfApi, hf_hub_download

from vuln_triage.diff_utils import (
    decode_patch_b64,
    extract_commit_subject,
    extract_unified_diff,
)
from vuln_triage.schema import (
    SYSTEM_PROMPT,
    FieldName,
    InputMode,
    SeverityTier,
    cvss_to_severity,
    format_user_prompt,
    serialize_target_json,
)

CWE_RE = re.compile(r"CWE-\d+")
ATTACK_RE = re.compile(r"^T\d{4}")

# Kept identical to exploitintel/cve-cwe-consensus/evaluate.py for comparability.
EASY_KW: tuple[str, ...] = (
    "sql injection",
    "cross-site scripting",
    "cross site scripting",
    "xss",
    "buffer overflow",
    "use after free",
    "use-after-free",
    "path traversal",
    "command injection",
    "out-of-bounds",
    "out of bounds",
    "race condition",
    "deserialization",
    "ssrf",
    "server-side request forgery",
    "csrf",
    "cross-site request forgery",
    "open redirect",
    "integer overflow",
)

_SOURCE_PRIORITY = {
    "cvelistv5": 0,
    "github": 1,
    "csaf_redhat": 2,
    "csaf_cisa": 3,
    "csaf_cisco": 4,
    "pysec": 5,
}

_CVSS_VERSION_LABELS = {
    "cvss_v4_0": "4.0",
    "cvss_v3_1": "3.1",
    "cvss_v3_0": "3.0",
    "cvss_v2_0": "2.0",
}


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())


def is_easy_cwe(description: str) -> bool:
    low = description.lower()
    return any(k in low for k in EASY_KW)


def is_vuldb_boilerplate(norm_desc: str) -> bool:
    return norm_desc.startswith("a vulnerability was found in ")


def parse_cwes(values: list[str] | str | None) -> list[str]:
    if values is None:
        return []
    raw = " ".join(values) if isinstance(values, list) else str(values)
    found = {m.upper() for m in CWE_RE.findall(raw.upper())}
    return sorted(found, key=lambda x: int(x.split("-", 1)[1]))


def to_parent_attack_ids(values: list[str] | None) -> list[str]:
    if not values:
        return []
    parents: set[str] = set()
    for raw in values:
        match = ATTACK_RE.match(raw.strip().upper())
        if match:
            parents.add(match.group(0))
    return sorted(parents)


def pick_cvss(
    row: dict[str, Any],
    priority_order: list[str],
) -> tuple[float | None, str | None, SeverityTier | None]:
    for col in priority_order:
        val = row.get(col)
        if val is not None:
            score = float(val)
            return score, _CVSS_VERSION_LABELS.get(col, col), cvss_to_severity(score)
    return None, None, None


def _scores_rank(rec: dict[str, Any]) -> tuple[int, int, str]:
    src_rank = _SOURCE_PRIORITY.get(rec["source"], 99)
    modern_rank = 0 if rec["cvss_version"] in ("4.0", "3.1") else (1 if rec["cvss_version"] else 2)
    return (src_rank, modern_rank, rec["id"])


def download_sources(
    cfg: dict[str, Any],
    raw_dir: Path,
    *,
    skip_download: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Download parquet files into ``data/raw/`` and return local paths + repo SHAs."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    paths: dict[str, dict[str, Any]] = {}
    revisions: dict[str, str] = {}

    for key, spec in cfg["sources"].items():
        repo_id = spec["repo_id"]
        target_dir = raw_dir / key
        target_dir.mkdir(parents=True, exist_ok=True)
        if not skip_download:
            info = api.dataset_info(repo_id)
            revisions[repo_id] = info.sha or "unknown"
        else:
            revisions[repo_id] = "cached-local"

        entry: dict[str, Any] = {}
        for field_name, val in spec.items():
            if field_name == "repo_id":
                continue
            if isinstance(val, list):
                resolved = []
                for rel in val:
                    local = target_dir / rel
                    if not skip_download or not local.exists():
                        hf_hub_download(
                            repo_id=repo_id,
                            filename=rel,
                            repo_type="dataset",
                            local_dir=str(target_dir),
                        )
                    resolved.append(str(local))
                entry[field_name] = resolved
            else:
                local = target_dir / val
                if not skip_download or not local.exists():
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=val,
                        repo_type="dataset",
                        local_dir=str(target_dir),
                    )
                entry[field_name] = str(local)
        paths[key] = entry

    return paths, revisions


def _make_example(
    *,
    example_id: str,
    vuln_id: str,
    split: str,
    task: str,
    fields: list[FieldName],
    input_mode: InputMode,
    source: str,
    payload: dict[str, Any],
    description: str | None = None,
    patch_diff: str | None = None,
    commit_message: str | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user_content = format_user_prompt(
        fields,
        description=description,
        patch_diff=patch_diff,
        commit_message=commit_message,
        mode=input_mode,
    )
    assistant_content = serialize_target_json(fields, payload)
    return {
        "example_id": example_id,
        "vuln_id": vuln_id,
        "split": split,
        "task": task,
        "fields": list(fields),
        "input_mode": input_mode,
        "source": source,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "target": payload,
        "meta": meta or {},
    }


def _stratified_sample_cwe_groups(
    groups: list[dict[str, Any]],
    target: int,
    rng: random.Random,
    *,
    favor_hard: bool,
) -> list[dict[str, Any]]:
    """Sample CWE groups stratified by primary CWE, optionally prioritizing hard rows."""
    if len(groups) <= target:
        return list(groups)

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in groups:
        buckets[g["primary_cwe"]].append(g)

    for items in buckets.values():
        rng.shuffle(items)
        if favor_hard:
            items.sort(key=lambda x: 0 if x["difficulty"] == "hard" else 1)

    selected: list[dict[str, Any]] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < target:
        added = False
        for k in keys:
            bucket = buckets[k]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= target:
                    break
        if not added:
            break
        idx += 1

    rng.shuffle(selected)
    return selected


def _percentiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    return {
        "min": s[0],
        "p50": s[n // 2],
        "p75": s[int(n * 0.75)],
        "p90": s[int(n * 0.90)],
        "p95": s[int(n * 0.95)],
        "max": s[-1],
    }


def verify_zero_leakage(
    splits: dict[str, list[dict[str, Any]]],
    id_to_aliases: dict[str, list[str]],
    *,
    assert_id: bool = True,
    assert_alias: bool = True,
    assert_norm_desc: bool = True,
) -> dict[str, Any]:
    """Check exported splits for shared IDs, aliases, id<->alias links, and norm_descs."""
    id_splits: dict[str, set[str]] = defaultdict(set)
    alias_splits: dict[str, set[str]] = defaultdict(set)
    entity_splits: dict[str, set[str]] = defaultdict(set)
    desc_splits: dict[str, set[str]] = defaultdict(set)

    for split_name, rows in splits.items():
        for row in rows:
            vid = row["vuln_id"]
            id_splits[vid].add(split_name)
            entity_splits[vid].add(split_name)
            for al in id_to_aliases.get(vid, ()):
                if al:
                    alias_splits[al].add(split_name)
                    entity_splits[al].add(split_name)
            norm_d = row["meta"].get("norm_desc")
            if norm_d:
                desc_splits[norm_d].add(split_name)

    id_leaks = [k for k, v in id_splits.items() if len(v) > 1]
    alias_leaks = [k for k, v in alias_splits.items() if len(v) > 1]
    entity_leaks = [k for k, v in entity_splits.items() if len(v) > 1]
    desc_leaks = [k for k, v in desc_splits.items() if len(v) > 1]

    report = {
        "shared_vuln_ids_across_splits": len(id_leaks),
        "shared_aliases_across_splits": len(alias_leaks),
        "shared_id_or_alias_entities_across_splits": len(entity_leaks),
        "shared_norm_descs_across_splits": len(desc_leaks),
        "sample_id_leaks": id_leaks[:5],
        "sample_alias_leaks": alias_leaks[:5],
        "sample_entity_leaks": entity_leaks[:5],
        "sample_desc_leaks": desc_leaks[:5],
    }

    if assert_id and id_leaks:
        raise AssertionError(f"Cross-split vuln_id leakage detected: {len(id_leaks)}")
    if assert_alias and (alias_leaks or entity_leaks):
        raise AssertionError(
            f"Cross-split alias/entity leakage detected: "
            f"aliases={len(alias_leaks)}, entities={len(entity_leaks)}"
        )
    if assert_norm_desc and desc_leaks:
        raise AssertionError(f"Cross-split norm_desc leakage detected: {len(desc_leaks)}")

    return report


def _select_best_patch(
    patches: list[dict[str, Any]],
    *,
    max_chars: int,
    max_files: int,
    strip_mailbox_headers: bool,
) -> tuple[str, str]:
    """Return ``(cleaned_diff, commit_subject)`` from the first usable non-empty patch."""
    for p in patches:
        b64 = p.get("patch_text_b64") or ""
        decoded = decode_patch_b64(b64)
        cleaned = extract_unified_diff(
            decoded,
            max_chars=max_chars,
            max_files=max_files,
            strip_mailbox_headers=strip_mailbox_headers,
        )
        if cleaned:
            subject = extract_commit_subject(p.get("commit_message") or "")
            return cleaned, subject
    return "", ""


def build_dataset(config_path: Path, *, skip_download: bool = False) -> dict[str, Any]:
    cfg = load_config(config_path)
    rng = random.Random(int(cfg["seed"]))
    raw_dir = Path(cfg["output"]["raw_dir"])
    out_dir = Path(cfg["output"]["processed_dir"])
    audit_path = Path(cfg["output"]["audit_report"])
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    priority_order: list[str] = cfg["cvss"]["priority_order"]
    paths, revisions = download_sources(cfg, raw_dir, skip_download=skip_download)

    con = duckdb.connect()

    # 1. Load CIRCL/vulnerability-scores (master leakage-free split)
    scores_splits_files = [
        ("train", paths["scores"]["train_files"]),
        ("val", [paths["scores"]["val_file"]]),
        ("test", [paths["scores"]["test_file"]]),
    ]

    id_to_score: dict[str, dict[str, Any]] = {}
    id_to_aliases: dict[str, list[str]] = {}
    desc_to_canonical: dict[str, dict[str, Any]] = {}
    scores_upstream_counts: dict[str, int] = {}
    alias_split_check: dict[str, set[str]] = defaultdict(set)
    non_csaf_alias_split_check: dict[str, set[str]] = defaultdict(set)
    id_split_check: dict[str, set[str]] = defaultdict(set)
    desc_split_check: dict[str, set[str]] = defaultdict(set)
    excluded_csaf_rows = 0

    for split_name, files in scores_splits_files:
        rows = con.execute(
            """
            SELECT id, title, description, cvss_v4_0, cvss_v3_1, cvss_v3_0, cvss_v2_0,
                   source, aliases
            FROM read_parquet(?)
            """,
            [files],
        ).fetchall()
        scores_upstream_counts[split_name] = len(rows)

        for vid, title, desc, v4, v31, v30, v2, source, aliases in rows:
            src_str = source or "unknown"
            alias_list = [a for a in (aliases or []) if a]
            for al in alias_list:
                alias_split_check[al].add(split_name)

            # Multi-CVE CSAF errata bundles (Red Hat / CISA / Cisco) reference CVEs across
            # splits (causing 18K+ cross-split alias leaks). Exclude them so every record
            # in train/val/test belongs cleanly to a single leak-free vulnerability group.
            if src_str.startswith("csaf_"):
                excluded_csaf_rows += 1
                continue

            desc_str = (desc or "").strip()
            norm_d = normalize_text(desc_str)
            score, cvss_ver, sev = pick_cvss(
                {"cvss_v4_0": v4, "cvss_v3_1": v31, "cvss_v3_0": v30, "cvss_v2_0": v2},
                priority_order,
            )
            rec = {
                "id": vid,
                "split": split_name,
                "title": (title or "").strip(),
                "description": desc_str,
                "norm_desc": norm_d,
                "source": src_str,
                "cvss_score": score,
                "cvss_version": cvss_ver,
                "severity": sev,
                "aliases": alias_list,
            }
            id_split_check[vid].add(split_name)
            id_to_aliases[vid] = alias_list
            for al in alias_list:
                non_csaf_alias_split_check[al].add(split_name)
            if norm_d:
                desc_split_check[norm_d].add(split_name)

            prev_id = id_to_score.get(vid)
            if prev_id is None or _scores_rank(rec) < _scores_rank(prev_id):
                id_to_score[vid] = rec

            if norm_d:
                prev_d = desc_to_canonical.get(norm_d)
                if prev_d is None or _scores_rank(rec) < _scores_rank(prev_d):
                    desc_to_canonical[norm_d] = rec

    scores_internal_audit = {
        "upstream_counts": scores_upstream_counts,
        "excluded_multi_cve_csaf_rows": excluded_csaf_rows,
        "shared_ids_across_splits_non_csaf": sum(
            1 for v in id_split_check.values() if len(v) > 1
        ),
        "shared_aliases_across_splits_all_sources": sum(
            1 for v in alias_split_check.values() if len(v) > 1
        ),
        "shared_aliases_across_splits_non_csaf": sum(
            1 for v in non_csaf_alias_split_check.values() if len(v) > 1
        ),
        "shared_norm_descs_across_splits_non_csaf": sum(
            1 for v in desc_split_check.values() if len(v) > 1
        ),
    }

    # 2. Load exploitintel/cve-cwe-consensus -> re-anchor on master split
    cwe_leak_matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    cwe_dedup_seen: dict[str, set[tuple[str, tuple[str, ...]]]] = defaultdict(set)
    cwe_by_split_desc: dict[str, dict[str, list[tuple[str, ...]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cwe_meta_by_desc: dict[str, dict[str, Any]] = {}
    cwe_dropped_unmatched = 0
    cwe_dropped_exact_dups = 0
    cwe_dropped_empty_labels = 0
    cwe_upstream_counts: dict[str, int] = {}

    for up_split, key in (("train", "train_file"), ("val", "val_file"), ("test", "test_file")):
        rows = con.execute(
            "SELECT messages[2].content, messages[3].content FROM read_parquet(?)",
            [paths["cwe_consensus"][key]],
        ).fetchall()
        cwe_upstream_counts[up_split] = len(rows)
        for desc_raw, label_raw in rows:
            desc_str = (desc_raw or "").strip()
            norm_d = normalize_text(desc_str)
            cwes = parse_cwes(label_raw)
            if not cwes:
                cwe_dropped_empty_labels += 1
                continue
            anchor = desc_to_canonical.get(norm_d)
            if anchor is None:
                cwe_leak_matrix[up_split]["MISSING"] += 1
                cwe_dropped_unmatched += 1
                continue
            m_split = anchor["split"]
            cwe_leak_matrix[up_split][m_split] += 1

            cwe_tuple = tuple(cwes)
            dedup_key = (norm_d, cwe_tuple)
            if dedup_key in cwe_dedup_seen[m_split]:
                cwe_dropped_exact_dups += 1
                continue
            cwe_dedup_seen[m_split].add(dedup_key)
            cwe_by_split_desc[m_split][norm_d].append(cwe_tuple)
            cwe_meta_by_desc[norm_d] = {
                "vuln_id": anchor["id"],
                "description": desc_str,
                "source": anchor["source"],
                "severity": anchor["severity"],
                "cvss_score": anchor["cvss_score"],
                "cvss_version": anchor["cvss_version"],
                "difficulty": "easy" if is_easy_cwe(desc_str) else "hard",
                "is_vuldb_boilerplate": is_vuldb_boilerplate(norm_d),
            }

    unambiguous_cwe_by_split_desc: dict[str, dict[str, list[str]]] = defaultdict(dict)
    cwe_conflict_audit: dict[str, dict[str, Any]] = {}
    for m_split in ("train", "val", "test"):
        total_rows = 0
        conflict_groups = 0
        conflict_rows = 0
        for norm_d, label_sets in cwe_by_split_desc[m_split].items():
            total_rows += len(label_sets)
            if len(label_sets) > 1:
                conflict_groups += 1
                conflict_rows += len(label_sets)
            else:
                unambiguous_cwe_by_split_desc[m_split][norm_d] = list(label_sets[0])
        max_correct = total_rows - conflict_rows + conflict_groups
        cwe_conflict_audit[m_split] = {
            "deduped_rows": total_rows,
            "unique_norm_descs": len(cwe_by_split_desc[m_split]),
            "conflict_groups": conflict_groups,
            "conflict_rows": conflict_rows,
            "theoretical_em_ceiling": round(max_correct / total_rows, 4) if total_rows else 1.0,
        }

    # 3. Load CIRCL/vulnerability-attack-techniques -> re-anchor on master split
    atk_leak_matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    atk_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    atk_parent_vocab_by_split: dict[str, set[str]] = defaultdict(set)
    atk_upstream_counts: dict[str, int] = {}

    for up_split, key in (("train", "train_file"), ("test", "test_file")):
        rows = con.execute(
            """
            SELECT id, description, techniques, cvss_vector
            FROM read_parquet(?)
            """,
            [paths["attack_techniques"][key]],
        ).fetchall()
        atk_upstream_counts[up_split] = len(rows)
        for vid, desc_raw, raw_techs, cvss_vec in rows:
            anchor = id_to_score.get(vid)
            if anchor is None:
                atk_leak_matrix[up_split]["MISSING"] += 1
                continue
            m_split = anchor["split"]
            atk_leak_matrix[up_split][m_split] += 1
            parents = to_parent_attack_ids(raw_techs)
            if not parents:
                continue
            atk_parent_vocab_by_split[m_split].update(parents)
            desc_str = (desc_raw or anchor["description"]).strip()
            norm_d = normalize_text(desc_str)
            consensus_cwes = unambiguous_cwe_by_split_desc[m_split].get(norm_d)
            atk_by_split[m_split].append(
                {
                    "vuln_id": vid,
                    "split": m_split,
                    "description": desc_str,
                    "norm_desc": norm_d,
                    "source": anchor["source"],
                    "severity": anchor["severity"],
                    "cvss_score": anchor["cvss_score"],
                    "cvss_version": anchor["cvss_version"],
                    "cvss_vector": cvss_vec or "",
                    "attack_techniques": parents,
                    "raw_techniques": list(raw_techs or []),
                    "cwe_ids": consensus_cwes,
                }
            )

    # 4. Load CIRCL/vulnerability-cwe-patch -> re-anchor & enrich
    diff_cfg = cfg["diff"]
    patch_leak_matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    patch_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    patch_diff_lengths: list[int] = []
    patch_upstream_counts: dict[str, int] = {}

    for up_split, key in (("train", "train_file"), ("test", "test_file")):
        rows = con.execute(
            """
            SELECT id, description, patches, cwe
            FROM read_parquet(?)
            """,
            [paths["cwe_patch"][key]],
        ).fetchall()
        patch_upstream_counts[up_split] = len(rows)
        for vid, desc_raw, patches, raw_cwes in rows:
            anchor = id_to_score.get(vid)
            if anchor is None:
                patch_leak_matrix[up_split]["MISSING"] += 1
                continue
            m_split = anchor["split"]
            patch_leak_matrix[up_split][m_split] += 1
            cleaned_diff, commit_subject = _select_best_patch(
                patches or [],
                max_chars=int(diff_cfg["max_chars"]),
                max_files=int(diff_cfg["max_files"]),
                strip_mailbox_headers=bool(diff_cfg["strip_mailbox_headers"]),
            )
            if not cleaned_diff:
                continue
            patch_diff_lengths.append(len(cleaned_diff))

            desc_str = (desc_raw or anchor["description"]).strip()
            norm_d = normalize_text(desc_str)
            explicit_cwes = parse_cwes(raw_cwes)
            if explicit_cwes:
                cwes = explicit_cwes
                cwe_source = "cwe_patch"
            elif norm_d in unambiguous_cwe_by_split_desc[m_split]:
                cwes = unambiguous_cwe_by_split_desc[m_split][norm_d]
                cwe_source = "consensus"
            else:
                cwes = []
                cwe_source = None

            patch_by_split[m_split].append(
                {
                    "vuln_id": vid,
                    "split": m_split,
                    "description": desc_str,
                    "norm_desc": norm_d,
                    "source": anchor["source"],
                    "severity": anchor["severity"],
                    "cvss_score": anchor["cvss_score"],
                    "cvss_version": anchor["cvss_version"],
                    "cwe_ids": cwes,
                    "cwe_source": cwe_source,
                    "cwe_difficulty": "easy" if is_easy_cwe(desc_str) else "hard",
                    "patch_diff": cleaned_diff,
                    "commit_message": commit_subject,
                }
            )

    # 5. Canonical severity pools (deduped by norm_desc per split)
    sev_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in desc_to_canonical.values():
        if rec["severity"] is not None and rec["norm_desc"]:
            sev_by_split[rec["split"]].append(rec)

    # 6. Sample & serialize train / val / test JSONL examples
    sampling = cfg["sampling"]
    exported: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # --- TRAIN ---
    train_used_sev_ids: set[str] = set()

    atk_upsample = int(sampling["train"]["attack_upsample"])
    for row in atk_by_split["train"]:
        base_meta = {
            "norm_desc": row["norm_desc"],
            "cvss_version": row["cvss_version"],
            "cvss_score": row["cvss_score"],
            "raw_techniques": row["raw_techniques"],
            "is_vuldb_boilerplate": is_vuldb_boilerplate(row["norm_desc"]),
        }
        has_all = bool(row["severity"] and row["cwe_ids"])
        if has_all and atk_upsample >= 2:
            exported["train"].append(
                _make_example(
                    example_id=f"tr-jall-{row['vuln_id']}",
                    vuln_id=row["vuln_id"],
                    split="train",
                    task="joint_all",
                    fields=["severity", "cwe", "attack"],
                    input_mode="advisory",
                    source=row["source"],
                    payload={
                        "severity": row["severity"],
                        "cwe_ids": row["cwe_ids"],
                        "attack_techniques": row["attack_techniques"],
                    },
                    description=row["description"],
                    meta={**base_meta, "cwe_source": "consensus"},
                )
            )
            train_used_sev_ids.add(row["vuln_id"])
            for k in range(atk_upsample - 1):
                exported["train"].append(
                    _make_example(
                        example_id=f"tr-atk-{row['vuln_id']}-{k}",
                        vuln_id=row["vuln_id"],
                        split="train",
                        task="attack",
                        fields=["attack"],
                        input_mode="advisory",
                        source=row["source"],
                        payload={"attack_techniques": row["attack_techniques"]},
                        description=row["description"],
                        meta=base_meta,
                    )
                )
        else:
            for k in range(atk_upsample):
                exported["train"].append(
                    _make_example(
                        example_id=f"tr-atk-{row['vuln_id']}-{k}",
                        vuln_id=row["vuln_id"],
                        split="train",
                        task="attack",
                        fields=["attack"],
                        input_mode="advisory",
                        source=row["source"],
                        payload={"attack_techniques": row["attack_techniques"]},
                        description=row["description"],
                        meta=base_meta,
                    )
                )

    train_cwe_groups: list[dict[str, Any]] = []
    for norm_d, label_sets in cwe_by_split_desc["train"].items():
        if len(label_sets) != 1:
            continue  # skip ambiguous conflicting duplicates in train
        info = cwe_meta_by_desc[norm_d]
        cwes = list(label_sets[0])
        train_cwe_groups.append(
            {
                **info,
                "norm_desc": norm_d,
                "cwe_ids": cwes,
                "primary_cwe": cwes[0],
            }
        )

    cwe_train_sel = _stratified_sample_cwe_groups(
        train_cwe_groups,
        int(sampling["train"]["cwe_target"]),
        rng,
        favor_hard=True,
    )
    joint_budget = 2000
    joint_added = 0
    for row in cwe_train_sel:
        base_meta = {
            "norm_desc": row["norm_desc"],
            "cvss_version": row["cvss_version"],
            "cvss_score": row["cvss_score"],
            "cwe_difficulty": row["difficulty"],
            "cwe_source": "consensus",
            "is_vuldb_boilerplate": row["is_vuldb_boilerplate"],
            "has_conflict_dup": False,
        }
        if joint_added < joint_budget and row["severity"] is not None:
            exported["train"].append(
                _make_example(
                    example_id=f"tr-jcwe-{row['vuln_id']}",
                    vuln_id=row["vuln_id"],
                    split="train",
                    task="joint_sev_cwe",
                    fields=["severity", "cwe"],
                    input_mode="advisory",
                    source=row["source"],
                    payload={"severity": row["severity"], "cwe_ids": row["cwe_ids"]},
                    description=row["description"],
                    meta=base_meta,
                )
            )
            train_used_sev_ids.add(row["vuln_id"])
            joint_added += 1
        else:
            exported["train"].append(
                _make_example(
                    example_id=f"tr-cwe-{row['vuln_id']}",
                    vuln_id=row["vuln_id"],
                    split="train",
                    task="cwe",
                    fields=["cwe"],
                    input_mode="advisory",
                    source=row["source"],
                    payload={"cwe_ids": row["cwe_ids"]},
                    description=row["description"],
                    meta=base_meta,
                )
            )

    sev_per_tier = int(sampling["train"]["severity_per_tier"])
    prefer_modern = bool(cfg["cvss"]["prefer_modern_in_train"])
    tier_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in sev_by_split["train"]:
        if rec["id"] in train_used_sev_ids:
            continue
        tier_buckets[rec["severity"]].append(rec)

    for tier in ("Low", "Medium", "High", "Critical"):
        bucket = tier_buckets[tier]
        rng.shuffle(bucket)
        if prefer_modern:
            bucket.sort(key=lambda r: 0 if r["cvss_version"] in ("4.0", "3.1") else 1)
        for rec in bucket[:sev_per_tier]:
            exported["train"].append(
                _make_example(
                    example_id=f"tr-sev-{rec['id']}",
                    vuln_id=rec["id"],
                    split="train",
                    task="severity",
                    fields=["severity"],
                    input_mode="advisory",
                    source=rec["source"],
                    payload={"severity": rec["severity"]},
                    description=rec["description"],
                    meta={
                        "norm_desc": rec["norm_desc"],
                        "cvss_version": rec["cvss_version"],
                        "cvss_score": rec["cvss_score"],
                        "is_vuldb_boilerplate": is_vuldb_boilerplate(rec["norm_desc"]),
                    },
                )
            )

    if bool(sampling["train"]["include_all_patch_train"]):
        for row in patch_by_split["train"]:
            base_meta = {
                "norm_desc": row["norm_desc"],
                "cvss_version": row["cvss_version"],
                "cvss_score": row["cvss_score"],
                "cwe_difficulty": row["cwe_difficulty"],
                "cwe_source": row["cwe_source"],
                "diff_chars": len(row["patch_diff"]),
            }
            if row["cwe_ids"]:
                exported["train"].append(
                    _make_example(
                        example_id=f"tr-pdiff-{row['vuln_id']}",
                        vuln_id=row["vuln_id"],
                        split="train",
                        task="patch_diff_only",
                        fields=["cwe"],
                        input_mode="diff_only",
                        source=row["source"],
                        payload={"cwe_ids": row["cwe_ids"]},
                        patch_diff=row["patch_diff"],
                        meta=base_meta,
                    )
                )
            fields_full: list[FieldName] = []
            payload_full: dict[str, Any] = {}
            if row["severity"] is not None:
                fields_full.append("severity")
                payload_full["severity"] = row["severity"]
            if row["cwe_ids"]:
                fields_full.append("cwe")
                payload_full["cwe_ids"] = row["cwe_ids"]
            if fields_full:
                exported["train"].append(
                    _make_example(
                        example_id=f"tr-pfull-{row['vuln_id']}",
                        vuln_id=row["vuln_id"],
                        split="train",
                        task="patch_full",
                        fields=fields_full,
                        input_mode="advisory_and_patch",
                        source=row["source"],
                        payload=payload_full,
                        description=row["description"],
                        patch_diff=row["patch_diff"],
                        commit_message=row["commit_message"],
                        meta=base_meta,
                    )
                )

    rng.shuffle(exported["train"])

    # --- VAL & TEST ---
    for split_name in ("val", "test"):
        sp_cfg = sampling[split_name]
        prefix = "va" if split_name == "val" else "te"

        sev_pool = list(sev_by_split[split_name])
        rng.shuffle(sev_pool)
        for rec in sev_pool[: int(sp_cfg["severity_natural"])]:
            exported[split_name].append(
                _make_example(
                    example_id=f"{prefix}-sev-{rec['id']}",
                    vuln_id=rec["id"],
                    split=split_name,
                    task="severity",
                    fields=["severity"],
                    input_mode="advisory",
                    source=rec["source"],
                    payload={"severity": rec["severity"]},
                    description=rec["description"],
                    meta={
                        "norm_desc": rec["norm_desc"],
                        "cvss_version": rec["cvss_version"],
                        "cvss_score": rec["cvss_score"],
                        "is_vuldb_boilerplate": is_vuldb_boilerplate(rec["norm_desc"]),
                    },
                )
            )

        cwe_groups: list[dict[str, Any]] = []
        for norm_d, label_sets in cwe_by_split_desc[split_name].items():
            info = cwe_meta_by_desc[norm_d]
            cwe_groups.append(
                {
                    **info,
                    "norm_desc": norm_d,
                    "label_sets": [list(ls) for ls in label_sets],
                    "primary_cwe": label_sets[0][0],
                }
            )
        cwe_sel = _stratified_sample_cwe_groups(
            cwe_groups,
            int(sp_cfg["cwe_stratified"]),
            rng,
            favor_hard=False,
        )
        joint_eval_added = 0
        for g in cwe_sel:
            has_conflict = len(g["label_sets"]) > 1
            for j, cwes in enumerate(g["label_sets"]):
                base_meta = {
                    "norm_desc": g["norm_desc"],
                    "cvss_version": g["cvss_version"],
                    "cvss_score": g["cvss_score"],
                    "cwe_difficulty": g["difficulty"],
                    "cwe_source": "consensus",
                    "is_vuldb_boilerplate": g["is_vuldb_boilerplate"],
                    "has_conflict_dup": has_conflict,
                }
                suffix = f"-{j}" if has_conflict else ""
                exported[split_name].append(
                    _make_example(
                        example_id=f"{prefix}-cwe-{g['vuln_id']}{suffix}",
                        vuln_id=g["vuln_id"],
                        split=split_name,
                        task="cwe",
                        fields=["cwe"],
                        input_mode="advisory",
                        source=g["source"],
                        payload={"cwe_ids": cwes},
                        description=g["description"],
                        meta=base_meta,
                    )
                )
            if not has_conflict and g["severity"] is not None and joint_eval_added < 300:
                exported[split_name].append(
                    _make_example(
                        example_id=f"{prefix}-jcwe-{g['vuln_id']}",
                        vuln_id=g["vuln_id"],
                        split=split_name,
                        task="joint_sev_cwe",
                        fields=["severity", "cwe"],
                        input_mode="advisory",
                        source=g["source"],
                        payload={"severity": g["severity"], "cwe_ids": g["label_sets"][0]},
                        description=g["description"],
                        meta={
                            "norm_desc": g["norm_desc"],
                            "cvss_version": g["cvss_version"],
                            "cvss_score": g["cvss_score"],
                            "cwe_difficulty": g["difficulty"],
                            "cwe_source": "consensus",
                            "is_vuldb_boilerplate": g["is_vuldb_boilerplate"],
                            "has_conflict_dup": False,
                        },
                    )
                )
                joint_eval_added += 1

        if bool(sp_cfg["include_all_attack"]):
            for row in atk_by_split[split_name]:
                exported[split_name].append(
                    _make_example(
                        example_id=f"{prefix}-atk-{row['vuln_id']}",
                        vuln_id=row["vuln_id"],
                        split=split_name,
                        task="attack",
                        fields=["attack"],
                        input_mode="advisory",
                        source=row["source"],
                        payload={"attack_techniques": row["attack_techniques"]},
                        description=row["description"],
                        meta={
                            "norm_desc": row["norm_desc"],
                            "cvss_version": row["cvss_version"],
                            "cvss_score": row["cvss_score"],
                            "raw_techniques": row["raw_techniques"],
                            "is_vuldb_boilerplate": is_vuldb_boilerplate(row["norm_desc"]),
                        },
                    )
                )

        if bool(sp_cfg["include_all_patch"]):
            for row in patch_by_split[split_name]:
                base_meta = {
                    "norm_desc": row["norm_desc"],
                    "cvss_version": row["cvss_version"],
                    "cvss_score": row["cvss_score"],
                    "cwe_difficulty": row["cwe_difficulty"],
                    "cwe_source": row["cwe_source"],
                    "diff_chars": len(row["patch_diff"]),
                }
                if row["cwe_ids"]:
                    exported[split_name].append(
                        _make_example(
                            example_id=f"{prefix}-pdiff-{row['vuln_id']}",
                            vuln_id=row["vuln_id"],
                            split=split_name,
                            task="patch_diff_only",
                            fields=["cwe"],
                            input_mode="diff_only",
                            source=row["source"],
                            payload={"cwe_ids": row["cwe_ids"]},
                            patch_diff=row["patch_diff"],
                            meta=base_meta,
                        )
                    )
                fields_full_ev: list[FieldName] = []
                payload_full_ev: dict[str, Any] = {}
                if row["severity"] is not None:
                    fields_full_ev.append("severity")
                    payload_full_ev["severity"] = row["severity"]
                if row["cwe_ids"]:
                    fields_full_ev.append("cwe")
                    payload_full_ev["cwe_ids"] = row["cwe_ids"]
                if fields_full_ev:
                    exported[split_name].append(
                        _make_example(
                            example_id=f"{prefix}-pfull-{row['vuln_id']}",
                            vuln_id=row["vuln_id"],
                            split=split_name,
                            task="patch_full",
                            fields=fields_full_ev,
                            input_mode="advisory_and_patch",
                            source=row["source"],
                            payload=payload_full_ev,
                            description=row["description"],
                            patch_diff=row["patch_diff"],
                            commit_message=row["commit_message"],
                            meta=base_meta,
                        )
                    )

        exported[split_name].sort(key=lambda r: (r["task"], r["vuln_id"], r["example_id"]))

    # 7. Verify zero leakage BEFORE writing final audit
    policy = cfg["split_policy"]
    leakage_check = verify_zero_leakage(
        exported,
        id_to_aliases,
        assert_id=bool(policy["assert_zero_id_leakage"]),
        assert_alias=bool(policy["assert_zero_alias_leakage"]),
        assert_norm_desc=bool(policy["assert_zero_norm_desc_leakage"]),
    )

    # 8. Write JSONL splits & rich audit report
    for split_name, rows in exported.items():
        path = out_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
        task_counts = Counter(r["task"] for r in rows)
        sev_counts = Counter(r["target"]["severity"] for r in rows if "severity" in r["target"])
        cvss_ver_counts = Counter(
            r["meta"].get("cvss_version") for r in rows if r["meta"].get("cvss_version")
        )
        cwe_diff_counts = Counter(
            r["meta"].get("cwe_difficulty")
            for r in rows
            if r["task"] in ("cwe", "joint_sev_cwe")
        )
        patch_cwe_src = Counter(
            r["meta"].get("cwe_source") for r in rows if r["task"] == "patch_diff_only"
        )
        vuldb_cwe = sum(
            1 for r in rows if r["task"] == "cwe" and r["meta"].get("is_vuldb_boilerplate")
        )
        return {
            "total_examples": len(rows),
            "by_task": dict(sorted(task_counts.items())),
            "severity_distribution": dict(sorted(sev_counts.items())),
            "cvss_versions": dict(sorted(cvss_ver_counts.items())),
            "cwe_difficulty": dict(sorted(cwe_diff_counts.items())),
            "cwe_vuldb_boilerplate": vuldb_cwe,
            "patch_diff_only_cwe_source": dict(sorted(patch_cwe_src.items())),
        }

    test_unseen_atk = sorted(
        atk_parent_vocab_by_split["test"] - atk_parent_vocab_by_split["train"]
    )
    audit = {
        "seed": cfg["seed"],
        "dataset_revisions": revisions,
        "scores_internal_audit": scores_internal_audit,
        "upstream_counts": {
            "scores": scores_upstream_counts,
            "cwe_consensus": cwe_upstream_counts,
            "attack_techniques": atk_upstream_counts,
            "cwe_patch": patch_upstream_counts,
        },
        "upstream_cross_split_leakage_before_fix": {
            "cwe_consensus": {k: dict(v) for k, v in sorted(cwe_leak_matrix.items())},
            "attack_techniques": {k: dict(v) for k, v in sorted(atk_leak_matrix.items())},
            "cwe_patch": {k: dict(v) for k, v in sorted(patch_leak_matrix.items())},
        },
        "cwe_cleaning": {
            "dropped_empty_labels": cwe_dropped_empty_labels,
            "dropped_unmatched_to_scores": cwe_dropped_unmatched,
            "dropped_exact_duplicates": cwe_dropped_exact_dups,
            "conflict_audit_by_master_split": cwe_conflict_audit,
        },
        "attack_vocab": {
            "train_unique_parents": len(atk_parent_vocab_by_split["train"]),
            "val_unique_parents": len(atk_parent_vocab_by_split["val"]),
            "test_unique_parents": len(atk_parent_vocab_by_split["test"]),
            "test_parents_unseen_in_train": test_unseen_atk,
        },
        "patch_diff_cleaned_chars": _percentiles(patch_diff_lengths),
        "post_export_leakage_check": leakage_check,
        "exported_splits": {s: _summarize_split(rows) for s, rows in exported.items()},
    }

    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free vuln-triage dataset.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Reuse parquet files already downloaded under data/raw/.",
    )
    args = parser.parse_args()
    audit = build_dataset(args.config, skip_download=args.skip_download)
    print(json.dumps(audit["exported_splits"], indent=2))
    print("Post-export leakage check:", audit["post_export_leakage_check"])
    print(f"Wrote audit report to {load_config(args.config)['output']['audit_report']}")


if __name__ == "__main__":
    main()
