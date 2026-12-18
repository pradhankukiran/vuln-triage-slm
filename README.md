<div align="center">

# vuln-triage-slm

**Leak-free multi-source QLoRA fine-tune of `thinkingmachines/Inkling-2-Mini` for structured security advisory and patch-diff triage.**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Base Model](https://img.shields.io/badge/Model-Inkling--2--Mini%20(26.4B--A3B)-111827?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
[![Quantized Base](https://img.shields.io/badge/QLoRA-Unsloth%20BNB%204--bit-059669)](https://huggingface.co/unsloth/Inkling-2-Mini-unsloth-bnb-4bit)
[![Transformers](https://img.shields.io/badge/Transformers-%3E%3D5.24-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![Compute](https://img.shields.io/badge/GPU-Modal%20L40S%20(48%20GB)-7C3AED)](https://modal.com/)
[![Data Audit](https://img.shields.io/badge/Leakage%20Audit-0%20Cross--Split%20Overlaps-16A34A)](reports/data_audit.json)
[![Pydantic](https://img.shields.io/badge/Schema-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![DuckDB](https://img.shields.io/badge/Data%20Engine-DuckDB-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Tests](https://img.shields.io/badge/Tests-11%20Passed%20(pytest)-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![Modal Spend](https://img.shields.io/badge/Total%20GPU%20Spend-%2410.47-16A34A)](reports/train_summary_main.json)
[![Ruff](https://img.shields.io/badge/Lint-Ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Model License](https://img.shields.io/badge/Model%20License-Apache--2.0-blue)](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

</div>

---

## Overview

`vuln-triage-slm` fine-tunes **[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (a looped sparse-MoE multimodal transformer, `26.4B` total / `3.4B` active, `5.4B` effective across 3 loops) using **Unsloth QLoRA** (`unsloth/Inkling-2-Mini-unsloth-bnb-4bit`) on **Modal `L40S`** GPUs to perform structured vulnerability triage in a single non-thinking JSON call.

Instead of forcing empty placeholder labels on partially annotated CVEs (which teaches false-negative bias), the prompt requests only the target fields (`severity`, `cwe`, `attack`) and the model emits **strict, Pydantic-validated JSON (`extra="forbid"`)** containing exactly those keys across three evidence modes:

- `advisory` — raw CVE/GHSA/PySec vulnerability description
- `diff_only` — stripped unified git patch diff (no description, no commit message)
- `advisory_and_patch` — description + trimmed commit subject + unified diff

```mermaid
flowchart LR
    A["4 Public HF Datasets<br/>(scores, cwe-consensus,<br/>attack-techniques, cwe-patch)"] --> B["DuckDB Master Join<br/>(exclude multi-CVE csaf_*)"]
    B --> C["Zero-Leakage Assertions<br/>(ID, alias, id↔alias, norm_desc)"]
    C --> D["JSONL Splits + Audit<br/>train / val / locked test"]
    D --> E["Unsloth QLoRA (L40S)<br/>reasoning_effort=none<br/>completion-only loss"]
    E --> F["Val-Only Checkpointing<br/>(eval_loss)"]
    F --> G["Deterministic Eval Harness<br/>Easy/Hard CWE, Macro-F1,<br/>Bootstrap 95% CIs, Patch Delta"]
```

---

## Design Decisions Backed by Published Research

1. **Leakage-free group splitting (`arXiv:2507.03607` / CIRCL VLAI)** — Naive random splits across vulnerability feeds inflate severity accuracy (`74% → 82%+`) when duplicate CVE/GHSA descriptions land in both train and test. All four datasets here are re-anchored to a single vulnerability-group split and verified programmatically.
2. **Official/consensus labels only & validation-only checkpointing (`arXiv:2607.25572`)** — CIRCL showed that folding LLM-generated MITRE ATT&CK pseudo-labels into gold CVEs *dropped* macro-F1 (`0.177 → 0.151`), and choosing checkpoints on a small test split produced spurious `±0.05` Recall@5 swings. This pipeline uses **zero LLM pseudo-labels**, selects checkpoints strictly on `val`, and reports **1,000-resample bootstrap 95% CIs** on ATT&CK (`n=102`).
3. **Difficulty & shortcut testing (`arXiv:2601.22655` / Semantic Trap)** — High headline F1 hides keyword matching. CWE evaluations are stratified into **`easy`** (weakness literally named, using `exploitintel/cve-cwe-consensus`'s exact `EASY_KW` list) vs. **`hard`** (must infer root cause), and patch evaluations compare **`diff_only`** against **`advisory_and_patch`** on the exact same `vuln_id`s to expose commit-message keyword shortcuts.

---

## Datasets & Cross-Dataset Leakage Audit

All four upstream datasets are non-gated on Hugging Face:

| Role | Dataset | Upstream Rows | Notes |
| :--- | :--- | ---: | :--- |
| Master group-split + CVSS | [`CIRCL/vulnerability-scores`](https://huggingface.co/datasets/CIRCL/vulnerability-scores) | 903,293 | CC-BY-4.0; CVE, GHSA, PySec (+ CSAF excluded below) |
| Consensus CWE (View-1003) | [`exploitintel/cve-cwe-consensus`](https://huggingface.co/datasets/exploitintel/cve-cwe-consensus) | 71,640 | CC-BY-4.0; NVD ∩ CNA agreement; joined on normalized desc (`99.7%` match) |
| Expert MITRE ATT&CK | [`CIRCL/vulnerability-attack-techniques`](https://huggingface.co/datasets/CIRCL/vulnerability-attack-techniques) | 1,207 | CC-BY-4.0; MITRE CTID expert mappings (parent `Txxxx`) |
| Real git patch diffs | [`CIRCL/vulnerability-cwe-patch`](https://huggingface.co/datasets/CIRCL/vulnerability-cwe-patch) | 1,743 | Git diffs + commit messages (`647` explicit `CWE-xxx` labels, enriched via consensus) |

### Leakage caught before training ([`reports/data_audit.json`](reports/data_audit.json))

Inspecting the raw parquet files with DuckDB uncovered severe split conflicts that would have silently invalidated evaluation if upstream splits had been combined directly:

| Upstream `test` Split | Rows | Appeared in `vulnerability-scores` `train` | Leakage Rate |
| :--- | ---: | ---: | ---: |
| `CIRCL/vulnerability-attack-techniques` | 121 | **102** | **84.3%** |
| `exploitintel/cve-cwe-consensus` | 10,514 | **8,371** | **79.6%** |
| `CIRCL/vulnerability-cwe-patch` | 175 | **150** | **85.7%** |

> [!IMPORTANT]
> **Extra finding inside `CIRCL/vulnerability-scores`:** Automated alias assertions caught **`18,295` cross-split alias overlaps** inside the upstream split—100% caused by multi-CVE vendor errata bundles (`csaf_redhat`, `csaf_cisa`, `csaf_cisco`; `40,878` rows). Across `cvelistv5`, `github`, and `pysec`, cross-split alias leakage is **`0`**. Excluding multi-CVE `csaf_*` rows resolves every overlap cleanly.

### Verified exported splits

| Split | Total | `severity` | `cwe` | `joint_sev_cwe` | `attack` | `joint_all` | `patch_diff_only` | `patch_full` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`train`** | **17,019** | 6,000 | 5,000 | 2,000 | 1,749 | 255 | 664 | 1,351 |
| **`val`** | **2,646** | 1,000 | 1,001 | 300 | 103 | — | 86 | 156 |
| **`test`** *(locked)* | **2,686** | 1,000 | 1,005 | 300 | 102 | — | 92 | 187 |

Post-export assertions (`verify_zero_leakage()`):
- `shared_vuln_ids_across_splits`: **`0`**
- `shared_aliases_across_splits`: **`0`**
- `shared_id_or_alias_entities_across_splits`: **`0`**
- `shared_norm_descs_across_splits`: **`0`**

Notable data-quality details preserved in [`reports/data_audit.json`](reports/data_audit.json):
- **Patch diff enrichment & bounding:** `patch_diff_only` grew from `493` → `664` train, `69` → `86` val, and `75` → `92` test via consensus CWE cross-enrichment; raw diffs (up to `12.3 MB`) are stripped of git mailbox/index headers and capped (`p50 = 4,321`, `max = 4,500` chars).
- **CWE duplicates & ceiling:** `2,436` exact duplicates dropped; `14` conflicting-label groups (`41` rows) remain in `test`, yielding a theoretical exact-match ceiling of **`0.9961`**.
- **ATT&CK vocabulary:** `116` unique parent techniques in `train`, `61` in `test` (`2` unseen in `train`: `T1484`, `T1571`).
- **Train difficulty mix:** `favor_hard=True` currently keeps **`63` easy / `6,937` hard** CWE rows in `train` (vs. `179` easy / `1,126` hard in `test`).

---

## Model & Training Configuration

Verified directly against `unsloth/Inkling-2-Mini-unsloth-bnb-4bit`'s model card and `chat_template.jinja`:

- **Base checkpoint:** `unsloth/Inkling-2-Mini-unsloth-bnb-4bit` (NF4 double-quantized cache of `thinkingmachines/Inkling-2-Mini`; avoids dequantize→requantize overhead on every GPU startup)
- **Transformers:** `>= 5.24` (`warmup_steps: 0.05` float ratio)
- **Non-thinking direct JSON:** `reasoning_effort="none"` (renders `Thinking effort level: 0`; omitting it defaults to `0.9`)
- **Completion-only loss:** `train_on_responses_only` with `instruction_part="<|message_user|>"` and `response_part="<|message_model|>"` + fail-fast assertion that row #0 retains supervised tokens
- **LoRA config ([`configs/train.yaml`](configs/train.yaml)):** `r=16`, `alpha=32`, `dropout=0.0`, `finetune_vision_layers=false`, `finetune_language_layers=true`, `finetune_attention_modules=true`, `finetune_mlp_modules=true` (`adamw_8bit`, BF16 adapters, `max_seq_length=2048`, effective batch `16`, cosine LR `1e-4`)
- **Checkpoint selection:** strictly `val` `eval_loss` every `200` steps (`test.jsonl` stays locked)

---

## Results (Locked Zero-Leakage Test Set, `n = 2,686`)

Total Modal compute spend across debugging, weight caching, smoke test, baseline eval, **3h 40m QLoRA training** (`1,047` steps, `peak_vram_gb=37.59`, `eval_loss: 0.1512 → 0.1311`), and full test eval: **`$10.47`**.

*Note: Stock `Inkling-2-Mini` emits `<|content_thinking|>` even with `Thinking effort level: 0`, so its baseline used `--prefill-content-text` (direct JSON) and also reports **content-only** scores (wrapping bare arrays like `["CWE-732"]`) for an honest comparison. Our fine-tuned model ran with **`prefill=False`** (native direct JSON).*

| Task (`n`) | Metric | Stock (Strict) | Stock (Content-Only) | **Fine-Tuned `main`** | Published HF Reference* |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Overall Format** (`2,686`) | Raw schema pass | 57.6% *(prefill)* | — | **`98.3%`** *(no prefill)* | `100%` on `attack`/`cwe`/`joint_sev_cwe` |
| **`severity`** (`1,000`) | Acc / **Macro-F1** | 0.527 / 0.339 | *(same)* | **0.553 / 0.486** | `CIRCL` RoBERTa: `0.742` / `0.652` |
| **`severity` v3/v4** (`853`) | Accuracy | 0.531 | *(same)* | **`0.589`** *(v4.0: `+19.5 pts`)* | — |
| **`cwe`** (`1,005`) | **EM / Micro-F1 / Macro-F1** | 0.043 / 0.081 / 0.064 | 0.456 / 0.464 / — | **`0.627 / 0.658 / 0.630`** | `exploitintel` Qwen3-8B: `0.676 / 0.702 / 0.511` |
| **`cwe` Easy / Hard** (`143`/`862`) | Exact-Match | 0.056 / 0.041 | — | **`0.685 / 0.617`** *(6.8 pt gap)* | Qwen3-8B: `0.841 / 0.605` *(23.6 pt gap)* |
| **`attack`** (`102`) | **Micro-F1 / Recall / Macro-F1** | 0.008 / 0.005 / 0.001 | 0.251 / 0.175 / — | **`0.394 / 0.416 / 0.103`** *(CI: `[0.336, 0.459]`)* | `CIRCL` RoBERTa: `0.410` F1 / `0.177` macro |
| **`joint_sev_cwe`** (`300`) | All-EM · Sev · CWE F1 | 0.260 · 0.553 · 0.479 | *(same)* | **`0.420 · 0.633 · 0.669`** | Paired single-task CWE: `0.678` F1 |
| **`patch_diff_only`** (`92`) | EM / Micro-F1 / Macro-F1 | 0.065 / 0.100 / 0.043 | 0.370 / 0.450 / — | **`0.391 / 0.434 / 0.214`** | *(4 truncation errors)* |
| **`patch_full`** (`187`) | Sev Acc / CWE F1 | 0.385 / 0.451 | *(same)* | **`0.471 / 0.497`** | Valid-JSON sev (`n=148`): **`0.595`** vs `0.493` |

*\*Published HF references use different upstream splits (`CIRCL/vulnerability-scores` includes CSAF rows; `exploitintel` caps a separate split).*

### Key diagnostics (see [`reports/error_analysis.md`](reports/error_analysis.md))

- **All `43` patch JSON errors (`39` `patch_full`, `4` `patch_diff_only`) were right-truncation bugs:** high-token-density diffs/lockfiles crossed `max_length=2048` and lost the trailing `<|end_message|><|message_model|>` marker (`min=5,393` chars on all 39 failures vs. `p50=4,403` on valid rows).
- **Zero-overfit training curve ([`reports/train_summary_main.json`](reports/train_summary_main.json)):** `eval_loss` decreased strictly every checkpoint: `0.1512` (200) → `0.1464` (400) → `0.1365` (600) → `0.1339` (800) → `0.1316` (1,000) → **`0.1311`** (1,047).
- **Minority-class recovery vs. natural prior:** `1,500`-balanced severity lifted `Low` recall (`14.6% → 63.4%`) and `Critical` recall (`3.4% → 61.0%`), driving **`+14.7 pts` macro-F1**; meanwhile `joint_sev_cwe` (natural prior) achieved **`0.633` accuracy / `0.498` macro-F1**.
- **Latency & footprint:** `p50 = 465.8 ms`, `p95 = 2,612.8 ms` (length-sorted `batch_size=24`, no `causal_conv1d`), mean `18.4` output tokens, **`0.19%` CWE OOV**, **`0.0%` ATT&CK OOV**.

---

## Repository Structure

```text
vuln-triage-slm/
├── configs/
│   ├── data.yaml            # Dataset sources, split policy, CVSS priority, sampling, diff cap
│   └── train.yaml           # Inkling-2-Mini QLoRA & Modal L40S settings
├── src/vuln_triage/
│   ├── schema.py            # Strict task-scoped Pydantic schemas, prompts, JSON parser
│   ├── diff_utils.py        # Base64 decode, git header stripping, hunk bounding
│   ├── data.py              # Reproducible HF download, master join, leakage audit, export
│   ├── eval.py              # Deterministic metrics, Easy/Hard CWE, bootstrap CIs, error dumps
│   ├── train.py             # Unsloth QLoRA SFT trainer + batched greedy inference
│   └── modal_app.py         # Modal L40S runner with persistent HF cache Volume
├── reports/
│   └── data_audit.json      # Verified leakage matrices, conflict ceilings, split statistics
├── tests/
│   ├── test_schema.py       # Schema & diff-cleanup tests
│   ├── test_data.py         # Normalization, difficulty-tag & leakage assertion tests
│   └── test_eval.py         # Metric, fence-strip diagnostic, CI & pairing tests
├── pyproject.toml
└── uv.lock
```

---

## Quickstart

### Local setup & tests (CPU only)

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check .
```

### Rebuild the leak-free dataset & audit report

```bash
uv run python -m vuln_triage.data --config configs/data.yaml
```

### Modal GPU workflow (`L40S`, 48 GB VRAM)

```bash
# 1. Cache weights on Modal Volume, verify response masking, time 15 steps
modal run src/vuln_triage/modal_app.py --mode smoke

# 2. Zero-shot baseline on locked test set (non-thinking greedy)
modal run src/vuln_triage/modal_app.py --mode eval --split test --run-name stock_baseline

# 3. Full QLoRA SFT run (val-only checkpoint selection)
modal run src/vuln_triage/modal_app.py --mode train --run-name main

# 4. Evaluate best saved LoRA adapter on locked test set
modal run src/vuln_triage/modal_app.py --mode eval --split test \
  --adapter-dir /cache/outputs/main/adapter --run-name main_test
```

---

## Status

- [x] Project scaffold, strict Pydantic schemas, and patch-diff utilities
- [x] Leak-free 4-dataset pipeline & verified audit report (`reports/data_audit.json`)
- [x] Deterministic evaluation harness with bootstrap CIs & *Semantic Trap* slices
- [x] Unsloth QLoRA trainer & Modal `L40S` runner
- [x] 15-step Modal smoke test (VRAM & cost check)
- [x] Stock `Inkling-2-Mini` baseline evaluation (`reports/metrics_stock_baseline_test.json`)
- [x] Full `main` QLoRA training run, test evaluation, & error analysis (`reports/error_analysis.md`)
- [ ] Optional ablations (natural-prior severity, middle-truncated patch eval, epoch 2)
- [ ] Publish LoRA adapter & model card to Hugging Face
