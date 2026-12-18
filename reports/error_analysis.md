# Error Analysis — `main` (`Inkling-2-Mini` QLoRA vs. Stock)

All findings below come directly from the locked, zero-leakage test set (`data/processed/test.jsonl`, `2,686` examples), comparing [metrics_stock_baseline_test.json](metrics_stock_baseline_test.json) against [metrics_main_test_test.json](metrics_main_test_test.json), the tail-preserving patch re-evals ([metrics_stock_patch_fix_test.json](metrics_stock_patch_fix_test.json), [metrics_main_patch_fix_test.json](metrics_main_patch_fix_test.json)), and the natural-prior severity ablation ([metrics_sev_natural_test_test.json](metrics_sev_natural_test_test.json)).

---

## 1. Root Cause of Format Failures: Right-Truncation at `max_length=2048` (Fixed)

Across `attack` (`102`), `cwe` (`1,005`), and `joint_sev_cwe` (`300`), the fine-tuned model achieved **`100.0%` strict schema pass rate (`1,407 / 1,407`, zero errors)** with **no prefill**. On pre-fix `severity`, pass rate was **`99.8%` (`998 / 1,000`)** — the only 2 failures (`te-sev-CVE-2022-49176` Linux kernel stack trace and `te-sev-GHSA-6pq8-jhm2-2vcw`) were also oversized advisories that right-truncated before the chat turn marker and hit `128` output tokens echoing input text.

Every single JSON error on pre-fix patch tasks (`39 / 187` in `patch_full`, `4 / 92` in `patch_diff_only`) came from **right-truncation** (`truncation=True, max_length=2048`), which sliced off the trailing `<|end_message|><|message_model|>` marker on high-token-density lockfiles/diffs (e.g. SHA-512 hashes tokenize near ~2 chars/token):

* `patch_full` parsed (`n=148`): prompt chars `min=1,147`, `p50=4,403`, `max=7,126` → valid-JSON severity accuracy jumped **`0.4932 → 0.5946`** (`+10.1 pts`).
* `patch_full` failed (`n=39`): prompt chars `min=5,393`, `p50=7,179`, `max=31,537` → raw output continued the diff instead of emitting JSON (e.g. `te-pfull-CVE-2025-5276`: `" node-fetch@2.7.0:\n@@ -1007,6 +1031,9 @@ ..."`).
* `patch_diff_only` failed (`n=4`): `te-pdiff-CVE-2025-5276` (`4,846` chars), `te-pdiff-CVE-2026-58210` (`4,841`), `te-pdiff-GHSA-2287-vqgx-x5qm` (`4,825`), `te-pdiff-GHSA-mcxg-3vgg-9774` (`4,828`) — all echoed raw diff lines.

**Fix verified (`truncate_prompt_preserving_tail()` + dynamic batching `bs=12 → 8 → 6`):**
* **`main_patch_fix`:** `43 → 0` format errors (**`279 / 279 = 100.0%`** raw schema pass, zero VRAM warnings, `p50=2,126.3 ms`). Combined with `main_test`, strict schema pass reached **`2,684 / 2,686` (`99.93%`)**.
* **`stock_patch_fix`:** `patch_full` rose `78.1% → 97.9%` schema pass (`patch_diff_only` still emits bare lists on `85/92` rows).
* **`sev_natural_test`:** **`1,000 / 1,000` (`100.0%`)** raw schema pass, including both capped `2048`-token advisories.

---

## 2. Severity: Balanced-Train Trade-Off & CVSS Version Shift

| Slice | `n` | Stock Acc | `main` Acc | `sev_natural` Acc | Stock Macro-F1 | `main` Macro-F1 | `sev_natural` Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `severity` (all) | 1,000 | 0.5270 | 0.5530 | **0.6390** | 0.3393 | **0.4862** | 0.4175 |
| `severity` CVSS v3.0 | 105 | 0.6095 | 0.6190 | **0.6571** | — | — | — |
| `severity` CVSS v3.1 | 620 | 0.5484 | 0.5855 | **0.6565** | — | — | — |
| `severity` CVSS v4.0 only | 128 | 0.3828 | 0.5781 | **0.6250** | — | — | — |
| `severity` CVSS v2.0 only | 147 | 0.5034 | 0.3469 | **0.5646** | — | — | — |
| `joint_sev_cwe` (natural prior) | 300 | 0.5533 | **0.6333** | — | 0.3563 | **0.4983** | — |

Two distinct effects explain why `main` overall accuracy rose only `+2.6 pts` while `macro-F1` jumped **`+14.7 pts`**, and why `sev_natural` flipped that trade-off:

1. **Class-prior shift from `1,500`-balanced sampling:** Training `main` sampled `1,500` rows per tier (`Low` ≈ `25%` of `severity` train vs. `4.1%` in natural `test`). Minority recall surged (**`Low`: `14.6% → 63.4%`**, **`Critical`: `3.4% → 61.0%`**), but `main` over-predicted `Low` (`178` preds vs. `41` true). Under the natural prior (`Low=273, Medium=2,773, High=2,226, Critical=728`), `sev_natural` reached **`0.639` accuracy / `0.384` MAE** (`-0.165` vs. `main`), but `Low` recall dropped to `4.9%` (`2/41`) and `Critical` recall to `13.6%` (`16/118`).
2. **Temporal scoring shift (`CVSS v2.0` vs. `v3.x/v4.0`):** `main`'s standalone `severity` rows contained only CVSS `3.1` (`4,750`) and `4.0` (`1,250`), leaving only `169` CVSS v2.0 rows across the full multi-task train split (`15,443` v3.1/v4.0). Including natural CVSS versions in `sev_natural` (`2.0=897, 3.0=672, 3.1=3,579, 4.0=852`) lifted CVSS v2.0 **`+21.8 pts`** (`0.347 → 0.565`) while CVSS v3.1 (`+7.1 pts`) and v4.0 (`+4.7 pts`) also rose independently, confirming the class-prior effect on top of v2.0 recovery.
   * *Note on checkpointing ([train_summary_sev_natural.json](train_summary_sev_natural.json)):* because `val_loss` was evaluated on the 512-row multi-task `val` subset (containing out-of-domain CWE/ATT&CK/patch rows for a severity-only adapter), `load_best_model_at_end` picked `checkpoint-200` (`eval_loss=0.2071`) over `checkpoint-375` (`0.2097`).

---

## 3. Near-Miss Semantic Confusions (CWE, ATT&CK, Patch)

Representative error examples from [errors_main_test_test.json](errors_main_test_test.json):

* **CWE sibling / parent confusion:**
  * `te-cwe-CVE-2013-10075`: gold `CWE-672` *(Operation on a Resource after Expiration)* vs. pred `CWE-459` *(Incomplete Cleanup)*
  * `te-cwe-CVE-2014-2362`: gold `CWE-338` *(Cryptographically Weak PRNG)* vs. pred `CWE-331` *(Insufficient Entropy)*
  * `te-jcwe-CVE-2016-9593`: gold `CWE-522` *(Insufficiently Protected Credentials)* vs. pred `CWE-532` *(Info Exposure Through Log File)*
  * Notice the **`Easy` vs. `Hard` EM gap is only `6.8 pts`** (`0.685` vs. `0.617`), and OOV CWE predictions dropped `97%` (`7 → 2`, `0.19%`).
* **ATT&CK partial recall on multi-label advisories:**
  * `te-atk-CVE-2009-0556`: gold `['T1203', 'T1204']`, pred `['T1204']` (got user execution, missed client exploitation).
  * `te-atk-CVE-2010-1165`: gold `['T1189', 'T1203']`, pred `['T1059', 'T1190']` (plausible web-exploitation parent, disagrees with MITRE CTID's drive-by/client label).
  * `0%` out-of-vocab ATT&CK predictions; `micro-F1 = 0.394` (`95% CI: [0.336, 0.459]`).
* **Patch diff-only vs. full context (`n=92` paired, *Semantic Trap* probe — post-fix `100%` valid JSON):**
  * `patch_diff_only`: **`0.4130` EM / `0.4369` micro-F1 / `0.2169` macro-F1** (`cwe_patch`: `0.3867` EM / `0.4072` F1; `consensus`: `0.5294` EM / `0.5641` F1; `1` OOV).
  * `patch_full`: **`0.5652` EM / `0.5972` micro-F1 / `0.3606` macro-F1** (`0%` OOV; severity on all `187` rows: `0.5668` acc / `0.4019` macro-F1 / `0.4545` MAE).
  * Full-context delta over diff-only: **`+0.1522` EM / `+0.1603` micro-F1**.
  * Representative multi-label miss: `te-pdiff-CVE-2026-15195` gold `['CWE-94', 'CWE-1321']`, pred `['CWE-1321']` (detected prototype pollution directly from the diff, missed secondary code-injection tag).
