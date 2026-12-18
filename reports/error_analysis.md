# Error Analysis — `main` (`Inkling-2-Mini` QLoRA vs. Stock)

All findings below come directly from the locked, zero-leakage test set (`data/processed/test.jsonl`, `2,686` examples), comparing [metrics_stock_baseline_test.json](metrics_stock_baseline_test.json) against [metrics_main_test_test.json](metrics_main_test_test.json).

---

## 1. Root Cause of Format Failures: Right-Truncation at `max_length=2048`

Across `attack` (`102`), `cwe` (`1,005`), and `joint_sev_cwe` (`300`), the fine-tuned model achieved **`100.0%` strict schema pass rate (`1,407 / 1,407`, zero errors)** with **no prefill**. On `severity`, pass rate was **`99.8%` (`998 / 1,000`)**.

Every single JSON error on patch tasks (`39 / 187` in `patch_full`, `4 / 92` in `patch_diff_only`) came from **right-truncation** (`truncation=True, max_length=2048`), which sliced off the trailing `<|end_message|><|message_model|>` marker on high-token-density lockfiles/diffs (e.g. SHA-512 hashes tokenize near ~2 chars/token):

* `patch_full` parsed (`n=148`): prompt chars `min=1,147`, `p50=4,403`, `max=7,126` → valid-JSON severity accuracy jumped **`0.4932 → 0.5946`** (`+10.1 pts`).
* `patch_full` failed (`n=39`): prompt chars `min=5,393`, `p50=7,179`, `max=31,537` → raw output continued the diff instead of emitting JSON (e.g. `te-pfull-CVE-2025-5276`: `" node-fetch@2.7.0:\n@@ -1007,6 +1031,9 @@ ..."`).
* `patch_diff_only` failed (`n=4`): `te-pdiff-CVE-2025-5276` (`4,846` chars), `te-pdiff-CVE-2026-58210` (`4,841`), `te-pdiff-GHSA-2287-vqgx-x5qm` (`4,825`), `te-pdiff-GHSA-mcxg-3vgg-9774` (`4,828`) — all echoed raw diff lines.

**Fix for vNext inference:** truncate *only the diff payload* (never the trailing `<|end_message|><|message_model|>`) or increase eval `max_seq_length` (since `Inkling-2-Mini` supports 1M native context).

---

## 2. Severity: Balanced-Train Trade-Off & CVSS Version Shift

| Slice | `n` | Stock Acc | `main` Acc | Stock Macro-F1 | `main` Macro-F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `severity` (all) | 1,000 | 0.5270 | **0.5530** | 0.3393 | **0.4862** |
| `severity` CVSS v3.0/v3.1/v4.0 | 853 | 0.5311 | **0.5885** | — | — |
| `severity` CVSS v4.0 only | 128 | 0.3828 | **0.5781** | — | — |
| `severity` CVSS v2.0 only | 147 | **0.5034** | 0.3469 | — | — |
| `joint_sev_cwe` (natural prior) | 300 | 0.5533 | **0.6333** | 0.3563 | **0.4983** |

Two distinct effects explain why `severity` overall accuracy rose only `+2.6 pts` while `macro-F1` jumped **`+14.7 pts`**:

1. **Class-prior shift from `1,500`-balanced sampling:** Training sampled `1,500` rows per tier (`Low` ≈ `25%` of `severity` train vs. `4.1%` in natural `test`). Minority recall surged (**`Low`: `14.6% → 63.4%`**, **`Critical`: `3.4% → 61.0%`**), but the model over-predicted `Low` (`178` preds vs. `41` true). By contrast, `joint_sev_cwe`—trained on the natural CWE-row severity prior—reached **`0.633` accuracy and `0.498` macro-F1** (`CVSS v4.0: 0.662`).
2. **Temporal scoring shift (`CVSS v2.0` vs. `v3.x/v4.0`):** Because `prefer_modern_in_train: true` left only `169` CVSS v2.0 rows in `train` (vs. `15,443` v3.1/v4.0), modern CVSS v4.0 jumped **`+19.5 pts`** while legacy pre-2016 CVSS v2.0 dropped **`-15.6 pts`** (e.g. `te-sev-CVE-1999-0142`: gold `High` → pred `Low`).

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
* **Patch diff-only vs. full context (`n=92` paired, *Semantic Trap* probe):**
  * `patch_diff_only`: `0.391` EM / `0.434` micro-F1 / `0.214` macro-F1 *(4 truncation errors)*.
  * `patch_full`: `0.424` EM / `0.497` micro-F1 / `0.320` macro-F1 *(also includes truncation errors on overlapping long diffs)*.
  * Representative multi-label miss: `te-pdiff-CVE-2026-15195` gold `['CWE-94', 'CWE-1321']`, pred `['CWE-1321']` (detected prototype pollution directly from the diff, missed secondary code-injection tag).
