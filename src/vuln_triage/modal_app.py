"""Modal GPU runner for caching Inkling-2-Mini weights, smoke testing, training, and eval.

Examples (run from repo root after reviewing configs/train.yaml):
    modal run src/vuln_triage/modal_app.py --mode smoke
    modal run src/vuln_triage/modal_app.py --mode eval --split test --run-name stock_baseline
    modal run src/vuln_triage/modal_app.py --mode train --run-name main
    modal run src/vuln_triage/modal_app.py --mode eval --split test \\
        --adapter-dir /cache/outputs/main/adapter --run-name main_test
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CFG_PATH = REPO_ROOT / "configs" / "train.yaml"

with TRAIN_CFG_PATH.open("r", encoding="utf-8") as _f:
    _CFG: dict[str, Any] = yaml.safe_load(_f)

_MCFG = _CFG["modal"]
CACHE_DIR = str(_MCFG["cache_dir"])

app = modal.App(_MCFG["app_name"])
cache_vol = modal.Volume.from_name(_MCFG["volume_name"], create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install(
        "transformers>=5.24",
        "unsloth",
        "trl",
        "peft",
        "bitsandbytes",
        "datasets",
        "accelerate",
        "huggingface-hub",
        "numpy",
        "pyyaml",
        "pydantic",
        "scikit-learn",
    )
    .env(
        {
            "PYTHONPATH": "/app/src",
            "HF_HOME": f"{CACHE_DIR}/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")
    .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/app/configs")
    .add_local_dir(str(REPO_ROOT / "data" / "processed"), remote_path="/app/data/processed")
)


@app.function(
    image=image,
    gpu=_MCFG["gpu"],
    timeout=int(_MCFG["timeout_seconds"]),
    volumes={CACHE_DIR: cache_vol},
)
def smoke_test(steps: int = 15) -> dict[str, Any]:
    """Download/cache weights, verify response masking, and time N training steps."""
    from vuln_triage.train import train

    summary = train(
        Path("/app/configs/train.yaml"),
        train_jsonl=Path("/app/data/processed/train.jsonl"),
        val_jsonl=Path("/app/data/processed/val.jsonl"),
        output_dir=Path(f"{CACHE_DIR}/outputs/smoke"),
        max_steps=steps,
        smoke_test=True,
    )
    cache_vol.commit()
    return summary


@app.function(
    image=image,
    gpu=_MCFG["gpu"],
    timeout=int(_MCFG["timeout_seconds"]),
    volumes={CACHE_DIR: cache_vol},
)
def run_training(
    run_name: str = "main",
    config_rel: str = "configs/train.yaml",
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run QLoRA SFT and persist best val-selected LoRA adapter to the Modal Volume."""
    from vuln_triage.train import train

    summary = train(
        Path("/app") / config_rel,
        train_jsonl=Path("/app/data/processed/train.jsonl"),
        val_jsonl=Path("/app/data/processed/val.jsonl"),
        output_dir=Path(f"{CACHE_DIR}/outputs/{run_name}"),
        max_steps=max_steps,
        smoke_test=False,
    )
    cache_vol.commit()
    return summary


@app.function(
    image=image,
    gpu=_MCFG["gpu"],
    timeout=int(_MCFG["timeout_seconds"]),
    volumes={CACHE_DIR: cache_vol},
)
def eval_model(
    run_name: str,
    split: str = "test",
    adapter_dir: str | None = None,
    limit: int | None = None,
    batch_size: int | None = None,
) -> dict[str, str]:
    """Run deterministic greedy inference + eval harness and return JSON/JSONL payloads."""
    from vuln_triage.eval import evaluate_predictions
    from vuln_triage.train import generate_predictions

    gold_path = Path(f"/app/data/processed/{split}.jsonl")
    out_dir = Path(f"{CACHE_DIR}/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / f"preds_{run_name}_{split}.jsonl"
    metrics_path = out_dir / f"metrics_{run_name}_{split}.json"
    errors_path = out_dir / f"errors_{run_name}_{split}.json"

    generate_predictions(
        Path("/app/configs/train.yaml"),
        gold_jsonl=gold_path,
        predictions_out=preds_path,
        adapter_dir=Path(adapter_dir) if adapter_dir else None,
        limit=limit,
        batch_size=batch_size,
    )
    evaluate_predictions(
        gold_path,
        preds_path,
        metrics_path,
        train_path=Path("/app/data/processed/train.jsonl"),
        errors_path=errors_path,
        n_resamples=1000,
        seed=int(_CFG["seed"]),
    )
    cache_vol.commit()

    return {
        "preds_jsonl": preds_path.read_text(encoding="utf-8"),
        "metrics_json": metrics_path.read_text(encoding="utf-8"),
        "errors_json": errors_path.read_text(encoding="utf-8"),
    }


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    run_name: str = "main",
    config_rel: str = "configs/train.yaml",
    split: str = "test",
    adapter_dir: str = "",
    max_steps: int = 0,
    limit: int = 0,
    batch_size: int = 0,
) -> None:
    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if mode == "smoke":
        steps = max_steps if max_steps > 0 else int(_MCFG["smoke_test_steps"])
        res = smoke_test.remote(steps=steps)
        out = reports_dir / "smoke_summary.json"
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "log_history"}, indent=2))
        print(f"Saved {out}")
    elif mode == "train":
        res = run_training.remote(
            run_name=run_name,
            config_rel=config_rel,
            max_steps=max_steps if max_steps > 0 else None,
        )
        out = reports_dir / f"train_summary_{run_name}.json"
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "log_history"}, indent=2))
        print(f"Saved {out}")
    elif mode == "eval":
        res = eval_model.remote(
            run_name=run_name,
            split=split,
            adapter_dir=adapter_dir or None,
            limit=limit if limit > 0 else None,
            batch_size=batch_size if batch_size > 0 else None,
        )
        (reports_dir / f"preds_{run_name}_{split}.jsonl").write_text(
            res["preds_jsonl"], encoding="utf-8"
        )
        metrics_path = reports_dir / f"metrics_{run_name}_{split}.json"
        metrics_path.write_text(res["metrics_json"], encoding="utf-8")
        (reports_dir / f"errors_{run_name}_{split}.json").write_text(
            res["errors_json"], encoding="utf-8"
        )
        print(res["metrics_json"])
        print(f"Saved {metrics_path}")
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected smoke | train | eval")
