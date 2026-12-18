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

REPO_ROOT = (
    Path(__file__).resolve().parents[2]
    if len(Path(__file__).resolve().parents) > 2
    else Path("/app")
)
TRAIN_CFG_PATH = (
    Path("/app/configs/train.yaml")
    if Path("/app/configs/train.yaml").exists()
    else REPO_ROOT / "configs" / "train.yaml"
)


def _load_modal_settings(path: Path) -> tuple[int, dict[str, Any]]:
    """Read top-level seed and ``modal:`` scalar settings using stdlib only."""
    seed = 42
    modal_cfg: dict[str, Any] = {}
    in_modal = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not raw[0].isspace():
            in_modal = line.strip() == "modal:"
            if line.startswith("seed:"):
                seed = int(line.split(":", 1)[1].strip())
            continue
        if in_modal and ":" in line:
            k, v = line.strip().split(":", 1)
            val = v.strip()
            if val.isdigit():
                modal_cfg[k] = int(val)
            else:
                modal_cfg[k] = val
    return seed, modal_cfg


_SEED, _MCFG = _load_modal_settings(TRAIN_CFG_PATH)
CACHE_DIR = str(_MCFG["cache_dir"])

app = modal.App(_MCFG["app_name"])
cache_vol = modal.Volume.from_name(_MCFG["volume_name"], create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch<2.16.0,>=2.4.0",
        "torchvision",
        "pillow",
        "datasets>=4.7.0,<5.0.0",
        "huggingface_hub>=0.34.0",
        "hf_transfer",
        "bitsandbytes",
        "accelerate",
        "peft",
        "triton",
        "transformers==5.24.0",
        "numpy",
        "pyyaml",
        "pydantic",
        "scikit-learn",
    )
    .run_commands(
        "pip install --no-deps trl==1.15.0",
        "pip install --no-deps --upgrade 'torchao>=0.16.0'",
        "pip install --no-deps --force-reinstall "
        "'unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo' "
        "'unsloth @ git+https://github.com/unslothai/unsloth'",
    )
    .env(
        {
            "PYTHONPATH": "/app/src",
            "HF_HOME": f"{CACHE_DIR}/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

if modal.is_local():
    image = (
        image.add_local_dir(str(REPO_ROOT / "src"), remote_path="/app/src")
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
    train_rel: str = "data/processed/train.jsonl",
    val_rel: str = "data/processed/val.jsonl",
    init_adapter_dir: str | None = None,
    learning_rate: float | None = None,
) -> dict[str, Any]:
    """Run QLoRA SFT and persist best val-selected LoRA adapter to the Modal Volume."""
    from vuln_triage.train import train

    summary = train(
        Path("/app") / config_rel,
        train_jsonl=Path("/app") / train_rel,
        val_jsonl=Path("/app") / val_rel,
        output_dir=Path(f"{CACHE_DIR}/outputs/{run_name}"),
        max_steps=max_steps,
        smoke_test=False,
        init_adapter_dir=Path(init_adapter_dir) if init_adapter_dir else None,
        learning_rate_override=learning_rate,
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
    prefill_content_text: bool = False,
    tasks_filter: list[str] | None = None,
) -> dict[str, str]:
    """Run deterministic greedy inference + eval harness and return JSON/JSONL payloads."""
    from vuln_triage.eval import evaluate_predictions, load_jsonl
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
        prefill_content_text=prefill_content_text,
        tasks_filter=tasks_filter,
    )
    eval_gold_path = gold_path
    if limit is not None or tasks_filter:
        subset_path = out_dir / f"gold_{run_name}_{split}.jsonl"
        subset_rows = load_jsonl(gold_path)
        if tasks_filter:
            allowed = set(tasks_filter)
            subset_rows = [r for r in subset_rows if r["task"] in allowed]
        if limit is not None:
            subset_rows = subset_rows[:limit]
        with subset_path.open("w", encoding="utf-8") as f:
            for r in subset_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        eval_gold_path = subset_path
    evaluate_predictions(
        eval_gold_path,
        preds_path,
        metrics_path,
        train_path=Path("/app/data/processed/train.jsonl"),
        errors_path=errors_path,
        n_resamples=1000,
        seed=_SEED,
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
    prefill_content_text: bool = False,
    tasks: str = "",
    train_rel: str = "data/processed/train.jsonl",
    val_rel: str = "data/processed/val.jsonl",
    init_adapter_dir: str = "",
    learning_rate: float = 0.0,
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
            train_rel=train_rel,
            val_rel=val_rel,
            init_adapter_dir=init_adapter_dir or None,
            learning_rate=learning_rate if learning_rate > 0 else None,
        )
        out = reports_dir / f"train_summary_{run_name}.json"
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in res.items() if k != "log_history"}, indent=2))
        print(f"Saved {out}")
    elif mode == "eval":
        tasks_list = [t.strip() for t in tasks.split(",") if t.strip()] or None
        res = eval_model.remote(
            run_name=run_name,
            split=split,
            adapter_dir=adapter_dir or None,
            limit=limit if limit > 0 else None,
            batch_size=batch_size if batch_size > 0 else None,
            prefill_content_text=prefill_content_text,
            tasks_filter=tasks_list,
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
