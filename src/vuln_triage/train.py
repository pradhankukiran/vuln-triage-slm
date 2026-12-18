"""Unsloth QLoRA SFT trainer & batched greedy inference for Inkling-2-Mini.

Designed to run inside the Modal GPU container defined in ``modal_app.py`` using
``unsloth/Inkling-2-Mini-unsloth-bnb-4bit`` (BF16 LoRA adapters on frozen NF4 base,
``transformers >= 5.24``). Uses Inkling-2-Mini's verified chat-template markers:
- ``reasoning_effort="none"`` -> ``Thinking effort level: 0``
- ``instruction_part="<|message_user|>"``
- ``response_part="<|message_model|>"``
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import yaml

from vuln_triage.eval import load_jsonl


def load_train_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _unwrap_tokenizer(tokenizer_or_processor: Any) -> Any:
    return getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)


def render_chat(
    tok: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    reasoning_effort: str = "none",
) -> str:
    """Render messages with Inkling-2-Mini's chat template in non-thinking mode."""
    return tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        reasoning_effort=reasoning_effort,
    )


def _stratified_val_subset(
    rows: list[dict[str, Any]],
    limit: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    if limit is None or len(rows) <= limit:
        return rows
    rng = random.Random(seed)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for bucket in by_task.values():
        rng.shuffle(bucket)
    picked: list[dict[str, Any]] = []
    idx = 0
    keys = sorted(by_task.keys())
    while len(picked) < limit:
        added = False
        for k in keys:
            if idx < len(by_task[k]):
                picked.append(by_task[k][idx])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        idx += 1
    return picked


def truncate_prompt_preserving_tail(
    tok: Any,
    prompt: str,
    max_length: int,
    *,
    tail_tokens: int = 64,
) -> list[int]:
    """Encode a prompt without ever slicing off the trailing chat turn markers."""
    ids: list[int] = tok.encode(prompt, add_special_tokens=False)
    if len(ids) <= max_length:
        return ids
    keep_tail = min(tail_tokens, max_length // 4)
    keep_head = max_length - keep_tail
    return ids[:keep_head] + ids[-keep_tail:]


def _load_model_and_tokenizer(cfg: dict[str, Any], *, adapter_dir: Path | None = None):
    from unsloth import FastModel

    mcfg = cfg["model"]
    model_name = str(adapter_dir) if adapter_dir is not None else mcfg["qlora_repo_id"]
    model, processor_or_tok = FastModel.from_pretrained(
        model_name=model_name,
        max_seq_length=int(mcfg["max_seq_length"]),
        load_in_4bit=bool(mcfg["load_in_4bit"]),
        full_finetuning=False,
    )
    tok = _unwrap_tokenizer(processor_or_tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def _attach_lora(model: Any, cfg: dict[str, Any]) -> Any:
    from unsloth import FastModel

    lcfg = cfg["lora"]
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=bool(lcfg["finetune_vision_layers"]),
        finetune_language_layers=bool(lcfg["finetune_language_layers"]),
        finetune_attention_modules=bool(lcfg["finetune_attention_modules"]),
        finetune_mlp_modules=bool(lcfg["finetune_mlp_modules"]),
        r=int(lcfg["r"]),
        lora_alpha=int(lcfg["alpha"]),
        lora_dropout=float(lcfg["dropout"]),
        bias=str(lcfg["bias"]),
        use_gradient_checkpointing=cfg["training"]["use_gradient_checkpointing"],
        random_state=int(cfg["seed"]),
    )
    return model


def train(
    config_path: Path,
    *,
    train_jsonl: Path = Path("data/processed/train.jsonl"),
    val_jsonl: Path = Path("data/processed/val.jsonl"),
    output_dir: Path | None = None,
    max_steps: int | None = None,
    smoke_test: bool = False,
    init_adapter_dir: Path | None = None,
    learning_rate_override: float | None = None,
) -> dict[str, Any]:
    """Run Unsloth QLoRA SFT with completion-only loss and val-only checkpointing."""
    # Unsloth must be imported BEFORE trl/transformers/peft so all patches apply.
    # isort: off
    import unsloth  # noqa: F401
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    # isort: on

    cfg = load_train_config(config_path)
    tcfg = cfg["training"]
    mcfg = cfg["model"]
    ctcfg = cfg["chat_template"]
    reasoning_effort = str(mcfg.get("reasoning_effort", "none"))
    out_dir = Path(output_dir) if output_dir is not None else Path(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(train_jsonl)
    val_rows_full = load_jsonl(val_jsonl)
    val_subset_size = None if smoke_test else tcfg.get("val_loss_subset_size")
    val_rows = _stratified_val_subset(
        val_rows_full,
        64 if smoke_test else val_subset_size,
        int(cfg["seed"]),
    )

    if init_adapter_dir is not None:
        model, tok = _load_model_and_tokenizer(cfg, adapter_dir=init_adapter_dir)
        from unsloth import FastModel

        FastModel.for_training(model)
        # Ensure loaded adapter weights are marked trainable.
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad = True
        print(f"Resumed LoRA adapter weights from {init_adapter_dir}")
    else:
        model, tok = _load_model_and_tokenizer(cfg)
        model = _attach_lora(model, cfg)
    model.print_trainable_parameters()

    def _to_text(rows: list[dict[str, Any]]) -> Dataset:
        texts = [
            render_chat(
                tok,
                r["messages"],
                add_generation_prompt=False,
                reasoning_effort=reasoning_effort,
            )
            for r in rows
        ]
        return Dataset.from_dict({"text": texts})

    train_ds = _to_text(train_rows)
    val_ds = _to_text(val_rows)

    print("=== Rendered sample #0 (head/tail) ===")
    s0 = train_ds[0]["text"]
    print(s0[:400])
    print("...")
    print(s0[-200:])

    # Verify token length coverage vs max_seq_length
    sample_lens = [len(tok.encode(t, add_special_tokens=False)) for t in train_ds["text"][:500]]
    sample_lens.sort()
    max_seq = int(mcfg["max_seq_length"])
    over_cap = sum(1 for x in sample_lens if x > max_seq)
    print(
        f"Token lengths (n=500 sample): p50={sample_lens[len(sample_lens)//2]}, "
        f"p95={sample_lens[int(len(sample_lens)*0.95)]}, max={sample_lens[-1]}, "
        f"over_{max_seq}={over_cap}"
    )

    steps = max_steps if max_steps is not None else (-1)
    is_bf16 = bool(tcfg["bf16"]) and torch.cuda.is_bf16_supported()
    eval_strategy = "no" if smoke_test else str(tcfg["eval_strategy"])
    save_strategy = "no" if smoke_test else str(tcfg["save_strategy"])

    lr = (
        float(learning_rate_override)
        if learning_rate_override is not None
        else float(tcfg["learning_rate"])
    )
    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        dataset_text_field="text",
        max_length=max_seq,
        per_device_train_batch_size=int(tcfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(tcfg["per_device_eval_batch_size"]),
        gradient_accumulation_steps=int(tcfg["gradient_accumulation_steps"]),
        num_train_epochs=float(tcfg["num_train_epochs"]),
        max_steps=steps,
        learning_rate=lr,
        lr_scheduler_type=str(tcfg["lr_scheduler_type"]),
        warmup_steps=tcfg["warmup_steps"],
        weight_decay=float(tcfg["weight_decay"]),
        bf16=is_bf16,
        fp16=not is_bf16,
        logging_steps=1 if smoke_test else int(tcfg["logging_steps"]),
        eval_strategy=eval_strategy,
        eval_steps=int(tcfg["eval_steps"]),
        save_strategy=save_strategy,
        save_steps=int(tcfg["save_steps"]),
        save_total_limit=int(tcfg["save_total_limit"]),
        load_best_model_at_end=False if smoke_test else bool(tcfg["load_best_model_at_end"]),
        metric_for_best_model=str(tcfg["metric_for_best_model"]),
        greater_is_better=bool(tcfg["greater_is_better"]),
        optim="adamw_8bit",
        group_by_length=bool(tcfg.get("group_by_length", False)),
        seed=int(cfg["seed"]),
        dataloader_num_workers=0,
        dataset_num_proc=1,
        packing=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_args,
    )

    if bool(tcfg["completion_only_loss"]):
        trainer = train_on_responses_only(
            trainer,
            instruction_part=str(ctcfg["instruction_part"]),
            response_part=str(ctcfg["response_part"]),
        )
        # Fail fast if response masking accidentally zeroes out all target labels.
        row0 = trainer.train_dataset[0]
        labels0 = row0["labels"]
        supervised = [tid for tid in labels0 if tid != -100]
        assert len(supervised) > 0, (
            "Completion-only masking produced zero supervised tokens on sample #0! "
            f"Check instruction_part={ctcfg['instruction_part']!r} and "
            f"response_part={ctcfg['response_part']!r}."
        )
        decoded_target = tok.decode(supervised, skip_special_tokens=False)
        print(f"Supervised target tokens on row #0 ({len(supervised)}): {decoded_target!r}")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_result = trainer.train()
    elapsed_s = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    global_steps = trainer.state.global_step
    sec_per_step = elapsed_s / max(1, global_steps)
    eff_bs = int(tcfg["per_device_train_batch_size"]) * int(tcfg["gradient_accumulation_steps"])
    est_steps_per_epoch = len(train_rows) // eff_bs
    est_epoch_hours = (est_steps_per_epoch * sec_per_step) / 3600.0
    gpu_rate = float(cfg["modal"].get("gpu_hourly_usd", 1.99))

    adapter_out = out_dir / "adapter"
    if not smoke_test:
        adapter_out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_out))
        tok.save_pretrained(str(adapter_out))

    summary = {
        "smoke_test": smoke_test,
        "model": mcfg["qlora_repo_id"],
        "train_examples": len(train_rows),
        "val_examples_used": len(val_rows),
        "global_steps": global_steps,
        "elapsed_seconds": round(elapsed_s, 2),
        "sec_per_step": round(sec_per_step, 3),
        "peak_vram_gb": round(peak_gb, 2),
        "est_steps_per_epoch": est_steps_per_epoch,
        "est_epoch_hours": round(est_epoch_hours, 3),
        "est_epoch_gpu_usd": round(est_epoch_hours * gpu_rate, 2),
        "train_loss": round(float(train_result.training_loss), 4),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "init_adapter_dir": str(init_adapter_dir) if init_adapter_dir else None,
        "learning_rate": lr,
        "log_history": trainer.state.log_history,
        "adapter_dir": None if smoke_test else str(adapter_out),
    }

    with (out_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, indent=2))
    return summary


def generate_predictions(
    config_path: Path,
    *,
    gold_jsonl: Path,
    predictions_out: Path,
    adapter_dir: Path | None = None,
    limit: int | None = None,
    batch_size: int | None = None,
    prefill_content_text: bool = False,
    tasks_filter: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic greedy inference on a JSONL split using stock model or LoRA adapter."""
    import torch
    from unsloth import FastModel

    cfg = load_train_config(config_path)
    mcfg = cfg["model"]
    icfg = cfg["inference"]
    bs = int(batch_size or icfg["batch_size"])
    max_new_tokens = int(icfg["max_new_tokens"])
    max_seq = int(mcfg["max_seq_length"])
    reasoning_effort = str(mcfg.get("reasoning_effort", "none"))

    rows = load_jsonl(gold_jsonl)
    if tasks_filter:
        allowed = set(tasks_filter)
        rows = [r for r in rows if r["task"] in allowed]
    if limit is not None:
        rows = rows[:limit]

    model, tok = _load_model_and_tokenizer(cfg, adapter_dir=adapter_dir)
    FastModel.for_inference(model)
    tok.padding_side = "left"

    eos_ids: list[int] = []
    if tok.eos_token_id is not None:
        eos_ids.append(int(tok.eos_token_id))
    for stop_tok in ("<|end_message|>", "<|content_model_end_sampling|>"):
        tid = tok.convert_tokens_to_ids(stop_tok)
        if tid is not None and tid != tok.unk_token_id and int(tid) not in eos_ids:
            eos_ids.append(int(tid))
    print(f"Stop eos_ids={eos_ids}, pad_token_id={tok.pad_token_id}, prefill={prefill_content_text}")

    encoded_prompts = [
        truncate_prompt_preserving_tail(
            tok,
            render_chat(
                tok,
                r["messages"][:-1],
                add_generation_prompt=True,
                reasoning_effort=reasoning_effort,
            )
            + ("<|content_text|>" if prefill_content_text else ""),
            max_seq,
        )
        for r in rows
    ]
    n_trunc = sum(
        1
        for r, ids in zip(rows, encoded_prompts)
        if len(ids) == max_seq
    )
    print(f"Encoded {len(encoded_prompts)} prompts (capped at {max_seq} w/ preserved tail: {n_trunc})")

    # Sort by token length and cap batch size on long sequences to prevent VRAM pressure.
    order = sorted(range(len(encoded_prompts)), key=lambda idx: len(encoded_prompts[idx]))
    preds_by_idx: dict[int, dict[str, Any]] = {}
    total = len(encoded_prompts)
    t_start = time.perf_counter()

    pad_id = int(tok.pad_token_id)
    cursor = 0
    batch_num = 0
    while cursor < total:
        # Peek ahead to pick safe batch size based on longest item in candidate batch
        cand_end = min(cursor + bs, total)
        cand_max_len = len(encoded_prompts[order[cand_end - 1]])
        cur_bs = min(bs, 8) if cand_max_len > 768 else bs
        if cand_max_len > 1536:
            cur_bs = min(cur_bs, 6)
        batch_idxs = order[cursor : cursor + cur_bs]
        batch_rows = [rows[idx] for idx in batch_idxs]
        batch_ids = [encoded_prompts[idx] for idx in batch_idxs]
        prompt_len = max(len(x) for x in batch_ids)

        # Left-pad pre-encoded IDs (tail markers always intact).
        padded_input = [[pad_id] * (prompt_len - len(x)) + x for x in batch_ids]
        padded_mask = [[0] * (prompt_len - len(x)) + [1] * len(x) for x in batch_ids]
        input_ids = torch.tensor(padded_input, dtype=torch.long, device=model.device)
        attention_mask = torch.tensor(padded_mask, dtype=torch.long, device=model.device)

        b_t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_ids if eos_ids else tok.eos_token_id,
            )
        b_ms = (time.perf_counter() - b_t0) * 1000.0
        per_item_ms = b_ms / len(batch_rows)

        gen_tokens = out[:, prompt_len:]
        for idx, row, tok_ids in zip(batch_idxs, batch_rows, gen_tokens):
            raw_text = tok.decode(tok_ids, skip_special_tokens=False)
            n_out = int((tok_ids != pad_id).sum().item())
            preds_by_idx[idx] = {
                "example_id": row["example_id"],
                "vuln_id": row["vuln_id"],
                "task": row["task"],
                "raw_output": raw_text,
                "latency_ms": round(per_item_ms, 2),
                "output_tokens": n_out,
            }
        cursor += len(batch_idxs)
        batch_num += 1
        if batch_num == 1 or batch_num % 5 == 0 or cursor >= total:
            elapsed = time.perf_counter() - t_start
            print(
                f"  generated {cursor}/{total} "
                f"(bs={cur_bs}, batch={b_ms / 1000.0:.2f}s, seq={prompt_len}, elapsed={elapsed:.1f}s)"
            )
            if batch_num == 1:
                print(
                    f"  sample[0] out={preds_by_idx[batch_idxs[0]]['output_tokens']} toks: "
                    f"{preds_by_idx[batch_idxs[0]]['raw_output'][:200]!r}"
                )

    preds = [preds_by_idx[idx] for idx in range(total)]

    predictions_out.parent.mkdir(parents=True, exist_ok=True)
    with predictions_out.open("w", encoding="utf-8") as f:
        for rec in preds:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Inkling-2-Mini QLoRA fine-tuning.")
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/processed/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    train(
        args.config,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
