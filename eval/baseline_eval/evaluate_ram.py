#!/usr/bin/env python3
"""Evaluate RAM or an unmodified local Hugging Face causal LM on JSONL data."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

EVAL_DIR = Path(__file__).resolve().parent
V7_DIR = EVAL_DIR.parent.parent
RAM_DIR = V7_DIR.parent / "RAM"
for directory in (EVAL_DIR.parent, V7_DIR, RAM_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from eval.atfree_eval import evaluate_atfree_optimized as base


def load_checkpoint(model: Any, restore_from: str) -> None:
    path = Path(restore_from).expanduser()
    if path.is_dir():
        path = next((candidate for candidate in (
            path / "model.safetensors", path / "pytorch_model.bin"
        ) if candidate.is_file()), Path())
    if not path.is_file():
        raise FileNotFoundError(f"RAM checkpoint not found: {restore_from}")
    state = (load_file(str(path), device="cpu") if path.suffix == ".safetensors"
             else torch.load(path, map_location="cpu", weights_only=True))
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    if any(key.startswith("llm_encoder.") for key in state):
        print(
            "[CHECKPOINT] detected RAM-Qwen3 format: "
            "llm -> decoder, llm_encoder -> encoder",
            flush=True,
        )
    state = {
        key.replace("icae.", "encoder.", 1) if key.startswith("icae.") else key: value
        for key, value in state.items()
    }
    state = {
        key.replace("llm_encoder.", "encoder.", 1)
        if key.startswith("llm_encoder.")
        else key.replace("llm.", "decoder.", 1)
        if key.startswith("llm.")
        else key: value
        for key, value in state.items()
    }
    mismatch = model.load_state_dict(state, strict=False)
    allowed_missing = {
        "adaptive_temperature",
        "alpha_select",
        "beta_select",
        "alpha_merge",
        "beta_merge",
    }
    missing = [key for key in mismatch.missing_keys if key not in allowed_missing]
    if missing or mismatch.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/config mismatch: "
            f"missing={missing[:12]}, "
            f"unexpected={mismatch.unexpected_keys[:12]}"
        )
    if mismatch.missing_keys:
        print(
            f"[CHECKPOINT] using defaults for missing optional parameters: {mismatch.missing_keys}",
            flush=True,
        )
    print(f"[CHECKPOINT] loaded={path}", flush=True)


def convert_row(row: dict[str, Any], index: int, tokenizer, max_context_tokens: int) -> dict[str, Any]:
    question = base.recover_question(row)
    if not question:
        question = next((str(row.get(key, "")).strip() for key in (
            "input", "query", "instruction"
        ) if str(row.get(key, "")).strip()), "")
    context = str(row.get("context", "") or "").strip()
    if not context:
        prompt = str(row.get("cleaned_prompt_text", "") or "")
        marker = "\n\nContext:\n"
        context = prompt.split(marker, 1)[1].strip() if marker in prompt else prompt.strip()
    answers = base.recover_target_texts(row)
    if not answers:
        raw_answers = row.get("answers_list", row.get("ground_truth", []))
        answers = [str(x).strip() for x in (raw_answers if isinstance(raw_answers, list) else [raw_answers]) if str(x).strip()]
    if not question or not context or not answers:
        raise ValueError(f"RAM requires question, context and answers at row {index}")
    encoded = tokenizer(context, add_special_tokens=False, truncation=max_context_tokens > 0, max_length=max_context_tokens if max_context_tokens > 0 else None)
    return {"sample_index": index, "conversation_id": str(row.get("conversation_id", index)), "question": question, "context": tokenizer.decode(encoded["input_ids"], skip_special_tokens=True), "decoder_prompt": f"Question:{question}\nAnswer:", "answers": answers, "context_tokens": len(encoded["input_ids"]), "source_prompt_tokens_est": base.estimate_source_prompt_tokens(row, tokenizer), "all_classes": row.get("all_classes", []), "length": row.get("length", row.get("prompt_length", row.get("source_length", 0)))}


def collate(rows: list[dict[str, Any]], tokenizer) -> dict[str, Any]:
    def encode(field: str):
        result = tokenizer([row[field] for row in rows], add_special_tokens=False, padding=True, return_tensors="pt")
        return result["input_ids"], result["attention_mask"]
    context_ids, context_mask = encode("context")
    query_ids, query_mask = encode("question")
    decoder_ids, decoder_mask = encode("decoder_prompt")
    return {"input_ids": context_ids, "attention_mask": context_mask, "query_ids": query_ids, "query_attention_mask": query_mask, "decoder_query_ids": decoder_ids, "decoder_query_attention_mask": decoder_mask, "rows": rows}


def evaluate_base(rows, model, tokenizer, args, output_path: Path) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    if output_path.exists() and not args.overwrite:
        for line in output_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("conversation_id"):
                latest[str(record["conversation_id"])] = record
    elif output_path.exists():
        output_path.unlink()

    device = next(model.parameters()).device
    pending: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, row in enumerate(rows):
        conversation_id = row["conversation_id"]
        if conversation_id in latest:
            continue
        prompt = base.build_final_prompt(
            row, row["context"], "full", args.prompt_template, args.longbench_dataset
        )
        prompt = base.maybe_apply_chat_template(prompt, tokenizer, args.chat_template_mode)
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        prompt_tokens = int(encoded["attention_mask"].sum().item())
        if args.max_prompt_tokens > 0 and prompt_tokens > args.max_prompt_tokens:
            prompt = tokenizer.decode(
                encoded["input_ids"][0, -args.max_prompt_tokens:],
                skip_special_tokens=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            prompt_tokens = int(encoded["attention_mask"].sum().item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        with torch.inference_mode():
            generation_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.temperature > 0,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "use_cache": True,
            }
            if args.temperature > 0:
                generation_kwargs["temperature"] = args.temperature
            generated = model.generate(**encoded, **generation_kwargs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - tick
        prediction = tokenizer.decode(
            generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        refs = row["answers"]
        em, f1, rouge, best_ref = base.best_reference_scores(prediction, refs)
        record = {
            "mode": "base", "baseline": "base",
            "conversation_id": conversation_id, "sample_index": index,
            "question": row["question"], "prediction": prediction,
            "reference_answers": refs, "answers": refs, "target_text": refs[0],
            "best_reference_text": best_ref, "exact_match": em, "token_f1": f1,
            "rouge_l_f1": rouge, "source_prompt_tokens_est": row["source_prompt_tokens_est"],
            "raw_context_tokens": row["context_tokens"], "context_tokens": row["context_tokens"],
            "query_tokens": len(tokenizer(row["question"], add_special_tokens=False)["input_ids"]),
            "prompt_tokens": prompt_tokens,
            "generated_tokens": max(0, int(generated.shape[1] - encoded["input_ids"].shape[1])),
            "select_context_s": 0.0, "latency_s": elapsed, "ttft_s": elapsed,
            "end_to_end_latency_s": elapsed, "end_to_end_ttft_s": elapsed,
            "peak_gpu_mem_mb": torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0,
            "skipped": False, "all_classes": row["all_classes"], "length": row["length"],
        }
        latest[conversation_id] = record
        pending.append(record)
        print(f"[DONE] {len(latest)}/{len(rows)} id={conversation_id} prompt_tokens={prompt_tokens} f1={f1:.4f}", flush=True)
        if len(pending) >= max(1, args.write_batch_size):
            base.append_jsonl(output_path, pending)
            pending.clear()
    if pending:
        base.append_jsonl(output_path, pending)
    return summarize(list(latest.values()), started)
def summarize(records: list[dict[str, Any]], started: float) -> dict[str, Any]:
    done = [record for record in records if not record.get("skipped", False)]
    summary: dict[str, Any] = {"num_records": len(records), "num_samples": len(done), "num_skipped": len(records) - len(done), "skip_rate": (len(records) - len(done)) / max(1, len(records)), "evaluation_wall_time_s": time.perf_counter() - started}
    for key in ("source_prompt_tokens_est", "raw_context_tokens", "context_tokens", "prompt_tokens", "generated_tokens", "latency_s", "ttft_s", "end_to_end_latency_s", "end_to_end_ttft_s", "peak_gpu_mem_mb", "exact_match", "token_f1", "rouge_l_f1"):
        summary[f"avg_{key}"] = base.mean_numeric(records, key)
    summary.update(base.compute_prediction_homogeneity(records))
    return summary


def evaluate(rows, model, tokenizer, args, output_path: Path) -> dict[str, Any]:
    latest: dict[str, dict[str, Any]] = {}
    if output_path.exists() and not args.overwrite:
        for line in output_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("conversation_id"):
                latest[str(record["conversation_id"])] = record
    elif output_path.exists():
        output_path.unlink()
    loader = DataLoader(rows, batch_size=max(1, args.batch_size), shuffle=False, collate_fn=lambda batch: collate(batch, tokenizer))
    pending: list[dict[str, Any]] = []
    device = next(model.decoder.parameters()).device
    started = time.perf_counter()
    for batch in loader:
        current = [row for row in batch["rows"] if row["conversation_id"] not in latest]
        if not current:
            continue
        if len(current) != len(batch["rows"]):
            batch = collate(current, tokenizer)
        names = (
            "input_ids", "attention_mask", "query_ids", "query_attention_mask",
            "decoder_query_ids", "decoder_query_attention_mask",
        )
        tensors = {name: batch[name].to(device) for name in names}
        context_lengths = tensors["attention_mask"].sum(dim=1).tolist()
        query_lengths = tensors["decoder_query_attention_mask"].sum(dim=1).tolist()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        with torch.inference_mode():
            generated = model(**tensors)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - tick
        predictions = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for row, prediction, context_len, query_len in zip(
            current, predictions, context_lengths, query_lengths
        ):
            prediction = prediction.strip()
            refs = row["answers"]
            em = max((compute_exact(ref, prediction) for ref in refs), default=0)
            f1 = max((compute_f1(prediction, ref) for ref in refs), default=0.0)
            _, base_f1, rouge, best_ref = base.best_reference_scores(prediction, refs)
            record = {
                "mode": "ram", "baseline": "ram",
                "conversation_id": row["conversation_id"],
                "sample_index": row["sample_index"], "question": row["question"],
                "prediction": prediction, "reference_answers": refs, "answers": refs,
                "target_text": refs[0], "best_reference_text": best_ref,
                "exact_match": float(em), "token_f1": max(float(f1), float(base_f1)),
                "rouge_l_f1": rouge,
                "source_prompt_tokens_est": row["source_prompt_tokens_est"],
                "raw_context_tokens": row["context_tokens"],
                "context_tokens": int(context_len), "query_tokens": int(query_len),
                "prompt_tokens": int(context_len + query_len),
                "generated_tokens": len(tokenizer(prediction, add_special_tokens=False)["input_ids"]),
                "select_context_s": 0.0, "latency_s": elapsed, "ttft_s": elapsed,
                "end_to_end_latency_s": elapsed, "end_to_end_ttft_s": elapsed,
                "peak_gpu_mem_mb": (
                    torch.cuda.max_memory_allocated(device) / (1024 * 1024)
                    if device.type == "cuda" else 0.0
                ),
                "skipped": False, "all_classes": row["all_classes"], "length": row["length"],
            }
            latest[row["conversation_id"]] = record
            pending.append(record)
            print(
                f"[DONE] {len(latest)}/{len(rows)} id={row['conversation_id']} "
                f"prompt_tokens={record['prompt_tokens']} f1={record['token_f1']:.4f}",
                flush=True,
            )
        if len(pending) >= max(1, args.write_batch_size):
            base.append_jsonl(output_path, pending)
            pending.clear()
    if pending:
        base.append_jsonl(output_path, pending)
    return summarize(list(latest.values()), started)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAM or a local base model with AtFree-compatible metrics")
    parser.add_argument("--mode", choices=("auto", "ram", "base"), default="auto", help="base uses the local HF model without RAM training; auto selects RAM only when --restore_from is given")
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--hf_model", required=True, help="Base Qwen model directory used to construct RAM")
    parser.add_argument("--tokenizer_model", default="", help="Tokenizer directory; defaults to --hf_model")
    parser.add_argument("--ram_root", default=str(RAM_DIR))
    parser.add_argument("--restore_from", default="", help="RAM checkpoint; required only for --mode ram")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--compression_rate", type=int, choices=(16, 32), default=16)
    parser.add_argument("--keep_ratio", type=float, default=0.25)
    parser.add_argument("--encoder_layers", type=int, default=8)
    parser.add_argument("--use_transform_layer", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_mem_fusion_layers", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--max_context_tokens", type=int, default=28000)
    parser.add_argument("--encoder_batch_size", type=int, default=32, help="Initial encoder segment microbatch; automatically halved on CUDA OOM")
    parser.add_argument("--max_prompt_tokens", type=int, default=32768)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--prompt_template", default="auto_longbench")
    parser.add_argument("--longbench_dataset", default="")
    parser.add_argument("--chat_template_mode", choices=("none", "user_only"), default="user_only")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--write_batch_size", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.mode == "auto":
        args.mode = "ram" if args.restore_from else "base"
    if args.mode == "ram" and not args.restore_from:
        parser.error("--mode ram requires --restore_from; use --mode base for an untrained local model")
    hf_model_path = Path(args.hf_model).expanduser()
    if not hf_model_path.is_dir():
        parser.error(f"--hf_model path does not exist or is not a directory: {hf_model_path}")
    args.hf_model = str(hf_model_path.resolve())
    tokenizer_path = Path(args.tokenizer_model or args.hf_model).expanduser()
    if not tokenizer_path.is_dir():
        parser.error(f"--tokenizer_model path does not exist or is not a directory: {tokenizer_path}")
    args.tokenizer_model = str(tokenizer_path.resolve())
    ram_root = Path(args.ram_root).expanduser().resolve()
    if args.mode == "ram":
        if not (ram_root / "ram_modeling.py").is_file():
            parser.error(f"RAM source directory not found: {ram_root}")
        if str(ram_root) not in sys.path:
            sys.path.insert(0, str(ram_root))

    # RAM metrics are an upstream dependency for both RAM and base mode.
    if not (ram_root / "eval_utils.py").is_file():
        parser.error(f"RAM eval_utils.py not found: {ram_root}; pass --ram_root")
    if str(ram_root) not in sys.path:
        sys.path.insert(0, str(ram_root))
    global compute_exact, compute_f1
    from eval_utils import compute_exact, compute_f1
    raw_rows = base.load_jsonl(args.input_jsonl, limit=args.max_samples)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model, use_fast=False, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    rows = [convert_row(row, index, tokenizer, args.max_context_tokens)
            for index, row in enumerate(raw_rows)]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "ram":
        from ram_modeling import ModelArguments, RAM, TrainingArguments

        model_args = ModelArguments(
            model_name_or_path=args.hf_model, compression_rate=args.compression_rate,
            keep_ratio=args.keep_ratio, encoder_layers=args.encoder_layers,
            use_transform_layer=args.use_transform_layer,
            num_mem_fusion_layers=args.num_mem_fusion_layers, train=False,
        )
        training_args = TrainingArguments(
            output_dir=args.output_dir, restore_from=args.restore_from,
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            per_device_eval_batch_size=args.batch_size,
            model_max_length=args.max_context_tokens, report_to="none",
        )
        model = RAM(model_args, training_args, tokenizer)
        model.max_new_tokens = args.max_new_tokens
        model.encoder_forward_batch_size = max(1, args.encoder_batch_size)
        load_checkpoint(model, args.restore_from)
        model.to(device).eval()
        summary = {
            "baseline": "ram", "mode": "ram", "input_jsonl": args.input_jsonl,
            "hf_model": args.hf_model, "tokenizer_model": args.tokenizer_model, "ram_root": str(ram_root),
            "restore_from": args.restore_from, "compression_rate": args.compression_rate,
            "keep_ratio": args.keep_ratio, "encoder_layers": args.encoder_layers,
            "use_transform_layer": args.use_transform_layer,
            "num_mem_fusion_layers": args.num_mem_fusion_layers,
            "max_context_tokens": args.max_context_tokens, "batch_size": args.batch_size,
            "modes": ["ram"],
        }
        summary["ram"] = evaluate(rows, model, tokenizer, args, output_dir / "predictions_ram.jsonl")
    else:
        dtype = (
            torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float16 if device.type == "cuda" else torch.float32
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.hf_model, torch_dtype=dtype, trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(device).eval()
        summary = {
            "baseline": "base", "mode": "base", "input_jsonl": args.input_jsonl,
            "hf_model": args.hf_model, "tokenizer_model": args.tokenizer_model, "restore_from": "",
            "max_prompt_tokens": args.max_prompt_tokens,
            "max_new_tokens": args.max_new_tokens, "temperature": args.temperature,
            "prompt_template": args.prompt_template,
            "longbench_dataset": args.longbench_dataset,
            "chat_template_mode": args.chat_template_mode,
            "batch_size": args.batch_size, "modes": ["base"],
        }
        summary["base"] = evaluate_base(rows, model, tokenizer, args, output_dir / "predictions_base.jsonl")
    base.write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
