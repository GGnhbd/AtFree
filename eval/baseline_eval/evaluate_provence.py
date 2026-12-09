#!/usr/bin/env python3
"""Evaluate the Provence context pruner (from the Bergen framework) with the AtFree protocol.

Provence (https://arxiv.org/abs/2501.16214) prunes retrieved contexts
sentence-by-sentence with a DeBERTa reranker. Bergen wraps it as a
ContextProcessor that takes (contexts: List[List[str]], queries: List[str]).
Here we reuse Bergen's implementation directly via its `process` interface,
mapping each AtFree row's chunks to the "contexts" list and the recovered
question to the query, so the baseline shares the exact same protocol
(prompt template, chat template, decoding, LongBench official scoring,
latency accounting) as AtFree and the other baselines in this repo.

The pruning time is charged to end_to_end_latency_s for fairness.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EVAL_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_DIR)); sys.path.insert(0, str(ROOT_DIR))
from eval.atfree_eval import evaluate_atfree_optimized as base  # noqa: E402

DEFAULT_PROVENCE_MODEL = "naver/provence-reranker-debertav3-v1"
SUPPORTED_MODES = ("full", "provence")


def chat_prompt(prompt, tokenizer, mode):
    if mode == "none" or not getattr(tokenizer, "chat_template", None): return prompt
    if mode != "user_only": raise ValueError(f"Unsupported chat_template_mode={mode!r}")
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if "enable_thinking" in (getattr(tokenizer, "chat_template", "") or ""): kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)


def ensure_nltk_resources(bergen_root: Path):
    # Provence's remote code uses nltk sentence tokenization; punkt_tab is
    # required at runtime. Offline setups may only ship punkt data inside the
    # bergen folder, so register it (and its parent) as NLTK search paths.
    try:
        import nltk
    except ImportError:
        return
    for extra in (bergen_root, bergen_root.parent, ROOT_DIR.parent):
        if extra.is_dir() and str(extra) not in nltk.data.path:
            nltk.data.path.append(str(extra))
    for res in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{res}")
            print(f"[OK] nltk resource found: {res}", flush=True)
        except LookupError:
            try:
                if nltk.download(res, quiet=True):
                    print(f"[OK] nltk resource downloaded: {res}", flush=True)
                else:
                    print(f"[WARN] nltk download failed: {res}", flush=True)
            except Exception as exc:
                print(f"[WARN] Could not download nltk {res}: {exc!r}", flush=True)


def build_compressor(args, device):
    bergen_root = Path(args.bergen_root)
    ensure_nltk_resources(bergen_root)
    if not (bergen_root / "models" / "context_processors" / "provence.py").exists():
        raise FileNotFoundError(f"Bergen repo not found at {bergen_root} (pass --bergen_root)")
    if str(bergen_root) not in sys.path:
        sys.path.insert(0, str(bergen_root))
    from models.context_processors.provence import ProvenceCompressor
    return ProvenceCompressor(
        model_name=args.provence_model,
        name=args.provence_name,
        threshold=args.provence_threshold,
        batch_size=args.provence_batch_size,
        always_select_title=True,
        enable_warnings=False,
        reorder=False,
    )


def items_for(row, tokenizer):
    items = base.prepare_items(row, "full", tokenizer)
    if items: return items
    text = base.normalize_text(row.get("context") or row.get("cleaned_prompt_text", "")).strip()
    return [{"chunk_id": 0, "order_idx": 0, "_selection_text": text,
             "_text_token_cost": base.token_count(text, tokenizer)}] if text else []


def select(row, mode, args, compressor, tokenizer):
    started = time.perf_counter()
    items = items_for(row, tokenizer)
    source = base.normalize_text(row.get("cleaned_prompt_text", "")).strip()
    question = base.recover_question(row)
    template = base.resolve_prompt_template(row, args.prompt_template)
    prefix, suffix = base.prompt_fixed_parts(source, question, template)
    if mode == "full":
        marker = "\n\nContext:\n"
        context = source.split(marker, 1)[1] if marker in source else base.normalize_text(row.get("context", "")).strip() or source
        context = base.truncate_context_to_budget_with_suffix(prefix, context, suffix, tokenizer, args.full_max_prompt_tokens)
        return context, len(items), base.token_count(prefix + context + suffix, tokenizer), {"selection_mode": "full", "provence_select_context_s": time.perf_counter() - started}
    docs = [base.normalize_text(x.get("_selection_text", "")).strip() for x in items]
    docs = [d for d in docs if d]
    if not docs:
        return "", 0, 0, {"selection_mode": "provence", "provence_select_context_s": time.perf_counter() - started}
    processed, metrics = compressor.process(contexts=[docs], queries=[question])
    kept_texts = [str(t).strip() for t in (processed[0] if processed and processed[0] else []) if t and str(t).strip()]
    total = sum(max(0, base.sint(x.get("_text_token_cost"), 0)) for x in items)
    target = max(1, int(round(total * max(.01, args.default_budget_ratio))))
    keyed = [(("doc", i), t) for i, t in enumerate(kept_texts)]
    context, kept, context_tokens = base.fit_keyed_texts_to_prompt_budget(
        prefix, keyed, tokenizer, base.token_count(prefix + suffix, tokenizer) + target, suffix=suffix)
    diag = {"selection_mode": "provence", "provence_threshold": args.provence_threshold,
            "raw_context_tokens": total, "target_context_tokens": target,
            "num_docs_in": len(docs), "num_docs_out": len(kept_texts),
            "context_compression_pct": metrics.get("context_compression"),
            "provence_select_context_s": time.perf_counter() - started}
    return context, len(kept), context_tokens, diag


def evaluate(rows, mode, model, tokenizer, compressor, args, output, device):
    latest = {}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line); latest[str(rec.get("conversation_id", ""))] = rec
    pending = []
    total = min(len(rows), args.max_samples) if args.max_samples > 0 else len(rows)
    print(f"[START] mode={mode} samples={total} resumed={len(latest)}", flush=True)
    for i, row in enumerate(rows):
        if args.max_samples > 0 and i >= args.max_samples: break
        cid = str(row.get("conversation_id", ""))
        if cid in latest: continue
        try:
            context, kept, context_tokens, diag = select(row, mode, args, compressor, tokenizer)
            prompt = chat_prompt(base.build_final_prompt(row, context, mode, args.prompt_template, args.longbench_dataset), tokenizer, args.chat_template_mode)
            refs = base.recover_target_texts(row); base.reset_runtime_diagnostics(model)
            if args.longbench_official:
                official_ds = base.require_longbench_dataset_name(row, args.longbench_dataset)
                sample_max_new = base.longbench_official_max_new_tokens_for(official_ds)
            else:
                sample_max_new = args.max_new_tokens
            pred, lat, ttft, prefill, ptok, gtok, mem, timeout, error = base.generate_answer(model, tokenizer, prompt, sample_max_new, args.temperature, sample_timeout_s=args.sample_timeout_s, measure_prefill_time=args.measure_prefill_time)
            pred = base.clean_generated_answer(pred); skipped = bool(timeout or error)
            sel_s = diag.get("provence_select_context_s", 0)
            rec = {"mode": mode, "baseline": "provence", "conversation_id": cid, "prompt_template": args.prompt_template, "provence_model": args.provence_model, "provence_threshold": args.provence_threshold, "max_new_tokens_used": sample_max_new, "source_prompt_tokens_est": base.estimate_source_prompt_tokens(row, tokenizer), "prompt_tokens": ptok, "generated_tokens": gtok, "kept_chunks": kept, "context_tokens": context_tokens, "select_context_s": sel_s, "latency_s": lat, "ttft_s": ttft, "prefill_time_s": prefill, "end_to_end_latency_s": sel_s + lat, "end_to_end_ttft_s": sel_s + ttft, "peak_gpu_mem_mb": mem, "generation_timeout_hit": timeout, "generation_error": error, "skipped": skipped, "prediction": pred, "reference_answers": refs, "answers": refs, "target_text": refs[0] if refs else "", **diag}
            if skipped:
                rec.update({"skip_reason": "generation_timeout" if timeout else "generation_error", "exact_match": None, "token_f1": None, "rouge_l_f1": None})
            else:
                em, f1, rouge, best = base.best_reference_scores(pred, refs)
                rec.update({"exact_match": em, "token_f1": f1, "rouge_l_f1": rouge, "best_reference_text": best})
            if args.longbench_official:
                official_score = base.longbench_official_score(pred, refs, official_ds, row.get("all_classes", []))
                if official_score is not None:
                    rec["longbench_official_score"] = official_score
            print(f"[DONE] mode={mode} {i + 1}/{total} id={cid} f1={rec.get('token_f1')}", flush=True)
        except Exception as exc:
            rec = {"mode": mode, "baseline": "provence", "conversation_id": cid, "skipped": True, "skip_reason": "exception", "exception": repr(exc)}
            print(f"[EXCEPTION] mode={mode} id={cid} error={exc!r}", flush=True)
        latest[cid] = rec; pending.append(rec)
        if len(pending) >= args.write_batch_size:
            base.append_jsonl(output, pending); pending.clear()
    if pending: base.append_jsonl(output, pending)
    records = list(latest.values())
    summary = {"num_records": len(records), "num_samples": sum(not x.get("skipped", False) for x in records), "num_skipped": sum(x.get("skipped", False) for x in records)}
    summary["skip_rate"] = summary["num_skipped"] / max(1, summary["num_records"])
    for key in ("source_prompt_tokens_est", "raw_context_tokens", "target_context_tokens", "prompt_tokens", "kept_chunks", "context_tokens", "select_context_s", "latency_s", "ttft_s", "prefill_time_s", "end_to_end_latency_s", "end_to_end_ttft_s", "peak_gpu_mem_mb", "exact_match", "token_f1", "rouge_l_f1", "longbench_official_score"):
        summary["avg_" + key] = base.mean_numeric(records, key)
    summary.update(base.compute_prediction_homogeneity(records))
    return summary


def main():
    p = argparse.ArgumentParser(description="Evaluate Provence (Bergen context processor) with the AtFree protocol")
    p.add_argument("--input_jsonl", default=str(base.DEFAULT_INPUT)); p.add_argument("--hf_model", default=base.DEFAULT_HF_MODEL)
    p.add_argument("--provence_model", default=DEFAULT_PROVENCE_MODEL)
    p.add_argument("--provence_name", default="provence")
    p.add_argument("--provence_threshold", type=float, default=0.5)
    p.add_argument("--provence_batch_size", type=int, default=8)
    p.add_argument("--bergen_root", default=str(ROOT_DIR.parent / "bergen"))
    p.add_argument("--output_dir", default=str(base.DEFAULT_OUTDIR / "provence_baseline"))
    p.add_argument("--modes", nargs="*", default=list(SUPPORTED_MODES)); p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=128); p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--full_max_prompt_tokens", type=int, default=32768)
    p.add_argument("--default_budget_ratio", type=float, default=.5)
    p.add_argument("--write_batch_size", type=int, default=20)
    p.add_argument("--sample_timeout_s", type=float, default=600.0)
    p.add_argument("--prompt_template", default="auto_longbench")
    p.add_argument("--chat_template_mode", choices=["none", "user_only"], default="user_only")
    p.add_argument("--longbench_dataset", default="")
    p.add_argument("--longbench_official", action="store_true")
    p.add_argument("--longbench_root", default=str(ROOT_DIR / "datasets" / "LongBench"))
    p.add_argument("--attn_implementation", choices=["flash_attention_2", "sdpa", "eager", "auto"], default="flash_attention_2")
    p.add_argument("--measure_prefill_time", action="store_true")
    args = p.parse_args()
    if args.longbench_official:
        base.load_longbench_official_eval_module(args.longbench_root)
    invalid = [x for x in args.modes if x not in SUPPORTED_MODES]
    if invalid: raise ValueError(f"Unsupported modes: {invalid}. Allowed: {SUPPORTED_MODES}")
    rows = base.load_jsonl(args.input_jsonl, limit=args.max_samples)
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    kw = {"torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32, "trust_remote_code": True}
    if torch.cuda.is_available(): kw["device_map"] = "auto"
    if args.attn_implementation != "auto": kw["attn_implementation"] = args.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(args.hf_model, **kw).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compressor = build_compressor(args, device) if "provence" in args.modes else None
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    summary = {"baseline": "provence", "input_jsonl": args.input_jsonl, "hf_model": args.hf_model, "provence_model": args.provence_model, "provence_threshold": args.provence_threshold, "bergen_root": args.bergen_root, "modes": args.modes, "default_budget_ratio": args.default_budget_ratio}
    for mode in args.modes:
        summary[mode] = evaluate(rows, mode, model, tokenizer, compressor, args, out / f"predictions_{mode}.jsonl", device)
    base.write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
