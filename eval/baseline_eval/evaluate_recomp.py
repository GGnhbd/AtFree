#!/usr/bin/env python3
"""Evaluate RECOMP-style extractive selection with the AtFree protocol."""
from __future__ import annotations
import argparse, json, math, shutil, sys, tempfile, time
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

EVAL_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_DIR)); sys.path.insert(0, str(ROOT_DIR))
from eval.atfree_eval import evaluate_atfree_optimized as base  # noqa: E402

DEFAULT_RECOMP_MODEL = "fangyuan/nq_extractive_compressor"
SUPPORTED_MODES = ("full", "recomp")


def chat_prompt(prompt, tokenizer, mode):
    if mode == "none" or not getattr(tokenizer, "chat_template", None): return prompt
    if mode != "user_only": raise ValueError(f"Unsupported chat_template_mode={mode!r}")
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if "enable_thinking" in (getattr(tokenizer, "chat_template", "") or ""): kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)


def pool(hidden, mask):
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp_min(1e-12)


@torch.inference_mode()
def embeddings(texts, tokenizer, model, device, batch_size, max_length):
    result = []
    for start in range(0, len(texts), max(1, batch_size)):
        enc = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                        max_length=max(8, int(max_length)), return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        result.append(F.normalize(pool(model(**enc).last_hidden_state, enc["attention_mask"],), p=2, dim=1).cpu())
    return torch.cat(result) if result else torch.empty((0, 1))


def lexical_tokens(text):
    return [x for x in "".join(c if c.isalnum() or c == "_" else " " for c in (text or "")).lower().split() if x]


def bm25_scores(docs, query, k1, b):
    q = lexical_tokens(query); corpus = [lexical_tokens(x) for x in docs]
    if not q or not corpus: return [0.0] * len(docs)
    lengths = [len(x) for x in corpus]; avg = sum(lengths) / len(lengths); n = len(corpus)
    df = {t: sum(t in d for d in corpus) for t in set(q)}; scores = []
    for doc, length in zip(corpus, lengths):
        tf = {t: doc.count(t) for t in set(doc)}; score = 0.0
        for term in q:
            f = tf.get(term, 0)
            if not f: continue
            idf = math.log(1 + (n - df[term] + .5) / (df[term] + .5))
            score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * length / max(avg, 1e-12)))
        scores.append(score)
    return scores


def load_scorer(recomp_model_path: str, device: torch.device):
    """Load the RECOMP encoder, converting .bin weights to safetensors when needed.

    Newer transformers refuses torch.load on legacy .bin checkpoints
    (CVE-2025-32434), so resolve hub IDs to a local snapshot and re-save
    the weights via safetensors before loading.
    """
    from huggingface_hub import snapshot_download
    try:
        model_dir = Path(snapshot_download(recomp_model_path))
    except Exception:
        model_dir = Path(recomp_model_path)
    needs_convert = (model_dir / "pytorch_model.bin").exists() and not (model_dir / "model.safetensors").exists()
    if not needs_convert:
        return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True), AutoModel.from_pretrained(str(model_dir), trust_remote_code=True).to(device).eval()
    from safetensors.torch import save_file
    tmp = Path(tempfile.mkdtemp(prefix="recomp_safetensors_"))
    for item in model_dir.iterdir():
        if item.is_file() and item.name != "pytorch_model.bin":
            shutil.copy2(item, tmp / item.name)
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    save_file(state, str(tmp / "model.safetensors"))
    print(f"[INFO] Converted {model_dir / 'pytorch_model.bin'} to safetensors at {tmp}", flush=True)
    return AutoTokenizer.from_pretrained(str(tmp), trust_remote_code=True), AutoModel.from_pretrained(str(tmp), trust_remote_code=True).to(device).eval()


def items_for(row, tokenizer):
    items = base.prepare_items(row, "full", tokenizer)
    if items: return items
    text = base.normalize_text(row.get("context") or row.get("cleaned_prompt_text", "")).strip()
    return [{"chunk_id": 0, "order_idx": 0, "_selection_text": text,
             "_text_token_cost": base.token_count(text, tokenizer)}] if text else []


def select(row, tokenizer, mode, args, scorer, device):
    started = time.perf_counter(); items = items_for(row, tokenizer)
    source = base.normalize_text(row.get("cleaned_prompt_text", "")).strip(); question = base.recover_question(row)
    template = base.resolve_prompt_template(row, args.prompt_template)
    prefix, suffix = base.prompt_fixed_parts(source, question, template)
    if mode == "full":
        marker = "\n\nContext:\n"
        context = source.split(marker, 1)[1] if marker in source else base.normalize_text(row.get("context", "")).strip() or source
        context = base.truncate_context_to_budget_with_suffix(prefix, context, suffix, tokenizer, args.full_max_prompt_tokens)
        return context, len(items), base.token_count(prefix + context + suffix, tokenizer), {"selection_mode": "full", "target_context_tokens": 0, "raw_context_tokens": base.token_count(context, tokenizer), "recomp_select_context_s": time.perf_counter() - started}
    docs = [base.normalize_text(x.get("_selection_text", "")).strip() for x in items]
    if args.score_mode == "bm25": scores = bm25_scores(docs, question, args.bm25_k1, args.bm25_b)
    else:
        tok, model = scorer; q = embeddings([question], tok, model, device, args.recomp_batch_size, args.recomp_max_length)
        d = embeddings(docs, tok, model, device, args.recomp_batch_size, args.recomp_max_length)
        scores = torch.matmul(d, q[0]).tolist() if len(docs) and len(q) else [0.0] * len(docs)
    total = sum(max(0, base.sint(x.get("_text_token_cost"), 0)) for x in items)
    target = max(1, int(round(total * max(.01, args.default_budget_ratio))))
    ranked = sorted(zip(scores, items), key=lambda pair: (-float(pair[0]), base.key_of_item(pair[1])))
    chosen = []; used = 0
    for score, item in ranked:
        cost = max(1, base.sint(item.get("_text_token_cost"), 0))
        if chosen and used + cost > target: continue
        chosen.append(dict(item, recomp_score=float(score))); used += cost
        if used >= target: break
    chosen.sort(key=base.key_of_item)
    keyed = [((base.sint(x.get("chunk_id"), -1), base.sint(x.get("order_idx"), -1)), x.get("_selection_text", "")) for x in chosen]
    context, kept, context_tokens = base.fit_keyed_texts_to_prompt_budget(prefix, keyed, tokenizer, base.token_count(prefix + suffix, tokenizer) + target, suffix=suffix)
    return context, len(kept), context_tokens, {"selection_mode": "recomp", "recomp_score_mode": args.score_mode, "target_context_tokens": target, "raw_context_tokens": total, "selected_chunk_ids": [x.get("chunk_id") for x in chosen], "recomp_select_context_s": time.perf_counter() - started}


def evaluate(rows, mode, model, tokenizer, scorer, args, output, device):
    latest = {}
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line); latest[str(rec.get("conversation_id", ""))] = rec
    pending = []; total = min(len(rows), args.max_samples) if args.max_samples > 0 else len(rows)
    print(f"[START] mode={mode} samples={total} resumed={len(latest)}", flush=True)
    for i, row in enumerate(rows):
        if args.max_samples > 0 and i >= args.max_samples: break
        cid = str(row.get("conversation_id", ""))
        if cid in latest: continue
        try:
            context, kept, context_tokens, diag = select(row, tokenizer, mode, args, scorer, device)
            prompt = chat_prompt(base.build_final_prompt(row, context, mode, args.prompt_template, args.longbench_dataset), tokenizer, args.chat_template_mode)
            refs = base.recover_target_texts(row); base.reset_runtime_diagnostics(model)
            if args.longbench_official:
                official_ds = base.require_longbench_dataset_name(row, args.longbench_dataset)
                sample_max_new = base.longbench_official_max_new_tokens_for(official_ds)
            else:
                sample_max_new = args.max_new_tokens
            pred, lat, ttft, prefill, ptok, gtok, mem, timeout, error = base.generate_answer(model, tokenizer, prompt, sample_max_new, args.temperature, sample_timeout_s=args.sample_timeout_s, measure_prefill_time=args.measure_prefill_time)
            pred = base.clean_generated_answer(pred); skipped = bool(timeout or error)
            rec = {"mode": mode, "baseline": "recomp", "conversation_id": cid, "prompt_template": args.prompt_template, "recomp_model": args.recomp_model_path, "max_new_tokens_used": sample_max_new, "source_prompt_tokens_est": base.estimate_source_prompt_tokens(row, tokenizer), "prompt_tokens": ptok, "generated_tokens": gtok, "kept_chunks": kept, "context_tokens": context_tokens, "select_context_s": diag.get("recomp_select_context_s", 0), "latency_s": lat, "ttft_s": ttft, "prefill_time_s": prefill, "end_to_end_latency_s": diag.get("recomp_select_context_s", 0) + lat, "end_to_end_ttft_s": diag.get("recomp_select_context_s", 0) + ttft, "peak_gpu_mem_mb": mem, "generation_timeout_hit": timeout, "generation_error": error, "skipped": skipped, "prediction": pred, "reference_answers": refs, "answers": refs, "target_text": refs[0] if refs else "", **diag}
            if skipped: rec.update({"skip_reason": "generation_timeout" if timeout else "generation_error", "exact_match": None, "token_f1": None, "rouge_l_f1": None})
            else:
                em, f1, rouge, best = base.best_reference_scores(pred, refs); rec.update({"exact_match": em, "token_f1": f1, "rouge_l_f1": rouge, "best_reference_text": best})
            if args.longbench_official and base.LONGBENCH_OFFICIAL_EVAL_MODULE is not None:
                rec["longbench_official_score"] = base.longbench_official_score(pred, refs, official_ds, row.get("all_classes", []))
            print(f"[DONE] mode={mode} {i + 1}/{total} id={cid} f1={rec.get('token_f1')}", flush=True)
        except Exception as exc:
            rec = {"mode": mode, "baseline": "recomp", "conversation_id": cid, "skipped": True, "skip_reason": "exception", "exception": repr(exc)}
            print(f"[EXCEPTION] mode={mode} id={cid} error={exc!r}", flush=True)
        latest[cid] = rec; pending.append(rec)
        if len(pending) >= args.write_batch_size: base.append_jsonl(output, pending); pending.clear()
    if pending: base.append_jsonl(output, pending)
    records = list(latest.values()); summary = {"num_records": len(records), "num_samples": sum(not x.get("skipped", False) for x in records), "num_skipped": sum(x.get("skipped", False) for x in records)}
    summary["skip_rate"] = summary["num_skipped"] / max(1, summary["num_records"])
    for key in ("source_prompt_tokens_est", "raw_context_tokens", "target_context_tokens", "prompt_tokens", "kept_chunks", "context_tokens", "select_context_s", "latency_s", "ttft_s", "prefill_time_s", "end_to_end_latency_s", "end_to_end_ttft_s", "peak_gpu_mem_mb", "exact_match", "token_f1", "rouge_l_f1", "longbench_official_score"): summary["avg_" + key] = base.mean_numeric(records, key)
    summary.update(base.compute_prediction_homogeneity(records)); return summary


def main():
    p = argparse.ArgumentParser(description="Evaluate RECOMP extractive compression with the AtFree protocol")
    p.add_argument("--input_jsonl", default=str(base.DEFAULT_INPUT)); p.add_argument("--hf_model", default=base.DEFAULT_HF_MODEL); p.add_argument("--recomp_model_path", default=DEFAULT_RECOMP_MODEL); p.add_argument("--score_mode", choices=["model", "bm25"], default="model"); p.add_argument("--output_dir", default=str(base.DEFAULT_OUTDIR / "recomp_baselines")); p.add_argument("--modes", nargs="*", default=list(SUPPORTED_MODES)); p.add_argument("--max_samples", type=int, default=0); p.add_argument("--max_new_tokens", type=int, default=128); p.add_argument("--temperature", type=float, default=0.0); p.add_argument("--full_max_prompt_tokens", type=int, default=32768); p.add_argument("--default_budget_ratio", type=float, default=.5); p.add_argument("--write_batch_size", type=int, default=20); p.add_argument("--sample_timeout_s", type=float, default=600.0); p.add_argument("--prompt_template", default="auto_longbench"); p.add_argument("--chat_template_mode", choices=["none", "user_only"], default="user_only"); p.add_argument("--longbench_dataset", default=""); p.add_argument("--longbench_official", action="store_true"); p.add_argument("--longbench_root", default=str(ROOT_DIR / "datasets" / "LongBench")); p.add_argument("--recomp_batch_size", type=int, default=32); p.add_argument("--recomp_max_length", type=int, default=512); p.add_argument("--bm25_k1", type=float, default=1.2); p.add_argument("--bm25_b", type=float, default=.75); p.add_argument("--attn_implementation", choices=["flash_attention_2", "sdpa", "eager", "auto"], default="flash_attention_2"); p.add_argument("--measure_prefill_time", action="store_true")
    args = p.parse_args()
    if args.longbench_official:
        base.load_longbench_official_eval_module(args.longbench_root)
    invalid = [x for x in args.modes if x not in SUPPORTED_MODES]
    if invalid: raise ValueError(f"Unsupported modes: {invalid}. Allowed: {SUPPORTED_MODES}")
    rows = base.load_jsonl(args.input_jsonl, limit=args.max_samples); tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    kw = {"torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32, "trust_remote_code": True};
    if torch.cuda.is_available(): kw["device_map"] = "auto"
    if args.attn_implementation != "auto": kw["attn_implementation"] = args.attn_implementation
    model = AutoModelForCausalLM.from_pretrained(args.hf_model, **kw).eval(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); scorer = None
    if args.score_mode == "model" and "recomp" in args.modes:
        score_tokenizer, scorer_model = load_scorer(args.recomp_model_path, device); scorer = (score_tokenizer, scorer_model)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True); summary = {"baseline": "recomp", "input_jsonl": args.input_jsonl, "hf_model": args.hf_model, "recomp_model_path": args.recomp_model_path, "score_mode": args.score_mode, "modes": args.modes, "default_budget_ratio": args.default_budget_ratio}
    for mode in args.modes: summary[mode] = evaluate(rows, mode, model, tokenizer, scorer, args, out / f"predictions_{mode}.jsonl", device)
    base.write_json(out / "summary.json", summary); print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
