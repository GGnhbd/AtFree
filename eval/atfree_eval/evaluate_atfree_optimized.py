#!/usr/bin/env python3
"""AtFree v7 online evaluator: full / stage1_only / stage1_then_stage2_span."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Optional, Tuple
import queue
import os
import random
import urllib.error
import urllib.request

import lightgbm as lgb
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

JsonObj = Dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(WORKSPACE_ROOT / "llmlingua") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT / "llmlingua"))

from selection.span_policy_core_atfree_optimized import SpanPolicyConfig, effective_budget_ratio, prepare_row_items, select_spans_online  # noqa: E402
from selection.span_policy_ablation import select_spans_online_ablation  # noqa: E402

try:
    from llmlingua import PromptCompressor  # type: ignore
    LLMLINGUA_IMPORT_ERROR = ""
except Exception as e:
    PromptCompressor = None
    LLMLINGUA_IMPORT_ERROR = repr(e)

DEFAULT_INPUT = ROOT / "data" / "longbench_atfree" / "qasper" / "grouped_qasper_budget1.jsonl"
DEFAULT_STAGE1_FEATURES = ""  # Supply split-specific features or embed all Stage1 fields in the grouped rows.
DEFAULT_STAGE1_MODEL = ROOT / "models" / "stage1" / "stage1_ranker_coarse_gain.txt"
DEFAULT_STAGE1_SCHEMA = ROOT / "models" / "stage1" / "stage1_ranker_coarse_gain.feature_schema.json"
DEFAULT_STAGE1_KEEP_RATIO = 0.70
DEFAULT_STAGE2_MODEL = ROOT / "models" / "stage2" / "stage2_local_span_policy_dev.txt"
DEFAULT_STAGE2_SCHEMA = ROOT / "models" / "stage2" / "stage2_local_span_policy_dev.feature_schema.json"
DEFAULT_STAGE2_POLICY_CONFIG = ROOT / "data" / "stage2" / "stage2_candidates.config.json"
DEFAULT_OUTDIR = ROOT / "outputs"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4.1-flash"
DEFAULT_DEEPSEEK_BASE_URL = "https://cn-api.tokenhub.com/v1"
DEFAULT_FINAL_BUDGET_RATIO = 1.0
SUPPORTED_MODES = ("full", "stage1_only", "stage1_then_stage2_span", "llmlingua")
DEFAULT_EVAL_MODES = ("stage1_then_stage2_span",)


def reset_runtime_diagnostics(model: Any = None) -> None:
    """Reset optional runtime diagnostics safely.

    The evaluator calls this before generation. Standard HuggingFace models do
    not provide diagnostic hooks, so this must be a safe no-op. Without this
    definition every sample is marked skipped with NameError.
    """
    if model is None:
        return
    for name in (
        "reset_runtime_diagnostics",
        "reset_run_time_diagnostics",
        "reset_snapkv_diagnostics",
        "reset_diagnostics",
    ):
        fn = getattr(model, name, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
            return


def collect_runtime_diagnostics(model: Any = None) -> JsonObj:
    """Collect optional runtime diagnostics safely.

    Returning an empty dict is correct for normal models. This function must
    never raise because its result is only merged into the per-sample record.
    """
    if model is None:
        return {}
    for name in (
        "collect_runtime_diagnostics",
        "get_runtime_diagnostics",
        "collect_snapkv_diagnostics",
        "get_snapkv_diagnostics",
        "runtime_diagnostics",
    ):
        obj = getattr(model, name, None)
        try:
            data = obj() if callable(obj) else obj
            if isinstance(data, dict):
                return dict(data)
        except Exception:
            pass
    return {}


def reset_run_time_diagnostics(model: Any = None) -> None:
    """Backward-compatible alias for older helper spelling."""
    reset_runtime_diagnostics(model)


def load_jsonl(path: str | Path, limit: int = 0) -> List[JsonObj]:
    rows: List[JsonObj] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if limit > 0 and len(rows) >= limit:
                break
            s = line.strip()
            if s:
                try:
                    rows.append(json.loads(s))
                except Exception as e:
                    raise ValueError(f"bad json {path}:{i}: {e}") from e
    return rows


def append_jsonl(path: str | Path, rows: List[JsonObj]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str | Path, obj: JsonObj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def maybe_write_parent_budget_summary(out_dir: Path, run_summary: JsonObj) -> None:
    """Write a merged per-dataset summary when output_dir is nested like ds/fb0.1.

    If the current run directory name looks like a budget folder (e.g. fb0.1),
    also write/update <parent>/summary.json that aggregates child summaries by
    budget folder name for easier reading and later table generation.
    """
    budget_name = out_dir.name
    parent = out_dir.parent
    if not parent or parent == out_dir:
        return
    if not budget_name.startswith("fb"):
        return
    merged_path = parent / "summary.json"
    merged: JsonObj = {
        "dataset": parent.name,
        "budgets": {},
    }
    if merged_path.exists():
        try:
            loaded = json.loads(merged_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged.update(loaded)
                merged.setdefault("budgets", {})
        except Exception:
            pass
    merged["dataset"] = parent.name
    merged.setdefault("budgets", {})
    merged["budgets"][budget_name] = run_summary
    write_json(merged_path, merged)

def log_event(msg: str, log_file: Optional[Path] = None) -> None:
    """Print a timestamped log line and optionally append it to a log file."""
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def mean_numeric(rows: List[JsonObj], key: str, default: float = 0.0) -> float:
    vals: List[float] = []
    for r in rows:
        if r.get("skipped", False):
            continue
        val = r.get(key)
        if isinstance(val, (int, float)) and not (math.isnan(float(val)) or math.isinf(float(val))):
            vals.append(float(val))
    return mean(vals) if vals else default


def sfloat(x: Any, d: float = 0.0) -> float:
    try:
        y = float(x)
        return d if math.isnan(y) or math.isinf(y) else y
    except Exception:
        return d


def sint(x: Any, d: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return d


def resolve_stage2_internal_budget_ratio(
    final_budget_ratio: float,
    online_stage1_enabled: bool,
    stage1_keep_ratio: float,
) -> float:
    """Convert end-to-end final budget into Stage2 internal budget ratio."""
    fb = max(0.0, float(final_budget_ratio))
    if not online_stage1_enabled:
        return min(1.0, fb)
    keep = max(1e-6, min(1.0, float(stage1_keep_ratio)))
    return min(1.0, fb / keep)


def normalize_text(x: Any) -> str:
    return "" if x is None else str(x)


def simple_tokens(text: str) -> List[str]:
    out, cur = [], []
    for ch in (text or "").lower():
        if ch.isalnum() or ch == "_":
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
                cur = []
    if cur:
        out.append("".join(cur))
    return out


def exact_match(pred: str, gold: str) -> float:
    norm = lambda s: " ".join(normalize_text(s).strip().lower().split())
    return 1.0 if norm(pred) == norm(gold) else 0.0


def token_f1(pred: str, gold: str) -> float:
    p, g = simple_tokens(pred), simple_tokens(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    cp, cg = Counter(p), Counter(g)
    common = sum((cp & cg).values())
    if common <= 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2.0 * prec * rec / max(1e-12, prec + rec)


def lcs_len(a: List[str], b: List[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(pred: str, gold: str) -> float:
    p, g = simple_tokens(pred), simple_tokens(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    lcs = lcs_len(p, g)
    if lcs <= 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(g)
    return 2.0 * prec * rec / max(1e-12, prec + rec)


def text_token_set(text: str) -> set[str]:
    return {tok for tok in simple_tokens(text) if len(tok) >= 2}


def text_signature_tokens(text: str) -> set[str]:
    toks = text_token_set(text)
    return {tok for tok in toks if len(tok) >= 4 or any(ch.isdigit() for ch in tok)}


def jaccard_set(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1.0, float(len(a | b)))


def conversation_group_id(conversation_id: Any) -> str:
    """Return the shared-document/conversation prefix for grouped QA analysis.

    Examples:
      1611.06322__test__q3 -> 1611.06322__test__
      1811.00051__test__q0 -> 1811.00051__test__

    If the id does not follow this convention, use the full id so that unrelated
    samples are not accidentally grouped.
    """
    cid = str(conversation_id or "")
    if "__test__q" in cid:
        return cid.rsplit("q", 1)[0]
    if "__q" in cid:
        return cid.rsplit("q", 1)[0]
    return cid


def ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    if n <= 0 or len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def ngram_jaccard(a: str, b: str, n: int = 2) -> float:
    sa, sb = set(ngrams(simple_tokens(a), n)), set(ngrams(simple_tokens(b), n))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def token_counter(text: str) -> Counter[str]:
    return Counter(simple_tokens(text))


def counter_cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(float(a[t]) * float(b[t]) for t in common)
    na = math.sqrt(sum(float(v) * float(v) for v in a.values()))
    nb = math.sqrt(sum(float(v) * float(v) for v in b.values()))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / max(1e-12, na * nb)


def sentence_bleu_like(candidate: str, reference: str, max_n: int = 4) -> float:
    """A lightweight BLEU-style score for pairwise self-BLEU.

    This avoids external dependencies and uses add-one smoothing. It is intended
    for relative comparison of prediction homogenization within the same
    conversation group, not as the main answer-quality metric.
    """
    cand = simple_tokens(candidate)
    ref = simple_tokens(reference)
    if not cand or not ref:
        return 0.0
    precisions: List[float] = []
    for n in range(1, max_n + 1):
        cand_ngrams = Counter(ngrams(cand, n))
        ref_ngrams = Counter(ngrams(ref, n))
        if not cand_ngrams:
            precisions.append(1.0)
            continue
        clipped = sum((cand_ngrams & ref_ngrams).values())
        total = sum(cand_ngrams.values())
        precisions.append((clipped + 1.0) / (total + 1.0))
    bp = 1.0 if len(cand) > len(ref) else math.exp(1.0 - len(ref) / max(1, len(cand)))
    return float(bp * math.exp(sum(math.log(max(p, 1e-12)) for p in precisions) / max_n))


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(float(v) for v in values)
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def compute_prediction_homogeneity(records: List[JsonObj]) -> JsonObj:
    """Compute within-conversation prediction similarity diagnostics.

    Metrics are averaged over groups with at least two non-skipped, non-empty
    predictions. Higher values indicate that different questions under the same
    source conversation/document receive more similar predictions, which is a
    useful diagnostic for query-distinguishability degradation in long-context QA.
    """
    groups: Dict[str, List[JsonObj]] = defaultdict(list)
    for r in records:
        if r.get("skipped", False):
            continue
        pred = normalize_text(r.get("prediction", "")).strip()
        if not pred:
            continue
        groups[conversation_group_id(r.get("conversation_id", ""))].append(r)

    group_stats: List[JsonObj] = []
    pair_self_bleu: List[float] = []
    pair_cosine: List[float] = []
    pair_unigram: List[float] = []
    pair_bigram: List[float] = []
    pair_trigram: List[float] = []

    for gid, rs in groups.items():
        if len(rs) < 2:
            continue
        preds = [normalize_text(r.get("prediction", "")).strip() for r in rs]
        counters = [token_counter(x) for x in preds]
        g_bleu: List[float] = []
        g_cos: List[float] = []
        g_uni: List[float] = []
        g_bi: List[float] = []
        g_tri: List[float] = []
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                # Symmetric self-BLEU: average both directions because BLEU has a brevity penalty.
                sb = 0.5 * (sentence_bleu_like(preds[i], preds[j]) + sentence_bleu_like(preds[j], preds[i]))
                cs = counter_cosine(counters[i], counters[j])
                u = ngram_jaccard(preds[i], preds[j], 1)
                b = ngram_jaccard(preds[i], preds[j], 2)
                t = ngram_jaccard(preds[i], preds[j], 3)
                g_bleu.append(sb)
                g_cos.append(cs)
                g_uni.append(u)
                g_bi.append(b)
                g_tri.append(t)
        if not g_bleu:
            continue
        pair_self_bleu.extend(g_bleu)
        pair_cosine.extend(g_cos)
        pair_unigram.extend(g_uni)
        pair_bigram.extend(g_bi)
        pair_trigram.extend(g_tri)
        group_stats.append(
            {
                "conversation_group_id": gid,
                "num_predictions": len(preds),
                "num_pairs": len(g_bleu),
                "self_bleu": mean(g_bleu),
                "cosine_similarity": mean(g_cos),
                "unigram_overlap": mean(g_uni),
                "bigram_overlap": mean(g_bi),
                "trigram_overlap": mean(g_tri),
            }
        )

    group_stats.sort(
        key=lambda x: (
            float(x.get("cosine_similarity", 0.0)),
            float(x.get("self_bleu", 0.0)),
            int(x.get("num_predictions", 0)),
        ),
        reverse=True,
    )
    return {
        "conversation_groups_with_multiple_predictions": len(group_stats),
        "prediction_pair_count": len(pair_self_bleu),
        "avg_within_conversation_self_bleu": mean(pair_self_bleu) if pair_self_bleu else 0.0,
        "avg_within_conversation_cosine_similarity": mean(pair_cosine) if pair_cosine else 0.0,
        "avg_within_conversation_unigram_overlap": mean(pair_unigram) if pair_unigram else 0.0,
        "avg_within_conversation_bigram_overlap": mean(pair_bigram) if pair_bigram else 0.0,
        "avg_within_conversation_trigram_overlap": mean(pair_trigram) if pair_trigram else 0.0,
        "top_homogeneous_groups": group_stats[:20],
    }


def load_feature_names(path: str | Path) -> List[str]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return [str(x) for x in obj.get("feature_names", [])]


def validate_checkpoint_schema(model: Any, feature_names: List[str], stage: str) -> None:
    """Check dimensions; older checkpoints use positional Column_N names."""
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError(f"{stage}: missing or duplicate feature names")
    if model.num_feature() != len(feature_names):
        raise ValueError(f"{stage}: checkpoint expects {model.num_feature()} features, schema has {len(feature_names)}")
    stored = model.feature_name()
    positional = [f"Column_{i}" for i in range(len(feature_names))]
    if stored != feature_names and stored != positional:
        raise ValueError(f"{stage}: checkpoint/schema feature order mismatch")


def key_of_item(item: JsonObj) -> Tuple[int, int]:
    return sint(item.get("order_idx", 10**9), 10**9), sint(item.get("chunk_id", 10**9), 10**9)


def feature_vector_from_item(item: JsonObj, feature_names: List[str], strict: bool = False) -> List[float]:
    vals: List[float] = []
    missing: List[str] = []
    for name in feature_names:
        if name == "_outlier_feature_len":
            raw = item.get("_outlier_feature", [])
            vals.append(float(len(raw)) if isinstance(raw, list) else 0.0)
            continue
        if name not in item:
            missing.append(name)
            vals.append(0.0)
        else:
            vals.append(sfloat(item.get(name), 0.0))
    if strict and missing:
        raise ValueError(f"Missing Stage1 features for chunk={item.get('chunk_id')}: {missing[:20]}")
    return vals


def row_source_items(row: JsonObj) -> List[JsonObj]:
    for key in ("original_items", "semantic_chunks", "all_items", "items", "remaining_items_stage1", "stage2_items"):
        arr = row.get(key)
        if isinstance(arr, list) and arr:
            return [dict(x) for x in arr]
    return []


def chunk_key(conversation_id: Any, chunk_id: Any) -> Tuple[str, int]:
    return str(conversation_id or ""), sint(chunk_id, -1)


def build_stage1_feature_map(path: str | Path) -> Dict[Tuple[str, int], JsonObj]:
    if not path or not str(path):
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Stage1 feature file not found: {p}")
    return {chunk_key(r.get("conversation_id"), r.get("chunk_id")): r for r in load_jsonl(p)}


def merge_stage1_features(item: JsonObj, feature_map: Dict[Tuple[str, int], JsonObj]) -> JsonObj:
    if not feature_map:
        return dict(item)
    feat = feature_map.get(chunk_key(item.get("conversation_id"), item.get("chunk_id")))
    if not feat:
        return dict(item)
    merged = dict(feat)
    merged.update(item)
    for k, v in feat.items():
        if k.startswith("feat_") or k == "_outlier_feature":
            merged[k] = v
    return merged


def apply_stage1_ranker_to_rows(
    rows: List[JsonObj],
    stage1_model: Any,
    stage1_feature_names: List[str],
    keep_ratio: float,
    score_field: str,
    feature_map: Optional[Dict[Tuple[str, int], JsonObj]] = None,
    strict_features: bool = False,
) -> List[JsonObj]:
    if stage1_model is None:
        return rows
    out: List[JsonObj] = []
    for row in rows:
        items = row_source_items(row)
        if not items:
            out.append(row)
            continue
        scored: List[JsonObj] = []
        vecs: List[List[float]] = []
        for item in items:
            x = merge_stage1_features(item, feature_map or {})
            scored.append(x)
            vecs.append(feature_vector_from_item(x, stage1_feature_names, strict_features))
        if vecs:
            preds = stage1_model.predict(np.asarray(vecs, dtype=np.float32), num_iteration=stage1_model.best_iteration)
            for x, pred in zip(scored, preds):
                pred_f = float(pred)
                x[score_field] = pred_f
                x["stage1_model_score"] = pred_f
        ranked = sorted(scored, key=lambda x: (-sfloat(x.get(score_field, 0.0), 0.0), key_of_item(x)))
        k = max(1, math.ceil(len(ranked) * max(0.0, min(1.0, keep_ratio))))
        selected = sorted(ranked[:k], key=key_of_item)
        base = {k0: v for k0, v in row.items() if k0 not in {"items", "remaining_items_stage1", "stage2_items"}}
        base["original_items"] = sorted(scored, key=key_of_item)
        base["items"] = selected
        base["stage1_online_applied"] = True
        base["stage1_keep_ratio"] = keep_ratio
        base["stage1_score_field"] = score_field
        base["stage1_sort_direction"] = "desc"
        base["stage1_selected_count"] = len(selected)
        base["stage1_total_count"] = len(scored)
        base["stage1_selected_chunk_ids"] = [x.get("chunk_id") for x in selected]
        out.append(base)
    return out


GROUNDING_INSTRUCTION = (
    "You are a question answering assistant.\n\n"
    "Answer the question ONLY using the provided context.\n"
    "Do NOT continue the document.\n"
    "Do NOT summarize unrelated content.\n"
    "If the answer cannot be found in the context, say \"Insufficient information.\""
)

SHORT_ANSWER_QA_INSTRUCTION = (
    "You are a question answering assistant.\n\n"
    "Answer the question ONLY using the provided context.\n"
    "Return the shortest exact answer phrase possible.\n"
    "Do NOT write an explanation, sentence, or rationale.\n"
    "If the answer is an entity, output only the entity name.\n"
    "If the answer is a number, date, or yes/no, output only that value.\n"
    "If the answer cannot be found in the context, say \"Insufficient information.\""
)

SUMMARY_QA_INSTRUCTION = (
    "You are a long-document assistant.\n\n"
    "Answer the question or summarize ONLY using the provided context.\n"
    "Produce a concise, faithful answer.\n"
    "Do NOT continue the source document.\n"
    "Do NOT add unsupported details.\n"
    "If the requested information is missing, say \"Insufficient information.\""
)

RETRIEVAL_QA_INSTRUCTION = (
    "You are a retrieval-style question answering assistant.\n\n"
    "Answer ONLY using the provided context.\n"
    "Return only the exact retrieved item, evidence string, or final answer.\n"
    "Do NOT explain your reasoning.\n"
    "Do NOT output a full sentence unless the answer itself is a sentence.\n"
    "If the answer cannot be found in the context, say \"Insufficient information.\""
)

CLASSIFICATION_QA_INSTRUCTION = (
    "You are a classification assistant.\n\n"
    "Answer ONLY using the provided context.\n"
    "Return only the final label or category name.\n"
    "Do NOT explain your reasoning.\n"
    "Do NOT output extra words beyond the label itself.\n"
    "If the answer cannot be determined from the context, say \"Insufficient information.\""
)

CODE_COMPLETION_INSTRUCTION = (
    "You are a code completion assistant.\n\n"
    "Complete the code or programming-related query using ONLY the provided context.\n"
    "Return only the missing code, identifier, API, or concise completion.\n"
    "Do NOT explain your reasoning.\n"
    "Do NOT wrap the answer in Markdown fences.\n"
    "If the completion cannot be determined from the context, say \"Insufficient information.\""
)

CHINESE_GROUNDED_QA_INSTRUCTION = (
    "你是一个中文问答助手。\n\n"
    "请只根据给定上下文回答问题。\n"
    "答案应尽量简洁，优先输出原文中的关键短语、实体、数字、日期或一句话答案。\n"
    "不要续写原文。\n"
    "不要总结无关内容。\n"
    "不要编造上下文中没有的信息。\n"
    "如果上下文中找不到答案，请回答：信息不足。"
)

LONG_BENCH_SHORT_ANSWER_DATASETS = {
    "longbench_hotpotqa",
    "longbench_2wikimqa",
    "longbench_musique",
    "longbench_triviaqa",
}
LONG_BENCH_SUMMARY_DATASETS = {
    "longbench_qmsum",
    "longbench_gov_report",
    "longbench_multi_news",
    "longbench_samsum",
    "longbench_vcsum",
}
LONG_BENCH_RETRIEVAL_DATASETS = {
    "longbench_passage_retrieval_en",
    "longbench_passage_retrieval_zh",
    "longbench_passage_count",
}
LONG_BENCH_CLASSIFICATION_DATASETS = {
    "longbench_trec",
    "longbench_lsht",
}
LONG_BENCH_CODE_DATASETS = {
    "longbench_lcc",
    "longbench_repobench-p",
}
LONG_BENCH_CHINESE_QA_DATASETS = {
    "longbench_multifieldqa_zh",
    "longbench_dureader",
}

# LongBench Official v1 Prompt Templates (from THUDM/LongBench main branch)
LONGBENCH_OFFICIAL_PROMPTS = {
    "narrativeqa": "You are given a story, which can be either a novel or a movie script, and a question. Answer the question asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "qasper": "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
    "multifieldqa_en": "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "multifieldqa_zh": "阅读以下文字并用中文简短回答：\n\n{context}\n\n现在请基于上面的文章回答下面的问题，只告诉我答案，不要输出任何其他字词。\n\n问题：{input}\n回答：",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "dureader": "请基于给定的文章回答下述问题。\n\n文章：{context}\n\n请基于上述文章回答下面的问题。\n\n问题：{input}\n回答：",
    "gov_report": "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
    "qmsum": "You are given a meeting transcript and a query containing a question or instruction. Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:",
    "multi_news": "You are given several news passages. Write a one-page summary of all news. \n\nNews:\n{context}\n\nNow, write a one-page summary of all the news.\n\nSummary:",
    "vcsum": "下面有一段会议记录，请你阅读后，写一段总结，总结会议的内容。\n会议记录：\n{context}\n\n会议总结：",
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n{context}\n{input}",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "samsum": "Summarize the dialogue into a few short sentences. The following are some examples.\n\n{context}\n\n{input}",
    "lsht": "请判断给定新闻的类别，下面是一些例子。\n\n{context}\n{input}",
    "passage_count": "There are some paragraphs below sourced from Wikipedia. Some of them may be duplicates. Please carefully read these paragraphs and determine how many unique paragraphs there are after removing duplicates. In other words, how many non-repeating paragraphs are there in total?\n\n{context}\n\nPlease enter the final count of unique paragraphs after removing duplicates. The output format should only contain the number, such as 1, 2, 3, and so on.\n\nThe final answer is: ",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is: ",
    "passage_retrieval_zh": "以下是若干段落文字，以及其中一个段落的摘要。请确定给定的摘要出自哪一段。\n\n{context}\n\n下面是一个摘要\n\n{input}\n\n请输入摘要所属段落的编号。答案格式必须是\"段落1\"，\"段落2\"等格式\n\n答案是：",
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    "repobench-p": "Please complete the code given below. \n{context}{input}Next line of code:\n"
}


# Official LongBench v1 generation lengths from THUDM/LongBench/config/dataset2maxlen.json
LONGBENCH_OFFICIAL_MAX_NEW_TOKENS = {
    "narrativeqa": 128,
    "qasper": 128,
    "multifieldqa_en": 64,
    "multifieldqa_zh": 64,
    "hotpotqa": 32,
    "2wikimqa": 32,
    "musique": 32,
    "dureader": 128,
    "gov_report": 512,
    "qmsum": 512,
    "multi_news": 512,
    "vcsum": 512,
    "trec": 64,
    "triviaqa": 32,
    "samsum": 128,
    "lsht": 64,
    "passage_count": 32,
    "passage_retrieval_en": 32,
    "passage_retrieval_zh": 32,
    "lcc": 64,
    "repobench-p": 64,
}

LONGBENCH_OFFICIAL_FIRST_LINE_DATASETS = {"trec", "triviaqa", "samsum", "lsht"}
LONGBENCH_OFFICIAL_EVAL_MODULE: Any = None
LONGBENCH_OFFICIAL_ROOT: Path | None = None


def load_longbench_official_eval_module(longbench_root: str) -> None:
    global LONGBENCH_OFFICIAL_EVAL_MODULE, LONGBENCH_OFFICIAL_ROOT
    root = Path(longbench_root).expanduser()
    eval_py = root / "eval.py"
    metrics_py = root / "metrics.py"
    if not eval_py.exists() or not metrics_py.exists():
        raise FileNotFoundError(f"LongBench v1 scorer not found at {root}; provide --longbench_root containing eval.py and metrics.py")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("longbench_official_eval_for_atfree", eval_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official LongBench scorer: {eval_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    LONGBENCH_OFFICIAL_EVAL_MODULE = module
    LONGBENCH_OFFICIAL_ROOT = root


def normalize_longbench_dataset_name(ds: Any) -> str:
    """Normalize a LongBench dataset name without corrupting *_en names.

    LongBench-E files may use names such as ``qasper_e``.  Only strip a final
    ``_e`` suffix; never use a global ``replace("_e", "")`` because that
    corrupts official names such as ``multifieldqa_en`` and
    ``passage_retrieval_en``.
    """
    name = normalize_text(ds).strip().lower()
    if name.startswith("longbench_"):
        name = name[len("longbench_"):]
    if name.endswith("_e"):
        name = name[:-2]
    return name


def require_longbench_dataset_name(row: JsonObj, fallback_dataset: str = "") -> str:
    """Resolve the dataset used for official LongBench settings.

    An explicit ``--longbench_dataset`` is authoritative because the official
    LongBench runner knows the dataset from the file currently being evaluated.
    Row metadata is used only when no explicit dataset was supplied.  This also
    prevents stale metadata copied from another subset (for example ``vcsum``)
    from silently selecting the wrong prompt and max-generation length.
    """
    explicit_ds = normalize_longbench_dataset_name(fallback_dataset) if fallback_dataset else ""
    row_ds = _resolve_dataset_name(row)
    ds = explicit_ds or row_ds
    if ds not in LONGBENCH_OFFICIAL_PROMPTS:
        raise ValueError(
            "LongBench official mode requires a valid dataset name. Pass "
            "--longbench_dataset or provide dataset_name/task_group/category/dataset "
            "in every row. "
            f"explicit_dataset={explicit_ds!r}, row_dataset={row_ds!r}, "
            f"conversation_id={row.get('conversation_id', '')!r}."
        )
    return ds


def longbench_official_max_new_tokens_for(ds: str) -> int:
    ds = normalize_longbench_dataset_name(ds)
    if ds not in LONGBENCH_OFFICIAL_MAX_NEW_TOKENS:
        raise ValueError(f"No official LongBench max_new_tokens for dataset={ds!r}")
    return int(LONGBENCH_OFFICIAL_MAX_NEW_TOKENS[ds])


def truncate_prompt_middle_official(prompt: str, tokenizer: Any, max_length: int) -> Tuple[str, int, int, bool]:
    """LongBench official pred.py truncation: after formatting the full prompt, keep half from both ends."""
    ids = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
    before = int(ids.shape[0])
    if max_length <= 0 or before <= max_length:
        return prompt, before, before, False
    half = int(max_length / 2)
    # Mirrors THUDM/LongBench pred.py exactly: first half + last half.
    new_prompt = tokenizer.decode(ids[:half], skip_special_tokens=True) + tokenizer.decode(ids[-half:], skip_special_tokens=True)
    after = token_count(new_prompt, tokenizer)
    return new_prompt, before, after, True


def longbench_official_postprocess_prediction(pred: str, dataset: str) -> str:
    """Official eval.py applies first-line post-processing for these four datasets."""
    s = normalize_text(pred)
    if normalize_longbench_dataset_name(dataset) in LONGBENCH_OFFICIAL_FIRST_LINE_DATASETS:
        s = s.lstrip("\n").split("\n")[0]
    return s


def longbench_official_score(pred: str, refs: List[str], dataset: str, all_classes: Any = None) -> float | None:
    ds = normalize_longbench_dataset_name(dataset)
    if LONGBENCH_OFFICIAL_EVAL_MODULE is None:
        return None
    metric_map = getattr(LONGBENCH_OFFICIAL_EVAL_MODULE, "dataset2metric", {})
    if ds not in metric_map:
        return None
    metric = metric_map[ds]
    pred_eval = longbench_official_postprocess_prediction(pred, ds)
    best = 0.0
    for gold in refs:
        try:
            best = max(best, float(metric(pred_eval, gold, all_classes=all_classes)))
        except TypeError:
            best = max(best, float(metric(pred_eval, gold)))
    return 100.0 * best



def _resolve_dataset_name(row: JsonObj) -> str:
    """Resolve the LongBench dataset/subset name from a row.

    Checks multiple candidate fields in priority order:
    'dataset_name' > 'task_group' > 'category' > 'dataset'
    Strips any 'longbench_' prefix before returning the short name.
    """
    raw = (
        row.get("dataset_name")
        or row.get("task_group")
        or row.get("category")
        or row.get("dataset")
        or ""
    )
    ds = normalize_text(raw).strip().lower()
    return ds.replace("longbench_", "")


def resolve_prompt_template(row: JsonObj, prompt_template: str) -> str:
    if prompt_template not in ("auto_longbench", "longbench_official"):
        return prompt_template
    ds_short = _resolve_dataset_name(row)
    ds_full = f"longbench_{ds_short}"

    if prompt_template == "longbench_official":
        if ds_short in LONGBENCH_OFFICIAL_PROMPTS:
            return f"longbench_official_{ds_short}"
        # Strict official mode must not silently fall back to a non-official prompt.
        raise ValueError(
            "prompt_template=longbench_official requires a valid LongBench dataset name "
            "in dataset_name/task_group/category/dataset or --longbench_dataset. "
            f"Got {ds_short!r}."
        )

    # auto_longbench routing
    if ds_full in LONG_BENCH_CHINESE_QA_DATASETS:
        return "chinese_grounded_qa"
    if ds_full in LONG_BENCH_SHORT_ANSWER_DATASETS:
        return "short_answer_qa"
    if ds_full in LONG_BENCH_SUMMARY_DATASETS:
        return "summary_qa"
    if ds_full in LONG_BENCH_RETRIEVAL_DATASETS:
        return "retrieval_qa"
    if ds_full in LONG_BENCH_CLASSIFICATION_DATASETS:
        return "classification_qa"
    if ds_full in LONG_BENCH_CODE_DATASETS:
        return "code_completion"
    return "grounded_qa"


def prompt_fixed_parts(cleaned_prompt_text: str, question: str, prompt_template: str = "grounded_qa") -> Tuple[str, str]:
    """Return fixed text before and after the variable context.

    grounded_qa yields:
      instruction + Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n
    short_answer_qa keeps the same structure but explicitly requests the
    shortest exact answer phrase, which is better aligned with short-answer
    LongBench QA subsets such as HotpotQA, 2WikiMQA, MuSiQue, and TriviaQA.

    summary_qa / retrieval_qa / classification_qa are task-specific variants
    used by the auto_longbench router.
    
    longbench_official_* variants use the exact official LongBench v1 prompt templates.

    This keeps the query close to the generation point and provides an explicit
    answer anchor while preserving a legacy option for ablations.
    """
    q = normalize_text(question).strip()
    
    if prompt_template.startswith("longbench_official_"):
        ds_name = prompt_template.replace("longbench_official_", "")
        if ds_name in LONGBENCH_OFFICIAL_PROMPTS:
            template = LONGBENCH_OFFICIAL_PROMPTS[ds_name]
            parts = template.split("{context}")
            if len(parts) == 2:
                prefix = parts[0]
                suffix_with_input = parts[1]
                if "{input}" in suffix_with_input:
                    suffix_parts = suffix_with_input.split("{input}")
                    if len(suffix_parts) == 2:
                        return prefix, suffix_parts[0] + q + suffix_parts[1]
                    return prefix, suffix_with_input.replace("{input}", q)
                return prefix, suffix_with_input
            return "", template.replace("{context}", "").replace("{input}", q)
        return "", ""
    
    if prompt_template == "legacy":
        return "Context:\n", f"\n\nQuestion:\n{q}\n\nAnswer:\n" if q else "\n\nAnswer:\n"
    if prompt_template == "short_answer_qa":
        instruction = SHORT_ANSWER_QA_INSTRUCTION
    elif prompt_template == "summary_qa":
        instruction = SUMMARY_QA_INSTRUCTION
    elif prompt_template == "retrieval_qa":
        instruction = RETRIEVAL_QA_INSTRUCTION
    elif prompt_template == "classification_qa":
        instruction = CLASSIFICATION_QA_INSTRUCTION
    elif prompt_template == "code_completion":
        instruction = CODE_COMPLETION_INSTRUCTION
    elif prompt_template == "chinese_grounded_qa":
        instruction = CHINESE_GROUNDED_QA_INSTRUCTION
    else:
        instruction = GROUNDING_INSTRUCTION
    return (
        instruction + "\n\nContext:\n",
        f"\n\nQuestion:\n{q}\n\nAnswer:\n" if q else "\n\nAnswer:\n",
    )


def build_qa_prompt(question: str, context_text: str, prompt_template: str = "grounded_qa", source_text: str = "") -> str:
    prefix, suffix = prompt_fixed_parts(source_text, question, prompt_template)
    return prefix + normalize_text(context_text).strip() + suffix


def clean_generated_answer(pred: str) -> str:
    """Conservative post-processing for generation artifacts.

    We only remove a leading answer label sometimes emitted by instruction-tuned
    models. We do not delete arbitrary text before a later 'Answer:' marker,
    because doing so could hide a true continuation failure and bias evaluation.
    """
    s = normalize_text(pred).strip()
    for marker in ("Answer:", "答案：", "答案:"):
        if s.startswith(marker):
            return s[len(marker):].strip()
    return s


def recover_question(row: JsonObj) -> str:
    q = normalize_text(row.get("question", "")).strip()
    if q:
        return q
    text = normalize_text(row.get("cleaned_prompt_text", ""))
    marker = "\n\nContext:\n"
    if text.startswith("Question:") and marker in text:
        return text[len("Question:") : text.index(marker)].strip()
    return ""


def recover_target_text(row: JsonObj) -> str:
    refs = recover_target_texts(row)
    return refs[0] if refs else ""


def recover_target_texts(row: JsonObj) -> List[str]:
    out: List[str] = []
    answers = row.get("answers")
    if isinstance(answers, list):
        out.extend(normalize_text(x).strip() for x in answers if normalize_text(x).strip())
    for key in ("target_text", "recovered_target_text"):
        txt = normalize_text(row.get(key)).strip()
        if txt:
            out.append(txt)
    deduped: List[str] = []
    seen = set()
    for txt in out:
        sig = " ".join(txt.lower().split())
        if sig and sig not in seen:
            seen.add(sig)
            deduped.append(txt)
    return deduped


def best_reference_scores(pred: str, refs: List[str]) -> Tuple[float, float, float, str]:
    if not refs:
        return 0.0, 0.0, 0.0, ""
    best_em = 0.0
    best_f1 = -1.0
    best_rouge = 0.0
    best_ref = refs[0]
    for ref in refs:
        em = exact_match(pred, ref)
        f1 = token_f1(pred, ref)
        rouge = rouge_l_f1(pred, ref)
        if (f1, rouge, em) > (best_f1, best_rouge, best_em):
            best_em, best_f1, best_rouge, best_ref = em, f1, rouge, ref
    return best_em, max(0.0, best_f1), best_rouge, best_ref


def recover_selection_text(row: JsonObj, item: JsonObj) -> str:
    for key in ("selection_text", "text", "chunk_text"):
        txt = normalize_text(item.get(key, "")).strip()
        if txt:
            return txt
    chunk_id = sint(item.get("chunk_id", -1), -1)
    if chunk_id >= 0:
        for chunk in row.get("semantic_chunks", []) or row.get("items", []) or []:
            if sint(chunk.get("chunk_id", -1), -1) == chunk_id:
                chunk_text = normalize_text(chunk.get("text", "")).strip()
                if chunk_text:
                    return chunk_text
    prompt = normalize_text(row.get("cleaned_prompt_text", ""))
    marker = "\n\nContext:\n"
    if marker in prompt:
        prompt = prompt.split(marker, 1)[1]
    start_char = sint(item.get("start_char", -1), -1)
    end_char = sint(item.get("end_char", -1), -1)
    if 0 <= start_char < end_char <= len(prompt):
        return prompt[start_char:end_char]
    context = normalize_text(row.get("context", ""))
    if 0 <= start_char < end_char <= len(context):
        return context[start_char:end_char]
    return ""


def token_count(text: str, tokenizer: Any) -> int:
    return len(tokenizer(text or "", add_special_tokens=False)["input_ids"])


def stage1_items(row: JsonObj) -> List[JsonObj]:
    for key in ("remaining_items_stage1", "items", "stage2_items", "semantic_chunks"):
        arr = row.get(key)
        if isinstance(arr, list) and arr:
            return [dict(x) for x in arr]
    return []


def prepare_items(row: JsonObj, mode: str, tokenizer: Any) -> List[JsonObj]:
    items = prepare_row_items(row, selection_text_fn=lambda r, it: recover_selection_text(r, it), allow_oracle_signals=False)
    if mode == "full" and not items:
        items = [dict(x) for x in (row.get("original_items") or [])]
        items = prepare_row_items({"items": items}, selection_text_fn=lambda r, it: recover_selection_text(row, it), allow_oracle_signals=False)
    for it in items:
        txt = normalize_text(it.get("_selection_text", "")).strip()
        tc = token_count(txt, tokenizer) if txt else 0
        it["_text_token_cost"] = tc
        if tc > 0:
            it["token_cost"] = float(tc)
            it["_cost"] = float(tc)
        it["_token_set"] = text_token_set(txt)
        it["_signature_tokens"] = text_signature_tokens(txt)
    return items


def truncate_context_to_budget(prefix: str, context_text: str, tokenizer: Any, max_prompt_tokens: int) -> str:
    if max_prompt_tokens <= 0:
        return context_text
    prefix_ids = tokenizer(prefix or "", add_special_tokens=False)["input_ids"]
    ctx_ids = tokenizer(context_text or "", add_special_tokens=False)["input_ids"]
    remain = max(0, max_prompt_tokens - len(prefix_ids))
    if len(ctx_ids) <= remain:
        return context_text
    return tokenizer.decode(ctx_ids[:remain], skip_special_tokens=True)


def truncate_context_to_budget_with_suffix(
    prefix: str,
    context_text: str,
    suffix: str,
    tokenizer: Any,
    max_prompt_tokens: int,
) -> str:
    """Token-truncate only context while preserving fixed prefix/suffix budget."""
    if max_prompt_tokens <= 0:
        return context_text
    prefix_ids = tokenizer(prefix or "", add_special_tokens=False)["input_ids"]
    suffix_ids = tokenizer(suffix or "", add_special_tokens=False)["input_ids"]
    ctx_ids = tokenizer(context_text or "", add_special_tokens=False)["input_ids"]
    remain = max(0, max_prompt_tokens - len(prefix_ids) - len(suffix_ids))
    if len(ctx_ids) <= remain:
        return context_text
    return tokenizer.decode(ctx_ids[:remain], skip_special_tokens=True)


def truncate_prompt_to_budget(prompt: str, tokenizer: Any, max_prompt_tokens: int) -> str:
    """Token-level safety truncation for a fully built prompt.

    This is a last-resort guard used before generation or during OOM retry.
    Mode-specific truncation is still handled earlier in select_context(), where
    possible. Keeping this function separate makes every truncation auditable via
    per-sample JSONL fields.
    """
    if max_prompt_tokens <= 0:
        return prompt
    ids = tokenizer(prompt or "", add_special_tokens=False)["input_ids"]
    if len(ids) <= max_prompt_tokens:
        return prompt
    return tokenizer.decode(ids[:max_prompt_tokens], skip_special_tokens=True)


def estimate_source_prompt_tokens(row: JsonObj, tokenizer: Any) -> int:
    """Estimate the raw source prompt length before any mode-specific compression.

    This is used only for diagnostics/truncation reporting. It does not change
    the actual prompt that is sent to the model.
    """
    raw = normalize_text(row.get("cleaned_prompt_text", "")).strip()
    if raw:
        return token_count(raw, tokenizer)
    return 0


def is_oom_error(error_text: str) -> bool:
    s = (error_text or "").lower()
    return "outofmemoryerror" in s or "cuda out of memory" in s or "out of memory" in s


def fit_keyed_texts_to_prompt_budget(
    prefix: str,
    keyed_texts: List[Tuple[Tuple[int, int], str]],
    tokenizer: Any,
    max_prompt_tokens: int,
    suffix: str = "",
) -> Tuple[str, List[Tuple[int, int]], int]:
    if max_prompt_tokens <= 0:
        selected = [(key, normalize_text(raw_txt).strip()) for key, raw_txt in keyed_texts]
        selected = [(key, txt) for key, txt in selected if txt]
        return "\n\n".join(txt for _, txt in selected), [key for key, _ in selected], 0

    prefix_tokens = token_count(prefix, tokenizer)
    suffix_tokens = token_count(suffix, tokenizer) if suffix else 0
    remain = max(0, max_prompt_tokens - prefix_tokens - suffix_tokens)
    if remain <= 0:
        return "", [], 0

    selected_texts: List[str] = []
    kept_keys: List[Tuple[int, int]] = []
    used = 0
    for key, raw_txt in keyed_texts:
        txt = normalize_text(raw_txt).strip()
        if not txt:
            continue
        chunk_cost = token_count(txt, tokenizer)
        sep_cost = 2 if selected_texts else 0
        add_cost = sep_cost + chunk_cost
        if selected_texts and used + add_cost > remain:
            break
        if not selected_texts and add_cost > remain:
            trimmed = truncate_context_to_budget(prefix, txt, tokenizer, max_prompt_tokens).strip()
            if trimmed:
                return trimmed, [key], max(0, token_count(prefix + trimmed, tokenizer) - prefix_tokens)
            return "", [], 0
        selected_texts.append(txt)
        kept_keys.append(key)
        used += add_cost
    joined = "\n\n".join(selected_texts)
    return joined, kept_keys, max(0, token_count(prefix + joined, tokenizer) - prefix_tokens)


def build_llmlingua_compressor(
    model_name: str,
    use_llmlingua2: bool = False,
    llmlingua_repo: str = "",
    llmlingua_device: str = "auto",
) -> Any:
    global PromptCompressor, LLMLINGUA_IMPORT_ERROR
    if llmlingua_repo:
        repo_path = str(Path(llmlingua_repo).expanduser().resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
    if PromptCompressor is None:
        try:
            from llmlingua import PromptCompressor as _PromptCompressor  # type: ignore
            PromptCompressor = _PromptCompressor
            LLMLINGUA_IMPORT_ERROR = ""
        except Exception as e:
            LLMLINGUA_IMPORT_ERROR = repr(e)
            raise ImportError(
                "LLMLingua is not available. Add the local repo with --llmlingua_repo "
                "or install it in the active environment. "
                f"Last import error: {LLMLINGUA_IMPORT_ERROR}"
            ) from e
    if llmlingua_device == "auto":
        device_map = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_map = llmlingua_device
    model_config = {"trust_remote_code": True}
    model_config["torch_dtype"] = torch.float16 if device_map == "cuda" else torch.float32
    return PromptCompressor(
        model_name=model_name,
        device_map=device_map,
        model_config=model_config,
        use_llmlingua2=use_llmlingua2,
    )


def compress_context_with_llmlingua(
    compressor: Any,
    context_text: str,
    question: str,
    target_context_tokens: int,
) -> Tuple[str, JsonObj]:
    raw_context = normalize_text(context_text).strip()
    if not raw_context or target_context_tokens <= 0:
        return raw_context, {
            "llmlingua_origin_tokens": 0,
            "llmlingua_compressed_tokens": 0,
            "llmlingua_ratio": 1.0,
        }
    common_kwargs = {
        "target_token": float(target_context_tokens),
        "use_context_level_filter": True,
        "use_token_level_filter": True,
        "use_sentence_level_filter": False,
    }
    if getattr(compressor, "use_llmlingua2", False):
        res = compressor.compress_prompt(
            [raw_context],
            question=normalize_text(question).strip(),
            force_tokens=["\n", ".", "?", "!", ":"],
            drop_consecutive=False,
            force_reserve_digit=True,
            **common_kwargs,
        )
    else:
        res = compressor.compress_prompt(
            [raw_context],
            question=normalize_text(question).strip(),
            condition_in_question="after_condition",
            reorder_context="sort",
            dynamic_context_compression_ratio=0.4,
            condition_compare=True,
            context_budget="+100",
            rank_method="longllmlingua",
            concate_question=False,
            add_instruction=False,
            **common_kwargs,
        )
    compressed = normalize_text(res.get("compressed_prompt", "")).strip()
    if not compressed:
        compressed = raw_context
    origin_tokens = sint(res.get("origin_tokens", 0), 0)
    compressed_tokens = sint(res.get("compressed_tokens", 0), 0)
    ratio_val = res.get("ratio", 1.0)
    try:
        ratio = float(ratio_val)
    except Exception:
        ratio = 1.0
    return compressed, {
        "llmlingua_origin_tokens": origin_tokens,
        "llmlingua_compressed_tokens": compressed_tokens,
        "llmlingua_ratio": ratio,
    }


def resolve_execution_profile(
    cfg: SpanPolicyConfig,
    longbench_dataset: str,
    model_name: str,
) -> str:
    dataset = normalize_longbench_dataset_name(longbench_dataset)
    normalized_model = normalize_text(model_name).lower()
    if (
        cfg.profile_routing_enabled
        and cfg.llama_2wikimqa_execution_profile == "lightweight_stage2"
        and dataset == "2wikimqa"
        and "llama-3.1-8b" in normalized_model
    ):
        return "lightweight_stage2"
    return "greedy_evidence_composition"


def select_context(
    row: JsonObj,
    items: List[JsonObj],
    tokenizer: Any,
    mode: str,
    full_max_prompt_tokens: int,
    stage2_model: Any,
    feature_names: List[str],
    final_budget_ratio: float,
    effective_stage2_budget_ratio: float,
    stage2_span_budget_scale: float,
    span_cfg: SpanPolicyConfig,
    prompt_template: str = "grounded_qa",
    stage2_fallback_action: str = "stage1",
    llmlingua_compressor: Any = None,
    longbench_dataset: str = "",
    longbench_official_mode: bool = False,
    model_name: str = "",
) -> Tuple[str, int, int, bool, JsonObj]:
    prompt_text = normalize_text(row.get("cleaned_prompt_text", "")).strip()
    question = recover_question(row)
    if longbench_official_mode and longbench_dataset:
        effective_prompt_template = f"longbench_official_{normalize_longbench_dataset_name(longbench_dataset)}"
    else:
        effective_prompt_template = resolve_prompt_template(row, prompt_template)
    prefix, suffix = prompt_fixed_parts(prompt_text, question, effective_prompt_template)
    fixed_tokens = token_count(prefix + suffix, tokenizer)

    if mode == "full":
        marker = "\n\nContext:\n"
        if marker in prompt_text:
            _, ctx = prompt_text.split(marker, 1)
        else:
            ctx = normalize_text(row.get("context", "")).strip() or prompt_text
        if full_max_prompt_tokens > 0 and not longbench_official_mode:
            ctx = truncate_context_to_budget_with_suffix(prefix, ctx, suffix, tokenizer, full_max_prompt_tokens)
        final_prompt = prefix + ctx + suffix
        return ctx, sint(row.get("original_chunk_count", len(items)), len(items)), token_count(final_prompt, tokenizer), False, {}

    if mode == "stage1_only":
        keyed = [
            ((sint(it.get("chunk_id", -1), -1), sint(it.get("order_idx", -1), -1)), normalize_text(it.get("_selection_text", "")).strip())
            for it in items
            if normalize_text(it.get("_selection_text", "")).strip()
        ]
        cap = full_max_prompt_tokens if full_max_prompt_tokens > 0 else 0
        trimmed, kept_keys, ctx_tokens = fit_keyed_texts_to_prompt_budget(prefix, keyed, tokenizer, cap, suffix=suffix)
        return trimmed, len(kept_keys), ctx_tokens, False, {}

    if mode == "llmlingua":
        marker = "\n\nContext:\n"
        if marker in prompt_text:
            _, ctx = prompt_text.split(marker, 1)
        else:
            ctx = normalize_text(row.get("context", "")).strip() or prompt_text
        cap = full_max_prompt_tokens if full_max_prompt_tokens > 0 else 0
        target_context_tokens = max(1, cap - fixed_tokens) if cap > 0 else token_count(ctx, tokenizer)
        ratio = max(0.0, float(final_budget_ratio)) * max(0.0, float(stage2_span_budget_scale))
        target_context_tokens = max(1, int(round(target_context_tokens * ratio)))
        if llmlingua_compressor is None:
            raise ValueError("mode=llmlingua requires an initialized llmlingua_compressor")
        compressed_ctx, diag = compress_context_with_llmlingua(llmlingua_compressor, ctx, question, target_context_tokens)
        final_prompt = prefix + compressed_ctx + suffix
        return compressed_ctx, 1 if compressed_ctx else 0, token_count(final_prompt, tokenizer), False, diag

    ratio = max(0.0, float(effective_stage2_budget_ratio))
    # Preserve every Stage2 policy parameter loaded from config.  The earlier
    # evaluator reconstructed SpanPolicyConfig manually and silently dropped
    # advanced online controls such as adaptive shortlist, diversity bonuses,
    # and fallback disabling.
    eff_cfg = copy.deepcopy(span_cfg)
    eff_cfg.budget_ratio = ratio
    eff_cfg.disable_online_fallback = True
    prompt_cap = full_max_prompt_tokens if full_max_prompt_tokens > 0 else 0
    selector_row = row
    if longbench_dataset:
        selector_row = dict(row)
        selector_row.setdefault("longbench_subset", normalize_longbench_dataset_name(longbench_dataset))
        selector_row.setdefault("dataset_name", f"longbench_{normalize_longbench_dataset_name(longbench_dataset)}")
    execution_profile = resolve_execution_profile(eff_cfg, longbench_dataset, model_name)
    if execution_profile == "lightweight_stage2":
        eff_cfg.ablation_mode = "stage1_then_stage2"
        eff_cfg.latency_profile_enabled = False
    _select_fn = select_spans_online_ablation if getattr(eff_cfg, "ablation_mode", "") else select_spans_online
    selected, diag = _select_fn(
        items,
        feature_names,
        stage2_model,
        eff_cfg,
        budget_scale=1.0,
        prompt_cap_tokens=prompt_cap,
        prefix_tokens=fixed_tokens,
        row=selector_row,
    )

    diag["execution_profile"] = execution_profile
    diag["execution_profile_reason"] = (
        "configured_llama_2wikimqa_lightweight_profile"
        if execution_profile == "lightweight_stage2"
        else "default_greedy_evidence_composition"
    )

    selected = augment_narrativeqa_contiguous_fallback(
        items,
        selected,
        diag,
        eff_cfg,
        longbench_dataset,
    )

    # Strict-budget evaluation does not replace Stage2 output with a Stage1-only
    # context. NarrativeQA may append bounded adjacent evidence under its
    # explicit configuration, while all other selections remain unchanged.
    if diag.get("span_fallback_candidate", False):
        diag["stage2_fallback_action"] = "use_selected"

    # V1/V2 ablation: preserve score-ranked order, no dedup, no reorder.
    # Each selected span is already a single chunk (_chunk_as_span), so no
    # expansion needed. Concatenate texts in selection order (score descending).
    _abl_mode = getattr(eff_cfg, "ablation_mode", "")
    if _abl_mode in ("stage1_only", "ranker_only"):
        keyed_abl: List[Tuple[Tuple[int, int], str]] = []
        for rank, sp in enumerate(selected):
            for it in sp.get("items", [sp]):
                txt = normalize_text(it.get("_selection_text", "")).strip()
                if txt:
                    keyed_abl.append(((rank, 0), txt))
        cap = full_max_prompt_tokens if full_max_prompt_tokens > 0 else 0
        trimmed, kept_keys, ctx_tokens = fit_keyed_texts_to_prompt_budget(
            prefix, keyed_abl, tokenizer, cap, suffix=suffix)
        diag["span_posttrim_kept_chunks"] = len(kept_keys)
        return trimmed, len(kept_keys), ctx_tokens, False, diag

    ordered_spans = sorted(
        selected,
        key=lambda sp: (sint(sp.get("order_start", 10**9), 10**9), sint(sp.get("order_end", 10**9), 10**9)),
    )
    keyed: List[Tuple[Tuple[int, int], str]] = []
    seen: set[Tuple[int, int]] = set()
    for sp in ordered_spans:
        for it in sp.get("items", []):
            key = (sint(it.get("chunk_id", -1), -1), sint(it.get("order_idx", -1), -1))
            if key in seen:
                continue
            seen.add(key)
            txt = normalize_text(it.get("_selection_text", "")).strip()
            if txt:
                keyed.append((key, txt))
    cap = full_max_prompt_tokens if full_max_prompt_tokens > 0 else 0
    trimmed, kept_keys, ctx_tokens = fit_keyed_texts_to_prompt_budget(prefix, keyed, tokenizer, cap, suffix=suffix)
    diag["span_posttrim_kept_chunks"] = len(kept_keys)
    return trimmed, len(kept_keys), ctx_tokens, False, diag


def augment_narrativeqa_contiguous_fallback(
    items: List[JsonObj],
    selected: List[JsonObj],
    diag: JsonObj,
    cfg: SpanPolicyConfig,
    longbench_dataset: str,
) -> List[JsonObj]:
    ds = normalize_longbench_dataset_name(longbench_dataset)
    initial_ratio = float(diag.get("span_selected_token_ratio", 0.0) or 0.0)
    trigger_ratio = cfg.narrativeqa_contiguous_fallback_trigger_ratio
    if trigger_ratio <= 0.0:
        trigger_ratio = cfg.fallback_min_selected_token_ratio
    target_ratio = cfg.narrativeqa_contiguous_fallback_target_ratio
    selected_count = int(diag.get("span_selected_count", len(selected)) or 0)
    max_steps = int(diag.get("span_max_steps_per_conversation", 0) or 0)
    total_cost = sum(float(it.get("token_cost", it.get("_cost", 0.0)) or 0.0) for it in items)
    eligible = (
        ds == "narrativeqa"
        and cfg.narrativeqa_contiguous_fallback_enabled
        and target_ratio > initial_ratio
        and bool(diag.get("span_fallback_candidate", False))
        and max_steps > 0
        and selected_count >= max_steps
        and initial_ratio < trigger_ratio
        and total_cost > 0.0
    )
    diag.update({
        "span_narrativeqa_contiguous_fallback_enabled": bool(cfg.narrativeqa_contiguous_fallback_enabled),
        "span_narrativeqa_contiguous_fallback_eligible": bool(eligible),
        "span_narrativeqa_contiguous_fallback_used": False,
        "span_narrativeqa_contiguous_fallback_initial_ratio": initial_ratio,
        "span_narrativeqa_contiguous_fallback_target_ratio": target_ratio,
        "span_narrativeqa_contiguous_fallback_added_chunks": 0,
    })
    if not eligible:
        return selected

    selected_indices = {
        int(it.get("order_idx", -1))
        for sp in selected
        for it in sp.get("items", [])
        if int(it.get("order_idx", -1)) >= 0
    }
    if not selected_indices:
        return selected
    indexed_items = {int(it.get("order_idx", -1)): it for it in items if int(it.get("order_idx", -1)) >= 0}
    target_cost = min(total_cost, target_ratio * total_cost)
    current_cost = sum(float(indexed_items[idx].get("token_cost", indexed_items[idx].get("_cost", 0.0)) or 0.0) for idx in selected_indices if idx in indexed_items)
    candidates: List[Tuple[int, float, int, JsonObj]] = []
    for idx, it in indexed_items.items():
        if idx in selected_indices:
            continue
        distance = min(abs(idx - chosen_idx) for chosen_idx in selected_indices)
        score = float(it.get("stage1_score", 0.0) or 0.0)
        candidates.append((distance, -score, idx, it))
    candidates.sort()
    added: List[JsonObj] = []
    for _, _, idx, it in candidates:
        if current_cost >= target_cost:
            break
        cost = float(it.get("token_cost", it.get("_cost", 0.0)) or 0.0)
        if cost <= 0.0:
            continue
        selected_indices.add(idx)
        current_cost += cost
        added.append({"items": [dict(it)], "order_start": idx, "order_end": idx, "token_cost": cost})
    final_ratio = current_cost / total_cost
    diag.update({
        "span_narrativeqa_contiguous_fallback_used": bool(added),
        "span_narrativeqa_contiguous_fallback_final_ratio": final_ratio,
        "span_narrativeqa_contiguous_fallback_added_chunks": len(added),
    })
    return selected + added


def build_final_prompt(row: JsonObj, context_text: str, mode: str, prompt_template: str = "grounded_qa", longbench_dataset: str = "") -> str:
    source_text = normalize_text(row.get("cleaned_prompt_text", "")).strip()
    if prompt_template == "longbench_official" and longbench_dataset:
        effective_prompt_template = f"longbench_official_{normalize_longbench_dataset_name(longbench_dataset)}"
    else:
        effective_prompt_template = resolve_prompt_template(row, prompt_template)
    return build_qa_prompt(recover_question(row), context_text, prompt_template=effective_prompt_template, source_text=source_text)


class ApiTokenizerOutput:
    """Minimal tokenizer output compatible with dict, attribute, and tensor-like access."""
    def __init__(self, input_ids: List[int]):
        self.input_ids = input_ids
        self.data = {"input_ids": input_ids}
    
    def __getitem__(self, key: str) -> Any:
        return self.data[key]
    
    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)
    
    def items(self) -> Any:
        return self.data.items()


class ApiTokenizerTensorOutput:
    """Tensor-like output for ApiTokenizer when return_tensors='pt' is requested."""
    def __init__(self, input_ids: List[int]):
        self._input_ids = input_ids
        self.shape = (1, len(input_ids))  # Simulate batch_size=1
    
    def to(self, device: Any) -> "ApiTokenizerTensorOutput":
        return self  # No-op for API mode
    
    def __getitem__(self, idx: Any) -> Any:
        if idx == 0:
            # Return a 1D tensor-like object when accessing batch[0]
            return ApiTokenizer1DTensor(self._input_ids)
        return self


class ApiTokenizer1DTensor:
    """1D tensor-like object for single batch item."""
    def __init__(self, input_ids: List[int]):
        self._input_ids = input_ids
        self.shape = (len(input_ids),)  # 1D shape
    
    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, slice):
            return self._input_ids[idx]
        return self._input_ids[idx]
    
    def __len__(self) -> int:
        return len(self._input_ids)


class ApiTokenizerTensorDict:
    """Dict-like container for tensor outputs."""
    def __init__(self, input_ids: List[int]):
        self._input_ids_tensor = ApiTokenizerTensorOutput(input_ids)
        self._data = {"input_ids": self._input_ids_tensor, "attention_mask": self._input_ids_tensor}
    
    @property
    def input_ids(self) -> ApiTokenizerTensorOutput:
        return self._input_ids_tensor
    
    def __getitem__(self, key: str) -> ApiTokenizerTensorOutput:
        return self._data.get(key, self._input_ids_tensor)
    
    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)
    
    def items(self) -> Any:
        return self._data.items()


class ApiTokenizer:
    """Small tokenizer facade used for budgeting when generation is remote."""

    eos_token_id = None
    pad_token_id = None
    eos_token = ""
    pad_token = ""

    def __call__(self, text: str, *args: Any, **kwargs: Any) -> Any:
        # A conservative approximation is sufficient for prompt budgeting; the
        # provider remains authoritative for billed token usage.
        count = max(0, len(normalize_text(text)) // 4)
        return_tensors = kwargs.get("return_tensors", None)
        if return_tensors == "pt":
            return ApiTokenizerTensorDict(list(range(count)))
        return ApiTokenizerOutput(list(range(count)))

    def encode(self, text: str, *args: Any, **kwargs: Any) -> List[int]:
        count = max(0, len(normalize_text(text)) // 4)
        return list(range(count))
    
    def decode(self, token_ids: Any, *args: Any, **kwargs: Any) -> str:
        # Rough reverse approximation: 4 chars per token
        if isinstance(token_ids, (list, tuple)):
            return "x" * (len(token_ids) * 4)
        if hasattr(token_ids, "__len__"):
            return "x" * (len(token_ids) * 4)
        return ""

    def apply_chat_template(self, messages: List[JsonObj], **kwargs: Any) -> str:
        return "\n\n".join(normalize_text(m.get("content", "")) for m in messages)


class DeepSeekApiClient:
    def __init__(self, api_key: str, model: str, base_url: str, timeout_s: float = 600.0, max_retries: int = 3) -> None:
        if not api_key:
            raise ValueError("DeepSeek API key is required; set DEEPSEEK_API_KEY or --deepseek_api_key")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = max(1.0, float(timeout_s))
        self.max_retries = max(0, int(max_retries))
        # Detect API format: OpenAI-compatible vs Anthropic-compatible
        self.use_anthropic_format = "tokenhub" in base_url.lower() or "anthropic" in base_url.lower()

    def generate(self, prompt: str, max_new_tokens: int, temperature: float) -> Tuple[str, float, str]:
        if self.use_anthropic_format:
            # Anthropic Messages API format (used by TokenHub)
            endpoint = f"{self.base_url}/messages"
            payload = {
                "model": self.model,
                "max_tokens": int(max_new_tokens),
                "messages": [{"role": "user", "content": prompt}],
            }
            if temperature > 0:
                payload["temperature"] = max(0.0, float(temperature))
        else:
            # OpenAI Chat Completions API format
            endpoint = f"{self.base_url}/chat/completions"
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": int(max_new_tokens),
                "temperature": max(0.0, float(temperature)),
                "stream": False,
            }
        
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        last_error = ""
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    body = json.loads(response.read().decode("utf-8"))
                
                # DEBUG: Log raw response for first request
                if attempt == 0:
                    print(f"[DEBUG] API Response: {json.dumps(body, ensure_ascii=False)[:500]}", flush=True)
                
                # Parse response based on format
                if self.use_anthropic_format:
                    # Anthropic format: {"content": [{"text": "...", "type": "text"}], "usage": {...}}
                    content_blocks = body.get("content") or []
                    if not content_blocks:
                        raise ValueError("API response contained no content")
                    if isinstance(content_blocks, list):
                        # Extract text from all blocks, including thinking and text types
                        texts = []
                        for block in content_blocks:
                            if isinstance(block, dict):
                                # Standard format: {"type": "text", "text": "..."}
                                if block.get("type") == "text" and "text" in block:
                                    texts.append(block["text"])
                                # Thinking format: {"type": "thinking", "thinking": "..."}
                                elif block.get("type") == "thinking" and "thinking" in block:
                                    # For evaluation, we only want the final answer, not the thinking process
                                    # So we skip thinking blocks
                                    pass
                                # Alternative format: just {"text": "..."}
                                elif "text" in block:
                                    texts.append(block["text"])
                            elif isinstance(block, str):
                                texts.append(block)
                        content = " ".join(texts) if texts else ""
                        # If no text content found but we have content_blocks, log it
                        if not content and content_blocks:
                            print(f"[WARNING] No text content extracted from {len(content_blocks)} blocks: {str(content_blocks)[:200]}", flush=True)
                    else:
                        content = str(content_blocks)
                else:
                    # OpenAI format: {"choices": [{"message": {"content": "..."}}], "usage": {...}}
                    choices = body.get("choices") or []
                    if not choices:
                        raise ValueError("API response contained no choices")
                    message = choices[0].get("message") or {}
                    content = message.get("content", "")
                
                content = normalize_text(content).strip()
                if not content:
                    raise ValueError("API response contained no final text output; increase the API output token limit or select a non-reasoning model")
                usage = body.get("usage") or {}
                usage_text = json.dumps(usage, ensure_ascii=False)
                return content, time.perf_counter() - started, usage_text
            except urllib.error.HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:1000]
                except Exception:
                    detail = ""
                last_error = f"HTTP {exc.code} {exc.reason}: {detail or '<empty error body>'}"
                if 400 <= exc.code < 500 or attempt >= self.max_retries:
                    break
                time.sleep(min(2.0 ** attempt, 8.0) + random.random() * 0.25)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = repr(exc)
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2.0 ** attempt, 8.0) + random.random() * 0.25)
            except ValueError as exc:
                last_error = str(exc)
                break
        raise RuntimeError(f"DeepSeek API request failed: {last_error}")


def _resolve_input_device(model: Any) -> torch.device:
    hf_device_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_device_map, dict) and hf_device_map:
        preferred = []
        for _, dev in hf_device_map.items():
            if isinstance(dev, str) and dev not in ("cpu", "disk"):
                preferred.append(dev)
            elif isinstance(dev, int):
                preferred.append(f"cuda:{dev}")
            elif isinstance(dev, torch.device) and dev.type != "cpu":
                preferred.append(str(dev))
        if preferred:
            return torch.device(preferred[0])
    model_device = getattr(model, "device", None)
    if isinstance(model_device, torch.device):
        return model_device
    if isinstance(model_device, str):
        return torch.device(model_device)
    return next(model.parameters()).device


def generate_answer_api(
    client: DeepSeekApiClient,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
) -> Tuple[str, float, float, float, int, int, float, bool, str]:
    started = time.perf_counter()
    try:
        pred, latency, usage_text = client.generate(prompt, max_new_tokens, temperature)
        return pred, latency, latency, 0.0, len(prompt) // 4, len(pred) // 4, 0.0, False, ""
    except Exception as exc:
        latency = time.perf_counter() - started
        return "", latency, latency, 0.0, len(prompt) // 4, 0, 0.0, False, f"{exc!r}"


def maybe_apply_chat_template(prompt: str, tokenizer: Any, chat_template_mode: str) -> str:
    if chat_template_mode != "user_only":
        return prompt
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_fn):
        return prompt
    try:
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        # Qwen3 models have a thinking mode enabled by default that consumes
        # generation budget on internal reasoning tokens. Disable it so the
        # model directly outputs the answer within the max_new_tokens limit.
        chat_tpl = getattr(tokenizer, "chat_template", "") or ""
        if "enable_thinking" in chat_tpl:
            kwargs["enable_thinking"] = False
        rendered = apply_fn(
            [{"role": "user", "content": prompt}],
            **kwargs,
        )
        return rendered if isinstance(rendered, str) and rendered.strip() else prompt
    except Exception:
        return prompt


def generate_answer(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    sample_timeout_s: float = 600.0,
    streamer_timeout_margin_s: float = 30.0,
    measure_prefill_time: bool = False,
    do_sample: Optional[bool] = None,
    num_beams: int = 1,
    min_newline_eos_for_samsum: bool = False,
) -> Tuple[str, float, float, float, int, int, float, bool, str]:
    if isinstance(model, DeepSeekApiClient):
        return generate_answer_api(model, prompt, max_new_tokens, temperature)
    """Generate one answer with the local Transformers model.

    TTFT is measured from generation launch to the first emitted fragment.
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    device = _resolve_input_device(model)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])
    prefill_time_s = 0.0
    errors: List[str] = []
    if measure_prefill_time:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            prefill_t0 = time.perf_counter()
            with torch.inference_mode():
                _ = model(**inputs, use_cache=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            prefill_time_s = time.perf_counter() - prefill_t0
        except Exception as e:
            errors.append(f"prefill_time_error={repr(e)}")
            prefill_time_s = 0.0
        finally:
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    streamer_timeout = None
    if sample_timeout_s and sample_timeout_s > 0:
        streamer_timeout = float(sample_timeout_s) + float(max(5.0, streamer_timeout_margin_s))

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
        timeout=streamer_timeout,
    )

    actual_do_sample = (temperature > 0.0) if do_sample is None else bool(do_sample)
    gen_kwargs = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "num_beams": int(num_beams),
        "do_sample": actual_do_sample,
        "pad_token_id": tokenizer.eos_token_id,
        "streamer": streamer,
    }
    if min_newline_eos_for_samsum:
        try:
            newline_id = tokenizer.encode("\n", add_special_tokens=False)[-1]
            gen_kwargs["min_length"] = prompt_len + 1
            gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id, newline_id]
        except Exception:
            gen_kwargs["eos_token_id"] = tokenizer.eos_token_id
    if sample_timeout_s and sample_timeout_s > 0:
        gen_kwargs["max_time"] = float(sample_timeout_s)
    # Official LongBench pred.py passes temperature=1.0 even with do_sample=False.
    # For non-sampling greedy decoding this does not affect logits, but keeping it
    # here makes the generation config explicit and auditable.
    if actual_do_sample or temperature > 0.0:
        gen_kwargs["temperature"] = max(float(temperature), 1e-5)

    def _run_generate() -> None:
        try:
            with torch.inference_mode():
                model.generate(**gen_kwargs)
        except Exception as e:
            errors.append(repr(e))
            errors.append(traceback.format_exc())
            try:
                streamer.end()
            except Exception:
                pass
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    t0 = time.perf_counter()
    first_piece_t: Optional[float] = None
    pieces: List[str] = []
    thread = threading.Thread(target=_run_generate, daemon=True)
    thread.start()

    try:
        for piece in streamer:
            if piece and first_piece_t is None:
                first_piece_t = time.perf_counter()
            pieces.append(piece)
    except queue.Empty:
        errors.append("TextIteratorStreamer queue timeout; generation did not emit/finish in time.")
    finally:
        # In normal cases the streamer stops only after generate() exits. This join is
        # mainly to surface exceptions and avoid racing with CUDA work.
        thread.join(timeout=5.0)

    dt = time.perf_counter() - t0
    pred = "".join(pieces).strip()
    ttft_s = (first_piece_t - t0) if first_piece_t is not None else dt

    if torch.cuda.is_available():
        peak_gpu_mem_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    else:
        peak_gpu_mem_mb = 0.0

    # Use tokenizer on the final decoded prediction for a stable generated-token count
    # when streaming is enabled.
    gen_tokens = len(tokenizer(pred, add_special_tokens=False)["input_ids"]) if pred else 0
    timeout_hit = bool(sample_timeout_s and sample_timeout_s > 0 and dt >= float(sample_timeout_s) * 0.98)
    err_msg = "; ".join(errors)

    return pred, dt, ttft_s, prefill_time_s, prompt_len, int(gen_tokens), peak_gpu_mem_mb, timeout_hit, err_msg


def evaluate_mode(
    rows: List[JsonObj],
    mode: str,
    model: Any,
    tokenizer: Any,
    stage2_model: Any,
    feature_names: List[str],
    max_samples: int,
    max_new_tokens: int,
    temperature: float,
    full_max_prompt_tokens: int,
    out_jsonl: Path,
    final_budget_ratio: float,
    effective_stage2_budget_ratio: float,
    stage1_keep_ratio: float,
    stage2_span_budget_scale: float,
    span_cfg: SpanPolicyConfig,
    write_batch_size: int,
    max_write_interval_s: float,
    sample_timeout_s: float,
    log_file: Optional[Path],
    rerun_skipped: bool = False,
    precheck_max_prompt_tokens: int = 0,
    precheck_action: str = "truncate",
    oom_retry_with_truncation: bool = False,
    oom_retry_prompt_tokens: int = 16384,
    prompt_template: str = "grounded_qa",
    chat_template_mode: str = "none",
    stage2_fallback_action: str = "stage1",
    measure_prefill_time: bool = False,
    disable_runtime_diagnostics: bool = False,
    llmlingua_compressor: Any = None,
    longbench_official: bool = False,
    longbench_dataset: str = "",
    longbench_max_length: int = 0,
    api_client: Optional[DeepSeekApiClient] = None,
    deepseek_max_new_tokens: int = 0,
) -> Dict[str, float]:
    processed_ids: set[str] = set()
    existing_by_id: Dict[str, JsonObj] = {}
    if out_jsonl.exists():
        print(f"[INFO] Found existing {out_jsonl.name}, loading processed IDs for resume", flush=True)
        try:
            with out_jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        cid = str(rec.get("conversation_id", ""))
                        if not cid:
                            continue
                        # Keep the latest record for summary and resume decisions.
                        existing_by_id[cid] = rec
            for cid, rec in existing_by_id.items():
                if rerun_skipped and rec.get("skipped", False):
                    continue
                processed_ids.add(cid)
            log_event(
                f"[INFO] Resuming from {len(processed_ids)} processed samples "
                f"({len(existing_by_id)} existing latest records; rerun_skipped={rerun_skipped})",
                log_file,
            )
        except Exception as e:
            log_event(f"[WARN] Could not load existing results: {e}, starting fresh", log_file)
            processed_ids.clear()
            existing_by_id.clear()
            out_jsonl.unlink()
    
    per_sample: List[JsonObj] = []
    pending_writes: List[JsonObj] = []
    last_write_ts = time.perf_counter()
    total = min(len(rows), max_samples) if max_samples > 0 else len(rows)
    log_event(
        f"[INFO] mode={mode} samples={total} (skip={len(processed_ids)}) prompt_template={prompt_template} "
        f"stage2_fallback_action={stage2_fallback_action} "
        f"precheck_max_prompt_tokens={precheck_max_prompt_tokens} precheck_action={precheck_action} "
        f"oom_retry_with_truncation={oom_retry_with_truncation} oom_retry_prompt_tokens={oom_retry_prompt_tokens}",
        log_file,
    )

    for i, row in enumerate(rows):
        if max_samples > 0 and i >= max_samples:
            break
        
        conv_id = str(row.get("conversation_id", ""))
        if conv_id in processed_ids:
            continue
        
        if pending_writes and max_write_interval_s > 0 and (time.perf_counter() - last_write_ts) >= max_write_interval_s:
            append_jsonl(out_jsonl, pending_writes)
            log_event(f"[WRITE] mode={mode} flushed={len(pending_writes)} reason=interval file={out_jsonl.name}", log_file)
            pending_writes.clear()
            last_write_ts = time.perf_counter()

        if i % 10 == 0:
            log_event(f"[INFO] mode={mode} {i + 1}/{total} id={conv_id}", log_file)

        try:
            row_longbench_dataset = normalize_longbench_dataset_name(longbench_dataset) if longbench_dataset else _resolve_dataset_name(row)
            row_max_new_tokens = int(max_new_tokens)
            if longbench_official:
                row_longbench_dataset = require_longbench_dataset_name(row, longbench_dataset)
                row_max_new_tokens = longbench_official_max_new_tokens_for(row_longbench_dataset)
            t_select0 = time.perf_counter()
            items = prepare_items(row, mode, tokenizer)
            context_text, kept_chunks, context_tokens, span_fallback, span_diag = select_context(
                row,
                items,
                tokenizer,
                mode,
                full_max_prompt_tokens,
                stage2_model,
                feature_names,
                final_budget_ratio,
                effective_stage2_budget_ratio,
                stage2_span_budget_scale,
                span_cfg,
                prompt_template,
                stage2_fallback_action,
                llmlingua_compressor,
                row_longbench_dataset,
                longbench_official,
                str(getattr(getattr(model, "config", None), "_name_or_path", "") or getattr(getattr(model, "config", None), "model_type", "")),
            )
            select_context_s = time.perf_counter() - t_select0
            prompt = build_final_prompt(row, context_text, mode, prompt_template, row_longbench_dataset)
            prompt = maybe_apply_chat_template(prompt, tokenizer, chat_template_mode)
            source_prompt_tokens_est = estimate_source_prompt_tokens(row, tokenizer)
            longbench_middle_truncated = False
            longbench_tokens_before_middle = 0
            longbench_tokens_after_middle = 0
            if longbench_official and longbench_max_length > 0:
                prompt, longbench_tokens_before_middle, longbench_tokens_after_middle, longbench_middle_truncated = truncate_prompt_middle_official(
                    prompt, tokenizer, longbench_max_length
                )
            prompt_tokens_est_before_precheck = token_count(prompt, tokenizer)
            effective_prompt_tokens_target = prompt_tokens_est_before_precheck
            precheck_triggered = False
            precheck_skipped = False
            precheck_action_taken = "none"

            if precheck_max_prompt_tokens > 0 and prompt_tokens_est_before_precheck > precheck_max_prompt_tokens:
                precheck_triggered = True
                if precheck_action == "skip":
                    precheck_skipped = True
                    precheck_action_taken = "skip"
                else:
                    prompt = truncate_prompt_to_budget(prompt, tokenizer, precheck_max_prompt_tokens)
                    effective_prompt_tokens_target = token_count(prompt, tokenizer)
                    precheck_action_taken = "truncate"

            log_event(
                f"[BEFORE_GEN] mode={mode} i={i + 1}/{total} id={conv_id} "
                f"source_prompt_tokens_est={source_prompt_tokens_est} "
                f"prompt_tokens_est_before_precheck={prompt_tokens_est_before_precheck} "
                f"effective_prompt_tokens_target={effective_prompt_tokens_target} "
                f"precheck={precheck_action_taken} kept_chunks={kept_chunks} "
                f"context_tokens={context_tokens} select_context_s={select_context_s:.3f} "
                f"longbench_dataset={row_longbench_dataset} row_max_new_tokens={row_max_new_tokens} "
                f"longbench_middle_truncated={longbench_middle_truncated}",
                log_file,
            )
            gold_refs = recover_target_texts(row)
            gold = gold_refs[0] if gold_refs else ""

            if precheck_skipped:
                pred = ""
                latency_s = 0.0
                ttft_s = 0.0
                prefill_time_s = 0.0
                prompt_tokens = prompt_tokens_est_before_precheck
                gen_tokens = 0
                peak_gpu_mem_mb = 0.0
                timeout_hit = False
                gen_error = "pre_generation_prompt_too_long"
                retried_after_oom = False
                retry_error = ""
                runtime_diag = {}
            else:
                if api_client is not None and deepseek_max_new_tokens > 0:
                    row_max_new_tokens = int(deepseek_max_new_tokens)
                if not disable_runtime_diagnostics and api_client is None:
                    reset_runtime_diagnostics(model)
                pred, latency_s, ttft_s, prefill_time_s, prompt_tokens, gen_tokens, peak_gpu_mem_mb, timeout_hit, gen_error = generate_answer(
                    model,
                    tokenizer,
                    prompt,
                    row_max_new_tokens,
                    1.0 if longbench_official else temperature,
                    sample_timeout_s=sample_timeout_s,
                    measure_prefill_time=measure_prefill_time,
                    do_sample=False if longbench_official else None,
                    num_beams=1,
                    min_newline_eos_for_samsum=bool(longbench_official and row_longbench_dataset == "samsum"),
                )
                runtime_diag = {} if disable_runtime_diagnostics or api_client is not None else collect_runtime_diagnostics(model)
                pred = longbench_official_postprocess_prediction(pred, row_longbench_dataset) if longbench_official else clean_generated_answer(pred)
                retried_after_oom = False
                retry_error = ""

                if (
                    oom_retry_with_truncation
                    and is_oom_error(gen_error)
                    and oom_retry_prompt_tokens > 0
                    and prompt_tokens_est_before_precheck > oom_retry_prompt_tokens
                ):
                    retried_after_oom = True
                    retry_prompt = truncate_prompt_to_budget(prompt, tokenizer, oom_retry_prompt_tokens)
                    retry_tokens_est = token_count(retry_prompt, tokenizer)
                    log_event(
                        f"[OOM_RETRY] mode={mode} i={i + 1}/{total} id={conv_id} "
                        f"original_effective_tokens={prompt_tokens} retry_tokens_est={retry_tokens_est}",
                        log_file,
                    )
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                    if not disable_runtime_diagnostics:
                        reset_runtime_diagnostics(model)
                    pred, latency_s, ttft_s, prefill_time_s, prompt_tokens, gen_tokens, peak_gpu_mem_mb, timeout_hit, retry_error = generate_answer(
                        model,
                        tokenizer,
                        retry_prompt,
                        row_max_new_tokens,
                        1.0 if longbench_official else temperature,
                        sample_timeout_s=sample_timeout_s,
                        measure_prefill_time=measure_prefill_time,
                        do_sample=False if longbench_official else None,
                        num_beams=1,
                        min_newline_eos_for_samsum=bool(longbench_official and row_longbench_dataset == "samsum"),
                    )
                    runtime_diag = {} if disable_runtime_diagnostics else collect_runtime_diagnostics(model)
                    pred = longbench_official_postprocess_prediction(pred, row_longbench_dataset) if longbench_official else clean_generated_answer(pred)
                    if not retry_error and not timeout_hit:
                        gen_error = ""
                        prompt = retry_prompt
                        effective_prompt_tokens_target = retry_tokens_est
                    else:
                        gen_error = f"initial_error={gen_error}; retry_error={retry_error}"

            log_event(
                f"[AFTER_GEN] mode={mode} i={i + 1}/{total} id={conv_id} "
                f"prompt_tokens={prompt_tokens} gen_tokens={gen_tokens} latency_s={latency_s:.3f} "
                f"ttft_s={ttft_s:.3f} prefill_time_s={prefill_time_s:.3f} peak_gpu_mem_mb={peak_gpu_mem_mb:.1f} "
                f"timeout={timeout_hit} retried_after_oom={retried_after_oom}",
                log_file,
            )
            skipped = bool(timeout_hit or gen_error)
            rec: JsonObj = {
                "mode": mode,
                "conversation_id": row.get("conversation_id", ""),
                "prompt_template": prompt_template,
                "chat_template_mode": chat_template_mode,
                "longbench_official": longbench_official,
                "longbench_dataset": row_longbench_dataset,
                "longbench_max_new_tokens": row_max_new_tokens,
                "longbench_max_length": longbench_max_length,
                "longbench_middle_truncated": longbench_middle_truncated,
                "longbench_tokens_before_middle_truncation": longbench_tokens_before_middle,
                "longbench_tokens_after_middle_truncation": longbench_tokens_after_middle,
                "source_prompt_tokens_est": source_prompt_tokens_est,
                "prompt_tokens": prompt_tokens,
                "final_budget_ratio": final_budget_ratio,
                "effective_stage2_budget_ratio": effective_stage2_budget_ratio,
                "stage1_keep_ratio": stage1_keep_ratio,
                "prompt_tokens_est": effective_prompt_tokens_target,
                "prompt_tokens_est_before_precheck": prompt_tokens_est_before_precheck,
                "generated_tokens": gen_tokens,
                "kept_chunks": kept_chunks,
                "context_tokens": context_tokens,
                "select_context_s": select_context_s,
                "end_to_end_latency_s": select_context_s + latency_s,
                "end_to_end_ttft_s": select_context_s + ttft_s,
                "precheck_max_prompt_tokens": precheck_max_prompt_tokens,
                "precheck_triggered": precheck_triggered,
                "precheck_action": precheck_action_taken,
                "truncated_by_precheck": precheck_action_taken == "truncate",
                "truncation_tokens_removed_by_precheck": max(0, prompt_tokens_est_before_precheck - effective_prompt_tokens_target) if precheck_action_taken == "truncate" else 0,
                "oom_retry_with_truncation": oom_retry_with_truncation,
                "retried_after_oom": retried_after_oom,
                "oom_retry_prompt_tokens": oom_retry_prompt_tokens,
                "truncated_by_oom_retry": bool(retried_after_oom and not retry_error and not timeout_hit),
                "truncation_tokens_removed_by_oom_retry": max(0, prompt_tokens_est_before_precheck - effective_prompt_tokens_target) if retried_after_oom else 0,
                "retry_error": retry_error,
                "latency_s": latency_s,
                "ttft_s": ttft_s,
                "prefill_time_s": prefill_time_s,
                "peak_gpu_mem_mb": peak_gpu_mem_mb,
                "generation_timeout_hit": timeout_hit,
                "generation_error": gen_error,
                "skipped": skipped,
                "prediction": pred,
                "pred": pred,
                "target_text": gold,
                "reference_answers": gold_refs,
                "answers": gold_refs,
                "all_classes": row.get("all_classes", []),
                "length": row.get("length", row.get("prompt_length", row.get("source_length", 0))),
                "num_reference_answers": len(gold_refs),
            }
            rec.update(runtime_diag)
            official_score = longbench_official_score(pred, gold_refs, row_longbench_dataset, row.get("all_classes", [])) if longbench_official else None
            if official_score is not None:
                rec["longbench_official_score"] = official_score
            if skipped:
                if precheck_skipped:
                    rec["skip_reason"] = "pre_generation_prompt_too_long"
                elif timeout_hit:
                    rec["skip_reason"] = "generation_timeout"
                else:
                    rec["skip_reason"] = "generation_error"
                rec["exact_match"] = None
                rec["token_f1"] = None
                rec["rouge_l_f1"] = None
                log_event(f"[SKIP] mode={mode} i={i + 1}/{total} id={conv_id} reason={rec['skip_reason']}", log_file)
            else:
                best_em, best_f1, best_rouge, best_ref = best_reference_scores(pred, gold_refs)
                rec["exact_match"] = best_em
                rec["token_f1"] = best_f1
                rec["rouge_l_f1"] = best_rouge
                rec["best_reference_text"] = best_ref
            if mode == "stage1_then_stage2_span":
                rec["span_fallback_used"] = span_fallback
                rec.update(span_diag)
        except Exception as e:
            rec = {
                "mode": mode,
                "conversation_id": row.get("conversation_id", ""),
                "skipped": True,
                "skip_reason": "exception",
                "exception": repr(e),
            }
            log_event(f"[SKIP] mode={mode} i={i + 1}/{total} id={conv_id} reason=exception error={repr(e)}", log_file)

        per_sample.append(rec)
        cid_for_latest = str(rec.get("conversation_id", ""))
        if cid_for_latest:
            existing_by_id[cid_for_latest] = rec
        pending_writes.append(rec)
        if len(pending_writes) >= max(1, write_batch_size):
            append_jsonl(out_jsonl, pending_writes)
            log_event(f"[WRITE] mode={mode} flushed={len(pending_writes)} reason=batch file={out_jsonl.name}", log_file)
            pending_writes.clear()
            last_write_ts = time.perf_counter()

    if pending_writes:
        append_jsonl(out_jsonl, pending_writes)
        log_event(f"[WRITE] mode={mode} flushed={len(pending_writes)} reason=final file={out_jsonl.name}", log_file)
        pending_writes.clear()

    all_latest_records = list(existing_by_id.values())
    completed = [r for r in all_latest_records if not r.get("skipped", False)]
    skipped_rows = [r for r in all_latest_records if r.get("skipped", False)]
    prompt_lengths = [float(r.get("prompt_tokens", 0.0)) for r in completed if isinstance(r.get("prompt_tokens"), (int, float))]
    summary: JsonObj = {
        "num_records": len(all_latest_records),
        "num_records_this_run": len(per_sample),
        "num_samples": len(completed),
        "num_skipped": len(skipped_rows),
        "skip_rate": len(skipped_rows) / max(1, len(all_latest_records)),
        "avg_source_prompt_tokens_est": mean_numeric(all_latest_records, "source_prompt_tokens_est"),
        "avg_prompt_tokens": mean_numeric(all_latest_records, "prompt_tokens"),
        "median_prompt_tokens": median(prompt_lengths) if prompt_lengths else 0.0,
        "p90_prompt_tokens": percentile(prompt_lengths, 0.90),
        "p95_prompt_tokens": percentile(prompt_lengths, 0.95),
        "max_prompt_tokens": max(prompt_lengths) if prompt_lengths else 0.0,
        "avg_kept_chunks": mean_numeric(all_latest_records, "kept_chunks"),
        "avg_context_tokens": mean_numeric(all_latest_records, "context_tokens"),
        "avg_select_context_s": mean_numeric(all_latest_records, "select_context_s"),
        "avg_latency_s": mean_numeric(all_latest_records, "latency_s"),
        "avg_ttft_s": mean_numeric(all_latest_records, "ttft_s"),
        "avg_end_to_end_latency_s": mean_numeric(all_latest_records, "end_to_end_latency_s"),
        "avg_end_to_end_ttft_s": mean_numeric(all_latest_records, "end_to_end_ttft_s"),
        "avg_prefill_time_s": mean_numeric(all_latest_records, "prefill_time_s") if measure_prefill_time else None,
        "avg_peak_gpu_mem_mb": mean_numeric(all_latest_records, "peak_gpu_mem_mb"),
        "avg_context_compression_ratio": mean_numeric(all_latest_records, "context_tokens") / max(1.0, mean_numeric(all_latest_records, "source_prompt_tokens_est")),
        "avg_prompt_compression_ratio": mean_numeric(all_latest_records, "prompt_tokens") / max(1.0, mean_numeric(all_latest_records, "source_prompt_tokens_est")),
        "avg_context_tokens_saved_est": max(0.0, mean_numeric(all_latest_records, "source_prompt_tokens_est") - mean_numeric(all_latest_records, "context_tokens")),
        "avg_prompt_tokens_saved_est": max(0.0, mean_numeric(all_latest_records, "source_prompt_tokens_est") - mean_numeric(all_latest_records, "prompt_tokens")),
        "exact_match": mean_numeric(all_latest_records, "exact_match"),
        "token_f1": mean_numeric(all_latest_records, "token_f1"),
        "rouge_l_f1": mean_numeric(all_latest_records, "rouge_l_f1"),
    }
    # Do not silently report 0.0 when the official LongBench evaluator was not
    # loaded.  A missing score means "not computed", not zero model quality.
    if any(isinstance(r.get("longbench_official_score"), (int, float)) for r in all_latest_records):
        summary["longbench_official_score"] = mean_numeric(all_latest_records, "longbench_official_score")
    else:
        summary["longbench_official_score"] = None
    summary["snapkv_diag_available"] = any(r.get("snapkv_diag_available", False) for r in all_latest_records)
    if mode == "stage1_then_stage2_span" and all_latest_records:
        valid_stage2 = [r for r in all_latest_records if not r.get("skipped", False)]
        summary["span_fallback_rate"] = mean([1.0 if r.get("span_fallback_used") else 0.0 for r in valid_stage2]) if valid_stage2 else 0.0
        summary["span_narrativeqa_contiguous_fallback_rate"] = mean(
            [1.0 if r.get("span_narrativeqa_contiguous_fallback_used") else 0.0 for r in valid_stage2]
        ) if valid_stage2 else 0.0
        for key in (
            "span_selected_count",
            "span_candidate_pool_size",
            "span_shortlist_size",
            "span_avg_shortlist_size",
            "span_selected_token_ratio",
            "span_avg_margin",
            "span_avg_raw_model_margin",
            "span_avg_profile_bonus",
            "span_avg_abs_profile_bonus",
            "span_budget_pool_tokens",
            "span_remaining_pool_tokens",
            "span_posttrim_kept_chunks",
            "span_rejected_low_utility",
            "span_narrativeqa_contiguous_fallback_initial_ratio",
            "span_narrativeqa_contiguous_fallback_final_ratio",
            "span_narrativeqa_contiguous_fallback_target_ratio",
            "span_narrativeqa_contiguous_fallback_added_chunks",
        ):
            summary[f"avg_{key}"] = mean([float(r.get(key, 0.0)) for r in valid_stage2]) if valid_stage2 else 0.0
    return summary


def parse_modes(raw: Optional[List[str]]) -> List[str]:
    modes = list(raw or DEFAULT_EVAL_MODES)
    bad = [m for m in modes if m not in SUPPORTED_MODES]
    if bad:
        raise ValueError(f"Unsupported modes: {bad}. Allowed: {SUPPORTED_MODES}")
    return modes


def maybe_override_prompt_limit_for_model(hf_model: str, full_max_prompt_tokens: int) -> int:
    model_name = Path(hf_model).name.lower()
    if model_name == "llama-2-7b-chat-ms":
        return min(int(full_max_prompt_tokens), 4096) if full_max_prompt_tokens > 0 else 4096
    return int(full_max_prompt_tokens)


def main() -> None:
    ap = argparse.ArgumentParser(description="AtFree v7 evaluator")
    ap.add_argument("--input_jsonl", default=str(DEFAULT_INPUT))
    ap.add_argument("--online_stage1", action="store_true", help="Run Stage1 LightGBM ranker inside evaluation before Stage2/LLM.")
    ap.add_argument("--stage1_features_jsonl", default=str(DEFAULT_STAGE1_FEATURES), help="Flat chunk feature JSONL used by online Stage1 ranker.")
    ap.add_argument("--stage1_model_txt", default=str(DEFAULT_STAGE1_MODEL))
    ap.add_argument("--stage1_feature_schema", default=str(DEFAULT_STAGE1_SCHEMA))
    ap.add_argument("--stage1_keep_ratio", type=float, default=DEFAULT_STAGE1_KEEP_RATIO)
    ap.add_argument("--stage1_score_field", default="stage1_score")
    ap.add_argument("--stage1_strict_feature_schema", action=argparse.BooleanOptionalAction, default=True, help="Fail on missing Stage1 features (default). Disable only for explicit missing-feature studies.")
    ap.add_argument("--stage2_model_txt", default=str(DEFAULT_STAGE2_MODEL))
    ap.add_argument("--stage2_feature_schema", default=str(DEFAULT_STAGE2_SCHEMA))
    ap.add_argument("--hf_model", default=DEFAULT_HF_MODEL)
    ap.add_argument("--generation_backend", choices=["local", "deepseek_api"], default="local", help="Answer generation backend. Stage1/Stage2 rankers remain local artifacts.")
    ap.add_argument("--deepseek_api_key", default=os.environ.get("DEEPSEEK_API_KEY", ""))
    ap.add_argument("--deepseek_model", default=DEFAULT_DEEPSEEK_MODEL)
    ap.add_argument("--deepseek_base_url", default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL))
    ap.add_argument("--deepseek_timeout_s", type=float, default=600.0)
    ap.add_argument("--deepseek_max_retries", type=int, default=3)
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTDIR))
    ap.add_argument("--modes", nargs="*", default=list(DEFAULT_EVAL_MODES))
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--warmup_samples", type=int, default=0, help="Run this many untimed warm-up samples after model loading and before formal measurement. Warm-up outputs are written under <output_dir>/warmup and excluded from summary.")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--deepseek_max_new_tokens", type=int, default=0, help="Optional API-only output token limit override; 0 uses the dataset/evaluator limit.")
    ap.add_argument("--longbench_official", action="store_true", help="Strict LongBench v1 inference mode: official prompt, per-dataset max_gen, whole-prompt middle truncation, greedy generation, Samsum newline EOS, and official first-line post-processing.")
    ap.add_argument("--longbench_root", default=str(ROOT / "datasets" / "LongBench"), help="Path to official LongBench repo/config directory containing eval.py, metrics.py, and config/*.json.")
    ap.add_argument("--longbench_dataset", default="", help="Dataset name fallback for LongBench official mode when input rows do not contain dataset_name/task_group/category/dataset.")
    ap.add_argument("--longbench_max_length", type=int, default=0, help="Input prompt max_length used by official LongBench middle truncation. If 0 with --longbench_official, --full_max_prompt_tokens is used.")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--full_max_prompt_tokens", type=int, default=32768)
    ap.add_argument("--final_budget_ratio", type=float, default=DEFAULT_FINAL_BUDGET_RATIO, help="End-to-end effective budget ratio relative to the original full context. When --online_stage1 is enabled, the evaluator automatically converts this into the equivalent Stage2 internal budget ratio using final_budget_ratio / stage1_keep_ratio (capped at 1.0).")
    ap.add_argument("--stage2_span_budget_scale", type=float, default=1.0)
    ap.add_argument("--stage2_fallback_action", default="stage1", choices=["stage1", "use_selected"], help="What to do when Stage2 span policy triggers fallback. 'stage1' preserves the safe original behavior; 'use_selected' keeps raw selected spans for strict budget ablations.")
    ap.add_argument("--stage2_fallback_min_selected_token_ratio", type=float, default=None, help="Override Stage2 fallback threshold: minimum selected-token ratio. Use 0 or a negative value to effectively disable this condition during sweeps.")
    ap.add_argument("--stage2_fallback_min_avg_margin", type=float, default=None, help="Override Stage2 fallback threshold: minimum average top1-top2 margin. Use a very negative value to effectively disable this condition during sweeps.")
    ap.add_argument("--stage2_fallback_min_fragments_for_margin", type=int, default=None, help="Override Stage2 fallback threshold: only check avg margin when selected span count reaches this value. Use a very large value to effectively disable this condition during sweeps.")
    ap.add_argument("--stage2_multi_doc_diversity_bonus", type=float, default=0.0, help="Score bonus added to spans from source documents not yet represented in the selected set. 0.0 disables the feature (default, all datasets). Use e.g. 2.0 for multi-hop QA datasets like HotpotQA where evidence spans two documents.")
    ap.add_argument("--stage2_policy_config", default=str(DEFAULT_STAGE2_POLICY_CONFIG))
    ap.add_argument("--disable_latency_prefilter", action="store_true", help="Keep the full Stage2 span candidate pool instead of applying the dataset latency prefilter.")
    ap.add_argument("--write_batch_size", type=int, default=20, help="Flush prediction JSONL after this many completed/skipped records.")
    ap.add_argument("--max_write_interval_s", type=float, default=600.0, help="Flush pending records if no JSONL write has occurred for this many seconds.")
    ap.add_argument("--sample_timeout_s", type=float, default=600.0, help="Soft per-sample generation timeout passed to transformers.generate(max_time=...). Timed-out samples are marked skipped.")
    ap.add_argument("--log_file", default="", help="Optional progress log path. Default: <output_dir>/eval_progress.log")
    ap.add_argument("--rerun_skipped", action="store_true", help="When resuming, rerun samples whose latest existing record is skipped. New records are appended; summaries use the latest record per conversation_id.")
    ap.add_argument("--precheck_max_prompt_tokens", type=int, default=0, help="If >0, check the fully built prompt before generation. Prompts longer than this are skipped or token-truncated according to --precheck_action.")
    ap.add_argument("--precheck_action", default="truncate", choices=["truncate", "skip"], help="Action when --precheck_max_prompt_tokens is exceeded. 'truncate' keeps the sample with audited token-level truncation; 'skip' records a pre-generation skip.")
    ap.add_argument("--oom_retry_with_truncation", action="store_true", help="If generation fails with CUDA OOM, retry once using --oom_retry_prompt_tokens as a token-level prompt cap.")
    ap.add_argument("--oom_retry_prompt_tokens", type=int, default=16384, help="Prompt token cap used for one automatic OOM retry when --oom_retry_with_truncation is enabled.")
    ap.add_argument("--sort_by_prompt_length", action="store_true", help="Debugging convenience: evaluate shorter raw prompts first. Do not use for final timing unless this fixed order is reported.")
    ap.add_argument("--prompt_template", default="auto_longbench", choices=["grounded_qa", "short_answer_qa", "summary_qa", "retrieval_qa", "classification_qa", "code_completion", "chinese_grounded_qa", "auto_longbench", "longbench_official", "legacy"], help="Final generation prompt template. grounded_qa is the default document QA prompt; short_answer_qa targets exact-answer QA; summary_qa targets long summarization-style QA; retrieval_qa targets retrieval/extraction tasks; classification_qa targets label-only outputs; chinese_grounded_qa targets Chinese document QA; auto_longbench automatically maps LongBench subsets to the most suitable template; longbench_official uses exact official LongBench v1 prompt templates for strict reproduction; legacy reproduces the original Question -> Context format.")
    ap.add_argument("--chat_template_mode", default="user_only", choices=["none", "user_only"], help="Model chat wrapper. user_only applies tokenizer.apply_chat_template to the completed task prompt as one user message with add_generation_prompt=True; use this for Qwen2.5-Instruct. none preserves raw completion prompting.")
    ap.add_argument("--llmlingua_model", default="microsoft/LongLLMLingua", help="Compressor model used when mode=llmlingua.")
    ap.add_argument("--llmlingua_repo", default="", help="Optional local LLMLingua repository path to add to PYTHONPATH before importing, e.g. ../llmlingua.")
    ap.add_argument("--llmlingua_device", default="auto", choices=["auto", "cpu", "cuda"], help="Device used by the LLMLingua compressor. Use cpu to avoid GPU OOM from loading both compressor and generator.")
    ap.add_argument("--use_llmlingua2", action="store_true", help="Use LLMLingua-2 style compressor backend instead of LongLLMLingua when mode=llmlingua.")
    ap.add_argument("--attn_implementation", default="flash_attention_2", choices=["flash_attention_2", "sdpa", "eager", "auto"], help="Attention backend. Use 'auto' to omit the argument and let Transformers choose.")
    ap.add_argument("--load_in_4bit", action="store_true", help="Load the causal LM with bitsandbytes 4-bit quantization to reduce GPU memory usage.")
    ap.add_argument("--bnb_4bit_quant_type", default="nf4", choices=["nf4", "fp4"], help="bitsandbytes 4-bit quantization type used when --load_in_4bit is enabled.")
    ap.add_argument("--bnb_4bit_compute_dtype", default="float16", choices=["float16", "bfloat16", "float32"], help="Compute dtype used inside bitsandbytes 4-bit layers.")
    ap.add_argument("--bnb_4bit_use_double_quant", action="store_true", help="Enable bitsandbytes double quantization when --load_in_4bit is enabled.")
    ap.add_argument("--measure_prefill_time", action="store_true", help="Run an extra no-grad forward pass before generation to measure standalone prompt prefill time. This diagnostic is reported as prefill_time_s and is not included in latency_s or ttft_s.")
    ap.add_argument("--compact_summary", action="store_true", help="Write a compact summary JSON with only core comparison metrics and minimal run metadata.")
    ap.add_argument("--disable_runtime_diagnostics", action="store_true", help="Skip optional model runtime diagnostic collection/reset hooks to reduce Python overhead.")
    args = ap.parse_args()
    if args.generation_backend == "deepseek_api":
        args.chat_template_mode = "none"
    args.full_max_prompt_tokens = maybe_override_prompt_limit_for_model(args.hf_model, args.full_max_prompt_tokens)

    if args.longbench_official:
        args.prompt_template = "longbench_official"
        if args.longbench_max_length <= 0:
            args.longbench_max_length = int(args.full_max_prompt_tokens)
        if args.longbench_max_length <= 0:
            raise ValueError("--longbench_official requires --longbench_max_length or positive --full_max_prompt_tokens")
        if args.precheck_max_prompt_tokens > 0:
            raise ValueError("Do not use --precheck_max_prompt_tokens with --longbench_official; official LongBench uses middle truncation, not precheck truncation/skip.")
        if args.oom_retry_with_truncation:
            raise ValueError("Do not use --oom_retry_with_truncation with --longbench_official; it changes the official truncation rule.")
        load_longbench_official_eval_module(args.longbench_root)
    modes = parse_modes(args.modes)
    use_stage2 = "stage1_then_stage2_span" in modes
    if use_stage2 and not Path(args.stage2_policy_config).is_file():
        raise FileNotFoundError(f"Stage2 policy config not found: {args.stage2_policy_config}")
    span_cfg = SpanPolicyConfig.from_json(args.stage2_policy_config) if use_stage2 else SpanPolicyConfig.default_relaxed()
    if use_stage2:
        if args.stage2_fallback_min_selected_token_ratio is not None:
            span_cfg.fallback_min_selected_token_ratio = float(args.stage2_fallback_min_selected_token_ratio)
        if args.stage2_fallback_min_avg_margin is not None:
            span_cfg.fallback_min_avg_margin = float(args.stage2_fallback_min_avg_margin)
        if args.stage2_fallback_min_fragments_for_margin is not None:
            span_cfg.fallback_min_fragments_for_margin = int(args.stage2_fallback_min_fragments_for_margin)
        if args.stage2_multi_doc_diversity_bonus != 0.0:
            span_cfg.multi_doc_diversity_bonus = float(args.stage2_multi_doc_diversity_bonus)
    rows = load_jsonl(args.input_jsonl, limit=args.max_samples)
    if args.disable_latency_prefilter:
        for row in rows:
            row["latency_prefilter_enabled"] = False
    effective_stage2_budget_ratio = resolve_stage2_internal_budget_ratio(
        args.final_budget_ratio,
        args.online_stage1,
        args.stage1_keep_ratio,
    )
    if args.online_stage1:
        stage1_feature_names = load_feature_names(args.stage1_feature_schema)
        stage1_feature_map = build_stage1_feature_map(args.stage1_features_jsonl)
        stage1_model = lgb.Booster(model_file=args.stage1_model_txt)
        validate_checkpoint_schema(stage1_model, stage1_feature_names, "Stage 1")
        rows = apply_stage1_ranker_to_rows(
            rows,
            stage1_model,
            stage1_feature_names,
            args.stage1_keep_ratio,
            args.stage1_score_field,
            feature_map=stage1_feature_map,
            strict_features=args.stage1_strict_feature_schema,
        )
    if use_stage2:
        feature_names = load_feature_names(args.stage2_feature_schema)
        stage2_model = lgb.Booster(model_file=args.stage2_model_txt)
        validate_checkpoint_schema(stage2_model, feature_names, "Stage 2")
    else:
        feature_names = []
        stage2_model = None
    if args.generation_backend == "deepseek_api":
        tokenizer = ApiTokenizer()
        model = DeepSeekApiClient(
            api_key=args.deepseek_api_key,
            model=args.deepseek_model,
            base_url=args.deepseek_base_url,
            timeout_s=args.deepseek_timeout_s,
            max_retries=args.deepseek_max_retries,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.hf_model, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_kwargs = {
            "trust_remote_code": True,
        }
        if args.load_in_4bit:
            compute_dtype = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }[args.bnb_4bit_compute_dtype]
            model_kwargs["low_cpu_mem_usage"] = True
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=args.bnb_4bit_quant_type,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant,
            )
        else:
            model_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
            model_kwargs["device_map"] = "auto" if torch.cuda.is_available() else None
        if args.attn_implementation != "auto":
            model_kwargs["attn_implementation"] = args.attn_implementation
        model = AutoModelForCausalLM.from_pretrained(args.hf_model, **model_kwargs)
        model.eval()

    llmlingua_compressor = None
    if "llmlingua" in modes:
        llmlingua_compressor = build_llmlingua_compressor(
            args.llmlingua_model,
            use_llmlingua2=args.use_llmlingua2,
            llmlingua_repo=args.llmlingua_repo,
            llmlingua_device=args.llmlingua_device,
        )
    if args.sort_by_prompt_length:
        rows = sorted(rows, key=lambda r: estimate_source_prompt_tokens(r, tokenizer))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = Path(args.log_file) if args.log_file else out_dir / "eval_progress.log"

    if args.warmup_samples > 0:
        warmup_rows = rows[: int(args.warmup_samples)]
        warmup_dir = out_dir / "warmup"
        warmup_dir.mkdir(parents=True, exist_ok=True)
        log_event(f"[WARMUP_START] samples={len(warmup_rows)} modes={modes}", log_file)
        for mode in modes:
            warmup_jsonl = warmup_dir / f"warmup_predictions_{mode}.jsonl"
            if warmup_jsonl.exists():
                warmup_jsonl.unlink()
            _ = evaluate_mode(
                warmup_rows,
                mode,
                model,
                tokenizer,
                stage2_model,
                feature_names,
                len(warmup_rows),
                args.max_new_tokens,
                args.temperature,
                args.full_max_prompt_tokens,
                warmup_jsonl,
                args.final_budget_ratio,
                effective_stage2_budget_ratio,
                args.stage1_keep_ratio,
                args.stage2_span_budget_scale,
                span_cfg,
                max(1, args.write_batch_size),
                args.max_write_interval_s,
                args.sample_timeout_s,
                log_file,
                True,
                args.precheck_max_prompt_tokens,
                args.precheck_action,
                args.oom_retry_with_truncation,
                args.oom_retry_prompt_tokens,
                args.prompt_template,
                args.chat_template_mode,
                args.stage2_fallback_action,
                args.measure_prefill_time,
                args.disable_runtime_diagnostics,
                llmlingua_compressor,
                args.longbench_official,
                args.longbench_dataset,
                args.longbench_max_length,
                model if isinstance(model, DeepSeekApiClient) else None,
                args.deepseek_max_new_tokens,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        log_event(f"[WARMUP_DONE] samples={len(warmup_rows)} modes={modes}", log_file)

    log_event(
        f"[START] output_dir={out_dir} modes={modes} prompt_template={args.prompt_template} stage2_fallback_action={args.stage2_fallback_action} sample_timeout_s={args.sample_timeout_s} "
        f"final_budget_ratio={args.final_budget_ratio} effective_stage2_budget_ratio={effective_stage2_budget_ratio} stage1_keep_ratio={args.stage1_keep_ratio} "
        f"disable_latency_prefilter={args.disable_latency_prefilter} "
        f"write_batch_size={args.write_batch_size} max_write_interval_s={args.max_write_interval_s} "
        f"precheck_max_prompt_tokens={args.precheck_max_prompt_tokens} precheck_action={args.precheck_action} "
        f"oom_retry_with_truncation={args.oom_retry_with_truncation} oom_retry_prompt_tokens={args.oom_retry_prompt_tokens}",
        log_file,
    )
    summary: JsonObj = {
        "input_jsonl": args.input_jsonl,
        "hf_model": args.hf_model,
        "generation_backend": args.generation_backend,
        "deepseek_model": args.deepseek_model if args.generation_backend == "deepseek_api" else "",
        "deepseek_base_url": args.deepseek_base_url if args.generation_backend == "deepseek_api" else "",
        "deepseek_max_new_tokens": args.deepseek_max_new_tokens if args.generation_backend == "deepseek_api" else 0,
        "modes": modes,
        "max_samples": args.max_samples,
        "longbench_official": args.longbench_official,
        "longbench_dataset": args.longbench_dataset,
        "longbench_max_length": args.longbench_max_length,
        "full_max_prompt_tokens": args.full_max_prompt_tokens,
        "final_budget_ratio": args.final_budget_ratio,
        "effective_stage2_budget_ratio": effective_stage2_budget_ratio,
        "stage1_keep_ratio": args.stage1_keep_ratio,
        "stage2_span_budget_scale": args.stage2_span_budget_scale,
        "stage2_fallback_action": args.stage2_fallback_action,
        "disable_latency_prefilter": args.disable_latency_prefilter,
        "sample_timeout_s": args.sample_timeout_s,
        "attn_implementation": args.attn_implementation,
        "chat_template_mode": args.chat_template_mode,
        "measure_prefill_time": args.measure_prefill_time,
        "compact_summary": args.compact_summary,
        "disable_runtime_diagnostics": args.disable_runtime_diagnostics,
    }
    for mode in modes:
        summary[mode] = evaluate_mode(
            rows,
            mode,
            model,
            tokenizer,
            stage2_model,
            feature_names,
            args.max_samples,
            args.max_new_tokens,
            args.temperature,
            args.full_max_prompt_tokens,
            out_dir / f"predictions_{mode}.jsonl",
            args.final_budget_ratio,
            effective_stage2_budget_ratio,
            args.stage1_keep_ratio,
            args.stage2_span_budget_scale,
            span_cfg,
            args.write_batch_size,
            args.max_write_interval_s,
            args.sample_timeout_s,
            log_file,
            args.rerun_skipped,
            args.precheck_max_prompt_tokens,
            args.precheck_action,
            args.oom_retry_with_truncation,
            args.oom_retry_prompt_tokens,
            args.prompt_template,
            args.chat_template_mode,
            args.stage2_fallback_action,
            args.measure_prefill_time,
            args.disable_runtime_diagnostics,
            llmlingua_compressor,
            args.longbench_official,
            args.longbench_dataset,
            args.longbench_max_length,
            model if isinstance(model, DeepSeekApiClient) else None,
            args.deepseek_max_new_tokens,
        )
    def _positive_number(value: Any) -> Optional[float]:
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
        return None

    if "full" in summary and "stage1_then_stage2_span" in summary:
        full = summary["full"]
        stage2 = summary["stage1_then_stage2_span"]
        full_prefill = _positive_number(full.get("avg_prefill_time_s"))
        stage2_prefill = _positive_number(stage2.get("avg_prefill_time_s"))
        stage2["prompt_compression_ratio"] = 1.0 - stage2["avg_prompt_tokens"] / max(1.0, full["avg_prompt_tokens"])
        stage2["ttft_speedup_vs_full"] = full["avg_ttft_s"] / max(1e-12, stage2["avg_ttft_s"])
        stage2["prefill_speedup_vs_full"] = full_prefill / max(1e-12, stage2_prefill) if full_prefill is not None and stage2_prefill is not None else 0.0
        stage2["mem_reduction_vs_full"] = 1.0 - stage2["avg_peak_gpu_mem_mb"] / max(1.0, full["avg_peak_gpu_mem_mb"])
        stage2["f1_delta_vs_full"] = stage2["token_f1"] - full["token_f1"]
        stage2["f1_relative_change_vs_full"] = stage2["f1_delta_vs_full"] / max(1e-12, full["token_f1"])

    if "full" in summary and "stage1_only" in summary:
        full = summary["full"]
        stage1 = summary["stage1_only"]
        full_prefill = _positive_number(full.get("avg_prefill_time_s"))
        stage1_prefill = _positive_number(stage1.get("avg_prefill_time_s"))
        stage1["prompt_compression_ratio"] = 1.0 - stage1["avg_prompt_tokens"] / max(1.0, full["avg_prompt_tokens"])
        stage1["ttft_speedup_vs_full"] = full["avg_ttft_s"] / max(1e-12, stage1["avg_ttft_s"])
        stage1["prefill_speedup_vs_full"] = full_prefill / max(1e-12, stage1_prefill) if full_prefill is not None and stage1_prefill is not None else 0.0
        stage1["mem_reduction_vs_full"] = 1.0 - stage1["avg_peak_gpu_mem_mb"] / max(1.0, full["avg_peak_gpu_mem_mb"])
        stage1["f1_delta_vs_full"] = stage1["token_f1"] - full["token_f1"]
        stage1["f1_relative_change_vs_full"] = stage1["f1_delta_vs_full"] / max(1e-12, full["token_f1"])

    if "full" in summary and "llmlingua" in summary:
        full = summary["full"]
        llm = summary["llmlingua"]
        full_prefill = _positive_number(full.get("avg_prefill_time_s"))
        llm_prefill = _positive_number(llm.get("avg_prefill_time_s"))
        llm["prompt_compression_ratio"] = 1.0 - llm["avg_prompt_tokens"] / max(1.0, full["avg_prompt_tokens"])
        llm["ttft_speedup_vs_full"] = full["avg_ttft_s"] / max(1e-12, llm["avg_ttft_s"])
        llm["prefill_speedup_vs_full"] = full_prefill / max(1e-12, llm_prefill) if full_prefill is not None and llm_prefill is not None else 0.0
        llm["mem_reduction_vs_full"] = 1.0 - llm["avg_peak_gpu_mem_mb"] / max(1.0, full["avg_peak_gpu_mem_mb"])
        llm["f1_delta_vs_full"] = llm["token_f1"] - full["token_f1"]
        llm["f1_relative_change_vs_full"] = llm["f1_delta_vs_full"] / max(1e-12, full["token_f1"])

    if "full" in summary:
        full_prefill = _positive_number(summary["full"].get("avg_prefill_time_s"))
        summary["full"]["prompt_compression_ratio"] = 0.0
        summary["full"]["ttft_speedup_vs_full"] = 1.0
        summary["full"]["prefill_speedup_vs_full"] = 1.0 if full_prefill is not None else 0.0
        summary["full"]["mem_reduction_vs_full"] = 0.0
        summary["full"]["f1_delta_vs_full"] = 0.0
        summary["full"]["f1_relative_change_vs_full"] = 0.0

    if args.compact_summary:
        keep_top = {
            "input_jsonl", "hf_model", "modes", "max_samples", "longbench_official", "longbench_dataset",
            "longbench_max_length", "full_max_prompt_tokens", "final_budget_ratio", "effective_stage2_budget_ratio", "stage1_keep_ratio", "stage2_span_budget_scale",
            "stage2_fallback_action", "sample_timeout_s", "attn_implementation", "measure_prefill_time",
            "compact_summary", "disable_runtime_diagnostics"
        }
        keep_mode = {
            "num_records", "num_records_this_run", "num_samples", "num_skipped", "skip_rate",
            "avg_source_prompt_tokens_est", "avg_prompt_tokens", "median_prompt_tokens", "p90_prompt_tokens",
            "p95_prompt_tokens", "max_prompt_tokens", "avg_kept_chunks", "avg_context_tokens",
            "avg_select_context_s", "avg_latency_s", "avg_ttft_s", "avg_end_to_end_latency_s",
            "avg_end_to_end_ttft_s", "avg_peak_gpu_mem_mb", "exact_match", "token_f1",
            "rouge_l_f1", "longbench_official_score", "prompt_compression_ratio", "ttft_speedup_vs_full",
            "mem_reduction_vs_full", "f1_delta_vs_full", "f1_relative_change_vs_full", "span_fallback_rate",
            "avg_span_selected_count", "avg_span_candidate_pool_size", "avg_span_selected_token_ratio",
            "avg_span_avg_margin", "avg_span_budget_pool_tokens", "avg_span_remaining_pool_tokens",
            "avg_span_posttrim_kept_chunks", "snapkv_diag_available"
        }
        compact = {k: v for k, v in summary.items() if k in keep_top or k in modes}
        for m in modes:
            if isinstance(compact.get(m), dict):
                compact[m] = {k: v for k, v in compact[m].items() if k in keep_mode}
        summary = compact

    write_json(out_dir / "summary.json", summary)
    maybe_write_parent_budget_summary(out_dir, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
