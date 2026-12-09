#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AtFree Stage1 coarse recall ranker.

Design goals
------------
- Train Stage1 as a grouped ranking problem, not an independent chunk classifier.
- Prefer supervision already embedded in feature rows (`label_gain` / `true_label` /
  `recall_label`) and treat standalone label JSONL files as optional fallback only.
- Preserve a coarse, high-recall Stage1 feature subset by default.
- Report keep-ratio diagnostics that match Stage1 usage: keep@0.5/0.6/0.7/0.8,
  with emphasis on `must_recall` and overall positive recall.
- Default hyperparameters are tuned for medium-scale grouped ranking on roughly
  27k conversations / 430k chunks with a compact coarse Stage1 feature set.

Key safeguards
--------------
- Joins features and labels by (conversation_id, chunk_id), never by zip/order.
- Saves an explicit feature_schema.json and requires the same schema downstream.
- Sorts chunks by (conversation_id, order_idx, chunk_id) before building LightGBM groups.
- Verifies group contiguity and sum(group) == n_samples.
- Blocks oracle/leaky feature names by default.
- Writes metrics/diagnostics JSON for reproducibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import lightgbm as lgb
from sklearn.metrics import average_precision_score, ndcg_score

JsonObj = Dict[str, Any]
Key = Tuple[str, int]

FORBIDDEN_FEATURE_PREFIXES = (
    "af_target_",
    "debug_oracle_",
    "oracle_",
    "label_",
    "true_",
    "delta_",
    "baseline_",
    "ablated_",
)
FORBIDDEN_FEATURE_SUBSTRINGS = (
    "target_overlap",
    "target_jaccard",
    "answer_overlap",
    "gold_",
)

COARSE_FEATURE_ALLOW_SUBSTRINGS = (
    "idf_query_term_overlap",
    "exact_phrase_overlap",
    "query_bigram_overlap",
    "question_keyword_coverage",
    "query_entity_overlap",
    "query_entity_density",
    "number_date_overlap",
    "rule_based_answer_type_match",
    "log_chunk_length",
    "relative_chunk_position",
    "title_or_heading_overlap",
    "stage1_score_max",
    "span_pre_score",
    "cost_normalized_prescore",
    "entity_connectivity_score",
    "entity_richness_score",
    "summary_cue_score",
    "tfidf_query_cosine",
    "bridge_score",
    "bm25_query_score",
    "query_tf_ratio",
    "local_peak_query_overlap",
    "neighbor_query_overlap_max",
    "cross_block_dup_ratio",
    "feat_chargram_query_cosine",
    "feat_chargram_tail_cosine",
    "feat_chargram_prev_cosine",
    "chargram",
    "feat_query_overlap",
    "feat_query_entity_overlap_ratio",
    "feat_high_info_ratio",
    "feat_risk_density",
    "local_peak_risk_density",
    "neighbor_risk_density_max",
    "query_",
    "answer_type",
    "risk",
    "structure_prior",
    "section",
    "position",
    "order",
    "center_ratio",
    "relative_to_question",
    "local_peak",
    "neighbor_",
    "num_chars",
    "num_words",
    "length_ratio",
    "word_length_ratio",
    "sentence",
    "digit_ratio",
    "numeric_token",
    "entity_ratio",
    "query_entity_overlap",
    "capitalized_entity",
    "high_info_ratio",
    "high_idf",
    "date_ratio",
    "money_ratio",
    "percent_ratio",
    "version_ratio",
    "condition_ratio",
    "negation_exception_ratio",
    "path_api_ratio",
    "code_keyword_ratio",
    "citation_density",
    "formula_density",
    "table_like_density",
    "definition_pattern",
    "comparison_pattern",
    "causal_pattern",
    "abstract_like",
    "conclusion_like",
    "method_like",
    "result_like",
)
COARSE_FEATURE_BLOCK_SUBSTRINGS = (
    "answer_hint",
    "prev",
    "cross_block",
    "dup",
    "redund",
    "semantic_tail",
    "tail_overlap",
    "entity_overlap_prev",
)


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_parent(path: str | Path) -> None:
    p = Path(path)
    if p.parent:
        p.parent.mkdir(parents=True, exist_ok=True)


def load_jsonl(path: str | Path) -> List[JsonObj]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"JSONL file not found: {p}")
    rows: List[JsonObj] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON in {p} line {line_no}: {e}") from e
    return rows


def maybe_load_jsonl(path: str | Path) -> List[JsonObj]:
    p = Path(path) if path else None
    if not p or not str(p):
        return []
    if not p.exists():
        log(f"[WARN] JSONL file not found, fallback to feature rows supervision: {p}")
        return []
    return load_jsonl(p)


def supervision_mode_for_split(label_rows: Sequence[JsonObj]) -> str:
    return "external_labels_jsonl" if label_rows else "feature_rows_embedded_labels"


def write_json(path: str | Path, obj: JsonObj) -> None:
    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str | Path, rows: Sequence[JsonObj]) -> None:
    ensure_parent(path)
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: str | Path) -> str:
    if path is None:
        return ""
    path_str = str(path).strip()
    if not path_str:
        return ""
    p = Path(path_str)
    if not p.exists() or p.is_dir():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        y = float(x)
        if math.isnan(y) or math.isinf(y):
            return default
        return y
    except Exception:
        return default


def safe_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def key_of(row: JsonObj) -> Key:
    cid = str(row.get("conversation_id", ""))
    chunk_id = safe_int(row.get("chunk_id", row.get("order_idx", 0)), 0)
    return cid, chunk_id


def build_map(rows: Sequence[JsonObj], name: str, allow_duplicate_keys: bool) -> Dict[Key, JsonObj]:
    out: Dict[Key, JsonObj] = {}
    dups: List[Key] = []
    for r in rows:
        k = key_of(r)
        if not k[0]:
            raise ValueError(f"{name}: row missing conversation_id")
        if k in out:
            dups.append(k)
            if not allow_duplicate_keys:
                raise ValueError(f"{name}: duplicate key {k}")
        out[k] = r
    if dups:
        log(f"[WARN] {name}: duplicate keys overwritten: {len(dups)}")
    return out


def is_forbidden_feature(name: str) -> bool:
    low = name.lower()
    return any(low.startswith(p) for p in FORBIDDEN_FEATURE_PREFIXES) or any(s in low for s in FORBIDDEN_FEATURE_SUBSTRINGS)


def is_coarse_stage1_feature(name: str) -> bool:
    low = name.lower()
    if name == "_outlier_feature_len":
        return True
    if any(s in low for s in COARSE_FEATURE_BLOCK_SUBSTRINGS):
        return False
    return any(s in low for s in COARSE_FEATURE_ALLOW_SUBSTRINGS)


def infer_feature_names(feature_rows: Sequence[JsonObj], explicit_feature_schema: str = "", coarse_filter_only: bool = False) -> List[str]:
    if explicit_feature_schema:
        obj = json.loads(Path(explicit_feature_schema).read_text(encoding="utf-8"))
        if isinstance(obj, list):
            names = [str(x) for x in obj]
        else:
            names = [str(x) for x in obj.get("feature_names", [])]
        if not names:
            raise ValueError("Explicit feature schema has no feature_names")
        return names

    names = set()
    metadata_keys = {
        "conversation_id", "chunk_id", "order_idx", "position_idx_in_row", "row_num_chunks",
        "section_type", "boundary_type", "current_section_title", "chunk_hash", "source_doc_id",
        "passage_idx", "is_supporting", "recall_source", "recall_sources", "min_action", "query_text",
        "num_chars", "num_words", "recall_label", "must_recall", "candidate_recall", "safe_drop",
        "true_label", "label", "label_gain", "label_weight", "label_quality", "label_source",
        "label_source_detail", "post_delta_label_source_detail", "prelabel", "prelabel_detail",
        "true_delta_nll", "delta_scored",
    }
    for r in feature_rows:
        for k, v in r.items():
            if k in metadata_keys:
                continue
            if isinstance(v, list):
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                names.add(k)
    names = {n for n in names if not is_forbidden_feature(n)}
    if coarse_filter_only:
        names = {n for n in names if is_coarse_stage1_feature(n)}
    ordered = sorted(names)
    ordered.append("_outlier_feature_len")
    if not ordered:
        raise ValueError("No usable feat_* columns found in train features.")
    return ordered


def feature_vector(row: JsonObj, feature_names: Sequence[str], strict: bool) -> Tuple[List[float], List[str]]:
    vals: List[float] = []
    missing: List[str] = []
    for name in feature_names:
        if name == "_outlier_feature_len":
            raw = row.get("_outlier_feature", [])
            vals.append(float(len(raw)) if isinstance(raw, list) else 0.0)
            continue
        if name not in row:
            missing.append(name)
            vals.append(0.0)
        else:
            vals.append(safe_float(row.get(name), 0.0))
    if strict and missing:
        raise ValueError(f"Missing required features for key={key_of(row)}: {missing[:20]}")
    return vals, missing


def feature_matrix_diagnostics(X: np.ndarray, feature_names: Sequence[str], top_k: int = 30) -> JsonObj:
    if X.size == 0:
        return {"num_features": len(feature_names), "zero_variance_features": [], "near_zero_variance_features": []}
    variances = np.var(X, axis=0)
    missing_or_bad = np.sum(~np.isfinite(X), axis=0)
    zero_var = [feature_names[i] for i, v in enumerate(variances) if float(v) <= 0.0]
    near_zero = [feature_names[i] for i, v in enumerate(variances) if 0.0 < float(v) < 1e-12]
    bad = [(feature_names[i], int(c)) for i, c in enumerate(missing_or_bad) if int(c) > 0]
    return {
        "num_features": len(feature_names),
        "zero_variance_features": zero_var[:top_k],
        "num_zero_variance_features": len(zero_var),
        "near_zero_variance_features": near_zero[:top_k],
        "num_near_zero_variance_features": len(near_zero),
        "non_finite_feature_counts_top": bad[:top_k],
    }


def compute_keep_ratio_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    group_sizes: Sequence[int],
    keep_ratios: Sequence[float],
) -> JsonObj:
    out: JsonObj = {}
    idx = 0
    per_ratio = {float(r): {"must": [], "positive": [], "avg_kept": []} for r in keep_ratios}
    for g in group_sizes:
        true_seg = y_true[idx:idx + g]
        pred_seg = y_score[idx:idx + g]
        order = np.argsort(-pred_seg)
        must_mask = true_seg >= 2.0
        pos_mask = true_seg > 0.0
        must_total = int(np.sum(must_mask))
        pos_total = int(np.sum(pos_mask))
        for ratio in keep_ratios:
            k = max(1, int(math.ceil(float(g) * float(ratio)))) if g > 0 else 0
            selected = order[:k]
            per_ratio[float(ratio)]["avg_kept"].append(float(k))
            if must_total > 0:
                per_ratio[float(ratio)]["must"].append(float(np.sum(must_mask[selected])) / float(must_total))
            if pos_total > 0:
                per_ratio[float(ratio)]["positive"].append(float(np.sum(pos_mask[selected])) / float(pos_total))
        idx += g
    for ratio, vals in per_ratio.items():
        key = str(ratio).rstrip("0").rstrip(".")
        out[f"keep@{key}_must_recall"] = float(np.mean(vals["must"])) if vals["must"] else 0.0
        out[f"keep@{key}_positive_recall"] = float(np.mean(vals["positive"])) if vals["positive"] else 0.0
        out[f"keep@{key}_avg_kept_chunks"] = float(np.mean(vals["avg_kept"])) if vals["avg_kept"] else 0.0
    return out


def compute_train_delta_thresholds(label_rows: Sequence[JsonObj]) -> Dict[str, float]:
    positives = sorted(
        safe_float(r.get("true_delta_nll", r.get("delta_target_mean_nll", 0.0)), 0.0)
        for r in label_rows
        if safe_float(r.get("true_delta_nll", r.get("delta_target_mean_nll", 0.0)), 0.0) > 0.0
    )
    if not positives:
        return {"p50": 0.0, "p80": 0.0, "p95": 0.0, "num_positive_delta": 0}
    arr = np.asarray(positives, dtype=float)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p80": float(np.percentile(arr, 80)),
        "p95": float(np.percentile(arr, 95)),
        "num_positive_delta": int(len(positives)),
    }


def infer_label_source_counts(rows: Sequence[JsonObj]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for r in rows:
        for key in ("label_gain", "true_label", "label", "recall_label"):
            if r.get(key) is not None and str(r.get(key)).strip() != "":
                counts[key] += 1
    return dict(counts)


def label_value(row: JsonObj, args: argparse.Namespace, delta_thresholds: Dict[str, float]) -> float:
    if args.label_field != "auto":
        return float(int(round(safe_float(row.get(args.label_field), 0.0))))

    if args.stage1_label_mode == "binary_recall":
        must_recall = safe_int(row.get("must_recall", 0), 0)
        candidate_recall = safe_int(row.get("candidate_recall", 0), 0)
        recall_label = str(row.get("recall_label", "")).strip().lower()
        if must_recall > 0 or candidate_recall > 0 or recall_label in {"must_recall", "candidate_recall"}:
            return 1.0
        return 0.0

    # Preferred Stage1 supervision order for the current data pipeline:
    # 1) explicit graded labels embedded in feature rows
    # 2) fallback current recall tags when graded labels are absent
    for key in ("label_gain", "true_label", "label"):
        if row.get(key) is not None and str(row.get(key)).strip() != "":
            return float(int(round(safe_float(row.get(key), 0.0))))

    must_recall = safe_int(row.get("must_recall", 0), 0)
    candidate_recall = safe_int(row.get("candidate_recall", 0), 0)
    safe_drop = safe_int(row.get("safe_drop", 0), 0)
    recall_label = str(row.get("recall_label", "")).strip().lower()

    if must_recall > 0 or recall_label == "must_recall":
        return 3.0
    if candidate_recall > 0 or recall_label == "candidate_recall":
        return 2.0
    if recall_label == "weak_relevance":
        return 1.0
    if safe_drop > 0 or recall_label == "safe_drop":
        return 0.0
    return float(int(args.uncertain_label_gain))


def feature_risk_score(row: JsonObj) -> float:
    risk_terms = [
        safe_float(row.get("feat_digit_ratio", 0.0)),
        safe_float(row.get("feat_numeric_token_ratio", 0.0)),
        safe_float(row.get("feat_date_ratio", 0.0)),
        safe_float(row.get("feat_money_ratio", 0.0)),
        safe_float(row.get("feat_percent_ratio", 0.0)),
        safe_float(row.get("feat_version_ratio", 0.0)),
        safe_float(row.get("feat_negation_exception_ratio", 0.0)),
        safe_float(row.get("feat_condition_ratio", 0.0)),
        safe_float(row.get("feat_path_api_ratio", 0.0)),
        safe_float(row.get("feat_risk_cue_ratio", 0.0)),
        safe_float(row.get("feat_entity_ratio", 0.0)),
        safe_float(row.get("feat_query_entity_overlap_ratio", 0.0)),
        safe_float(row.get("feat_high_idf_token_ratio", 0.0)),
        safe_float(row.get("feat_high_info_ratio", 0.0)),
    ]
    return max(risk_terms) if risk_terms else 0.0


def sample_weight_value(feature_row: JsonObj, label_row: JsonObj, label: float, args: argparse.Namespace, delta_thresholds: Dict[str, float]) -> float:
    if not args.use_sample_weights:
        return 1.0

    for key in ("stage1_sample_weight", "stage1_weight", "sample_weight", "label_weight"):
        if label_row.get(key) is not None and str(label_row.get(key)).strip() != "":
            return max(args.min_sample_weight, safe_float(label_row.get(key), 1.0))
        if feature_row.get(key) is not None and str(feature_row.get(key)).strip() != "":
            return max(args.min_sample_weight, safe_float(feature_row.get(key), 1.0))

    return 1.0


def prepare_dataset(
    features_path: str,
    labels_path: str,
    feature_names: Sequence[str],
    args: argparse.Namespace,
    delta_thresholds: Dict[str, float],
    split_name: str,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], List[int], List[Key], JsonObj, List[JsonObj]]:
    feats = load_jsonl(features_path)
    labs = maybe_load_jsonl(labels_path)
    supervision_mode = supervision_mode_for_split(labs)

    if labs:
        f_map = build_map(feats, f"{split_name}.features", args.allow_duplicate_keys)
        l_map = build_map(labs, f"{split_name}.labels", args.allow_duplicate_keys)

        f_keys = set(f_map)
        l_keys = set(l_map)
        missing_label = sorted(f_keys - l_keys)[:20]
        missing_feature = sorted(l_keys - f_keys)[:20]
        if f_keys != l_keys:
            raise ValueError(
                f"{split_name}: feature/label key mismatch. "
                f"features_without_labels={len(f_keys - l_keys)} examples={missing_label}; "
                f"labels_without_features={len(l_keys - f_keys)} examples={missing_feature}"
            )

        records: List[Tuple[str, int, int, JsonObj, JsonObj]] = []
        for k in f_keys:
            f = f_map[k]
            l = l_map[k]
            cid, chunk_id = k
            order_idx = safe_int(f.get("order_idx", l.get("order_idx", chunk_id)), chunk_id)
            records.append((cid, order_idx, chunk_id, f, l))
    else:
        records = []
        for f in feats:
            cid, chunk_id = key_of(f)
            order_idx = safe_int(f.get("order_idx", chunk_id), chunk_id)
            records.append((cid, order_idx, chunk_id, f, f))

    records.sort(key=lambda x: (x[0], x[1], x[2]))

    X: List[List[float]] = []
    y: List[float] = []
    weights: List[float] = []
    keys: List[Key] = []
    raw_rows: List[JsonObj] = []
    qids: List[str] = []
    missing_counter: Counter[str] = Counter()
    label_counter: Counter[str] = Counter()

    for cid, _order_idx, chunk_id, f, l in records:
        row, missing = feature_vector(f, feature_names, strict=args.strict_feature_schema)
        for m in missing:
            missing_counter[m] += 1
        lab = label_value(l, args, delta_thresholds)
        weight = sample_weight_value(f, l, lab, args, delta_thresholds)
        X.append(row)
        y.append(lab)
        weights.append(weight)
        keys.append((cid, chunk_id))
        raw_rows.append({**f, **l})
        qids.append(cid)
        label_counter[str(int(lab) if float(lab).is_integer() else lab)] += 1

    group_sizes: List[int] = []
    i = 0
    while i < len(qids):
        cid = qids[i]
        j = i + 1
        while j < len(qids) and qids[j] == cid:
            j += 1
        group_sizes.append(j - i)
        i = j

    if sum(group_sizes) != len(X):
        raise AssertionError(f"{split_name}: sum(group_sizes)={sum(group_sizes)} != n_samples={len(X)}")

    diag: JsonObj = {
        "features_rows": len(feats),
        "labels_rows": len(labs),
        "joined_rows": len(X),
        "groups": len(group_sizes),
        "coarse_filter_only": bool(args.coarse_filter_only),
        "stage1_label_mode": str(args.stage1_label_mode),
        "use_sample_weights": bool(args.use_sample_weights),
        "supervision_mode": supervision_mode,
        "embedded_label_field_counts": infer_label_source_counts(feats),
        "min_group_size": min(group_sizes) if group_sizes else 0,
        "max_group_size": max(group_sizes) if group_sizes else 0,
        "mean_group_size": statistics.mean(group_sizes) if group_sizes else 0.0,
        "missing_feature_top20": missing_counter.most_common(20),
        "label_distribution": dict(label_counter),
        "num_positive_labels": int(sum(1 for v in y if v > 0)),
        "num_must_labels": int(sum(1 for v in y if v >= (3 if args.stage1_label_mode == "coarse_gain" else 1))),
        "sample_weight_stats": {
            "mean": float(np.mean(weights)) if weights else 0.0,
            "min": float(np.min(weights)) if weights else 0.0,
            "max": float(np.max(weights)) if weights else 0.0,
        },
    }
    weight_arr = np.asarray(weights, dtype=np.float32) if args.use_sample_weights else None
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32), weight_arr, group_sizes, keys, diag, raw_rows


def mean_reciprocal_rank(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(-np.asarray(y_score))
    for rank, idx in enumerate(order, start=1):
        if y_true[idx] > 0:
            return 1.0 / rank
    return 0.0


def compute_ranking_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    group_sizes: Sequence[int],
    keep_ratios: Sequence[float] = (),
) -> JsonObj:
    idx = 0
    ndcg5_all: List[float] = []
    ndcg10_all: List[float] = []
    ndcg20_all: List[float] = []
    map_all: List[float] = []
    mrr_all: List[float] = []
    ndcg5_eval: List[float] = []
    ndcg10_eval: List[float] = []
    map_eval: List[float] = []
    mrr_eval: List[float] = []
    skipped_single = 0
    skipped_zero = 0

    for g in group_sizes:
        true_seg = y_true[idx:idx + g]
        pred_seg = y_score[idx:idx + g]
        pos_cnt = int(np.sum(true_seg > 0))
        if g <= 1:
            skipped_single += 1
        if pos_cnt == 0:
            skipped_zero += 1

        if g > 1:
            ndcg5_all.append(float(ndcg_score([true_seg], [pred_seg], k=5)))
            ndcg10_all.append(float(ndcg_score([true_seg], [pred_seg], k=10)))
            ndcg20_all.append(float(ndcg_score([true_seg], [pred_seg], k=20)))
        bin_true = (true_seg > 0).astype(int)
        if pos_cnt > 0:
            map_all.append(float(average_precision_score(bin_true, pred_seg)))
            mrr_all.append(float(mean_reciprocal_rank(bin_true, pred_seg)))
        else:
            map_all.append(0.0)
            mrr_all.append(0.0)

        if g > 1 and pos_cnt > 0:
            ndcg5_eval.append(float(ndcg_score([true_seg], [pred_seg], k=5)))
            ndcg10_eval.append(float(ndcg_score([true_seg], [pred_seg], k=10)))
            map_eval.append(float(average_precision_score(bin_true, pred_seg)))
            mrr_eval.append(float(mean_reciprocal_rank(bin_true, pred_seg)))
        idx += g

    def avg(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    metrics: JsonObj = {
        "all_groups_ndcg@5": avg(ndcg5_all),
        "all_groups_ndcg@10": avg(ndcg10_all),
        "all_groups_ndcg@20": avg(ndcg20_all),
        "all_groups_map": avg(map_all),
        "all_groups_mrr": avg(mrr_all),
        "evaluated_nonzero_multichunk_ndcg@5": avg(ndcg5_eval),
        "evaluated_nonzero_multichunk_ndcg@10": avg(ndcg10_eval),
        "evaluated_nonzero_multichunk_map": avg(map_eval),
        "evaluated_nonzero_multichunk_mrr": avg(mrr_eval),
        "num_groups": int(len(group_sizes)),
        "evaluated_nonzero_multichunk_groups": int(len(ndcg5_eval)),
        "skipped_single_chunk_groups": int(skipped_single),
        "skipped_zero_positive_groups": int(skipped_zero),
    }
    if keep_ratios:
        metrics.update(compute_keep_ratio_metrics(y_true, y_score, group_sizes, keep_ratios))
    return metrics


def build_prediction_rows(
    rows: Sequence[JsonObj],
    keys: Sequence[Key],
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> List[JsonObj]:
    out: List[JsonObj] = []
    for row, key, label, score in zip(rows, keys, y_true.tolist(), y_score.tolist()):
        out.append({
            "conversation_id": key[0],
            "chunk_id": key[1],
            "order_idx": safe_int(row.get("order_idx", key[1]), key[1]),
            "score": float(score),
            "label": float(label),
            "label_gain": safe_float(row.get("label_gain", 0.0), 0.0),
            "true_label": safe_float(row.get("true_label", 0.0), 0.0),
            "must_recall": safe_int(row.get("must_recall", 0), 0),
            "candidate_recall": safe_int(row.get("candidate_recall", 0), 0),
            "safe_drop": safe_int(row.get("safe_drop", 0), 0),
            "recall_label": str(row.get("recall_label", "")),
        })
    return out


def train_ranker(args: argparse.Namespace) -> None:
    train_features_rows = load_jsonl(args.train_features)
    train_labels_rows = maybe_load_jsonl(args.train_labels)
    feature_names = infer_feature_names(train_features_rows, args.feature_schema_in, coarse_filter_only=args.coarse_filter_only)
    if any(is_forbidden_feature(n) for n in feature_names):
        bad = [n for n in feature_names if is_forbidden_feature(n)]
        raise ValueError(f"Forbidden/oracle feature names detected: {bad[:20]}")

    supervision_rows_for_thresholds = train_labels_rows or train_features_rows
    delta_thresholds = compute_train_delta_thresholds(supervision_rows_for_thresholds)
    log(f"[INFO] Feature count: {len(feature_names)}")
    log(f"[INFO] Coarse feature filter enabled: {args.coarse_filter_only}")
    log(f"[INFO] Label mode: {args.stage1_label_mode}")
    log(f"[INFO] Label resolution order: explicit label_gain/true_label/label -> current recall tags (must_recall/candidate_recall/weak_relevance/safe_drop) -> uncertain_label_gain")
    log(f"[INFO] Sample weights enabled: {args.use_sample_weights}")
    log(f"[INFO] Delta thresholds for derived label diagnostics: {delta_thresholds}")

    X_train, y_train, w_train, group_train, train_keys, diag_train, train_rows = prepare_dataset(
        args.train_features, args.train_labels, feature_names, args, delta_thresholds, "train"
    )
    X_val, y_val, w_val, group_val, val_keys, diag_val, val_rows = prepare_dataset(
        args.val_features, args.val_labels, feature_names, args, delta_thresholds, "val"
    )
    X_test, y_test, w_test, group_test, test_keys, diag_test, test_rows = prepare_dataset(
        args.test_features, args.test_labels, feature_names, args, delta_thresholds, "test"
    )

    if X_train.shape[1] != len(feature_names):
        raise AssertionError("Feature dimension does not match schema length")

    train_data = lgb.Dataset(X_train, label=y_train, weight=w_train, group=group_train, feature_name=list(feature_names), free_raw_data=False)
    val_data = lgb.Dataset(X_val, label=y_val, weight=w_val, group=group_val, feature_name=list(feature_names), reference=train_data, free_raw_data=False)

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": args.ndcg_eval_at,
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "feature_fraction": args.feature_fraction,
        "bagging_fraction": args.bagging_fraction,
        "bagging_freq": args.bagging_freq,
        "min_child_samples": args.min_child_samples,
        "lambda_l2": args.lambda_l2,
        "verbosity": -1,
        "seed": args.seed,
        "num_threads": args.num_threads,
        "deterministic": True,
        "force_col_wise": True,
        "feature_pre_filter": False,
    }
    if args.label_gain_json:
        params["label_gain"] = json.loads(args.label_gain_json)
    else:
        max_label = int(max(float(np.max(y_train)), float(np.max(y_val)), float(np.max(y_test)))) if len(y_train) else 0
        auto_label_gain = [0, 1]
        while len(auto_label_gain) <= max_label:
            auto_label_gain.append(auto_label_gain[-1] * 2 + 1)
        params["label_gain"] = auto_label_gain[: max_label + 1]

    log(f"[INFO] Training samples: {len(y_train)}, groups: {len(group_train)}, positive={int(np.sum(y_train > 0))}, must={int(np.sum(y_train >= 2))}")
    log(f"[INFO] Validation samples: {len(y_val)}, groups: {len(group_val)}, positive={int(np.sum(y_val > 0))}, must={int(np.sum(y_val >= 2))}")

    model = lgb.train(
        params,
        train_data,
        num_boost_round=args.num_boost_round,
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=args.early_stopping_rounds),
            lgb.log_evaluation(period=args.log_period),
        ],
    )

    y_pred_train = model.predict(X_train, num_iteration=model.best_iteration)
    y_pred_val = model.predict(X_val, num_iteration=model.best_iteration)
    y_pred_test = model.predict(X_test, num_iteration=model.best_iteration)

    train_pred_rows = build_prediction_rows(train_rows, train_keys, y_train, y_pred_train)
    val_pred_rows = build_prediction_rows(val_rows, val_keys, y_val, y_pred_val)
    test_pred_rows = build_prediction_rows(test_rows, test_keys, y_test, y_pred_test)

    metrics = {
        "train": compute_ranking_metrics(y_train, y_pred_train, group_train, args.keep_ratio_eval),
        "val": compute_ranking_metrics(y_val, y_pred_val, group_val, args.keep_ratio_eval),
        "test": compute_ranking_metrics(y_test, y_pred_test, group_test, args.keep_ratio_eval),
    }
    log("[INFO] Test metrics: " + json.dumps(metrics["test"], ensure_ascii=False))

    ensure_parent(args.model_out)
    model.save_model(args.model_out)
    with open(Path(args.model_out).with_suffix(".pkl"), "wb") as f:
        pickle.dump(model, f)

    schema_path = args.feature_schema_out or str(Path(args.model_out).with_suffix(".feature_schema.json"))
    metrics_path = args.metrics_out or str(Path(args.model_out).with_suffix(".metrics.json"))
    train_predictions_path = args.train_predictions_out or str(Path(args.model_out).with_suffix(".train_predictions.jsonl"))
    val_predictions_path = args.val_predictions_out or str(Path(args.model_out).with_suffix(".val_predictions.jsonl"))
    test_predictions_path = args.test_predictions_out or str(Path(args.model_out).with_suffix(".test_predictions.jsonl"))
    schema = {
        "schema_name": "atfree_stage1_coarse_recall_ranker_feature_schema_v1",
        "feature_names": feature_names,
        "schema_hash": sha256_text(json.dumps(feature_names, ensure_ascii=False)),
        "construction": "sorted union of non-list numeric train columns + _outlier_feature_len; optionally restricted to a coarse high-recall Stage1 subset that still retains strong non-leaky ranking signals even when they do not use the feat_ prefix; forbidden oracle fields blocked",
        "num_features": len(feature_names),
        "forbidden_feature_prefixes": list(FORBIDDEN_FEATURE_PREFIXES),
        "forbidden_feature_substrings": list(FORBIDDEN_FEATURE_SUBSTRINGS),
        "training_objective": "stage1_coarse_recall_grouped_ranking",
        "default_supervision": "feature_rows_embedded_labels",
        "default_label_priority": ["label_gain", "true_label", "label", "must_recall/candidate_recall/weak_relevance/safe_drop"],
        "stage1_label_mode": str(args.stage1_label_mode),
        "sample_weights_enabled": bool(args.use_sample_weights),
        "primary_eval_focus": ["keep@0.2_must_recall", "keep@0.3_must_recall", "keep@0.4_must_recall", "keep@0.5_must_recall", "keep@0.6_must_recall", "keep@0.2_positive_recall", "keep@0.3_positive_recall", "keep@0.4_positive_recall", "keep@0.5_positive_recall", "keep@0.6_positive_recall"],
    }
    write_json(schema_path, schema)
    write_jsonl(train_predictions_path, train_pred_rows)
    write_jsonl(val_predictions_path, val_pred_rows)
    write_jsonl(test_predictions_path, test_pred_rows)

    diagnostics = {
        "status": "complete",
        "model_out": args.model_out,
        "pkl_out": str(Path(args.model_out).with_suffix(".pkl")),
        "train_predictions_out": train_predictions_path,
        "val_predictions_out": val_predictions_path,
        "test_predictions_out": test_predictions_path,
        "feature_schema_out": schema_path,
        "best_iteration": int(model.best_iteration or 0),
        "feature_schema": schema,
        "delta_thresholds": delta_thresholds,
        "params": params,
        "args": vars(args),
        "datasets": {
            "train": diag_train,
            "val": diag_val,
            "test": diag_test,
        },
        "feature_matrix_diagnostics": {
            "train": feature_matrix_diagnostics(X_train, feature_names),
            "val": feature_matrix_diagnostics(X_val, feature_names),
            "test": feature_matrix_diagnostics(X_test, feature_names),
        },
        "metrics": metrics,
        "hashes": {
            "train_features_sha256": sha256_file(args.train_features),
            "train_labels_sha256": sha256_file(args.train_labels),
            "val_features_sha256": sha256_file(args.val_features),
            "val_labels_sha256": sha256_file(args.val_labels),
            "test_features_sha256": sha256_file(args.test_features),
            "test_labels_sha256": sha256_file(args.test_labels),
        },
    }
    write_json(metrics_path, diagnostics)
    log(f"[INFO] Model saved: {args.model_out}")
    log(f"[INFO] Feature schema saved: {schema_path}")
    log(f"[INFO] Train predictions saved: {train_predictions_path}")
    log(f"[INFO] Val predictions saved: {val_predictions_path}")
    log(f"[INFO] Test predictions saved: {test_predictions_path}")
    log(f"[INFO] Metrics saved: {metrics_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AtFree Stage1 coarse recall LambdaMART ranker trainer")
    p.add_argument("--train_features", required=True)
    p.add_argument("--train_labels", default="", help="Optional labels JSONL fallback. Default coarse recall training reads supervision directly from train feature rows.")
    p.add_argument("--val_features", required=True)
    p.add_argument("--val_labels", default="", help="Optional labels JSONL fallback. Default coarse recall training reads supervision directly from val feature rows.")
    p.add_argument("--test_features", required=True)
    p.add_argument("--test_labels", default="", help="Optional labels JSONL fallback. Default coarse recall training reads supervision directly from test feature rows.")
    p.add_argument("--model_out", required=True)
    p.add_argument("--feature_schema_in", default="", help="Optional existing schema JSON. Normally leave empty for training.")
    p.add_argument("--feature_schema_out", default="", help="Where to save feature_schema.json. Defaults next to model_out.")
    p.add_argument("--metrics_out", default="", help="Where to save metrics/diagnostics JSON. Defaults next to model_out.")
    p.add_argument("--train_predictions_out", default="", help="Optional train prediction JSONL path. Defaults next to model_out.")
    p.add_argument("--val_predictions_out", default="", help="Optional val prediction JSONL path. Defaults next to model_out.")
    p.add_argument("--test_predictions_out", default="", help="Optional test prediction JSONL path. Defaults next to model_out.")

    p.add_argument("--label_field", default="auto", help="auto, true_label, label_gain, or any numeric label field")
    p.add_argument("--stage1_label_mode", choices=["binary_recall", "coarse_gain"], default="coarse_gain", help="binary_recall uses must/candidate as positives; coarse_gain uses graded 3/2/1/0 supervision.")
    p.add_argument("--coarse_filter_only", action=argparse.BooleanOptionalAction, default=True, help="Restrict Stage1 to a coarse high-recall feature subset.")
    p.add_argument("--use_sample_weights", action=argparse.BooleanOptionalAction, default=True, help="Use stage1_sample_weight/stage1_weight/sample_weight when available.")
    p.add_argument("--min_sample_weight", type=float, default=1e-3, help="Lower bound applied to sample weights when enabled.")
    p.add_argument("--uncertain_label_gain", type=int, default=1, help="Integer gain assigned to uncertain rows in Stage1 coarse recall mode")
    p.add_argument("--label_gain_json", default="", help="Optional JSON list for LightGBM label_gain.")

    p.add_argument("--strict_feature_schema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--allow_duplicate_keys", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--seed", type=int, default=20260426)

    p.add_argument("--learning_rate", type=float, default=0.05)
    p.add_argument("--num_leaves", type=int, default=255)
    p.add_argument("--max_depth", type=int, default=10)
    p.add_argument("--feature_fraction", type=float, default=0.9)
    p.add_argument("--bagging_fraction", type=float, default=0.8)
    p.add_argument("--bagging_freq", type=int, default=1)
    p.add_argument("--min_child_samples", type=int, default=200)
    p.add_argument("--lambda_l2", type=float, default=1.0)
    p.add_argument("--num_boost_round", type=int, default=3000)
    p.add_argument("--early_stopping_rounds", type=int, default=200)
    p.add_argument("--log_period", type=int, default=50)
    p.add_argument("--ndcg_eval_at", nargs="+", type=int, default=[5, 10, 20])
    p.add_argument("--keep_ratio_eval", nargs="+", type=float, default=[0.2, 0.3, 0.4, 0.5, 0.6], help="Keep-ratio recall diagnostics for Stage1 coarse recall behavior.")
    p.add_argument("--num_threads", type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    train_ranker(parse_args())
