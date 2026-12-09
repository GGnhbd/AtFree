#!/usr/bin/env python3
"""Sweep Stage1 keep ratios without running the LLM.

This script applies the Stage1 LightGBM ranker to chunk-level rows and reports
label-recall diagnostics such as must_recall retention and safe_drop removal.
It is intended for choosing a high-recall Stage1 coarse-filter budget before
running Stage2/LLM evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[0]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.atfree_eval.evaluate_atfree_optimized import (  # noqa: E402
    JsonObj,
    build_stage1_feature_map,
    feature_vector_from_item,
    key_of_item,
    load_feature_names,
    load_jsonl,
    merge_stage1_features,
    row_source_items,
    sfloat,
    sint,
)


def truthy_label(item: JsonObj, key: str) -> bool:
    return sfloat(item.get(key, 0.0), 0.0) > 0.0


def token_cost(item: JsonObj) -> float:
    for key in ("_text_token_cost", "token_cost", "_token_cost", "num_words", "num_chars"):
        val = item.get(key)
        if isinstance(val, (int, float)) and float(val) > 0:
            if key == "num_chars":
                return max(1.0, float(val) / 4.0)
            return float(val)
    txt = str(item.get("selection_text") or item.get("text") or "")
    return max(1.0, len(txt.split())) if txt else 1.0


def score_rows(
    rows: List[JsonObj],
    model: Any,
    feature_names: List[str],
    feature_map: Dict[Tuple[str, int], JsonObj],
    score_field: str,
    strict_features: bool,
) -> List[JsonObj]:
    out: List[JsonObj] = []
    for row in rows:
        scored: List[JsonObj] = []
        for item in row_source_items(row):
            x = merge_stage1_features(item, feature_map)
            vec = np.asarray([feature_vector_from_item(x, feature_names, strict_features)], dtype=float)
            pred = float(model.predict(vec, num_iteration=model.best_iteration)[0])
            x[score_field] = pred
            x["stage1_model_score"] = pred
            scored.append(x)
        ranked = sorted(scored, key=lambda x: (-sfloat(x.get(score_field, 0.0), 0.0), key_of_item(x)))
        out.append({**row, "_stage1_ranked_items": ranked})
    return out


def summarize_ratio(rows: List[JsonObj], keep_ratio: float) -> JsonObj:
    total_chunks = 0
    kept_chunks = 0
    total_tokens = 0.0
    kept_tokens = 0.0

    total_must = 0
    kept_must = 0
    total_candidate = 0
    kept_candidate = 0
    total_positive = 0
    kept_positive = 0
    total_safe = 0
    removed_safe = 0

    rows_with_must = 0
    rows_all_must_kept = 0
    rows_any_must_kept = 0
    per_row_must_recall: List[float] = []
    per_row_safe_removed: List[float] = []

    for row in rows:
        ranked = list(row.get("_stage1_ranked_items", []))
        n = len(ranked)
        if n == 0:
            continue
        k = max(1, math.ceil(n * max(0.0, min(1.0, keep_ratio))))
        selected = ranked[:k]
        selected_ids = {sint(x.get("chunk_id", -1), -1) for x in selected}

        total_chunks += n
        kept_chunks += len(selected)
        row_total_tokens = sum(token_cost(x) for x in ranked)
        row_kept_tokens = sum(token_cost(x) for x in selected)
        total_tokens += row_total_tokens
        kept_tokens += row_kept_tokens

        row_must = [x for x in ranked if truthy_label(x, "must_recall")]
        row_candidate = [x for x in ranked if truthy_label(x, "candidate_recall")]
        row_safe = [x for x in ranked if truthy_label(x, "safe_drop")]
        row_positive = [x for x in ranked if truthy_label(x, "must_recall") or truthy_label(x, "candidate_recall")]

        row_kept_must = sum(1 for x in row_must if sint(x.get("chunk_id", -1), -1) in selected_ids)
        row_kept_candidate = sum(1 for x in row_candidate if sint(x.get("chunk_id", -1), -1) in selected_ids)
        row_kept_positive = sum(1 for x in row_positive if sint(x.get("chunk_id", -1), -1) in selected_ids)
        row_removed_safe = sum(1 for x in row_safe if sint(x.get("chunk_id", -1), -1) not in selected_ids)

        total_must += len(row_must)
        kept_must += row_kept_must
        total_candidate += len(row_candidate)
        kept_candidate += row_kept_candidate
        total_positive += len(row_positive)
        kept_positive += row_kept_positive
        total_safe += len(row_safe)
        removed_safe += row_removed_safe

        if row_must:
            rows_with_must += 1
            if row_kept_must == len(row_must):
                rows_all_must_kept += 1
            if row_kept_must > 0:
                rows_any_must_kept += 1
            per_row_must_recall.append(row_kept_must / max(1, len(row_must)))
        if row_safe:
            per_row_safe_removed.append(row_removed_safe / max(1, len(row_safe)))

    return {
        "keep_ratio": keep_ratio,
        "num_rows": len(rows),
        "total_chunks": total_chunks,
        "kept_chunks": kept_chunks,
        "actual_kept_chunk_ratio": kept_chunks / max(1, total_chunks),
        "avg_kept_chunks_per_row": kept_chunks / max(1, len(rows)),
        "total_token_cost_est": total_tokens,
        "kept_token_cost_est": kept_tokens,
        "actual_kept_token_ratio_est": kept_tokens / max(1.0, total_tokens),
        "total_must_recall_chunks": total_must,
        "kept_must_recall_chunks": kept_must,
        "must_recall_chunk_recall": kept_must / max(1, total_must),
        "rows_with_must_recall": rows_with_must,
        "row_all_must_recall_rate": rows_all_must_kept / max(1, rows_with_must),
        "row_any_must_recall_rate": rows_any_must_kept / max(1, rows_with_must),
        "avg_row_must_recall": mean(per_row_must_recall) if per_row_must_recall else 0.0,
        "total_candidate_recall_chunks": total_candidate,
        "kept_candidate_recall_chunks": kept_candidate,
        "candidate_recall_chunk_recall": kept_candidate / max(1, total_candidate),
        "total_positive_chunks": total_positive,
        "kept_positive_chunks": kept_positive,
        "positive_chunk_recall": kept_positive / max(1, total_positive),
        "total_safe_drop_chunks": total_safe,
        "removed_safe_drop_chunks": removed_safe,
        "safe_drop_removal_rate": removed_safe / max(1, total_safe),
        "avg_row_safe_drop_removal_rate": mean(per_row_safe_removed) if per_row_safe_removed else 0.0,
        "label_warning": "no must_recall labels found; use a labeled grouped JSONL for recall diagnostics" if total_must == 0 else "",
    }


def write_outputs(out_dir: Path, rows: List[JsonObj]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "stage1_recall_sweep.summary.json"
    csv_path = out_dir / "stage1_recall_sweep.summary.csv"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if rows:
        keys = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
    print(f"[OK] wrote {json_path}")
    print(f"[OK] wrote {csv_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sweep Stage1 keep ratios and report label recall without LLM generation.")
    ap.add_argument("--input_jsonl", required=True, help="Grouped JSONL with chunk labels such as must_recall/safe_drop.")
    ap.add_argument("--stage1_features_jsonl", required=True, help="Flat Stage1 feature JSONL.")
    ap.add_argument("--stage1_model_txt", required=True)
    ap.add_argument("--stage1_feature_schema", required=True)
    ap.add_argument("--ratios", nargs="+", type=float, default=[0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    ap.add_argument("--score_field", default="rank_by_stage1_priority")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--strict_features", action="store_true")
    ap.add_argument("--output_dir", default=str(ROOT / "results" / "stage1_recall_sweep"))
    args = ap.parse_args()

    rows = load_jsonl(args.input_jsonl, limit=args.max_samples)
    feature_names = load_feature_names(args.stage1_feature_schema)
    feature_map = build_stage1_feature_map(args.stage1_features_jsonl)
    model = lgb.Booster(model_file=args.stage1_model_txt)

    print(f"[INFO] rows={len(rows)} features={len(feature_map)} ratios={args.ratios}")
    scored_rows = score_rows(rows, model, feature_names, feature_map, args.score_field, args.strict_features)
    summaries = [summarize_ratio(scored_rows, r) for r in args.ratios]

    print("\nkeep_ratio\tmust_recall\tall_must_rows\tsafe_drop_removed\tkept_chunks\tkept_tokens")
    for s in summaries:
        print(
            f"{s['keep_ratio']:.2f}\t"
            f"{s['must_recall_chunk_recall']:.4f}\t"
            f"{s['row_all_must_recall_rate']:.4f}\t"
            f"{s['safe_drop_removal_rate']:.4f}\t"
            f"{s['actual_kept_chunk_ratio']:.4f}\t"
            f"{s['actual_kept_token_ratio_est']:.4f}"
        )
    if summaries and summaries[0].get("label_warning"):
        print(f"\n[WARN] {summaries[0]['label_warning']}")

    write_outputs(Path(args.output_dir), summaries)


if __name__ == "__main__":
    main()
