#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import lightgbm as lgb
import numpy as np

JsonObj = Dict[str, Any]
Key = Tuple[str, int]
HashKey = Tuple[str, str, int]


def sfloat(x: Any, d: float = 0.0) -> float:
    try:
        y = float(x)
        if math.isnan(y) or math.isinf(y):
            return d
        return y
    except Exception:
        return d


def sint(x: Any, d: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return d


def load_jsonl(path: str | Path) -> List[JsonObj]:
    rows: List[JsonObj] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except Exception as e:
                raise ValueError(f"Bad JSON in {path} line {line_no}: {e}") from e
    return rows


def iter_jsonl(path: str | Path) -> Iterable[JsonObj]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except Exception as e:
                raise ValueError(f"Bad JSON in {path} line {line_no}: {e}") from e


def write_json(path: str | Path, obj: JsonObj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def key_of(row: JsonObj, fallback_conversation_id: str = "") -> Key:
    conversation_id = str(row.get("conversation_id") or fallback_conversation_id or "")
    return conversation_id, sint(row.get("chunk_id", -1), -1)


def hash_key_of(row: JsonObj, fallback_conversation_id: str = "") -> HashKey:
    conversation_id = str(row.get("conversation_id") or fallback_conversation_id or "")
    source_doc_id = str(row.get("source_doc_id", "") or "")
    return conversation_id, source_doc_id, sint(row.get("chunk_id", -1), -1)


def load_feature_names(path: str | Path) -> List[str]:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    names = [str(x) for x in obj.get("feature_names", [])]
    if not names:
        raise ValueError(f"Empty feature_names in {path}")
    return names


def feature_vector(item: JsonObj, feature_names: Sequence[str], strict: bool) -> List[float]:
    vals: List[float] = []
    missing: List[str] = []
    for name in feature_names:
        if name == "_outlier_feature_len":
            raw = item.get("_outlier_feature", [])
            vals.append(float(len(raw)) if isinstance(raw, list) else 0.0)
            continue
        if name not in item:
            vals.append(0.0)
            missing.append(name)
        else:
            vals.append(sfloat(item.get(name), 0.0))
    if strict and missing:
        raise ValueError(
            f"Missing Stage1 features for conversation_id={item.get('conversation_id')} "
            f"chunk_id={item.get('chunk_id')}: {missing[:20]}"
        )
    return vals


def row_source_items(row: JsonObj) -> List[JsonObj]:
    for key in ("original_items", "semantic_chunks", "all_items", "items", "remaining_items_stage1", "stage2_items"):
        arr = row.get(key)
        if isinstance(arr, list) and arr:
            return [dict(x) for x in arr]
    return []


def item_sort_key(item: JsonObj) -> Tuple[int, int]:
    return sint(item.get("order_idx", 10**9), 10**9), sint(item.get("chunk_id", 10**9), 10**9)


def build_feature_maps(path: str | Path) -> Tuple[Dict[Key, JsonObj], Dict[HashKey, JsonObj]]:
    by_key: Dict[Key, JsonObj] = {}
    by_hash_key: Dict[HashKey, JsonObj] = {}
    for row in load_jsonl(path):
        by_key[key_of(row)] = row
        by_hash_key[hash_key_of(row)] = row
    return by_key, by_hash_key


def merge_feature_row(
    item: JsonObj,
    row: JsonObj,
    feature_map: Dict[Key, JsonObj],
    feature_hash_map: Dict[HashKey, JsonObj],
) -> JsonObj:
    fallback_conversation_id = str(row.get("conversation_id", "") or "")
    lookup_item = dict(item)
    if not lookup_item.get("conversation_id") and fallback_conversation_id:
        lookup_item["conversation_id"] = fallback_conversation_id

    feat = feature_map.get(key_of(lookup_item))
    if feat is None:
        feat = feature_hash_map.get(hash_key_of(lookup_item))
    if feat is None:
        return lookup_item

    merged = dict(feat)
    merged.update(lookup_item)
    for k, v in feat.items():
        if not k.startswith("__"):
            merged[k] = v if k not in lookup_item or k.startswith("feat_") else merged[k]
    merged.update(lookup_item)
    return merged


def apply_stage1_to_row(
    row: JsonObj,
    model: Any,
    feature_names: Sequence[str],
    feature_map: Dict[Key, JsonObj],
    feature_hash_map: Dict[HashKey, JsonObj],
    keep_ratio: float,
    strict_schema: bool,
) -> JsonObj:
    source_items = row_source_items(row)
    if not source_items:
        out = dict(row)
        out["items"] = []
        out["remaining_items_stage1"] = []
        out["original_items"] = []
        out["stage1_online_applied"] = False
        out["stage1_selected_count"] = 0
        out["stage1_total_count"] = 0
        return out

    scored: List[JsonObj] = []
    for item in source_items:
        merged = merge_feature_row(item, row, feature_map, feature_hash_map)
        vec = np.asarray([feature_vector(merged, feature_names, strict_schema)], dtype=np.float32)
        pred = float(model.predict(vec, num_iteration=model.best_iteration)[0])
        merged["stage1_score"] = pred
        merged["ranker_score"] = pred
        merged["stage1_model_score"] = pred
        scored.append(merged)

    ranked = sorted(scored, key=lambda x: (-sfloat(x.get("stage1_score", 0.0), 0.0), item_sort_key(x)))
    k = max(1, int(math.ceil(len(ranked) * max(0.0, min(1.0, keep_ratio)))))
    selected = sorted(ranked[:k], key=item_sort_key)
    ordered_all = sorted(scored, key=item_sort_key)

    out = dict(row)
    out["original_items"] = ordered_all
    out["items"] = selected
    out["remaining_items_stage1"] = selected
    out["stage1_online_applied"] = True
    out["stage1_keep_ratio"] = float(keep_ratio)
    out["stage1_score_field"] = "stage1_score"
    out["stage1_sort_direction"] = "desc"
    out["stage1_selected_count"] = len(selected)
    out["stage1_total_count"] = len(scored)
    out["stage1_selected_chunk_ids"] = [x.get("chunk_id") for x in selected]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply trained Stage1 ranker to grouped JSONL and write strict Stage1->Stage2 bridge data.")
    ap.add_argument("--input_grouped_jsonl", required=True)
    ap.add_argument("--features_jsonl", required=True)
    ap.add_argument("--stage1_model_txt", required=True)
    ap.add_argument("--stage1_feature_schema", required=True)
    ap.add_argument("--output_jsonl", required=True)
    ap.add_argument("--summary_json", default="")
    ap.add_argument("--keep_ratio", type=float, default=0.85)
    ap.add_argument("--strict_feature_schema", action="store_true")
    ap.add_argument("--progress_every", type=int, default=100)
    args = ap.parse_args()

    feature_names = load_feature_names(args.stage1_feature_schema)
    feature_map, feature_hash_map = build_feature_maps(args.features_jsonl)
    model = lgb.Booster(model_file=args.stage1_model_txt)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    rows_with_items = 0
    total_candidates = 0
    total_selected = 0

    with out_path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(iter_jsonl(args.input_grouped_jsonl), start=1):
            out = apply_stage1_to_row(
                row=row,
                model=model,
                feature_names=feature_names,
                feature_map=feature_map,
                feature_hash_map=feature_hash_map,
                keep_ratio=args.keep_ratio,
                strict_schema=bool(args.strict_feature_schema),
            )
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            total_rows += 1
            n_total = int(out.get("stage1_total_count", 0))
            n_sel = int(out.get("stage1_selected_count", 0))
            if n_total > 0:
                rows_with_items += 1
            total_candidates += n_total
            total_selected += n_sel
            if args.progress_every > 0 and idx % args.progress_every == 0:
                print(
                    f"rows={idx} rows_with_items={rows_with_items} avg_total={total_candidates / max(1, rows_with_items):.2f} avg_selected={total_selected / max(1, rows_with_items):.2f}",
                    flush=True,
                )

    summary = {
        "input_grouped_jsonl": args.input_grouped_jsonl,
        "features_jsonl": args.features_jsonl,
        "stage1_model_txt": args.stage1_model_txt,
        "stage1_feature_schema": args.stage1_feature_schema,
        "output_jsonl": args.output_jsonl,
        "keep_ratio": float(args.keep_ratio),
        "strict_feature_schema": bool(args.strict_feature_schema),
        "feature_count": len(feature_names),
        "num_rows": total_rows,
        "rows_with_items": rows_with_items,
        "avg_total_chunks_per_row": (total_candidates / max(1, rows_with_items)),
        "avg_selected_chunks_per_row": (total_selected / max(1, rows_with_items)),
        "effective_keep_ratio": (total_selected / max(1, total_candidates)),
    }
    summary_path = args.summary_json or str(out_path.with_suffix(".summary.json"))
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
