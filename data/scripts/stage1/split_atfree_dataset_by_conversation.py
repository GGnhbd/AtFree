#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
split_atfree_dataset_by_conversation.py

Split AtFree grouped/flat datasets into train / val / test by conversation_id,
ensuring no leakage across splits.

Recommended reordered pipeline
------------------------------
1) preprocess -> grouped_data.jsonl
2) split grouped_data.jsonl and save conversation_id -> split mapping
3) extract features from each grouped split or apply the same split map to flat feature rows
4) generate/apply labels with the same split mapping
5) train -> evaluate

Supported inputs
----------------
1) grouped JSONL: one row per conversation/sample
2) flat JSONL: one row per chunk/item, containing conversation_id

Typical usage
-------------
- First split grouped dataset and save conversation_id -> split mapping
- Then apply the same mapping to flat dataset such as features or labels
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                log(f"[WARN] bad json line {line_no}: {e}")
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_text(path: str, text: str) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def normalize_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def get_conversation_id(row: Dict[str, Any]) -> str:
    return normalize_text(
        row.get("conversation_id")
        or row.get("group_id")
        or row.get("id")
        or row.get("conv_id")
        or ""
    )


def derive_stratify_value(row: Dict[str, Any], stratify_field: str) -> str:
    if not stratify_field:
        return "ALL"

    value = row.get(stratify_field, None)
    if value is not None:
        return normalize_text(value)

    if stratify_field == "num_chunks_bin":
        num_items = row.get("row_num_items", row.get("num_chunks", None))
        try:
            n = int(num_items)
            if n <= 4:
                return "n_le_4"
            if n <= 8:
                return "n_5_8"
            if n <= 12:
                return "n_9_12"
            return "n_gt_12"
        except Exception:
            return "UNKNOWN"

    if stratify_field == "positive_count_bin":
        pos = (
            row.get("row_positive_count_hybrid_eps_topk", None)
            or row.get("row_positive_count_row_topk", None)
            or row.get("row_positive_count_delta_gt_eps", None)
        )
        try:
            p = int(pos)
            if p <= 1:
                return "p_le_1"
            if p <= 3:
                return "p_2_3"
            if p <= 5:
                return "p_4_5"
            return "p_gt_5"
        except Exception:
            return "UNKNOWN"

    return "UNKNOWN"



def get_split_group_id(row: Dict[str, Any], split_group_field: str) -> str:
    """Return a higher-level grouping key used to prevent source/template leakage.

    Examples: source_doc_id, document_id, query_template_id. If no field is
    provided or the field is missing, fall back to conversation_id.
    """
    cid = get_conversation_id(row)
    if not split_group_field:
        return cid
    val = normalize_text(row.get(split_group_field))
    return val or cid

def allocate_counts(n: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[int, int, int]:
    train_n = int(round(n * train_ratio))
    val_n = int(round(n * val_ratio))
    test_n = n - train_n - val_n
    if test_n < 0:
        test_n = 0
        total = train_n + val_n + test_n
        overflow = total - n
        if overflow > 0:
            train_n = max(0, train_n - overflow)
    total = train_n + val_n + test_n
    if total != n:
        test_n += (n - total)
    return train_n, val_n, test_n


def create_split_map(
    rows: List[Dict[str, Any]],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    stratify_field: str,
    split_group_field: str = "",
) -> List[Dict[str, str]]:
    """Create split assignments without conversation leakage and optional source leakage.

    When split_group_field is set, all conversations sharing that field are
    assigned to the same split. This is recommended for source_doc_id or
    query_template_id when the same document/template can appear in multiple
    conversations.
    """
    rng = random.Random(seed)

    rep_by_conv: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        cid = get_conversation_id(row)
        if not cid:
            continue
        if cid not in rep_by_conv:
            rep_by_conv[cid] = row

    if not rep_by_conv:
        raise ValueError("No conversation_id found in input rows.")

    cids_by_unit: Dict[str, List[str]] = defaultdict(list)
    rep_by_unit: Dict[str, Dict[str, Any]] = {}
    for cid, row in rep_by_conv.items():
        unit = get_split_group_id(row, split_group_field)
        cids_by_unit[unit].append(cid)
        rep_by_unit.setdefault(unit, row)

    by_group: Dict[str, List[str]] = defaultdict(list)
    for unit, row in rep_by_unit.items():
        g = derive_stratify_value(row, stratify_field)
        by_group[g].append(unit)

    split_map: List[Dict[str, str]] = []
    for g, units in sorted(by_group.items()):
        units = list(units)
        rng.shuffle(units)
        n = len(units)
        train_n, val_n, test_n = allocate_counts(n, train_ratio, val_ratio, test_ratio)

        split_for_unit: Dict[str, str] = {}
        for unit in units[:train_n]:
            split_for_unit[unit] = "train"
        for unit in units[train_n:train_n + val_n]:
            split_for_unit[unit] = "val"
        for unit in units[train_n + val_n:train_n + val_n + test_n]:
            split_for_unit[unit] = "test"

        for unit in units:
            split = split_for_unit[unit]
            for cid in sorted(cids_by_unit[unit]):
                split_map.append({
                    "conversation_id": cid,
                    "split": split,
                    "group": g,
                    "split_group_field": split_group_field,
                    "split_group_id": unit,
                })

    return split_map

def load_split_map(path: str) -> Dict[str, str]:
    rows = load_jsonl(path)
    out: Dict[str, str] = {}
    conflicts: List[str] = []
    for row in rows:
        cid = normalize_text(row.get("conversation_id"))
        split = normalize_text(row.get("split"))
        if cid and split:
            if cid in out and out[cid] != split:
                conflicts.append(cid)
            out[cid] = split
    if conflicts:
        raise ValueError(f"Split map has conflicting assignments for conversation_ids: {conflicts[:20]}")
    return out


def build_docid_to_split_from_qasper_dir(qasper_dir: str) -> Dict[str, str]:
    split_files = {
        "train": "train.jsonl",
        "val": "validation.jsonl",
        "test": "test.jsonl",
    }
    base = Path(qasper_dir)
    out: Dict[str, str] = {}
    for split, filename in split_files.items():
        path = base / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing Qasper split file: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                doc_id = normalize_text(row.get("id"))
                if not doc_id:
                    continue
                prev = out.get(doc_id)
                if prev and prev != split:
                    raise ValueError(f"Doc id {doc_id} appears in multiple splits: {prev} vs {split}")
                out[doc_id] = split
    if not out:
        raise ValueError(f"No doc ids loaded from qasper_dir={qasper_dir}")
    return out


def create_split_map_from_docid(
    rows: List[Dict[str, Any]],
    docid_to_split: Dict[str, str],
    docid_field: str = "source_doc_id",
) -> List[Dict[str, str]]:
    split_map: List[Dict[str, str]] = []
    seen: Dict[str, str] = {}
    for row in rows:
        cid = get_conversation_id(row)
        if not cid:
            continue
        doc_id = normalize_text(row.get(docid_field))
        split = docid_to_split.get(doc_id, "")
        if not split:
            continue
        prev = seen.get(cid)
        if prev and prev != split:
            raise ValueError(f"Conversation {cid} maps to conflicting splits: {prev} vs {split}")
        if cid not in seen:
            seen[cid] = split
            split_map.append({
                "conversation_id": cid,
                "split": split,
                "group": "RAW_QASPER_SPLIT",
                "split_group_field": docid_field,
                "split_group_id": doc_id,
            })
    return split_map

def create_split_map_from_existing_field(
    rows: List[Dict[str, Any]],
    split_field: str,
) -> List[Dict[str, str]]:
    split_alias = {"validation": "val", "dev": "val", "valid": "val"}
    allowed = {"train", "val", "test"}
    split_map: List[Dict[str, str]] = []
    seen: Dict[str, str] = {}
    bad_values: Counter = Counter()
    missing = 0
    for row in rows:
        cid = get_conversation_id(row)
        if not cid:
            continue
        raw_split = normalize_text(row.get(split_field)).lower()
        split = split_alias.get(raw_split, raw_split)
        if not split:
            missing += 1
            continue
        if split not in allowed:
            bad_values[raw_split] += 1
            continue
        prev = seen.get(cid)
        if prev and prev != split:
            raise ValueError(f"Conversation {cid} maps to conflicting splits from field {split_field}: {prev} vs {split}")
        if cid not in seen:
            seen[cid] = split
            split_map.append({
                "conversation_id": cid,
                "split": split,
                "group": f"FIELD::{split_field}",
                "split_group_field": split_field,
                "split_group_id": split,
            })
    if bad_values:
        raise ValueError(f"Unsupported values in split field {split_field}: {dict(bad_values)}")
    if missing:
        log(f"[WARN] rows with missing split field {split_field}: {missing}")
    if not split_map:
        raise ValueError(f"No split assignments loaded from existing field: {split_field}")
    return split_map


def apply_split_map(
    rows: List[Dict[str, Any]],
    split_lookup: Dict[str, str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], int]:
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    missing = 0

    for row in rows:
        cid = get_conversation_id(row)
        split = split_lookup.get(cid, "")
        if split == "train":
            train_rows.append(row)
        elif split == "val":
            val_rows.append(row)
        elif split == "test":
            test_rows.append(row)
        else:
            missing += 1

    return train_rows, val_rows, test_rows, missing


def audit_split_leakage(rows: List[Dict[str, Any]], split_lookup: Dict[str, str], fields: List[str]) -> Dict[str, Any]:
    """Report whether any source/template key spans multiple splits."""
    out: Dict[str, Any] = {}
    for field in fields:
        if not field:
            continue
        by_val: Dict[str, set] = defaultdict(set)
        for row in rows:
            cid = get_conversation_id(row)
            split = split_lookup.get(cid, "")
            val = normalize_text(row.get(field))
            if val and split:
                by_val[val].add(split)
        leaked = {k: sorted(v) for k, v in by_val.items() if len(v) > 1}
        out[field] = {
            "num_values": len(by_val),
            "num_cross_split_values": len(leaked),
            "examples": list(leaked.items())[:20],
        }
    return out

def summarize_split_map(
    split_map_rows: List[Dict[str, str]],
    input_rows: List[Dict[str, Any]],
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    test_rows: List[Dict[str, Any]],
    missing_rows: int,
    stratify_field: str,
    source_name: str,
    leakage_audit: Dict[str, Any],
    split_group_field: str,
) -> str:
    lines: List[str] = []
    lines.append("AtFree Dataset Split Summary")
    lines.append("===========================")
    lines.append("")
    lines.append(f"Source: {source_name}")
    lines.append(f"Input rows: {len(input_rows)}")
    lines.append(f"Rows assigned to train: {len(train_rows)}")
    lines.append(f"Rows assigned to val: {len(val_rows)}")
    lines.append(f"Rows assigned to test: {len(test_rows)}")
    lines.append(f"Rows missing split assignment: {missing_rows}")
    lines.append("")

    split_counter = Counter(r["split"] for r in split_map_rows)
    lines.append("Conversation-level split counts:")
    for k in ["train", "val", "test"]:
        lines.append(f"  {k}: {split_counter.get(k, 0)}")
    lines.append("")

    if split_group_field:
        lines.append(f"Split group field: {split_group_field}")
        lines.append("All conversations sharing this field are assigned together.")
        lines.append("")

    if leakage_audit:
        lines.append("Leakage audit by source/template fields:")
        for field, audit in leakage_audit.items():
            lines.append(f"  {field}: values={audit.get('num_values', 0)} cross_split_values={audit.get('num_cross_split_values', 0)}")
            for val, splits in audit.get('examples', [])[:5]:
                lines.append(f"    example {val}: {splits}")
        lines.append("")

    if stratify_field:
        group_split_counter: Dict[str, Counter] = defaultdict(Counter)
        for r in split_map_rows:
            group = normalize_text(r.get("group", "ALL"))
            split = normalize_text(r.get("split"))
            group_split_counter[group][split] += 1

        lines.append(f"Stratification field: {stratify_field}")
        lines.append("Group distribution by split:")
        for g in sorted(group_split_counter.keys()):
            c = group_split_counter[g]
            lines.append(f"  {g}: train={c.get('train', 0)} val={c.get('val', 0)} test={c.get('test', 0)}")
        lines.append("")

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Split AtFree labeled datasets by conversation_id.")
    ap.add_argument("--input_jsonl", required=True, help="input grouped or flat jsonl")
    ap.add_argument("--output_dir", required=True, help="directory to save split outputs")
    ap.add_argument("--split_map_jsonl", default="", help="optional existing split map; if empty, create a new one")
    ap.add_argument("--raw_qasper_dir", default="", help="optional Qasper split directory containing train.jsonl/validation.jsonl/test.jsonl; if provided, official raw splits will be used")
    ap.add_argument("--raw_docid_field", type=str, default="source_doc_id", help="field in current rows used to match Qasper raw doc id (default: source_doc_id)")
    ap.add_argument("--use_existing_split_field", default="", help="use an existing split field from input rows, e.g. split; validation/dev are normalized to val")
    ap.add_argument("--write_split_map_jsonl", default="", help="path to save a newly created split map")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    # default stratify_field to 'category' to encourage balanced splits by task type; user can override
    ap.add_argument("--stratify_field", type=str, default="category",
                    help="optional stratification field (default: 'category'). Examples: category, num_chunks_bin, positive_count_bin")
    ap.add_argument("--split_group_field", type=str, default="",
                    help="optional higher-level group key to keep in one split, e.g. source_doc_id or query_template_id")
    ap.add_argument("--leakage_audit_fields", nargs="+", default=["source_doc_id", "document_id", "doc_id", "query_template_id"],
                    help="fields to audit for cross-split leakage")
    ap.add_argument("--output_prefix", type=str, default="", help="prefix for output file names")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    rows = load_jsonl(args.input_jsonl)
    log(f"[INFO] loaded input rows: {len(rows)}")

    ensure_parent_dir(os.path.join(args.output_dir, "dummy.txt"))

    if args.split_map_jsonl:
        split_lookup = load_split_map(args.split_map_jsonl)
        split_map_rows = load_jsonl(args.split_map_jsonl)
        log(f"[INFO] loaded existing split map: {len(split_lookup)} conversation_ids")
    elif args.use_existing_split_field:
        split_map_rows = create_split_map_from_existing_field(rows, args.use_existing_split_field)
        split_lookup = {r["conversation_id"]: r["split"] for r in split_map_rows}
        log(f"[INFO] created split map from existing field {args.use_existing_split_field}: {len(split_lookup)} conversation_ids")
    elif args.raw_qasper_dir:
        docid_to_split = build_docid_to_split_from_qasper_dir(args.raw_qasper_dir)
        split_map_rows = create_split_map_from_docid(
            rows=rows,
            docid_to_split=docid_to_split,
            docid_field=args.raw_docid_field,
        )
        split_lookup = {r["conversation_id"]: r["split"] for r in split_map_rows}
        log(f"[INFO] created split map from raw Qasper splits: {len(split_lookup)} conversation_ids")
    else:
        split_map_rows = create_split_map(
            rows=rows,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            stratify_field=args.stratify_field,
            split_group_field=args.split_group_field,
        )
        split_lookup = {r["conversation_id"]: r["split"] for r in split_map_rows}
        log(f"[INFO] created new split map: {len(split_lookup)} conversation_ids")

        if args.write_split_map_jsonl:
            write_jsonl(args.write_split_map_jsonl, split_map_rows)
            log(f"[INFO] wrote split map: {args.write_split_map_jsonl}")

    train_rows, val_rows, test_rows, missing_rows = apply_split_map(rows, split_lookup)

    if args.write_split_map_jsonl:
        write_jsonl(args.write_split_map_jsonl, split_map_rows)
        log(f"[INFO] wrote split map: {args.write_split_map_jsonl}")

    prefix = args.output_prefix.strip()
    if prefix:
        prefix = prefix + "_"

    train_path = os.path.join(args.output_dir, f"{prefix}train.jsonl")
    val_path = os.path.join(args.output_dir, f"{prefix}val.jsonl")
    test_path = os.path.join(args.output_dir, f"{prefix}test.jsonl")
    summary_path = os.path.join(args.output_dir, f"{prefix}split_summary.txt")
    summary_json_path = os.path.join(args.output_dir, f"{prefix}split_summary.json")

    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)
    write_jsonl(test_path, test_rows)

    leakage_audit = audit_split_leakage(rows, split_lookup, args.leakage_audit_fields)
    summary = summarize_split_map(
        split_map_rows=split_map_rows,
        input_rows=rows,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        missing_rows=missing_rows,
        stratify_field=args.stratify_field,
        source_name=args.input_jsonl,
        leakage_audit=leakage_audit,
        split_group_field=args.split_group_field,
    )
    write_text(summary_path, summary)
    write_text(summary_json_path, json.dumps({
        "input_jsonl": args.input_jsonl,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "test_rows": len(test_rows),
        "missing_rows": missing_rows,
        "stratify_field": args.stratify_field,
        "split_group_field": args.split_group_field,
        "leakage_audit": leakage_audit,
        "split_counts": dict(Counter(r["split"] for r in split_map_rows)),
    }, ensure_ascii=False, indent=2))

    log("[INFO] " + summary.replace("\n", "\n[INFO] "))
    log(f"[INFO] wrote train: {train_path}")
    log(f"[INFO] wrote val: {val_path}")
    log(f"[INFO] wrote test: {test_path}")
    log(f"[INFO] wrote summary: {summary_path}")
    log(f"[INFO] wrote summary_json: {summary_json_path}")


if __name__ == "__main__":
    main()
