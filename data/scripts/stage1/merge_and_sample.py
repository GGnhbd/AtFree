#!/usr/bin/env python3
"""Merge and sample from converted dataset JSONL files into train/val/test splits.

Sampling rationale for LongBench generalisation:
  - HotpotQA (15000 train): largest multi-hop QA; broadest lexical diversity
  - 2WikiMultiHopQA (8000 train): compositional multi-hop; complementary to HotpotQA
  - MuSiQue (5000 train): hardest multi-hop; forces bridge reasoning
  - Qasper (3000 train): academic long-doc QA; section-aware context
  - QMSum (all available): meeting summarisation; dialogue-heavy long-context QA
  Val / Test each get ~10% of train count (capped at dataset size).

Usage:
  python merge_and_sample.py \
    --input_dir  ./converted/ \
    --output_dir ./merged/ \
    --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

# ── sampling quotas ────────────────────────────────────────────
# (dataset, train_n, val_n, test_n)
# val/test: use available converted rows; cap at these numbers
QUOTAS: List[Tuple[str, int, int, int]] = [
    ("hotpotqa",        15000, 1500, 1500),
    ("2wikimultihopqa",  8000,  800,  800),
    ("musique",          5000,  500,  500),
    ("qasper",           3000,  300,  300),
    ("qmsum",               0,    0,    0),
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows):>6} rows -> {path}")


def sample(rows: List[Dict[str, Any]], n: int, rng: random.Random) -> List[Dict[str, Any]]:
    if n <= 0 or len(rows) <= n:
        return list(rows)
    return rng.sample(rows, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir",  required=True, help="Directory with converted JSONL files")
    ap.add_argument("--output_dir", required=True, help="Directory for merged output")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quotas_json", default="",
                    help="Optional JSON file overriding QUOTAS list. "
                         'Format: [["dataset", train_n, val_n, test_n], ...]')
    args = ap.parse_args()

    in_dir  = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    quotas = QUOTAS
    if args.quotas_json:
        with open(args.quotas_json, encoding="utf-8") as f:
            quotas = [tuple(x) for x in json.load(f)]

    train_all: List[Dict[str, Any]] = []
    val_all:   List[Dict[str, Any]] = []
    test_all:  List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}

    for ds, tr_n, va_n, te_n in quotas:
        tr_rows = load_jsonl(in_dir / f"{ds}_train.jsonl")
        va_rows = load_jsonl(in_dir / f"{ds}_val.jsonl")
        te_rows = load_jsonl(in_dir / f"{ds}_test.jsonl")

        if not tr_rows and not va_rows and not te_rows:
            print(f"  [SKIP] {ds}: no converted files found in {in_dir}")
            continue

        tr_sampled = sample(tr_rows, tr_n, rng)
        va_sampled = sample(va_rows, va_n, rng)
        te_sampled = sample(te_rows, te_n, rng)

        # Shuffle each split independently
        rng.shuffle(tr_sampled)
        rng.shuffle(va_sampled)
        rng.shuffle(te_sampled)

        train_all.extend(tr_sampled)
        val_all.extend(va_sampled)
        test_all.extend(te_sampled)

        stats[ds] = {
            "train_available": len(tr_rows), "train_sampled": len(tr_sampled),
            "val_available":   len(va_rows), "val_sampled":   len(va_sampled),
            "test_available":  len(te_rows), "test_sampled":  len(te_sampled),
        }
        print(f"  {ds}: train={len(tr_sampled)}/{len(tr_rows)}  "
              f"val={len(va_sampled)}/{len(va_rows)}  "
              f"test={len(te_sampled)}/{len(te_rows)}")

    # Final global shuffle
    rng.shuffle(train_all)
    rng.shuffle(val_all)
    rng.shuffle(test_all)

    print("\nWriting merged splits:")
    write_jsonl(out_dir / "merged_train.jsonl", train_all)
    write_jsonl(out_dir / "merged_val.jsonl",   val_all)
    write_jsonl(out_dir / "merged_test.jsonl",  test_all)

    summary = {
        "seed": args.seed,
        "total_train": len(train_all),
        "total_val":   len(val_all),
        "total_test":  len(test_all),
        "per_dataset": stats,
    }
    summary_path = out_dir / "merge_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSummary: {summary_path}")
    print(f"  total train={len(train_all)}  val={len(val_all)}  test={len(test_all)}")


if __name__ == "__main__":
    main()
