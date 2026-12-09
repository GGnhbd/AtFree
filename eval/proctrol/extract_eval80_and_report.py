#!/usr/bin/env python
"""Extract the 80% eval-split samples from existing AtFree & Full Prompt predictions.

Uses the same stable-hash logic as split_longbench_atfree_20_80.py to identify
which samples belong to the 80% eval split. Copies filtered predictions and
recomputes summary statistics (including 95% score-retention check) into a new
output tree: baseline_compare_0.8/

Usage:
    python eval/proctrol/extract_eval80_and_report.py
    python eval/proctrol/extract_eval80_and_report.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

# ─── Configuration ────────────────────────────────────────────────────────────
MAIN_DATASETS = ["hotpotqa", "2wikimqa", "musique", "multifieldqa_en", "triviaqa", "samsum"]
APPENDIX_DATASETS = ["qasper", "narrativeqa", "qmsum", "multi_news"]
ALL_DATASETS = MAIN_DATASETS + APPENDIX_DATASETS

MODEL_DIRS = ["Qwen3-8B", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3"]

COMPARE_ROOT_DEFAULT = (Path(__file__).resolve().parents[2] / 'outputs/baseline_compare')
OUTPUT_ROOT_DEFAULT = (Path(__file__).resolve().parents[2] / 'outputs/baseline_compare_0.8')

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-root", type=Path, default=COMPARE_ROOT_DEFAULT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT_DEFAULT)
    parser.add_argument("--eval80-data-root", type=Path,
                        default=(Path(__file__).resolve().parents[2] / 'data/longbench_atfree_80'),
                        help="Root of the pre-generated 80%% eval split data (for ID lookup).")
    parser.add_argument("--threshold", type=float, default=95.0, help="Retention threshold in percent.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_eval80_ids(eval80_root: Path, dataset: str) -> set:
    """Load the set of conversation_ids that belong to the 80% eval split.

    Reads directly from the already-generated longbench_atfree_80 dataset files,
    guaranteeing exact match with the rank-based split used in
    split_longbench_atfree_20_80.py.
    """
    data_path = eval80_root / dataset / f"grouped_{dataset}_budget1.jsonl"
    if not data_path.exists():
        raise FileNotFoundError(f"Eval80 dataset not found: {data_path}")
    ids = set()
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cid = row.get("conversation_id") or row.get("group_id") or row.get("id")
            if cid is not None:
                ids.add(str(cid))
    return ids


def is_eval80(row: Dict[str, Any], eval80_ids: set) -> bool:
    """Return True if this prediction row belongs to the 80% eval split."""
    cid = row.get("conversation_id")
    if cid is not None and str(cid) != "None":
        return str(cid) in eval80_ids
    return False


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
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


def metric_for_dataset(dataset: str) -> str:
    return "rouge_l_f1" if dataset in {"samsum", "qmsum", "multi_news", "narrativeqa"} else "token_f1"


def safe_mean(values: List[float]) -> Optional[float]:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return mean(vals) if vals else None


def compute_summary(rows: List[Dict[str, Any]], dataset: str) -> Dict[str, Any]:
    metric = metric_for_dataset(dataset)
    scores = [float(r[metric]) for r in rows if r.get(metric) is not None and not r.get("skipped")]
    ttfts = [float(r["end_to_end_ttft_s"]) for r in rows if r.get("end_to_end_ttft_s") is not None and not r.get("skipped")]
    return {
        "num_samples": len(scores),
        "metric": metric,
        "avg_score": safe_mean(scores),
        "avg_ttft": safe_mean(ttfts),
    }


def find_pred_files(compare_root: Path, method_dir: str, model: str, dataset: str) -> List[Tuple[Path, str]]:
    """Find prediction jsonl files for a model-dataset, handling '附录' nesting."""
    results: List[Tuple[Path, str]] = []
    method_root = compare_root / method_dir / model

    direct = method_root / dataset
    if direct.is_dir():
        for pred in direct.rglob("predictions_*.jsonl"):
            if "false" not in pred.parts:
                budget_dir = pred.parent.name if pred.parent != direct else ""
                results.append((pred, budget_dir))

    appendix_dir = method_root / "附录" / dataset
    if appendix_dir.is_dir():
        for pred in appendix_dir.rglob("predictions_*.jsonl"):
            if "false" not in pred.parts:
                budget_dir = pred.parent.name if pred.parent != appendix_dir else ""
                results.append((pred, budget_dir))

    return results


def relative_output_path(pred_path: Path, compare_root: Path) -> Path:
    """Compute output path stripping '附录' level so output is flat per dataset."""
    rel = pred_path.relative_to(compare_root)
    parts = [p for p in rel.parts if p != "附录"]
    return Path(*parts)


def main() -> None:
    args = parse_args()
    report_rows: List[Dict[str, Any]] = []

    for model in MODEL_DIRS:
        for dataset in ALL_DATASETS:
            try:
                eval80_ids = load_eval80_ids(args.eval80_data_root, dataset)
            except FileNotFoundError as e:
                print(f"[WARN] {e} — skipping {dataset}")
                continue

            full_preds_info = find_pred_files(args.compare_root, "full_prompt", model, dataset)
            atfree_preds_info = find_pred_files(args.compare_root, "atfree_longbench", model, dataset)

            if not full_preds_info:
                continue

            full_pred_path, full_budget_dir = full_preds_info[0]
            full_rows = read_jsonl(full_pred_path)
            full_eval80 = [r for idx, r in enumerate(full_rows)
                           if is_eval80(r, eval80_ids)]
            full_summary = compute_summary(full_eval80, dataset)

            if not args.dry_run:
                out_rel = relative_output_path(full_pred_path, args.compare_root)
                out_path = args.output_root / out_rel
                if out_path.exists() and not args.overwrite:
                    pass
                else:
                    write_jsonl(out_path, full_eval80)
                    summary_out = out_path.parent / "summary_eval80.json"
                    summary_out.write_text(json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8")

            for atfree_pred_path, budget_dir in atfree_preds_info:
                atfree_rows = read_jsonl(atfree_pred_path)
                atfree_eval80 = [r for idx, r in enumerate(atfree_rows)
                                 if is_eval80(r, eval80_ids)]
                atfree_summary = compute_summary(atfree_eval80, dataset)

                retention = None
                if atfree_summary["avg_score"] is not None and full_summary["avg_score"] not in (None, 0.0):
                    retention = 100.0 * atfree_summary["avg_score"] / full_summary["avg_score"]

                speedup = None
                if atfree_summary["avg_ttft"] not in (None, 0.0) and full_summary["avg_ttft"] is not None:
                    speedup = full_summary["avg_ttft"] / atfree_summary["avg_ttft"]

                budget_match = re.search(r"fb([0-9.]+)", budget_dir or str(atfree_pred_path))
                budget_val = budget_match.group(1) if budget_match else "?"

                report_rows.append({
                    "model": model,
                    "dataset": dataset,
                    "budget": budget_val,
                    "eval80_n_atfree": atfree_summary["num_samples"],
                    "eval80_n_full": full_summary["num_samples"],
                    "eval80_atfree_score": atfree_summary["avg_score"],
                    "eval80_full_score": full_summary["avg_score"],
                    "eval80_retention_pct": retention,
                    "meets_95pct": retention is not None and retention >= args.threshold,
                    "eval80_atfree_ttft": atfree_summary["avg_ttft"],
                    "eval80_full_ttft": full_summary["avg_ttft"],
                    "eval80_speedup": speedup,
                    "atfree_path": str(atfree_pred_path),
                })

                if not args.dry_run:
                    out_rel = relative_output_path(atfree_pred_path, args.compare_root)
                    out_path = args.output_root / out_rel
                    if out_path.exists() and not args.overwrite:
                        pass
                    else:
                        write_jsonl(out_path, atfree_eval80)
                        summary_out = out_path.parent / "summary_eval80.json"
                        summary_out.write_text(json.dumps(atfree_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if report_rows:
        report_path = args.output_root / "atfree_eval80_retention_report.csv"
        if not args.dry_run:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with report_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
                writer.writeheader()
                writer.writerows(report_rows)

    print(json.dumps({
        "dry_run": args.dry_run,
        "output_root": str(args.output_root),
        "threshold": args.threshold,
        "total_cells": len(report_rows),
        "meets_95pct": sum(1 for r in report_rows if r["meets_95pct"]),
        "below_95pct": sum(1 for r in report_rows if not r["meets_95pct"]),
    }, indent=2))

    print("\nmodel | dataset | budget | eval80_ret% | meets_95 | speedup")
    print("-" * 75)
    for r in report_rows:
        ret = f"{r['eval80_retention_pct']:.1f}" if r["eval80_retention_pct"] is not None else "N/A"
        spd = f"{r['eval80_speedup']:.2f}x" if r["eval80_speedup"] is not None else "N/A"
        mark = "YES" if r["meets_95pct"] else "NO"
        print(f"{r['model']:30s} | {r['dataset']:16s} | {r['budget']:5s} | {ret:>8s} | {mark:5s} | {spd}")


if __name__ == "__main__":
    main()
