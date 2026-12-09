#!/usr/bin/env python
"""Create a stable 20/80 split for the selected LongBench AtFree datasets.

The script copies only the 6 main-table datasets plus the 4 appendix datasets
from the original grouped LongBench AtFree files. Each dataset is split by a
stable hash over sample identifiers, so rerunning the script produces identical
splits regardless of input order.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

MAIN_TABLE_DATASETS = [
    "hotpotqa",
    "2wikimqa",
    "musique",
    "multifieldqa_en",
    "triviaqa",
    "samsum",
]

APPENDIX_TABLE_DATASETS = [
    "qasper",
    "narrativeqa",
    "qmsum",
    "multi_news",
]

DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[2] / "data" / "longbench_atfree_baseline"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "data"
DEFAULT_PILOT_DIRNAME = "longbench_atfree_20"
DEFAULT_EVAL_DIRNAME = "longbench_atfree_80"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Original LongBench AtFree dataset root containing per-dataset folders.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory where the 20%% and 80%% split folders will be created.",
    )
    parser.add_argument(
        "--pilot-dirname",
        default=DEFAULT_PILOT_DIRNAME,
        help="Name of the 20%% output folder under --output-root.",
    )
    parser.add_argument(
        "--eval-dirname",
        default=DEFAULT_EVAL_DIRNAME,
        help="Name of the 80%% output folder under --output-root.",
    )
    parser.add_argument(
        "--pilot-frac",
        type=float,
        default=0.20,
        help="Target fraction assigned to the 20%% pilot split.",
    )
    parser.add_argument(
        "--seed",
        default="atfree-longbench-20-80-v1",
        help="Salt used by the stable hash split.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=MAIN_TABLE_DATASETS + APPENDIX_TABLE_DATASETS,
        help="Dataset names to split. Defaults to 6 main-table + 4 appendix-table datasets.",
    )
    parser.add_argument(
        "--copy-flat-features",
        action="store_true",
        help="Also split flat_features_*.jsonl if present. Default only splits grouped_*_budget1.jsonl.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing split files. Without this flag, existing files cause an error.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and report expected counts without writing files.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def stable_fraction(key: str, seed: str) -> float:
    digest = hashlib.md5(f"{seed}\t{key}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def sample_key(dataset: str, row: Dict[str, Any], fallback_index: int) -> str:
    for field in (
        "conversation_id",
        "group_id",
        "id",
        "_id",
        "qid",
        "question_id",
        "sample_id",
        "index",
    ):
        value = row.get(field)
        if value not in (None, ""):
            return f"{dataset}:{field}:{value}"

    question = row.get("question") or row.get("query") or row.get("input") or row.get("query_text")
    answer = row.get("answers") or row.get("answer") or row.get("target") or row.get("target_text")
    if question not in (None, ""):
        return f"{dataset}:qa:{question}:{answer}"

    compact = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{dataset}:row:{fallback_index}:{compact[:1024]}"


def split_rows(dataset: str, rows: List[Dict[str, Any]], pilot_frac: float, seed: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    target_pilot_n = int(round(len(rows) * pilot_frac))
    ranked = sorted(
        range(len(rows)),
        key=lambda idx: (stable_fraction(sample_key(dataset, rows[idx], idx), seed), idx),
    )
    pilot_indices = set(ranked[:target_pilot_n])
    pilot_rows = [row for idx, row in enumerate(rows) if idx in pilot_indices]
    eval_rows = [row for idx, row in enumerate(rows) if idx not in pilot_indices]
    return pilot_rows, eval_rows


def require_writable_output(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")


def source_files_for_dataset(source_root: Path, dataset: str, copy_flat_features: bool) -> List[Path]:
    dataset_dir = source_root / dataset
    grouped_path = dataset_dir / f"grouped_{dataset}_budget1.jsonl"
    files = [grouped_path]
    if copy_flat_features:
        flat_path = dataset_dir / f"flat_features_{dataset}.jsonl"
        if flat_path.exists():
            files.append(flat_path)
    return files


def table_group(dataset: str) -> str:
    if dataset in MAIN_TABLE_DATASETS:
        return "main"
    if dataset in APPENDIX_TABLE_DATASETS:
        return "appendix"
    return "custom"


def main() -> None:
    args = parse_args()
    if not 0.0 < args.pilot_frac < 1.0:
        raise ValueError("--pilot-frac must be between 0 and 1.")

    pilot_root = args.output_root / args.pilot_dirname
    eval_root = args.output_root / args.eval_dirname
    manifest_rows: List[Dict[str, Any]] = []

    for dataset in args.datasets:
        files = source_files_for_dataset(args.source_root, dataset, args.copy_flat_features)
        for source_path in files:
            if not source_path.exists():
                raise FileNotFoundError(f"Missing source file for {dataset}: {source_path}")

            rows = read_jsonl(source_path)
            pilot_rows, eval_rows = split_rows(dataset, rows, args.pilot_frac, args.seed)
            relative_path = source_path.relative_to(args.source_root)
            pilot_path = pilot_root / relative_path
            eval_path = eval_root / relative_path

            if not args.dry_run:
                require_writable_output(pilot_path, args.overwrite)
                require_writable_output(eval_path, args.overwrite)
                write_jsonl(pilot_path, pilot_rows)
                write_jsonl(eval_path, eval_rows)

            manifest_rows.append(
                {
                    "dataset": dataset,
                    "table_group": table_group(dataset),
                    "source_path": str(source_path),
                    "pilot20_path": str(pilot_path),
                    "eval80_path": str(eval_path),
                    "total_n": len(rows),
                    "pilot20_n": len(pilot_rows),
                    "eval80_n": len(eval_rows),
                    "pilot20_frac": len(pilot_rows) / len(rows) if rows else 0.0,
                    "eval80_frac": len(eval_rows) / len(rows) if rows else 0.0,
                }
            )

    manifest_path = args.output_root / "longbench_atfree_20_80_manifest.csv"
    if not args.dry_run:
        require_writable_output(manifest_path, args.overwrite)
        with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
            fieldnames = list(manifest_rows[0].keys()) if manifest_rows else []
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)

    print(json.dumps({
        "source_root": str(args.source_root),
        "pilot_root": str(pilot_root),
        "eval_root": str(eval_root),
        "manifest_path": str(manifest_path),
        "dry_run": args.dry_run,
        "pilot_frac": args.pilot_frac,
        "seed": args.seed,
        "datasets": args.datasets,
        "rows": manifest_rows,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
