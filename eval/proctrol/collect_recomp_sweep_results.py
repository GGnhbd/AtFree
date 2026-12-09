#!/usr/bin/env python3
"""Collect Recomp sweep results into a single CSV/markdown table.

Usage:
    python eval/proctrol/collect_recomp_sweep_results.py \
        --sweep_root outputs/protocol/proctrol_eval20/recomp \
        --out outputs/protocol/proctrol_eval20/recomp/results.csv
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path

DATASETS = ["2wikimqa", "hotpotqa", "multifieldqa_en", "musique", "samsum", "triviaqa"]
BUDGETS = ["0.1", "0.3", "0.4", "0.5", "0.6", "0.8"]


def load_mode_summary(path: Path, key: str) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get(key, {})
    except Exception:
        return {}


def row_for(mode_summary: dict) -> dict:
    keys = ["num_samples", "avg_longbench_official_score", "avg_token_f1", "avg_exact_match",
            "avg_prompt_tokens", "avg_context_tokens", "avg_select_context_s", "avg_latency_s",
            "avg_ttft_s", "avg_end_to_end_latency_s", "avg_end_to_end_ttft_s", "avg_peak_gpu_mem_mb"]
    return {k: mode_summary.get(k) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep_root", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = Path(args.sweep_root)
    rows = []
    for ds in DATASETS:
        full = load_mode_summary(root / "full_prompt" / ds / "summary.json", "full")
        if full:
            rows.append({"dataset": ds, "method": "full_prompt", "budget": "", **row_for(full)})
        for b in BUDGETS:
            rec = load_mode_summary(root / "recomp" / ds / f"b{b}" / "summary.json", "recomp")
            if rec:
                rows.append({"dataset": ds, "method": "recomp", "budget": b, **row_for(rec)})

    if not rows:
        print("No summary.json found under", root)
        return
    fieldnames = ["dataset", "method", "budget"] + sorted({k for r in rows for k in r} - {"dataset", "method", "budget"})
    out = Path(args.out) if args.out else root / "results.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")
    for r in rows:
        score = r.get("avg_longbench_official_score")
        e2e = r.get("avg_end_to_end_latency_s")
        print(f"  {r['dataset']:<18} {r['method']:<11} b={r['budget'] or '-':<4} score={score if score is not None else 'N/A'} e2e_lat={e2e if e2e is not None else 'N/A'}")


if __name__ == "__main__":
    main()
