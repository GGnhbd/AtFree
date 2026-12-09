#!/usr/bin/env python3
"""Summarize Stage2 feature ablation results into safer diagnostic tables.

This script prefers a same-config full reference under outputs/stage2_feature_ablation/full/.
If no same-config full run exists, it will NOT fabricate a "Full AtFree" row from an
external experiment with mismatched budget / fallback settings. Instead, it outputs an
ablation-only diagnostic table with absolute metrics and span-selection statistics.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
ABL_DIR = ROOT / "outputs" / "stage2_feature_ablation"
OUT_DIR = ROOT / "figures_tables" / "stage2_feature_ablation"

VARIANTS = [
    ("wo_query_features", "w/o query features"),
    ("wo_structure_features", "w/o structure features"),
    ("wo_risk_highinfo_features", "w/o risk/high-info features"),
    ("wo_dynamic_novelty_features", "w/o dynamic novelty features"),
    ("wo_teacher_weak_labels", "w/o answer-overlap weak label"),
]

FALLBACK_REFERENCE_CANDIDATES = [
    ROOT / "outputs" / "Qasper_baseline_compare" / "full_stage1_stage2_sweep_qasper" / "stage2_direct_budget_b0.50_full" / "summary.json",
]

CRITICAL_KEYS = [
    "input_jsonl",
    "stage1_model_txt",
    "stage1_feature_schema",
    "stage1_features_jsonl",
    "stage1_keep_ratio",
    "hf_model",
    "full_max_prompt_tokens",
    "default_budget_ratio",
    "stage2_span_budget_scale",
    "stage2_fallback_action",
    "stage2_fallback_min_selected_token_ratio",
    "prompt_template",
    "stage2_policy_config",
]

JsonObj = Dict[str, Any]


def load_json(path: Path) -> JsonObj:
    return json.loads(path.read_text(encoding="utf-8"))


def block(summary: JsonObj) -> JsonObj:
    return summary["stage1_then_stage2_span"]


def e2e(m: JsonObj) -> float:
    return float(m.get("avg_end_to_end_latency_s", float(m.get("avg_select_context_s", 0.0)) + float(m.get("avg_latency_s", 0.0))))


def get_cfg(summary: JsonObj) -> Dict[str, Any]:
    return {k: summary.get(k) for k in CRITICAL_KEYS}


def cfg_mismatches(a: JsonObj, b: JsonObj) -> List[str]:
    ca, cb = get_cfg(a), get_cfg(b)
    return [k for k in CRITICAL_KEYS if ca.get(k) != cb.get(k)]


def fmt_float(x: Any, nd: int = 4) -> str:
    return f"{float(x):.{nd}f}"


def fmt_delta(x: float, nd: int = 4) -> str:
    return f"{x:+.{nd}f}"


def fmt_reduction(tokens: float, source_tokens: float) -> str:
    red = 100.0 * (1.0 - tokens / source_tokens) if source_tokens > 0 else 0.0
    return f"{red:.1f}%"


def maybe_load_same_config_full(reference_summary: JsonObj) -> Tuple[Optional[JsonObj], str]:
    local_full = ABL_DIR / "full" / "summary.json"
    if local_full.exists():
        full_summary = load_json(local_full)
        mism = cfg_mismatches(reference_summary, full_summary)
        if not mism:
            return full_summary, "same-config full from outputs/stage2_feature_ablation/full"
        return None, f"found local full but config mismatched on: {', '.join(mism)}"

    for cand in FALLBACK_REFERENCE_CANDIDATES:
        if not cand.exists():
            continue
        full_summary = load_json(cand)
        mism = cfg_mismatches(reference_summary, full_summary)
        if not mism:
            return full_summary, f"matched external full from {cand}"
    return None, "no same-config full reference found"


def build_rows() -> Tuple[List[Dict[str, str]], Optional[JsonObj], str]:
    first_summary = load_json(ABL_DIR / VARIANTS[0][0] / "summary.json")
    full_summary, full_note = maybe_load_same_config_full(first_summary)
    base_block = block(full_summary) if full_summary is not None else None

    rows: List[Dict[str, str]] = []
    if base_block is not None:
        rows.append({
            "Variant": "Full AtFree",
            "F1": fmt_float(base_block["token_f1"]),
            "Rouge-L": fmt_float(base_block["rouge_l_f1"]),
            "Avg Prompt Tokens": f"{float(base_block['avg_prompt_tokens']):.1f}",
            "Token Reduction": fmt_reduction(float(base_block["avg_prompt_tokens"]), float(base_block["avg_source_prompt_tokens_est"])),
            "Avg Selected Span Count": fmt_float(base_block.get("avg_span_selected_count", 0.0), 2),
            "Avg Selected Token Ratio": fmt_float(base_block.get("avg_span_selected_token_ratio", 0.0), 3),
            "TTFT": f"{float(base_block['avg_ttft_s']):.3f} (1.00x)",
            "E2E Lat.": f"{e2e(base_block):.3f}",
            "ΔF1 vs Full": fmt_delta(0.0),
            "Reference": "same-config full",
        })

    for key, label in VARIANTS:
        summary = load_json(ABL_DIR / key / "summary.json")
        cur = block(summary)
        tokens = float(cur["avg_prompt_tokens"])
        source_tokens = float(cur["avg_source_prompt_tokens_est"])
        ttft = float(cur["avg_ttft_s"])
        row = {
            "Variant": label,
            "F1": fmt_float(cur["token_f1"]),
            "Rouge-L": fmt_float(cur["rouge_l_f1"]),
            "Avg Prompt Tokens": f"{tokens:.1f}",
            "Token Reduction": fmt_reduction(tokens, source_tokens),
            "Avg Selected Span Count": fmt_float(cur.get("avg_span_selected_count", 0.0), 2),
            "Avg Selected Token Ratio": fmt_float(cur.get("avg_span_selected_token_ratio", 0.0), 3),
            "TTFT": f"{ttft:.3f}" if base_block is None else f"{ttft:.3f} ({float(base_block['avg_ttft_s']) / ttft:.2f}x)",
            "E2E Lat.": f"{e2e(cur):.3f}",
            "ΔF1 vs Full": "N/A" if base_block is None else fmt_delta(float(cur["token_f1"]) - float(base_block["token_f1"])),
            "Reference": full_note if base_block is None else "same-config full",
        }
        rows.append(row)

    return rows, full_summary, full_note


def write_table(path: Path, rows: List[Dict[str, str]], cols: List[str], delimiter: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, full_summary, full_note = build_rows()

    cols = [
        "Variant",
        "F1",
        "Rouge-L",
        "Avg Prompt Tokens",
        "Token Reduction",
        "Avg Selected Span Count",
        "Avg Selected Token Ratio",
        "TTFT",
        "E2E Lat.",
        "ΔF1 vs Full",
        "Reference",
    ]

    write_table(OUT_DIR / "stage2_feature_ablation_table.tsv", rows, cols, "\t")
    write_table(OUT_DIR / "stage2_feature_ablation_table.csv", rows, cols, ",")

    meta = {
        "used_same_config_full": full_summary is not None,
        "reference_note": full_note,
        "ablation_root": str(ABL_DIR),
    }
    (OUT_DIR / "stage2_feature_ablation_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote Stage2 feature ablation table to {OUT_DIR}")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
