#!/usr/bin/env python3
"""Build LongBench generalization tables for Full vs AtFree."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

JsonObj = Dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
LB_ROOT = ROOT / "outputs" / "longbench_atfree"
OUT = ROOT / "outputs" / "figures_tables" / "qasper_main_results" / "longbench_generalization"

DATASETS = [
    ("qasper", "longbench_qasper_atfree_full/summary.json", "in-domain LongBench split"),
    ("hotpotqa", "longbench_hotpotqa_atfree_full/b050_nofallback_short_answer/summary.json", "short-answer QA"),
    ("2wikimqa", "longbench_2wikimqa_atfree_full/b050_nofallback_short_answer/summary.json", "short-answer multi-hop QA"),
    ("musique", "longbench_musique_atfree_full/b050_nofallback_short_answer/summary.json", "short-answer multi-hop QA"),
    ("narrativeqa", "longbench_narrativeqa_atfree_full/b050_nofallback_short_answer/summary.json", "long-form QA"),
    ("multifieldqa_en", "longbench_multifieldqa_en_atfree_full/b050_nofallback/summary.json", "English multi-field QA"),
    ("multifieldqa_zh", "longbench_multifieldqa_zh_atfree_full(bad)/b050_auto_prompt/summary.json", "Chinese QA; weak transfer"),
    ("passage_retrieval_en", "longbench_passage_retrieval_en_atfree_full(bad)/b050_auto_prompt/summary.json", "retrieval task; weak fit"),
    ("qmsum", "longbench_qmsum_atfree_full/b050_auto_prompt/summary.json", "summarization"),
]


def load_json(path: Path) -> JsonObj:
    return json.loads(path.read_text(encoding="utf-8"))


def val(d: JsonObj, key: str, default: float = 0.0) -> float:
    try:
        x = float(d.get(key, default))
        return default if math.isnan(x) or math.isinf(x) else x
    except Exception:
        return default


def block(summary: JsonObj, key: str) -> JsonObj:
    if key not in summary or not isinstance(summary[key], dict):
        raise KeyError(f"Missing metric block: {key}")
    return summary[key]


def e2e(m: JsonObj) -> float:
    return val(m, "avg_end_to_end_latency_s") if "avg_end_to_end_latency_s" in m else val(m, "avg_select_context_s") + val(m, "avg_latency_s")


def fmt_delta(x: float, nd: int = 4) -> str:
    return f"{x:+.{nd}f}"


def make_row(dataset: str, rel_path: str, note: str) -> JsonObj:
    summary = load_json(LB_ROOT / rel_path)
    full = block(summary, "full")
    atfree = block(summary, "stage1_then_stage2_span")
    full_tokens = val(full, "avg_prompt_tokens")
    atfree_tokens = val(atfree, "avg_prompt_tokens")
    full_ttft = val(full, "avg_ttft_s")
    atfree_ttft = val(atfree, "avg_ttft_s")
    full_e2e = e2e(full)
    atfree_e2e = e2e(atfree)
    full_f1 = val(full, "token_f1")
    atfree_f1 = val(atfree, "token_f1")
    full_rouge = val(full, "rouge_l_f1")
    atfree_rouge = val(atfree, "rouge_l_f1")
    reduction = 100.0 * (1.0 - atfree_tokens / full_tokens) if full_tokens > 0 else 0.0
    return {
        "Dataset": dataset,
        "Prompt": summary.get("prompt_template", ""),
        "N": int(val(full, "num_records")),
        "Full F1": f"{full_f1:.4f}",
        "AtFree F1": f"{atfree_f1:.4f}",
        "ΔF1": fmt_delta(atfree_f1 - full_f1),
        "Full Rouge-L": f"{full_rouge:.4f}",
        "AtFree Rouge-L": f"{atfree_rouge:.4f}",
        "ΔRouge-L": fmt_delta(atfree_rouge - full_rouge),
        "Prompt Tokens": f"{atfree_tokens:.0f} ({reduction:.1f}%↓)",
        "TTFT": f"{atfree_ttft:.3f} ({(full_ttft / atfree_ttft) if atfree_ttft > 0 else 0.0:.2f}x)",
        "E2E Lat.": f"{atfree_e2e:.3f} ({(full_e2e / atfree_e2e) if atfree_e2e > 0 else 0.0:.2f}x)",
        "Skip": f"{val(atfree, 'skip_rate'):.1%}",
        "Note": note,
        "summary_path": str(LB_ROOT / rel_path),
        "full_prompt_tokens": full_tokens,
        "atfree_prompt_tokens": atfree_tokens,
        "prompt_reduction_pct": reduction,
        "full_ttft_s": full_ttft,
        "atfree_ttft_s": atfree_ttft,
        "full_e2e_s": full_e2e,
        "atfree_e2e_s": atfree_e2e,
        "full_peak_mem_gb": val(full, "avg_peak_gpu_mem_mb") / 1024.0,
        "atfree_peak_mem_gb": val(atfree, "avg_peak_gpu_mem_mb") / 1024.0,
    }


def write_table(path: Path, rows: List[JsonObj], cols: List[str], delimiter: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, delimiter=delimiter)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r[c] for c in cols})


def tex_escape(s: str) -> str:
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("↓", "$\\downarrow$").replace("Δ", "$\\Delta$")


def write_tex(path: Path, rows: List[JsonObj], cols: List[str]) -> None:
    line_end = " " + chr(92) + chr(92)
    lines = ["\\begin{tabular}{llrrrrrrl}", "\\toprule"]
    lines.append(" & ".join(tex_escape(c) for c in cols) + line_end)
    lines.append("\\midrule")
    for r in rows:
        lines.append(" & ".join(tex_escape(r[c]) for c in cols) + line_end)
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [make_row(ds, rel, note) for ds, rel, note in DATASETS]
    compact_cols = [
        "Dataset", "Prompt", "N", "Full F1", "AtFree F1", "ΔF1",
        "Full Rouge-L", "AtFree Rouge-L", "Prompt Tokens", "TTFT", "E2E Lat.", "Skip", "Note",
    ]
    raw_cols = list(rows[0].keys())
    write_table(OUT / "longbench_generalization_table.tsv", rows, compact_cols, "\t")
    write_table(OUT / "longbench_generalization_table.csv", rows, compact_cols, ",")
    write_table(OUT / "longbench_generalization_table_raw.tsv", rows, raw_cols, "\t")
    tex_cols = ["Dataset", "N", "Full F1", "AtFree F1", "ΔF1", "Prompt Tokens", "TTFT", "E2E Lat.", "Note"]
    write_tex(OUT / "longbench_generalization_table.tex", rows, tex_cols)
    print(f"Wrote LongBench generalization tables to {OUT}")


if __name__ == "__main__":
    main()
