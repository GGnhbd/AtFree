#!/usr/bin/env python3
"""Build compact Qasper main-results tables from summary JSON files."""
from __future__ import annotations

import argparse, csv, json, math
from pathlib import Path
from typing import Any, Dict, List

JsonObj = Dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs" / "figures_tables" / "qasper_main_results"


def load_json(path: str | Path) -> JsonObj:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def val(d: JsonObj, key: str, default: float = 0.0) -> float:
    try:
        x = float(d.get(key, default))
        return default if math.isnan(x) or math.isinf(x) else x
    except Exception:
        return default


def get_block(summary: JsonObj, preferred: str | None = None) -> JsonObj:
    if preferred and isinstance(summary.get(preferred), dict):
        return summary[preferred]
    for k in ("full", "stage1_only", "stage1_then_stage2_span", "llmlingua_b0p5"):
        if isinstance(summary.get(k), dict):
            return summary[k]
    for v in summary.values():
        if isinstance(v, dict) and "token_f1" in v:
            return v
    raise KeyError("No metric block found in summary")


def e2e(block: JsonObj) -> float:
    if "avg_end_to_end_latency_s" in block:
        return val(block, "avg_end_to_end_latency_s")
    return val(block, "avg_select_context_s") + val(block, "avg_latency_s")


def overhead(block: JsonObj) -> float:
    return val(block, "avg_compress_s") if "avg_compress_s" in block else val(block, "avg_select_context_s")


def make_row(method: str, setting: str, block: JsonObj, full_prompt: float, full_ttft: float, full_e2e: float, full_mem: float, prompt_override: str = "") -> JsonObj:
    prompt = val(block, "avg_prompt_tokens")
    ttft = val(block, "avg_ttft_s")
    end2end = e2e(block)
    mem_mb = val(block, "avg_peak_gpu_mem_mb")
    return {
        "method": method,
        "setting": setting,
        "token_f1": val(block, "token_f1"),
        "rouge_l_f1": val(block, "rouge_l_f1"),
        "avg_prompt_tokens": prompt,
        "prompt_token_reduction_pct": 100.0 * (1.0 - prompt / full_prompt) if full_prompt > 0 else 0.0,
        "avg_ttft_s": ttft,
        "ttft_speedup_vs_full": full_ttft / ttft if ttft > 0 else 0.0,
        "avg_overhead_s": overhead(block),
        "avg_end_to_end_latency_s": end2end,
        "e2e_speedup_vs_full": full_e2e / end2end if end2end > 0 else 0.0,
        "avg_peak_gpu_mem_gb": mem_mb / 1024.0,
        "gpu_mem_reduction_pct": 100.0 * (1.0 - mem_mb / full_mem) if full_mem > 0 else 0.0,
        "skip_rate": val(block, "skip_rate"),
        "prompt_display": prompt_override,
    }


def compact_rows(rows: List[JsonObj]) -> List[JsonObj]:
    out: List[JsonObj] = []
    for r in rows:
        prompt = r["prompt_display"] or f'{r["avg_prompt_tokens"]:.0f} ({r["prompt_token_reduction_pct"]:+.1f}%)'
        out.append({
            "Method": r["method"],
            "Setting": r["setting"],
            "F1 ↑": f'{r["token_f1"]:.4f}',
            "Rouge-L ↑": f'{r["rouge_l_f1"]:.4f}',
            "Prompt Tokens ↓": prompt,
            "TTFT ↓": f'{r["avg_ttft_s"]:.3f} ({r["ttft_speedup_vs_full"]:.2f}x)',
            "E2E Lat. ↓": f'{r["avg_end_to_end_latency_s"]:.3f} ({r["e2e_speedup_vs_full"]:.2f}x)',
            "Peak Mem ↓": f'{r["avg_peak_gpu_mem_gb"]:.1f}G ({r["gpu_mem_reduction_pct"]:+.1f}%)',
        })
    return out


def write_delim(path: Path, rows: List[JsonObj], delimiter: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=delimiter)
        writer.writeheader(); writer.writerows(rows)


def tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("↑", "$\\uparrow$").replace("↓", "$\\downarrow$")


def write_tex(path: Path, rows: List[JsonObj]) -> None:
    cols = list(rows[0].keys())
    line_end = " " + chr(92) + chr(92)
    lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule"]
    lines.append(" & ".join(tex_escape(c) for c in cols) + line_end)
    lines.append("\\midrule")
    for r in rows:
        lines.append(" & ".join(tex_escape(str(r[c])) for c in cols) + line_end)
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full_summary", default=str(ROOT / "outputs/full_stage2_effective_budget_direct_sweep/full_baseline_full/summary.json"))
    ap.add_argument("--stage1_summary", default=str(ROOT / "outputs/full_stage2_effective_budget_direct_sweep/stage1_top085_full/summary.json"))
    ap.add_argument("--atfree_summary", default=str(ROOT / "outputs/full_stage2_effective_budget_direct_sweep/stage2_direct_budget_b0.50_full/summary.json"))
    ap.add_argument("--snapkv_summary", default=str(ROOT / "outputs/snapkv_qwen2.5_qasper_full/c2048_w32_k7_full/summary.json"))
    ap.add_argument("--llmlingua_summary", default=str(ROOT / "outputs/llmlingua2_official_qasper_config_full/summary.json"))
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    full = get_block(load_json(args.full_summary), "full")
    stage1 = get_block(load_json(args.stage1_summary), "stage1_only")
    atfree = get_block(load_json(args.atfree_summary), "stage1_then_stage2_span")
    snapkv_sum = load_json(args.snapkv_summary); snapkv = get_block(snapkv_sum, "full")
    llm = get_block(load_json(args.llmlingua_summary), "llmlingua_b0p5")

    full_prompt, full_ttft, full_e2e = val(full, "avg_prompt_tokens"), val(full, "avg_ttft_s"), e2e(full)
    full_mem = val(full, "avg_peak_gpu_mem_mb")
    snap_cap = str(snapkv_sum.get("snapkv_max_capacity_prompt", ""))
    snap_prompt = f'{val(snapkv, "avg_prompt_tokens"):.0f} / KV-{snap_cap}' if snap_cap else ""

    rows = [
        make_row("Full", "No compression", full, full_prompt, full_ttft, full_e2e, full_mem),
        make_row("Stage1", "Top-0.85 chunks", stage1, full_prompt, full_ttft, full_e2e, full_mem),
        make_row("AtFree", "Stage2 B=0.50", atfree, full_prompt, full_ttft, full_e2e, full_mem),
        make_row("SnapKV", f'KV cap={snap_cap}, w={snapkv_sum.get("snapkv_window_size", "")}', snapkv, full_prompt, full_ttft, full_e2e, full_mem, snap_prompt),
        make_row("LLMLingua-2", "Official config", llm, full_prompt, full_ttft, full_e2e, full_mem),
    ]
    compact = compact_rows(rows)
    write_delim(out / "qasper_main_results_table.tsv", compact, "\t")
    write_delim(out / "qasper_main_results_table.csv", compact, ",")
    write_delim(out / "qasper_main_results_table_raw.tsv", rows, "\t")
    write_tex(out / "qasper_main_results_table.tex", compact)
    print(f"Wrote Qasper main results tables to {out}")


if __name__ == "__main__":
    main()
