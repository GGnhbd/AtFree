"""
generate_main_table.py
批量读取所有主实验 summary.json，生成三个模型的主实验 LaTeX 表格。
指标：TTFT Speedup, E2E Latency Speedup, Peak GPU Mem Reduction, Quality (✓/✗)
Quality 标准：token_f1 >= 0.95 * full_prompt_f1
"""
import json
import re
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[1] / 'outputs/baseline_compare')

MODELS = [
    ("Qwen3-8B",               "Qwen3-8B"),
    ("Llama-3.1-8B-Instruct",  "Llama-3.1-8B"),
    ("Mistral-7B-Instruct-v0.3","Mistral-7B"),
]

DATASETS = [
    "hotpotqa", "2wikimqa", "musique", "multifieldqa_en",
    "qasper", "narrativeqa", "triviaqa", "qmsum", "samsum", "multi_news",
]

METHODS_ORDER = ["full_prompt", "bge", "llmlingua2", "longllmlingua", "snapkv", "streamingllm", "atfree"]
METHOD_LABELS = {
    "full_prompt":  "Full Prompt",
    "bge":          "BGE",
    "llmlingua2":   "LLMLingua-2",
    "longllmlingua":"LongLLMLingua",
    "snapkv":       "SnapKV",
    "streamingllm": "StreamingLLM",
    "atfree":       "\\textbf{AtFree (Ours)}",
}

QUALITY_THRESH = 0.95


def find_summary(model_dir: Path, ds: str, method: str) -> dict | None:
    """Find the best summary.json for a given method/dataset."""
    if method == "full_prompt":
        p = ROOT / "full_prompt" / model_dir.name / ds / "summary.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return d.get("full") or next(iter(d.values()), None) if not d.get("full") else d["full"]
        return None

    if method == "atfree":
        p = ROOT / "atfree_longbench" / model_dir.name / ds / "summary.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            # nested budget structure
            if "budgets" in d:
                # pick any budget
                inner = next(iter(d["budgets"].values()))
                return inner.get("stage1_then_stage2_span")
            return d.get("stage1_then_stage2_span")
        return None

    # baselines
    bl_dir = ROOT / "baselines_longbench" / model_dir.name / ds
    if not bl_dir.exists():
        return None
    # find subdirs matching method prefix
    candidates = sorted(bl_dir.iterdir())
    matched = [c for c in candidates if c.is_dir() and c.name.startswith(method)]
    if not matched:
        return None
    # pick the one with highest token_f1
    best = None
    best_f1 = -1.0
    for c in matched:
        sp = c / "summary.json"
        if not sp.exists():
            continue
        d = json.loads(sp.read_text(encoding="utf-8"))
        # find the metrics dict
        metrics = None
        for key in ("bge", "llmlingua", "snapkv", "streamingllm"):
            if key in d:
                metrics = d[key]
                break
        if metrics is None:
            # try first value
            vals = [v for v in d.values() if isinstance(v, dict) and "token_f1" in v]
            if vals:
                metrics = vals[0]
        if metrics and metrics.get("token_f1", -1) > best_f1:
            best_f1 = metrics["token_f1"]
            best = metrics
    return best


def get_metrics(m: dict | None) -> tuple:
    """Return (ttft_s, e2e_latency_s, peak_mem_mb, token_f1) or None."""
    if m is None:
        return None
    ttft    = m.get("avg_end_to_end_ttft_s") or m.get("avg_ttft_s")
    e2e     = m.get("avg_end_to_end_latency_s") or m.get("avg_latency_s")
    mem     = m.get("avg_peak_gpu_mem_mb")
    f1      = m.get("token_f1")
    if any(v is None for v in (ttft, e2e, mem, f1)):
        return None
    return (float(ttft), float(e2e), float(mem), float(f1))


def fmt_speedup(val: float | None, ref: float) -> str:
    if val is None or ref == 0:
        return "—"
    return f"{ref / val:.2f}×"


def fmt_mem(val: float | None, ref: float) -> str:
    if val is None or ref == 0:
        return "—"
    return f"{(ref - val) / ref * 100:.1f}\\%"


def quality_mark(f1: float | None, full_f1: float) -> str:
    if f1 is None:
        return "—"
    return "✓" if f1 >= QUALITY_THRESH * full_f1 else "✗"


def build_table(model_id: str, model_label: str) -> str:
    model_dir = ROOT / "full_prompt" / model_id  # just for path ref

    # ── collect all data ──────────────────────────────────────────────────────
    data: dict[str, dict[str, tuple]] = {}   # data[method][ds] = (ttft, e2e, mem, f1)
    for method in METHODS_ORDER:
        data[method] = {}
        for ds in DATASETS:
            m = find_summary(ROOT / model_id, ds, method)
            metrics = get_metrics(m)
            data[method][ds] = metrics

    # ── build LaTeX ───────────────────────────────────────────────────────────
    ds_labels = {
        "hotpotqa": "HotpotQA", "2wikimqa": "2WikiMQA", "musique": "MuSiQue",
        "multifieldqa_en": "MultifieldQA", "qasper": "Qasper",
        "narrativeqa": "NarrativeQA", "triviaqa": "TriviaQA",
        "qmsum": "QMSum", "samsum": "SAMSum", "multi_news": "MultiNews",
    }

    col_spec = "l" + "rrrr" * len(DATASETS)
    lines = [
        f"% ===== {model_label} =====",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        f"\\caption{{Main results on {model_label}. TTFT-S = TTFT Speedup vs.\ full prompt; "
        r"E2E-S = end-to-end latency speedup; Mem$\downarrow$ = peak GPU memory reduction; "
        r"Q = quality ({\small ✓} if token F1 $\geq$ 95\% of full-prompt F1, {\small ✗} otherwise).}",
        r"\label{tab:main_" + model_id.replace("-", "_").replace(".", "_") + r"}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "rrrr" * len(DATASETS) + "}",
        r"\toprule",
    ]

    # dataset header row
    ds_header = "Method"
    for ds in DATASETS:
        ds_header += f" & \\multicolumn{{4}}{{c}}{{{ds_labels[ds]}}}"
    lines.append(ds_header + r" \\")

    # sub-header
    sub = ""
    for _ in DATASETS:
        sub += r" & TTFT-S & E2E-S & Mem$\downarrow$ & Q"
    lines.append(r"\cmidrule(lr){2-" + str(1 + 4 * len(DATASETS)) + r"}")
    lines.append(sub + r" \\")
    lines.append(r"\midrule")

    for method in METHODS_ORDER:
        label = METHOD_LABELS[method]
        row = label
        for ds in DATASETS:
            full_metrics = data["full_prompt"].get(ds)
            m = data[method].get(ds)
            if full_metrics is None or m is None:
                row += " & — & — & — & —"
                continue
            ref_ttft, ref_e2e, ref_mem, full_f1 = full_metrics
            ttft, e2e, mem, f1 = m
            row += (
                f" & {fmt_speedup(ttft, ref_ttft)}"
                f" & {fmt_speedup(e2e, ref_e2e)}"
                f" & {fmt_mem(mem, ref_mem)}"
                f" & {quality_mark(f1, full_f1)}"
            )
        lines.append(row + r" \\")
        if method == "full_prompt":
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    out_dir = (Path(__file__).resolve().parents[1] / 'figures_tables/main_tables')
    out_dir.mkdir(parents=True, exist_ok=True)

    all_tex = []
    for model_id, model_label in MODELS:
        print(f"Building table for {model_label} ...")
        tex = build_table(model_id, model_label)
        all_tex.append(tex)
        (out_dir / f"main_table_{model_id}.tex").write_text(tex, encoding="utf-8")
        print(f"  -> saved to main_table_{model_id}.tex")

    (out_dir / "main_tables_all.tex").write_text("\n\n".join(all_tex), encoding="utf-8")
    print(f"\nDone. All tables written to {out_dir}")
