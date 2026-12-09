"""
generate_main_table_v2.py
COMI 风格主实验表格：
- 三个模型作为 block，斜体加粗标注
- 5个数据集一行，分 Part I / Part II
- 每列：E2E-S↑、Mem↓、Q
- 三个模型合并在同一张 tabular，列头只出现一次
- AtFree 行加粗，模型间用 \\midrule 分隔
- 数据集按 AtFree E2E Speedup 从高到低排列
"""
import json
from pathlib import Path

ROOT = (Path(__file__).resolve().parents[1] / 'outputs/baseline_compare')
OUT_DIR = (Path(__file__).resolve().parents[1] / 'figures_tables/main_tables')
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("Qwen3-8B",                 "Qwen3-8B"),
    ("Llama-3.1-8B-Instruct",    "Llama-3.1-8B-Instruct"),
    ("Mistral-7B-Instruct-v0.3", "Mistral-7B-Instruct-v0.3"),
]

DATASETS_PART1 = ["triviaqa", "narrativeqa", "multi_news", "musique", "hotpotqa"]
DATASETS_PART2 = ["samsum", "2wikimqa", "qmsum", "multifieldqa_en", "qasper"]

DS_LABELS = {
    "hotpotqa":       "HotpotQA",
    "2wikimqa":       "2WikiMQA",
    "musique":        "MuSiQue",
    "multifieldqa_en":"MFieldQA",
    "qasper":         "Qasper",
    "narrativeqa":    "NarrativeQA",
    "triviaqa":       "TriviaQA",
    "qmsum":          "QMSum",
    "samsum":         "SAMSum",
    "multi_news":     "MultiNews",
}

METHODS = [
    ("bge",          "BGE"),
    ("llmlingua2",   "LLMLingua-2"),
    ("longllmlingua","LongLLMLingua"),
    ("snapkv",       "SnapKV"),
    ("streamingllm", "StreamingLLM"),
    ("atfree",       r"\textbf{AtFree (Ours)}"),
]

QUALITY_THRESH = 0.95


def get_metrics(p: Path):
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if "budgets" in d:
        d = next(iter(d["budgets"].values()))
    for v in d.values():
        if isinstance(v, dict) and "token_f1" in v:
            return v
    return None


def load_method(model_id, ds, method):
    if method == "full_prompt":
        return get_metrics(ROOT / "full_prompt" / model_id / ds / "summary.json")
    if method == "atfree":
        return get_metrics(ROOT / "atfree_longbench" / model_id / ds / "summary.json")
    bl_dir = ROOT / "baselines_longbench" / model_id / ds
    if not bl_dir.exists():
        return None
    best, best_f1 = None, -1.0
    for c in bl_dir.iterdir():
        if not (c.is_dir() and c.name.startswith(method)):
            continue
        m = get_metrics(c / "summary.json")
        if m and float(m.get("token_f1", -1)) > best_f1:
            best_f1 = float(m["token_f1"])
            best = m
    return best


def e2e_s(m):
    return float(m.get("avg_end_to_end_latency_s") or m.get("avg_latency_s") or 0)

def mem_mb(m):
    return float(m.get("avg_peak_gpu_mem_mb") or 0)

def f1(m):
    return float(m.get("token_f1") or 0)

def fmt_speedup(val, ref):
    if val <= 0 or ref <= 0:
        return "{-}"
    return f"{ref/val:.2f}\\times"

def fmt_mem(val, ref):
    if val <= 0 or ref <= 0:
        return "{-}"
    pct = (ref - val) / ref * 100
    return f"{pct:.1f}\\%"

def fmt_q(val, ref_f1_val):
    if val <= 0 or ref_f1_val <= 0:
        return "{-}"
    return "$\\checkmark$" if val >= QUALITY_THRESH * ref_f1_val else "$\\times$"


def build_part(datasets):
    n = len(datasets)
    ncols = 1 + n * 3
    col_spec = "l|" + "|".join(["rrr"] * n)

    # header
    ds_header = "\\textbf{Method}"
    for ds in datasets:
        ds_header += " & \\multicolumn{3}{c}{\\textbf{" + DS_LABELS[ds] + "}}"
    ds_header += " \\\\"

    cmidrule = "".join(
        "\\cmidrule(lr){" + str(2 + i*3) + "-" + str(4 + i*3) + "}"
        for i in range(n)
    )

    sub_header = ""
    for _ in datasets:
        sub_header += " & E2E-S$\\uparrow$ & Mem$\\downarrow$ & Q"
    sub_header += " \\\\"

    lines = [
        "\\begin{tabular}{" + col_spec + "}",
        "\\toprule",
        ds_header,
        cmidrule,
        sub_header,
        "\\midrule",
    ]

    for model_idx, (model_id, model_label) in enumerate(MODELS):
        full_refs = {ds: load_method(model_id, ds, "full_prompt") for ds in datasets}

        model_cell = "\\textit{\\textbf{" + model_label + "}}"
        lines.append("\\multicolumn{" + str(ncols) + "}{l}{" + model_cell + "} \\\\")
        lines.append("\\midrule")

        for method_key, method_label in METHODS:
            row = method_label
            for ds in datasets:
                full = full_refs.get(ds)
                m = load_method(model_id, ds, method_key)
                if m is None or full is None:
                    row += " & {-} & {-} & {-}"
                    continue
                row += (
                    " & " + fmt_speedup(e2e_s(m), e2e_s(full)) +
                    " & " + fmt_mem(mem_mb(m), mem_mb(full)) +
                    " & " + fmt_q(f1(m), f1(full))
                )
            row += " \\\\"
            lines.append(row)

        if model_idx < len(MODELS) - 1:
            lines.append("\\midrule")

    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def build_full_table():
    caption = (
        "Main results across three backbone LLMs on ten LongBench datasets. "
        "E2E-S: end-to-end latency speedup vs.\\ full-prompt inference ($\\uparrow$). "
        "Mem: peak GPU memory reduction vs.\\ full-prompt ($\\downarrow$, negative = more memory used). "
        "Q: $\\checkmark$ if token F1 $\\geq$ 95\\% of full-prompt F1, $\\times$ otherwise. "
        "Datasets ordered by AtFree E2E speedup (high to low)."
    )

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\caption{" + caption + "}",
        "\\label{tab:main_results}",
        "",
        "\\noindent\\textbf{Part~I} (TriviaQA, NarrativeQA, MultiNews, MuSiQue, HotpotQA)\\\\[3pt]",
        "\\resizebox{\\textwidth}{!}{",
        build_part(DATASETS_PART1),
        "}",
        "",
        "\\vspace{6pt}",
        "\\noindent\\textbf{Part~II} (SAMSum, 2WikiMQA, QMSum, MultifieldQA, Qasper)\\\\[3pt]",
        "\\resizebox{\\textwidth}{!}{",
        build_part(DATASETS_PART2),
        "}",
        "\\end{table*}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    tex = build_full_table()
    out = OUT_DIR / "main_table_v2.tex"
    out.write_text(tex, encoding="utf-8")
    print(f"Written: {out}")
    print()
    for i, line in enumerate(tex.split("\n"), 1):
        print(f"{i:3}| {line}")
