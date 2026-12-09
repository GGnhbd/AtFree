#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ABLATION_ROOT = ROOT / "outputs" / "stage2_ablation_online"
DEFAULT_OUTPUT_ROOT = ROOT / "figures_tables" / "new" / "stage2_ablation_online"

VARIANT_SPECS = [
    ("full_features", "Full Stage2", "full"),
    ("wo_stage1_prior_fb0.1", "w/o Stage-1 Prior", "ablation"),
    ("wo_budget_awareness_fb0.1", "w/o Budget Awareness", "ablation"),
    ("wo_query_relevance_fb0.1", "w/o Query Relevance", "ablation"),
    ("wo_structure_reasoning_fb0.1", "w/o Struct./Reason.", "ablation"),
    ("budget_only_fb0.1", "Budget-Only", "lower_bound"),
    ("relevance_only_fb0.1", "Relevance-Only", "lower_bound"),
]

DISPLAY_NAME = {
    "full": "Full Stage2",
    "ablation": "Feature-group ablation",
    "lower_bound": "Single-signal lower bound",
}

COLOR_MAP = {
    "full": "#4C78A8",
    "ablation": "#E39C37",
    "lower_bound": "#C95D63",
}

EDGE_COLOR = "#2F2F2F"
GRID_COLOR = "#CFCFCF"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 10.0,
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.4,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.28,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "figure.dpi": 300,
    })


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def s2_block(summary: dict[str, Any]) -> dict[str, Any]:
    return summary["stage1_then_stage2_span"]


def safe_float(x: Any) -> float:
    try:
        y = float(x)
        return 0.0 if math.isnan(y) or math.isinf(y) else y
    except Exception:
        return 0.0


def token_reduction(prompt_tokens: float, src_tokens: float) -> float:
    return 100.0 * (1.0 - prompt_tokens / src_tokens) if src_tokens > 0 else 0.0


def escape_latex(text: str) -> str:
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "_": r"\_",
        "#": r"\#",
    }
    out = text
    for k, v in repl.items():
        out = out.replace(k, v)
    return out


def collect_rows(ablation_root: Path, dataset: str) -> list[dict[str, Any]]:
    dataset_root = ablation_root / dataset
    if not dataset_root.exists():
        raise FileNotFoundError(dataset_root)

    rows: list[dict[str, Any]] = []
    for dirname, label, group in VARIANT_SPECS:
        summary = load_json(dataset_root / dirname / "summary.json")
        block = s2_block(summary)
        rows.append({
            "variant_dir": dirname,
            "variant_label": label,
            "variant_group": group,
            "dataset": dataset,
            "model": str(summary.get("hf_model", "")),
            "num_samples": int(block.get("num_samples", 0)),
            "num_skipped": int(block.get("num_skipped", 0)),
            "skip_rate": safe_float(block.get("skip_rate", 0.0)),
            "exact_match": safe_float(block.get("exact_match", 0.0)),
            "token_f1": safe_float(block.get("token_f1", 0.0)),
            "rouge_l_f1": safe_float(block.get("rouge_l_f1", 0.0)),
            "avg_prompt_tokens": safe_float(block.get("avg_prompt_tokens", 0.0)),
            "avg_source_prompt_tokens_est": safe_float(block.get("avg_source_prompt_tokens_est", 0.0)),
            "token_reduction_pct": token_reduction(
                safe_float(block.get("avg_prompt_tokens", 0.0)),
                safe_float(block.get("avg_source_prompt_tokens_est", 0.0)),
            ),
            "avg_kept_chunks": safe_float(block.get("avg_kept_chunks", 0.0)),
            "avg_ttft_s": safe_float(block.get("avg_ttft_s", 0.0)),
            "avg_end_to_end_latency_s": safe_float(block.get("avg_end_to_end_latency_s", 0.0)),
            "avg_peak_gpu_mem_mb": safe_float(block.get("avg_peak_gpu_mem_mb", 0.0)),
            "avg_span_selected_count": safe_float(block.get("avg_span_selected_count", 0.0)),
            "avg_span_selected_token_ratio": safe_float(block.get("avg_span_selected_token_ratio", 0.0)),
            "avg_span_avg_margin": safe_float(block.get("avg_span_avg_margin", 0.0)),
        })

    ref_f1 = rows[0]["token_f1"]
    ref_em = rows[0]["exact_match"]
    ref_rouge = rows[0]["rouge_l_f1"]
    for row in rows:
        row["delta_f1_vs_full"] = row["token_f1"] - ref_f1
        row["delta_em_vs_full"] = row["exact_match"] - ref_em
        row["delta_rouge_vs_full"] = row["rouge_l_f1"] - ref_rouge
    return rows


def write_tables(rows: list[dict[str, Any]], out_dir: Path) -> None:
    cols = [
        "variant_label", "variant_group", "num_samples", "num_skipped", "skip_rate",
        "exact_match", "token_f1", "rouge_l_f1", "delta_f1_vs_full",
        "avg_prompt_tokens", "token_reduction_pct", "avg_kept_chunks",
        "avg_span_selected_count", "avg_span_selected_token_ratio", "avg_span_avg_margin",
        "avg_ttft_s", "avg_end_to_end_latency_s", "avg_peak_gpu_mem_mb",
    ]
    for suffix, delim in (("csv", ","), ("tsv", "\t")):
        with (out_dir / f"stage2_ablation_online_table.{suffix}").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=cols,
                delimiter=delim,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)

    best_em = max(r["exact_match"] for r in rows)
    best_f1 = max(r["token_f1"] for r in rows)
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Variant & EM & F1 & Rouge-L & $\Delta$F1 & Prompt Tokens & TTFT & E2E Lat. \\",
        r"\midrule",
    ]
    for r in rows:
        em = f"{r['exact_match']:.3f}"
        f1 = f"{r['token_f1']:.3f}"
        if abs(r["exact_match"] - best_em) < 1e-12:
            em = rf"\textbf{{{em}}}"
        if abs(r["token_f1"] - best_f1) < 1e-12:
            f1 = rf"\textbf{{{f1}}}"
        lines.append(
            rf"{escape_latex(r['variant_label'])} & {em} & {f1} & {r['rouge_l_f1']:.3f} & "
            rf"{r['delta_f1_vs_full']:+.3f} & {r['avg_prompt_tokens']:.1f} & {r['avg_ttft_s']:.3f} & {r['avg_end_to_end_latency_s']:.3f} \\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "stage2_ablation_online_table.tex").write_text("\n".join(lines), encoding="utf-8")


def group_handles() -> list[Line2D]:
    return [
        Line2D(
            [0], [0], marker="s", linestyle="", markersize=8,
            markerfacecolor=COLOR_MAP[key], markeredgecolor=EDGE_COLOR,
            label=DISPLAY_NAME[key],
        )
        for key in ("full", "ablation", "lower_bound")
    ]


def plot_main(rows: list[dict[str, Any]], out_dir: Path) -> None:
    setup_style()
    labels = [r["variant_label"] for r in rows]
    colors = [COLOR_MAP[r["variant_group"]] for r in rows]
    f1_vals = [r["token_f1"] for r in rows]
    best_f1 = max(f1_vals)
    x = list(range(len(rows)))

    fig, ax = plt.subplots(figsize=(6.8, 4.0), constrained_layout=True)
    bars = ax.bar(x, f1_vals, width=0.72, color=colors, edgecolor=EDGE_COLOR, linewidth=0.75)
    ymin = max(0.0, min(f1_vals) - 0.055)
    ymax = min(1.0, max(f1_vals) + 0.06)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right")
    ax.set_ylabel("Token F1")
    ax.set_title("")
    for bar, val in zip(bars, f1_vals):
        txt = f"{val:.3f}"
        weight = "bold" if abs(val - best_f1) < 1e-12 else "normal"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.0045,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight=weight,
        )
    ax.legend(handles=group_handles(), loc="upper right", frameon=True, framealpha=0.95)
    fig.suptitle(f"Stage2 online ablation on {rows[0]['dataset']}", y=1.02, fontsize=11.0)
    fig.savefig(out_dir / "stage2_ablation_online_main.pdf")
    fig.savefig(out_dir / "stage2_ablation_online_main.png")
    plt.close(fig)


def plot_tradeoff(rows: list[dict[str, Any]], out_dir: Path) -> None:
    setup_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.2), constrained_layout=True)
    full_x = rows[0]["avg_prompt_tokens"]
    full_y = rows[0]["token_f1"]
    ax.axvline(full_x, color="#9A9A9A", lw=0.9, ls="--", alpha=0.8)
    ax.axhline(full_y, color="#9A9A9A", lw=0.9, ls="--", alpha=0.8)
    for i, r in enumerate(rows):
        dx = 6 if i % 2 == 0 else -54
        dy = 6 if i < 4 else -10
        ha = "left"
        if r["variant_label"] == "w/o Budget Awareness":
            dx = -92
            dy = 2
            ha = "right"
        ax.scatter(
            r["avg_prompt_tokens"],
            r["token_f1"],
            s=82 if r["variant_group"] == "full" else 66,
            color=COLOR_MAP[r["variant_group"]],
            edgecolor=EDGE_COLOR,
            linewidth=0.7,
            zorder=3,
        )
        ax.annotate(
            r["variant_label"],
            (r["avg_prompt_tokens"], r["token_f1"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.9,
        )
    ax.set_xlabel("Average prompt tokens")
    ax.set_ylabel("Token F1")
    ax.set_title("Accuracy–efficiency trade-off")
    ax.legend(
        handles=group_handles(),
        loc="lower left",
        bbox_to_anchor=(0.02, 0.12),
        frameon=True,
        framealpha=0.95,
    )
    fig.savefig(out_dir / "stage2_ablation_online_tradeoff.pdf")
    fig.savefig(out_dir / "stage2_ablation_online_tradeoff.png")
    plt.close(fig)


def plot_delta(rows: list[dict[str, Any]], out_dir: Path) -> None:
    setup_style()
    delta_rows = rows[1:]
    labels = [r["variant_label"] for r in delta_rows]
    vals = [r["delta_f1_vs_full"] for r in delta_rows]
    colors = [COLOR_MAP[r["variant_group"]] for r in delta_rows]
    x = list(range(len(delta_rows)))

    fig, ax = plt.subplots(figsize=(7.6, 3.8), constrained_layout=True)
    bars = ax.bar(x, vals, width=0.72, color=colors, edgecolor=EDGE_COLOR, linewidth=0.75)
    ax.axhline(0.0, color="#666666", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right")
    ax.set_ylabel(r"$\Delta$ Token F1 vs Full")
    ax.set_title("Performance drop relative to full Stage2")
    ax.set_ylim(min(vals) - 0.025, 0.01)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val - 0.0035, f"{val:+.3f}", ha="center", va="top", fontsize=8.0)
    fig.savefig(out_dir / "stage2_ablation_online_delta.pdf")
    fig.savefig(out_dir / "stage2_ablation_online_delta.png")
    plt.close(fig)


def write_meta(rows: list[dict[str, Any]], ablation_root: Path, out_dir: Path) -> None:
    meta = {
        "ablation_root": str(ablation_root),
        "dataset": rows[0]["dataset"] if rows else "",
        "variant_dirs": [r["variant_dir"] for r in rows],
        "num_variants": len(rows),
        "full_stage2_token_f1": rows[0]["token_f1"] if rows else None,
        "full_stage2_exact_match": rows[0]["exact_match"] if rows else None,
    }
    (out_dir / "stage2_ablation_online_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot paper-ready Stage2 online ablation figures")
    ap.add_argument("--ablation_root", default=str(DEFAULT_ABLATION_ROOT))
    ap.add_argument("--dataset", default="hotpotqa")
    ap.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    args = ap.parse_args()

    ablation_root = Path(args.ablation_root)
    out_dir = Path(args.output_root) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_rows(ablation_root, args.dataset)
    write_tables(rows, out_dir)
    plot_main(rows, out_dir)
    plot_tradeoff(rows, out_dir)
    plot_delta(rows, out_dir)
    write_meta(rows, ablation_root, out_dir)
    print(f"[DONE] Wrote Stage2 online ablation figures/tables to: {out_dir}")


if __name__ == "__main__":
    main()
