#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_ROOT = ROOT / "figures_tables" / "new" / "stage1_sweep"
DEFAULT_OUTPUT_ROOT = ROOT / "figures_tables" / "new" / "stage1_sweep"

VAL_COLOR = "#4C78A8"
TEST_COLOR = "#E39C37"
SAFE_COLOR = "#C95D63"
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
        "xtick.labelsize": 8.8,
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


def load_results(path: Path) -> list[dict[str, Any]]:
    obj = load_json(path)
    return obj["results"]


def pct(x: float) -> float:
    return 100.0 * float(x)


def build_summary_rows(val_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for vr, tr in zip(val_rows, test_rows):
        out.append({
            "Keep Ratio": f"{float(vr['keep_ratio']):.2f}",
            "Val Must Recall": f"{pct(vr['must_keep_recall']):.2f}",
            "Test Must Recall": f"{pct(tr['must_keep_recall']):.2f}",
            "Val Full-Must Rows": f"{pct(vr['row_full_must_covered_rate']):.2f}",
            "Test Full-Must Rows": f"{pct(tr['row_full_must_covered_rate']):.2f}",
            "Val Safe-Drop Kept": f"{pct(vr['safe_drop_kept_recall']):.2f}",
            "Test Safe-Drop Kept": f"{pct(tr['safe_drop_kept_recall']):.2f}",
            "Val Avg Kept Chunks": f"{float(vr['avg_kept_chunks']):.2f}",
            "Test Avg Kept Chunks": f"{float(tr['avg_kept_chunks']):.2f}",
        })
    return out


def write_tables(rows: list[dict[str, str]], out_dir: Path) -> None:
    cols = list(rows[0].keys())
    for suffix, delim in (("csv", ","), ("tsv", "\t")):
        with (out_dir / f"stage1_sweep_table.{suffix}").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, delimiter=delim)
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Keep Ratio & Val Must & Test Must & Val Full-Must & Test Full-Must & Val Safe & Test Safe & Val Chunks & Test Chunks \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            rf"{r['Keep Ratio']} & {r['Val Must Recall']} & {r['Test Must Recall']} & {r['Val Full-Must Rows']} & "
            rf"{r['Test Full-Must Rows']} & {r['Val Safe-Drop Kept']} & {r['Test Safe-Drop Kept']} & "
            rf"{r['Val Avg Kept Chunks']} & {r['Test Avg Kept Chunks']} \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "stage1_sweep_table.tex").write_text("\n".join(lines), encoding="utf-8")


def plot_main(val_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]], out_dir: Path) -> None:
    setup_style()
    xs = [float(r["keep_ratio"]) for r in test_rows]
    val_must = [pct(r["must_keep_recall"]) for r in val_rows]
    test_must = [pct(r["must_keep_recall"]) for r in test_rows]
    val_safe = [pct(r["safe_drop_kept_recall"]) for r in val_rows]
    test_safe = [pct(r["safe_drop_kept_recall"]) for r in test_rows]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), constrained_layout=True)

    ax = axes[0]
    ax.plot(xs, val_must, marker="o", ms=5.0, lw=2.0, color=VAL_COLOR, label="Validation")
    ax.plot(xs, test_must, marker="s", ms=4.8, lw=2.0, color=TEST_COLOR, label="Test")
    ax.axvline(0.70, color="#8E8E8E", lw=1.0, ls="--")
    ax.scatter([0.70], [test_must[xs.index(0.70)]], s=58, color=TEST_COLOR, edgecolor="white", zorder=5)
    ax.set_xlabel("Stage1 keep ratio")
    ax.set_ylabel("Must-recall coverage (%)")
    ax.set_title("Stage1 retains must-recall evidence")
    ax.set_ylim(88.0, 100.02)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)

    ax = axes[1]
    ax.plot(xs, val_safe, marker="o", ms=5.0, lw=2.0, color=SAFE_COLOR, label="Validation safe-drop kept")
    ax.plot(xs, test_safe, marker="s", ms=4.8, lw=2.0, color="#9D7660", label="Test safe-drop kept")
    ax.axvline(0.70, color="#8E8E8E", lw=1.0, ls="--")
    ax.scatter([0.70], [test_safe[xs.index(0.70)]], s=58, color="#9D7660", edgecolor="white", zorder=5)
    ax.set_xlabel("Stage1 keep ratio")
    ax.set_ylabel("Safe-drop chunks kept (%)")
    ax.set_title("Higher recall increases retained distractors")
    ax.set_ylim(30.0, 96.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    fig.suptitle("Stage1 safety–compression trade-off", y=1.03, fontsize=11.0)
    fig.savefig(out_dir / "stage1_sweep_main.pdf")
    fig.savefig(out_dir / "stage1_sweep_main.png")
    plt.close(fig)


def plot_supporting(val_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]], out_dir: Path) -> None:
    setup_style()
    xs = [float(r["keep_ratio"]) for r in test_rows]
    val_full = [pct(r["row_full_must_covered_rate"]) for r in val_rows]
    test_full = [pct(r["row_full_must_covered_rate"]) for r in test_rows]
    val_chunks = [float(r["avg_kept_chunks"]) for r in val_rows]
    test_chunks = [float(r["avg_kept_chunks"]) for r in test_rows]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), constrained_layout=True)

    ax = axes[0]
    ax.plot(xs, val_full, marker="o", ms=5.0, lw=2.0, color=VAL_COLOR, label="Validation")
    ax.plot(xs, test_full, marker="s", ms=4.8, lw=2.0, color=TEST_COLOR, label="Test")
    ax.axvline(0.70, color="#8E8E8E", lw=1.0, ls="--")
    ax.set_xlabel("Stage1 keep ratio")
    ax.set_ylabel("Rows with full must coverage (%)")
    ax.set_title("Conversation-level safety")
    ax.set_ylim(99.3, 100.02)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)

    ax = axes[1]
    ax.plot(xs, val_chunks, marker="o", ms=5.0, lw=2.0, color="#4C78A8", label="Validation")
    ax.plot(xs, test_chunks, marker="s", ms=4.8, lw=2.0, color="#E39C37", label="Test")
    ax.axvline(0.70, color="#8E8E8E", lw=1.0, ls="--")
    ax.set_xlabel("Stage1 keep ratio")
    ax.set_ylabel("Average kept chunks")
    ax.set_title("Context cost grows with keep ratio")
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)

    fig.suptitle("Supporting Stage1 sweep diagnostics", y=1.03, fontsize=11.0)
    fig.savefig(out_dir / "stage1_sweep_supporting.pdf")
    fig.savefig(out_dir / "stage1_sweep_supporting.png")
    plt.close(fig)


def write_meta(val_json: Path, test_json: Path, out_dir: Path) -> None:
    meta = {
        "val_summary_json": str(val_json),
        "test_summary_json": str(test_json),
        "selected_keep_ratio_marker": 0.70,
        "primary_metrics": [
            "must_keep_recall",
            "safe_drop_kept_recall",
            "row_full_must_covered_rate",
            "avg_kept_chunks",
        ],
    }
    (out_dir / "stage1_sweep_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot paper-ready Stage1 sweep figures")
    ap.add_argument("--input_root", default=str(DEFAULT_INPUT_ROOT))
    ap.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    args = ap.parse_args()

    input_root = Path(args.input_root)
    out_dir = Path(args.output_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_json = input_root / "val" / "stage1_safety_sweep.summary.json"
    test_json = input_root / "test" / "stage1_safety_sweep.summary.json"
    val_rows = load_results(val_json)
    test_rows = load_results(test_json)

    summary_rows = build_summary_rows(val_rows, test_rows)
    write_tables(summary_rows, out_dir)
    plot_main(val_rows, test_rows, out_dir)
    plot_supporting(val_rows, test_rows, out_dir)
    write_meta(val_json, test_json, out_dir)
    print(f"[DONE] Wrote Stage1 sweep figures/tables to: {out_dir}")


if __name__ == "__main__":
    main()
