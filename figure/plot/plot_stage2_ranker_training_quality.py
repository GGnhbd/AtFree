#!/usr/bin/env python3
"""Plot Stage2 ranker training-quality figure in a paper-ready style."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "stage2"
OUT_DIR = ROOT / "outputs" / "figures_tables" / "stage2_ranker"

LOG_RE = re.compile(
    r"\[(?P<iter>\d+)\]\s+train's ndcg@1: (?P<tr1>[0-9.]+)\s+train's ndcg@3: (?P<tr3>[0-9.]+)\s+train's ndcg@5: (?P<tr5>[0-9.]+)\s+val's ndcg@1: (?P<va1>[0-9.]+)\s+val's ndcg@3: (?P<va3>[0-9.]+)\s+val's ndcg@5: (?P<va5>[0-9.]+)"
)
BEST_RE = re.compile(
    r"\[(?P<iter>\d+)\]\s+train's ndcg@1: (?P<tr1>[0-9.]+)\s+train's ndcg@3: (?P<tr3>[0-9.]+)\s+train's ndcg@5: (?P<tr5>[0-9.]+)\s+val's ndcg@1: (?P<va1>[0-9.]+)\s+val's ndcg@3: (?P<va3>[0-9.]+)\s+val's ndcg@5: (?P<va5>[0-9.]+)"
)

MODELS = [
    ("teacher_conservative", "teacher_conservative_lambdarank", "Teacher-conservative"),
    ("teacher_all", "teacher_all_lambdarank", "Teacher-all"),
    ("oracle_only", "oracle_only_lambdarank", "Oracle-only"),
]

SELECTED_STEM = "teacher_conservative_lambdarank"
SELECTED_LABEL = "Teacher-conservative"


def parse_log(path: Path):
    rows = []
    lines = path.read_text(encoding="utf-8").splitlines()
    best = None
    for i, line in enumerate(lines):
        m = LOG_RE.search(line)
        if m:
            rows.append({k: float(v) for k, v in m.groupdict().items()})
        if line.startswith("Did not meet early stopping. Best iteration is:") and i + 1 < len(lines):
            b = BEST_RE.search(lines[i + 1])
            if b:
                best = {k: float(v) for k, v in b.groupdict().items()}
    return rows, best


def load_metrics(stem: str):
    return json.loads((MODEL_DIR / f"{stem}.metrics.json").read_text(encoding="utf-8"))


def short_name(feature: str) -> str:
    repl = {
        "span_selected_token_ratio": "selected token ratio",
        "span_remaining_budget_ratio": "remaining budget ratio",
        "span_selected_span_ratio": "selected span ratio",
        "span_cost_vs_remaining_budget": "cost vs. budget",
        "span_rank_ratio_mean": "rank ratio mean",
        "span_rank_ratio_min": "rank ratio min",
        "span_stage1_score_mean": "stage1 score mean",
        "span_stage1_score_max": "stage1 score max",
        "span_gap_to_nearest_selected": "gap to selected",
        "span_query_entity_mean": "query entity mean",
        "span_query_entity_max": "query entity max",
        "span_high_info_mean": "high-info mean",
        "span_query_overlap_mean": "query overlap mean",
        "span_query_overlap_max": "query overlap max",
        "span_fragmentation_after": "fragmentation after",
        "span_pre_score": "pre-score",
        "span_token_cost": "token cost",
        "window_len": "window length",
        "must_count": "must-count",
        "candidate_count": "candidate count",
        "span_rank_max": "rank max",
        "span_rank_min": "rank min",
        "span_len": "span length",
    }
    return repl.get(feature, feature.replace("_", " "))


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 10.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.0,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected_rows, selected_best = parse_log(MODEL_DIR / f"train_{SELECTED_STEM}.log")
    metrics = load_metrics(SELECTED_STEM)

    xs = [r["iter"] for r in selected_rows]
    tr5 = [r["tr5"] for r in selected_rows]
    va5 = [r["va5"] for r in selected_rows]

    top_feats = metrics["feature_importance_top"][:12]
    max_gain = max(x["gain"] for x in top_feats)
    feat_names = [short_name(x["feature"]) for x in top_feats][::-1]
    feat_gain = [100.0 * x["gain"] / max_gain for x in top_feats][::-1]

    c_train, c_val, c_best = "#4C78A8", "#E6A23C", "#D3722C"
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.35), constrained_layout=True)

    ax = axes[0]
    ax.plot(xs, tr5, color=c_train, lw=2.2, label="Train NDCG@5")
    ax.plot(xs, va5, color=c_val, lw=2.2, label="Validation NDCG@5")
    if selected_best:
        best_iter = int(selected_best["iter"])
        best_val = selected_best["va5"]
        ax.axvline(best_iter, color="#8C8C8C", lw=1.1, ls=":")
        ax.scatter([best_iter], [best_val], s=58, color=c_best, edgecolor="white", zorder=5, label=f"Best (iter {best_iter})")
        text = (
            f"Best iteration: {best_iter}\n"
            f"Best train NDCG@5: {selected_best['tr5']:.4f}\n"
            f"Best val NDCG@5: {best_val:.4f}\n"
            f"Gap: {selected_best['tr5'] - best_val:.4f}"
        )
        ax.text(0.03, 0.06, text, transform=ax.transAxes, fontsize=8.4, color="#555555",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FBFBFB", edgecolor="#D8D8D8", alpha=0.95))
    ax.set_xlabel("Boosting iteration")
    ax.set_ylabel("NDCG@5")
    ax.set_title(f"{SELECTED_LABEL} learning curve")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, borderpad=0.35, handlelength=1.8)

    ax = axes[1]
    ax.barh(feat_names, feat_gain, color="#7AA6C2", edgecolor="#4C78A8", linewidth=0.7)
    ax.set_xlabel("Normalized gain importance (%)")
    ax.set_title("Top Stage2 ranking features")
    ax.set_xlim(0, 105)

    fig.suptitle("Stage2 Ranker Shows Stable Validation Ranking Quality and Interpretable Signals", y=1.1)
    fig.savefig(OUT_DIR / "stage2_ranker_training_quality.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "stage2_ranker_training_quality.png", dpi=300, bbox_inches="tight")

    rows = []
    for _, stem, label in MODELS:
        metrics_k = load_metrics(stem)
        log_name = f"train_{stem}.log"
        _, best = parse_log(MODEL_DIR / log_name)
        rows.append({
            "Model": label,
            "Best Iter": int(metrics_k["best_iteration"]),
            "Val NDCG@1": f"{best['va1']:.4f}" if best else "",
            "Val NDCG@3": f"{best['va3']:.4f}" if best else "",
            "Val NDCG@5": f"{best['va5']:.4f}" if best else "",
            "Train Rows": int(metrics_k["num_train_rows"]),
            "Val Rows": int(metrics_k["num_val_rows"]),
            "Test Rows": int(metrics_k["num_test_rows"]),
        })
    with (OUT_DIR / "stage2_ranker_model_selection_table.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)

    note = {
        "selected_model": f"{SELECTED_STEM}.txt",
        "selected_label": SELECTED_LABEL,
        "best_iteration": metrics["best_iteration"],
        "best_val_ndcg_at_best_iter": {
            "ndcg@1": selected_best["va1"] if selected_best else None,
            "ndcg@3": selected_best["va3"] if selected_best else None,
            "ndcg@5": selected_best["va5"] if selected_best else None,
        },
        "num_features": metrics["num_features"],
        "top_feature": metrics["feature_importance_top"][0]["feature"],
    }
    (OUT_DIR / "stage2_ranker_training_quality_summary.json").write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote Stage2 ranker figure and tables to {OUT_DIR}")


if __name__ == "__main__":
    plot_main()
