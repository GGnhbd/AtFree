"""
plot_pareto.py
Pareto 图：E2E Speedup (x) vs Token F1 relative to full prompt (y)
每个方法一个点，三个模型分三个子图，AtFree 标注为星形并高亮
顶会风格：Times New Roman，紧凑布局，PDF+PNG 双输出
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT     = (Path(__file__).resolve().parents[2] / 'outputs/baseline_compare')
OUT_DIR  = (Path(__file__).resolve().parents[2] / 'figures_tables/pareto')
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("Qwen3-8B",                 "Qwen3-8B"),
    ("Llama-3.1-8B-Instruct",    "Llama-3.1-8B"),
    ("Mistral-7B-Instruct-v0.3", "Mistral-7B"),
]

DATASETS = [
    "hotpotqa", "2wikimqa", "musique", "multifieldqa_en",
    "qasper", "narrativeqa", "triviaqa", "qmsum", "samsum", "multi_news",
]

METHODS = [
    ("bge",          "BGE",           "#4C78A8", "o",  8),
    ("llmlingua2",   "LLMLingua-2",   "#F28E2B", "s",  8),
    ("longllmlingua","LongLLMLingua", "#E15759", "^",  8),
    ("snapkv",       "SnapKV",        "#76B7B2", "D",  8),
    ("streamingllm", "StreamingLLM",  "#59A14F", "P",  8),
    ("atfree",       "AtFree (Ours)", "#B07AA1", "*", 14),
]

ATFREE_COLOR  = "#B07AA1"
ATFREE_EDGE   = "#6A3D7A"
GRID_COLOR    = "#DDDDDD"
FULL_F1_LINE  = "#999999"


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


def e2e(m):
    return float(m.get("avg_end_to_end_latency_s") or m.get("avg_latency_s") or 0)

def f1(m):
    return float(m.get("token_f1") or 0)


plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":         9.5,
    "axes.linewidth":    0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
})

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.18, wspace=0.32)

for ax_idx, (model_id, model_label) in enumerate(MODELS):
    ax = axes[ax_idx]

    # collect per-dataset points: avg over datasets
    method_points = {}   # method -> list of (e2e_spd, f1_ratio)

    for ds in DATASETS:
        full = load_method(model_id, ds, "full_prompt")
        if full is None:
            continue
        ref_e = e2e(full)
        ref_f = f1(full)
        if ref_e <= 0 or ref_f <= 0:
            continue

        for method_key, *_ in METHODS:
            m = load_method(model_id, ds, method_key)
            if m is None:
                continue
            me = e2e(m)
            mf = f1(m)
            if me <= 0:
                continue
            spd = ref_e / me
            f1r = mf / ref_f * 100   # % of full-prompt f1
            method_points.setdefault(method_key, []).append((spd, f1r))

    # plot each method as a single point (mean over datasets)
    for method_key, label, color, marker, msize in METHODS:
        pts = method_points.get(method_key, [])
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mx, my = np.mean(xs), np.mean(ys)

        is_atfree = method_key == "atfree"
        zorder    = 5 if is_atfree else 3
        edgecolor = ATFREE_EDGE if is_atfree else "white"
        lw        = 1.2 if is_atfree else 0.5

        xerr = np.std(xs) if len(xs) > 1 else 0
        yerr = np.std(ys) if len(ys) > 1 else 0

        ax.errorbar(mx, my,
                    xerr=xerr, yerr=yerr,
                    fmt="none",
                    ecolor=color,
                    elinewidth=0.8 if is_atfree else 0.5,
                    capsize=2.5,
                    alpha=0.6,
                    zorder=zorder - 1)

        ax.scatter(mx, my,
                   s       = msize ** 2,
                   c       = color,
                   marker  = marker,
                   edgecolors = edgecolor,
                   linewidths = lw,
                   zorder  = zorder,
                   alpha   = 0.92)

        # label offset logic
        if is_atfree:
            ax.annotate("AtFree\n(Ours)",
                        xy=(mx, my),
                        xytext=(7, 4),
                        textcoords="offset points",
                        fontsize=8.5,
                        fontweight="bold",
                        color=ATFREE_EDGE,
                        zorder=6)
        else:
            offsets = {
                "bge":          (-28, 5),
                "llmlingua2":   (5,  -12),
                "longllmlingua":(-36, -12),
                "snapkv":       (5,   5),
                "streamingllm": (5,   5),
            }
            dx, dy = offsets.get(method_key, (5, 5))
            ax.annotate(label,
                        xy=(mx, my),
                        xytext=(dx, dy),
                        textcoords="offset points",
                        fontsize=7.5,
                        color="#444444",
                        zorder=4)

        # scatter individual dataset points as faint background dots
        ax.scatter(xs, ys,
                   s=12, c=color, alpha=0.18, zorder=2, linewidths=0)

    # reference lines
    ax.axhline(100, color=FULL_F1_LINE, lw=0.9, ls="--", zorder=1, label="Full Prompt F1")
    ax.axhline(95,  color=FULL_F1_LINE, lw=0.6, ls=":",  zorder=1, alpha=0.7, label="95% threshold")
    ax.axvline(1.0, color=FULL_F1_LINE, lw=0.9, ls="--", zorder=1)

    # shaded "better" quadrant
    xlim_max = 3.0
    ax.fill_betweenx([95, 109], 1.0, xlim_max,
                     color="#E8F5E9", alpha=0.35, zorder=0)

    ax.set_xlim(0.3, xlim_max)
    ax.set_ylim(82, 108)
    ax.set_xlabel("E2E Latency Speedup vs. Full Prompt", fontsize=9)
    if ax_idx == 0:
        ax.set_ylabel("Token F1 (% of Full Prompt)", fontsize=9)
    ax.set_title(model_label, fontsize=10, fontweight="bold", pad=5)
    ax.grid(True, color=GRID_COLOR, lw=0.5, zorder=0)
    ax.tick_params(labelsize=8.5)

    # annotate shaded region
    ax.text(xlim_max - 0.05, 95.5, "Quality ≥ 95%\n& Faster",
            ha="right", va="bottom", fontsize=7, color="#2E7D32", style="italic")

# shared legend at bottom
legend_handles = [
    plt.scatter([], [], s=mk**2, c=col, marker=sym, edgecolors="white", lw=0.5, label=lbl)
    for _, lbl, col, sym, mk in METHODS
]
legend_handles += [
    mpatches.Patch(facecolor="#E8F5E9", edgecolor="none", label="High efficiency & quality region"),
    plt.Line2D([0], [0], color=FULL_F1_LINE, ls="--", lw=0.9, label="Full Prompt baseline"),
    plt.Line2D([0], [0], color=FULL_F1_LINE, ls=":",  lw=0.6, label="95% F1 threshold"),
]
fig.legend(handles=legend_handles,
           loc="lower center",
           ncol=5,
           fontsize=8,
           frameon=True,
           framealpha=0.9,
           edgecolor="#CCCCCC",
           bbox_to_anchor=(0.5, -0.01))

fig.suptitle("Efficiency–Quality Pareto Comparison on LongBench",
             fontsize=11, fontweight="bold", y=0.97)

for fmt in ("pdf", "png"):
    fig.savefig(OUT_DIR / f"pareto_{fmt}.{fmt}",
                dpi=300, bbox_inches="tight",
                facecolor="white")

print(f"Saved to {OUT_DIR}")
