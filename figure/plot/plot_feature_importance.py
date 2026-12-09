"""
Generate combined feature importance figure:
  Left:  Stage 1 Chunk Ranker (gain importance)
  Right: Stage 2 Span Ranker (permutation importance, inference-time features only)
Output: feature_importance.pdf + feature_importance.png
"""
import json, random
import lightgbm as lgb
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from pathlib import Path

OUT_DIR      = (Path(__file__).resolve().parents[2] / 'figures_tables/feature_importance')
STAGE1_MODEL = str(Path(__file__).resolve().parents[2] / 'models/stage1/main_exp/stage1_ranker_coarse_gain.txt')
STAGE2_MODEL = str(Path(__file__).resolve().parents[2] / 'models/stage2/ablation/full_features/full_features.txt')
SCHEMA_FILE  = str(Path(__file__).resolve().parents[2] / 'models/stage2/ablation/full_features/full_features.feature_schema.json')
DATA_FILE    = str(Path(__file__).resolve().parents[2] / 'data/stage2/stage2_candidates_train.jsonl')
ORACLE_FEATS = {"must_count", "candidate_count", "safe_drop_count"}
SAMPLE_SIZE  = 20000
SEED         = 42

plt.rcParams.update({
    "font.family":    "serif",
    "font.serif":     ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":      9,
    "axes.linewidth": 0.8,
})

# ── Stage 1 feature rename ────────────────────────────────────────────────────
STAGE1_RENAME = {
    "feat_query_overlap":              "Query overlap",
    "feat_query_entity_overlap_ratio": "Entity overlap",
    "feat_semantic_query_cosine":      "Semantic cosine",
    "feat_risk_density":               "Risk density",
    "feat_high_info_ratio":            "High-info ratio",
    "feat_cross_block_dup_ratio":      "Dup ratio",
    "stage1_rank":                     "Stage-1 rank",
    "stage1_rank_ratio":               "Stage-1 rank ratio",
    "token_cost":                      "Token cost",
    "order_idx":                       "Position index",
}

# ── Stage 2 inference-time feature groups ────────────────────────────────────
# Group → (display name, group label)
STAGE2_GROUPS = {
    # Reasoning group
    "span_reasoning_gap_fill":         ("Reasoning gap fill",      "Reasoning"),
    "span_signature_novelty":          ("Signature novelty",       "Reasoning"),
    "span_cross_doc_novelty":          ("Cross-doc novelty",       "Reasoning"),
    "span_overlap_with_selected":      ("Overlap w/ selected",     "Reasoning"),
    # Entity group
    "span_entity_connectivity":        ("Entity connectivity",     "Entity"),
    "span_query_entity_max":           ("Entity overlap (max)",    "Entity"),
    "span_query_entity_mean":          ("Entity overlap (mean)",   "Entity"),
    "span_query_overlap_max":          ("Query overlap (max)",     "Entity"),
    "span_query_overlap_mean":         ("Query overlap (mean)",    "Entity"),
    "span_query_sem_max":              ("Semantic cosine (max)",   "Entity"),
    # Budget group
    "span_remaining_budget_ratio":     ("Remaining budget",        "Budget"),
    "span_selected_token_ratio":       ("Selected token ratio",    "Budget"),
    "span_cost_vs_remaining_budget":   ("Cost / budget",           "Budget"),
    "span_fits_budget":                ("Fits budget",             "Budget"),
    "span_token_cost":                 ("Token cost",              "Budget"),
    "span_token_ratio":                ("Token ratio",             "Budget"),
    # Selection group
    "span_selected_span_ratio":        ("Selected span ratio",     "Selection"),
    "span_fragmentation_after":        ("Fragmentation",           "Selection"),
    "span_gap_to_nearest_selected":    ("Gap to nearest",          "Selection"),
    "span_continuity_bonus":           ("Continuity bonus",        "Selection"),
    "span_cross_doc_pair":             ("Cross-doc pair flag",     "Selection"),
    "span_doc_coverage":               ("Doc coverage",            "Selection"),
    "span_pre_score":                  ("Pre-score",               "Selection"),
    "span_stage1_score_max":           ("Stage-1 score (max)",     "Selection"),
    "span_stage1_score_mean":          ("Stage-1 score (mean)",    "Selection"),
    "span_rank_ratio_mean":            ("Rank ratio (mean)",       "Selection"),
    "span_rank_ratio_min":             ("Rank ratio (min)",        "Selection"),
}

GROUP_COLORS = {
    "Reasoning": "#E15759",
    "Entity":    "#4C78A8",
    "Budget":    "#F28E2B",
    "Selection": "#59A14F",
}

STAGE2_FEATURE_NAMES = [
    "window_len","span_len","span_token_cost","span_token_ratio",
    "span_rank_min","span_rank_max","span_rank_ratio_min","span_rank_ratio_mean",
    "span_stage1_score_mean","span_stage1_score_max",
    "span_query_overlap_mean","span_query_overlap_max",
    "span_query_sem_mean","span_query_sem_max",
    "span_query_entity_mean","span_query_entity_max",
    "span_risk_density_mean","span_high_info_mean",
    "span_continuity_bonus","span_pre_score",
    "must_count","candidate_count","safe_drop_count",
    "span_remaining_budget_ratio","span_cost_vs_remaining_budget",
    "span_selected_token_ratio","span_selected_span_ratio",
    "span_overlap_with_selected","span_signature_novelty",
    "span_gap_to_nearest_selected","span_fragmentation_after",
    "span_fits_budget","span_entity_connectivity",
    "span_cross_doc_pair","span_doc_coverage",
    "span_order_span","span_cross_doc_novelty","span_reasoning_gap_fill",
]

# ── Stage 1: gain importance ──────────────────────────────────────────────────
def stage1_importance(top_n=12):
    bst = lgb.Booster(model_file=STAGE1_MODEL)
    imp  = bst.feature_importance(importance_type="gain")
    names = bst.feature_name()
    pairs = sorted(zip(imp, names), reverse=True)[:top_n]
    vals  = np.array([v for v, _ in pairs], dtype=float)
    vals  = vals / vals.sum() * 100
    labels = [STAGE1_RENAME.get(n, n.replace("feat_","").replace("_"," "))
              for _, n in pairs]
    return vals, labels

# ── Stage 2: permutation importance (inference-time) ─────────────────────────
def stage2_perm_importance(top_n=12):
    bst = lgb.Booster(model_file=STAGE2_MODEL)
    schema = json.loads(Path(SCHEMA_FILE).read_text(encoding="utf-8"))
    feat_names = schema["feature_names"]

    print("Loading Stage 2 training data...")
    lines = Path(DATA_FILE).read_text(encoding="utf-8").strip().split("\n")
    random.seed(SEED)
    recs = [json.loads(l) for l in random.sample(lines, min(SAMPLE_SIZE, len(lines)))]
    print(f"  Sampled {len(recs)} records")

    X = np.zeros((len(recs), len(feat_names)), dtype=np.float32)
    y = np.array([float(r.get("target_marginal_gain", 0.0) or 0.0) for r in recs], dtype=np.float32)
    for i, rec in enumerate(recs):
        for j, fn in enumerate(feat_names):
            X[i, j] = 0.0 if fn in ORACLE_FEATS else float(rec.get(fn, 0.0) or 0.0)

    base = bst.predict(X, num_iteration=bst.best_iteration)
    base_mse = float(np.mean((base - y) ** 2))

    inf_feats = [fn for fn in feat_names if fn not in ORACLE_FEATS]
    deltas = {}
    for fn in inf_feats:
        idx = feat_names.index(fn)
        Xp  = X.copy()
        Xp[:, idx] = np.random.default_rng(SEED).permutation(Xp[:, idx])
        preds = bst.predict(Xp, num_iteration=bst.best_iteration)
        deltas[fn] = max(0.0, float(np.mean((preds - y) ** 2)) - base_mse)

    # Only keep features in STAGE2_GROUPS
    deltas = {k: v for k, v in deltas.items() if k in STAGE2_GROUPS}
    sorted_feats = sorted(deltas.items(), key=lambda x: x[1], reverse=True)[:top_n]
    total = sum(v for _, v in sorted_feats)
    vals   = np.array([v / total * 100 if total > 0 else 0.0 for _, v in sorted_feats])
    labels = [STAGE2_GROUPS[fn][0] for fn, _ in sorted_feats]
    groups = [STAGE2_GROUPS[fn][1] for fn, _ in sorted_feats]
    return vals, labels, groups

# ── Plot ──────────────────────────────────────────────────────────────────────
s1_vals, s1_labels                = stage1_importance(top_n=12)
s2_vals, s2_labels, s2_groups     = stage2_perm_importance(top_n=12)

fig = plt.figure(figsize=(13, 5.8))
fig.subplots_adjust(left=0.08, right=0.97, top=0.87, bottom=0.13, wspace=0.50)
gs = gridspec.GridSpec(1, 2, figure=fig)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])

# Left: Stage 1
y1   = np.arange(len(s1_vals))
bars1 = ax1.barh(y1, s1_vals[::-1], color="#4C78A8", alpha=0.85,
                 edgecolor="white", linewidth=0.4)
ax1.set_yticks(y1);  ax1.set_yticklabels(s1_labels[::-1], fontsize=8.5)
ax1.set_xlabel("Relative importance (%)", fontsize=9)
ax1.set_title("Stage 1 — Chunk Ranker\n(Gain importance)", fontsize=10,
              fontweight="bold", pad=6)
ax1.spines["top"].set_visible(False);  ax1.spines["right"].set_visible(False)
ax1.grid(axis="x", color="#DDDDDD", lw=0.5, zorder=0);  ax1.set_axisbelow(True)
for bar, v in zip(bars1, s1_vals[::-1]):
    ax1.text(v + 0.3, bar.get_y() + bar.get_height()/2,
             f"{v:.1f}%", va="center", fontsize=7.5, color="#333333")
ax1.set_xlim(0, s1_vals.max() * 1.18)

# Right: Stage 2 with group colors
y2 = np.arange(len(s2_vals))
colors2 = [GROUP_COLORS[g] for g in s2_groups[::-1]]
bars2 = ax2.barh(y2, s2_vals[::-1], color=colors2, alpha=0.85,
                 edgecolor="white", linewidth=0.4)
ax2.set_yticks(y2);  ax2.set_yticklabels(s2_labels[::-1], fontsize=8.5)
ax2.set_xlabel("Relative importance — permutation MSE increase (%)", fontsize=9)
ax2.set_title(
    "Stage 2 — Span Ranker\n"
    "Permutation importance (inference-time features only;\n"
    "oracle features removed)",
    fontsize=9.5, fontweight="bold", pad=6)
ax2.spines["top"].set_visible(False);  ax2.spines["right"].set_visible(False)
ax2.grid(axis="x", color="#DDDDDD", lw=0.5, zorder=0);  ax2.set_axisbelow(True)
for bar, v in zip(bars2, s2_vals[::-1]):
    ax2.text(v + 0.3, bar.get_y() + bar.get_height()/2,
             f"{v:.1f}%", va="center", fontsize=7.5, color="#333333")
ax2.set_xlim(0, s2_vals.max() * 1.20)

# Group legend for Stage 2
legend_handles = [mpatches.Patch(facecolor=c, alpha=0.85, label=g)
                  for g, c in GROUP_COLORS.items()]
ax2.legend(handles=legend_handles, fontsize=8, loc="lower right",
           frameon=True, framealpha=0.9, edgecolor="#CCCCCC")

fig.suptitle("Feature Importance of AtFree Learned Rankers",
             fontsize=11, fontweight="bold", y=0.97)

for fmt in ("pdf", "png"):
    out = OUT_DIR / f"feature_importance.{fmt}"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out}")
