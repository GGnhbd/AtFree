"""
plot_feature_importance_inference.py
Permutation importance on Stage 2 training data with oracle signals zeroed,
simulating inference-time conditions.
"""
import json
import random
import numpy as np
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

STAGE2_MODEL = str(Path(__file__).resolve().parents[2] / 'models/stage2/ablation/full_features/full_features.txt')
SCHEMA_FILE  = str(Path(__file__).resolve().parents[2] / 'models/stage2/ablation/full_features/full_features.feature_schema.json')
DATA_FILE    = str(Path(__file__).resolve().parents[2] / 'data/stage2/stage2_candidates_train.jsonl')
OUT_DIR      = (Path(__file__).resolve().parents[2] / 'figures_tables/feature_importance')
OUT_DIR.mkdir(parents=True, exist_ok=True)

ORACLE_FEATURES = {"must_count", "candidate_count", "safe_drop_count"}
SAMPLE_SIZE     = 20000
RANDOM_SEED     = 42

RENAME = {
    "window_len":                    "Window length",
    "span_len":                      "Span length",
    "span_token_cost":               "Token cost",
    "span_token_ratio":              "Token ratio",
    "span_rank_ratio_min":           "Rank ratio (min)",
    "span_rank_ratio_mean":          "Rank ratio (mean)",
    "span_stage1_score_mean":        "Stage-1 score (mean)",
    "span_stage1_score_max":         "Stage-1 score (max)",
    "span_query_overlap_mean":       "Query overlap (mean)",
    "span_query_overlap_max":        "Query overlap (max)",
    "span_query_sem_max":            "Semantic cosine (max)",
    "span_query_entity_max":         "Entity overlap (max)",
    "span_pre_score":                "Pre-score",
    "span_continuity_bonus":         "Continuity bonus",
    "span_remaining_budget_ratio":   "Remaining budget",
    "span_cost_vs_remaining_budget": "Cost / budget",
    "span_selected_token_ratio":     "Selected token ratio",
    "span_selected_span_ratio":      "Selected span ratio",
    "span_overlap_with_selected":    "Overlap w/ selected",
    "span_signature_novelty":        "Signature novelty",
    "span_gap_to_nearest_selected":  "Gap to nearest",
    "span_fragmentation_after":      "Fragmentation",
    "span_fits_budget":              "Fits budget",
    "span_entity_connectivity":      "Entity connectivity",
    "span_cross_doc_novelty":        "Cross-doc novelty",
    "span_reasoning_gap_fill":       "Reasoning gap fill",
    "span_cross_doc_pair":           "Cross-doc pair flag",
    "span_doc_coverage":             "Doc coverage",
    "span_order_span":               "Order span",
    "span_risk_density_mean":        "Risk density",
    "span_high_info_mean":           "High-info ratio",
}

plt.rcParams.update({
    "font.family":    "serif",
    "font.serif":     ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":      9,
    "axes.linewidth": 0.8,
})

schema       = json.loads(Path(SCHEMA_FILE).read_text(encoding="utf-8"))
feature_names = schema["feature_names"]
bst = lgb.Booster(model_file=STAGE2_MODEL)

print(f"Loading {DATA_FILE} ...")
all_lines = Path(DATA_FILE).read_text(encoding="utf-8").strip().split("\n")
random.seed(RANDOM_SEED)
sampled = random.sample(all_lines, min(SAMPLE_SIZE, len(all_lines)))
records = [json.loads(l) for l in sampled]
print(f"Sampled {len(records)} records")

X = np.zeros((len(records), len(feature_names)), dtype=np.float32)
y = np.array([float(r.get("target_marginal_gain", 0.0) or 0.0) for r in records], dtype=np.float32)

for i, rec in enumerate(records):
    for j, fn in enumerate(feature_names):
        if fn in ORACLE_FEATURES or fn == "candidate_type":
            X[i, j] = 0.0
        else:
            X[i, j] = float(rec.get(fn, 0.0) or 0.0)

base_preds   = bst.predict(X, num_iteration=bst.best_iteration)
baseline_mse = float(np.mean((base_preds - y) ** 2))
print(f"Baseline MSE: {baseline_mse:.6f}")

inference_features = [fn for fn in feature_names
                      if fn not in ORACLE_FEATURES and fn != "candidate_type"]

perm_importances = {}
for fn in inference_features:
    col_idx = feature_names.index(fn)
    X_perm  = X.copy()
    rng     = np.random.default_rng(RANDOM_SEED)
    X_perm[:, col_idx] = rng.permutation(X_perm[:, col_idx])
    perm_preds = bst.predict(X_perm, num_iteration=bst.best_iteration)
    delta = max(0.0, float(np.mean((perm_preds - y) ** 2)) - baseline_mse)
    perm_importances[fn] = delta
    print(f"  {fn:42s}  delta={delta:.6f}")

sorted_feats = sorted(perm_importances.items(), key=lambda x: x[1], reverse=True)
top_n   = 15
top     = sorted_feats[:top_n]
labels  = [RENAME.get(f, f.replace("span_", "").replace("_", " ")) for f, _ in top]
vals    = np.array([v for _, v in top], dtype=float)
total   = vals.sum()
if total > 0:
    vals = vals / total * 100

fig, ax = plt.subplots(figsize=(7, 5.5))
fig.subplots_adjust(left=0.34, right=0.93, top=0.88, bottom=0.12)
color = "#B07AA1"
y_pos = np.arange(len(vals))
bars  = ax.barh(y_pos, vals[::-1], color=color, alpha=0.85,
                edgecolor="white", linewidth=0.4)
ax.set_yticks(y_pos)
ax.set_yticklabels(labels[::-1], fontsize=8.5)
ax.set_xlabel("Relative importance — permutation MSE increase (%)", fontsize=9)
ax.set_title("Stage 2 — Span Ranker (Inference-time)\nOracle signals zeroed",
             fontsize=10, fontweight="bold", pad=6)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", color="#DDDDDD", lw=0.5, zorder=0)
ax.set_axisbelow(True)
for bar, v in zip(bars, vals[::-1]):
    ax.text(v + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%", va="center", fontsize=7.5, color="#333333")
ax.set_xlim(0, vals.max() * 1.18)
fig.suptitle("Feature Importance at Inference Time (Permutation, Stage 2)",
             fontsize=11, fontweight="bold", y=0.97)

for fmt in ("pdf", "png"):
    out = OUT_DIR / f"feature_importance_inference.{fmt}"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Saved: {out}")
