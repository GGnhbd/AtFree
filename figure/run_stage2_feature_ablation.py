#!/usr/bin/env python3
"""Run Stage2 feature ablations on the current local-span candidate schema.

Training-only lightweight pipeline:
1. Generate ablated feature-schema files from the current Stage2 schema.
2. Retrain Stage2 rankers for each ablation variant.
3. Save models, metrics, schemas, and training predictions under models/stage2/ablation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
BASE_SCHEMA = ROOT / "data" / "stage2" / "stage2_candidates.feature_schema.json"
DEFAULT_TRAIN_JSONL = ROOT / "data" / "stage2" / "stage2_candidates_train.jsonl"
DEFAULT_VAL_JSONL = ROOT / "data" / "stage2" / "stage2_candidates_val.jsonl"
DEFAULT_TEST_JSONL = ROOT / "data" / "stage2" / "stage2_candidates_test.jsonl"
ABL_MODEL_DIR = ROOT / "models" / "stage2" / "ablation"
ABL_LOG_DIR = ABL_MODEL_DIR / "_run_logs"

VARIANTS: Dict[str, Dict] = {
    "full_features": {
        "label": "Full Stage2 feature set",
        "drop": [],
    },
    "wo_budget_awareness": {
        "label": "w/o budget-awareness features",
        "drop": [
            "window_len",
            "span_len",
            "span_token_cost",
            "span_token_ratio",
            "span_remaining_budget_ratio",
            "span_cost_vs_remaining_budget",
            "span_selected_token_ratio",
            "span_selected_span_ratio",
            "span_fits_budget",
        ],
    },
    "wo_stage1_prior": {
        "label": "w/o Stage-1 prior features",
        "drop": [
            "span_rank_min",
            "span_rank_max",
            "span_rank_ratio_min",
            "span_rank_ratio_mean",
            "span_stage1_score_mean",
            "span_stage1_score_max",
            "span_pre_score",
            "must_count",
            "candidate_count",
            "safe_drop_count",
        ],
    },
    "wo_query_relevance": {
        "label": "w/o query relevance features",
        "drop": [
            "span_query_overlap_mean",
            "span_query_overlap_max",
            "span_query_sem_mean",
            "span_query_sem_max",
            "span_query_entity_mean",
            "span_query_entity_max",
            "span_risk_density_mean",
            "span_high_info_mean",
        ],
    },
    "wo_structure_reasoning": {
        "label": "w/o structure and reasoning features",
        "drop": [
            "span_continuity_bonus",
            "span_overlap_with_selected",
            "span_signature_novelty",
            "span_gap_to_nearest_selected",
            "span_fragmentation_after",
            "span_entity_connectivity",
            "span_cross_doc_pair",
            "span_doc_coverage",
            "span_order_span",
            "span_cross_doc_novelty",
            "span_reasoning_gap_fill",
        ],
    },
    "budget_only": {
        "label": "budget-only lower bound",
        "drop": [
            "span_rank_min",
            "span_rank_max",
            "span_rank_ratio_min",
            "span_rank_ratio_mean",
            "span_stage1_score_mean",
            "span_stage1_score_max",
            "span_pre_score",
            "must_count",
            "candidate_count",
            "safe_drop_count",
            "span_query_overlap_mean",
            "span_query_overlap_max",
            "span_query_sem_mean",
            "span_query_sem_max",
            "span_query_entity_mean",
            "span_query_entity_max",
            "span_risk_density_mean",
            "span_high_info_mean",
            "span_continuity_bonus",
            "span_overlap_with_selected",
            "span_signature_novelty",
            "span_gap_to_nearest_selected",
            "span_fragmentation_after",
            "span_entity_connectivity",
            "span_cross_doc_pair",
            "span_doc_coverage",
            "span_order_span",
            "span_cross_doc_novelty",
            "span_reasoning_gap_fill",
        ],
    },
    "relevance_only": {
        "label": "relevance-only lower bound",
        "drop": [
            "window_len",
            "span_len",
            "span_token_cost",
            "span_token_ratio",
            "span_rank_min",
            "span_rank_max",
            "span_rank_ratio_min",
            "span_rank_ratio_mean",
            "span_stage1_score_mean",
            "span_stage1_score_max",
            "span_pre_score",
            "must_count",
            "candidate_count",
            "safe_drop_count",
            "span_remaining_budget_ratio",
            "span_cost_vs_remaining_budget",
            "span_selected_token_ratio",
            "span_selected_span_ratio",
            "span_overlap_with_selected",
            "span_gap_to_nearest_selected",
            "span_fragmentation_after",
            "span_fits_budget",
            "span_continuity_bonus",
            "span_signature_novelty",
            "span_entity_connectivity",
            "span_cross_doc_pair",
            "span_doc_coverage",
            "span_order_span",
            "span_cross_doc_novelty",
            "span_reasoning_gap_fill",
        ],
    },
    "static_evidence": {
        "label": "static evidence features",
        "drop": [
            "span_selected_token_ratio",
            "span_selected_span_ratio",
            "span_overlap_with_selected",
            "span_signature_novelty",
            "span_gap_to_nearest_selected",
            "span_fragmentation_after",
            "span_entity_connectivity",
            "span_cross_doc_pair",
            "span_doc_coverage",
            "span_order_span",
            "span_cross_doc_novelty",
            "span_reasoning_gap_fill",
        ],
    },
}


def _load_schema() -> dict:
    return json.loads(BASE_SCHEMA.read_text(encoding="utf-8"))


def _verify_variants() -> None:
    if not BASE_SCHEMA.exists():
        return
    all_features = set(_load_schema().get("feature_names", []))
    for name, cfg in VARIANTS.items():
        unknown = set(cfg.get("drop", [])) - all_features
        if unknown:
            raise ValueError(f"VARIANTS[{name!r}] drops unknown features: {sorted(unknown)}")


_verify_variants()


def run(cmd: List[str], cwd: Path, log_path: Path) -> None:
    print("[RUN]", " ".join(cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}. See log: {log_path}")


def write_schema(base: dict, variant_name: str, drop: List[str]) -> Path:
    variant_dir = ABL_MODEL_DIR / variant_name
    variant_dir.mkdir(parents=True, exist_ok=True)
    drop_set = set(drop)
    keep_names = [x for x in base["feature_names"] if x not in drop_set]
    out = dict(base)
    out["feature_names"] = keep_names
    out["ablated_variant"] = variant_name
    out["dropped_feature_names"] = drop
    path = variant_dir / f"{variant_name}.feature_schema.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def train_variant(
    variant_name: str,
    cfg: dict,
    train_jsonl: Path,
    val_jsonl: Path,
    test_jsonl: Path,
    num_threads: int,
    overwrite: bool,
    use_teacher_labels: bool,
    init_model: str,
) -> tuple[Path, Path]:
    schema_path = write_schema(_load_schema(), variant_name, cfg.get("drop", []))

    variant_dir = ABL_MODEL_DIR / variant_name
    model_prefix = variant_dir / variant_name
    model_txt = model_prefix.with_suffix(".txt")
    metrics_json = model_prefix.with_suffix(".metrics.json")
    if model_txt.exists() and metrics_json.exists() and not overwrite:
        return model_txt, schema_path

    cmd = [
        sys.executable,
        str(ROOT / "data" / "train" / "train_stage2_local_span_policy.py"),
        "--train_jsonl", str(train_jsonl),
        "--val_jsonl", str(val_jsonl),
        "--test_jsonl", str(test_jsonl),
        "--feature_schema_json", str(schema_path),
        "--output_prefix", str(model_prefix),
        "--target_field", "target_marginal_gain",
        "--objective", "lambdarank",
        "--label_mode", "teacher_regularized" if use_teacher_labels else "oracle_margin",
        "--num_boost_round", "1500",
        "--early_stopping_rounds", "150",
        "--lr", "0.025",
        "--num_leaves", "63",
        "--min_data_in_leaf", "100",
        "--feature_fraction", "0.9",
        "--bagging_fraction", "0.9",
        "--lambda_l2", "2.0",
        "--seed", "20260515",
        "--log_every", "50",
        "--num_threads", str(num_threads),
    ]
    if use_teacher_labels:
        cmd.append("--use_teacher_labels")
    if init_model:
        cmd.extend(["--init_model", init_model])
    run(cmd, ROOT, ABL_LOG_DIR / f"{variant_name}.train.log")
    return model_txt, schema_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Run training-only Stage2 feature ablations on current schema")
    ap.add_argument("--train_jsonl", default=str(DEFAULT_TRAIN_JSONL))
    ap.add_argument("--val_jsonl", default=str(DEFAULT_VAL_JSONL))
    ap.add_argument("--test_jsonl", default=str(DEFAULT_TEST_JSONL))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS.keys()))
    ap.add_argument("--num_threads", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--use_teacher_labels", action="store_true")
    ap.add_argument("--init_model", default="")
    args = ap.parse_args()

    ABL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    train_jsonl = Path(args.train_jsonl)
    val_jsonl = Path(args.val_jsonl)
    test_jsonl = Path(args.test_jsonl)
    status = {}
    for variant in args.variants:
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        cfg = VARIANTS[variant]
        try:
            model_txt, schema_path = train_variant(
                variant,
                cfg,
                train_jsonl,
                val_jsonl,
                test_jsonl,
                args.num_threads,
                args.overwrite,
                args.use_teacher_labels,
                args.init_model,
            )
            status[variant] = {
                "ok": True,
                "label": cfg.get("label", variant),
                "dropped_feature_names": cfg.get("drop", []),
                "variant_dir": str((ABL_MODEL_DIR / variant).resolve()),
                "model_txt": str(model_txt),
                "schema_json": str(schema_path),
                "metrics_json": str(model_txt.with_suffix(".metrics.json")),
                "train_predictions_jsonl": str(model_txt.with_suffix(".train_predictions.jsonl")),
                "val_predictions_jsonl": str(model_txt.with_suffix(".val_predictions.jsonl")),
                "test_predictions_jsonl": str(model_txt.with_suffix(".test_predictions.jsonl")),
                "train_log": str(ABL_LOG_DIR / f"{variant}.train.log"),
            }
        except Exception as e:
            status[variant] = {
                "ok": False,
                "label": cfg.get("label", variant),
                "dropped_feature_names": cfg.get("drop", []),
                "error": repr(e),
                "traceback": traceback.format_exc(),
                "train_log": str(ABL_LOG_DIR / f"{variant}.train.log"),
            }
            print(f"[ERROR] variant={variant} error={e}", flush=True)
    (ABL_MODEL_DIR / "ablation_run_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
