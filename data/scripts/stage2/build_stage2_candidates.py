#!/usr/bin/env python3
"""Build Stage2 local span candidates from Stage1 top-ratio grouped JSONL.

This is the canonical Stage2 data-construction entrypoint for the current
Stage1 top-ratio pipeline. It reuses selection.span_policy_core_atfree_optimized for candidate
pooling, features, and oracle-style training labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selection.span_policy_core_atfree_optimized import SpanPolicyConfig, build_oracle_training_rows  # noqa: E402

JsonObj = Dict[str, Any]

DEFAULT_STAGE1_DIR = ROOT / "data" / "stage1"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "stage2" / "stage2_v2_top100_candidates"

FEATURE_NAMES = [
    # legacy 32-dim span policy features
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
    "span_query_overlap_mean",
    "span_query_overlap_max",
    "span_query_sem_mean",
    "span_query_sem_max",
    "span_query_entity_mean",
    "span_query_entity_max",
    "span_risk_density_mean",
    "span_high_info_mean",
    "span_continuity_bonus",
    "span_pre_score",
    "must_count",
    "candidate_count",
    "safe_drop_count",
    "span_remaining_budget_ratio",
    "span_cost_vs_remaining_budget",
    "span_selected_token_ratio",
    "span_selected_span_ratio",
    "span_overlap_with_selected",
    "span_signature_novelty",
    "span_gap_to_nearest_selected",
    "span_fragmentation_after",
    "span_fits_budget",
    # v2 multi-doc / reasoning augmentations
    "span_entity_connectivity",
    "span_cross_doc_pair",
    "span_doc_coverage",
    "span_order_span",
    "span_cross_doc_novelty",
    "span_reasoning_gap_fill",
]


def iter_jsonl(path: str | Path) -> Iterable[JsonObj]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON in {p} line {line_no}: {e}") from e


def write_json(path: str | Path, obj: JsonObj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: str | Path, rows: Iterable[JsonObj]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def build_config(args: argparse.Namespace) -> SpanPolicyConfig:
    if args.policy_config_json:
        return SpanPolicyConfig.from_json(args.policy_config_json)
    return SpanPolicyConfig(
        budget_ratio=args.budget_ratio,
        max_span_tokens=args.max_span_tokens,
        max_order_gap=args.max_order_gap,
        anchor_top_m=args.anchor_top_m,
        shortlist_single=args.shortlist_single,
        shortlist_sliding=args.shortlist_sliding,
        qasper_shortlist_sliding_cap=args.qasper_shortlist_sliding_cap,
        shortlist_anchor=args.shortlist_anchor,
        qasper_shortlist_anchor_cap=args.qasper_shortlist_anchor_cap,
        qasper_shortlist_cross_doc_cap=args.qasper_shortlist_cross_doc_cap,
        shortlist_total=args.shortlist_total,
        qasper_shortlist_total_cap=args.qasper_shortlist_total_cap,
        musique_shortlist_total_cap=args.musique_shortlist_total_cap,
        hard_negatives_per_step=args.hard_negatives_per_step,
        max_steps_per_conversation=args.max_steps_per_conversation,
        max_abs_advantage=args.max_abs_advantage,
        positive_margin_floor=args.positive_margin_floor,
        fallback_min_selected_token_ratio=args.fallback_min_selected_token_ratio,
        fallback_min_avg_margin=args.fallback_min_avg_margin,
        fallback_min_fragments_for_margin=args.fallback_min_fragments_for_margin,
        answer_overlap_weight=args.answer_overlap_weight,
        qasper_non_single_min_query_overlap=args.qasper_non_single_min_query_overlap,
        qasper_non_single_min_entity_overlap=args.qasper_non_single_min_entity_overlap,
        qasper_non_single_min_stage1_score=args.qasper_non_single_min_stage1_score,
        negative_min_query_overlap=args.negative_min_query_overlap,
        negative_min_stage1_score=args.negative_min_stage1_score,
        negative_min_pre_score=args.negative_min_pre_score,
        negative_min_signature_novelty=args.negative_min_signature_novelty,
        negative_max_cross_block_dup_ratio=args.negative_max_cross_block_dup_ratio,
        negative_max_overlap_with_positive=args.negative_max_overlap_with_positive,
        negative_max_pair_dup_jaccard=args.negative_max_pair_dup_jaccard,
    )


def config_to_json(cfg: SpanPolicyConfig) -> JsonObj:
    return {
        "budget_ratio": cfg.budget_ratio,
        "max_span_tokens": cfg.max_span_tokens,
        "max_order_gap": cfg.max_order_gap,
        "anchor_top_m": cfg.anchor_top_m,
        "shortlist": {
            "single": cfg.shortlist_single,
            "sliding": cfg.shortlist_sliding,
            "anchor": cfg.shortlist_anchor,
            "total": cfg.shortlist_total,
        },
        "hard_negatives_per_step": cfg.hard_negatives_per_step,
        "max_steps_per_conversation": cfg.max_steps_per_conversation,
        "max_abs_advantage": cfg.max_abs_advantage,
        "positive_margin_floor": cfg.positive_margin_floor,
        "fallback": {
            "min_selected_token_ratio": cfg.fallback_min_selected_token_ratio,
            "min_avg_margin": cfg.fallback_min_avg_margin,
            "min_fragments_for_margin": cfg.fallback_min_fragments_for_margin,
        },
        "answer_overlap_weight": cfg.answer_overlap_weight,
        "qasper_shortlist_total_cap": cfg.qasper_shortlist_total_cap,
        "qasper_shortlist_sliding_cap": cfg.qasper_shortlist_sliding_cap,
        "qasper_shortlist_anchor_cap": cfg.qasper_shortlist_anchor_cap,
        "qasper_shortlist_cross_doc_cap": cfg.qasper_shortlist_cross_doc_cap,
        "musique_shortlist_total_cap": cfg.musique_shortlist_total_cap,
        "qasper_non_single_min_query_overlap": cfg.qasper_non_single_min_query_overlap,
        "qasper_non_single_min_entity_overlap": cfg.qasper_non_single_min_entity_overlap,
        "qasper_non_single_min_stage1_score": cfg.qasper_non_single_min_stage1_score,
        "negative_min_query_overlap": cfg.negative_min_query_overlap,
        "negative_min_stage1_score": cfg.negative_min_stage1_score,
        "negative_min_pre_score": cfg.negative_min_pre_score,
        "negative_min_signature_novelty": cfg.negative_min_signature_novelty,
        "negative_max_cross_block_dup_ratio": cfg.negative_max_cross_block_dup_ratio,
        "negative_max_overlap_with_positive": cfg.negative_max_overlap_with_positive,
        "negative_max_pair_dup_jaccard": cfg.negative_max_pair_dup_jaccard,
    }


def process_split(
    split_name: str,
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    cfg: SpanPolicyConfig,
    max_rows: int,
    progress_every: int,
) -> JsonObj:
    stats: JsonObj = {
        "split_name": split_name,
        "input_jsonl": str(input_jsonl),
        "output_jsonl": str(output_jsonl),
        "input_rows": 0,
        "rows_with_candidates": 0,
        "candidate_rows": 0,
        "selection_steps": 0,
        "positive_target_keep": 0,
        "negative_target_keep": 0,
        "bad_steps_without_single_positive": 0,
        "avg_candidates_per_step": 0.0,
        "candidate_type_counts": {},
        "window_len_counts": {},
    }
    candidate_type_counter: Counter[str] = Counter()
    window_len_counter: Counter[str] = Counter()
    candidates_per_step_total = 0

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for row_idx, row in enumerate(iter_jsonl(input_jsonl), start=1):
            if max_rows > 0 and row_idx > max_rows:
                break
            stats["input_rows"] += 1
            candidate_rows, steps = build_oracle_training_rows(row, split_name, cfg)
            if candidate_rows:
                stats["rows_with_candidates"] += 1
            by_step: Dict[int, List[JsonObj]] = {}
            for rec in candidate_rows:
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["candidate_rows"] += 1
                if int(rec.get("target_keep", 0)) > 0:
                    stats["positive_target_keep"] += 1
                else:
                    stats["negative_target_keep"] += 1
                candidate_type_counter[str(rec.get("candidate_type", "unknown"))] += 1
                window_len_counter[str(int(float(rec.get("window_len", 0) or 0)))] += 1
                by_step.setdefault(int(rec.get("step_index", 0)), []).append(rec)
            for vals in by_step.values():
                candidates_per_step_total += len(vals)
                if sum(int(x.get("target_keep", 0)) for x in vals) != 1:
                    stats["bad_steps_without_single_positive"] += 1
            stats["selection_steps"] += steps
            if progress_every > 0 and row_idx % progress_every == 0:
                print(
                    f"[{split_name}] rows={row_idx} candidates={stats['candidate_rows']} steps={stats['selection_steps']}",
                    flush=True,
                )
    stats["avg_candidates_per_step"] = candidates_per_step_total / max(1.0, float(stats["selection_steps"]))
    stats["candidate_type_counts"] = dict(candidate_type_counter)
    stats["window_len_counts"] = dict(window_len_counter)
    return stats


def validate_input_path(path: str, split_name: str) -> None:
    if not path:
        raise ValueError(f"Missing --{split_name}_jsonl")
    if not Path(path).exists():
        raise FileNotFoundError(f"{split_name} input not found: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Stage2 local span candidates from Stage1 top-ratio grouped JSONL.")
    ap.add_argument("--train_jsonl", default=str(DEFAULT_STAGE1_DIR / "grouped_stage1_top100_train.jsonl"))
    ap.add_argument("--val_jsonl", default=str(DEFAULT_STAGE1_DIR / "grouped_stage1_top100_val.jsonl"))
    ap.add_argument("--test_jsonl", default=str(DEFAULT_STAGE1_DIR / "grouped_stage1_top100_test.jsonl"))
    ap.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--policy_config_json", default="")
    ap.add_argument("--budget_ratio", type=float, default=1.0, help="Stage2 budget relative to Stage1-retained token pool.")
    ap.add_argument("--max_span_tokens", type=float, default=384.0)
    ap.add_argument("--max_order_gap", type=int, default=2)
    ap.add_argument("--anchor_top_m", type=int, default=8)
    ap.add_argument("--shortlist_single", type=int, default=4)
    ap.add_argument("--shortlist_sliding", type=int, default=4)
    ap.add_argument("--shortlist_anchor", type=int, default=2)
    ap.add_argument("--shortlist_total", type=int, default=9)
    ap.add_argument("--hard_negatives_per_step", type=int, default=5)
    ap.add_argument("--max_steps_per_conversation", type=int, default=64)
    ap.add_argument("--max_abs_advantage", type=float, default=8.0)
    ap.add_argument("--positive_margin_floor", type=float, default=0.05)
    ap.add_argument("--answer_overlap_weight", type=float, default=1.5)
    ap.add_argument("--qasper_shortlist_total_cap", type=int, default=8)
    ap.add_argument("--qasper_shortlist_sliding_cap", type=int, default=3)
    ap.add_argument("--qasper_shortlist_anchor_cap", type=int, default=1)
    ap.add_argument("--qasper_shortlist_cross_doc_cap", type=int, default=1)
    ap.add_argument("--musique_shortlist_total_cap", type=int, default=10)
    ap.add_argument("--qasper_non_single_min_query_overlap", type=float, default=0.20)
    ap.add_argument("--qasper_non_single_min_entity_overlap", type=float, default=0.08)
    ap.add_argument("--qasper_non_single_min_stage1_score", type=float, default=0.18)
    ap.add_argument("--negative_min_query_overlap", type=float, default=0.03)
    ap.add_argument("--negative_min_stage1_score", type=float, default=0.05)
    ap.add_argument("--negative_min_pre_score", type=float, default=0.15)
    ap.add_argument("--negative_min_signature_novelty", type=float, default=0.20)
    ap.add_argument("--negative_max_cross_block_dup_ratio", type=float, default=0.92)
    ap.add_argument("--negative_max_overlap_with_positive", type=float, default=0.80)
    ap.add_argument("--negative_max_pair_dup_jaccard", type=float, default=0.88)
    ap.add_argument("--fallback_min_selected_token_ratio", type=float, default=0.42, help="Online fallback trigger: minimum selected-token ratio. Use 0 or a negative value to effectively disable this condition during sweeps.")
    ap.add_argument("--fallback_min_avg_margin", type=float, default=0.02, help="Online fallback trigger: minimum average top1-top2 margin. Use a very negative value to effectively disable this condition during sweeps.")
    ap.add_argument("--fallback_min_fragments_for_margin", type=int, default=3, help="Online fallback trigger: only check avg margin when selected span count reaches this value. Use a very large value to effectively disable this condition during sweeps.")
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--progress_every", type=int, default=50)
    args = ap.parse_args()

    validate_input_path(args.train_jsonl, "train")
    validate_input_path(args.val_jsonl, "val")
    validate_input_path(args.test_jsonl, "test")

    cfg = build_config(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_inputs: List[Tuple[str, str]] = [
        ("train", args.train_jsonl),
        ("val", args.val_jsonl),
        ("test", args.test_jsonl),
    ]
    all_summaries: Dict[str, JsonObj] = {}
    for split_name, input_path in split_inputs:
        output_path = out_dir / f"stage2_candidates_{split_name}.jsonl"
        summary = process_split(
            split_name=split_name,
            input_jsonl=input_path,
            output_jsonl=output_path,
            cfg=cfg,
            max_rows=args.max_rows,
            progress_every=args.progress_every,
        )
        write_json(out_dir / f"stage2_candidates_{split_name}.summary.json", summary)
        all_summaries[split_name] = summary

    schema = {
        "schema_name": "atfree_stage2_local_span_candidates_v2",
        "feature_names": FEATURE_NAMES,
        "target_field": "target_marginal_gain",
        "binary_target_field": "target_keep",
        "group_fields": ["conversation_id", "step_index"],
        "candidate_id_field": "span_id",
        "source": "Stage1 top-ratio grouped JSONL",
        "policy_type": "risk_aware_local_span_lambdarank",
    }
    write_json(out_dir / "stage2_candidates.feature_schema.json", schema)
    write_json(out_dir / "stage2_candidates.config.json", config_to_json(cfg))
    write_json(out_dir / "stage2_candidates.all_summaries.json", all_summaries)
    print(json.dumps(all_summaries, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
