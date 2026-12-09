#!/usr/bin/env python3
"""
Ablation-only span selection policy.

Four modes controlled by cfg.ablation_mode:

  "stage1_only"        V1: Stage1 score sorts raw chunks, fill budget.
                           No Stage2 ranker at all.

  "ranker_only"        Legacy diagnostic: Stage2 ranker scores raw chunks once.
                           Not used in the main ablation table.

  "stage1_mmr"         V2-clean-control: uses Stage1 survivors, the same Stage2
                           span-candidate construction, deployed candidate filtering,
                           budget, shortlist, and overlap constraints, and an MMR
                           objective whose relevance term is Stage1-only. It does
                           not use the learned-policy absolute utility stopping.

  "stage1_then_stage2" V3-clean: uses Stage1 survivors, the same Stage2 span-candidate
                           construction, deployed candidate filtering, budget,
                           shortlist, max-step, and overlap constraints, then selects
                           greedily by the raw Stage2 ranker score. No acquisition
                           adjustment, profile bonus, or learned-policy stopping.

  "full_pipeline"      V4: identical to main experiment (delegates to select_spans_online).
                           Results match baseline_compare/atfree_longbench exactly.

V1 operates on singleton chunks. V2/V3/V4 operate on the same Stage1-filtered
span-candidate construction. Downstream prompt assembly restores selected spans
to original document order.
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from selection.span_policy_core_atfree_optimized import (
    JsonObj,
    SpanPolicyConfig,
    dataset_name_of,
    dynamic_features,
    feature_vector_from_features,
    predict_scores,
    prefilter_latency_candidates,
    profile_selected_token_ratio_cap,
    latency_profile_active_for_dataset,
    latency_selected_token_ratio_cap,
    remaining_pool_budget,
    selection_min_utility_for_dataset,
    select_spans_online,
    sfloat,
    shortlist_spans,
    span_max_feature,
    span_pool,
    span_token_sets,
    static_features,
    _span_item_index_set,
)


def _mode(cfg: SpanPolicyConfig) -> str:
    return str(getattr(cfg, "ablation_mode", "") or "")


def _fill_budget(ranked: List[JsonObj], budget: float) -> List[JsonObj]:
    """Select items in ranked order, skipping any that don't fit, until budget filled."""
    selected: List[JsonObj] = []
    used = 0.0
    for item in ranked:
        cost = sfloat(item.get("token_cost", 1.0), 1.0)
        if used + cost <= budget:
            selected.append(item)
            used += cost
    return selected


def _chunk_as_span(item: JsonObj, score: float) -> JsonObj:
    """Wrap a raw chunk as a minimal span for downstream compatibility."""
    sp = dict(item)
    sp["candidate_type"] = "single"
    sp["start_idx"] = item.get("order_idx", item.get("chunk_id", 0))
    sp["end_idx"] = sp["start_idx"]
    sp["items"] = [item]
    sp["_online_raw_score"] = score
    sp["_online_adjusted_score"] = score
    return sp


def _score_chunks_with_ranker(spans: List[JsonObj], budget: float, total: float,
                               pool_size: int, feature_names: Sequence[str],
                               model: Any) -> List[JsonObj]:
    """Score a list of chunk-spans once with Stage2 ranker (empty selection state)."""
    empty_state = {
        "covered_sig": set(),
        "covered_tok": set(),
        "selected_item_idxs": set(),
        "covered_doc_groups": set(),
        "selected_token_cost": 0.0,
        "token_sets": [],
    }
    vecs = []
    for sp in spans:
        dyn = dynamic_features(sp, [], budget, 0.0, total, pool_size,
                               selected_state=empty_state)
        vecs.append(feature_vector_from_features(
            static_features(sp, total), dyn, feature_names))

    scores = predict_scores(model, vecs)
    for sp, raw in zip(spans, scores):
        sp["_online_raw_score"] = float(raw)
        sp["_online_adjusted_score"] = float(raw)
    return spans


def _stage1_filtered_items(items: List[JsonObj], keep_ratio: float) -> List[JsonObj]:
    n_keep = max(1, round(len(items) * keep_ratio))
    return sorted(
        items,
        key=lambda it: sfloat(it.get("stage1_score", 0.0), 0.0),
        reverse=True,
    )[:n_keep]


def _stage1_survivors(items: List[JsonObj], cfg: SpanPolicyConfig, row: Optional[JsonObj]) -> List[JsonObj]:
    if isinstance(row, dict) and row.get("stage1_online_applied", False):
        return list(items)
    keep_ratio = sfloat(getattr(cfg, "stage1_keep_ratio", 0.7), 0.7)
    return _stage1_filtered_items(items, keep_ratio)


def _span_relevance_score(sp: JsonObj) -> float:
    st = static_features(sp, max(1.0, sfloat(sp.get("_mmr_total_tokens", 1.0), 1.0)))
    return max(
        sfloat(st.get("span_stage1_score_max", 0.0), 0.0),
        sfloat(st.get("span_stage1_score_mean", 0.0), 0.0),
    )


def _mmr_select_spans(
    candidate_pool: List[JsonObj],
    budget: float,
    total: float,
    cfg: SpanPolicyConfig,
    row: Optional[JsonObj],
    lambda_rel: float = 0.70,
) -> Tuple[List[JsonObj], List[int]]:
    selected: List[JsonObj] = []
    used = 0.0
    steps = 0
    shortlist_sizes: List[int] = []
    pool = list(candidate_pool)
    ds = dataset_name_of(row)
    max_steps = cfg.max_steps_per_conversation
    if ds == "narrativeqa" and cfg.narrativeqa_max_steps_per_conversation > 0:
        max_steps = cfg.narrativeqa_max_steps_per_conversation
    while pool and steps < max_steps:
        remaining = budget - used
        if remaining <= 0:
            break
        shortlist = shortlist_spans(pool, cfg, row)
        shortlist_sizes.append(len(shortlist))
        if not shortlist:
            break

        best: Optional[JsonObj] = None
        best_score = -float("inf")
        for sp in shortlist:
            cost = sfloat(sp.get("token_cost", 1.0), 1.0)
            if cost > remaining and selected:
                continue
            if not selected and ds == "qasper":
                first_query_cov = max(
                    span_max_feature(sp, "feat_query_overlap", 0.0),
                    span_max_feature(sp, "feat_query_entity_overlap_ratio", 0.0),
                )
                if first_query_cov < cfg.qasper_first_span_min_query_overlap and str(sp.get("candidate_type", "single")) != "single":
                    continue
            _, sp_sigs = span_token_sets(sp)
            redundancy = 0.0
            if selected and sp_sigs:
                redundancy = max(
                    len(sp_sigs & prev_sigs) / max(1.0, float(len(sp_sigs | prev_sigs)))
                    for _, prev_sigs in (span_token_sets(prev) for prev in selected)
                )
            sp["_mmr_rel"] = _span_relevance_score(sp)
            score = lambda_rel * sfloat(sp.get("_mmr_rel", 0.0), 0.0) - (1.0 - lambda_rel) * redundancy
            if score > best_score:
                best = sp
                best_score = score

        if best is None:
            break
        best["_online_raw_score"] = sfloat(best.get("_mmr_rel", 0.0), 0.0)
        best["_online_adjusted_score"] = float(best_score)
        selected.append(best)
        chosen_idx_set = _span_item_index_set(best)
        pool = [sp for sp in pool if _span_item_index_set(sp).isdisjoint(chosen_idx_set)]
        used += sfloat(best.get("token_cost", 1.0), 1.0)
        steps += 1
    return selected, shortlist_sizes


def _ranker_select_spans_once(
    candidate_pool: List[JsonObj],
    budget: float,
    total: float,
    feature_names: Sequence[str],
    model: Any,
    cfg: SpanPolicyConfig,
    row: Optional[JsonObj],
) -> Tuple[List[JsonObj], List[int]]:
    selected: List[JsonObj] = []
    used = 0.0
    shortlist_sizes: List[int] = []
    pool = list(candidate_pool)
    empty_state = {
        "covered_sig": set(),
        "covered_tok": set(),
        "selected_item_idxs": set(),
        "covered_doc_groups": set(),
        "selected_token_cost": 0.0,
        "token_sets": [],
    }
    steps = 0
    max_steps = cfg.max_steps_per_conversation
    ds = dataset_name_of(row)
    if ds == "narrativeqa" and cfg.narrativeqa_max_steps_per_conversation > 0:
        max_steps = cfg.narrativeqa_max_steps_per_conversation
    while pool and steps < max_steps:
        remaining = budget - used
        if remaining <= 0:
            break
        shortlist = shortlist_spans(pool, cfg, row)
        shortlist_sizes.append(len(shortlist))
        if not shortlist:
            break

        batch_spans: List[JsonObj] = []
        batch_vecs: List[List[float]] = []
        for sp in shortlist:
            cost = sfloat(sp.get("token_cost", 1.0), 1.0)
            if cost > remaining and selected:
                continue
            if not selected and dataset_name_of(row) == "qasper":
                first_query_cov = max(
                    span_max_feature(sp, "feat_query_overlap", 0.0),
                    span_max_feature(sp, "feat_query_entity_overlap_ratio", 0.0),
                )
                if first_query_cov < cfg.qasper_first_span_min_query_overlap and str(sp.get("candidate_type", "single")) != "single":
                    continue
            dyn = dynamic_features(sp, [], budget, 0.0, total, len(candidate_pool), selected_state=empty_state)
            batch_spans.append(sp)
            batch_vecs.append(feature_vector_from_features(static_features(sp, total), dyn, feature_names))

        if not batch_vecs:
            break
        raw_preds = predict_scores(model, batch_vecs)
        scored: List[Tuple[float, JsonObj]] = []
        for sp, raw in zip(batch_spans, raw_preds):
            sp["_online_raw_score"] = float(raw)
            sp["_online_adjusted_score"] = float(raw)
            scored.append((float(raw), sp))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = scored[0][1]
        selected.append(chosen)
        chosen_idx_set = _span_item_index_set(chosen)
        pool = [sp for sp in pool if _span_item_index_set(sp).isdisjoint(chosen_idx_set)]
        used += sfloat(chosen.get("token_cost", 1.0), 1.0)
        steps += 1
    return selected, shortlist_sizes


def _base_diag(mode: str, selected: List[JsonObj], pool_size: int,
               total: float, budget: float, req_ratio: float,
               ds: str, cfg: SpanPolicyConfig) -> JsonObj:
    used = sum(sfloat(sp.get("token_cost", 1.0), 1.0) for sp in selected)
    return {
        "span_fallback_used": False,
        "span_fallback_candidate": not selected,
        "span_online_fallback_disabled": True,
        "span_online_dataset_profile": ds,
        "span_selected_count": len(selected),
        "span_candidate_pool_size": pool_size,
        "span_shortlist_size": float(pool_size),
        "span_last_shortlist_size": pool_size,
        "span_avg_shortlist_size": float(pool_size),
        "span_adaptive_shortlist_min_total": cfg.adaptive_shortlist_min_total,
        "span_adaptive_shortlist_max_total": cfg.adaptive_shortlist_max_total,
        "span_selected_token_ratio": used / max(1.0, total),
        "span_avg_margin": 0.0,
        "span_avg_raw_model_margin": 0.0,
        "span_avg_profile_bonus": 0.0,
        "span_avg_abs_profile_bonus": 0.0,
        "span_selection_min_marginal_utility": 0.0,
        "span_requested_budget_ratio": req_ratio,
        "span_profile_capped_budget_ratio": req_ratio,
        "span_profile_budget_cap_enabled": False,
        "span_latency_profile_enabled": False,
        "span_latency_capped_budget_ratio": req_ratio,
        "span_latency_budget_cap_slack": 0.0,
        "span_budget_pool_tokens": budget,
        "span_remaining_pool_tokens": total,
        "span_rejected_low_utility": 0,
        "span_ablation_mode": mode,
    }


def select_spans_online_ablation(
    items: List[JsonObj],
    feature_names: Sequence[str],
    model: Any,
    cfg: SpanPolicyConfig,
    budget_scale: float = 1.0,
    prompt_cap_tokens: int = 0,
    prefix_tokens: int = 0,
    row: Optional[JsonObj] = None,
) -> Tuple[List[JsonObj], JsonObj]:
    if not items:
        return [], {"span_fallback_used": False, "span_fallback_candidate": True,
                    "span_online_fallback_disabled": True, "span_selected_count": 0}

    mode = _mode(cfg)

    # V4: full pipeline — delegate entirely to main experiment function
    if mode == "full_pipeline":
        return select_spans_online(
            items, feature_names, model, cfg,
            budget_scale=budget_scale,
            prompt_cap_tokens=prompt_cap_tokens,
            prefix_tokens=prefix_tokens,
            row=row,
        )

    total = sum(sfloat(it.get("token_cost", 1.0), 1.0) for it in items)
    ds = dataset_name_of(row)
    budget = remaining_pool_budget(items, cfg.budget_ratio, budget_scale)
    if prompt_cap_tokens > 0:
        budget = min(budget, max(1.0, float(prompt_cap_tokens - prefix_tokens)))
    req_ratio = budget / max(1.0, total)
    pool_size = len(items)

    # V1: Stage1 only — sort raw chunks by stage1_score, fill budget
    if mode == "stage1_only":
        ranked = sorted(items,
                        key=lambda it: sfloat(it.get("stage1_score", 0.0), 0.0),
                        reverse=True)
        spans = [_chunk_as_span(it, sfloat(it.get("stage1_score", 0.0), 0.0))
                 for it in ranked]
        selected = _fill_budget(spans, budget)
        return selected, _base_diag(mode, selected, pool_size, total, budget, req_ratio, ds, cfg)

    # V2: Stage2 ranker only — score all raw chunks once (empty state), fill budget.
    # No Stage1 pre-filtering. stage1_score is visible as a feature but Stage1
    # does not participate in candidate selection.
    if mode == "ranker_only":
        spans = [_chunk_as_span(it, 0.0) for it in items]
        spans = _score_chunks_with_ranker(spans, budget, total, pool_size,
                                          feature_names, model)
        ranked = sorted(spans, key=lambda sp: sp["_online_raw_score"], reverse=True)
        selected = _fill_budget(ranked, budget)
        return selected, _base_diag(mode, selected, pool_size, total, budget, req_ratio, ds, cfg)

    # V2-clean-control: Stage1 pre-filter, build the same Stage2 span candidates,
    # apply the same latency/shortlist/overlap/budget constraints, then choose
    # spans with an MMR objective. The relevance term is Stage1-only; V2 does
    # not use V4's absolute learned-policy utility stopping because the MMR
    # score is on a different scale.
    if mode == "stage1_mmr":
        stage1_filtered = _stage1_survivors(items, cfg, row)
        filtered_total = sum(sfloat(it.get("token_cost", 1.0), 1.0) for it in stage1_filtered)
        uncapped_filtered_budget = remaining_pool_budget(stage1_filtered, cfg.budget_ratio, budget_scale)
        filtered_req_ratio = uncapped_filtered_budget / max(1.0, filtered_total)
        profile_cap_ratio = profile_selected_token_ratio_cap(ds, filtered_req_ratio, cfg)
        latency_cap_ratio = latency_selected_token_ratio_cap(ds, profile_cap_ratio, cfg)
        capped_budget = filtered_total * latency_cap_ratio
        if cfg.profile_budget_cap_enabled or latency_profile_active_for_dataset(ds, cfg):
            filtered_budget = min(uncapped_filtered_budget, max(1.0, capped_budget))
        else:
            filtered_budget = uncapped_filtered_budget
        if prompt_cap_tokens > 0:
            filtered_budget = min(filtered_budget, max(1.0, float(prompt_cap_tokens - prefix_tokens)))
        candidate_pool_raw = span_pool(stage1_filtered, cfg, ds)
        candidate_pool, prefilter_diag = prefilter_latency_candidates(candidate_pool_raw, ds, cfg)
        for sp in candidate_pool:
            sp["_mmr_total_tokens"] = filtered_total
        selected, shortlist_sizes = _mmr_select_spans(candidate_pool, filtered_budget, filtered_total, cfg, row)
        diag = _base_diag(mode, selected, len(candidate_pool), filtered_total, filtered_budget, filtered_req_ratio, ds, cfg)
        diag["span_stage1_survivor_count"] = len(stage1_filtered)
        diag["span_candidate_pool_size"] = len(candidate_pool)
        diag["span_shortlist_size"] = float(np.mean(shortlist_sizes)) if shortlist_sizes else 0.0
        diag["span_last_shortlist_size"] = shortlist_sizes[-1] if shortlist_sizes else 0
        diag["span_avg_shortlist_size"] = float(np.mean(shortlist_sizes)) if shortlist_sizes else 0.0
        diag["span_selection_min_marginal_utility"] = selection_min_utility_for_dataset(ds, cfg)
        diag["span_profile_capped_budget_ratio"] = filtered_budget / max(1.0, filtered_total)
        diag["span_profile_budget_cap_enabled"] = bool(cfg.profile_budget_cap_enabled)
        diag["span_latency_profile_enabled"] = bool(latency_profile_active_for_dataset(ds, cfg))
        diag["span_latency_capped_budget_ratio"] = latency_cap_ratio
        diag["span_latency_budget_cap_slack"] = cfg.latency_budget_cap_slack
        diag["span_rejected_low_utility"] = 0
        diag.update(prefilter_diag)
        return selected, diag

    # V3: Stage1 survivors + same Stage2 span candidates + raw Stage2 ranker.
    # This matches V4's deployed candidate filtering, budget cap, shortlist,
    # max-step, and overlap constraints, but removes the acquisition adjustment,
    # profile bonus, and absolute learned-policy utility stopping.
    if mode == "stage1_then_stage2":
        stage1_filtered = _stage1_survivors(items, cfg, row)
        filtered_total = sum(sfloat(it.get("token_cost", 1.0), 1.0) for it in stage1_filtered)
        uncapped_filtered_budget = remaining_pool_budget(stage1_filtered, cfg.budget_ratio, budget_scale)
        filtered_req_ratio = uncapped_filtered_budget / max(1.0, filtered_total)
        profile_cap_ratio = profile_selected_token_ratio_cap(ds, filtered_req_ratio, cfg)
        latency_cap_ratio = latency_selected_token_ratio_cap(ds, profile_cap_ratio, cfg)
        capped_budget = filtered_total * latency_cap_ratio
        if cfg.profile_budget_cap_enabled or latency_profile_active_for_dataset(ds, cfg):
            filtered_budget = min(uncapped_filtered_budget, max(1.0, capped_budget))
        else:
            filtered_budget = uncapped_filtered_budget
        if prompt_cap_tokens > 0:
            filtered_budget = min(filtered_budget, max(1.0, float(prompt_cap_tokens - prefix_tokens)))
        candidate_pool_raw = span_pool(stage1_filtered, cfg, ds)
        candidate_pool, prefilter_diag = prefilter_latency_candidates(candidate_pool_raw, ds, cfg)
        selected, shortlist_sizes = _ranker_select_spans_once(
            candidate_pool, filtered_budget, filtered_total, feature_names, model, cfg, row)
        diag = _base_diag(mode, selected, len(candidate_pool), filtered_total, filtered_budget, filtered_req_ratio, ds, cfg)
        diag["span_stage1_survivor_count"] = len(stage1_filtered)
        diag["span_candidate_pool_size"] = len(candidate_pool)
        diag["span_shortlist_size"] = float(np.mean(shortlist_sizes)) if shortlist_sizes else 0.0
        diag["span_last_shortlist_size"] = shortlist_sizes[-1] if shortlist_sizes else 0
        diag["span_avg_shortlist_size"] = float(np.mean(shortlist_sizes)) if shortlist_sizes else 0.0
        diag["span_selection_min_marginal_utility"] = selection_min_utility_for_dataset(ds, cfg)
        diag["span_profile_capped_budget_ratio"] = filtered_budget / max(1.0, filtered_total)
        diag["span_profile_budget_cap_enabled"] = bool(cfg.profile_budget_cap_enabled)
        diag["span_latency_profile_enabled"] = bool(latency_profile_active_for_dataset(ds, cfg))
        diag["span_latency_capped_budget_ratio"] = latency_cap_ratio
        diag["span_latency_budget_cap_slack"] = cfg.latency_budget_cap_slack
        diag["span_rejected_low_utility"] = 0
        diag.update(prefilter_diag)
        return selected, diag

    raise ValueError(
        f"Unknown ablation_mode: {mode!r}. "
        f"Expected 'stage1_only', 'ranker_only', 'stage1_mmr', 'stage1_then_stage2', or 'full_pipeline'."
    )
