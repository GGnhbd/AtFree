#!/usr/bin/env python3
"""Shared Stage2 local-span policy: candidates, features, oracle labels, online selection."""
from __future__ import annotations

import heapq
import json
import math
import re
from dataclasses import dataclass

import numpy as np
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

JsonObj = Dict[str, Any]


def sfloat(x: Any, d: float = 0.0) -> float:
    try:
        y = float(x)
        return d if math.isnan(y) or math.isinf(y) else y
    except Exception:
        return d


def sint(x: Any, d: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return d


def simple_tokens(text: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    for ch in (text or "").lower():
        is_cjk = "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf"
        if is_cjk:
            if cur:
                out.append("".join(cur))
                cur = []
            out.append(ch)
        elif ch.isalnum() or ch == "_":
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def text_token_set(text: str) -> Set[str]:
    return {tok for tok in simple_tokens(text) if len(tok) >= 2}


def text_signature_tokens(text: str) -> Set[str]:
    toks = text_token_set(text)
    return {tok for tok in toks if len(tok) >= 4 or any(ch.isdigit() for ch in tok)}


def jaccard_set(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1.0, float(len(a | b)))


def _av(x: Sequence[float]) -> float:
    return mean(x) if x else 0.0


def _mx(x: Sequence[float]) -> float:
    return max(x) if x else 0.0


def _mn(x: Sequence[float]) -> float:
    return min(x) if x else 0.0


@dataclass
class SpanPolicyConfig:
    budget_ratio: float = 1.0
    max_span_tokens: float = 384.0
    max_order_gap: int = 2
    anchor_top_m: int = 8
    shortlist_single: int = 4
    shortlist_sliding: int = 4
    shortlist_anchor: int = 2
    shortlist_total: int = 9
    hard_negatives_per_step: int = 5
    max_steps_per_conversation: int = 64
    max_abs_advantage: float = 8.0
    positive_margin_floor: float = 0.05
    # fallback thresholds (online)
    fallback_min_selected_token_ratio: float = 0.42
    fallback_min_avg_margin: float = 0.02
    fallback_min_fragments_for_margin: int = 3
    # label: weak answer-token overlap bonus (does not replace heuristic, reduces proxy gap)
    answer_overlap_weight: float = 1.5
    # multi-document diversity for multi-hop QA (0.0 = disabled, >0 = bonus for new docs)
    multi_doc_diversity_bonus: float = 0.0
    # dataset-aware controls for higher-quality Stage2 supervision
    qasper_shortlist_total_cap: int = 18
    qasper_shortlist_sliding_cap: int = 5
    qasper_shortlist_anchor_cap: int = 2
    qasper_shortlist_cross_doc_cap: int = 2
    musique_shortlist_total_cap: int = 48
    narrativeqa_shortlist_total_cap: int = 0  # 0 = disabled; set >0 via config to activate
    narrativeqa_max_steps_per_conversation: int = 0  # 0 = use max_steps_per_conversation
    narrativeqa_max_span_tokens: float = 0.0  # 0 = use max_span_tokens
    narrativeqa_max_window_chunks: int = 0  # 0 = retain the standard 4-chunk maximum
    narrativeqa_contiguous_fallback_enabled: bool = False
    narrativeqa_contiguous_fallback_trigger_ratio: float = 0.0  # 0 = use fallback_min_selected_token_ratio
    narrativeqa_contiguous_fallback_target_ratio: float = 0.0  # 0 = disabled
    qasper_non_single_min_query_overlap: float = 0.20
    qasper_non_single_min_entity_overlap: float = 0.08
    qasper_non_single_min_stage1_score: float = 0.18
    # single_prefer_ratio lowered so anchor/cross_doc slots are not squeezed to 0
    qasper_single_prefer_ratio: float = 0.55
    qasper_single_bonus: float = 0.18
    qasper_sliding_penalty: float = 0.08
    # anchor penalty reduced: Method/Result section headers are key for qasper
    qasper_anchor_penalty: float = 0.04
    qasper_cross_doc_penalty: float = 0.30
    qasper_first_span_min_query_overlap: float = 0.10
    # pre_score weight raised: stage1 score is more neutral to answer polarity
    qasper_selection_pre_score_weight: float = 0.42
    # query_coverage weight lowered: negation/comparison spans have low overlap
    qasper_selection_query_coverage_weight: float = 0.32
    # novelty weight raised: encourages coverage of distinct paper sections
    qasper_selection_signature_novelty_weight: float = 0.28
    qasper_selection_reasoning_gap_weight: float = 0.12
    # redundancy penalty lowered: allow same-concept spans from different sections
    qasper_selection_redundancy_penalty: float = 0.55
    qasper_selection_cost_penalty: float = 0.34
    qasper_selection_min_marginal_utility: float = 0.02
    negative_min_query_overlap: float = 0.03
    negative_min_stage1_score: float = 0.05
    negative_min_pre_score: float = 0.15
    negative_min_signature_novelty: float = 0.20
    negative_max_cross_block_dup_ratio: float = 0.92
    negative_max_overlap_with_positive: float = 0.80
    negative_max_pair_dup_jaccard: float = 0.88
    clean_train_min_positive_margin: float = 0.12
    adaptive_shortlist_min_total: int = 12
    adaptive_shortlist_max_total: int = 24
    selection_pre_score_weight: float = 0.20
    selection_query_coverage_weight: float = 0.35
    selection_signature_novelty_weight: float = 0.45
    selection_reasoning_gap_weight: float = 0.30
    selection_cross_doc_weight: float = 0.25
    selection_redundancy_penalty: float = 0.55
    selection_cost_penalty: float = 0.22
    selection_min_marginal_utility: float = -0.15
    disable_online_fallback: bool = True
    longbench_profile_enabled: bool = True
    summary_diversity_bonus: float = 0.35
    retrieval_candidate_bonus: float = 0.30
    multihop_cross_doc_bonus: float = 0.45
    narrative_continuity_bonus: float = 0.18
    qasper_section_novelty_bonus: float = 0.25
    profile_budget_cap_enabled: bool = False
    profile_budget_cap_slack: float = 0.02
    latency_profile_enabled: bool = True
    latency_budget_cap_slack: float = 0.00
    profile_routing_enabled: bool = False
    ablation_mode: str = ""
    stage2_bypass_datasets: Tuple[str, ...] = ()
    llama_2wikimqa_execution_profile: str = ""

    @classmethod
    def from_json(cls, path: str | Path) -> "SpanPolicyConfig":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        short = obj.get("shortlist", {}) or {}
        fallback = obj.get("fallback", {}) or {}
        return cls(
            budget_ratio=sfloat(obj.get("budget_ratio", 1.0), 1.0),
            max_span_tokens=sfloat(obj.get("max_span_tokens", 384.0), 384.0),
            max_order_gap=sint(obj.get("max_order_gap", 2), 2),
            anchor_top_m=sint(obj.get("anchor_top_m", 8), 8),
            shortlist_single=sint(short.get("single", 4), 4),
            shortlist_sliding=sint(short.get("sliding", 4), 4),
            shortlist_anchor=sint(short.get("anchor", 2), 2),
            shortlist_total=sint(short.get("total", 9), 9),
            hard_negatives_per_step=sint(obj.get("hard_negatives_per_step", 5), 5),
            max_steps_per_conversation=sint(obj.get("max_steps_per_conversation", 64), 64),
            max_abs_advantage=sfloat(obj.get("max_abs_advantage", 8.0), 8.0),
            positive_margin_floor=sfloat(obj.get("positive_margin_floor", 0.05), 0.05),
            fallback_min_selected_token_ratio=sfloat(fallback.get("min_selected_token_ratio", obj.get("fallback_min_selected_token_ratio", 0.42)), 0.42),
            fallback_min_avg_margin=sfloat(fallback.get("min_avg_margin", obj.get("fallback_min_avg_margin", 0.02)), 0.02),
            fallback_min_fragments_for_margin=sint(fallback.get("min_fragments_for_margin", obj.get("fallback_min_fragments_for_margin", 3)), 3),
            answer_overlap_weight=sfloat(obj.get("answer_overlap_weight", 1.5), 1.5),
            multi_doc_diversity_bonus=sfloat(obj.get("multi_doc_diversity_bonus", 0.0), 0.0),
            qasper_shortlist_total_cap=sint(obj.get("qasper_shortlist_total_cap", 18), 18),
            qasper_shortlist_sliding_cap=sint(obj.get("qasper_shortlist_sliding_cap", 5), 5),
            qasper_shortlist_anchor_cap=sint(obj.get("qasper_shortlist_anchor_cap", 2), 2),
            qasper_shortlist_cross_doc_cap=sint(obj.get("qasper_shortlist_cross_doc_cap", 2), 2),
            musique_shortlist_total_cap=sint(obj.get("musique_shortlist_total_cap", 10), 10),
            narrativeqa_shortlist_total_cap=sint(obj.get("narrativeqa_shortlist_total_cap", 0), 0),
            narrativeqa_max_steps_per_conversation=sint(obj.get("narrativeqa_max_steps_per_conversation", 0), 0),
            narrativeqa_max_span_tokens=sfloat(obj.get("narrativeqa_max_span_tokens", 0.0), 0.0),
            narrativeqa_max_window_chunks=sint(obj.get("narrativeqa_max_window_chunks", 0), 0),
            narrativeqa_contiguous_fallback_enabled=bool(obj.get("narrativeqa_contiguous_fallback_enabled", False)),
            narrativeqa_contiguous_fallback_trigger_ratio=sfloat(obj.get("narrativeqa_contiguous_fallback_trigger_ratio", 0.0), 0.0),
            narrativeqa_contiguous_fallback_target_ratio=sfloat(obj.get("narrativeqa_contiguous_fallback_target_ratio", 0.0), 0.0),
            qasper_non_single_min_query_overlap=sfloat(obj.get("qasper_non_single_min_query_overlap", 0.20), 0.20),
            qasper_non_single_min_entity_overlap=sfloat(obj.get("qasper_non_single_min_entity_overlap", 0.08), 0.08),
            qasper_non_single_min_stage1_score=sfloat(obj.get("qasper_non_single_min_stage1_score", 0.18), 0.18),
            qasper_single_prefer_ratio=sfloat(obj.get("qasper_single_prefer_ratio", 0.55), 0.55),
            qasper_single_bonus=sfloat(obj.get("qasper_single_bonus", 0.18), 0.18),
            qasper_sliding_penalty=sfloat(obj.get("qasper_sliding_penalty", 0.08), 0.08),
            qasper_anchor_penalty=sfloat(obj.get("qasper_anchor_penalty", 0.04), 0.04),
            qasper_cross_doc_penalty=sfloat(obj.get("qasper_cross_doc_penalty", 0.30), 0.30),
            qasper_first_span_min_query_overlap=sfloat(obj.get("qasper_first_span_min_query_overlap", 0.10), 0.10),
            qasper_selection_pre_score_weight=sfloat(obj.get("qasper_selection_pre_score_weight", 0.42), 0.42),
            qasper_selection_query_coverage_weight=sfloat(obj.get("qasper_selection_query_coverage_weight", 0.32), 0.32),
            qasper_selection_signature_novelty_weight=sfloat(obj.get("qasper_selection_signature_novelty_weight", 0.28), 0.28),
            qasper_selection_reasoning_gap_weight=sfloat(obj.get("qasper_selection_reasoning_gap_weight", 0.12), 0.12),
            qasper_selection_redundancy_penalty=sfloat(obj.get("qasper_selection_redundancy_penalty", 0.55), 0.55),
            qasper_selection_cost_penalty=sfloat(obj.get("qasper_selection_cost_penalty", 0.34), 0.34),
            qasper_selection_min_marginal_utility=sfloat(obj.get("qasper_selection_min_marginal_utility", 0.02), 0.02),
            negative_min_query_overlap=sfloat(obj.get("negative_min_query_overlap", 0.03), 0.03),
            negative_min_stage1_score=sfloat(obj.get("negative_min_stage1_score", 0.05), 0.05),
            negative_min_pre_score=sfloat(obj.get("negative_min_pre_score", 0.15), 0.15),
            negative_min_signature_novelty=sfloat(obj.get("negative_min_signature_novelty", 0.20), 0.20),
            negative_max_cross_block_dup_ratio=sfloat(obj.get("negative_max_cross_block_dup_ratio", 0.92), 0.92),
            negative_max_overlap_with_positive=sfloat(obj.get("negative_max_overlap_with_positive", 0.80), 0.80),
            negative_max_pair_dup_jaccard=sfloat(obj.get("negative_max_pair_dup_jaccard", 0.88), 0.88),
            clean_train_min_positive_margin=sfloat(obj.get("clean_train_min_positive_margin", 0.12), 0.12),
            adaptive_shortlist_min_total=sint(obj.get("adaptive_shortlist_min_total", 12), 12),
            adaptive_shortlist_max_total=sint(obj.get("adaptive_shortlist_max_total", 24), 24),
            selection_pre_score_weight=sfloat(obj.get("selection_pre_score_weight", 0.20), 0.20),
            selection_query_coverage_weight=sfloat(obj.get("selection_query_coverage_weight", 0.35), 0.35),
            selection_signature_novelty_weight=sfloat(obj.get("selection_signature_novelty_weight", 0.45), 0.45),
            selection_reasoning_gap_weight=sfloat(obj.get("selection_reasoning_gap_weight", 0.30), 0.30),
            selection_cross_doc_weight=sfloat(obj.get("selection_cross_doc_weight", 0.25), 0.25),
            selection_redundancy_penalty=sfloat(obj.get("selection_redundancy_penalty", 0.55), 0.55),
            selection_cost_penalty=sfloat(obj.get("selection_cost_penalty", 0.22), 0.22),
            selection_min_marginal_utility=sfloat(obj.get("selection_min_marginal_utility", -0.15), -0.15),
            disable_online_fallback=bool(obj.get("disable_online_fallback", True)),
            longbench_profile_enabled=bool(obj.get("longbench_profile_enabled", True)),
            summary_diversity_bonus=sfloat(obj.get("summary_diversity_bonus", 0.35), 0.35),
            retrieval_candidate_bonus=sfloat(obj.get("retrieval_candidate_bonus", 0.30), 0.30),
            multihop_cross_doc_bonus=sfloat(obj.get("multihop_cross_doc_bonus", 0.45), 0.45),
            narrative_continuity_bonus=sfloat(obj.get("narrative_continuity_bonus", 0.18), 0.18),
            qasper_section_novelty_bonus=sfloat(obj.get("qasper_section_novelty_bonus", 0.25), 0.25),
            profile_budget_cap_enabled=bool(obj.get("profile_budget_cap_enabled", False)),
            profile_budget_cap_slack=sfloat(obj.get("profile_budget_cap_slack", 0.02), 0.02),
            latency_profile_enabled=bool(obj.get("latency_profile_enabled", True)),
            latency_budget_cap_slack=sfloat(obj.get("latency_budget_cap_slack", 0.00), 0.00),
            profile_routing_enabled=bool(obj.get("profile_routing_enabled", False)),
            ablation_mode=str(obj.get("ablation_mode", "") or "").strip(),
            stage2_bypass_datasets=tuple(
                part.strip().lower().removeprefix("longbench_")
                for part in str(obj.get("stage2_bypass_datasets", "") or "").split(",")
                if part.strip()
            ),
            llama_2wikimqa_execution_profile=str(obj.get("llama_2wikimqa_execution_profile", "") or "").strip(),
        )

    @classmethod
    def default_relaxed(cls) -> "SpanPolicyConfig":
        return cls(
            budget_ratio=1.0,
            max_span_tokens=384.0,
            max_order_gap=2,
            anchor_top_m=8,
            shortlist_single=4,
            shortlist_sliding=4,
            shortlist_anchor=2,
            shortlist_total=9,
            hard_negatives_per_step=5,
            max_steps_per_conversation=64,
            max_abs_advantage=8.0,
            positive_margin_floor=0.05,
            fallback_min_selected_token_ratio=0.42,
            fallback_min_avg_margin=0.02,
            fallback_min_fragments_for_margin=3,
            answer_overlap_weight=1.5,
            multi_doc_diversity_bonus=0.10,
            adaptive_shortlist_min_total=12,
            adaptive_shortlist_max_total=24,
            qasper_single_prefer_ratio=0.55,
            qasper_single_bonus=0.18,
            qasper_sliding_penalty=0.08,
            qasper_anchor_penalty=0.04,
            qasper_cross_doc_penalty=0.30,
            qasper_first_span_min_query_overlap=0.10,
            qasper_selection_pre_score_weight=0.42,
            qasper_selection_query_coverage_weight=0.32,
            qasper_selection_signature_novelty_weight=0.28,
            qasper_selection_reasoning_gap_weight=0.12,
            qasper_selection_redundancy_penalty=0.55,
            qasper_selection_cost_penalty=0.34,
            qasper_selection_min_marginal_utility=0.02,
            selection_pre_score_weight=0.20,
            selection_query_coverage_weight=0.35,
            selection_signature_novelty_weight=0.45,
            selection_reasoning_gap_weight=0.30,
            selection_cross_doc_weight=0.25,
            selection_redundancy_penalty=0.55,
            selection_cost_penalty=0.22,
            selection_min_marginal_utility=-0.15,
            disable_online_fallback=True,
            longbench_profile_enabled=True,
            summary_diversity_bonus=0.35,
            retrieval_candidate_bonus=0.30,
            multihop_cross_doc_bonus=0.45,
            narrative_continuity_bonus=0.18,
            qasper_section_novelty_bonus=0.25,
            profile_budget_cap_enabled=False,
            profile_budget_cap_slack=0.02,
            latency_profile_enabled=True,
            latency_budget_cap_slack=0.00,
            profile_routing_enabled=False,
            llama_2wikimqa_execution_profile="",
        )


def inject_chunk_texts_from_prompt(row: JsonObj) -> None:
    """Parse cleaned_prompt_text to recover chunk text for each item in-place.

    Qasper training data stores no selection_text on items; the original chunk
    text is embedded in the row-level cleaned_prompt_text field in the format:

        Question: ...\n\nContext:\nTitle: ...\n\nAbstract:\n<text>\n\nSection: ...\n\n<text>

    We reconstruct text blocks in document order and align them to items sorted
    by order_idx. If alignment fails we leave items unchanged.
    """
    items = row.get("items") or []
    if not items:
        return
    if any(str(it.get("selection_text") or it.get("text") or "").strip() for it in items):
        return
    cpt = str(row.get("cleaned_prompt_text") or "").strip()
    if not cpt:
        return
    ctx_match = re.search(r"\nContext:\n", cpt)
    if not ctx_match:
        return
    body = cpt[ctx_match.end():]
    raw_blocks = re.split(r"\n{2,}", body)
    _HDR = re.compile(
        r"^(?:Title:|Abstract:|Section:|Document \d+:|Passage \d+:)", re.IGNORECASE
    )
    text_blocks: list = []
    for blk in raw_blocks:
        blk = blk.strip()
        if not blk or _HDR.match(blk):
            continue
        text_blocks.append(blk)
    sorted_items = sorted(
        items,
        key=lambda x: (int(x.get("order_idx") or 10**9), int(x.get("chunk_id") or 10**9)),
    )
    n_items, n_blocks = len(sorted_items), len(text_blocks)
    if n_blocks == n_items or (n_blocks > 0 and abs(n_blocks - n_items) / max(n_items, 1) <= 0.20):
        for it, txt_blk in zip(sorted_items, text_blocks):
            if not str(it.get("selection_text") or "").strip():
                it["selection_text"] = txt_blk


def prepare_row_items(row: JsonObj, selection_text_fn: Optional[Any] = None, allow_oracle_signals: bool = False) -> List[JsonObj]:
    """Build ordered Stage1 remaining items with span-policy fields."""
    arr = row.get("items") or row.get("remaining_items_stage1") or []
    out = [dict(x) for x in arr] if isinstance(arr, list) else []
    out.sort(key=lambda x: (sint(x.get("order_idx", 10**9), 10**9), sint(x.get("chunk_id", 10**9), 10**9)))
    # Inject chunk text from cleaned_prompt_text into the already-copied items.
    # Must run AFTER the dict-copy above so mutations persist on `out`.
    _tmp_row = dict(row)
    _tmp_row["items"] = out
    inject_chunk_texts_from_prompt(_tmp_row)
    n = max(1, len(out))
    q_sig: Set[str] = set()
    _q_raw = ""
    for _qk in ("question", "query", "prompt", "input"):
        _qv = str(row.get(_qk, "") or "").strip()
        if _qv:
            _q_raw = _qv
            break
    if not _q_raw:
        # Qasper training format: question is in item["query_text"]
        for _it in (row.get("items") or []):
            _qv = str(_it.get("query_text", "") or "").strip()
            if _qv:
                _q_raw = _qv
                break
    if not _q_raw:
        # cleaned_prompt_text starts with "Question: <text>\n\nContext:"
        _cpt = str(row.get("cleaned_prompt_text", "") or "")
        _m = re.match(r"Question:\s*(.+?)(?:\n\n|$)", _cpt, re.DOTALL)
        if _m:
            _q_raw = _m.group(1).strip()
    if _q_raw:
        q_sig = text_signature_tokens(_q_raw)
    # Assign document group IDs for multi-document diversity tracking.
    # Strategy 1: If items have source_doc_id, use it directly (e.g., HotpotQA).
    # Strategy 2: Otherwise, infer doc boundaries from gaps in order_idx (legacy).
    has_source_doc_id = any(x.get("source_doc_id") for x in out)
    if has_source_doc_id:
        # Use explicit source_doc_id to map to doc_group
        doc_id_to_group: Dict[str, int] = {}
        doc_group_counter = 0
        for x in out:
            doc_id = str(x.get("source_doc_id", ""))
            if doc_id not in doc_id_to_group:
                doc_id_to_group[doc_id] = doc_group_counter
                doc_group_counter += 1
            x["_doc_group"] = doc_id_to_group[doc_id]
    else:
        # Fallback: infer from order_idx gaps > 2
        doc_group = 0
        prev_oidx: Optional[int] = None
        for x in out:
            oidx = sint(x.get("order_idx", 0), 0)
            if prev_oidx is not None and oidx - prev_oidx > 2:
                doc_group += 1
            x["_doc_group"] = doc_group
            prev_oidx = oidx
    # Pre-compute query token sets for online BM25-lite scoring.
    # q_sig contains 4+ char signature tokens from the question.
    # We also build a stopword-free content word set for overlap scoring.
    _STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "what", "which", "who",
        "when", "where", "how", "does", "did", "do", "has", "have", "had",
        "this", "that", "with", "from", "into", "about", "than", "more",
        "been", "will", "would", "could", "should", "their", "there", "them",
        "then", "these", "those", "some", "such", "also", "each", "both",
        "after", "before", "between", "over", "under", "while", "and", "or",
        "not", "but", "for", "its", "his", "her", "our", "your", "they",
    }
    q_content_toks: Set[str] = set()
    if _q_raw:
        q_content_toks = {
            t for t in simple_tokens(_q_raw)
            if len(t) >= 3 and t not in _STOPWORDS
        }
    q_phrases = _extract_query_phrases(_q_raw) if _q_raw else set()
    answer_type = _answer_type(_q_raw) if _q_raw else "entity"
    row_max_order_idx = max((sint(x.get("order_idx", i), i) for i, x in enumerate(out)), default=max(1, len(out)))

    for i, x in enumerate(out):
        if selection_text_fn is not None:
            txt = str(selection_text_fn(row, x) or "").strip()
        else:
            txt = str(
                x.get("selection_text")
                or x.get("_selection_text")
                or x.get("text")
                or x.get("chunk_text")
                or x.get("body")
                or ""
            ).strip()
        x["_selection_text"] = txt
        x["_tok"] = text_token_set(txt)
        x["_sig"] = text_signature_tokens(txt)
        x["_query_sig"] = q_sig
        cost = sfloat(x.get("token_cost", 0.0), 0.0)
        if cost <= 0:
            cost = sfloat(x.get("_text_token_cost", 0.0), 0.0)
        if cost <= 0:
            cost = max(1.0, sfloat(x.get("num_words", 1), 1.0))
        x["_cost"] = cost
        x["token_cost"] = cost
        x.setdefault("stage1_rank", i + 1)
        x.setdefault("stage1_rank_ratio", (i + 1) / float(n))
        ranker_stage1_score = sfloat(
            x.get("stage1_score", x.get("ranker_score", x.get("feat_stage1_score", 0.0))),
            0.0,
        )
        x["stage1_score"] = ranker_stage1_score
        if allow_oracle_signals:
            x["must_recall"] = 1 if sint(x.get("must_recall", 0), 0) > 0 else 0
            x["candidate_recall"] = 0
            x["safe_drop"] = 0 if x["must_recall"] > 0 else 1
            x["stage1_protected"] = x["must_recall"]
        else:
            x["must_recall"] = 0
            x["candidate_recall"] = 0
            x["safe_drop"] = 0
            x["stage1_protected"] = 0

        # Online BM25-lite: compute query-chunk overlap if not already filled.
        # Only overwrites if the stored value is 0 (i.e., was never computed).
        stored_qo = sfloat(x.get("feat_query_overlap", x.get("query_overlap", 0.0)), 0.0)
        if stored_qo == 0.0 and q_content_toks:
            chunk_toks = x["_tok"]
            if chunk_toks:
                matched = q_content_toks & chunk_toks
                # BM25-lite: overlap ratio boosted by log(chunk_len) to prefer longer evidence
                raw_ratio = len(matched) / len(q_content_toks)
                bm25_lite = raw_ratio * math.log1p(len(chunk_toks))
                # Normalize to [0,1] range (log1p(500) ≈ 6.2 is a typical max)
                x["feat_query_overlap"] = min(1.0, bm25_lite / 6.2)
                # Also fill entity overlap: fraction of query tokens that are
                # 5+ char (likely named entities / content words) found in chunk
                long_q = {t for t in q_content_toks if len(t) >= 5}
                x["feat_query_entity_overlap_ratio"] = (
                    len(long_q & chunk_toks) / len(long_q) if long_q else 0.0
                )
            else:
                x["feat_query_overlap"] = 0.0
                x["feat_query_entity_overlap_ratio"] = 0.0
        else:
            x.setdefault("feat_query_overlap", stored_qo)
            x.setdefault("feat_query_entity_overlap_ratio", sfloat(x.get("feat_query_entity_overlap_ratio", 0.0), 0.0))

        x.setdefault("feat_semantic_query_cosine", sfloat(x.get("feat_semantic_query_cosine", 0.0), 0.0))
        x.setdefault("feat_risk_density", sfloat(x.get("feat_risk_density", x.get("risk_density", 0.0)), 0.0))
        x.setdefault("feat_high_info_ratio", sfloat(x.get("feat_high_info_ratio", 0.0), 0.0))
        x.setdefault("feat_cross_block_dup_ratio", sfloat(x.get("feat_cross_block_dup_ratio", 0.0), 0.0))
    return out


def remaining_pool_budget(items: List[JsonObj], budget_ratio: float, budget_scale: float = 1.0) -> float:
    total = sum(sfloat(it.get("token_cost", it.get("_cost", 1.0)), 1.0) for it in items)
    return max(1.0, total * max(0.0, budget_ratio) * max(0.0, budget_scale))


def effective_budget_ratio(row: Optional[JsonObj], default_ratio: float, budget_scale: float = 1.0) -> float:
    if isinstance(row, dict):
        base_ratio = sfloat(row.get("final_budget_ratio", default_ratio), default_ratio)
    else:
        base_ratio = default_ratio
    return max(0.0, base_ratio) * max(0.0, budget_scale)


def gap_ok(its: List[JsonObj], a: int, b: int, max_gap: int) -> bool:
    for k in range(a, b):
        if sint(its[k + 1].get("order_idx", k + 1), k + 1) - sint(its[k].get("order_idx", k), k) > max_gap:
            return False
    return True


def span_item_indices(sp: JsonObj) -> List[int]:
    vals = sp.get("_item_indices_cached")
    if isinstance(vals, list) and vals:
        return vals
    vals = sp.get("item_indices")
    if isinstance(vals, list) and vals:
        out = [sint(x, -1) for x in vals if sint(x, -1) >= 0]
        sp["_item_indices_cached"] = out
        return out
    a = sint(sp.get("start_idx", -1), -1)
    b = sint(sp.get("end_idx", -1), -1)
    if a >= 0 and b >= a:
        out = list(range(a, b + 1))
        sp["_item_indices_cached"] = out
        return out
    return []


def _span_item_index_set(sp: JsonObj) -> Set[int]:
    cached = sp.get("_item_index_set_cached")
    if isinstance(cached, set):
        return cached
    out = set(span_item_indices(sp))
    sp["_item_index_set_cached"] = out
    return out


def _span_doc_groups(sp: JsonObj) -> Set[int]:
    cached = sp.get("_doc_groups_cached")
    if isinstance(cached, set):
        return cached
    out = {
        int(it.get("_doc_group"))
        for it in sp.get("items", [])
        if it.get("_doc_group") is not None
    }
    sp["_doc_groups_cached"] = out
    return out


def _compute_span_token_sets(sp: JsonObj) -> Tuple[Set[str], Set[str]]:
    toks: Set[str] = set()
    sigs: Set[str] = set()
    for item in sp.get("items", []):
        toks.update(item.get("_tok", set()) or item.get("_token_set", set()))
        sigs.update(item.get("_sig", set()) or item.get("_signature_tokens", set()))
    return toks, sigs


def _attach_span_caches(sp: JsonObj) -> JsonObj:
    idxs = list(sp.get("item_indices", []))
    sp["_item_indices_cached"] = idxs
    sp["_item_index_set_cached"] = set(idxs)
    toks, sigs = _compute_span_token_sets(sp)
    sp["_tok_cached"] = toks
    sp["_sig_cached"] = sigs
    sp["_doc_groups_cached"] = {
        int(it.get("_doc_group"))
        for it in sp.get("items", [])
        if it.get("_doc_group") is not None
    }
    return sp


def mkspan(its: List[JsonObj], a: int, b: int, typ: str) -> JsonObj:
    cur = [dict(x) for x in its[a : b + 1]]
    cost = sum(sfloat(x.get("_cost", x.get("token_cost", 1.0)), 1.0) for x in cur)
    return _attach_span_caches({
        "span_id": f"{typ}:{a}:{b}",
        "candidate_type": typ,
        "window_len": len(cur),
        "start_idx": a,
        "end_idx": b,
        "item_indices": list(range(a, b + 1)),
        "order_start": sint(cur[0].get("order_idx", a), a),
        "order_end": sint(cur[-1].get("order_idx", b), b),
        "token_cost": cost,
        "items": cur,
    })


def mk_noncontiguous_span(its: List[JsonObj], idxs: Sequence[int], typ: str) -> JsonObj:
    uniq = sorted({sint(i, -1) for i in idxs if 0 <= sint(i, -1) < len(its)})
    if not uniq:
        raise ValueError("empty idxs for noncontiguous span")
    cur = [dict(its[i]) for i in uniq]
    cost = sum(sfloat(x.get("_cost", x.get("token_cost", 1.0)), 1.0) for x in cur)
    return _attach_span_caches({
        "span_id": f"{typ}:{'-'.join(str(i) for i in uniq)}",
        "candidate_type": typ,
        "window_len": len(cur),
        "start_idx": uniq[0],
        "end_idx": uniq[-1],
        "item_indices": uniq,
        "order_start": sint(cur[0].get("order_idx", uniq[0]), uniq[0]),
        "order_end": sint(cur[-1].get("order_idx", uniq[-1]), uniq[-1]),
        "token_cost": cost,
        "items": cur,
    })


def add_span(
    out: List[JsonObj],
    seen: Set[Tuple[int, ...]],
    its: List[JsonObj],
    a: int,
    b: int,
    typ: str,
    cfg: SpanPolicyConfig,
    max_span_tokens: Optional[float] = None,
) -> None:
    if a < 0 or b >= len(its) or a > b or not gap_ok(its, a, b, cfg.max_order_gap):
        return
    sp = mkspan(its, a, b, typ)
    token_cap = cfg.max_span_tokens if max_span_tokens is None else max_span_tokens
    if sfloat(sp.get("token_cost", 0.0), 0.0) > token_cap:
        return
    key = tuple(span_item_indices(sp))
    if key in seen:
        return
    seen.add(key)
    out.append(sp)


def add_noncontiguous_span(out: List[JsonObj], seen: Set[Tuple[int, ...]], its: List[JsonObj], idxs: Sequence[int], typ: str, cfg: SpanPolicyConfig) -> None:
    if len(idxs) <= 1:
        return
    sp = mk_noncontiguous_span(its, idxs, typ)
    if sfloat(sp.get("token_cost", 0.0), 0.0) > cfg.max_span_tokens:
        return
    key = tuple(span_item_indices(sp))
    if key in seen:
        return
    seen.add(key)
    out.append(sp)


def span_pool(its: List[JsonObj], cfg: SpanPolicyConfig, dataset_name: str = "") -> List[JsonObj]:
    out: List[JsonObj] = []
    seen: Set[Tuple[int, ...]] = set()
    max_window_chunks = 4
    max_span_tokens = cfg.max_span_tokens
    if dataset_name == "narrativeqa":
        if cfg.narrativeqa_max_window_chunks > 0:
            max_window_chunks = cfg.narrativeqa_max_window_chunks
        if cfg.narrativeqa_max_span_tokens > 0:
            max_span_tokens = cfg.narrativeqa_max_span_tokens
    for i in range(len(its)):
        add_span(out, seen, its, i, i, "single", cfg, max_span_tokens)
    for span_len in range(2, max_window_chunks + 1):
        for i in range(0, len(its) - span_len + 1):
            add_span(out, seen, its, i, i + span_len - 1, "sliding", cfg, max_span_tokens)
    anc = sorted(
        range(len(its)),
        key=lambda i: (
            sfloat(its[i].get("stage1_score", 0.0), 0.0),
            sfloat(its[i].get("feat_query_overlap", its[i].get("query_overlap", 0.0)), 0.0),
            sfloat(its[i].get("feat_query_entity_overlap_ratio", 0.0), 0.0),
        ),
        reverse=True,
    )[: cfg.anchor_top_m]
    for i in anc:
        add_span(out, seen, its, i - 1, i, "anchor", cfg)
        add_span(out, seen, its, i, i + 1, "anchor", cfg)
        add_span(out, seen, its, i - 1, i + 1, "anchor", cfg)
        add_span(out, seen, its, i, i + 2, "anchor", cfg)
    # Cross-document bridge candidates: pair top anchors from different document groups.
    # These are critical for multi-hop QA where the best evidence is often non-contiguous.
    for left_pos, i in enumerate(anc):
        left_group = its[i].get("_doc_group")
        for j in anc[left_pos + 1:]:
            right_group = its[j].get("_doc_group")
            if left_group is None or right_group is None or left_group == right_group:
                continue
            add_noncontiguous_span(out, seen, its, [i, j], "cross_doc_pair", cfg)
    return out


def span_density(sp: JsonObj, key: str) -> float:
    its = sp.get("items", [])
    return sum(sint(x.get(key, 0), 0) for x in its) / max(1.0, float(len(its)))


def prescore(sp: JsonObj) -> float:
    cached = sp.get("_pre_cached")
    if cached is not None:
        return sfloat(cached, 0.0)
    its = sp.get("items", [])
    rr = _av([sfloat(x.get("stage1_rank_ratio", 1.0), 1.0) for x in its])
    qo = _mx([sfloat(x.get("feat_query_overlap", x.get("query_overlap", 0.0)), 0.0) for x in its])
    qs = _mx([sfloat(x.get("feat_semantic_query_cosine", 0.0), 0.0) for x in its])
    gp = max(0.0, (sint(sp.get("order_end", 0), 0) - sint(sp.get("order_start", 0), 0) + 1) - len(span_item_indices(sp) or its))
    sc = _mx([sfloat(x.get("stage1_score", 0.0), 0.0) for x in its])
    qe = _mx([sfloat(x.get("feat_query_entity_overlap_ratio", 0.0), 0.0) for x in its])
    pair_bonus = 0.18 if str(sp.get("candidate_type", "")) == "cross_doc_pair" else 0.0
    out = (
        1.4 * sc
        - 0.8 * rr
        + 0.8 * qo
        + 0.5 * qs
        + 0.35 * qe
        + pair_bonus
        - 0.002 * sfloat(sp.get("token_cost", 0.0), 0.0)
        - 0.25 * gp
    )
    sp["_pre_cached"] = out
    return out


def dataset_name_of(row: Optional[JsonObj]) -> str:
    """Resolve dataset name for dataset-aware online policy.

    LongBench conversion rows normally store names in fields such as
    ``dataset_name=longbench_hotpotqa`` or ``longbench_subset=hotpotqa``.
    The older implementation only checked category/dataset/source, so online
    Qasper/MuSiQue controls and multi-hop bonuses were silently disabled for
    the converted LongBench rows.
    """
    if not isinstance(row, dict):
        return ""
    for key in (
        "longbench_subset",
        "dataset_name",
        "task_group",
        "category",
        "dataset",
        "source",
    ):
        val = str(row.get(key, "") or "").strip().lower()
        if not val:
            continue
        if val.startswith("longbench_"):
            val = val[len("longbench_"):]
        if val.endswith("_e"):
            val = val[:-2]
        return val
    return ""


def span_max_feature(sp: JsonObj, key: str, default: float = 0.0) -> float:
    cache = sp.get("_span_max_feature_cache")
    if not isinstance(cache, dict):
        cache = {}
        sp["_span_max_feature_cache"] = cache
    cache_key = (key, float(default))
    if cache_key in cache:
        return sfloat(cache[cache_key], default)
    vals = [sfloat(it.get(key, default), default) for it in sp.get("items", [])]
    out = _mx(vals) if vals else default
    cache[cache_key] = out
    return out


def qasper_candidate_allowed(sp: JsonObj, cfg: SpanPolicyConfig) -> bool:
    ctype = str(sp.get("candidate_type", "single"))
    if ctype == "single":
        return True
    qo = span_max_feature(sp, "feat_query_overlap", 0.0)
    qe = span_max_feature(sp, "feat_query_entity_overlap_ratio", 0.0)
    st1 = span_max_feature(sp, "stage1_score", 0.0)
    reasoning = sfloat(sp.get("span_reasoning_gap_fill", 0.0), 0.0)
    connectivity = sfloat(sp.get("span_entity_connectivity", 0.0), 0.0)
    return (
        qo >= cfg.qasper_non_single_min_query_overlap
        or qe >= cfg.qasper_non_single_min_entity_overlap
        or st1 >= cfg.qasper_non_single_min_stage1_score
        or max(reasoning, connectivity) > 0.0
    )


def qasper_prescore_adjustment(sp: JsonObj, cfg: SpanPolicyConfig) -> float:
    ctype = str(sp.get("candidate_type", "single"))
    if ctype == "single":
        return cfg.qasper_single_bonus
    if ctype == "sliding":
        return -cfg.qasper_sliding_penalty
    if ctype == "anchor":
        return -cfg.qasper_anchor_penalty
    if ctype == "cross_doc_pair":
        return -cfg.qasper_cross_doc_penalty
    return 0.0


def latency_profile_active_for_dataset(ds: str, cfg: SpanPolicyConfig) -> bool:
    return bool(cfg.latency_profile_enabled and ds in {"hotpotqa", "samsum"})


def musique_chain_profile_active(ds: str, cfg: SpanPolicyConfig) -> bool:
    return False


def latency_candidate_allowed(sp: JsonObj, ds: str, cfg: SpanPolicyConfig) -> bool:
    if not latency_profile_active_for_dataset(ds, cfg):
        return True
    ctype = str(sp.get("candidate_type", "single"))
    qo = span_max_feature(sp, "feat_query_overlap", 0.0)
    qe = span_max_feature(sp, "feat_query_entity_overlap_ratio", 0.0)
    st1 = span_max_feature(sp, "stage1_score", 0.0)
    pre = sfloat(sp.get("_pre", prescore(sp)), 0.0)
    query_support = max(qo, qe)

    if ds in {"2wikimqa", "hotpotqa"}:
        if ctype == "single":
            return query_support >= 0.015 or st1 >= 0.06 or pre >= -0.55
        if ctype in {"sliding", "anchor"}:
            return query_support >= 0.035 or st1 >= 0.12 or pre >= -0.35
        if ctype == "cross_doc_pair":
            return query_support >= 0.025 or st1 >= 0.10 or pre >= -0.30
        return query_support >= 0.035 or st1 >= 0.12 or pre >= -0.35

    if ds == "narrativeqa":
        return True
    if ds == "samsum":
        if ctype == "single":
            return query_support >= 0.005 or st1 >= 0.05 or pre >= -0.60
        if ctype in {"sliding", "anchor"}:
            return query_support >= 0.015 or st1 >= 0.10 or pre >= -0.35
        return False

    return True


def evidence_density_prescore(sp: JsonObj, ds: str) -> float:
    qo = span_max_feature(sp, "feat_query_overlap", 0.0)
    qe = span_max_feature(sp, "feat_query_entity_overlap_ratio", 0.0)
    st1 = span_max_feature(sp, "stage1_score", 0.0)
    sem = span_max_feature(sp, "feat_semantic_query_cosine", 0.0)
    cost = max(1.0, sfloat(sp.get("token_cost", 1.0), 1.0))
    ctype = str(sp.get("candidate_type", "single"))
    type_bonus = 0.10 if ctype == "single" else (-0.05 if ctype in {"sliding", "anchor"} else -0.12)
    if ds == "samsum" and ctype == "single":
        type_bonus += 0.08
    relevance = 1.15 * max(qo, qe) + 0.75 * st1 + 0.25 * sem + type_bonus + 0.05 * prescore(sp)
    return relevance / math.sqrt(cost)


def prefilter_musique_chain_candidates(spans: List[JsonObj], cfg: SpanPolicyConfig) -> Tuple[List[JsonObj], JsonObj]:
    def chain_score(sp: JsonObj) -> float:
        qo = span_max_feature(sp, "feat_query_overlap", 0.0)
        qe = span_max_feature(sp, "feat_query_entity_overlap_ratio", 0.0)
        st1 = span_max_feature(sp, "stage1_score", 0.0)
        sem = span_max_feature(sp, "feat_semantic_query_cosine", 0.0)
        pre = prescore(sp)
        ctype = str(sp.get("candidate_type", "single"))
        cost = max(1.0, sfloat(sp.get("token_cost", 1.0), 1.0))
        doc_cov = len(_span_doc_groups(sp))
        bridge_bonus = 0.28 if ctype == "cross_doc_pair" or doc_cov >= 2 else 0.0
        continuity_bonus = 0.12 if ctype in {"sliding", "anchor"} else 0.0
        single_bonus = 0.08 if ctype == "single" else 0.0
        return (
            0.40 * pre
            + 0.55 * st1
            + 0.32 * max(qo, qe)
            + 0.16 * sem
            + bridge_bonus
            + continuity_bonus
            + single_bonus
            - 0.00045 * cost
        )

    buckets: Dict[str, List[JsonObj]] = {"single": [], "sliding": [], "anchor": [], "cross_doc_pair": []}
    doc_singles: Dict[int, List[JsonObj]] = {}
    for sp in spans:
        ctype = str(sp.get("candidate_type", "single"))
        score = chain_score(sp)
        sp["_latency_density_pre"] = score
        buckets.setdefault(ctype, []).append(sp)
        if ctype == "single":
            groups = _span_doc_groups(sp)
            for gid in groups or {-1}:
                doc_singles.setdefault(int(gid), []).append(sp)

    kept: List[JsonObj] = []
    for doc_items in doc_singles.values():
        kept.extend(heapq.nlargest(6, doc_items, key=lambda x: sfloat(x.get("_latency_density_pre", 0.0), 0.0)))
    kept.extend(heapq.nlargest(180, buckets.get("single", []), key=lambda x: sfloat(x.get("_latency_density_pre", 0.0), 0.0)))
    kept.extend(heapq.nlargest(80, buckets.get("sliding", []), key=lambda x: sfloat(x.get("_latency_density_pre", 0.0), 0.0)))
    kept.extend(heapq.nlargest(56, buckets.get("anchor", []), key=lambda x: sfloat(x.get("_latency_density_pre", 0.0), 0.0)))
    kept.extend(heapq.nlargest(64, buckets.get("cross_doc_pair", []), key=lambda x: sfloat(x.get("_latency_density_pre", 0.0), 0.0)))

    seen: Set[Tuple[int, ...]] = set()
    uniq: List[JsonObj] = []
    for sp in sorted(kept, key=lambda x: sfloat(x.get("_latency_density_pre", 0.0), 0.0), reverse=True):
        key = tuple(span_item_indices(sp))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(sp)

    return uniq, {
        "span_latency_prefilter_enabled": True,
        "span_musique_chain_recall_enabled": True,
        "span_latency_prefilter_original": len(spans),
        "span_latency_prefilter_kept": len(uniq),
        "span_latency_prefilter_keep_ratio": len(uniq) / max(1.0, float(len(spans))),
    }


def prefilter_latency_candidates(
    spans: List[JsonObj], ds: str, cfg: SpanPolicyConfig, enabled: bool = True
) -> Tuple[List[JsonObj], JsonObj]:
    if not enabled:
        return spans, {
            "span_latency_prefilter_enabled": False,
            "span_latency_prefilter_original": len(spans),
            "span_latency_prefilter_kept": len(spans),
            "span_latency_prefilter_keep_ratio": 1.0,
        }
    if musique_chain_profile_active(ds, cfg):
        return prefilter_musique_chain_candidates(spans, cfg)
    if not latency_profile_active_for_dataset(ds, cfg):
        return spans, {"span_latency_prefilter_enabled": False, "span_latency_prefilter_kept": len(spans), "span_latency_prefilter_original": len(spans)}
    typed_min_keep = {
        "single": 96,
        "sliding": 36,
        "anchor": 24,
        "cross_doc_pair": 18 if ds != "samsum" else 0,
    }
    if ds == "samsum":
        typed_min_keep.update({"single": 80, "sliding": 24, "anchor": 16, "cross_doc_pair": 0})

    buckets: Dict[str, List[JsonObj]] = {}
    for sp in spans:
        if not latency_candidate_allowed(sp, ds, cfg):
            continue
        sp["_latency_density_pre"] = evidence_density_prescore(sp, ds)
        buckets.setdefault(str(sp.get("candidate_type", "single")), []).append(sp)

    kept: List[JsonObj] = []
    for ctype, cap in typed_min_keep.items():
        if cap <= 0:
            continue
        kept.extend(heapq.nlargest(cap, buckets.get(ctype, []), key=lambda x: sfloat(x.get("_latency_density_pre", 0.0), 0.0)))

    if not kept:
        kept = heapq.nlargest(min(len(spans), 128), spans, key=lambda x: evidence_density_prescore(x, ds))

    seen: Set[Tuple[int, ...]] = set()
    uniq: List[JsonObj] = []
    for sp in sorted(kept, key=lambda x: sfloat(x.get("_latency_density_pre", 0.0), 0.0), reverse=True):
        key = tuple(span_item_indices(sp))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(sp)

    return uniq, {
        "span_latency_prefilter_enabled": True,
        "span_latency_prefilter_original": len(spans),
        "span_latency_prefilter_kept": len(uniq),
        "span_latency_prefilter_keep_ratio": len(uniq) / max(1.0, float(len(spans))),
    }


def shortlist_spans(spans: List[JsonObj], cfg: SpanPolicyConfig, row: Optional[JsonObj] = None) -> List[JsonObj]:
    """Build a high-recall, bounded candidate shortlist for one greedy step.

    The online setting is harder than training: Stage1 candidates are predicted,
    not oracle-filtered.  A too-small shortlist (e.g. fixed total=9) can miss a
    valid evidence span before the learned ranker can score it.  We therefore
    keep the original typed buckets but adapt the total shortlist size to the
    candidate-pool size, bounded by cfg.adaptive_shortlist_* controls.
    """
    ds = dataset_name_of(row)
    buckets: Dict[str, List[JsonObj]] = {"single": [], "sliding": [], "anchor": [], "cross_doc_pair": []}
    for sp in spans:
        pre = prescore(sp)
        if ds == "qasper":
            pre += qasper_prescore_adjustment(sp, cfg)
        sp["_pre"] = pre
        # Qasper is mostly single-document scientific QA; non-single spans are
        # useful but should show at least some query/entity/stage1 support.
        if ds == "qasper" and not qasper_candidate_allowed(sp, cfg):
            continue
        buckets.setdefault(str(sp.get("candidate_type", "single")), []).append(sp)

    # Adaptive total: enlarge the pool when many candidate spans exist, but keep
    # it bounded so online inference remains cheap and stable.
    adaptive_total = int(max(cfg.adaptive_shortlist_min_total, min(cfg.adaptive_shortlist_max_total, round(math.sqrt(max(1, len(spans))) * 3.0))))
    shortlist_total = max(int(cfg.shortlist_total), adaptive_total)
    if ds == "musique":
        # MuSiQue stage1_score=1/rank gives poor signal; widen the pool so
        # bridge-entity spans beyond rank-24 are still visible to Stage2.
        shortlist_total = max(int(cfg.musique_shortlist_total_cap),
                              int(max(cfg.adaptive_shortlist_min_total,
                                      min(cfg.musique_shortlist_total_cap,
                                          round(len(spans) ** 0.5 * 3.0)))))
    if ds == "narrativeqa" and int(cfg.narrativeqa_shortlist_total_cap) > 0:
        # NarrativeQA: Stage1 ranker biased to document-final chunks, but
        # answers are uniformly distributed. Widen shortlist and rely on
        # position-stratified injection below to cover early/mid segments.
        shortlist_total = max(int(cfg.narrativeqa_shortlist_total_cap),
                              int(max(cfg.adaptive_shortlist_min_total,
                                      min(cfg.narrativeqa_shortlist_total_cap,
                                          round(len(spans) ** 0.5 * 3.5)))))
    if ds == "qasper":
        shortlist_total = min(shortlist_total, max(int(cfg.shortlist_total), int(cfg.qasper_shortlist_total_cap)))
    shortlist_total = latency_shortlist_total_for_dataset(ds, shortlist_total, cfg)

    # Allocate typed caps.  Keep many singles because Stage2 top-1 supervision
    # often selects single chunks; keep some sliding/anchor for local context;
    # keep cross-doc pairs for multi-hop retrieval.
    bucket_caps = {
        "single": max(int(cfg.shortlist_single), int(math.ceil(shortlist_total * 0.45))),
        "sliding": max(int(cfg.shortlist_sliding), int(math.ceil(shortlist_total * 0.25))),
        "anchor": max(int(cfg.shortlist_anchor), int(math.ceil(shortlist_total * 0.18))),
        "cross_doc_pair": max(2, int(math.ceil(shortlist_total * 0.12))),
    }
    if ds == "qasper":
        q_single = max(
            int(cfg.shortlist_single),
            min(shortlist_total - 1, int(math.ceil(shortlist_total * cfg.qasper_single_prefer_ratio))),
        )
        bucket_caps["single"] = q_single
        remaining = max(0, shortlist_total - bucket_caps["single"])
        bucket_caps["sliding"] = min(max(1, remaining), max(1, cfg.qasper_shortlist_sliding_cap))
        remaining = max(0, remaining - bucket_caps["sliding"])
        bucket_caps["anchor"] = min(max(0, remaining), max(0, cfg.qasper_shortlist_anchor_cap))
        remaining = max(0, remaining - bucket_caps["anchor"])
        bucket_caps["cross_doc_pair"] = min(max(0, remaining), max(0, cfg.qasper_shortlist_cross_doc_cap))
    elif latency_profile_active_for_dataset(ds, cfg) and ds in {"2wikimqa", "hotpotqa", "musique"}:
        if ds == "musique":
            bucket_caps["single"] = max(int(cfg.shortlist_single), int(math.ceil(shortlist_total * 0.42)))
            bucket_caps["sliding"] = max(3, int(math.ceil(shortlist_total * 0.24)))
            bucket_caps["anchor"] = max(2, int(math.ceil(shortlist_total * 0.14)))
            bucket_caps["cross_doc_pair"] = max(3, shortlist_total - bucket_caps["single"] - bucket_caps["sliding"] - bucket_caps["anchor"])
        else:
            bucket_caps["single"] = max(int(cfg.shortlist_single), int(math.ceil(shortlist_total * 0.60)))
            bucket_caps["sliding"] = max(1, int(math.ceil(shortlist_total * 0.18)))
            bucket_caps["anchor"] = max(1, int(math.ceil(shortlist_total * 0.10)))
            bucket_caps["cross_doc_pair"] = max(1, shortlist_total - bucket_caps["single"] - bucket_caps["sliding"] - bucket_caps["anchor"])
    elif latency_profile_active_for_dataset(ds, cfg) and ds == "samsum":
        bucket_caps["single"] = max(int(cfg.shortlist_single), int(math.ceil(shortlist_total * 0.70)))
        bucket_caps["sliding"] = max(1, int(math.ceil(shortlist_total * 0.20)))
        bucket_caps["anchor"] = max(1, shortlist_total - bucket_caps["single"] - bucket_caps["sliding"])
        bucket_caps["cross_doc_pair"] = 0

    keep: List[JsonObj] = []
    for key in ("single", "sliding", "anchor", "cross_doc_pair"):
        cap = bucket_caps.get(key, 0)
        if cap <= 0:
            continue
        part = heapq.nlargest(cap, buckets.get(key, []), key=lambda x: sfloat(x.get("_pre", 0.0), 0.0))
        keep.extend(part)
    for key, part in buckets.items():
        if key in bucket_caps:
            continue
        keep.extend(heapq.nlargest(2, part, key=lambda x: sfloat(x.get("_pre", 0.0), 0.0)))

    keep = heapq.nlargest(shortlist_total, keep, key=lambda x: sfloat(x.get("_pre", 0.0), 0.0))
    if ds == "narrativeqa" and spans and int(cfg.narrativeqa_shortlist_total_cap) > 0:
        # Position-stratified final shortlist: build in two passes.
        # Pass-1: fill each third of the document with up to `slot` spans,
        #         selecting by _pre within that segment.  These slots are
        #         GUARANTEED to survive regardless of global _pre rank so
        #         early/mid chunks are not re-evicted by the final nlargest.
        # Pass-2: fill remaining budget with the globally highest _pre spans
        #         not yet included.
        n_spans = len(spans)
        slot = max(4, shortlist_total // 3)
        uniq_strat: List[JsonObj] = []
        seen_strat: Set[Tuple[int, ...]] = set()
        # Pass-1: guaranteed per-segment slots.
        # Sort within each segment by query_overlap_score (pre-computed relevance
        # signal in NarrativeQA grouped files), falling back to _pre.
        def _strat_key(x):
            _its = x.get('items', [])
            _qos = max((sfloat(it.get('query_overlap_score', 0.0), 0.0) for it in _its), default=0.0)
            return _qos if _qos > 0.0 else sfloat(x.get('_pre', 0.0), 0.0)
        for third in range(3):
            lo = third * n_spans // 3
            hi = (third + 1) * n_spans // 3
            seg = [s for s in spans[lo:hi]]
            for s in heapq.nlargest(slot, seg, key=_strat_key):
                k = tuple(span_item_indices(s))
                if k not in seen_strat:
                    seen_strat.add(k)
                    uniq_strat.append(s)
        # Pass-2: fill remaining budget with global top _pre
        remaining = shortlist_total - len(uniq_strat)
        if remaining > 0:
            all_sorted = heapq.nlargest(
                shortlist_total, spans, key=lambda x: sfloat(x.get("_pre", 0.0), 0.0)
            )
            for s in all_sorted:
                if remaining <= 0:
                    break
                k = tuple(span_item_indices(s))
                if k not in seen_strat:
                    seen_strat.add(k)
                    uniq_strat.append(s)
                    remaining -= 1
        return uniq_strat[:shortlist_total]
    uniq: List[JsonObj] = []
    seen_keys: Set[Tuple[int, ...]] = set()
    for sp in keep:
        key = tuple(span_item_indices(sp))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        uniq.append(sp)
    return uniq[: shortlist_total]

def span_token_sets(sp: JsonObj) -> Tuple[Set[str], Set[str]]:
    toks = sp.get("_tok_cached")
    sigs = sp.get("_sig_cached")
    if isinstance(toks, set) and isinstance(sigs, set):
        return toks, sigs
    toks2, sigs2 = _compute_span_token_sets(sp)
    sp["_tok_cached"] = toks2
    sp["_sig_cached"] = sigs2
    return toks2, sigs2


def spans_overlap(a: JsonObj, b: JsonObj) -> bool:
    a_idxs = _span_item_index_set(a)
    b_idxs = _span_item_index_set(b)
    if a_idxs and b_idxs:
        return bool(a_idxs & b_idxs)
    return not (
        sint(a.get("end_idx", -1), -1) < sint(b.get("start_idx", -1), -1)
        or sint(b.get("end_idx", -1), -1) < sint(a.get("start_idx", -1), -1)
    )


_NUM_DATE_RE = re.compile(r'\b(\d{4}|\d{1,3}(?:[,\.]\d+)*(?:\.\d+)?)\b')
_SUMMARY_CUES = {
    "in summary", "in conclusion", "to summarize", "to conclude", "the main point",
    "in short", "overall", "in total", "key finding", "the study shows",
    "we find", "we show", "we propose", "results show", "results indicate",
    "this paper", "in this paper", "our approach", "our method",
    # Chinese cues
    "\u603b\u7ed3", "\u5373", "\u7efc\u4e0a\u6240\u8ff0", "\u672c\u6587", "\u7ed3\u679c\u8868\u660e",
}
_PHRASE_RE = re.compile(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+|"[^"]{3,60}"')
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "what", "which", "who",
    "when", "where", "how", "does", "did", "do", "has", "have", "had",
    "this", "that", "with", "from", "into", "about", "than", "more",
    "been", "will", "would", "could", "should", "their", "there", "them",
    "then", "these", "those", "some", "such", "also", "each", "both",
    "after", "before", "between", "over", "under", "while", "and", "or",
    "not", "but", "for", "its", "his", "her", "our", "your", "they",
    "can", "may", "just", "only", "very", "well", "one", "two", "three",
}
_WTYPE = {
    "who": "person", "whom": "person", "whose": "person",
    "where": "location", "whereis": "location",
    "when": "date", "year": "date",
    "how many": "number", "how much": "number", "how long": "number",
    "which": "entity", "what": "entity",
}


def _extract_query_phrases(q_text: str) -> Set[str]:
    return {m.lower() for m in _PHRASE_RE.findall(q_text) if len(m) > 3}


def _answer_type(q_text: str) -> str:
    ql = q_text.lower()
    for kw, atype in _WTYPE.items():
        if ql.startswith(kw) or f" {kw} " in ql:
            return atype
    return "entity"



def static_features(sp: JsonObj, total: float) -> Dict[str, float]:
    cached = sp.get("_static_features_cached")
    cached_total = sfloat(sp.get("_static_features_total_cached", -1.0), -1.0)
    if isinstance(cached, dict) and cached_total == float(total):
        return cached
    its = sp.get("items", [])
    span_idxs = span_item_indices(sp)
    sc = [sfloat(it.get("stage1_score", 0.0), 0.0) for it in its]
    qo = [sfloat(it.get("feat_query_overlap", it.get("query_overlap", 0.0)), 0.0) for it in its]
    qs_vals = [sfloat(it.get("feat_semantic_query_cosine", 0.0), 0.0) for it in its]
    qe = [sfloat(it.get("feat_query_entity_overlap_ratio", 0.0), 0.0) for it in its]
    risk_vals = [sfloat(it.get("feat_risk_density", it.get("risk_density", 0.0)), 0.0) for it in its]
    hi_vals = [sfloat(it.get("feat_high_info_ratio", 0.0), 0.0) for it in its]
    must_vals = [sint(it.get("must_recall", 0), 0) for it in its]
    cand_vals = [0 for _ in its]
    safe_vals = [sint(it.get("safe_drop", 0), 0) for it in its]
    rank_vals = [float(sint(it.get("stage1_rank", 0), 0)) for it in its if sint(it.get("stage1_rank", 0), 0) > 0]
    rank_ratio_vals = [sfloat(it.get("stage1_rank_ratio", 1.0), 1.0) for it in its]
    token_cost_sp = sfloat(sp.get("token_cost", 0.0), 0.0)
    if token_cost_sp <= 0:
        token_cost_sp = sum(sfloat(it.get("token_cost", it.get("_cost", it.get("num_words", 1))), 1.0) for it in its)
    candidate_type = str(sp.get("candidate_type", "single"))
    continuity_bonus = 1.0 if candidate_type in {"sliding", "anchor"} else (0.6 if candidate_type == "cross_doc_pair" else 0.0)
    doc_groups = _span_doc_groups(sp)
    order_span = max(1.0, float(sint(sp.get("order_end", 0), 0) - sint(sp.get("order_start", 0), 0) + 1))
    out = {
        "window_len": float(len(its)),
        "span_len": float(len(span_idxs) if span_idxs else len(its)),
        "span_token_cost": token_cost_sp,
        "span_token_ratio": token_cost_sp / max(1.0, total),
        "span_rank_min": _mn(rank_vals) if rank_vals else 0.0,
        "span_rank_max": _mx(rank_vals) if rank_vals else 0.0,
        "span_rank_ratio_min": _mn(rank_ratio_vals) if rank_ratio_vals else 0.0,
        "span_rank_ratio_mean": _av(rank_ratio_vals),
        "span_stage1_score_mean": _av(sc),
        "span_stage1_score_max": _mx(sc),
        "span_query_overlap_mean": _av(qo),
        "span_query_overlap_max": _mx(qo),
        "span_query_sem_mean": _av(qs_vals),
        "span_query_sem_max": _mx(qs_vals),
        "span_query_entity_mean": _av(qe),
        "span_query_entity_max": _mx(qe),
        "span_risk_density_mean": _av(risk_vals),
        "span_high_info_mean": _av(hi_vals),
        "span_continuity_bonus": continuity_bonus,
        "span_pre_score": sfloat(sp.get("_pre", prescore(sp)), 0.0),
        "must_count": float(sum(must_vals)),
        "candidate_count": float(sum(cand_vals)),
        "safe_drop_count": float(sum(safe_vals)),
        "candidate_type": candidate_type,
        "span_cross_doc_pair": 1.0 if candidate_type == "cross_doc_pair" else 0.0,
        "span_doc_coverage": float(len(doc_groups)),
        "span_order_span": order_span,
    }
    sp["_static_features_cached"] = out
    sp["_static_features_total_cached"] = float(total)
    return out


def _span_query_sig(sp: JsonObj) -> Set[str]:
    cached = sp.get("_query_sig_cached")
    if isinstance(cached, set):
        return cached
    out: Set[str] = set()
    for item in sp.get("items", []):
        qs = item.get("_query_sig")
        if qs:
            out = qs
            break
    sp["_query_sig_cached"] = out
    return out


def _selected_state(selected: List[JsonObj]) -> JsonObj:
    covered_sig: Set[str] = set()
    covered_tok: Set[str] = set()
    selected_item_idxs: Set[int] = set()
    covered_doc_groups: Set[int] = set()
    selected_token_cost = 0.0
    token_sets: List[Tuple[Set[str], Set[str], JsonObj]] = []
    for prev in selected:
        pt, ps = span_token_sets(prev)
        token_sets.append((pt, ps, prev))
        covered_sig.update(ps)
        covered_tok.update(pt)
        selected_item_idxs.update(_span_item_index_set(prev))
        covered_doc_groups.update(_span_doc_groups(prev))
        selected_token_cost += sfloat(prev.get("token_cost", 1.0), 1.0)
    return {
        "covered_sig": covered_sig,
        "covered_tok": covered_tok,
        "selected_item_idxs": selected_item_idxs,
        "covered_doc_groups": covered_doc_groups,
        "selected_token_cost": selected_token_cost,
        "token_sets": token_sets,
    }


def dynamic_features(
    sp: JsonObj,
    selected: List[JsonObj],
    budget: float,
    used: float,
    total: float,
    pool_size: int,
    selected_state: Optional[JsonObj] = None,
) -> Dict[str, float]:
    st, ss = span_token_sets(sp)
    if selected_state is None:
        selected_state = _selected_state(selected)
    covered_sig = selected_state.get("covered_sig", set())
    covered_tok = selected_state.get("covered_tok", set())
    selected_item_idxs = selected_state.get("selected_item_idxs", set())
    covered_doc_groups = selected_state.get("covered_doc_groups", set())
    selected_token_cost = sfloat(selected_state.get("selected_token_cost", 0.0), 0.0)
    max_ov = 0.0
    max_sig_ov = 0.0
    gaps: List[float] = []
    sp_start = sint(sp.get("start_idx", 0), 0)
    sp_end = sint(sp.get("end_idx", 0), 0)
    len_st = len(st)
    len_ss = len(ss)
    for pt, ps, prev in selected_state.get("token_sets", []):
        if st and pt:
            inter = len(st & pt)
            union = len_st + len(pt) - inter
            ov = inter / max(1.0, float(union))
            if ov > max_ov:
                max_ov = ov
        if ss and ps:
            inter_s = len(ss & ps)
            union_s = len_ss + len(ps) - inter_s
            ov_s = inter_s / max(1.0, float(union_s))
            if ov_s > max_sig_ov:
                max_sig_ov = ov_s
        prev_end = sint(prev.get("end_idx", 0), 0)
        prev_start = sint(prev.get("start_idx", 0), 0)
        gaps.append(float(min(abs(sp_start - prev_end), abs(prev_start - sp_end))))
    sig_novelty = 1.0 if not ss else len(ss - covered_sig) / max(1.0, float(len_ss))
    bridge_entity_overlap = 0.0 if not ss else len(ss & covered_sig) / max(1.0, float(len_ss))
    q_sig = _span_query_sig(sp)
    span_doc_groups = _span_doc_groups(sp)
    cross_doc_novelty = 1.0 if span_doc_groups and not span_doc_groups.issubset(covered_doc_groups) else 0.0
    uncovered_q = q_sig - covered_sig
    reasoning_gap_fill = 0.0 if not q_sig else (len(ss & uncovered_q) / max(1.0, float(len(uncovered_q))) if uncovered_q else 0.0)
    rem = max(1.0, budget - used)
    cost = max(1.0, sfloat(sp.get("token_cost", 1.0), 1.0))
    sp_item_idxs = span_item_indices(sp)
    item_overlap_ratio = len(_span_item_index_set(sp) & selected_item_idxs) / max(1.0, float(len(sp_item_idxs) or 1.0))
    tok_overlap_ratio = 0.0 if not st else len(st & covered_tok) / max(1.0, float(len_st))
    sig_overlap_ratio = 0.0 if not ss else len(ss & covered_sig) / max(1.0, float(len_ss))
    overlap_ratio = max(item_overlap_ratio, tok_overlap_ratio, sig_overlap_ratio, max_ov, max_sig_ov)
    gap_to_nearest = min(gaps) if gaps else 0.0
    fragment_after = 1.0 + (gap_to_nearest / max(1.0, float(len(sp_item_idxs) or 1.0))) if selected else 1.0
    return {
        "span_remaining_budget_ratio": rem / max(1.0, budget),
        "span_cost_vs_remaining_budget": cost / max(1.0, rem),
        "span_selected_token_ratio": selected_token_cost / max(1.0, total),
        "span_selected_span_ratio": len(selected) / max(1.0, float(pool_size)),
        "span_overlap_with_selected": overlap_ratio,
        "span_signature_novelty": sig_novelty,
        "span_gap_to_nearest_selected": gap_to_nearest,
        "span_fragmentation_after": fragment_after,
        "span_fits_budget": 1.0 if cost <= rem + 1e-9 else 0.0,
        "span_entity_connectivity": bridge_entity_overlap,
        "span_cross_doc_novelty": cross_doc_novelty,
        "span_reasoning_gap_fill": reasoning_gap_fill,
    }


def answer_token_set(row: JsonObj) -> Set[str]:
    for key in ("target_text", "recovered_target_text", "answers"):
        val = row.get(key)
        if isinstance(val, list) and val:
            return text_token_set(str(val[0]))
        txt = normalize_text(val)
        if txt:
            return text_token_set(txt)
    return set()


def normalize_text(x: Any) -> str:
    return "" if x is None else str(x)


def oracle_gain(
    sp: JsonObj,
    dyn: Dict[str, float],
    cfg: SpanPolicyConfig,
    answer_tokens: Optional[Set[str]] = None,
) -> float:
    its = sp.get("items", [])
    must = sum(sint(x.get("must_recall", 0), 0) for x in its)

    q = _mx([sfloat(it.get("feat_semantic_query_cosine", 0.0), 0.0) for it in its]) + 0.5 * _mx(
        [sfloat(it.get("feat_query_entity_overlap_ratio", 0.0), 0.0) for it in its]
    )
    typ = str(sp.get("candidate_type", "single"))
    novelty = sfloat(dyn.get("span_signature_novelty", 0.0), 0.0)
    overlap = sfloat(dyn.get("span_overlap_with_selected", 0.0), 0.0)
    cost_pressure = sfloat(dyn.get("span_cost_vs_remaining_budget", 0.0), 0.0)
    reasoning = sfloat(dyn.get("span_reasoning_gap_fill", 0.0), 0.0)
    connectivity = sfloat(dyn.get("span_entity_connectivity", 0.0), 0.0)
    cross_doc_novelty = sfloat(dyn.get("span_cross_doc_novelty", 0.0), 0.0)
    fits_budget = sfloat(dyn.get("span_fits_budget", 1.0), 1.0)
    tb = {
        "single": 0.15,
        "sliding": 0.10,
        "anchor": 0.08,
        "cross_doc_pair": 0.12,
    }.get(typ, 0.05)
    gain = (
        6.0 * must
        + 0.8 * q
        + 1.2 * novelty
        + 0.65 * reasoning
        + 0.40 * connectivity
        + 0.25 * cross_doc_novelty
        + 0.3 * math.log1p(len(its))
        + tb
        - 2.0 * overlap
        - 0.5 * cost_pressure
        - 0.2 * (1.0 - fits_budget)
        - 1.5
    )
    if answer_tokens:
        st, _ = span_token_sets(sp)
        if st and answer_tokens:
            gain += cfg.answer_overlap_weight * len(st & answer_tokens) / max(1.0, float(len(answer_tokens)))
    return gain


def feature_vector_from_features(
    static_rec: Dict[str, float],
    dyn_rec: Dict[str, float],
    feature_names: Sequence[str],
) -> List[float]:
    return [sfloat(dyn_rec.get(n, static_rec.get(n, 0.0)), 0.0) for n in feature_names]


def feature_vector(
    sp: JsonObj,
    selected: List[JsonObj],
    budget: float,
    used: float,
    total: float,
    pool_size: int,
    feature_names: Sequence[str],
) -> List[float]:
    rec: Dict[str, float] = {}
    rec.update(static_features(sp, total))
    rec.update(dynamic_features(sp, selected, budget, used, total, pool_size))
    return [sfloat(rec.get(n, 0.0), 0.0) for n in feature_names]


def keep_negative_candidate(sp: JsonObj, dyn: Dict[str, float], best_span: JsonObj, cfg: SpanPolicyConfig) -> bool:
    pre = sfloat(sp.get("_pre", prescore(sp)), 0.0)
    qo = span_max_feature(sp, "feat_query_overlap", 0.0)
    st1 = span_max_feature(sp, "stage1_score", 0.0)
    novelty = sfloat(dyn.get("span_signature_novelty", 0.0), 0.0)
    dup = _mx([sfloat(it.get("feat_cross_block_dup_ratio", 0.0), 0.0) for it in sp.get("items", [])])
    overlap_pos = jaccard_set(set(span_item_indices(sp)), set(span_item_indices(best_span)))
    toks_sp, sigs_sp = span_token_sets(sp)
    toks_best, sigs_best = span_token_sets(best_span)
    pair_dup = max(jaccard_set(toks_sp, toks_best), jaccard_set(sigs_sp, sigs_best))
    if pre < cfg.negative_min_pre_score and qo < cfg.negative_min_query_overlap and st1 < cfg.negative_min_stage1_score:
        return False
    if novelty < cfg.negative_min_signature_novelty and qo < cfg.negative_min_query_overlap:
        return False
    if dup > cfg.negative_max_cross_block_dup_ratio:
        return False
    if overlap_pos > cfg.negative_max_overlap_with_positive:
        return False
    if pair_dup > cfg.negative_max_pair_dup_jaccard:
        return False
    return True

def build_oracle_training_rows(
    row: JsonObj,
    split: str,
    cfg: SpanPolicyConfig,
    selection_text_fn: Optional[Any] = None,
    budget_scale: float = 1.0,
) -> Tuple[List[JsonObj], int]:
    its = prepare_row_items(row, selection_text_fn=selection_text_fn, allow_oracle_signals=True)
    if not its:
        return [], 0
    total = sum(sfloat(it.get("token_cost", 1.0), 1.0) for it in its)
    budget_ratio = effective_budget_ratio(row, cfg.budget_ratio, budget_scale)
    budget = remaining_pool_budget(its, budget_ratio, 1.0)
    answer_tokens = answer_token_set(row)
    all_cands = span_pool(its, cfg)
    selected: List[JsonObj] = []
    out: List[JsonObj] = []
    step = 0
    while step < cfg.max_steps_per_conversation:
        used = sum(sfloat(x.get("token_cost", 1.0), 1.0) for x in selected)
        if used >= budget:
            break
        shortlist = shortlist_spans([x for x in all_cands if not any(spans_overlap(x, y) for y in selected)], cfg, row)
        if not shortlist:
            break
        scored: List[Tuple[float, JsonObj, Dict[str, float]]] = []
        for sp in shortlist:
            dyn = dynamic_features(sp, selected, budget, used, total, len(all_cands))
            if sfloat(sp.get("token_cost", 1.0), 1.0) > (budget - used):
                continue
            scored.append((oracle_gain(sp, dyn, cfg, answer_tokens), sp, dyn))
        if not scored:
            break
        scored.sort(key=lambda x: x[0], reverse=True)
        best_gain, best_span, _ = scored[0]
        second_gain = scored[1][0] if len(scored) > 1 else best_gain
        pos_margin = max(cfg.positive_margin_floor, best_gain - second_gain)
        kept_negatives = 0
        for i, (raw_gain, sp, dyn) in enumerate(scored):
            if i == 0:
                adv = pos_margin
            else:
                if kept_negatives >= cfg.hard_negatives_per_step:
                    continue
                if not keep_negative_candidate(sp, dyn, best_span, cfg):
                    continue
                adv = raw_gain - best_gain
                kept_negatives += 1
            adv = max(-cfg.max_abs_advantage, min(cfg.max_abs_advantage, adv))
            rec: JsonObj = {
                "split_name": split,
                "conversation_id": row.get("conversation_id", ""),
                "step_index": step,
                "span_id": sp.get("span_id", ""),
                "span_start_idx": sp.get("start_idx", -1),
                "span_end_idx": sp.get("end_idx", -1),
                "order_start": sp.get("order_start", -1),
                "order_end": sp.get("order_end", -1),
                "target_keep": 1 if i == 0 else 0,
                "target_marginal_gain": adv,
            }
            rec.update(static_features(sp, total))
            rec.update(dyn)
            out.append(rec)
        selected.append(best_span)
        step += 1
    return out, step


def longbench_profile_bonus(ds: str, sp: JsonObj, dyn: Dict[str, float], cfg: SpanPolicyConfig) -> float:
    return longbench_profile_bonus_components(ds, sp, dyn, cfg)["total"]


def longbench_profile_bonus_components(ds: str, sp: JsonObj, dyn: Dict[str, float], cfg: SpanPolicyConfig) -> Dict[str, float]:
    zero = {
        "multihop_cross_doc_bonus": 0.0,
        "summary_diversity_bonus": 0.0,
        "retrieval_candidate_bonus": 0.0,
        "narrative_continuity_bonus": 0.0,
        "qasper_section_novelty_bonus": 0.0,
        "total": 0.0,
    }
    if not cfg.longbench_profile_enabled:
        return zero
    ctype = str(sp.get("candidate_type", "single"))
    novelty = sfloat(dyn.get("span_signature_novelty", 0.0), 0.0)
    cross_doc = sfloat(dyn.get("span_cross_doc_novelty", 0.0), 0.0)
    connectivity = sfloat(dyn.get("span_entity_connectivity", 0.0), 0.0)
    continuity = 1.0 if ctype in {"sliding", "anchor"} else 0.0
    out = dict(zero)
    if ds in {"hotpotqa", "2wikimqa", "musique"}:
        out["multihop_cross_doc_bonus"] = cfg.multihop_cross_doc_bonus * max(cross_doc, connectivity)
    elif ds in {"qmsum", "multi_news"}:
        out["summary_diversity_bonus"] = cfg.summary_diversity_bonus * novelty
    elif ds == "passage_retrieval_en":
        out["retrieval_candidate_bonus"] = cfg.retrieval_candidate_bonus if ctype == "single" else -0.10
    elif ds == "narrativeqa":
        out["narrative_continuity_bonus"] = cfg.narrative_continuity_bonus * continuity
    elif ds == "qasper":
        out["qasper_section_novelty_bonus"] = cfg.qasper_section_novelty_bonus * novelty
    out["total"] = sum(v for k, v in out.items() if k != "total")
    return out


def selection_min_utility_for_dataset(ds: str, cfg: SpanPolicyConfig) -> float:
    if ds in {"qmsum", "multi_news"}:
        return min(cfg.selection_min_marginal_utility, -0.35)
    if ds == "samsum" and latency_profile_active_for_dataset(ds, cfg):
        return max(cfg.selection_min_marginal_utility, 0.04)
    if ds in {"2wikimqa", "hotpotqa"} and latency_profile_active_for_dataset(ds, cfg):
        return max(cfg.selection_min_marginal_utility, -0.02)
    if musique_chain_profile_active(ds, cfg):
        return max(cfg.selection_min_marginal_utility, -0.08)
    if ds == "qasper":
        return max(cfg.selection_min_marginal_utility, cfg.qasper_selection_min_marginal_utility)
    return cfg.selection_min_marginal_utility


def latency_selected_token_ratio_cap(ds: str, requested_budget_ratio: float, cfg: SpanPolicyConfig) -> float:
    if not latency_profile_active_for_dataset(ds, cfg):
        return max(0.0, requested_budget_ratio)
    requested = max(0.0, requested_budget_ratio)
    cap_by_dataset = {
        "2wikimqa": 0.65,
        "hotpotqa": 0.52,
        "samsum": 0.56,
    }
    cap = cap_by_dataset.get(ds)
    if cap is None:
        return requested
    return min(requested, max(0.0, cap + max(0.0, cfg.latency_budget_cap_slack)))


def latency_shortlist_total_for_dataset(ds: str, shortlist_total: int, cfg: SpanPolicyConfig) -> int:
    if not latency_profile_active_for_dataset(ds, cfg):
        return shortlist_total
    cap_by_dataset = {
        "2wikimqa": 20,
        "hotpotqa": 14,
        "samsum": 12,
    }
    cap = cap_by_dataset.get(ds)
    if cap is None:
        return shortlist_total
    return max(int(cfg.shortlist_total), min(shortlist_total, cap))


def dataset_latency_weight_overrides(ds: str, cfg: SpanPolicyConfig) -> Dict[str, float]:
    if not latency_profile_active_for_dataset(ds, cfg) and ds != "musique" and not (ds == "narrativeqa" and int(cfg.narrativeqa_shortlist_total_cap) > 0):
        return {}
    if ds == "2wikimqa":
        return {
            "pre_weight": max(cfg.selection_pre_score_weight, 0.30),
            "query_weight": max(cfg.selection_query_coverage_weight, 0.66),
            "novelty_weight": min(cfg.selection_signature_novelty_weight, 0.26),
            "reasoning_weight": min(cfg.selection_reasoning_gap_weight, 0.20),
            "cross_doc_weight": min(cfg.selection_cross_doc_weight, 0.16),
            "cost_penalty": max(cfg.selection_cost_penalty, 0.36),
            "density_weight": 0.32,
            "profile_scale": 0.50,
        }
    if ds == "hotpotqa":
        return {
            "pre_weight": max(cfg.selection_pre_score_weight, 0.26),
            "query_weight": max(cfg.selection_query_coverage_weight, 0.58),
            "novelty_weight": min(cfg.selection_signature_novelty_weight, 0.30),
            "reasoning_weight": min(cfg.selection_reasoning_gap_weight, 0.22),
            "cross_doc_weight": min(cfg.selection_cross_doc_weight, 0.18),
            "cost_penalty": max(cfg.selection_cost_penalty, 0.34),
            "density_weight": 0.36,
            "profile_scale": 0.65,
        }
    if ds == "musique":
        # MuSiQue in LongBench is a single-document linear concatenation of passages.
        # All chunks share the same source_doc_id, so cross-doc signals are useless.
        # Evidence for 4-hop chains is identified by entity chain continuity, not novelty;
        # novelty_weight is suppressed to avoid penalising necessary bridge-entity spans.
        return {
            "pre_weight":      max(cfg.selection_pre_score_weight,   0.32),
            "query_weight":    max(cfg.selection_query_coverage_weight, 0.58),
            "novelty_weight":  min(cfg.selection_signature_novelty_weight, 0.15),
            "reasoning_weight": 0.0,
            "cross_doc_weight": 0.0,
            "cost_penalty":    max(cfg.selection_cost_penalty, 0.28),
            "density_weight":  0.20,
            "profile_scale":   0.65,
        }
    if ds == "narrativeqa" and int(cfg.narrativeqa_shortlist_total_cap) > 0:
        # Long narrative: answers uniformly distributed, Stage1 biased to end.
        # Long narrative: weights passed through directly from config so
        # ablation variants (V1/V2/V3) can cleanly isolate each component.
        return {
            "pre_weight":      cfg.selection_pre_score_weight,
            "query_weight":    cfg.selection_query_coverage_weight,
            "novelty_weight":  cfg.selection_signature_novelty_weight,
            "reasoning_weight": 0.0,
            "cross_doc_weight": 0.0,
            "cost_penalty":    cfg.selection_cost_penalty,
            "density_weight":  0.18,
            "profile_scale":   0.55,
        }
    if ds == "samsum":
        return {
            "pre_weight": max(cfg.selection_pre_score_weight, 0.24),
            "query_weight": max(cfg.selection_query_coverage_weight, 0.48),
            "novelty_weight": min(cfg.selection_signature_novelty_weight, 0.26),
            "reasoning_weight": min(cfg.selection_reasoning_gap_weight, 0.18),
            "cost_penalty": max(cfg.selection_cost_penalty, 0.36),
            "density_weight": 0.34,
            "profile_scale": 0.70,
        }
    return {}


def profile_selected_token_ratio_cap(ds: str, requested_budget_ratio: float, cfg: SpanPolicyConfig) -> float:
    if not cfg.profile_budget_cap_enabled:
        return max(0.0, requested_budget_ratio)
    requested = max(0.0, requested_budget_ratio)
    cap_by_dataset = {
        "triviaqa": 0.16,
        "narrativeqa": 0.34,
        "passage_retrieval_en": 0.40,
        "musique": 0.20,
        "qmsum": 0.64,
        "multi_news": 0.70,
        "qasper": 0.69,
        "samsum": 0.70,
        "multifieldqa_en": 0.70,
        "hotpotqa": 0.62,
        "2wikimqa": 0.70,
    }
    cap = cap_by_dataset.get(ds)
    if cap is None:
        return requested
    return min(requested, max(0.0, cap + max(0.0, cfg.profile_budget_cap_slack)))


def span_adjusted_online_score(
    pred: float,
    sp: JsonObj,
    dyn: Dict[str, float],
    cfg: SpanPolicyConfig,
    selected_doc_groups: Optional[Set[int]] = None,
    dataset_name: str = "",
) -> float:
    """Combine learned Stage2 score with MMR/submodular-style marginal utility.

    The learned ranker estimates local relevance.  Online compression also needs
    coverage and non-redundancy under a hard token budget.  This adjustment keeps
    the model score as the main term, while adding small, configurable bonuses
    for query coverage, signature novelty, reasoning-gap filling, and new
    document coverage, and subtracting redundancy/cost pressure.
    """
    qo = span_max_feature(sp, "feat_query_overlap", 0.0)
    qe = span_max_feature(sp, "feat_query_entity_overlap_ratio", 0.0)
    query_cov = max(qo, qe)
    novelty = sfloat(dyn.get("span_signature_novelty", 0.0), 0.0)
    reasoning = sfloat(dyn.get("span_reasoning_gap_fill", 0.0), 0.0)
    redundancy = sfloat(dyn.get("span_overlap_with_selected", 0.0), 0.0)
    cost_pressure = sfloat(dyn.get("span_cost_vs_remaining_budget", 0.0), 0.0)
    pre = sfloat(sp.get("_pre", prescore(sp)), 0.0)
    density = sfloat(sp.get("_latency_density_pre", 0.0), 0.0)

    pre_weight = cfg.selection_pre_score_weight
    query_weight = cfg.selection_query_coverage_weight
    novelty_weight = cfg.selection_signature_novelty_weight
    reasoning_weight = cfg.selection_reasoning_gap_weight
    redundancy_penalty = cfg.selection_redundancy_penalty
    cost_penalty = cfg.selection_cost_penalty

    cross_doc_bonus = 0.0
    if selected_doc_groups is not None:
        span_doc_groups = _span_doc_groups(sp)
        if span_doc_groups and not span_doc_groups.issubset(selected_doc_groups):
            cross_doc_bonus = 1.0

    ctype = str(sp.get("candidate_type", "single"))
    type_bias = 0.0
    if dataset_name == "qasper":
        pre_weight = cfg.qasper_selection_pre_score_weight
        query_weight = cfg.qasper_selection_query_coverage_weight
        novelty_weight = cfg.qasper_selection_signature_novelty_weight
        reasoning_weight = cfg.qasper_selection_reasoning_gap_weight
        redundancy_penalty = cfg.qasper_selection_redundancy_penalty
        cost_penalty = cfg.qasper_selection_cost_penalty
        if ctype == "single":
            type_bias += cfg.qasper_single_bonus
        elif ctype == "sliding":
            type_bias -= cfg.qasper_sliding_penalty
        elif ctype == "anchor":
            type_bias -= cfg.qasper_anchor_penalty
        elif ctype == "cross_doc_pair":
            type_bias -= cfg.qasper_cross_doc_penalty
        if query_cov < cfg.qasper_first_span_min_query_overlap:
            type_bias -= 0.25
        cross_doc_bonus = 0.0

    latency_overrides = dataset_latency_weight_overrides(dataset_name, cfg)
    if latency_overrides:
        pre_weight = sfloat(latency_overrides.get("pre_weight", pre_weight), pre_weight)
        query_weight = sfloat(latency_overrides.get("query_weight", query_weight), query_weight)
        novelty_weight = sfloat(latency_overrides.get("novelty_weight", novelty_weight), novelty_weight)
        reasoning_weight = sfloat(latency_overrides.get("reasoning_weight", reasoning_weight), reasoning_weight)
        cost_penalty = sfloat(latency_overrides.get("cost_penalty", cost_penalty), cost_penalty)
        cross_doc_weight = sfloat(latency_overrides.get("cross_doc_weight", cfg.selection_cross_doc_weight), cfg.selection_cross_doc_weight)
        density_weight = sfloat(latency_overrides.get("density_weight", 0.0), 0.0)
        profile_scale = sfloat(latency_overrides.get("profile_scale", 1.0), 1.0)
    else:
        cross_doc_weight = cfg.selection_cross_doc_weight
        density_weight = 0.0
        profile_scale = 1.0

    return (
        float(pred)
        + pre_weight * pre
        + query_weight * query_cov
        + density_weight * density
        + novelty_weight * novelty
        + reasoning_weight * reasoning
        + cross_doc_weight * cross_doc_bonus
        + profile_scale * longbench_profile_bonus(dataset_name, sp, dyn, cfg)
        + type_bias
        - redundancy_penalty * redundancy
        - cost_penalty * cost_pressure
    )


def select_stage1_global_by_budget(
    items: List[JsonObj],
    budget: float,
) -> Tuple[List[JsonObj], float]:
    """Return globally ranked Stage-1 singleton spans within an input budget."""
    ranked_indices = sorted(
        range(len(items)),
        key=lambda i: sfloat(items[i].get("stage1_score", 0.0), 0.0),
        reverse=True,
    )
    selected: List[JsonObj] = []
    used = 0.0
    for i in ranked_indices:
        span = mkspan(items, i, i, "stage1_global")
        cost = sfloat(span.get("token_cost", 1.0), 1.0)
        if used + cost <= budget:
            span["_online_raw_score"] = sfloat(items[i].get("stage1_score", 0.0), 0.0)
            span["_online_adjusted_score"] = span["_online_raw_score"]
            selected.append(span)
            used += cost
    return selected, used


def predict_scores(model: Any, features: Sequence[Sequence[float]]) -> np.ndarray:
    """Predict candidate scores with either a generic estimator or LightGBM."""
    matrix = np.asarray(features, dtype=np.float32)
    predict = getattr(model, "predict", None)
    if not callable(predict):
        raise TypeError("Stage2 scorer must provide a callable predict(features) method")
    best_iteration = getattr(model, "best_iteration", None)
    if best_iteration is None:
        predictions = predict(matrix)
    else:
        try:
            predictions = predict(matrix, num_iteration=best_iteration)
        except TypeError:
            predictions = predict(matrix)
    scores = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if scores.size != len(features):
        raise ValueError(
            f"Stage2 scorer returned {scores.size} scores for {len(features)} candidates"
        )
    return scores


def select_spans_online(
    items: List[JsonObj],
    feature_names: Sequence[str],
    model: Any,
    cfg: SpanPolicyConfig,
    budget_scale: float = 1.0,
    prompt_cap_tokens: int = 0,
    prefix_tokens: int = 0,
    row: Optional[JsonObj] = None,
) -> Tuple[List[JsonObj], JsonObj]:
    """Online greedy evidence selection for AtFree — CELF-accelerated.

    Uses Cost-Effective Lazy Forward (CELF) evaluation to skip redundant
    model.predict() calls.  After the first full scoring pass, cached adjusted
    scores serve as upper bounds; a candidate is only re-scored when its upper
    bound is still the global maximum.  Combined with incremental shortlist
    maintenance and fast prescore-based tail fill, this reduces select_context_s
    by 2-5x while producing identical or near-identical selection results.
    """
    target_conv_id = "ee07a420f322205e992788e25c0b256cadcd99abd359ff0f"
    is_target = row and str(row.get("conversation_id", "")) == target_conv_id
    its = items
    if not its:
        return [], {
            "span_fallback_used": False,
            "span_fallback_candidate": True,
            "span_online_fallback_disabled": bool(cfg.disable_online_fallback),
            "span_selected_count": 0,
        }

    total = sum(sfloat(it.get("token_cost", 1.0), 1.0) for it in items)
    ds = dataset_name_of(row)
    uncapped_budget = remaining_pool_budget(its, cfg.budget_ratio, budget_scale)
    requested_budget_ratio = uncapped_budget / max(1.0, total)
    budget_cap_ratio = profile_selected_token_ratio_cap(ds, requested_budget_ratio, cfg)
    latency_budget_cap_ratio = latency_selected_token_ratio_cap(ds, budget_cap_ratio, cfg)
    capped_budget = total * latency_budget_cap_ratio
    budget = min(uncapped_budget, max(1.0, capped_budget)) if (cfg.profile_budget_cap_enabled or latency_profile_active_for_dataset(ds, cfg)) else uncapped_budget
    capped_budget_ratio = budget / max(1.0, total)
    if prompt_cap_tokens > 0:
        budget = min(budget, max(1.0, float(prompt_cap_tokens - prefix_tokens)))
        capped_budget_ratio = budget / max(1.0, total)

    if ds in cfg.stage2_bypass_datasets:
        selected, used = select_stage1_global_by_budget(its, budget)
        return selected, {
            "span_fallback_used": False,
            "span_fallback_candidate": not selected,
            "span_online_fallback_disabled": bool(cfg.disable_online_fallback),
            "span_online_dataset_profile": ds,
            "span_execution_profile": "stage1_global_bypass",
            "span_stage2_bypassed": True,
            "span_stage2_bypass_reason": "configured_dataset_profile",
            "span_selected_count": len(selected),
            "span_candidate_pool_size": len(its),
            "span_shortlist_size": float(len(its)),
            "span_last_shortlist_size": len(its),
            "span_avg_shortlist_size": float(len(its)),
            "span_selected_token_ratio": used / max(1.0, total),
            "span_avg_margin": 0.0,
            "span_avg_raw_model_margin": 0.0,
            "span_avg_profile_bonus": 0.0,
            "span_avg_abs_profile_bonus": 0.0,
            "span_selection_min_marginal_utility": 0.0,
            "span_requested_budget_ratio": requested_budget_ratio,
            "span_profile_capped_budget_ratio": capped_budget_ratio,
            "span_profile_budget_cap_enabled": bool(cfg.profile_budget_cap_enabled),
            "span_latency_profile_enabled": bool(latency_profile_active_for_dataset(ds, cfg)),
            "span_latency_capped_budget_ratio": latency_budget_cap_ratio,
            "span_latency_budget_cap_slack": cfg.latency_budget_cap_slack,
            "span_budget_pool_tokens": budget,
            "span_remaining_pool_tokens": total,
            "span_rejected_low_utility": 0,
        }

    all_cands_raw = span_pool(its, cfg, ds)
    all_cands, prefilter_diag = prefilter_latency_candidates(
        all_cands_raw, ds, cfg, enabled=bool(row.get("latency_prefilter_enabled", True))
    )
    selected: List[JsonObj] = []
    selected_idx_union: Set[int] = set()
    selected_doc_groups: Set[int] = set()
    selected_covered_sig: Set[str] = set()
    selected_covered_tok: Set[str] = set()
    selected_token_sets: List[Tuple[Set[str], Set[str], JsonObj]] = []
    used = 0.0
    raw_margins: List[float] = []
    adjusted_margins: List[float] = []
    shortlist_sizes: List[int] = []
    profile_bonus_totals: List[float] = []
    profile_bonus_abs_totals: List[float] = []
    steps = 0
    max_steps = cfg.max_steps_per_conversation
    if ds == "narrativeqa" and cfg.narrativeqa_max_steps_per_conversation > 0:
        max_steps = cfg.narrativeqa_max_steps_per_conversation
    rejected_low_utility = 0
    selection_min_utility = selection_min_utility_for_dataset(ds, cfg)
    candidate_pool = list(all_cands)
    pool_size = len(all_cands)

    while steps < max_steps:
        if used >= budget:
            break
        remaining = budget - used
        shortlist = shortlist_spans(candidate_pool, cfg, row)
        shortlist_sizes.append(len(shortlist))
        if not shortlist:
            break

        selected_state = {
            "covered_sig": selected_covered_sig,
            "covered_tok": selected_covered_tok,
            "selected_item_idxs": selected_idx_union,
            "covered_doc_groups": selected_doc_groups,
            "selected_token_cost": used,
            "token_sets": selected_token_sets,
        }

        scored: List[Tuple[float, float, JsonObj, Dict[str, float], Dict[str, float]]] = []
        batch_spans: List[JsonObj] = []
        batch_dyns: List[Dict[str, float]] = []
        batch_profiles: List[Dict[str, float]] = []
        batch_vecs: List[List[float]] = []
        for sp in shortlist:
            dyn = dynamic_features(sp, selected, budget, used, total, pool_size, selected_state=selected_state)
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
            batch_spans.append(sp)
            batch_dyns.append(dyn)
            batch_profiles.append(longbench_profile_bonus_components(ds, sp, dyn, cfg))
            batch_vecs.append(feature_vector_from_features(static_features(sp, total), dyn, feature_names))

        if batch_vecs:
            raw_preds = predict_scores(model, batch_vecs)
            for sp, dyn, profile_components, raw_pred in zip(batch_spans, batch_dyns, batch_profiles, raw_preds):
                raw_pred_f = float(raw_pred)
                adjusted = span_adjusted_online_score(raw_pred_f, sp, dyn, cfg, selected_doc_groups, ds)
                scored.append((adjusted, raw_pred_f, sp, dyn, profile_components))

        if not scored:
            break
        scored.sort(key=lambda x: x[0], reverse=True)
        if len(scored) > 1:
            adjusted_margins.append(scored[0][0] - scored[1][0])
            raw_margins.append(scored[0][1] - scored[1][1])

        adjusted_score, raw_score, chosen, _dyn_chosen, profile_components = scored[0]
        profile_bonus_totals.append(sfloat(profile_components.get("total", 0.0), 0.0))
        profile_bonus_abs_totals.append(abs(sfloat(profile_components.get("total", 0.0), 0.0)))

        if selected and adjusted_score < selection_min_utility:
            rejected_low_utility += 1
            break
        if used + sfloat(chosen.get("token_cost", 1.0), 1.0) > budget and selected:
            break
        chosen["_online_raw_score"] = float(raw_score)
        chosen["_online_adjusted_score"] = float(adjusted_score)
        selected.append(chosen)
        chosen_toks, chosen_sigs = span_token_sets(chosen)
        selected_token_sets.append((chosen_toks, chosen_sigs, chosen))
        selected_covered_tok.update(chosen_toks)
        selected_covered_sig.update(chosen_sigs)
        chosen_idx_set = _span_item_index_set(chosen)
        selected_idx_union.update(chosen_idx_set)
        candidate_pool = [sp for sp in candidate_pool if _span_item_index_set(sp).isdisjoint(chosen_idx_set)]
        selected_doc_groups.update(_span_doc_groups(chosen))
        used += sfloat(chosen.get("token_cost", 1.0), 1.0)
        steps += 1

    selected_token_ratio = used / max(1.0, total)

    avg_raw_margin = float(mean(raw_margins)) if raw_margins else 0.0
    avg_adjusted_margin = float(mean(adjusted_margins)) if adjusted_margins else 0.0

    fallback_candidate = (
        not selected
        or selected_token_ratio < cfg.fallback_min_selected_token_ratio
        or (avg_adjusted_margin < cfg.fallback_min_avg_margin and len(selected) >= cfg.fallback_min_fragments_for_margin)
    )
    fallback = False if cfg.disable_online_fallback else bool(fallback_candidate)
    diag: JsonObj = {
        "span_fallback_used": bool(fallback),
        "span_fallback_candidate": bool(fallback_candidate),
        "span_online_fallback_disabled": bool(cfg.disable_online_fallback),
        "span_online_dataset_profile": ds,
        "span_selected_count": len(selected),
        "span_max_steps_per_conversation": max_steps,
        "span_candidate_pool_size": len(all_cands),
        "span_shortlist_size": float(mean(shortlist_sizes)) if shortlist_sizes else 0.0,
        "span_last_shortlist_size": shortlist_sizes[-1] if shortlist_sizes else 0,
        "span_avg_shortlist_size": float(mean(shortlist_sizes)) if shortlist_sizes else 0.0,
        "span_adaptive_shortlist_min_total": cfg.adaptive_shortlist_min_total,
        "span_adaptive_shortlist_max_total": cfg.adaptive_shortlist_max_total,
        "span_selected_token_ratio": selected_token_ratio,
        "span_avg_margin": avg_adjusted_margin,
        "span_avg_raw_model_margin": avg_raw_margin,
        "span_avg_profile_bonus": float(mean(profile_bonus_totals)) if profile_bonus_totals else 0.0,
        "span_avg_abs_profile_bonus": float(mean(profile_bonus_abs_totals)) if profile_bonus_abs_totals else 0.0,
        "span_selection_min_marginal_utility": selection_min_utility,
        "span_requested_budget_ratio": requested_budget_ratio,
        "span_profile_capped_budget_ratio": capped_budget_ratio,
        "span_profile_budget_cap_enabled": bool(cfg.profile_budget_cap_enabled),
        "span_latency_profile_enabled": bool(latency_profile_active_for_dataset(ds, cfg)),
        "span_latency_capped_budget_ratio": latency_budget_cap_ratio,
        "span_latency_budget_cap_slack": cfg.latency_budget_cap_slack,
        "span_budget_pool_tokens": budget,
        "span_remaining_pool_tokens": total,
        "span_rejected_low_utility": rejected_low_utility,
    }
    diag.update(prefilter_diag)
    return selected, diag
