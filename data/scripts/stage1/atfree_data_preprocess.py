#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AtFree data preprocessing pipeline (span-first)
====================================================

Core idea
---------
SPAN-FIRST:
- Always derive chunk boundaries as spans on cleaned_prompt_text first.
- Then compute chunk text by slicing cleaned_prompt_text[start:end].
- Never generate chunk_text first and then search it back into reference text.

Why this version
----------------
This avoids alignment instability on dialogue-heavy datasets such as ShareGPT.
It is structure-first and span-first, not dataset-specific.

Outputs
-------
- raw_data.jsonl
- flat_data.jsonl
- grouped_data.jsonl
- preprocess_summary.json
- preprocess_failures.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# ============================================================
# IO
# ============================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def pick(row: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return default


def key(x: Any) -> str:
    return " ".join(str(x or "").strip().lower().split())


def stable_chunk_hash(conversation_id: str, start_char: int, end_char: int, selection_text: str) -> str:
    payload = f"{conversation_id}\t{start_char}\t{end_char}\t{selection_text}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


TOKENIZER = None
CURRENT_CHUNK_TOKEN_CONFIG: Dict[str, int] = {
    "target": 320,
    "min": 224,
    "max": 384,
    "stride": 224,
    "overlap": 96,
    "metadata_max": 32,
    "soft_preserve": 512,
    "soft_split_limit": 640,
    "final_hard_cap": 640,
}


def configure_chunk_token_config(args: argparse.Namespace) -> Dict[str, int]:
    global CURRENT_CHUNK_TOKEN_CONFIG
    target = int(args.target_chunk_tokens)
    min_tokens = int(args.min_chunk_tokens)
    max_tokens = int(args.max_chunk_tokens)
    stride = int(args.stride_tokens)
    metadata_max = int(args.metadata_prefix_max_tokens)
    soft_preserve = int(args.soft_preserve_tokens)
    soft_split_limit = int(args.soft_split_limit_tokens)
    final_hard_cap = int(args.final_hard_cap_tokens)
    if not (0 < min_tokens <= target <= max_tokens <= soft_preserve <= soft_split_limit <= final_hard_cap):
        raise ValueError("chunk token config must satisfy 0 < min <= target <= max <= soft_preserve <= soft_split_limit <= final_hard_cap")
    if stride <= 0:
        raise ValueError("--stride_tokens must be positive")
    overlap = max(0, target - stride)
    CURRENT_CHUNK_TOKEN_CONFIG = {
        "target": target,
        "min": min_tokens,
        "max": max_tokens,
        "stride": stride,
        "overlap": overlap,
        "metadata_max": metadata_max,
        "soft_preserve": soft_preserve,
        "soft_split_limit": soft_split_limit,
        "final_hard_cap": final_hard_cap,
    }
    return CURRENT_CHUNK_TOKEN_CONFIG


def configure_tokenizer(args: argparse.Namespace):
    global TOKENIZER
    tokenizer_name = str(getattr(args, "tokenizer_name_or_path", "") or "").strip()
    if not tokenizer_name:
        TOKENIZER = None
        return None
    try:
        transformers = importlib.import_module("transformers")
    except Exception as e:
        raise RuntimeError("transformers is required for tokenizer-based chunking but is not installed") from e
    auto_tokenizer = getattr(transformers, "AutoTokenizer")
    TOKENIZER = auto_tokenizer.from_pretrained(tokenizer_name, trust_remote_code=bool(args.tokenizer_trust_remote_code))
    return TOKENIZER


def token_count(text: str) -> int:
    if not text:
        return 0
    if TOKENIZER is not None:
        return len(TOKENIZER.encode(text, add_special_tokens=False))
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def _token_offsets(text: str) -> List[Tuple[int, int]]:
    if not text:
        return []
    if TOKENIZER is not None:
        encoded = TOKENIZER(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded.get("offset_mapping", [])
        return [(int(a), int(b)) for a, b in offsets if int(b) > int(a)]
    return [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text, flags=re.UNICODE)]


def _token_index_to_char(offsets: List[Tuple[int, int]], token_idx: int, default: int) -> int:
    if not offsets:
        return default
    if token_idx <= 0:
        return offsets[0][0]
    if token_idx >= len(offsets):
        return offsets[-1][1]
    return offsets[token_idx][0]


def _metadata_prefix_tokens(title: str, section: str, max_tokens: int) -> str:
    lines: List[str] = []
    title = str(title or "").strip()
    section = str(section or "").strip()
    if title:
        lines.append(f"Title: {title}")
    if section and section.lower() != title.lower():
        lines.append(f"Section: {section}")
    if not lines:
        return ""
    prefix = "\n".join(lines).strip()
    if max_tokens <= 0 or token_count(prefix) <= max_tokens:
        return prefix
    offsets = _token_offsets(prefix)
    cut = _token_index_to_char(offsets, max_tokens, len(prefix))
    return prefix[:cut].rstrip()


def _strip_redundant_leading_metadata(selection_text: str, title: str, section: str) -> str:
    body = str(selection_text or "")
    if not body:
        return body
    lines = body.splitlines()
    drop_prefixes = []
    title = str(title or "").strip()
    section = str(section or "").strip()
    if title:
        drop_prefixes.append(f"title: {title.lower()}")
    if section and section.lower() != title.lower():
        drop_prefixes.append(f"section: {section.lower()}")
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue
        lowered = line.lower()
        if any(lowered == prefix for prefix in drop_prefixes):
            idx += 1
            continue
        break
    return "\n".join(lines[idx:]).lstrip()


def _with_metadata_prefix(selection_text: str, title: str, section: str, max_tokens: int) -> Tuple[str, str]:
    prefix = _metadata_prefix_tokens(title=title, section=section, max_tokens=max_tokens)
    body = _strip_redundant_leading_metadata(selection_text=selection_text, title=title, section=section)
    if not prefix:
        return body, ""
    return f"{prefix}\nText: {body}", prefix


def _semantic_boundary_positions(text: str, start: int, end: int) -> List[Tuple[int, int]]:
    boundaries = [(start, 0), (end, 0)]
    for m in re.finditer(r"\n\s*\n", text[start:end]):
        boundaries.append((start + m.end(), 6))
    for m in re.finditer(r"(?:^|\n)\s*(?:Title|Section|Abstract)\s*:.+?(?:\n|$)", text[start:end], flags=re.IGNORECASE):
        boundaries.append((start + m.end(), 5))
    for m in re.finditer(r"(?<=[。！？!?])\s+|(?<=\.)\s+(?=[A-Z0-9])", text[start:end]):
        boundaries.append((start + m.end(), 3))
    for m in re.finditer(r"\n", text[start:end]):
        boundaries.append((start + m.end(), 2))
    return sorted(set(boundaries), key=lambda x: x[0])


def _best_natural_boundary(text: str, target_char: int, lo: int, hi: int, fallback: int) -> int:
    candidates = [(abs(pos - target_char), -priority, pos) for pos, priority in _semantic_boundary_positions(text, lo, hi) if lo < pos < hi]
    if not candidates:
        return fallback
    _, _, cut = min(candidates)
    return cut


def _split_span_by_token_window(
    text: str,
    start: int,
    end: int,
    target_tokens: int,
    min_tokens: int,
    max_tokens: int,
    stride_tokens: int,
) -> List[Tuple[int, int]]:
    span = text[start:end]
    offsets = _token_offsets(span)
    n_tokens = len(offsets)
    if n_tokens <= max_tokens:
        return [(start, end)]

    spans: List[Tuple[int, int]] = []
    token_start = 0
    while token_start < n_tokens:
        remaining = n_tokens - token_start
        if remaining <= max_tokens:
            s_char = start + _token_index_to_char(offsets, token_start, 0)
            e_char = end
            if spans and remaining < min_tokens:
                prev_s, _ = spans.pop()
                spans.append((prev_s, e_char))
            else:
                spans.append((s_char, e_char))
            break

        target_idx = min(n_tokens, token_start + target_tokens)
        max_idx = min(n_tokens, token_start + max_tokens)
        min_idx = min(n_tokens, token_start + min_tokens)
        fallback_idx = target_idx
        fallback_char = start + _token_index_to_char(offsets, fallback_idx, len(span))
        lo_char = start + _token_index_to_char(offsets, min_idx, len(span))
        hi_char = start + _token_index_to_char(offsets, max_idx, len(span))
        target_char = start + _token_index_to_char(offsets, target_idx, len(span))
        cut_char = _best_natural_boundary(text, target_char, lo_char, hi_char, fallback_char)
        if cut_char <= start + offsets[token_start][0]:
            cut_char = start + _token_index_to_char(offsets, max_idx, len(span))

        s_char = start + offsets[token_start][0]
        spans.append((s_char, min(cut_char, end)))

        next_token_start = token_start + stride_tokens
        if next_token_start <= token_start:
            next_token_start = token_start + max(1, target_tokens)
        token_start = next_token_start

    cleaned: List[Tuple[int, int]] = []
    for s, e in spans:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            cleaned.append((s, e))
    return cleaned or [(start, end)]


def _split_long_passage_span(text: str, start: int, end: int, category: str = "") -> List[Tuple[int, int]]:
    return _split_span_by_token_window(
        text=text,
        start=start,
        end=end,
        target_tokens=CURRENT_CHUNK_TOKEN_CONFIG["target"],
        min_tokens=CURRENT_CHUNK_TOKEN_CONFIG["min"],
        max_tokens=CURRENT_CHUNK_TOKEN_CONFIG["max"],
        stride_tokens=CURRENT_CHUNK_TOKEN_CONFIG["stride"],
    )


def _enforce_final_token_cap_on_chunk_records(
    chunk_records: List[Dict[str, Any]],
    cleaned_prompt: str,
    title_getter=None,
    section_getter=None,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    soft_preserve = int(CURRENT_CHUNK_TOKEN_CONFIG["soft_preserve"])
    soft_split_limit = int(CURRENT_CHUNK_TOKEN_CONFIG["soft_split_limit"])
    hard_cap = int(CURRENT_CHUNK_TOKEN_CONFIG["final_hard_cap"])
    metadata_max = int(CURRENT_CHUNK_TOKEN_CONFIG["metadata_max"])
    for ch in chunk_records:
        raw_text = str(ch.get("raw_selection_text", ch.get("selection_text", "")))
        raw_tokens = int(ch.get("raw_num_tokens", token_count(raw_text)))
        if raw_tokens <= soft_preserve:
            out.append(ch)
            continue
        start_char = int(ch.get("start_char", 0))
        end_char = int(ch.get("end_char", 0))
        if raw_tokens <= soft_split_limit:
            spans = _split_span_by_token_window(
                text=cleaned_prompt,
                start=start_char,
                end=end_char,
                target_tokens=CURRENT_CHUNK_TOKEN_CONFIG["target"],
                min_tokens=CURRENT_CHUNK_TOKEN_CONFIG["min"],
                max_tokens=soft_preserve,
                stride_tokens=CURRENT_CHUNK_TOKEN_CONFIG["stride"],
            )
        else:
            spans = _split_span_by_token_window(
                text=cleaned_prompt,
                start=start_char,
                end=end_char,
                target_tokens=CURRENT_CHUNK_TOKEN_CONFIG["target"],
                min_tokens=CURRENT_CHUNK_TOKEN_CONFIG["min"],
                max_tokens=hard_cap,
                stride_tokens=CURRENT_CHUNK_TOKEN_CONFIG["stride"],
            )
        if len(spans) <= 1:
            out.append(ch)
            continue
        for a, b in spans:
            piece_raw = cleaned_prompt[a:b]
            title = title_getter(ch) if title_getter else str(ch.get("current_section_title", ""))
            section = section_getter(ch) if section_getter else ""
            piece_text, metadata_prefix = _with_metadata_prefix(
                selection_text=piece_raw,
                title=title,
                section=section,
                max_tokens=metadata_max,
            )
            out.append({
                **ch,
                "selection_text": piece_text,
                "raw_selection_text": piece_raw,
                "metadata_prefix": metadata_prefix,
                "start_char": a,
                "end_char": b,
                "num_chars": len(piece_text),
                "num_words": len(piece_text.split()),
                "num_tokens": token_count(piece_text),
                "raw_num_tokens": token_count(piece_raw),
            })
    for new_idx, ch in enumerate(out):
        ch["chunk_id"] = new_idx
        ch["order_idx"] = new_idx
    return out


# ============================================================
# Normalize input
# ============================================================

def normalize_text_basic(text: str) -> Tuple[str, Dict[str, Any]]:
    if text is None:
        text = ""
    s = str(text)
    stats = {
        "normalized_line_endings": False,
        "collapsed_multi_spaces": 0,
        "collapsed_multi_blank_runs": 0,
        "trimmed_trailing_spaces": 0,
    }

    if "\r\n" in s or "\r" in s:
        s = s.replace("\r\n", "\n").replace("\r", "\n")
        stats["normalized_line_endings"] = True

    lines = s.split("\n")
    out_lines = []
    for line in lines:
        trimmed = re.sub(r"[ \t]+$", "", line)
        if trimmed != line:
            stats["trimmed_trailing_spaces"] += 1
        if not (trimmed.startswith("    ") or "\t" in trimmed):
            new_line = re.sub(r" {2,}", " ", trimmed)
            if new_line != trimmed:
                stats["collapsed_multi_spaces"] += 1
            trimmed = new_line
        out_lines.append(trimmed)
    s = "\n".join(out_lines)

    before = s
    s = re.sub(r"\n{3,}", "\n\n", s)
    if s != before:
        stats["collapsed_multi_blank_runs"] = 1

    return s, stats


def normalize_input_row(row: Dict[str, Any], fallback_id: str) -> Dict[str, Any]:
    conversation_id = str(pick(row, ["conversation_id", "group_id", "id", "sample_id", "_id"], fallback_id))

    # ── Passage-list format (highest priority) ───────────────────────────────
    # Rows from the new converter carry a structured "passages" list where each
    # entry is {"title", "text", "is_supporting", "passage_idx"}.
    # We build cleaned_prompt_text as:
    #   Question: <input>\n\nContext:\nTitle: t1\n<text1>\n\nTitle: t2\n<text2>...
    # and attach passage_spans so build_outputs_for_row can place each passage
    # as exactly one chunk with its is_supporting label intact.
    if "passages" in row and isinstance(row.get("passages"), list) and row["passages"]:
        passages = row["passages"]
        question  = str(row.get("input", "")).strip()
        target_text = str(pick(row, ["target", "target_text", "answer"]) or "").strip()
        if not target_text:
            answers = row.get("answers") or row.get("all_answers") or []
            target_text = answers[0] if answers else ""
        if target_text:
            category = str(pick(row, ["category", "dataset_name", "dataset"], ""))
            # Build a prompt string where each passage is separated by \n\n
            # so the downstream span-locator can find each one.
            passage_parts = [
                f"Title: {p['title']}\n{p['text']}" for p in passages
            ]
            context_block = "\n\n".join(passage_parts)
            if question:
                raw_prompt = f"Question: {question}\n\nContext:\n{context_block}"
                marker = "\n\nContext:\n"
            else:
                raw_prompt = context_block
                marker = ""
            cleaned_prompt, cleanup_stats = normalize_text_basic(raw_prompt)
            if marker:
                ctx_pos = cleaned_prompt.find(marker)
                context_start_char = ctx_pos + len(marker) if ctx_pos >= 0 else 0
            else:
                context_start_char = 0

            # Compute absolute char spans for each passage inside cleaned_prompt
            # so build_outputs_for_row can emit one chunk per passage exactly.
            passage_spans: List[Dict[str, Any]] = []
            search_from = context_start_char
            for p in passages:
                # Locate "Title: <title>\n<text>" inside cleaned_prompt
                header = f"Title: {p['title']}"
                pos = cleaned_prompt.find(header, search_from)
                if pos < 0:
                    # fallback: search for the text directly
                    pos = cleaned_prompt.find(p["text"][:40], search_from)
                if pos >= 0:
                    # span ends at next double-newline separator or end of string
                    nxt = cleaned_prompt.find("\n\n", pos + 1)
                    end = nxt if nxt > pos else len(cleaned_prompt)
                    split_spans = _split_long_passage_span(cleaned_prompt, pos, end, category)
                    for part_idx, (part_start, part_end) in enumerate(split_spans):
                        passage_spans.append({
                            "start_char":    part_start,
                            "end_char":      part_end,
                            "is_supporting": bool(p.get("is_supporting", False)),
                            "title":         p["title"] if len(split_spans) == 1 else f"{p['title']} [part {part_idx + 1}]",
                            "section":       str(p.get("section", "")),
                            "passage_idx":   p.get("passage_idx", len(passage_spans)),
                        })
                    search_from = end
            return {
                "conversation_id":   conversation_id,
                "source_doc_id":     str(pick(row, ["source_doc_id", "doc_id", "source_id", "_id"], conversation_id)),
                "split":             str(row.get("split", "")),
                "raw_prompt_text":   raw_prompt,
                "cleaned_prompt_text": cleaned_prompt,
                "target_text":       target_text,
                "answers":           row.get("all_answers", [target_text]),
                "supporting_titles": row.get("supporting_titles", []),
                "passage_spans":     passage_spans,
                "context_start_char": context_start_char,
                "prompt_recover_mode": "passage_list",
                "cleanup_stats":     cleanup_stats,
                "category":          category,
            }

    # QA rows (input + context + target/answer/answers) must be handled before
    # the generic prompt fallback, because pick(["prompt","input",...]) would
    # otherwise grab row["input"] (the question only) and discard the context.
    _has_qa_target = (
        row.get("target_text") is not None
        or row.get("answers") is not None
        or row.get("target") is not None
        or row.get("answer") is not None
    )
    if "input" in row and "context" in row and _has_qa_target:
        explicit_target = pick(row, ["target_text", "target", "answer"])
        if explicit_target is not None:
            target_text = str(explicit_target).strip()
        else:
            answers = row.get("answers")
            if isinstance(answers, list):
                target_text = "\n".join(str(x) for x in answers if x is not None).strip()
            else:
                target_text = str(answers).strip()
        if target_text:
            raw_prompt = f"Question: {row['input']}\n\nContext:\n{row['context']}"
            cleaned_prompt, cleanup_stats = normalize_text_basic(raw_prompt)
            marker = "\n\nContext:\n"
            context_start_char = cleaned_prompt.find(marker)
            context_start_char = context_start_char + len(marker) if context_start_char >= 0 else 0
            return {
                "conversation_id": conversation_id,
                "source_doc_id": str(pick(row, ["source_doc_id", "document_id", "doc_id", "source_id", "_id"], conversation_id)),
                "split": str(row.get("split", "")),
                "raw_prompt_text": raw_prompt,
                "cleaned_prompt_text": cleaned_prompt,
                "target_text": target_text,
                "answers": row.get("answers", [target_text] if target_text else []),
                "target_strategy": row.get("target_strategy", ""),
                "target_answer_index": row.get("target_answer_index", None),
                "num_reference_answers": row.get("num_reference_answers", 0),
                "preprocess_provenance": row.get("preprocess_provenance", {}),
                "context_start_char": context_start_char,
                "prompt_recover_mode": "qa_input_context_target_text" if explicit_target is not None else "qa_input_context_answers",
                "cleanup_stats": cleanup_stats,
                "category": str(pick(row, ["category", "dataset_name", "dataset"], "")),
            }

    # Generic prompt+target fallback (e.g. ShareGPT-style rows with a "prompt" key).
    prompt = pick(row, ["prompt", "prefix"])
    target = pick(row, ["target", "answer", "output", "response", "completion"])
    if prompt is not None and target is not None:
        raw_prompt = str(prompt)
        target_text = str(target)
        cleaned_prompt, cleanup_stats = normalize_text_basic(raw_prompt)
        return {
            "conversation_id": conversation_id,
            "source_doc_id": str(pick(row, ["source_doc_id", "document_id", "doc_id", "source_id"], conversation_id)),
            "split": str(row.get("split", "")),
            "raw_prompt_text": raw_prompt,
            "cleaned_prompt_text": cleaned_prompt,
            "target_text": target_text,
            "context_start_char": 0,
            "prompt_recover_mode": "direct_prompt_fields",
            "cleanup_stats": cleanup_stats,
            "category": str(pick(row, ["category", "dataset_name", "dataset"], "")),
        }

    if "conversation" in row and isinstance(row["conversation"], list):
        conv = row["conversation"]
        if len(conv) >= 1 and isinstance(conv[-1], dict) and "assistant" in conv[-1]:
            target_text = str(conv[-1].get("assistant", ""))
            prompt_parts = []
            for turn in conv[:-1]:
                if "human" in turn:
                    prompt_parts.append(f"User: {turn['human']}")
                if "assistant" in turn:
                    prompt_parts.append(f"Assistant: {turn['assistant']}")
            if "human" in conv[-1]:
                prompt_parts.append(f"User: {conv[-1]['human']}")
            raw_prompt = "\n\n".join(prompt_parts)
            cleaned_prompt, cleanup_stats = normalize_text_basic(raw_prompt)
            return {
                "conversation_id": conversation_id,
                "source_doc_id": str(pick(row, ["source_doc_id", "document_id", "doc_id", "source_id"], conversation_id)),
            "split": str(row.get("split", "")),
                "raw_prompt_text": raw_prompt,
                "cleaned_prompt_text": cleaned_prompt,
                "target_text": target_text,
                "context_start_char": 0,
                "prompt_recover_mode": "sharegpt_conversation",
                "cleanup_stats": cleanup_stats,
                "category": str(pick(row, ["category", "dataset_name", "dataset"], "")),
            }

    raise ValueError("Cannot parse row")


# ============================================================
# Span-first line representation
# ============================================================

@dataclass
class LineSpan:
    text: str
    start: int
    end: int  # excludes newline
    type: str


CODE_LINE_RE = re.compile(
    r"^\s*(def |class |function |\{|\}|\#include|import |from |const |let |var |if\s*\(|for\s*\(|while\s*\(|return |std::|void |public |private |protected )"
)
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
USER_RE = re.compile(r"^\s*User:\s*", re.IGNORECASE)
ASSISTANT_RE = re.compile(r"^\s*Assistant:\s*", re.IGNORECASE)
HEADER_RE = re.compile(r"^\s{0,3}(?:#+\s+.+|[A-Z][A-Za-z0-9 _-]{0,60}:)\s*$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])|(?<=[.])\s+|(?<=[;；:：])\s+")
WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def classify_line(text: str) -> str:
    s = text.rstrip("\n")
    if s.strip() == "":
        return "blank"
    if USER_RE.match(s):
        return "dialogue_user"
    if ASSISTANT_RE.match(s):
        return "dialogue_assistant"
    if HEADER_RE.match(s):
        return "title_or_header"
    if LIST_ITEM_RE.match(s):
        return "list_item"
    if "```" in s:
        return "code_line"
    if CODE_LINE_RE.search(s):
        return "code_line"
    if s.endswith(";") or s.endswith("{") or s.endswith("}"):
        return "code_line"
    return "plain"


def iter_line_spans(text: str) -> List[LineSpan]:
    out: List[LineSpan] = []
    start = 0
    n = len(text)
    while start <= n:
        pos = text.find("\n", start)
        if pos < 0:
            line = text[start:]
            out.append(LineSpan(text=line, start=start, end=n, type=classify_line(line)))
            break
        line = text[start:pos]
        out.append(LineSpan(text=line, start=start, end=pos, type=classify_line(line)))
        start = pos + 1
        if start == n:
            out.append(LineSpan(text="", start=n, end=n, type="blank"))
            break
    return out


# ============================================================
# Span-first structural units
# ============================================================

@dataclass
class SpanUnit:
    section_type: str
    start_char: int
    end_char: int
    boundary_type: str



# ============================================================
# Query and lexical helpers
# ============================================================

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "so", "to", "of",
    "in", "on", "for", "with", "at", "by", "from", "as", "is", "are", "was",
    "were", "be", "been", "being", "this", "that", "these", "those", "it",
    "its", "he", "she", "they", "them", "you", "your", "i", "we", "our",
    "me", "my", "his", "her", "their", "do", "does", "did", "can", "could",
    "will", "would", "should", "may", "might", "about", "into", "than",
    "such", "how", "what", "why", "when", "where", "which", "who", "whom",
    "also", "there", "here", "have", "has", "had", "not", "no", "yes",
}

ANSWER_HINT_RE = re.compile(r"\b(?:answer|final answer|correct answer|solution|结论|答案|因此|所以)\b", re.IGNORECASE)
DATE_RE = re.compile(r"(?<!\w)(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})(?!\w)")
MONEY_RE = re.compile(r"(?<!\w)(?:[$€£¥]\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:usd|eur|gbp|rmb|cny|dollars?|元|人民币|美元))(?!\w)", re.IGNORECASE)
PERCENT_RE = re.compile(r"(?<!\w)\d+(?:\.\d+)?\s?(?:%|percent|百分比|个百分点)(?!\w)", re.IGNORECASE)
VERSION_RE = re.compile(r"\b(?:v?\d+\.\d+(?:\.\d+)*|[A-Za-z]+-\d+(?:\.\d+)*)\b")
NEGATION_EXCEPTION_RE = re.compile(
    r"\b(?:not|no|never|without|except|unless|however|although|otherwise|prohibit(?:ed)?|forbid(?:den)?|deny|denied)\b"
    r"|(?:但|但是|除非|除了|不|无|未|否|否则|例外|限制|不得|禁止)",
    re.IGNORECASE,
)
CONDITION_RE = re.compile(r"\b(?:if|when|only if|provided that|subject to|as long as|until)\b|(?:如果|当|仅当|只要|前提|条件)", re.IGNORECASE)
PATH_API_RE = re.compile(r"(?:[A-Za-z]:\\\\|/[^\s]+/|\b[A-Za-z_][A-Za-z0-9_]*\s*\(|\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b)")
WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def af_token_set(text: str) -> set[str]:
    return set(af_content_words(text))


def af_overlap_set_ratio(source: set[str], target: set[str]) -> float:
    if not source:
        return 0.0
    return len(source & target) / float(max(1, len(source)))


def build_sample_policy(cleaned_prompt: str, category: str) -> Dict[str, Any]:
    task_type = str(category or "").lower()
    task_style = "document_qa"
    if any(k in task_type for k in ["multi", "hop", "hotpot", "2wiki", "musique"]):
        task_style = "multi_hop"
    elif any(k in task_type for k in ["retrieval", "passage"]):
        task_style = "retrieval"
    elif any(k in task_type for k in ["code", "repo", "lcc"]):
        task_style = "code"

    prompt_len = len(cleaned_prompt)
    conservativeness = "medium"
    if prompt_len >= 12000:
        conservativeness = "high"
    elif prompt_len <= 3500:
        conservativeness = "low"

    qasper_style = (
        "qasper" in task_type
        or ("Question:" in cleaned_prompt and "\n\nContext:\nTitle:" in cleaned_prompt)
    )

    return {
        "task_style": task_style,
        "conservativeness": conservativeness,
        "bridge_sensitive": task_style in {"multi_hop", "document_qa"},
        "drop_distractors_aggressively": task_style in {"retrieval", "code"},
        "code_signature_sensitive": task_style == "code",
        "qasper_style": qasper_style,
        "section_aware": qasper_style or task_style == "document_qa",
    }


def _normalize_section_title(section_title: str) -> str:
    s = str(section_title or "").strip()
    if not s:
        return ""
    s = re.sub(r"^(?:Section|Title|Abstract)\s*:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def _section_semantic_prior(section_title: str) -> float:
    s = _normalize_section_title(section_title)
    if not s:
        return 0.0
    if any(k in s for k in ["abstract", "conclusion", "discussion", "result", "results"]):
        return 0.6
    if any(k in s for k in ["experiment", "evaluation", "analysis", "finding", "findings"]):
        return 0.55
    if any(k in s for k in ["method", "approach", "model", "dataset", "data", "implementation"]):
        return 0.45
    if any(k in s for k in ["introduction", "background", "related work"]):
        return 0.25
    return 0.15


def annotate_chunk_recall_metadata(
    semantic_chunks: List[Dict[str, Any]],
    cleaned_prompt: str,
    query_text: str,
    policy: Dict[str, Any],
) -> List[Dict[str, Any]]:
    query_tokens = af_token_set(query_text)
    chunk_token_sets = [af_token_set(ch.get("selection_text", "")) for ch in semantic_chunks]
    query_overlaps = [af_overlap_set_ratio(query_tokens, toks) for toks in chunk_token_sets]
    top_query = sorted(query_overlaps, reverse=True)
    high_query_threshold = top_query[min(1, len(top_query) - 1)] if top_query else 0.0
    answer_hint_sets = [
        chunk_token_sets[i]
        for i, ch in enumerate(semantic_chunks)
        if ANSWER_HINT_RE.search(str(ch.get("selection_text", "")))
    ]
    high_query_sets = [chunk_token_sets[i] for i, score in enumerate(query_overlaps) if score >= max(0.08, high_query_threshold)]

    annotated: List[Dict[str, Any]] = []
    for idx, ch in enumerate(semantic_chunks):
        text = str(ch.get("selection_text", ""))
        sec = str(ch.get("section_type", "")).lower()
        section_title = str(ch.get("current_section_title", ""))
        token_set = chunk_token_sets[idx]
        query_overlap = query_overlaps[idx]
        answer_overlap = max((af_overlap_set_ratio(token_set, ref) for ref in answer_hint_sets), default=0.0)
        high_query_overlap = max((af_overlap_set_ratio(token_set, ref) for ref in high_query_sets), default=0.0)
        adjacent_support = 1.0 if (
            (idx > 0 and ANSWER_HINT_RE.search(str(semantic_chunks[idx - 1].get("selection_text", ""))))
            or (idx + 1 < len(semantic_chunks) and ANSWER_HINT_RE.search(str(semantic_chunks[idx + 1].get("selection_text", ""))))
        ) else 0.0
        bridge_score = max(answer_overlap, high_query_overlap, adjacent_support * 0.35)
        risk_density = min(
            1.0,
            (
                len(DATE_RE.findall(text))
                + len(MONEY_RE.findall(text))
                + len(PERCENT_RE.findall(text))
                + len(VERSION_RE.findall(text))
                + len(NEGATION_EXCEPTION_RE.findall(text))
                + len(CONDITION_RE.findall(text))
                + len(PATH_API_RE.findall(text))
            ) / 6.0,
        )
        structure_prior = 0.0
        if "title" in sec or "header" in sec:
            structure_prior = 0.55
        elif "list" in sec or "table" in sec:
            structure_prior = 0.45
        elif "code" in sec:
            structure_prior = 0.6 if policy.get("code_signature_sensitive") else 0.4
        elif idx == 0 or idx == len(semantic_chunks) - 1:
            structure_prior = 0.3
        if policy.get("section_aware"):
            structure_prior = max(structure_prior, _section_semantic_prior(section_title))
        answer_hint_match = 1.0 if ANSWER_HINT_RE.search(text) else 0.0
        hard_query = 1.0 if query_overlap >= max(0.12, high_query_threshold) else 0.0
        hard_risk = 1.0 if risk_density >= 0.34 else 0.0
        hard_bridge = 1.0 if bridge_score >= 0.28 else 0.0
        recall_sources: List[str] = []
        if answer_hint_match:
            recall_sources.append("answer_hint")
        if hard_risk:
            recall_sources.append("risk_cue")
        if hard_query:
            recall_sources.append("query_topk")
        if hard_bridge:
            recall_sources.append("bridge_support")
        if structure_prior >= 0.45:
            recall_sources.append("structure_prior")
        min_action = "DROP"
        if answer_hint_match or hard_risk or hard_bridge or structure_prior >= 0.45:
            min_action = "COMPRESS"
        annotated_chunk = dict(ch)
        annotated_chunk["recall_sources"] = recall_sources
        annotated_chunk["primary_recall_source"] = recall_sources[0] if recall_sources else "none"
        annotated_chunk["recall_source"] = annotated_chunk["primary_recall_source"]
        annotated_chunk["min_action"] = min_action
        annotated_chunk["query_overlap_score"] = round(query_overlap, 4)
        annotated_chunk["bridge_score"] = round(bridge_score, 4)
        annotated_chunk["risk_density"] = round(risk_density, 4)
        annotated_chunk["answer_hint_score"] = round(max(answer_hint_match * 0.35, answer_overlap * 0.5), 4)
        annotated_chunk["structure_prior_score"] = round(structure_prior, 4)
        annotated.append(annotated_chunk)
    return annotated

def af_simple_word_tokenize(text: str) -> List[str]:
    if not text:
        return []
    out: List[str] = []
    buf: List[str] = []
    for ch in text:
        if ch.isalnum() or ch == "_":
            buf.append(ch)
        else:
            if buf:
                out.append("".join(buf).lower())
                buf = []
    if buf:
        out.append("".join(buf).lower())
    return out

def af_content_words(text: str) -> List[str]:
    toks = af_simple_word_tokenize(text)
    out: List[str] = []
    for tok in toks:
        if tok in STOPWORDS:
            continue
        if len(tok) == 1 and not ('\u4e00' <= tok <= '\u9fff'):
            continue
        out.append(tok)
    return out

def af_jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / float(max(1, len(sa | sb)))

def af_overlap_ratio(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa:
        return 0.0
    return len(sa & sb) / float(max(1, len(sa)))

def parse_last_user_query_text(prompt_text: str) -> str:
    if not prompt_text:
        return ""
    pattern = re.compile(r"^\s*User:\s*(.*)", re.IGNORECASE)
    lines = prompt_text.strip().split("\n")
    for line in reversed(lines):
        m = pattern.match(line)
        if m:
            return m.group(1).strip()

    qa_match = re.search(r"(?:^|\n)Question:\s*(.+?)(?:\n\nContext:|$)", prompt_text, re.IGNORECASE | re.DOTALL)
    if qa_match:
        return qa_match.group(1).strip()

    last_q = max(prompt_text.rfind("?"), prompt_text.rfind("？"))
    if last_q >= 0:
        prefix = prompt_text[: last_q + 1]
        last_line = prefix.split("\n")[-1].strip()
        if last_line:
            return last_line

    parts = re.split(r"[。！？!?\.]+", prompt_text)
    for part in reversed(parts):
        part = part.strip()
        if part:
            return part
    return prompt_text.strip()

def parse_query_words(prompt_text: str) -> List[str]:
    return af_content_words(parse_last_user_query_text(prompt_text))


def make_unit(section_type: str, start_char: int, end_char: int, boundary_type: str) -> Optional[SpanUnit]:
    if start_char is None or end_char is None or end_char <= start_char:
        return None
    return SpanUnit(section_type=section_type, start_char=start_char, end_char=end_char, boundary_type=boundary_type)


def build_atomic_units_from_lines(text: str) -> List[SpanUnit]:
    lines = iter_line_spans(text)
    units: List[SpanUnit] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        if ln.type == "blank":
            i += 1
            continue

        if ln.type in {"dialogue_user", "dialogue_assistant"}:
            start = ln.start
            end = ln.end
            i += 1
            while i < n and lines[i].type not in {"dialogue_user", "dialogue_assistant"}:
                if lines[i].type == "blank":
                    end = lines[i].end
                    i += 1
                    continue
                if lines[i].type in {"title_or_header", "list_item", "code_line"}:
                    break
                end = lines[i].end
                i += 1
            unit = make_unit("dialogue_turn", start, end, "dialogue_turn")
            if unit:
                units.append(unit)
            continue

        if ln.type == "title_or_header":
            unit = make_unit("title_or_header", ln.start, ln.end, "title_or_header")
            if unit:
                units.append(unit)
            i += 1
            continue

        if ln.type == "list_item":
            start = ln.start
            end = ln.end
            i += 1
            while i < n:
                cur = lines[i]
                if cur.type == "blank":
                    break
                if cur.type in {"dialogue_user", "dialogue_assistant", "title_or_header", "code_line"}:
                    break
                if cur.type == "list_item":
                    break
                end = cur.end
                i += 1
            unit = make_unit("list_item", start, end, "list_item")
            if unit:
                units.append(unit)
            continue

        if ln.type == "code_line":
            start = ln.start
            end = ln.end
            i += 1
            while i < n:
                cur = lines[i]
                if cur.type in {"dialogue_user", "dialogue_assistant", "title_or_header", "list_item"}:
                    break
                if cur.type == "blank":
                    end = cur.end
                    i += 1
                    continue
                if cur.type == "code_line" or len(cur.text.strip()) <= 30:
                    end = cur.end
                    i += 1
                    continue
                break
            unit = make_unit("code_block", start, end, "code_block")
            if unit:
                units.append(unit)
            continue

        # paragraph
        start = ln.start
        end = ln.end
        i += 1
        while i < n:
            cur = lines[i]
            if cur.type == "blank":
                break
            if cur.type in {"dialogue_user", "dialogue_assistant", "title_or_header", "list_item", "code_line"}:
                break
            end = cur.end
            i += 1
        unit = make_unit("paragraph", start, end, "paragraph")
        if unit:
            units.append(unit)

    return units



# ============================================================
# Span splitting / grouping
# ============================================================

STRUCTURED_LINE_HINT_RE = re.compile(
    r"^\s*(?:[A-Z][A-Za-z/& _-]{0,40}:|[A-Z][A-Za-z/& _-]{0,40}$|"
    r"(?:Let|Min|Max|Holding|Deposit|Property|Accommodation|Directions|N\.B)\b|"
    r"(?:\+?\d+|×\d+|Mini image \d+))"
)

def _split_nonempty_lines_with_offsets(text: str, span_start: int, span_end: int) -> List[Tuple[int, int]]:
    span_text = text[span_start:span_end]
    out: List[Tuple[int, int]] = []
    cursor = 0
    for part in span_text.splitlines(keepends=True):
        raw = part
        line = raw.rstrip("\n")
        if line.strip():
            a = span_start + cursor
            b = a + len(line)
            out.append((a, b))
        cursor += len(raw)
    return out

def _is_structured_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if LIST_ITEM_RE.match(s):
        return True
    if STRUCTURED_LINE_HINT_RE.match(s):
        return True
    if s.lower().startswith("section:"):
        return True
    if ":" in s and len(s) <= 80 and len(s.split()) <= 10:
        return True
    if len(s.split()) <= 4 and s[:1].isupper():
        return True
    return False

def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"

def _candidate_boundary_positions(text: str, lo: int, hi: int) -> List[Tuple[int, int]]:
    candidates: List[Tuple[int, int]] = []
    if hi <= lo:
        return candidates
    window = text[lo:hi]
    patterns = [
        (re.compile(r"\n{2,}"), 120),
        (re.compile(r"\n"), 105),
        (re.compile(r"(?<=[。！？!?])"), 100),
        (re.compile(r"(?<=[；;：:])"), 88),
        (re.compile(r"(?<=[，、,])"), 72),
        (re.compile(r"(?<=[.!?])\s+"), 90),
        (re.compile(r"(?<=[:;])\s+"), 75),
        (re.compile(r"(?<=\))\s+"), 70),
        (re.compile(r"\s+"), 45),
    ]
    for rx, score in patterns:
        for m in rx.finditer(window):
            pos = lo + m.end()
            if pos <= lo or pos >= hi:
                continue
            prev_ch = text[pos - 1] if pos - 1 >= 0 else ""
            next_ch = text[pos] if pos < len(text) else ""
            if _is_word_char(prev_ch) and _is_word_char(next_ch):
                continue
            candidates.append((pos, score))
    return candidates

def _choose_natural_cut(text: str, cur: int, end: int, target: int, hard_max_chars: int) -> int:
    min_cut = cur + max(50, int(hard_max_chars * 0.35))
    max_cut = min(end, cur + hard_max_chars)
    if max_cut <= min_cut:
        return min(end, max(cur + hard_max_chars, cur + 1))
    search_lo = min_cut
    search_hi = max_cut
    candidates = _candidate_boundary_positions(text, search_lo, search_hi)
    if not candidates:
        forward_hi = min(end, max_cut)
        candidates = _candidate_boundary_positions(text, search_lo, forward_hi)
    if not candidates:
        cut = min(end, max(cur + hard_max_chars, cur + 1))
        while cut > cur + 1 and cut < end and _is_word_char(text[cut - 1]) and _is_word_char(text[cut]):
            cut -= 1
        return max(cur + 1, min(cut, end, cur + hard_max_chars))
    def score_fn(item):
        pos, pri = item
        dist = abs(pos - target)
        return (pri, -dist)
    best_pos, _ = max(candidates, key=score_fn)
    return min(best_pos, cur + hard_max_chars, end)

def hard_split_span(text: str, start_char: int, end_char: int, soft_chars: int, hard_max_chars: int) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    cur = start_char
    while cur < end_char:
        remaining = end_char - cur
        if remaining <= hard_max_chars:
            out.append((cur, end_char))
            break
        target = min(end_char, cur + soft_chars)
        cut = _choose_natural_cut(text, cur, end_char, target, hard_max_chars)
        if cut <= cur:
            cut = min(end_char, cur + hard_max_chars)
        out.append((cur, cut))
        cur = cut
    return out

def _group_offsets_by_budget(
    text: str,
    offsets: List[Tuple[int, int]],
    min_chunk_chars: int,
    max_chunk_chars: int,
    hard_max_chunk_chars: int,
) -> List[Tuple[int, int]]:
    if not offsets:
        return []
    groups: List[Tuple[int, int]] = []
    cur_a, cur_b = offsets[0]
    for a, b in offsets[1:]:
        cand_len = b - cur_a
        if cand_len <= max_chunk_chars:
            cur_b = b
            continue
        if (cur_b - cur_a) < min_chunk_chars and cand_len <= hard_max_chunk_chars:
            cur_b = b
            continue
        groups.append((cur_a, cur_b))
        cur_a, cur_b = a, b
    groups.append((cur_a, cur_b))
    # merge short trailing groups
    final: List[Tuple[int, int]] = []
    for a, b in groups:
        if final and (b - a) < max(40, min_chunk_chars // 2):
            pa, pb = final[-1]
            if (b - pa) <= hard_max_chunk_chars:
                final[-1] = (pa, b)
                continue
        final.append((a, b))
    return final

def split_span_text_by_sentences(text: str, span_start: int, span_end: int, group_sentences: int, min_chunk_chars: int, max_chunk_chars: int, hard_max_chunk_chars: int) -> List[Tuple[int, int]]:
    span_text = text[span_start:span_end]
    if not span_text.strip():
        return [(span_start, span_end)]

    if span_text.lstrip().startswith("Section:") and len(span_text) <= hard_max_chunk_chars:
        return [(span_start, span_end)]

    line_offsets = _split_nonempty_lines_with_offsets(text, span_start, span_end)
    nonempty_lines = [text[a:b] for a, b in line_offsets]
    structured_ratio = (
        sum(1 for line in nonempty_lines if _is_structured_line(line)) / max(1, len(nonempty_lines))
        if nonempty_lines else 0.0
    )
    avg_line_len = (sum(len(line) for line in nonempty_lines) / max(1, len(nonempty_lines))) if nonempty_lines else 0.0

    if len(nonempty_lines) >= 3 and (structured_ratio >= 0.35 or avg_line_len <= 55):
        grouped = _group_offsets_by_budget(
            text=text,
            offsets=line_offsets,
            min_chunk_chars=min_chunk_chars,
            max_chunk_chars=max_chunk_chars,
            hard_max_chunk_chars=hard_max_chunk_chars,
        )
        final: List[Tuple[int, int]] = []
        for a, b in grouped:
            if (b - a) <= hard_max_chunk_chars:
                final.append((a, b))
            else:
                final.extend(hard_split_span(text, a, b, max_chunk_chars, hard_max_chunk_chars))
        return final

    pieces = [p for p in SENTENCE_SPLIT_RE.split(span_text) if p]
    if not pieces:
        return [(span_start, span_end)]

    offsets: List[Tuple[int, int]] = []
    cursor = 0
    for p in pieces:
        pos = span_text.find(p, cursor)
        if pos < 0:
            pos = span_text.find(p)
            if pos < 0:
                return hard_split_span(text, span_start, span_end, max_chunk_chars, hard_max_chunk_chars)
        a = span_start + pos
        b = a + len(p)
        offsets.append((a, b))
        cursor = pos + len(p)

    grouped: List[Tuple[int, int]] = []
    cur_a, cur_b = offsets[0]
    cur_count = 1
    adaptive_group_sentences = group_sentences
    if len(span_text) >= 600:
        adaptive_group_sentences = max(adaptive_group_sentences, 3)
    for a, b in offsets[1:]:
        candidate_len = b - cur_a
        if cur_count < adaptive_group_sentences and candidate_len <= max_chunk_chars:
            cur_b = b
            cur_count += 1
            continue
        if candidate_len <= min_chunk_chars and candidate_len <= hard_max_chunk_chars:
            cur_b = b
            cur_count += 1
            continue
        grouped.append((cur_a, cur_b))
        cur_a, cur_b = a, b
        cur_count = 1
    grouped.append((cur_a, cur_b))

    final: List[Tuple[int, int]] = []
    for a, b in grouped:
        if (b - a) <= hard_max_chunk_chars:
            final.append((a, b))
        else:
            final.extend(hard_split_span(text, a, b, max_chunk_chars, hard_max_chunk_chars))
    return final

def split_long_dialogue_span(text: str, span_start: int, span_end: int, max_chunk_chars: int, hard_max_chunk_chars: int) -> List[Tuple[int, int]]:
    span_text = text[span_start:span_end]
    paras = [p for p in span_text.split("\n\n") if p.strip()]
    if len(paras) <= 1:
        return hard_split_span(text, span_start, span_end, max_chunk_chars, hard_max_chunk_chars)

    para_offsets: List[Tuple[int, int]] = []
    cursor = 0
    for p in paras:
        pos = span_text.find(p, cursor)
        if pos < 0:
            pos = span_text.find(p)
            if pos < 0:
                return hard_split_span(text, span_start, span_end, max_chunk_chars, hard_max_chunk_chars)
        a = span_start + pos
        b = a + len(p)
        para_offsets.append((a, b))
        cursor = pos + len(p)

    parts = _group_offsets_by_budget(
        text=text,
        offsets=para_offsets,
        min_chunk_chars=max(70, int(max_chunk_chars * 0.45)),
        max_chunk_chars=max_chunk_chars,
        hard_max_chunk_chars=hard_max_chunk_chars,
    )

    final: List[Tuple[int, int]] = []
    for a, b in parts:
        if (b - a) <= hard_max_chunk_chars:
            final.append((a, b))
        else:
            final.extend(hard_split_span(text, a, b, max_chunk_chars, hard_max_chunk_chars))

    # Dialogue-specific cleanup: avoid tiny leading or trailing user-only fragments.
    cleaned: List[Tuple[int, int]] = []
    for a, b in final:
        if cleaned:
            prev_a, prev_b = cleaned[-1]
            cur_text = text[a:b].strip()
            prev_text = text[prev_a:prev_b].strip()
            if len(cur_text) < 70 and (cur_text.lower().startswith("user:") or _looks_incomplete_fragment(cur_text)):
                if (b - prev_a) <= hard_max_chunk_chars:
                    cleaned[-1] = (prev_a, b)
                    continue
            if len(prev_text) < 70 and (prev_text.lower().startswith("user:") or _looks_incomplete_fragment(prev_text)):
                if (b - prev_a) <= hard_max_chunk_chars:
                    cleaned[-1] = (prev_a, b)
                    continue
        cleaned.append((a, b))
    return cleaned

def _has_unbalanced_quotes(s: str) -> bool:
    return (s.count('"') % 2 == 1) or (s.count("'") % 2 == 1 and len(s) < 120)

def _ends_with_incomplete_key(s: str) -> bool:
    return bool(re.search(r"(?:\bMin\.|\bMax\.|\bAvg\.|\bN\.B\.|\bNo\.|\bMr\.|\bMrs\.)\s*$", s))

def _looks_incomplete_fragment(span_text: str) -> bool:
    s = span_text.strip()
    if not s:
        return True
    if _has_unbalanced_quotes(s):
        return True
    if _ends_with_incomplete_key(s):
        return True
    if re.search(r'["“][^"”\n]{1,40}$', s):
        return True
    if re.search(r'[:\-]\s*$', s):
        return True
    if re.search(r"\b(?:and|or|with|including|such as|because|that|which|than|from|to)\s*$", s, re.IGNORECASE):
        return True
    return False

def _looks_structural_fragment(span_text: str) -> bool:
    s = span_text.strip()
    if not s:
        return True
    if len(s) <= 24:
        return True
    if _looks_incomplete_fragment(s):
        return True
    if "\n" in s:
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        if lines and sum(1 for ln in lines if _is_structured_line(ln)) / max(1, len(lines)) >= 0.5:
            return True
        if lines and any(_looks_incomplete_fragment(ln) for ln in lines[-2:]):
            return True
    if ":" in s and s.count(".") <= 1 and len(s) <= 85:
        return True
    return False

def _is_preservable_short_chunk(span_text: str, section_type: str, is_final_chunk: bool = False) -> bool:
    s = span_text.strip()
    sec = section_type or ""
    # Preserve only genuinely meaningful short chunks.  User follow-up
    # questions are preserved when they are concise and interrogative.
    if "dialogue" in sec:
        if s.lower().startswith("user:") and ("?" in s or len(s) >= 70):
            return True
        if "?" in s and len(s) <= 120:
            return True
        # Keep very short assistant acknowledgements only when they are
        # complete, not fragments.
        if s.lower().startswith("assistant:") and len(s) <= 60 and not _looks_incomplete_fragment(s):
            return True
    if "code" in sec and len(s) >= 30:
        return True
    return False

def _merge_units(u1: SpanUnit, u2: SpanUnit, adopted_section_type: Optional[str] = None, adopted_boundary_type: Optional[str] = None) -> SpanUnit:
    return SpanUnit(
        section_type=adopted_section_type or (u1.section_type if u1.section_type == u2.section_type else u2.section_type),
        start_char=u1.start_char,
        end_char=u2.end_char,
        boundary_type=adopted_boundary_type or (u1.boundary_type if u1.boundary_type == u2.boundary_type else u2.boundary_type),
    )


def _is_dialogue_like_text(span_text: str) -> bool:
    s = span_text.lstrip()
    return s.startswith("User:") or s.startswith("Assistant:")


def _has_dialogue_boundary_inside(span_text: str) -> bool:
    return ("\n\nUser:" in span_text) or ("\n\nAssistant:" in span_text)

def _is_quarantine_short_chunk(span_text: str, section_type: str, is_final_chunk: bool = False) -> bool:
    s = span_text.strip()
    if len(s) >= 60:
        return False
    # Allow only final, substantive user requests to survive short-chunk filtering
    if _is_preservable_short_chunk(s, section_type, is_final_chunk=is_final_chunk):
        return False
    return True

def _split_embedded_dialogue_boundaries(text: str, units: List[SpanUnit], hard_max_chunk_chars: int) -> List[SpanUnit]:
    out: List[SpanUnit] = []
    turn_rx = re.compile(r"\n\n(?=(User:|Assistant:))")
    for u in units:
        span_text = text[u.start_char:u.end_char]
        matches = list(turn_rx.finditer(span_text))
        if not matches:
            out.append(u)
            continue
        boundaries = [u.start_char]
        for m in matches:
            cut = u.start_char + m.start()
            if cut > boundaries[-1]:
                boundaries.append(cut)
        boundaries.append(u.end_char)
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            if b <= a:
                continue
            piece = text[a:b]
            if not piece.strip():
                continue
            sec = u.section_type
            bnd = u.boundary_type
            stripped = piece.lstrip()
            if stripped.startswith("User:") or stripped.startswith("Assistant:"):
                sec = "dialogue_turn_pair" if "dialogue" in sec else "dialogue_turn"
                bnd = sec
            out.append(SpanUnit(section_type=sec, start_char=a, end_char=b, boundary_type=bnd))
    # absorb any accidental ultra-short boundary marker-only pieces
    cleaned: List[SpanUnit] = []
    for u in out:
        if cleaned and len(text[u.start_char:u.end_char].strip()) < 12:
            prev = cleaned[-1]
            merged = SpanUnit(prev.section_type, prev.start_char, u.end_char, prev.boundary_type)
            if (merged.end_char - merged.start_char) <= hard_max_chunk_chars:
                cleaned[-1] = merged
                continue
        cleaned.append(u)
    return cleaned

def _cross_structure_merge_forbidden(left: SpanUnit, right: SpanUnit, text: str) -> bool:
    left_text = text[left.start_char:left.end_char]
    right_text = text[right.start_char:right.end_char]

    # Absolute hard boundary: never merge across explicit speaker-turn starts.
    if right_text.lstrip().startswith("User:") or right_text.lstrip().startswith("Assistant:"):
        return True

    # Also refuse merges when either side already contains an embedded dialogue boundary.
    if _has_dialogue_boundary_inside(left_text) or _has_dialogue_boundary_inside(right_text):
        return True

    left_structural = left.section_type in {"list_group", "paragraph_sentence_group", "code_block", "title_or_header"}
    right_dialogue = _is_dialogue_like_text(right_text) or ("dialogue" in (right.section_type or ""))
    if left_structural and right_dialogue:
        return True

    return False

def finalize_units_with_merge(text: str, units: List[SpanUnit], min_chunk_chars: int, hard_max_chunk_chars: int) -> List[SpanUnit]:
    if not units:
        return []
    units = _split_embedded_dialogue_boundaries(text, units, hard_max_chunk_chars=hard_max_chunk_chars)
    units = sorted(units, key=lambda u: (u.start_char, u.end_char))

    def _span_len(u: SpanUnit) -> int:
        return len(text[u.start_char:u.end_char].strip())

    def _is_short(u: SpanUnit) -> bool:
        sec = u.section_type or ""
        span_text = text[u.start_char:u.end_char]
        n = _span_len(u)
        if _looks_structural_fragment(span_text):
            return True
        if "code" in sec:
            return n < 50
        if "dialogue" in sec:
            return n < 60
        return n < max(70, min_chunk_chars)

    def _must_merge(u: SpanUnit, next_u: Optional[SpanUnit], is_last: bool) -> bool:
        span_text = text[u.start_char:u.end_char]
        sec = u.section_type or ""
        n = _span_len(u)
        if _looks_structural_fragment(span_text):
            return True
        # Preserve only terminal user questions or standalone tiny prompts.
        if "dialogue" in sec and span_text.strip().lower().startswith("user:"):
            if is_last:
                return False
            if next_u is not None and "dialogue" in (next_u.section_type or ""):
                return True
            return n < 45
        if "dialogue" in sec:
            return n < 60
        return n < max(70, min_chunk_chars)

    def _candidate(prev_u: Optional[SpanUnit], u: SpanUnit, next_u: Optional[SpanUnit], is_last: bool):
        cands = []
        if next_u is not None:
            cand = _merge_units(u, next_u, adopted_section_type=next_u.section_type, adopted_boundary_type=next_u.boundary_type)
            if (cand.end_char - cand.start_char) <= hard_max_chunk_chars:
                score = 0
                if u.section_type == next_u.section_type:
                    score += 4
                if _looks_incomplete_fragment(text[u.start_char:u.end_char].strip()):
                    score += 2
                if _looks_structural_fragment(text[next_u.start_char:next_u.end_char]):
                    score += 1
                # Prefer forward merge for short user queries preceding assistant text
                if text[u.start_char:u.end_char].strip().lower().startswith("user:") and "dialogue" in (next_u.section_type or ""):
                    score += 3
                cands.append((score, "forward", cand))
        if prev_u is not None:
            cand = _merge_units(prev_u, u, adopted_section_type=prev_u.section_type, adopted_boundary_type=prev_u.boundary_type)
            if (cand.end_char - cand.start_char) <= hard_max_chunk_chars:
                score = 0
                if prev_u.section_type == u.section_type:
                    score += 4
                if _span_len(prev_u) < int(hard_max_chunk_chars * 0.8):
                    score += 1
                if _looks_incomplete_fragment(text[u.start_char:u.end_char].strip()):
                    score += 1
                cands.append((score, "backward", cand))
        return cands

    # Pass 1: attach tiny headers to following chunks.
    attached: List[SpanUnit] = []
    i = 0
    while i < len(units):
        u = units[i]
        span_text = text[u.start_char:u.end_char]
        if u.section_type == "title_or_header" and _span_len(u) < max(60, int(min_chunk_chars * 0.8)) and i + 1 < len(units):
            nxt = units[i + 1]
            merged = _merge_units(u, nxt, adopted_section_type=nxt.section_type, adopted_boundary_type=nxt.boundary_type)
            if (merged.end_char - merged.start_char) <= hard_max_chunk_chars:
                attached.append(merged)
                i += 2
                continue
        attached.append(u)
        i += 1

    # Pass 2: aggressively merge abnormal short chunks.
    merged: List[SpanUnit] = []
    i = 0
    while i < len(attached):
        u = attached[i]
        prev_u = merged[-1] if merged else None
        next_u = attached[i + 1] if i + 1 < len(attached) else None
        is_last = i == len(attached) - 1

        if _must_merge(u, next_u, is_last):
            cands = _candidate(prev_u, u, next_u, is_last)
            if cands:
                _, direction, best = max(cands, key=lambda x: x[0])
                if direction == "forward":
                    merged.append(best)
                    i += 2
                    continue
                merged[-1] = best
                i += 1
                continue

        merged.append(u)
        i += 1

    # Pass 3: keep merging while any abnormal short chunks remain.
    changed = True
    current = merged
    while changed:
        changed = False
        out: List[SpanUnit] = []
        i = 0
        while i < len(current):
            u = current[i]
            prev_u = out[-1] if out else None
            next_u = current[i + 1] if i + 1 < len(current) else None
            is_last = i == len(current) - 1
            if _must_merge(u, next_u, is_last):
                cands = _candidate(prev_u, u, next_u, is_last)
                if cands:
                    _, direction, best = max(cands, key=lambda x: x[0])
                    if direction == "forward":
                        out.append(best)
                        i += 2
                        changed = True
                        continue
                    out[-1] = best
                    i += 1
                    changed = True
                    continue
            out.append(u)
            i += 1
        current = out

    return current

def process_units_span_first(text: str, units: List[SpanUnit], dialogue_mode: str, paragraph_group_sentences: int, list_group_items: int, min_chunk_chars: int, max_chunk_chars: int, hard_max_chunk_chars: int) -> List[SpanUnit]:
    out: List[SpanUnit] = []
    i = 0
    n = len(units)

    while i < n:
        u = units[i]

        if u.section_type == "dialogue_turn" and dialogue_mode == "turn_pair":
            if i + 1 < n and units[i + 1].section_type == "dialogue_turn":
                pair_start = u.start_char
                pair_end = units[i + 1].end_char
                if (pair_end - pair_start) <= hard_max_chunk_chars:
                    out.append(SpanUnit("dialogue_turn_pair", pair_start, pair_end, "dialogue_turn_pair"))
                else:
                    for a, b in split_long_dialogue_span(text, pair_start, pair_end, max_chunk_chars, hard_max_chunk_chars):
                        out.append(SpanUnit("dialogue_turn_pair", a, b, "dialogue_turn_pair"))
                i += 2
                continue
            else:
                if (u.end_char - u.start_char) <= hard_max_chunk_chars:
                    out.append(u)
                else:
                    for a, b in split_long_dialogue_span(text, u.start_char, u.end_char, max_chunk_chars, hard_max_chunk_chars):
                        out.append(SpanUnit("dialogue_turn", a, b, "dialogue_turn"))
                i += 1
                continue

        if u.section_type == "paragraph":
            for a, b in split_span_text_by_sentences(text, u.start_char, u.end_char, paragraph_group_sentences, min_chunk_chars, max_chunk_chars, hard_max_chunk_chars):
                out.append(SpanUnit("paragraph_sentence_group", a, b, "paragraph_sentence_group"))
            i += 1
            continue

        if u.section_type == "list_item":
            list_units = [u]
            j = i + 1
            while j < n and units[j].section_type == "list_item":
                list_units.append(units[j])
                j += 1
            offsets = [(lu.start_char, lu.end_char) for lu in list_units]
            grouped = _group_offsets_by_budget(
                text=text,
                offsets=offsets,
                min_chunk_chars=min_chunk_chars,
                max_chunk_chars=max_chunk_chars,
                hard_max_chunk_chars=hard_max_chunk_chars,
            )
            for a, b in grouped:
                if (b - a) <= hard_max_chunk_chars:
                    out.append(SpanUnit("list_group", a, b, "list_group"))
                else:
                    for sa, sb in hard_split_span(text, a, b, max_chunk_chars, hard_max_chunk_chars):
                        out.append(SpanUnit("list_group", sa, sb, "list_group"))
            i = j
            continue

        if (u.end_char - u.start_char) <= hard_max_chunk_chars:
            out.append(u)
        else:
            for a, b in hard_split_span(text, u.start_char, u.end_char, max_chunk_chars, hard_max_chunk_chars):
                out.append(SpanUnit(u.section_type, a, b, u.boundary_type))
        i += 1

    # final hard cap pass and merge pass
    capped: List[SpanUnit] = []
    for u in out:
        if (u.end_char - u.start_char) <= hard_max_chunk_chars:
            capped.append(u)
        else:
            if "dialogue" in u.section_type:
                splitter_out = split_long_dialogue_span(text, u.start_char, u.end_char, max_chunk_chars, hard_max_chunk_chars)
            else:
                splitter_out = hard_split_span(text, u.start_char, u.end_char, max_chunk_chars, hard_max_chunk_chars)
            for a, b in splitter_out:
                capped.append(SpanUnit(u.section_type, a, b, u.boundary_type))

    capped = _split_embedded_dialogue_boundaries(text, capped, hard_max_chunk_chars=hard_max_chunk_chars)
    return finalize_units_with_merge(text, capped, min_chunk_chars=min_chunk_chars, hard_max_chunk_chars=hard_max_chunk_chars)



# ============================================================
# Final output enforcement helpers
# ============================================================

FINAL_DIALOGUE_BOUNDARY_RE = re.compile(r"\n\n(?=(User:|Assistant:))")

def _split_chunk_record_on_dialogue_boundaries(ch: Dict[str, Any], cleaned_prompt: str) -> List[Dict[str, Any]]:
    """
    Force-split a finalized chunk record on embedded dialogue boundaries.
    This runs AFTER all earlier merge/split logic and is the last safeguard
    before writing outputs.
    """
    st = ch["start_char"]
    ed = ch["end_char"]
    span_text = cleaned_prompt[st:ed]
    matches = list(FINAL_DIALOGUE_BOUNDARY_RE.finditer(span_text))
    if not matches:
        return [ch]

    boundaries = [st]
    for m in matches:
        cut = st + m.start()
        if cut > boundaries[-1]:
            boundaries.append(cut)
    boundaries.append(ed)

    out = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        piece = cleaned_prompt[a:b]
        if not piece.strip():
            continue
        sec = ch.get("section_type", "paragraph_sentence_group")
        bnd = ch.get("boundary_type", sec)
        stripped = piece.lstrip()
        if stripped.startswith("User:") or stripped.startswith("Assistant:"):
            sec = "dialogue_turn"
            bnd = "dialogue_turn"
        out.append({
            **ch,
            "start_char": a,
            "end_char": b,
            "selection_text": piece,
            "num_chars": len(piece),
            "num_words": len(re.findall(r"\w+", piece)),
            "section_type": sec,
            "boundary_type": bnd,
        })
    return out or [ch]

def _is_final_substantive_user_query_text(s: str) -> bool:
    s2 = s.strip()
    if not s2.lower().startswith("user:"):
        return False
    payload = s2[5:].strip().lower()
    trivial = {
        "ok", "okay", "yes", "no", "thanks", "thank you", "continue", "go on",
        "more", "next", "again", "title", "rewrite"
    }
    if payload in trivial:
        return False
    words = [w for w in re.findall(r"[A-Za-z0-9_]+", payload) if w]
    if len(words) < 3 and "?" not in payload:
        return False
    return True

def _quarantine_reason(ch: Dict[str, Any], is_last: bool, total_chunks: int = 1) -> List[str]:
    reasons = []
    st = ch["selection_text"]
    n = ch["num_chars"]
    is_single = (total_chunks == 1)
    allow_short_user = (is_last or is_single) and _is_final_substantive_user_query_text(st)

    if "\n\nUser:" in st or "\n\nAssistant:" in st:
        reasons.append("embedded_dialogue_boundary")
    if n < 60 and not allow_short_user:
        reasons.append("short_chunk_lt_60")
    if (st.lstrip().startswith("User:") or st.lstrip().startswith("Assistant:")) and n < 80 and not allow_short_user:
        reasons.append("short_dialogue_lt_80")
    return reasons

def _final_force_split_chunk_records(
    semantic_chunks: List[Dict[str, Any]],
    cleaned_prompt: str,
    max_chunk_chars: int,
    hard_max_chunk_chars: int,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ch in semantic_chunks:
        start_char = int(ch.get("start_char", 0))
        end_char = int(ch.get("end_char", 0))
        if end_char - start_char <= hard_max_chunk_chars:
            out.append(ch)
            continue

        section_type = str(ch.get("section_type", "paragraph_sentence_group"))
        boundary_type = str(ch.get("boundary_type", section_type))
        if "dialogue" in section_type:
            spans = split_long_dialogue_span(cleaned_prompt, start_char, end_char, max_chunk_chars, hard_max_chunk_chars)
        else:
            spans = hard_split_span(cleaned_prompt, start_char, end_char, max_chunk_chars, hard_max_chunk_chars)

        if not spans:
            spans = [(start_char, min(end_char, start_char + hard_max_chunk_chars))]

        for a, b in spans:
            piece = cleaned_prompt[a:b]
            if not piece.strip():
                continue
            out.append({
                **ch,
                "start_char": a,
                "end_char": b,
                "selection_text": piece,
                "num_chars": len(piece),
                "num_words": len(piece.split()),
                "section_type": section_type,
                "boundary_type": boundary_type,
            })
    return out


def _final_enforce_and_quarantine_chunks(
    semantic_chunks: List[Dict[str, Any]],
    cleaned_prompt: str,
    max_chunk_chars: int,
    hard_max_chunk_chars: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Final pre-output enforcement:
    1. force-split any embedded dialogue boundaries
    2. hard-split any remaining oversized chunks
    3. apply final token-level hard cap
    4. quarantine any remaining problematic short chunks
    5. renumber surviving chunks/order_idx contiguously
    """
    expanded: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []

    for ch in semantic_chunks:
        expanded.extend(_split_chunk_record_on_dialogue_boundaries(ch, cleaned_prompt))

    expanded = _final_force_split_chunk_records(
        semantic_chunks=expanded,
        cleaned_prompt=cleaned_prompt,
        max_chunk_chars=max_chunk_chars,
        hard_max_chunk_chars=hard_max_chunk_chars,
    )
    expanded = _enforce_final_token_cap_on_chunk_records(expanded, cleaned_prompt)

    expanded = sorted(expanded, key=lambda x: (x["start_char"], x["end_char"]))

    kept: List[Dict[str, Any]] = []
    for idx, ch in enumerate(expanded):
        is_last = (idx == len(expanded) - 1)
        reasons = _quarantine_reason(ch, is_last=is_last, total_chunks=len(expanded))
        if reasons:
            _sel = ch.get("selection_text", "") or ""
            quarantined.append({
                "conversation_id": ch.get("conversation_id"),
                "chunk_id": ch.get("chunk_id"),
                "order_idx": ch.get("order_idx"),
                "section_type": ch.get("section_type"),
                "boundary_type": ch.get("boundary_type"),
                "num_chars": ch.get("num_chars", len(_sel)),
                "num_words": ch.get("num_words", len(_sel.split())),
                "align_source": ch.get("align_source", "native_span"),
                "current_section_title": ch.get("current_section_title", ""),
                "is_atomic": ch.get("is_atomic", True),
                "merge_parent_ids": ch.get("merge_parent_ids", []),
                "left_window_text": ch.get("left_window_text", ""),
                "right_window_text": ch.get("right_window_text", ""),
                "flags": reasons,
                "selection_text": _sel,
                "start_char": ch.get("start_char"),
                "end_char": ch.get("end_char"),
            })
            continue
        kept.append(ch)

    for new_idx, ch in enumerate(kept):
        ch["chunk_id"] = new_idx
        ch["order_idx"] = new_idx

    return kept, quarantined


def validate_semantic_chunk_spans(
    semantic_chunks: List[Dict[str, Any]],
    cleaned_prompt: str,
    strict: bool = True,
) -> List[Dict[str, Any]]:
    validated: List[Dict[str, Any]] = []
    prompt_len = len(cleaned_prompt)
    for ch in semantic_chunks:
        start_char = int(ch.get("start_char", 0))
        end_char = int(ch.get("end_char", 0))
        if start_char < 0 or end_char < start_char or end_char > prompt_len:
            raise ValueError(
                f"chunk span out of range for chunk_id={ch.get('chunk_id')} start={start_char} end={end_char} prompt_len={prompt_len}"
            )
        selection_text = str(ch.get("raw_selection_text", ch.get("selection_text", "")))
        span_text = cleaned_prompt[start_char:end_char]
        if selection_text != span_text:
            msg = (
                "selection_text does not match cleaned_prompt_text[start:end] "
                f"for chunk_id={ch.get('chunk_id')} start={start_char} end={end_char}"
            )
            if strict:
                raise ValueError(msg)
            fixed = dict(ch)
            fixed["raw_selection_text"] = span_text
            if "metadata_prefix" in fixed:
                fixed["selection_text"], fixed["metadata_prefix"] = _with_metadata_prefix(
                    selection_text=span_text,
                    title=str(fixed.get("current_section_title", "")),
                    section="",
                    max_tokens=CURRENT_CHUNK_TOKEN_CONFIG["metadata_max"],
                )
            else:
                fixed["selection_text"] = span_text
            fixed["num_chars"] = len(str(fixed.get("selection_text", "")))
            fixed["num_words"] = len(str(fixed.get("selection_text", "")).split())
            fixed["num_tokens"] = token_count(str(fixed.get("selection_text", "")))
            fixed["raw_num_tokens"] = token_count(span_text)
            ch = fixed
        validated.append(ch)
    return validated


def _collect_chunk_length_anomalies(
    semantic_chunks: List[Dict[str, Any]],
    conversation_id: str,
    raw_warn_tokens: int = 512,
    full_warn_tokens: int = 576,
) -> List[Dict[str, Any]]:
    anomalies: List[Dict[str, Any]] = []
    final_hard_cap = int(CURRENT_CHUNK_TOKEN_CONFIG["final_hard_cap"])
    soft_budget = int(CURRENT_CHUNK_TOKEN_CONFIG["max"])
    for ch in semantic_chunks:
        raw_text = str(ch.get("raw_selection_text", ch.get("selection_text", "")))
        full_text = str(ch.get("selection_text", ""))
        raw_tokens = int(ch.get("raw_num_tokens", token_count(raw_text)))
        full_tokens = int(ch.get("num_tokens", token_count(full_text)))
        flags: List[str] = []
        if raw_tokens > soft_budget:
            flags.append(f"raw_tokens_gt_soft_budget_{soft_budget}")
        if raw_tokens > raw_warn_tokens:
            flags.append(f"raw_tokens_gt_{raw_warn_tokens}")
        if full_tokens > full_warn_tokens:
            flags.append(f"tokens_with_metadata_gt_{full_warn_tokens}")
        if raw_tokens > final_hard_cap:
            flags.append(f"raw_tokens_gt_{final_hard_cap}")
        if full_tokens > final_hard_cap:
            flags.append(f"tokens_with_metadata_gt_{final_hard_cap}")
        if flags:
            anomalies.append({
                "conversation_id": conversation_id,
                "chunk_id": ch.get("chunk_id"),
                "order_idx": ch.get("order_idx"),
                "section_type": ch.get("section_type"),
                "boundary_type": ch.get("boundary_type"),
                "num_chars": int(ch.get("num_chars", len(full_text))),
                "raw_num_tokens": raw_tokens,
                "num_tokens": full_tokens,
                "current_section_title": ch.get("current_section_title", ""),
                "align_source": ch.get("align_source", "native_span"),
                "flags": flags,
                "selection_text": full_text,
                "start_char": ch.get("start_char"),
                "end_char": ch.get("end_char"),
            })
    return anomalies


def _annotate_token_budget_flags(semantic_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    soft_budget = int(CURRENT_CHUNK_TOKEN_CONFIG["max"])
    soft_preserve = int(CURRENT_CHUNK_TOKEN_CONFIG["soft_preserve"])
    for ch in semantic_chunks:
        raw_text = str(ch.get("raw_selection_text", ch.get("selection_text", "")))
        full_text = str(ch.get("selection_text", ""))
        raw_tokens = int(ch.get("raw_num_tokens", token_count(raw_text)))
        full_tokens = int(ch.get("num_tokens", token_count(full_text)))
        ch["over_soft_token_budget"] = 1 if raw_tokens > soft_budget else 0
        ch["over_soft_preserve_budget"] = 1 if raw_tokens > soft_preserve else 0
        ch["over_soft_token_budget_with_metadata"] = 1 if full_tokens > soft_preserve else 0
        ch["long_tail_merge"] = 1 if soft_budget < raw_tokens <= soft_preserve else 0
    return semantic_chunks


# ============================================================
# Build outputs
# ============================================================


def _infer_current_section_title(cleaned_prompt: str, start_char: int) -> str:
    prefix = cleaned_prompt[:start_char]
    matches = list(re.finditer(r"(?:^|\n)Section:\s*(.+?)\s*(?:\n|$)", prefix, re.IGNORECASE))
    if matches:
        return matches[-1].group(1).strip()
    if re.search(r"(?:^|\n)Abstract:\s*$", prefix, re.IGNORECASE):
        return "Abstract"
    title_match = re.search(r"(?:^|\n)Title:\s*(.+?)\s*(?:\n|$)", prefix, re.IGNORECASE)
    if title_match:
        return title_match.group(1).strip()
    return ""



def build_outputs_for_row(row: Dict[str, Any], args: argparse.Namespace) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    conversation_id = row["conversation_id"]
    cleaned_prompt = row["cleaned_prompt_text"]
    target_text = row["target_text"]
    policy = build_sample_policy(cleaned_prompt, str(row.get("category", "")))

    # ── Passage-list fast path ────────────────────────────────────────────────
    # When the input row was produced by the passage-list converter, each passage
    # is already a pre-defined chunk boundary.  We bypass the generic span-first
    # splitter and use the pre-computed passage_spans directly.  This guarantees
    # group_size == num_passages and preserves is_supporting labels for ranking.
    if row.get("prompt_recover_mode") == "passage_list":
        passage_spans = row.get("passage_spans", [])
        semantic_chunks = []
        for idx, ps in enumerate(passage_spans):
            start = int(ps.get("start_char", 0))
            end   = int(ps.get("end_char", 0))
            if end <= start:
                continue
            selection_text = cleaned_prompt[start:end]
            if not selection_text.strip():
                continue
            metadata_title = str(ps.get("title", ""))
            metadata_section = str(ps.get("section", ""))
            prefixed_selection_text, metadata_prefix = _with_metadata_prefix(
                selection_text=selection_text,
                title=metadata_title,
                section=metadata_section,
                max_tokens=CURRENT_CHUNK_TOKEN_CONFIG["metadata_max"],
            )
            semantic_chunks.append({
                "chunk_id":              idx,
                "order_idx":             idx,
                "selection_text":        prefixed_selection_text,
                "raw_selection_text":    selection_text,
                "metadata_prefix":       metadata_prefix,
                "start_char":            start,
                "end_char":              end,
                "num_chars":             len(prefixed_selection_text),
                "num_words":             len(prefixed_selection_text.split()),
                "num_tokens":            token_count(prefixed_selection_text),
                "raw_num_tokens":        token_count(selection_text),
                "boundary_type":         "passage_boundary",
                "section_type":          "passage",
                "current_section_title": metadata_title,
                "is_atomic":             True,
                "merge_parent_ids":      [idx],
                "left_window_text":      "",
                "right_window_text":     "",
                "align_source":          "passage_list",
                "is_supporting":         bool(ps.get("is_supporting", False)),
                "passage_idx":           int(ps.get("passage_idx", idx)),
                "has_direct_gold_evidence": bool(ps.get("is_supporting", False)),
                "best_direct_alignment_quality": "passage_level" if bool(ps.get("is_supporting", False)) else "none",
                "evidence_alignment_quality": "passage_level" if bool(ps.get("is_supporting", False)) else "none",
                "is_gold_context_candidate": bool(ps.get("is_supporting", False)),
                "same_gold_title": bool(ps.get("is_supporting", False)),
                "gold_overlap_token_ratio": 1.0 if bool(ps.get("is_supporting", False)) else 0.0,
                "gold_overlap_char_ratio": 1.0 if bool(ps.get("is_supporting", False)) else 0.0,
                "distance_to_nearest_gold_chunk": 0 if bool(ps.get("is_supporting", False)) else -1,
            })
        # If span detection failed to find any passage, fall through to generic path
        if semantic_chunks:
            semantic_chunks = _enforce_final_token_cap_on_chunk_records(
                semantic_chunks,
                cleaned_prompt,
                title_getter=lambda ch: str(ch.get("current_section_title", "")),
                section_getter=lambda ch: "",
            )
            semantic_chunks = validate_semantic_chunk_spans(
                semantic_chunks,
                cleaned_prompt,
                strict=args.strict_span_validation,
            )
            semantic_chunks = _annotate_token_budget_flags(semantic_chunks)
            quarantined_chunks: List[Dict[str, Any]] = _collect_chunk_length_anomalies(
                semantic_chunks,
                conversation_id=conversation_id,
            )
            # Re-number
            for new_idx, ch in enumerate(semantic_chunks):
                ch["chunk_id"]   = new_idx
                ch["order_idx"]  = new_idx
            # Attach stable chunk hashes and source_doc_id
            for ch in semantic_chunks:
                hash_text = str(ch.get("raw_selection_text", ch["selection_text"]))
                ch["chunk_hash"]   = stable_chunk_hash(conversation_id, ch["start_char"], ch["end_char"], hash_text)
                ch["source_doc_id"] = row.get("source_doc_id", conversation_id)
            semantic_chunks = annotate_chunk_recall_metadata(semantic_chunks, cleaned_prompt,
                                                              parse_last_user_query_text(cleaned_prompt), policy)
            answer_texts = [str(x) for x in row.get("answers", []) if x]
            if target_text:
                answer_texts.append(str(target_text))
            answer_token_sets = [af_token_set(a) for a in answer_texts if str(a).strip()]
            category_low = str(row.get("category", "")).lower()
            support_title_keys = {key(x) for x in row.get("supporting_titles", []) if str(x).strip()}
            chunk_aux: List[Dict[str, Any]] = []
            for ch in semantic_chunks:
                ch_text = str(ch.get("selection_text", ""))
                ch_low = ch_text.lower()
                ch_tokens = af_token_set(ch_text)
                answer_exact = any(a and a.lower() in ch_low for a in answer_texts if len(a.strip()) >= 3)
                answer_overlap = max((af_overlap_set_ratio(s, ch_tokens) for s in answer_token_sets), default=0.0)
                query_overlap_score = float(ch.get("query_overlap_score", 0.0) or 0.0)
                bridge_score = float(ch.get("bridge_score", 0.0) or 0.0)
                has_gold_support = bool(ch.get("is_supporting", False))
                has_direct_gold = bool(ch.get("has_direct_gold_evidence", False))
                align_quality = str(ch.get("best_direct_alignment_quality", "none") or "none")
                title_match = key(ch.get("current_section_title", "")) in support_title_keys
                qasper_answer_gold = category_low == "qasper" and (answer_exact or answer_overlap >= 0.90)
                strong_gold = qasper_answer_gold or (has_gold_support and (answer_exact or answer_overlap >= 0.88 or has_direct_gold or align_quality in {"sentence_level", "span_level", "paragraph_level", "passage_level"}))
                support_score = (
                    0.52 * answer_overlap
                    + 0.30 * query_overlap_score
                    + 0.18 * bridge_score
                    + (0.10 if answer_exact else 0.0)
                    + (0.08 if title_match else 0.0)
                )
                context_candidate = (
                    title_match
                    or has_gold_support
                    or has_direct_gold
                    or align_quality != "none"
                    or (query_overlap_score >= 0.72 and bridge_score >= 0.40 and title_match)
                )
                answer_overlap_contexted = (
                    answer_exact and (
                        title_match
                        or has_gold_support
                        or has_direct_gold
                        or align_quality != "none"
                    )
                ) or (
                    answer_overlap >= 0.92 and (
                        title_match
                        or has_gold_support
                        or has_direct_gold
                        or align_quality != "none"
                    )
                )
                strong_soft = (
                    answer_overlap_contexted
                    or (title_match and answer_overlap >= 0.55 and query_overlap_score >= 0.22)
                    or (query_overlap_score >= 0.88 and bridge_score >= 0.62 and title_match)
                )
                weak_soft = (
                    (title_match and (query_overlap_score >= 0.26 or bridge_score >= 0.20 or support_score >= 0.60))
                    or (answer_exact and query_overlap_score >= 0.22)
                    or (answer_overlap >= 0.84)
                    or query_overlap_score >= 0.72
                    or (query_overlap_score >= 0.58 and bridge_score >= 0.44)
                    or support_score >= 0.58
                )
                ch["answer_overlap_score"] = float(answer_overlap)
                ch["_tmp_answer_exact"] = 1 if answer_exact else 0
                ch["_tmp_query_overlap"] = float(query_overlap_score)
                ch["_tmp_bridge_score"] = float(bridge_score)
                ch["_tmp_support_score"] = float(support_score)
                ch["_tmp_title_match"] = 1 if title_match else 0
                ch["_tmp_context_candidate"] = 1 if context_candidate else 0
                if strong_gold:
                    ch["label_gain"] = 3
                    ch["true_label"] = 3
                    ch["must_recall"] = 1
                    ch["candidate_recall"] = 0
                    ch["safe_drop"] = 0
                    ch["recall_label"] = "must_recall"
                    ch["label_quality"] = "gold_support_or_answer"
                    ch["label_source"] = "supporting_fact" if has_gold_support else "answer_overlap"
                else:
                    ch["label_gain"] = 0
                    ch["true_label"] = 0
                    ch["must_recall"] = 0
                    ch["candidate_recall"] = 0
                    ch["safe_drop"] = 1
                    ch["recall_label"] = "safe_drop"
                    ch["label_quality"] = "negative"
                    ch["label_source"] = "none"
                    chunk_aux.append(ch)
                ch["_tmp_strong_soft"] = 1 if strong_soft else 0
                ch["_tmp_weak_soft"] = 1 if weak_soft else 0

            strong_candidates = [
                ch for ch in chunk_aux
                if ch["_tmp_strong_soft"] and ch["_tmp_context_candidate"]
            ]
            strong_candidates.sort(key=lambda c: (c["_tmp_support_score"], c["_tmp_title_match"], c["answer_overlap_score"], c["_tmp_query_overlap"]), reverse=True)
            for ch in strong_candidates[:2]:
                ch["label_gain"] = 2
                ch["true_label"] = 2
                ch["candidate_recall"] = 1
                ch["safe_drop"] = 0
                ch["recall_label"] = "candidate_recall"
                ch["label_quality"] = "strong_soft_candidate"
                ch["label_source"] = "gold_context" if ch["_tmp_title_match"] else ("answer_overlap" if ((ch["_tmp_answer_exact"] and (bool(ch.get("is_supporting", False)) or bool(ch.get("has_direct_gold_evidence", False)) or str(ch.get("best_direct_alignment_quality", "none") or "none") != "none")) or (ch["answer_overlap_score"] >= 0.92 and (bool(ch.get("is_supporting", False)) or bool(ch.get("has_direct_gold_evidence", False)) or str(ch.get("best_direct_alignment_quality", "none") or "none") != "none"))) else "query_bridge")

            weak_candidates = [
                ch for ch in chunk_aux
                if ch["label_gain"] == 0 and ch["_tmp_weak_soft"]
            ]
            weak_candidates.sort(key=lambda c: (c["_tmp_answer_exact"], c["_tmp_title_match"], c["_tmp_support_score"], c["_tmp_query_overlap"], c["_tmp_bridge_score"]), reverse=True)
            for ch in weak_candidates[:5]:
                ch["label_gain"] = 1
                ch["true_label"] = 1
                ch["must_recall"] = 0
                ch["candidate_recall"] = 0
                ch["safe_drop"] = 0
                ch["recall_label"] = "weak_relevance"
                ch["label_quality"] = "weak_gold_context" if ch["_tmp_title_match"] else ("weak_answer_overlap" if ch["answer_overlap_score"] >= 0.88 or ch["_tmp_answer_exact"] else "weak_query_bridge")
                ch["label_source"] = "gold_context" if ch["_tmp_title_match"] else ("answer_overlap" if ch["answer_overlap_score"] >= 0.88 or ch["_tmp_answer_exact"] else "query_bridge")

            for ch in semantic_chunks:
                ch.pop("_tmp_answer_exact", None)
                ch.pop("_tmp_query_overlap", None)
                ch.pop("_tmp_bridge_score", None)
                ch.pop("_tmp_support_score", None)
                ch.pop("_tmp_title_match", None)
                ch.pop("_tmp_context_candidate", None)
                ch.pop("_tmp_strong_soft", None)
                ch.pop("_tmp_weak_soft", None)
            tail_ref   = cleaned_prompt[-args.tail_reference_chars:] if args.tail_reference_chars > 0 else cleaned_prompt
            tail_words = af_content_words(tail_ref)
            query_text  = parse_last_user_query_text(cleaned_prompt)
            query_words = parse_query_words(cleaned_prompt)
            flat_rows: List[Dict[str, Any]] = []
            for ch in semantic_chunks:
                chunk_words = af_content_words(ch["selection_text"])
                q_jacc  = af_jaccard(chunk_words, query_words)
                q_overlap = af_overlap_ratio(chunk_words, query_words)
                center  = (ch["start_char"] + ch["end_char"]) / 2.0
                center_ratio = center / max(1, len(cleaned_prompt))
                dist_from_tail_ratio = 1.0 - center_ratio
                flat_rows.append({
                    "conversation_id":   conversation_id,
                    "category":          row.get("category", ""),
                    "split":             row.get("split", ""),
                    "source_doc_id":     row.get("source_doc_id", conversation_id),
                    "chunk_builder_version": "atfree_v17_universal_token_passage_list",
                    "prompt_recover_mode": "passage_list",
                    "query_text":        query_text,
                    "item_id":           f"{conversation_id}__chunk_{ch['order_idx']}",
                    "chunk_hash":        ch.get("chunk_hash", ""),
                    "chunk_id":          ch["chunk_id"],
                    "order_idx":         ch["order_idx"],
                    "section_type":      ch["section_type"],
                    "current_section_title": ch.get("current_section_title", ""),
                    "boundary_type":     ch["boundary_type"],
                    "start_char":        ch["start_char"],
                    "end_char":          ch["end_char"],
                    "anchor_num_chars":  ch["num_chars"],
                    "anchor_num_words":  ch["num_words"],
                    "selection_text":    ch["selection_text"],
                    "raw_selection_text": ch.get("raw_selection_text", ch["selection_text"]),
                    "metadata_prefix":   ch.get("metadata_prefix", ""),
                    "anchor_num_tokens": int(ch.get("num_tokens", token_count(ch["selection_text"]))),
                    "raw_anchor_num_tokens": int(ch.get("raw_num_tokens", token_count(ch.get("raw_selection_text", ch["selection_text"])))),
                    "over_soft_token_budget": int(ch.get("over_soft_token_budget", 0)),
                    "over_soft_preserve_budget": int(ch.get("over_soft_preserve_budget", 0)),
                    "over_soft_token_budget_with_metadata": int(ch.get("over_soft_token_budget_with_metadata", 0)),
                    "long_tail_merge": int(ch.get("long_tail_merge", 0)),
                    "is_supporting":     ch.get("is_supporting", False),
                    "passage_idx":       ch.get("passage_idx", ch["order_idx"]),
                    "recall_label":      ch.get("recall_label", ""),
                    "must_recall":       ch.get("must_recall", 0),
                    "candidate_recall":  ch.get("candidate_recall", 0),
                    "safe_drop":         ch.get("safe_drop", 0),
                    "true_label":        ch.get("true_label", 0),
                    "label_gain":        ch.get("label_gain", 0),
                    "label_quality":     ch.get("label_quality", ""),
                    "label_source":      ch.get("label_source", ""),
                    "answer_overlap_score": ch.get("answer_overlap_score", 0.0),
                    "af_query_jaccard":  float(q_jacc),
                    "af_query_overlap":  float(q_overlap),
                    "af_tail_jaccard":   af_jaccard(chunk_words, tail_words),
                    "af_tail_overlap":   af_overlap_ratio(chunk_words, tail_words),
                    "af_chunk_num_chars": float(ch["num_chars"]),
                    "af_chunk_num_words": float(ch["num_words"]),
                    "af_chunk_unique_content_words": float(len(set(chunk_words))),
                    "af_chunk_center_ratio": float(center_ratio),
                    "af_chunk_dist_from_tail_ratio": float(dist_from_tail_ratio),
                    "af_is_dialogue":    0.0,
                    "af_is_code":        0.0,
                    "af_is_list":        0.0,
                    "af_is_mixed":       0.0,
                    "af_prompt_chars":   float(len(cleaned_prompt)),
                    "af_num_chunks_in_row": float(len(semantic_chunks)),
                })
            grouped_row = {
                "conversation_id":   conversation_id,
                "category":          row.get("category", ""),
                "split":             row.get("split", ""),
                "source_doc_id":     row.get("source_doc_id", conversation_id),
                "chunk_builder_version": "atfree_v17_universal_token_passage_list",
                "prompt_recover_mode": "passage_list",
                "query_text":        query_text,
                "recovered_prompt_text":  row["raw_prompt_text"],
                "cleaned_prompt_text":    cleaned_prompt,
                "recovered_target_text":  target_text,
                "answers":           row.get("answers", []),
                "supporting_titles": row.get("supporting_titles", []),
                "context_start_char": row.get("context_start_char", 0),
                "cleanup_stats":     row["cleanup_stats"],
                "policy":            policy,
                "semantic_chunks":   semantic_chunks,
                "chunk_summary": {
                    "num_chunks":        len(semantic_chunks),
                    "min_chunk_chars":   min((ch["num_chars"] for ch in semantic_chunks), default=0),
                    "max_chunk_chars":   max((ch["num_chars"] for ch in semantic_chunks), default=0),
                    "mean_chunk_chars":  sum(ch["num_chars"] for ch in semantic_chunks) / max(1, len(semantic_chunks)),
                    "section_type_counter": {"passage": len(semantic_chunks)},
                    "align_source_counter": {"passage_list": len(semantic_chunks)},
                    "recall_source_counter": {},
                    "min_action_counter": {},
                    "overlap_tokens": CURRENT_CHUNK_TOKEN_CONFIG["overlap"],
                    "chunks_may_overlap_within_document": CURRENT_CHUNK_TOKEN_CONFIG["overlap"] > 0,
                },
            }
            raw_row = {
                "conversation_id":   conversation_id,
                "category":          row.get("category", ""),
                "split":             row.get("split", ""),
                "source_doc_id":     row.get("source_doc_id", conversation_id),
                "cleaned_prompt_text": cleaned_prompt,
                "target_text":       target_text,
                "num_chunks":        len(semantic_chunks),
            }
            return raw_row, flat_rows, grouped_row, list(quarantined_chunks)

    # ── Generic span-first path (non-passage-list rows) ───────────────────────
    atomic_units = build_atomic_units_from_lines(cleaned_prompt)
    final_units = process_units_span_first(
        text=cleaned_prompt,
        units=atomic_units,
        dialogue_mode=args.dialogue_mode,
        paragraph_group_sentences=args.paragraph_group_sentences,
        list_group_items=args.list_group_items,
        min_chunk_chars=args.min_chunk_chars,
        max_chunk_chars=args.max_chunk_chars,
        hard_max_chunk_chars=args.hard_max_chunk_chars,
    )

    semantic_chunks = []
    for idx, u in enumerate(final_units):
        selection_text = cleaned_prompt[u.start_char:u.end_char]
        if not selection_text.strip():
            continue
        current_section_title = _infer_current_section_title(cleaned_prompt, u.start_char)
        semantic_chunks.append({
            "chunk_id": idx,
            "order_idx": idx,
            "selection_text": selection_text,
            "start_char": u.start_char,
            "end_char": u.end_char,
            "num_chars": len(selection_text),
            "num_words": len(selection_text.split()),
            "boundary_type": u.boundary_type,
            "section_type": u.section_type,
            "current_section_title": current_section_title,
            "is_atomic": True,
            "merge_parent_ids": [idx],
            "left_window_text": "",
            "right_window_text": "",
            "align_source": "native_span",
        })

    context_start_char = int(row.get("context_start_char", 0) or 0)
    if context_start_char > 0:
        context_chunks = []
        dropped_prefix_chunks = []
        for ch in semantic_chunks:
            start = int(ch.get("start_char", 0))
            end = int(ch.get("end_char", 0))
            if end <= context_start_char:
                dropped_prefix_chunks.append(ch)
                continue
            if start < context_start_char < end:
                fixed = dict(ch)
                fixed["start_char"] = context_start_char
                fixed["selection_text"] = cleaned_prompt[context_start_char:end]
                fixed["num_chars"] = len(fixed["selection_text"])
                fixed["num_words"] = len(fixed["selection_text"].split())
                fixed["boundary_type"] = "context_trimmed_" + str(fixed.get("boundary_type", ""))
                context_chunks.append(fixed)
            else:
                context_chunks.append(ch)
        semantic_chunks = context_chunks

    semantic_chunks, quarantined_chunks = _final_enforce_and_quarantine_chunks(
        semantic_chunks,
        cleaned_prompt,
        max_chunk_chars=args.max_chunk_chars,
        hard_max_chunk_chars=args.hard_max_chunk_chars,
    )
    semantic_chunks = validate_semantic_chunk_spans(
        semantic_chunks,
        cleaned_prompt,
        strict=args.strict_span_validation,
    )
    semantic_chunks = _annotate_token_budget_flags(semantic_chunks)

    # Final safety fallback: if strict quarantine removes every chunk,
    # rescue the longest non-empty chunk instead of failing the sample.
    if not semantic_chunks:
        rescue_pool = []
        if quarantined_chunks:
            rescue_pool = sorted(
                [q for q in quarantined_chunks if q.get("selection_text", "").strip()],
                key=lambda x: (x.get("num_chars", 0), -(x.get("start_char", 0))),
                reverse=True,
            )
        if rescue_pool:
            rescued = dict(rescue_pool[0])
            rescued["chunk_id"] = 0
            rescued["order_idx"] = 0
            semantic_chunks = [rescued]
            quarantined_chunks = quarantined_chunks[1:]
        else:
            raise ValueError("no_semantic_chunks")

    max_seen = max(ch["num_chars"] for ch in semantic_chunks)
    if max_seen > args.hard_max_chunk_chars:
        raise ValueError(f"postcheck_chunk_too_long max_seen={max_seen} hard_max={args.hard_max_chunk_chars}")

    tail_ref = cleaned_prompt[-args.tail_reference_chars:] if args.tail_reference_chars > 0 else cleaned_prompt
    tail_words = af_content_words(tail_ref)
    query_text = parse_last_user_query_text(cleaned_prompt)
    query_words = parse_query_words(cleaned_prompt)
    semantic_chunks = annotate_chunk_recall_metadata(semantic_chunks, cleaned_prompt, query_text, policy)

    # Attach stable metadata after final quarantine/renumbering.  This makes
    # feature/label/evaluation joins auditable across reruns and prevents
    # chunk_id drift from silently corrupting experiments.
    for ch in semantic_chunks:
        hash_text = str(ch.get("raw_selection_text", ch["selection_text"]))
        ch["chunk_hash"] = stable_chunk_hash(conversation_id, ch["start_char"], ch["end_char"], hash_text)
        ch["source_doc_id"] = row.get("source_doc_id", conversation_id)

    flat_rows: List[Dict[str, Any]] = []
    anomalies: List[Dict[str, Any]] = list(quarantined_chunks)
    for ch in semantic_chunks:
        chunk_words = af_content_words(ch["selection_text"])
        q_jacc = af_jaccard(chunk_words, query_words)
        q_overlap = af_overlap_ratio(chunk_words, query_words)
        center = (ch["start_char"] + ch["end_char"]) / 2.0
        center_ratio = center / max(1, len(cleaned_prompt))
        dist_from_tail_ratio = 1.0 - center_ratio

        flat_rows.append({
            "conversation_id": conversation_id,
            "category": row.get("category", ""),
            "split": row.get("split", ""),
            "source_doc_id": row.get("source_doc_id", conversation_id),
            "chunk_builder_version": "atfree_v17_universal_token_chunking",
            "prompt_recover_mode": row["prompt_recover_mode"],
            "query_text": query_text,
            "item_id": f"{conversation_id}__chunk_{ch['order_idx']}",
            "chunk_hash": ch.get("chunk_hash", ""),
            "chunk_id": ch["chunk_id"],
            "order_idx": ch["order_idx"],
            "section_type": ch["section_type"],
            "current_section_title": ch.get("current_section_title", ""),
            "boundary_type": ch["boundary_type"],
            "start_char": ch["start_char"],
            "end_char": ch["end_char"],
            "anchor_num_chars": ch["num_chars"],
            "anchor_num_words": ch["num_words"],
            "selection_text": ch["selection_text"],
            "raw_selection_text": ch.get("raw_selection_text", ch["selection_text"]),
            "metadata_prefix": ch.get("metadata_prefix", ""),
            "anchor_num_tokens": int(ch.get("num_tokens", token_count(ch["selection_text"]))),
            "raw_anchor_num_tokens": int(ch.get("raw_num_tokens", token_count(ch.get("raw_selection_text", ch["selection_text"])))),
            "over_soft_token_budget": int(ch.get("over_soft_token_budget", 0)),
            "over_soft_preserve_budget": int(ch.get("over_soft_preserve_budget", 0)),
            "over_soft_token_budget_with_metadata": int(ch.get("over_soft_token_budget_with_metadata", 0)),
            "long_tail_merge": int(ch.get("long_tail_merge", 0)),
            "af_query_jaccard": float(q_jacc),
            "af_query_overlap": float(q_overlap),
            "af_tail_jaccard": af_jaccard(chunk_words, tail_words),
            "af_tail_overlap": af_overlap_ratio(chunk_words, tail_words),
            "af_chunk_num_chars": float(ch["num_chars"]),
            "af_chunk_num_words": float(ch["num_words"]),
            "af_chunk_unique_content_words": float(len(set(chunk_words))),
            "af_chunk_center_ratio": float(center_ratio),
            "af_chunk_dist_from_tail_ratio": float(dist_from_tail_ratio),
            "af_is_dialogue": 1.0 if "dialogue" in ch["section_type"] else 0.0,
            "af_is_code": 1.0 if "code" in ch["section_type"] else 0.0,
            "af_is_list": 1.0 if "list" in ch["section_type"] else 0.0,
            "af_is_mixed": 1.0 if ch["section_type"] == "mixed" else 0.0,
            "af_prompt_chars": float(len(cleaned_prompt)),
            "af_num_chunks_in_row": float(len(semantic_chunks)),
        })

    grouped_row = {
        "conversation_id": conversation_id,
        "category": row.get("category", ""),
        "split": row.get("split", ""),
        "source_doc_id": row.get("source_doc_id", conversation_id),
        "chunk_builder_version": "atfree_v17_universal_token_chunking",
        "prompt_recover_mode": row["prompt_recover_mode"],
        "query_text": query_text,
        "recovered_prompt_text": row["raw_prompt_text"],
        "cleaned_prompt_text": cleaned_prompt,
        "recovered_target_text": target_text,
        "answers": row.get("answers", []),
        "target_strategy": row.get("target_strategy", ""),
        "target_answer_index": row.get("target_answer_index", None),
        "num_reference_answers": row.get("num_reference_answers", 0),
        "preprocess_provenance": row.get("preprocess_provenance", {}),
        "context_start_char": row.get("context_start_char", 0),
        "cleanup_stats": row["cleanup_stats"],
        "policy": policy,
        "semantic_chunks": semantic_chunks,
        "chunk_summary": {
            "num_chunks": len(semantic_chunks),
            "prompt_chars_raw": len(row["raw_prompt_text"]),
            "prompt_chars_cleaned": len(cleaned_prompt),
            "target_chars": len(target_text),
            "min_chunk_chars": min((ch["num_chars"] for ch in semantic_chunks), default=0),
            "max_chunk_chars": max((ch["num_chars"] for ch in semantic_chunks), default=0),
            "mean_chunk_chars": statistics.mean([ch["num_chars"] for ch in semantic_chunks]) if semantic_chunks else 0.0,
            "section_type_counter": dict(Counter([ch["section_type"] for ch in semantic_chunks])),
            "section_title_counter": dict(Counter([ch.get("current_section_title", "") for ch in semantic_chunks if ch.get("current_section_title", "")])),
            "align_source_counter": dict(Counter([ch.get("align_source", "native_span") for ch in semantic_chunks])),
            "recall_source_counter": dict(Counter([ch.get("primary_recall_source", "unknown") for ch in semantic_chunks])),
            "min_action_counter": dict(Counter([ch.get("min_action", "DROP") for ch in semantic_chunks])),
            "overlap_tokens": CURRENT_CHUNK_TOKEN_CONFIG["overlap"],
            "chunks_may_overlap_within_document": CURRENT_CHUNK_TOKEN_CONFIG["overlap"] > 0,
        },
    }

    raw_row = {
        "conversation_id": conversation_id,
        "category": row.get("category", ""),
        "split": row.get("split", ""),
        "source_doc_id": row.get("source_doc_id", conversation_id),
        "chunk_builder_version": "atfree_v17_universal_token_chunking",
        "prompt_recover_mode": row["prompt_recover_mode"],
        "query_text": query_text,
        "raw_prompt_text": row["raw_prompt_text"],
        "cleaned_prompt_text": cleaned_prompt,
        "target_text": target_text,
        "answers": row.get("answers", []),
        "target_strategy": row.get("target_strategy", ""),
        "target_answer_index": row.get("target_answer_index", None),
        "num_reference_answers": row.get("num_reference_answers", 0),
        "preprocess_provenance": row.get("preprocess_provenance", {}),
        "context_start_char": row.get("context_start_char", 0),
        "cleanup_stats": row["cleanup_stats"],
    }

    for ch in semantic_chunks:
        st = ch["selection_text"]
        flags = []
        if ch["num_chars"] < 60:
            flags.append("short_chunk_lt_60")
        if "\n\nUser:" in st or "\n\nAssistant:" in st:
            flags.append("embedded_dialogue_boundary")
        if (st.lstrip().startswith("User:") or st.lstrip().startswith("Assistant:")) and ch["num_chars"] < 80:
            flags.append("short_dialogue_lt_80")
        if flags:
            anomalies.append({
                "conversation_id": conversation_id,
                "chunk_id": ch["chunk_id"],
                "order_idx": ch["order_idx"],
                "section_type": ch["section_type"],
                "num_chars": ch["num_chars"],
                "flags": flags,
                "selection_text": st,
            })
    return raw_row, flat_rows, grouped_row, anomalies


# ============================================================
# Main
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input_jsonl", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--dialogue_mode", choices=["turn", "turn_pair"], default="turn_pair")
    p.add_argument("--paragraph_group_sentences", type=int, default=2)
    p.add_argument("--list_group_items", type=int, default=2)
    p.add_argument("--tail_reference_chars", type=int, default=320)
    p.add_argument("--min_chunk_chars", type=int, default=80)
    p.add_argument("--max_chunk_chars", type=int, default=220)
    p.add_argument("--hard_max_chunk_chars", type=int, default=360)
    p.add_argument(
        "--tokenizer_name_or_path",
        default="",
        help="Tokenizer used for universal chunking. If empty, falls back to regex tokenization.",
    )
    p.add_argument("--tokenizer_trust_remote_code", action="store_true")
    p.add_argument("--target_chunk_tokens", type=int, default=320)
    p.add_argument("--min_chunk_tokens", type=int, default=224)
    p.add_argument("--max_chunk_tokens", type=int, default=384)
    p.add_argument("--stride_tokens", type=int, default=224)
    p.add_argument("--metadata_prefix_max_tokens", type=int, default=32)
    p.add_argument("--soft_preserve_tokens", type=int, default=512)
    p.add_argument("--soft_split_limit_tokens", type=int, default=640)
    p.add_argument("--final_hard_cap_tokens", type=int, default=640)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument(
        "--strict_span_validation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail if selection_text does not match cleaned_prompt_text[start:end]; default is to auto-repair span text.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configured_chunk_tokens = configure_chunk_token_config(args)
    configure_tokenizer(args)
    ensure_dir(args.output_dir)

    input_rows = load_jsonl(args.input_jsonl)
    if args.max_samples > 0:
        input_rows = input_rows[:args.max_samples]

    raw_out: List[Dict[str, Any]] = []
    flat_out: List[Dict[str, Any]] = []
    grouped_out: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    anomalies_out: List[Dict[str, Any]] = []

    summary_counter = Counter()
    chunk_sizes: List[int] = []
    chunk_body_token_sizes: List[int] = []
    chunk_with_metadata_token_sizes: List[int] = []
    dataset_raw_token_sizes: Dict[str, List[int]] = {}
    dataset_full_token_sizes: Dict[str, List[int]] = {}

    for i, row in enumerate(input_rows, start=1):
        conversation_id = str(pick(row, ["conversation_id", "group_id", "id", "sample_id"], str(i)))
        try:
            norm = normalize_input_row(row, str(i))
            raw_row, flat_rows, grouped_row, anomalies = build_outputs_for_row(norm, args)

            raw_out.append(raw_row)
            flat_out.extend(flat_rows)
            grouped_out.append(grouped_row)
            anomalies_out.extend(anomalies)

            for fr in flat_rows:
                chunk_sizes.append(int(fr["anchor_num_chars"]))
                raw_tok = int(fr.get("raw_anchor_num_tokens", 0))
                full_tok = int(fr.get("anchor_num_tokens", 0))
                chunk_body_token_sizes.append(raw_tok)
                chunk_with_metadata_token_sizes.append(full_tok)
                ds = str(fr.get("category", "unknown"))
                dataset_raw_token_sizes.setdefault(ds, []).append(raw_tok)
                dataset_full_token_sizes.setdefault(ds, []).append(full_tok)
                summary_counter[fr["section_type"]] += 1
            summary_counter["samples_ok"] += 1

        except Exception as e:
            summary_counter["samples_failed"] += 1
            summary_counter[f"error::{type(e).__name__}"] += 1
            failures.append({
                "conversation_id": conversation_id,
                "row_index": i,
                "error_type": type(e).__name__,
                "error_message": str(e),
            })

    # Write output files without versioned suffixes.  All outputs are written
    # into the provided output directory using simple file names.  This makes
    # it easier to consume the generated files downstream without having to
    # strip off a version suffix such as `_v3_2`.
    raw_path = os.path.join(args.output_dir, "raw_data.jsonl")
    flat_path = os.path.join(args.output_dir, "flat_data.jsonl")
    grouped_path = os.path.join(args.output_dir, "grouped_data.jsonl")
    summary_path = os.path.join(args.output_dir, "preprocess_summary.json")
    failures_path = os.path.join(args.output_dir, "preprocess_failures.jsonl")
    anomalies_path = os.path.join(args.output_dir, "preprocess_anomalies.jsonl")

    # Persist the generated artefacts.  Using non-versioned file names
    # ensures that callers only need to know the base name of each file.
    write_jsonl(raw_path, raw_out)
    write_jsonl(flat_path, flat_out)
    write_jsonl(grouped_path, grouped_out)
    write_jsonl(failures_path, failures)
    write_jsonl(anomalies_path, anomalies_out)

    observed_mean_chunk_chars = statistics.mean(chunk_sizes) if chunk_sizes else 0.0
    observed_median_chunk_chars = statistics.median(chunk_sizes) if chunk_sizes else 0.0
    observed_min_chunk_chars = min(chunk_sizes) if chunk_sizes else 0
    observed_max_chunk_chars = max(chunk_sizes) if chunk_sizes else 0

    def _percentile(xs: List[int], q: float) -> float:
        if not xs:
            return 0.0
        ys = sorted(xs)
        idx = min(len(ys) - 1, max(0, int(len(ys) * q)))
        return float(ys[idx])

    def _ratio_over(xs: List[int], threshold: int) -> float:
        if not xs:
            return 0.0
        return sum(1 for x in xs if x > threshold) / float(len(xs))

    dataset_raw_token_percentiles = {
        ds: {
            "p90": _percentile(vals, 0.90),
            "p95": _percentile(vals, 0.95),
            "p99": _percentile(vals, 0.99),
            "max": max(vals) if vals else 0,
        }
        for ds, vals in dataset_raw_token_sizes.items()
    }
    dataset_full_token_percentiles = {
        ds: {
            "p90": _percentile(vals, 0.90),
            "p95": _percentile(vals, 0.95),
            "p99": _percentile(vals, 0.99),
            "max": max(vals) if vals else 0,
        }
        for ds, vals in dataset_full_token_sizes.items()
    }

    summary = {
        "input_jsonl": args.input_jsonl,
        "num_input_rows": len(input_rows),
        "num_raw_rows": len(raw_out),
        "num_flat_rows": len(flat_out),
        "num_grouped_rows": len(grouped_out),
        "num_failures": len(failures),
        "mean_chunk_chars": observed_mean_chunk_chars,
        "median_chunk_chars": observed_median_chunk_chars,
        "min_chunk_chars": observed_min_chunk_chars,
        "max_chunk_chars": observed_max_chunk_chars,
        "observed_mean_chunk_chars": observed_mean_chunk_chars,
        "observed_median_chunk_chars": observed_median_chunk_chars,
        "observed_min_chunk_chars": observed_min_chunk_chars,
        "observed_max_chunk_chars": observed_max_chunk_chars,
        "chunk_body_token_len": {
            "mean": statistics.mean(chunk_body_token_sizes) if chunk_body_token_sizes else 0.0,
            "median": statistics.median(chunk_body_token_sizes) if chunk_body_token_sizes else 0.0,
            "min": min(chunk_body_token_sizes) if chunk_body_token_sizes else 0,
            "max": max(chunk_body_token_sizes) if chunk_body_token_sizes else 0,
            "p90": _percentile(chunk_body_token_sizes, 0.90),
            "p95": _percentile(chunk_body_token_sizes, 0.95),
            "p99": _percentile(chunk_body_token_sizes, 0.99),
        },
        "chunk_with_metadata_token_len": {
            "mean": statistics.mean(chunk_with_metadata_token_sizes) if chunk_with_metadata_token_sizes else 0.0,
            "median": statistics.median(chunk_with_metadata_token_sizes) if chunk_with_metadata_token_sizes else 0.0,
            "min": min(chunk_with_metadata_token_sizes) if chunk_with_metadata_token_sizes else 0,
            "max": max(chunk_with_metadata_token_sizes) if chunk_with_metadata_token_sizes else 0,
            "p90": _percentile(chunk_with_metadata_token_sizes, 0.90),
            "p95": _percentile(chunk_with_metadata_token_sizes, 0.95),
            "p99": _percentile(chunk_with_metadata_token_sizes, 0.99),
        },
        "raw_token_ratio_over_thresholds": {
            ">448": _ratio_over(chunk_body_token_sizes, 448),
            ">512": _ratio_over(chunk_body_token_sizes, 512),
            ">640": _ratio_over(chunk_body_token_sizes, 640),
        },
        "full_token_ratio_over_thresholds": {
            ">448": _ratio_over(chunk_with_metadata_token_sizes, 448),
            ">512": _ratio_over(chunk_with_metadata_token_sizes, 512),
            ">576": _ratio_over(chunk_with_metadata_token_sizes, 576),
            ">640": _ratio_over(chunk_with_metadata_token_sizes, 640),
        },
        "dataset_wise_raw_token_p90_p95_p99": dataset_raw_token_percentiles,
        "dataset_wise_full_token_p90_p95_p99": dataset_full_token_percentiles,
        "section_type_counter": {k: v for k, v in summary_counter.items() if not k.startswith("samples_") and not k.startswith("error::")},
        "summary_counter": dict(summary_counter),
        "script_version": "atfree_preprocess_v17_universal_token_chunking",
        "config": {
            "dialogue_mode": args.dialogue_mode,
            "paragraph_group_sentences": args.paragraph_group_sentences,
            "list_group_items": args.list_group_items,
            "tail_reference_chars": args.tail_reference_chars,
            "min_chunk_chars": args.min_chunk_chars,
            "max_chunk_chars": args.max_chunk_chars,
            "hard_max_chunk_chars": args.hard_max_chunk_chars,
            "strict_span_validation": bool(args.strict_span_validation),
            "oracle_target_overlap_features_removed": True,
            "tokenizer_name_or_path": args.tokenizer_name_or_path,
            "tokenizer_backend": "transformers" if TOKENIZER is not None else "regex_fallback",
            "universal_chunking_protocol": {
                "target_chunk_tokens": args.target_chunk_tokens,
                "min_chunk_tokens": args.min_chunk_tokens,
                "max_chunk_tokens": args.max_chunk_tokens,
                "stride_tokens": args.stride_tokens,
                "overlap_tokens": configured_chunk_tokens["overlap"],
                "metadata_prefix_max_tokens": args.metadata_prefix_max_tokens,
                "soft_preserve_tokens": args.soft_preserve_tokens,
                "soft_split_limit_tokens": args.soft_split_limit_tokens,
                "final_hard_cap_tokens": args.final_hard_cap_tokens,
                "multi_document_chunks_cross_document_boundary": False,
                "metadata_prefix_enabled": True,
            },
        },
        "configured_chunk_limits": {
            "generic_fallback_min_chunk_chars": args.min_chunk_chars,
            "generic_fallback_max_chunk_chars": args.max_chunk_chars,
            "generic_fallback_hard_max_chunk_chars": args.hard_max_chunk_chars,
            "target_chunk_tokens": configured_chunk_tokens["target"],
            "min_chunk_tokens": configured_chunk_tokens["min"],
            "max_chunk_tokens": configured_chunk_tokens["max"],
            "stride_tokens": configured_chunk_tokens["stride"],
            "overlap_tokens": configured_chunk_tokens["overlap"],
            "metadata_prefix_max_tokens": configured_chunk_tokens["metadata_max"],
            "soft_preserve_tokens": configured_chunk_tokens["soft_preserve"],
            "soft_split_limit_tokens": configured_chunk_tokens["soft_split_limit"],
            "final_hard_cap_tokens": configured_chunk_tokens["final_hard_cap"],
        },
        "num_anomalies": len(anomalies_out),
        "notes": [
            "SPAN-FIRST: chunk boundaries are spans first, text second",
            "cleaned_prompt_text is the authoritative reference space",
            "semantic chunks are span-aligned selection units; passage-list chunks may overlap by the configured token window",
            "no text-first align-back step is used",
            "natural-boundary splitting is preferred before any hard cut",
            "a stronger final merge pass reduces short structural fragments",
            "failures are written to preprocess_failures.jsonl",
            "anomalies are written to preprocess_anomalies.jsonl",
            "if quarantine removes all chunks, the longest chunk is rescued as a last resort",
            "target-overlap oracle features are intentionally not emitted",
            "each chunk includes chunk_hash and source_doc_id for strict joins",
            "summary max_chunk_chars is the observed output maximum in characters; token chunk limits are recorded under configured_chunk_limits",
            "UNIVERSAL CHUNKING: passage-list rows use tokenizer-based chunking with a 320-token target, 224-token stride, semantic-boundary soft splitting up to 640 tokens, and only abnormal chunks beyond that are force-split",
            "metadata prefix uses title/section/passage name when available and is capped at 32 tokens",
            "multi-document QA chunks never cross passage/document boundaries",
        ],
    }
    write_json(summary_path, summary)

    # Print the locations of the generated output files so callers can locate them.
    print(raw_path)
    print(flat_path)
    print(grouped_path)
    print(summary_path)
    print(failures_path)


if __name__ == "__main__":
    main()
