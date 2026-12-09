#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert raw LongBench JSONL into AtFree grouped JSONL.

This script is intentionally limited to preprocessing before Stage1.
Its output is designed to be consumed by:
1) data/scripts/stage1/extract_features.py
2) eval/atfree_eval/evaluate_atfree_optimized.py

Usage example:
  python data/scripts/convert_longbench_to_atfree.py \
    --longbench_dir "datasets/LongBench/data" \
    --subset qasper \
    --output "data/longbench_atfree/qasper/grouped_qasper_budget1.jsonl" \
    --max_samples 0 \
    --chunk_size 512
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

JsonObj = Dict[str, Any]


def chunk_text_with_offsets(text: str, chunk_size: int = 512) -> List[Tuple[str, int, int]]:
    words = text.split()
    if not words:
        return []

    chunks: List[Tuple[str, int, int]] = []
    search_pos = 0
    current_words: List[str] = []
    current_len = 0
    chunk_start = -1
    last_word_end = -1

    for word in words:
        word_start = text.find(word, search_pos)
        if word_start < 0:
            continue
        word_end = word_start + len(word)
        search_pos = word_end
        word_len = len(word) + 1

        if not current_words:
            current_words = [word]
            current_len = word_len
            chunk_start = word_start
            last_word_end = word_end
            continue

        if current_len + word_len > chunk_size:
            chunk_text = text[chunk_start:last_word_end]
            chunks.append((chunk_text, chunk_start, last_word_end))
            current_words = [word]
            current_len = word_len
            chunk_start = word_start
            last_word_end = word_end
        else:
            current_words.append(word)
            current_len += word_len
            last_word_end = word_end

    if current_words and chunk_start >= 0 and last_word_end >= 0:
        chunk_text = text[chunk_start:last_word_end]
        chunks.append((chunk_text, chunk_start, last_word_end))

    return chunks


def make_cleaned_prompt_text(question: str, context: str) -> str:
    q = (question or "").strip()
    ctx = (context or "").strip()
    if q:
        return f"Question: {q}\n\nContext:\n{ctx}"
    return f"Context:\n{ctx}"


def context_char_offset_in_cleaned_prompt(question: str) -> int:
    q = (question or "").strip()
    if q:
        return len(f"Question: {q}\n\nContext:\n")
    return len("Context:\n")


def estimate_token_cost(text: str) -> int:
    return max(1, len((text or "").split()))


def build_items(chunk_specs: List[Tuple[str, int, int]]) -> List[JsonObj]:
    items: List[JsonObj] = []
    total = max(1.0, float(len(chunk_specs)))
    for idx, (chunk_text, start_char, end_char) in enumerate(chunk_specs):
        item = {
            "chunk_id": idx,
            "order_idx": idx,
            "selection_text": chunk_text,
            "text": chunk_text,
            "start_char": start_char,
            "end_char": end_char,
            "token_cost": estimate_token_cost(chunk_text),
            "num_words": len(chunk_text.split()),
            "stage1_rank": idx + 1,
            "stage1_rank_ratio": (idx + 1) / total,
            "stage1_score": 1.0 / float(idx + 1),
            "stage1_protected": 0,
            "safe_drop": 0,
            "must_recall": 0,
            "candidate_recall": 0,
        }
        items.append(item)
    return items


def normalize_answers(sample: JsonObj) -> List[str]:
    answers = sample.get("answers", [])
    if isinstance(answers, str):
        return [answers]
    if isinstance(answers, list):
        return [str(x) for x in answers if str(x).strip()]
    if answers is None:
        return []
    return [str(answers)]


def convert_sample(sample: JsonObj, dataset_name: str, idx: int, chunk_size: int) -> JsonObj:
    context = str(sample.get("context", "") or "").strip()
    input_text = str(sample.get("input", "") or "").strip()
    answers = normalize_answers(sample)

    cleaned_prompt_text = make_cleaned_prompt_text(input_text, context)
    context_offset = context_char_offset_in_cleaned_prompt(input_text)
    chunk_specs = chunk_text_with_offsets(context, chunk_size=chunk_size)

    semantic_chunks: List[JsonObj] = []
    for i, (chunk_content, start_char, end_char) in enumerate(chunk_specs):
        prompt_start_char = context_offset + start_char
        prompt_end_char = context_offset + end_char
        semantic_chunks.append(
            {
                "conversation_id": hashlib.md5(f"{dataset_name}_{idx}_{input_text[:200]}".encode("utf-8")).hexdigest(),
                "chunk_id": i,
                "order_idx": i,
                "text": chunk_content,
                "selection_text": chunk_content,
                "start_char": prompt_start_char,
                "end_char": prompt_end_char,
                "token_cost": estimate_token_cost(chunk_content),
                "num_words": len(chunk_content.split()),
                "source_doc_id": f"{dataset_name}_{idx}",
            }
        )

    items = build_items(
        [(chunk_text, context_offset + start_char, context_offset + end_char) for chunk_text, start_char, end_char in chunk_specs]
    )
    conversation_id = hashlib.md5(f"{dataset_name}_{idx}_{input_text[:200]}".encode("utf-8")).hexdigest()
    target_text = str(answers[0]).strip() if answers else ""

    for it in items:
        it["conversation_id"] = conversation_id
        it["source_doc_id"] = f"{dataset_name}_{idx}"

    return {
        "conversation_id": conversation_id,
        "dataset_name": f"longbench_{dataset_name}",
        "task_group": f"longbench_{dataset_name}",
        "source_doc_id": f"{dataset_name}_{idx}",
        "question": input_text,
        "input": input_text,
        "context": context,
        "cleaned_prompt_text": cleaned_prompt_text,
        "answers": answers,
        "target_text": target_text,
        "all_classes": sample.get("all_classes", []),
        "length": sample.get("length", 0),
        "semantic_chunks": semantic_chunks,
        "original_items": [dict(it) for it in items],
        "remaining_items_stage1": [dict(it) for it in items],
        "stage2_items": [dict(it) for it in items],
        "original_chunk_count": len(items),
        "num_chunks": len(semantic_chunks),
        "final_budget_ratio": 1.0,
    }


def resolve_input_file(longbench_dir: Path, subset: str) -> Path:
    candidates = [
        longbench_dir / f"{subset}.jsonl",
        longbench_dir / f"longbench_{subset}.jsonl",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find LongBench input for subset={subset!r} under {longbench_dir}. "
        f"Tried: {[str(p) for p in candidates]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--longbench_dir", default=str(Path(__file__).resolve().parents[2] / "datasets" / "LongBench" / "data"))
    parser.add_argument("--subset", default="qasper", help="LongBench subset name")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[2] / "data" / "longbench_converted.jsonl"))
    parser.add_argument("--max_samples", type=int, default=0, help="<=0 means all samples")
    parser.add_argument("--chunk_size", type=int, default=512)
    args = parser.parse_args()

    input_file = resolve_input_file(Path(args.longbench_dir), args.subset)
    output_file = Path(args.output)

    print(f"Reading from: {input_file}")
    print(f"Writing to: {output_file}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    converted: List[JsonObj] = []
    with input_file.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if args.max_samples > 0 and idx >= args.max_samples:
                break
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            converted_sample = convert_sample(sample, args.subset, idx, args.chunk_size)
            converted.append(converted_sample)
            if (idx + 1) % 10 == 0:
                print(f"Converted {idx + 1} samples...", flush=True)

    with output_file.open("w", encoding="utf-8") as f:
        for sample in converted:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"Done! Converted {len(converted)} samples to {output_file}")


if __name__ == "__main__":
    main()
