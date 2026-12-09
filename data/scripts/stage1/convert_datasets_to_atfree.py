#!/usr/bin/env python3
"""Convert source datasets to AtFree passage-list format.

Output per row:
  {
    "conversation_id": str,
    "input":           str,   # question text
    "target":          str,   # gold answer
    "passages": [
      {"title": str, "text": str, "is_supporting": bool, "passage_idx": int},
      ...
    ],
    "supporting_titles": [str, ...],
    "split":       str,
    "category":    str,
    "doc_id":      str,
    "source_doc_id": str,     # backward-compatible alias of doc_id
  }

Each passage becomes exactly one chunk in the preprocessor.
is_supporting=True passages carry the positive ranking label.
This gives every QA sample group_size == num_passages (8-12 for
HotpotQA/2Wiki/MuSiQue), giving the ranker a meaningful ranking task.

Usage:
  python convert_datasets_to_atfree.py --dataset all --output_dir ./converted/
  python convert_datasets_to_atfree.py --dataset hotpotqa --split train --output_dir ./converted/
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

ROOT_DATA = Path(__file__).resolve().parents[3] / "datasets"


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows):>6} rows -> {path}")


def clean(t: Any) -> str:
    if t is None:
        return ""
    return re.sub(r"\s+", " ", str(t)).strip()


def with_doc_ids(row: Dict[str, Any], raw_doc_id: Any) -> Dict[str, Any]:
    doc_id = str(raw_doc_id)
    row["doc_id"] = doc_id
    row["source_doc_id"] = doc_id
    return row


def join_sents(sents: List[str]) -> str:
    return " ".join(s.strip() for s in sents if s.strip())


def _load_arrow(path: Path):
    import pyarrow as pa
    try:
        reader = pa.ipc.open_file(path)
    except pa.lib.ArrowInvalid:
        reader = pa.ipc.open_stream(path)
    return reader.read_all()


# ── HotpotQA ─────────────────────────────────────────────────

def iter_hotpotqa(split: str) -> Iterator[Dict[str, Any]]:
    import pyarrow as pa
    ds_path = ROOT_DATA / "hotpotqa"
    arrow_map = {
        "train": sorted(ds_path.glob("hotpot_qa-train-*.arrow")),
        "val":   [ds_path / "hotpot_qa-validation.arrow"],
        "test":  [ds_path / "hotpot_qa-validation.arrow"],
    }
    files = arrow_map.get(split, [])
    if not files or not files[0].exists():
        raise FileNotFoundError(f"HotpotQA arrow not found for split={split} in {ds_path}")
    tbl = pa.concat_tables([_load_arrow(f) for f in files])
    for i in range(tbl.num_rows):
        row = {k: tbl.column(k)[i].as_py() for k in tbl.schema.names}
        ctx = row.get("context", {}) or {}
        titles     = ctx.get("title", [])     if isinstance(ctx, dict) else []
        sents_list = ctx.get("sentences", []) if isinstance(ctx, dict) else []
        sf  = row.get("supporting_facts", {}) or {}
        sup = set(sf.get("title", [])) if isinstance(sf, dict) else set()
        passages = []
        for idx, (t, s) in enumerate(zip(titles, sents_list)):
            text = join_sents(s) if isinstance(s, list) else clean(s)
            if not text:
                continue
            passages.append({
                "title":         t,
                "text":          text,
                "is_supporting": t in sup,
                "passage_idx":   idx,
            })
        if not passages:
            continue
        yield with_doc_ids({
            "conversation_id":   f"hotpotqa_{split}_{row.get('id', i)}",
            "input":             clean(row.get("question", "")),
            "target":            clean(row.get("answer", "")),
            "passages":          passages,
            "supporting_titles": sorted(sup),
            "split":             split,
            "category":          "hotpotqa",
        }, row.get("id", i))


# ── 2WikiMultiHopQA ──────────────────────────────────────────

def iter_2wiki(split: str) -> Iterator[Dict[str, Any]]:
    split_map = {"train": "train.json", "val": "dev.json", "test": "dev.json"}
    fpath = ROOT_DATA / "2WikiMulti" / "data_ids" / split_map[split]
    if not fpath.exists():
        raise FileNotFoundError(f"2WikiMulti not found: {fpath}")
    with fpath.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        data = list(data.values())
    for i, row in enumerate(data):
        ctx_raw = row.get("context", [])
        sf  = row.get("supporting_facts", [])
        sup = {s[0] for s in sf if isinstance(s, list) and s}
        passages = []
        if isinstance(ctx_raw, list):
            for idx, item in enumerate(ctx_raw):
                if isinstance(item, list) and len(item) == 2:
                    title, sents = item
                    text = join_sents(sents) if isinstance(sents, list) else clean(sents)
                    if not text:
                        continue
                    passages.append({
                        "title":         title,
                        "text":          text,
                        "is_supporting": title in sup,
                        "passage_idx":   idx,
                    })
        if not passages:
            continue
        yield with_doc_ids({
            "conversation_id":   f"2wiki_{split}_{row.get('_id', i)}",
            "input":             clean(row.get("question", "")),
            "target":            clean(row.get("answer", "")),
            "passages":          passages,
            "supporting_titles": sorted(sup),
            "split":             split,
            "category":          "2wikimultihopqa",
        }, row.get("_id", i))


# ── MuSiQue ──────────────────────────────────────────────────

def iter_musique(split: str) -> Iterator[Dict[str, Any]]:
    ds_path = ROOT_DATA / "MuSiQue"
    arrow_map = {
        "train": ds_path / "mu_si_que-train.arrow",
        "val":   ds_path / "mu_si_que-validation.arrow",
        "test":  ds_path / "mu_si_que-validation.arrow",
    }
    fpath = arrow_map.get(split)
    if not fpath or not fpath.exists():
        raise FileNotFoundError(f"MuSiQue arrow not found for split={split}")
    tbl = _load_arrow(fpath)
    for i in range(tbl.num_rows):
        row = {k: tbl.column(k)[i].as_py() for k in tbl.schema.names}
        if not row.get("answerable", True):
            continue
        paras = row.get("paragraphs", []) or []
        passages = []
        for idx, p in enumerate(paras):
            if not isinstance(p, dict):
                continue
            title = clean(p.get("title", ""))
            text  = clean(p.get("paragraph_text", ""))
            if not text:
                continue
            passages.append({
                "title":         title,
                "text":          text,
                "is_supporting": bool(p.get("is_supporting", False)),
                "passage_idx":   idx,
            })
        if not passages:
            continue
        sup = [p["title"] for p in passages if p["is_supporting"]]
        yield with_doc_ids({
            "conversation_id":   f"musique_{split}_{row.get('id', i)}",
            "input":             clean(row.get("question", "")),
            "target":            clean(row.get("answer", "")),
            "passages":          passages,
            "supporting_titles": sup,
            "split":             split,
            "category":          "musique",
        }, row.get("id", i))


# ── Qasper ───────────────────────────────────────────────────

def _qasper_best_answer(ans_item: Any) -> str:
    if not isinstance(ans_item, dict):
        return clean(ans_item)
    for key in ("answer_string", "extractive_spans", "free_form_answer"):
        val = ans_item.get(key)
        if isinstance(val, list):
            for c in [clean(v) for v in val if v]:
                if c.lower() not in {"yes", "no", "unanswerable", ""}:
                    return c
            cands = [clean(v) for v in val if v]
            if cands:
                return cands[0]
        elif val:
            return clean(val)
    yn = ans_item.get("yes_no")
    return "yes" if yn is True else ("no" if yn is False else "")


def _qasper_evidence_strings(ans_item: Any) -> List[str]:
    if not isinstance(ans_item, dict):
        return []
    out: List[str] = []
    for key in ("highlighted_evidence", "evidence", "extractive_spans"):
        val = ans_item.get(key)
        if isinstance(val, list):
            out.extend(clean(v) for v in val if clean(v))
        elif val:
            out.append(clean(val))
    # keep longest first so high-quality evidence matches dominate
    uniq = []
    seen = set()
    for s in sorted(out, key=len, reverse=True):
        low = s.lower()
        if low and low not in seen:
            uniq.append(s)
            seen.add(low)
    return uniq


def _qasper_passage_matches_evidence(passage_text: str, evidence_strings: List[str]) -> bool:
    ptxt = clean(passage_text)
    if not ptxt:
        return False
    low = ptxt.lower()
    pset = set(re.findall(r"[A-Za-z0-9_]+", low))
    for ev in evidence_strings:
        evc = clean(ev)
        if len(evc) < 16:
            continue
        evlow = evc.lower()
        if evlow in low or low in evlow:
            return True
        eset = set(re.findall(r"[A-Za-z0-9_]+", evlow))
        if len(eset) >= 6:
            overlap = len(pset & eset) / float(max(1, len(eset)))
            if overlap >= 0.82:
                return True
    return False


def _qasper_build_paragraph_passages(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    passages: List[Dict[str, Any]] = []
    abstract = clean(row.get("abstract", ""))
    if abstract:
        passages.append({
            "title": "Abstract",
            "text": abstract,
            "is_supporting": False,
            "passage_idx": 0,
        })
    ft = row.get("full_text", {}) or {}
    sec_names = (ft.get("section_name", []) or []) if isinstance(ft, dict) else []
    paras_list = (ft.get("paragraphs", []) or []) if isinstance(ft, dict) else []
    for sec, paras in zip(sec_names, paras_list):
        if not isinstance(paras, list):
            paras = [str(paras)]
        title = clean(sec) or "Section"
        for para in paras:
            txt = clean(para)
            if not txt:
                continue
            passages.append({
                "title": title,
                "text": txt,
                "is_supporting": False,
                "passage_idx": len(passages),
            })
    return passages


def iter_qasper(split: str) -> Iterator[Dict[str, Any]]:
    split_map = {"train": "train.jsonl", "val": "validation.jsonl", "test": "test.jsonl"}
    fpath = ROOT_DATA / "qasper" / split_map[split]
    if not fpath.exists():
        raise FileNotFoundError(f"Qasper not found: {fpath}")
    paper_idx = 0
    with fpath.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            paper_id = str(row.get("id", paper_idx))

            passages = _qasper_build_paragraph_passages(row)

            if not passages:
                paper_idx += 1
                continue

            qas = row.get("qas", {}) or {}
            questions    = qas.get("question", []) or []
            answers_list = qas.get("answers",  []) or []

            for qi, (q, ans_container) in enumerate(zip(questions, answers_list)):
                q = clean(q)
                if not q:
                    continue
                cands: List[str] = []
                evidence_strings: List[str] = []
                if isinstance(ans_container, dict):
                    for ans_item in (ans_container.get("answer", []) or []):
                        a = _qasper_best_answer(ans_item)
                        if a:
                            cands.append(a)
                        evidence_strings.extend(_qasper_evidence_strings(ans_item))
                if not cands:
                    continue
                q_passages: List[Dict[str, Any]] = []
                supporting_titles: List[str] = []
                for p in passages:
                    matched = _qasper_passage_matches_evidence(p["text"], evidence_strings)
                    pp = dict(p)
                    pp["is_supporting"] = bool(matched)
                    q_passages.append(pp)
                    if matched:
                        supporting_titles.append(pp["title"])
                yield with_doc_ids({
                    "conversation_id":   f"qasper_{split}_{paper_id}_q{qi}",
                    "input":             q,
                    "target":            cands[0],
                    "passages":          q_passages,
                    "supporting_titles": supporting_titles,
                    "all_answers":       cands,
                    "split":             split,
                    "category":          "qasper",
                }, paper_id)
            paper_idx += 1


# ── QMSum ────────────────────────────────────────────────────


def _qmsum_join_transcript(turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    passages: List[Dict[str, Any]] = []
    for idx, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        speaker = clean(turn.get("speaker", "")) or "Speaker"
        content = clean(turn.get("content", ""))
        if not content:
            continue
        passages.append({
            "title": speaker,
            "text": f"{speaker}: {content}",
            "is_supporting": False,
            "passage_idx": idx,
        })
    return passages


def iter_qmsum(split: str) -> Iterator[Dict[str, Any]]:
    split_map = {"train": "train.jsonl", "val": "val.jsonl", "test": "test.jsonl"}
    fpath = ROOT_DATA / "QMSum_official" / "data" / "ALL" / "jsonl" / split_map[split]
    if not fpath.exists():
        raise FileNotFoundError(f"QMSum not found: {fpath}")

    with fpath.open("r", encoding="utf-8") as f:
        for doc_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            passages = _qmsum_join_transcript(row.get("meeting_transcripts", []) or [])
            if not passages:
                continue

            all_queries: List[tuple[str, Dict[str, Any]]] = []
            for q_idx, qobj in enumerate(row.get("general_query_list", []) or []):
                if isinstance(qobj, dict):
                    all_queries.append((f"general_{q_idx}", qobj))
            for q_idx, qobj in enumerate(row.get("specific_query_list", []) or []):
                if isinstance(qobj, dict):
                    all_queries.append((f"specific_{q_idx}", qobj))

            for qname, qobj in all_queries:
                query = clean(qobj.get("query", ""))
                answer = clean(qobj.get("answer", ""))
                if not query or not answer:
                    continue
                yield with_doc_ids({
                    "conversation_id": f"qmsum_{split}_{doc_idx}_{qname}",
                    "input": query,
                    "target": answer,
                    "passages": passages,
                    "supporting_titles": [],
                    "split": split,
                    "category": "qmsum",
                }, f"qmsum_{split}_{doc_idx}")


# ── Registry & CLI ────────────────────────────────────────────

DATASETS = {
    "hotpotqa":        iter_hotpotqa,
    "2wikimultihopqa": iter_2wiki,
    "musique":         iter_musique,
    "qasper":          iter_qasper,
    "qmsum":           iter_qmsum,
}
SPLITS = ["train", "val", "test"]


def convert_one(dataset: str, split: str, output_dir: Path, max_rows: int = 0) -> Path:
    rows, skipped = [], 0
    for row in DATASETS[dataset](split):
        if not row.get("input") or not row.get("passages") or not row.get("target"):
            skipped += 1
            continue
        rows.append(row)
        if max_rows > 0 and len(rows) >= max_rows:
            break
    out = output_dir / f"{dataset}_{split}.jsonl"
    write_jsonl(out, rows)
    if skipped:
        print(f"  skipped {skipped} rows (missing question/passages/answer)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all",
                    choices=list(DATASETS) + ["all"])
    ap.add_argument("--split", default="all",
                    choices=SPLITS + ["all"])
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_rows", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    splits   = SPLITS          if args.split   == "all" else [args.split]

    for ds in datasets:
        for sp in splits:
            print(f"\n[{ds}  {sp}]")
            try:
                convert_one(ds, sp, out_dir, args.max_rows)
            except FileNotFoundError as e:
                print(f"  SKIP: {e}")
            except Exception as e:
                print(f"  ERROR: {e}", file=sys.stderr)
                raise


if __name__ == "__main__":
    main()

