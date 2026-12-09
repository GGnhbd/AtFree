#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract AtFree attention-free features directly from grouped_labels.jsonl / grouped_labels_v2.jsonl.

This script is for the case where grouped_data.jsonl is unavailable.
It reconstructs chunk text from grouped label rows using:
  cleaned_prompt_text[start_char:end_char]

Outputs:
- flat feature jsonl (one row per chunk)
- summary txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

JsonObj = Dict[str, Any]

WORD_RE = re.compile(r"[A-Za-z0-9_]+")
CAP_WORD_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
ACRONYM_RE = re.compile(r"\b[A-Z]{2,}(?:[0-9]+)?\b")
ENUM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.MULTILINE)
QUESTION_RE = re.compile(r"[?？]")
COLON_RE = re.compile(r"[:：]")

# Base English stopwords
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "so", "to", "of",
    "in", "on", "for", "with", "at", "by", "from", "as", "is", "are", "was",
    "were", "be", "been", "being", "this", "that", "these", "those", "it",
    "its", "he", "she", "they", "them", "you", "your", "i", "we", "our",
    "me", "my", "his", "her", "their", "do", "does", "did", "can", "could",
    "will", "would", "should", "may", "might", "about", "into", "than",
    "such", "how", "what", "why", "when", "where", "which", "who", "whom",
    "also", "there", "here", "have", "has", "had", "not", "no", "yes"
}

# Extend STOPWORDS with a minimal set of common Chinese stopwords.  This list is
# intentionally small to avoid over-filtering content words.  Users may
# customize this list as needed.
STOPWORDS.update({
    "的", "了", "是", "我", "有", "和", "也", "就", "在", "不", "人", "他", "她", "你", "我们",
    "他们", "但是", "如果", "那么", "因为", "所以", "还是", "这个", "那个", "这些", "那些"
})

CODE_KEYWORDS = {
    "def", "class", "if", "else", "elif", "for", "while", "return",
    "import", "from", "public", "private", "protected", "static",
    "const", "var", "let", "function", "try", "catch", "finally",
    "switch", "case", "break", "continue", "throw", "lambda",
    "include", "void", "int", "float", "double", "string", "bool"
}

# A set of discourse markers used to detect rhetorical structure. These terms
# capture contrast, causality and other discourse relations that often
# indicate transitions or important information. See recent ACL/EMNLP work on
# discourse cues for summarization and information salience.
DISCOURSE_MARKERS = {
    "however", "therefore", "thus", "moreover", "furthermore",
    "meanwhile", "consequently", "hence", "nevertheless", "nonetheless",
    "in addition", "in contrast", "on the other hand", "additionally",
    "besides", "instead", "otherwise", "still"
}

NUMERIC_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?$")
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
CITATION_RE = re.compile(r"\[[0-9,;\-\s]+\]|\([A-Z][A-Za-z_\-]+(?:\s+et\s+al\.)?,?\s+\d{4}[a-z]?\)")
FORMULA_RE = re.compile(r"(?:\$[^$]{1,120}\$|\\\(|\\\)|\\\[|\\\]|[A-Za-z]_[A-Za-z0-9]+|[A-Za-z]\^[A-Za-z0-9]+|[∑Σ∏π√≈≤≥≠∞])")
TABLE_LIKE_RE = re.compile(r"(?:\|[^\n]+\||\t|\b(?:table|column|row)\b|\d+\s*[,&]\s*\d+\s*[,&]\s*\d+)", re.IGNORECASE)
DEFINITION_RE = re.compile(r"\b(?:is defined as|is called|refers to|denotes|means|we define|defined by)\b|(?:定义为|称为|指的是|表示)", re.IGNORECASE)
COMPARISON_RE = re.compile(r"\b(?:compared with|compared to|versus|vs\.?|than|whereas|while|in contrast|unlike|similar to)\b|(?:相比|对比|而|不同于|类似于)", re.IGNORECASE)
CAUSAL_RE = re.compile(r"\b(?:because|therefore|thus|hence|due to|leads to|results in|causes?|consequently|so that)\b|(?:因为|因此|所以|导致|由于|从而)", re.IGNORECASE)
ABSTRACT_RE = re.compile(r"\b(?:abstract|overview|summary|motivation)\b|(?:摘要|概述)", re.IGNORECASE)
CONCLUSION_RE = re.compile(r"\b(?:conclusion|conclusions|discussion|future work)\b|(?:结论|讨论|未来工作)", re.IGNORECASE)
METHOD_RE = re.compile(r"\b(?:method|methods|methodology|approach|model|algorithm|implementation|experiment setup)\b|(?:方法|模型|算法|实现)", re.IGNORECASE)
RESULT_RE = re.compile(r"\b(?:result|results|evaluation|experiment|experiments|performance|accuracy|f1|rouge)\b|(?:结果|实验|评估|性能|准确率)", re.IGNORECASE)

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str) -> str:
    if not path or not os.path.exists(path) or os.path.isdir(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_json(path: str, obj: JsonObj) -> None:
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_int(v: Any, default: int = -1) -> int:
    try:
        return int(v)
    except Exception:
        return default


def safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return default
        return x
    except Exception:
        return default


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    return str(text)


def all_words(text: str) -> List[str]:
    """
    Tokenize text into a list of lowercased tokens.  Supports basic
    Latin/ASCII word extraction as well as rudimentary Chinese word
    segmentation when non‑ASCII characters are detected.  Chinese
    segmentation uses jieba if available; otherwise, single characters
    are returned.  Tokens are returned in lowercased form.
    """
    if not text:
        return []
    # Detect the presence of CJK characters; if found, attempt jieba segmentation
    try:
        if any('\u4e00' <= ch <= '\u9fff' for ch in text):
            try:
                import jieba  # type: ignore
                words = [w.strip() for w in jieba.lcut(text) if w.strip()]
            except Exception:
                # Fallback: treat each CJK character as a token
                words = [ch for ch in text if not ch.isspace()]
        else:
            words = WORD_RE.findall(text)
    except Exception:
        words = WORD_RE.findall(text)
    return [w.lower() for w in words]


def content_words(text: str) -> List[str]:
    """
    Return content words (non‑stopwords, length > 1) from a piece of text.  The
    stopword list covers both English and a minimal set of Chinese words.
    """
    toks = all_words(text)
    out: List[str] = []
    for t in toks:
        # Skip single-character tokens except when they are Chinese characters
        if len(t) == 1 and not ('\u4e00' <= t <= '\u9fff'):
            continue
        if t in STOPWORDS:
            continue
        out.append(t)
    return out


def bigrams(tokens: Sequence[str]) -> List[str]:
    if len(tokens) < 2:
        return []
    return [tokens[i] + " " + tokens[i + 1] for i in range(len(tokens) - 1)]


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / float(max(1, len(sa | sb)))


def overlap_ratio(source: Iterable[str], target: Iterable[str]) -> float:
    sa, sb = set(source), set(target)
    if not sa:
        return 0.0
    return len(sa & sb) / float(max(1, len(sa)))


def parse_last_user_query_text(prompt_text: str) -> str:
    """
    Extract a user query from a prompt. Prefer explicit template fields first.
    For datasets like Qasper whose prompts start with
    ``Question: ...`` followed by ``Context:``, we must capture the question
    line itself instead of text after the question mark.
    """
    if not prompt_text:
        return ""

    lines = prompt_text.strip().split("\n")

    # Template-aware extraction for prompts like:
    # Question: ...
    #
    # Context:
    question_pattern = re.compile(r"^\s*Question\s*[:：]\s*(.+?)\s*$", re.IGNORECASE)
    for line in lines:
        m = question_pattern.match(line)
        if m:
            q = m.group(1).strip()
            if q:
                return q

    # Try to find the last explicitly marked user line.
    user_pattern = re.compile(r"^\s*User\s*[:：]\s*(.*)", re.IGNORECASE)
    for line in reversed(lines):
        m = user_pattern.match(line)
        if m:
            q = m.group(1).strip()
            if q:
                return q

    # Fallback: if a line ends with a question mark, prefer that line itself.
    for line in reversed(lines):
        stripped = line.strip()
        if stripped.endswith(("?", "？")):
            return stripped

    # Fallback: search for the last question mark or Chinese question mark.
    # Prefer the containing line rather than the text after the mark, which can
    # accidentally capture trailing context blocks.
    last_q = max(prompt_text.rfind("?"), prompt_text.rfind("？"))
    if last_q >= 0:
        line_start = prompt_text.rfind("\n", 0, last_q) + 1
        line_end = prompt_text.find("\n", last_q)
        if line_end < 0:
            line_end = len(prompt_text)
        candidate = prompt_text[line_start:line_end].strip()
        if candidate:
            return candidate

    # Fallback: split by sentence-ending punctuation and take the last non-empty piece.
    parts = re.split(r"[。！？!?\.]+", prompt_text)
    for part in reversed(parts):
        part = part.strip()
        if part:
            return part

    return prompt_text.strip()


def parse_query_words(prompt_text: str) -> List[str]:
    return content_words(parse_last_user_query_text(prompt_text))


# Try to load spaCy models globally for NER.  Loading models inside the
# function would incur heavy overhead.  If models are unavailable, fall back.
try:
    import spacy  # type: ignore
    _SPACY_EN = None
    _SPACY_ZH = None
    try:
        _SPACY_EN = spacy.load("en_core_web_sm")
    except Exception:
        _SPACY_EN = None
    try:
        # Attempt to load a Chinese model if installed.  If not available,
        # this will remain None.
        _SPACY_ZH = spacy.load("zh_core_web_sm")
    except Exception:
        _SPACY_ZH = None
except Exception:
    _SPACY_EN = None
    _SPACY_ZH = None

def extract_chinese_entities_jieba(text: str) -> List[str]:
    """
    Enhanced Chinese entity extraction using jieba posseg.
    Extracts person names, place names, organization names, and noun phrases.
    """
    try:
        import jieba.posseg as pseg
        entities = []
        words = pseg.cut(text)
        
        for word, flag in words:
            # Person names (nr), place names (ns), organization names (nt)
            if flag in ['nr', 'ns', 'nt']:
                entities.append(word)
            # Proper nouns (nz) and general nouns (n) with length >= 2
            elif flag in ['nz', 'n'] and len(word) >= 2:
                entities.append(word)
            # Verb-noun phrases that might be entities (vn)
            elif flag == 'vn' and len(word) >= 2:
                entities.append(word)
        
        return entities
    except Exception:
        # Fallback: extract continuous Chinese character sequences >= 2 chars
        return [m.group(0) for m in re.finditer(r'[\u4e00-\u9fff]{2,}', text)]


def extract_surface_entities(text: str) -> List[str]:
    """
    Extract surface-level entities from text.  For Chinese text, uses jieba
    posseg for enhanced entity recognition. For English, attempts to use spaCy's
    named entity recognition when available; falls back to a simple
    capitalization/acronym heuristic otherwise.  Outputs distinct entity
    surface strings.
    """
    if not text:
        return []
    ents: List[str] = []
    # Determine if text is likely Chinese based on presence of CJK characters
    is_cjk = any('\u4e00' <= ch <= '\u9fff' for ch in text)
    
    # Enhanced Chinese entity extraction
    if is_cjk:
        # Try jieba posseg first (lightweight and effective)
        ents = extract_chinese_entities_jieba(text)
        # If jieba fails or returns nothing, try spaCy as fallback
        if not ents and _SPACY_ZH is not None:
            try:
                doc = _SPACY_ZH(text)
                ents = [ent.text for ent in doc.ents]
            except Exception:
                pass
    else:
        # English entity extraction using spaCy
        try:
            if _SPACY_EN is not None:
                doc = _SPACY_EN(text)
                ents = [ent.text for ent in doc.ents]
        except Exception:
            ents = []
        # Fall back to simple heuristics if no entities were extracted
        if not ents:
            ents.extend([m.group(0).strip() for m in CAP_WORD_RE.finditer(text)])
            ents.extend([m.group(0).strip() for m in ACRONYM_RE.finditer(text)])
    
    cleaned: List[str] = []
    for e in ents:
        e = re.sub(r"\s+", " ", e).strip()
        # Keep entities of length >= 1 for Chinese (single character names)
        if not any('\u4e00' <= ch <= '\u9fff' for ch in e):
            if len(e) < 2:
                continue
        cleaned.append(e)
    return cleaned


def lowercase_entities(ents: Sequence[str]) -> List[str]:
    return [e.lower() for e in ents if e]


def build_idf(texts: Iterable[str]) -> Tuple[Dict[str, float], float, float]:
    df_counts: Counter[str] = Counter()
    total_docs = 0
    total_chars = 0
    total_content_words = 0
    for text in texts:
        words = set(content_words(text))
        if not words:
            continue
        total_docs += 1
        total_chars += len(text)
        total_content_words += len(words)
        for w in words:
            df_counts[w] += 1
    idf: Dict[str, float] = {}
    for w, df in df_counts.items():
        idf[w] = math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
    avg_chars = float(total_chars) / float(total_docs) if total_docs > 0 else 1.0
    avg_words = float(total_content_words) / float(total_docs) if total_docs > 0 else 1.0
    return idf, avg_chars, avg_words


def compute_high_idf_threshold(idf: Dict[str, float], quantile: float = 0.75) -> float:
    if not idf:
        return 0.0
    values = sorted(idf.values())
    idx = int(len(values) * quantile)
    return values[idx] if idx < len(values) else values[-1]


def load_jsonl(path: str, max_rows: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if max_rows > 0 and i > max_rows:
                break
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def reconstruct_item_text(prompt_text: str, item: Dict[str, Any], strict_span_validation: bool = False) -> str:
    """Return chunk text and optionally assert stored raw text matches its span.

    Silent span drift is one of the easiest ways to corrupt AtFree labels.
    For passage-list rows, selection_text may include metadata material such as a
    synthetic ``Text:`` prefix, while raw_selection_text is the true span-aligned
    content. Official runs should therefore validate against raw_selection_text
    first and use it as the canonical extraction text when available.
    """
    start = safe_int(item.get("start_char"), -1)
    end = safe_int(item.get("end_char"), -1)
    span_text = prompt_text[start:end] if 0 <= start <= end <= len(prompt_text) else ""
    raw_selection_text = normalize_text(item.get("raw_selection_text", ""))
    selection_text = normalize_text(item.get("selection_text", ""))

    candidate_text = raw_selection_text if raw_selection_text.strip() else selection_text
    if candidate_text.strip():
        if span_text and candidate_text != span_text:
            if strict_span_validation:
                raise ValueError(
                    f"span_text_mismatch conversation_id={item.get('conversation_id', '')} "
                    f"chunk_id={item.get('chunk_id')} start={start} end={end}"
                )
        return candidate_text
    return span_text


def row_prompt_text(row: Dict[str, Any]) -> str:
    return normalize_text(
        row.get("cleaned_prompt_text")
        or row.get("recovered_prompt_text")
        or row.get("raw_prompt_text")
        or row.get("prompt")
        or ""
    )


def row_chunks(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    chunks = row.get("semantic_chunks")
    if isinstance(chunks, list) and chunks:
        return chunks
    items = row.get("items")
    if isinstance(items, list):
        return items
    return []


def ordered_row_chunks(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    chunks = row_chunks(row)
    return sorted(chunks, key=lambda it: safe_int(it.get("order_idx", it.get("chunk_id", 0)), 0))


def collect_item_texts(rows: Sequence[Dict[str, Any]]) -> List[str]:
    texts: List[str] = []
    for row in rows:
        prompt = row_prompt_text(row)
        items = ordered_row_chunks(row)
        for item in items:
            text = reconstruct_item_text(prompt, item)
            if text:
                texts.append(text)
    return texts


def build_entity_df(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    df: Counter[str] = Counter()
    for row in rows:
        prompt = row_prompt_text(row)
        row_ents = set()
        for item in ordered_row_chunks(row):
            text = reconstruct_item_text(prompt, item)
            row_ents.update(lowercase_entities(extract_surface_entities(text)))
        for e in row_ents:
            df[e] += 1
    return dict(df)


def apply_hf_mirror_env() -> None:
    os.environ.setdefault("HF_ENDPOINT", os.environ.get("HUGGINGFACE_HUB_BASE_URL", "https://hf-mirror.com"))




def normalize_chargram_text(text: str) -> str:
    text = normalize_text(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def char_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> List[str]:
    norm = normalize_chargram_text(text)
    if not norm:
        return []
    grams: List[str] = []
    L = len(norm)
    for n in range(min_n, max_n + 1):
        if L < n:
            continue
        grams.extend(norm[i:i + n] for i in range(L - n + 1))
    return grams


def count_cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    shared = set(a) & set(b)
    if not shared:
        return 0.0
    numerator = sum(float(a[g]) * float(b[g]) for g in shared)
    if numerator <= 0.0:
        return 0.0
    a_norm = math.sqrt(sum(float(v) * float(v) for v in a.values()))
    b_norm = math.sqrt(sum(float(v) * float(v) for v in b.values()))
    if a_norm <= 0.0 or b_norm <= 0.0:
        return 0.0
    return float(numerator) / float(a_norm * b_norm)


def tfidf_cosine_from_counts(
    chunk_counts: Counter[str],
    ref_counts: Counter[str],
    idf: Dict[str, float],
) -> float:
    if not chunk_counts or not ref_counts:
        return 0.0
    shared = set(chunk_counts) & set(ref_counts)
    numerator = sum(float(chunk_counts[t]) * float(ref_counts[t]) * (idf.get(t, 0.0) ** 2) for t in shared)
    if numerator <= 0.0:
        return 0.0
    chunk_norm = math.sqrt(sum((float(v) * idf.get(t, 0.0)) ** 2 for t, v in chunk_counts.items()))
    ref_norm = math.sqrt(sum((float(v) * idf.get(t, 0.0)) ** 2 for t, v in ref_counts.items()))
    if chunk_norm <= 0.0 or ref_norm <= 0.0:
        return 0.0
    return float(numerator) / float(chunk_norm * ref_norm)


def answer_type_match_score(query_text: str, text: str) -> float:
    q = (query_text or "").lower()
    if not q:
        return 0.0
    score = 0.0
    if any(k in q for k in ("when", "date", "year", "time", "何时", "什么时候", "年份")):
        score = max(score, 1.0 if DATE_RE.search(text) or re.search(r"\b\d{4}\b", text) else 0.0)
    if any(k in q for k in ("how many", "how much", "number", "percentage", "多少", "几", "比例")):
        score = max(score, 1.0 if re.search(r"\d", text) or PERCENT_RE.search(text) else 0.0)
    if any(k in q for k in ("who", "person", "organization", "author", "谁", "作者", "机构")):
        score = max(score, 1.0 if extract_surface_entities(text) else 0.0)
    if any(k in q for k in ("where", "location", "place", "哪里", "地点")):
        score = max(score, 1.0 if extract_surface_entities(text) else 0.0)
    if any(k in q for k in ("why", "reason", "cause", "为什么", "原因")):
        score = max(score, 1.0 if CAUSAL_RE.search(text) else 0.0)
    if any(k in q for k in ("define", "definition", "what is", "什么是", "定义")):
        score = max(score, 1.0 if DEFINITION_RE.search(text) else 0.0)
    return score


def sentence_count_and_avg_len(text: str) -> Tuple[float, float]:
    parts = [p.strip() for p in re.split(r"[.!?。！？]+", text or "") if p.strip()]
    if not parts:
        return 0.0, 0.0
    lengths = [len(all_words(p)) for p in parts]
    return float(len(parts)), float(sum(lengths)) / float(max(1, len(lengths)))


def section_depth_from_item(item: Dict[str, Any]) -> float:
    for key in ("section_depth", "heading_level", "level"):
        if key in item:
            return max(0.0, safe_float(item.get(key), 0.0))
    section_path = item.get("section_path") or item.get("section_title_path")
    if isinstance(section_path, list):
        return float(len(section_path))
    if isinstance(section_path, str) and section_path.strip():
        return float(section_path.count("/") + section_path.count(">") + 1)
    section_title = str(item.get("section_title", "") or item.get("section_name", ""))
    if section_title:
        return float(min(6, section_title.count(".") + 1))
    return 0.0


def count_ratio(pattern: re.Pattern, text: str, denom: int, cap: float = 1.0) -> float:
    if denom <= 0:
        return 0.0
    return min(cap, float(len(pattern.findall(text))) / float(denom))


def bm25_lite_score(
    chunk_tokens: Sequence[str],
    query_tokens: Sequence[str],
    idf: Dict[str, float],
    avg_chunk_len: float,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    if not chunk_tokens or not query_tokens:
        return 0.0
    tf = Counter(chunk_tokens)
    dl = max(1, len(chunk_tokens))
    score = 0.0
    for q in set(query_tokens):
        fq = tf.get(q, 0)
        if fq <= 0:
            continue
        q_idf = idf.get(q, 0.0)
        denom = fq + k1 * (1 - b + b * dl / max(1.0, avg_chunk_len))
        score += q_idf * (fq * (k1 + 1.0) / max(1e-8, denom))
    return score


def compute_features_for_item(
    item: Dict[str, Any],
    item_text: str,
    position_idx: int,
    ordered_item_texts: Sequence[str],
    query_text: str,
    query_words: List[str],
    query_bigrams: List[str],
    query_entities: List[str],
    tail_words: List[str],
    idf: Dict[str, float],
    entity_df: Dict[str, int],
    high_idf_thr: float,
    avg_chunk_chars: float,
    avg_chunk_words: float,
    total_items_in_row: int,
    start_char: int,
    end_char: int,
    prompt_chars: int,
    section_type: Optional[str],
    *,
    semantic_chargram_cosine: float = 0.0,
    semantic_chargram_tail_cosine: float = 0.0,
    semantic_chargram_prev_cosine: float = 0.0,
    prev_entity_overlap: float = 0.0,
    cross_block_dup_ratio: float = 0.0,
    local_peak_query_overlap: float = 0.0,
    local_peak_risk_density: float = 0.0,
    neighbor_query_overlap_max: float = 0.0,
    neighbor_risk_density_max: float = 0.0,
) -> Dict[str, float]:
    text = normalize_text(item_text)
    tokens = all_words(text)
    c_words = content_words(text)
    c_bigrams = bigrams(c_words)
    n_words = len(tokens) if tokens else 1
    unique_c_words = set(c_words)

    # Basic token statistics for redundancy and numeric detection
    total_tokens = len(tokens) if tokens else 0

    discourse_marker_ratio = 0.0
    if total_tokens > 0:
        discourse_marker_count = sum(1 for t in tokens if t.lower() in DISCOURSE_MARKERS)
        discourse_marker_ratio = float(discourse_marker_count) / float(total_tokens)

    q_overlap = overlap_ratio(c_words, query_words)
    c_word_set = set(c_words)
    query_word_set = set(query_words)
    query_coverage_unique = float(len(c_word_set & query_word_set)) / float(max(1, len(query_word_set))) if query_word_set else 0.0
    query_idf_total = sum(idf.get(qw, 0.0) for qw in query_word_set)
    query_idf_hit = sum(idf.get(qw, 0.0) for qw in (c_word_set & query_word_set))
    query_coverage_idf = float(query_idf_hit) / float(max(1e-8, query_idf_total)) if query_idf_total > 0.0 else 0.0
    query_exact_phrase_hit = 0.0
    if query_words:
        text_low = text.lower()
        for n in (4, 3, 2):
            if len(query_words) >= n and any(" ".join(query_words[i:i + n]) in text_low for i in range(len(query_words) - n + 1)):
                query_exact_phrase_hit = 1.0
                break
    query_numbers = set(re.findall(r"\d+(?:\.\d+)?", query_text or ""))
    text_numbers = set(re.findall(r"\d+(?:\.\d+)?", text or ""))
    query_number_overlap_ratio = float(len(query_numbers & text_numbers)) / float(max(1, len(query_numbers))) if query_numbers else 0.0
    # We drop bigram overlap features in the updated feature set to reduce redundancy
    q_bigram_overlap = overlap_ratio(c_bigrams, query_bigrams)

    high_idf_count = sum(1 for w in unique_c_words if idf.get(w, 0.0) >= high_idf_thr)
    high_idf_ratio = float(high_idf_count) / float(len(unique_c_words)) if unique_c_words else 0.0
    unique_ratio = float(len(unique_c_words)) / float(n_words) if n_words else 0.0
    # High information ratio combines unique content and high-IDF ratios to capture information-rich blocks
    high_info_ratio = 0.5 * unique_ratio + 0.5 * high_idf_ratio

    normalized_order = 0.0 if total_items_in_row <= 1 else float(position_idx) / float(total_items_in_row - 1)

    if prompt_chars > 0 and start_char >= 0 and end_char >= start_char:
        center_ratio = ((start_char + end_char) / 2.0) / float(prompt_chars)
        dist_from_tail_ratio = max(0.0, 1.0 - center_ratio)
    else:
        center_ratio = 0.0
        dist_from_tail_ratio = 0.0

    num_chars = len(text)
    date_count = len(DATE_RE.findall(text))
    money_count = len(MONEY_RE.findall(text))
    percent_count = len(PERCENT_RE.findall(text))
    version_count = len(VERSION_RE.findall(text))
    negation_exception_count = len(NEGATION_EXCEPTION_RE.findall(text))
    condition_count = len(CONDITION_RE.findall(text))
    path_api_count = len(PATH_API_RE.findall(text))
    risk_cue_count = date_count + money_count + percent_count + version_count + negation_exception_count + condition_count + path_api_count
    sentence_count, avg_sentence_len = sentence_count_and_avg_len(text)
    density_denom = max(1, total_tokens)
    citation_density = count_ratio(CITATION_RE, text, density_denom)
    formula_density = count_ratio(FORMULA_RE, text, density_denom)
    table_like_density = count_ratio(TABLE_LIKE_RE, text, density_denom)
    definition_pattern_score = 1.0 if DEFINITION_RE.search(text) else 0.0
    comparison_pattern_score = 1.0 if COMPARISON_RE.search(text) else 0.0
    causal_pattern_score = 1.0 if CAUSAL_RE.search(text) else 0.0
    feat_date_ratio = min(1.0, float(date_count) / 3.0)
    feat_money_ratio = min(1.0, float(money_count) / 3.0)
    feat_percent_ratio = min(1.0, float(percent_count) / 3.0)
    feat_version_ratio = min(1.0, float(version_count) / 3.0)
    feat_negation_exception_ratio = min(1.0, float(negation_exception_count) / 4.0)
    feat_condition_ratio = min(1.0, float(condition_count) / 4.0)
    feat_path_api_ratio = min(1.0, float(path_api_count) / 4.0)
    feat_risk_cue_ratio = min(1.0, float(risk_cue_count) / 8.0)

    section_text = " ".join(str(x) for x in (section_type or "", item.get("section_title", ""), item.get("section_name", "")))
    chunk_is_abstract_like = 1.0 if ABSTRACT_RE.search(section_text) or (position_idx <= 2 and ABSTRACT_RE.search(text[:240])) else 0.0
    chunk_is_conclusion_like = 1.0 if CONCLUSION_RE.search(section_text) else 0.0
    chunk_is_method_like = 1.0 if METHOD_RE.search(section_text) else 0.0
    chunk_is_result_like = 1.0 if RESULT_RE.search(section_text) else 0.0
    section_depth = section_depth_from_item(item)

    query_tf_total = sum(1 for w in tokens if w in set(query_words)) if query_words else 0
    query_tf_ratio = float(query_tf_total) / float(n_words) if n_words > 0 else 0.0

    bm25_query = bm25_lite_score(c_words, query_words, idf, avg_chunk_words)

    uppercase_tokens = [tok for tok in re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", text)]
    uppercase_token_ratio = float(len(uppercase_tokens)) / float(max(1, len(tokens)))

    has_question_marker = 1.0 if QUESTION_RE.search(text) else 0.0
    has_colon_marker = 1.0 if COLON_RE.search(text) else 0.0
    has_enumeration_marker = 1.0 if ENUM_RE.search(text) else 0.0
    # Combine discourse cues, colons and question markers into a single discourse strength feature
    discourse_strength = (discourse_marker_ratio + has_question_marker + has_colon_marker) / 3.0

    chunk_entities = lowercase_entities(extract_surface_entities(text))
    chunk_entity_set = set(chunk_entities)
    query_entity_set = set(query_entities)
    entity_ratio = float(len(chunk_entity_set)) / float(max(1, len(unique_c_words)))
    entity_ratio = min(1.0, entity_ratio)
    query_entity_overlap_ratio = (
        float(len(chunk_entity_set & query_entity_set)) / float(max(1, len(query_entity_set)))
        if query_entity_set else 0.0
    )
    answer_type_score = answer_type_match_score(query_text, text)
    entity_doc_freq_mean = (
        sum(float(entity_df.get(e, 1)) for e in chunk_entity_set) / float(len(chunk_entity_set))
        if chunk_entity_set else 0.0
    )

    entity_positions = []
    if chunk_entities:
        lower_text = text.lower()
        for e in chunk_entity_set:
            pos = lower_text.find(e)
            if pos >= 0:
                entity_positions.append(pos / float(max(1, len(text))))
    entity_first_pos_ratio = min(entity_positions) if entity_positions else 1.0

    recall_sources = item.get("recall_sources", []) if isinstance(item.get("recall_sources", []), list) else []
    min_action = str(item.get("min_action", "DROP"))
    bridge_score = safe_float(item.get("bridge_score"), 0.0)
    risk_density = safe_float(item.get("risk_density"), 0.0)
    answer_hint_score = safe_float(item.get("answer_hint_score"), 0.0)
    structure_prior_score = safe_float(item.get("structure_prior_score"), 0.0)
    feat_has_answer_hint_source = 1.0 if "answer_hint" in recall_sources else 0.0
    feat_has_risk_source = 1.0 if "risk_cue" in recall_sources else 0.0
    feat_has_query_source = 1.0 if "query_topk" in recall_sources else 0.0
    feat_has_bridge_source = 1.0 if "bridge_support" in recall_sources else 0.0
    feat_has_structure_source = 1.0 if "structure_prior" in recall_sources else 0.0
    feat_min_action_keep = 1.0 if min_action == "KEEP" else 0.0
    feat_min_action_compress = 1.0 if min_action == "COMPRESS" else 0.0
    feat_min_action_drop = 1.0 if min_action == "DROP" else 0.0

    chunk_counter = Counter(c_words)
    query_counter = Counter(query_words)
    tail_counter = Counter(tail_words)
    tfidf_query_cosine = tfidf_cosine_from_counts(chunk_counter, query_counter, idf)
    tfidf_tail_cosine = tfidf_cosine_from_counts(chunk_counter, tail_counter, idf)

    # We no longer compute prev/next overlap in the updated feature set
    prev_overlap = 0.0
    next_overlap = 0.0

    title_text = normalize_text(
        item.get("current_section_title", "")
        or item.get("section_title", "")
        or item.get("section_name", "")
    )
    title_words = content_words(title_text)
    title_or_heading_overlap = overlap_ratio(title_words, query_words) if title_words else 0.0

    overlap_query_entities = chunk_entity_set & query_entity_set
    query_entity_density = float(len(overlap_query_entities)) / float(max(1, n_words))
    number_date_overlap = max(query_number_overlap_ratio, feat_date_ratio)
    log_chunk_length = math.log1p(max(0, num_chars))

    explicit_summary_heading = 1.0 if (
        ABSTRACT_RE.search(title_text)
        or CONCLUSION_RE.search(title_text)
        or re.search(r"\b(?:summary|overview|recap|key points|tl;dr)\b|(?:摘要|概述|总结|结论)", title_text, re.IGNORECASE)
    ) else 0.0
    summary_phrase_hit = 1.0 if re.search(
        r"\b(?:in summary|to summarize|overall|in conclusion|key point|main finding|we conclude)\b|(?:总之|总结|综上|结论|主要发现)",
        text[:1200],
        re.IGNORECASE,
    ) else 0.0
    discourse_marker_score = min(1.0, discourse_marker_ratio * 8.0)
    summary_cue_score = max(
        explicit_summary_heading,
        summary_phrase_hit,
        0.5 * chunk_is_abstract_like,
        0.5 * chunk_is_conclusion_like,
        0.35 * discourse_marker_score,
    )

    query_overlap_prescore = safe_float(item.get("query_overlap_score"), q_overlap)
    blended_prescore = (
        0.30 * query_coverage_idf
        + 0.20 * tfidf_query_cosine
        + 0.15 * q_bigram_overlap
        + 0.10 * query_entity_overlap_ratio
        + 0.10 * title_or_heading_overlap
        + 0.10 * query_exact_phrase_hit
        + 0.05 * summary_cue_score
    )
    span_pre_score = min(1.0, max(
        structure_prior_score,
        blended_prescore,
        query_overlap_prescore,
    ))
    cost_normalized_prescore = span_pre_score / max(1.0, log_chunk_length)
    stage1_score_max = min(1.0, max(
        q_overlap,
        tfidf_query_cosine,
        query_overlap_prescore,
        bridge_score,
        structure_prior_score,
        risk_density,
        span_pre_score,
    ))
    entity_connectivity_score = prev_entity_overlap
    entity_richness_score = entity_ratio

    return {
        "idf_query_term_overlap": query_coverage_idf,
        "exact_phrase_overlap": query_exact_phrase_hit,
        "query_bigram_overlap": q_bigram_overlap,
        "question_keyword_coverage": query_coverage_unique,
        "query_entity_overlap": query_entity_overlap_ratio,
        "query_entity_density": query_entity_density,
        "number_date_overlap": number_date_overlap,
        "rule_based_answer_type_match": answer_type_score,
        "log_chunk_length": log_chunk_length,
        "relative_chunk_position": normalized_order,
        "title_or_heading_overlap": title_or_heading_overlap,
        "stage1_score_max": stage1_score_max,
        "span_pre_score": span_pre_score,
        "cost_normalized_prescore": cost_normalized_prescore,
        "entity_connectivity_score": entity_connectivity_score,
        "entity_richness_score": entity_richness_score,
        "summary_cue_score": summary_cue_score,
        "tfidf_query_cosine": tfidf_query_cosine,
        "bridge_score": bridge_score,
        "bm25_query_score": math.log1p(max(0.0, bm25_query)),
        "query_tf_ratio": query_tf_ratio,
        "local_peak_query_overlap": local_peak_query_overlap,
        "neighbor_query_overlap_max": neighbor_query_overlap_max,
        "cross_block_dup_ratio": cross_block_dup_ratio,
        "feat_chargram_query_cosine": semantic_chargram_cosine,
        "feat_chargram_tail_cosine": semantic_chargram_tail_cosine,
        "feat_chargram_prev_cosine": semantic_chargram_prev_cosine,
        "feat_risk_density": risk_density,
        "feat_query_overlap": q_overlap,
        "feat_query_entity_overlap_ratio": query_entity_overlap_ratio,
        "feat_high_info_ratio": high_info_ratio,
        "local_peak_risk_density": local_peak_risk_density,
        "neighbor_risk_density_max": neighbor_risk_density_max,
    }


def extract_features_from_grouped_data(
    input_jsonl: str,
    output_path: str,
    tail_reference_chars: int = 320,
    high_idf_quantile: float = 0.6,
    max_rows: int = 0,
    summary_path: Optional[str] = None,
    train_stats_json: str = "",
    save_stats_json: str = "",
    strict_span_validation: bool = False,
    include_answer_hint_features: bool = False,
    feature_schema_json: str = "",
    summary_json_path: str = "",
    allow_promptless_input: bool = False,
    drop_prelabel_policy_features: bool = False,
) -> None:
    """
    Extract attention-free features from preprocess grouped rows. Preferred input
    is grouped_data.jsonl with semantic_chunks, but legacy grouped label rows
    are only tolerated when they still include cleaned_prompt_text.

    If ``train_stats_json`` is provided and the file exists, reuse the
    precomputed IDF and entity document frequency statistics from that
    file to avoid leaking information from validation/test sets into
    training statistics. Otherwise compute the statistics from the
    provided rows. When computing statistics, they can optionally be
    written to ``save_stats_json`` for reuse in later extractions.
    """
    rows = load_jsonl(input_jsonl, max_rows=max_rows)

    if not allow_promptless_input:
        missing_prompt_rows = [
            str(row.get("conversation_id", "")) or str(i + 1)
            for i, row in enumerate(rows)
            if not row.get("cleaned_prompt_text")
        ]
        if missing_prompt_rows:
            preview = ", ".join(missing_prompt_rows[:5])
            raise ValueError(
                "input rows missing cleaned_prompt_text; use grouped_data.jsonl as the canonical feature input "
                f"or pass --allow_promptless_input. example_rows={preview}"
            )

    # Load or compute statistics for IDF, average lengths and entity DF
    idf_dict: Dict[str, float] = {}
    avg_chars: float = 1.0
    avg_words: float = 1.0
    high_idf_thr: float = 0.0
    entity_df: Dict[str, int] = {}
    stats_loaded = False
    if train_stats_json:
        if not os.path.exists(train_stats_json):
            raise FileNotFoundError(
                f"train_stats_json was provided but does not exist: {train_stats_json}. "
                "Refusing to compute validation/test IDF stats from the current split because that leaks distribution information."
            )
        with open(train_stats_json, "r", encoding="utf-8") as f:
            stats = json.load(f)
            idf_dict = {str(k): float(v) for k, v in stats.get("idf", {}).items()}
            avg_chars = float(stats.get("avg_chars", 1.0))
            avg_words = float(stats.get("avg_words", 1.0))
            high_idf_thr = float(stats.get("high_idf_thr", 0.0))
            entity_df = {str(k): int(v) for k, v in stats.get("entity_df", {}).items()}
            stats_loaded = True
    if not stats_loaded:
        # Compute statistics from current rows
        item_texts = collect_item_texts(rows)
        idf_dict, avg_chars, avg_words = build_idf(item_texts)
        high_idf_thr = compute_high_idf_threshold(idf_dict, quantile=high_idf_quantile)
        entity_df = build_entity_df(rows)
        # Optionally save statistics for reuse
        if save_stats_json:
            stats_obj = {
                "schema_name": "atfree_feature_stats_v2",
                "source_input_jsonl": input_jsonl,
                "source_input_sha256": sha256_file(input_jsonl),
                "num_rows": len(rows),
                "tail_reference_chars": tail_reference_chars,
                "high_idf_quantile": high_idf_quantile,
                "idf": idf_dict,
                "avg_chars": avg_chars,
                "avg_words": avg_words,
                "high_idf_thr": high_idf_thr,
                "entity_df": entity_df,
            }
            write_json(save_stats_json, stats_obj)
    encoder = None

    numeric_fields = [
        "idf_query_term_overlap",
        "exact_phrase_overlap",
        "query_bigram_overlap",
        "question_keyword_coverage",
        "query_entity_overlap",
        "query_entity_density",
        "number_date_overlap",
        "rule_based_answer_type_match",
        "log_chunk_length",
        "relative_chunk_position",
        "title_or_heading_overlap",
        "stage1_score_max",
        "span_pre_score",
        "cost_normalized_prescore",
        "entity_connectivity_score",
        "entity_richness_score",
        "summary_cue_score",
        "tfidf_query_cosine",
        "bridge_score",
        "bm25_query_score",
        "query_tf_ratio",
        "local_peak_query_overlap",
        "neighbor_query_overlap_max",
        "cross_block_dup_ratio",
        "feat_chargram_query_cosine",
        "feat_chargram_tail_cosine",
        "feat_chargram_prev_cosine",
        "feat_query_overlap",
        "feat_query_entity_overlap_ratio",
        "feat_high_info_ratio",
        "feat_risk_density",
        "local_peak_risk_density",
        "neighbor_risk_density_max",
    ]

    if drop_prelabel_policy_features:
        drop_names = {
            "bridge_score",
            "stage1_score_max",
            "span_pre_score",
            "cost_normalized_prescore",
            "feat_risk_density",
            "local_peak_risk_density",
            "neighbor_risk_density_max",
        }
        numeric_fields = [name for name in numeric_fields if name not in drop_names]

    feature_schema = {
        "schema_name": "atfree_extracted_features_v3",
        "feature_names": list(numeric_fields),
        "schema_hash": sha256_text(json.dumps(list(numeric_fields), ensure_ascii=False)),
        "num_features": len(numeric_fields),
        "include_answer_hint_features": bool(include_answer_hint_features),
        "attention_free_only": True,
        "tail_reference_chars": tail_reference_chars,
        "high_idf_quantile": high_idf_quantile,
        "stats_loaded_from_train_stats_json": bool(stats_loaded),
        "train_stats_json": train_stats_json,
        "save_stats_json": save_stats_json,
        "allow_promptless_input": bool(allow_promptless_input),
        "drop_prelabel_policy_features": bool(drop_prelabel_policy_features),
        "notes": "Default schema excludes answer-hint features because answer-derived signals are unavailable at deployment time and can inflate offline Stage1 metrics. This extractor is strictly attention-free; char n-gram cosine is exposed as feat_chargram_*.",
    }
    if feature_schema_json:
        write_json(feature_schema_json, feature_schema)

    numeric_values: Dict[str, List[float]] = {k: [] for k in numeric_fields}
    section_counts: Dict[str, int] = defaultdict(int)
    total_records = 0

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    num_written = 0
    span_mismatch_count = 0
    with open(output_path, "w", encoding="utf-8") as out_f:
        for row in rows:
            conv_id = str(row.get("conversation_id"))
            cleaned_prompt = row_prompt_text(row)
            query_text = normalize_text(
                row.get("query_text", "")
                or row.get("input", "")
                or row.get("question", "")
            ) or parse_last_user_query_text(cleaned_prompt)
            query_words = content_words(query_text)
            query_bigrams = bigrams(query_words)
            query_entities = lowercase_entities(extract_surface_entities(query_text))
            tail_ref = cleaned_prompt[-tail_reference_chars:] if tail_reference_chars > 0 else cleaned_prompt
            tail_words = content_words(tail_ref)
            query_chargram_counter = Counter(char_ngrams(query_text)) if query_text else Counter()
            tail_chargram_counter = Counter(char_ngrams(tail_ref)) if tail_ref else Counter()

            items = ordered_row_chunks(row)
            ordered_items = items
            total_items = len(ordered_items)
            ordered_item_texts = []
            for it in ordered_items:
                try:
                    ordered_item_texts.append(reconstruct_item_text(cleaned_prompt, it, strict_span_validation=strict_span_validation))
                except ValueError:
                    span_mismatch_count += 1
                    if strict_span_validation:
                        raise
                    ordered_item_texts.append(reconstruct_item_text(cleaned_prompt, it, strict_span_validation=False))

            # Precompute row-relative statistics for local peak features only
            row_query_overlap_vals: List[float] = []
            for it, txt in zip(ordered_items, ordered_item_texts):
                default_q_overlap = overlap_ratio(content_words(txt), query_words)
                row_query_overlap_vals.append(safe_float(it.get("query_overlap", it.get("feat_query_overlap", default_q_overlap)), default_q_overlap))
            row_risk_density_vals = [safe_float(it.get("risk_density", it.get("feat_risk_density", 0.0))) for it in ordered_items]

            def local_window_stats(vals: List[float], idx: int, radius: int = 1) -> Tuple[float, float]:
                if not vals:
                    return 0.0, 0.0
                lo = max(0, idx - radius)
                hi = min(len(vals), idx + radius + 1)
                local_peak = max(vals[lo:hi]) if lo < hi else vals[idx]
                neigh = []
                if idx - 1 >= 0:
                    neigh.append(vals[idx - 1])
                if idx + 1 < len(vals):
                    neigh.append(vals[idx + 1])
                return float(local_peak), float(max(neigh)) if neigh else 0.0

            # Initialize sets for computing cross-block duplication and entity overlap across the row
            prev_tokens_set: set = set()
            prev_entities_set: set = set()

            for position_idx, item in enumerate(ordered_items):
                chunk_id = item.get("chunk_id")
                if chunk_id is None:
                    chunk_id = item.get("order_idx")
                if chunk_id is None:
                    continue

                item_text = ordered_item_texts[position_idx]
                num_chars = item.get("num_chars")
                if num_chars is None or safe_int(num_chars, -1) < 0:
                    num_chars = len(item_text)
                num_words = item.get("num_words")
                if num_words is None or safe_int(num_words, -1) < 0:
                    num_words = len(all_words(item_text))

                start_char = safe_int(item.get("start_char"), -1)
                end_char = safe_int(item.get("end_char"), -1)
                prompt_chars = len(cleaned_prompt)
                section_type = item.get("section_type")

                # Compute cross-block duplication ratio using token sets
                current_tokens = all_words(item_text)
                current_token_set = set(current_tokens)
                current_chargram_counter = Counter(char_ngrams(item_text))
                semantic_chargram_cosine = count_cosine(current_chargram_counter, query_chargram_counter)
                semantic_chargram_tail_cosine = count_cosine(current_chargram_counter, tail_chargram_counter)
                if position_idx > 0:
                    prev_chargram_counter = Counter(char_ngrams(ordered_item_texts[position_idx - 1]))
                    semantic_chargram_prev_cosine = count_cosine(current_chargram_counter, prev_chargram_counter)
                else:
                    semantic_chargram_prev_cosine = 0.0
                if current_token_set:
                    overlap_tokens = current_token_set & prev_tokens_set
                    cross_block_dup_ratio = float(len(overlap_tokens)) / float(len(current_token_set))
                else:
                    cross_block_dup_ratio = 0.0
                prev_tokens_set |= current_token_set

                # Compute entity overlap with previous entities
                current_entities_lower = lowercase_entities(extract_surface_entities(item_text))
                current_entity_set = set(current_entities_lower)
                if current_entity_set:
                    overlap_entities = current_entity_set & prev_entities_set
                    if current_entity_set:
                        entity_overlap_prev = float(len(overlap_entities)) / float(len(current_entity_set))
                    else:
                        entity_overlap_prev = 0.0
                    prev_entities_set |= current_entity_set
                else:
                    entity_overlap_prev = 0.0

                local_peak_query_overlap, neighbor_query_overlap_max = local_window_stats(row_query_overlap_vals, position_idx)
                local_peak_risk_density, neighbor_risk_density_max = local_window_stats(row_risk_density_vals, position_idx)

                feats = compute_features_for_item(
                    item=item,
                    item_text=item_text,
                    position_idx=position_idx,
                    ordered_item_texts=ordered_item_texts,
                    query_text=query_text,
                    query_words=query_words,
                    query_bigrams=query_bigrams,
                    query_entities=query_entities,
                    tail_words=tail_words,
                    idf=idf_dict,
                    entity_df=entity_df,
                    high_idf_thr=high_idf_thr,
                    avg_chunk_chars=avg_chars,
                    avg_chunk_words=avg_words,
                    total_items_in_row=total_items,
                    start_char=start_char,
                    end_char=end_char,
                    prompt_chars=prompt_chars,
                    section_type=section_type,
                    semantic_chargram_cosine=semantic_chargram_cosine,
                    semantic_chargram_tail_cosine=semantic_chargram_tail_cosine,
                    semantic_chargram_prev_cosine=semantic_chargram_prev_cosine,
                    prev_entity_overlap=entity_overlap_prev,
                    cross_block_dup_ratio=cross_block_dup_ratio,
                    local_peak_query_overlap=local_peak_query_overlap,
                    local_peak_risk_density=local_peak_risk_density,
                    neighbor_query_overlap_max=neighbor_query_overlap_max,
                    neighbor_risk_density_max=neighbor_risk_density_max,
                )

                if not include_answer_hint_features:
                    feats.pop("feat_answer_hint_score", None)
                    feats.pop("feat_has_answer_hint_source", None)

                if drop_prelabel_policy_features:
                    for drop_key in (
                        "bridge_score",
                        "stage1_score_max",
                        "span_pre_score",
                        "cost_normalized_prescore",
                        "feat_risk_density",
                        "local_peak_risk_density",
                        "neighbor_risk_density_max",
                    ):
                        feats.pop(drop_key, None)

                try:
                    chunk_id_out: Any = int(chunk_id)
                except Exception:
                    chunk_id_out = chunk_id

                record: Dict[str, Any] = {
                    "conversation_id": conv_id,
                    "chunk_id": chunk_id_out,
                    "order_idx": item.get("order_idx"),
                    "position_idx_in_row": position_idx,
                    "row_num_chunks": total_items,
                    "section_type": item.get("section_type"),
                    "boundary_type": item.get("boundary_type"),
                    "current_section_title": item.get("current_section_title", ""),
                    "chunk_hash": item.get("chunk_hash", ""),
                    "source_doc_id": item.get("source_doc_id", row.get("source_doc_id", "")),
                    "passage_idx": item.get("passage_idx"),
                    "is_supporting": item.get("is_supporting"),
                    "recall_source": item.get("recall_source", ""),
                    "recall_sources": item.get("recall_sources", []),
                    "min_action": item.get("min_action", "DROP"),
                    "query_text": row.get("query_text") or row.get("input") or row.get("question") or query_text,
                    "num_chars": num_chars,
                    "num_words": num_words,
                    # Supervision fields for stage1 training
                    "recall_label": item.get("recall_label"),
                    "must_recall": safe_int(item.get("must_recall"), 0),
                    "candidate_recall": safe_int(item.get("candidate_recall"), 0),
                    "safe_drop": safe_int(item.get("safe_drop"), 0),
                    "true_label": item.get("true_label"),
                    "label_gain": item.get("label_gain"),
                    "label_weight": item.get("label_weight"),
                    "label_quality": item.get("label_quality"),
                    "label_source": item.get("label_source"),
                    "label_source_detail": item.get("label_source_detail"),
                    "post_delta_label_source_detail": item.get("post_delta_label_source_detail"),
                    "prelabel": item.get("prelabel"),
                    "prelabel_detail": item.get("prelabel_detail"),
                    "true_delta_nll": item.get("true_delta_nll"),
                    "delta_scored": item.get("delta_scored"),
                    **feats,
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                num_written += 1
                total_records += 1
                for k in numeric_fields:
                    numeric_values[k].append(feats.get(k, 0.0))
                sec = item.get("section_type")
                if sec is not None:
                    section_counts[str(sec)] += 1

    print(f"Wrote {num_written} feature records to {output_path}")

    if summary_path:
        lines: List[str] = []
        lines.append("Feature Extraction From Grouped Data Summary")
        lines.append("============================================")
        lines.append(f"Input: {input_jsonl}")
        lines.append(f"Total records: {total_records}")
        lines.append(f"Stats loaded from train_stats_json: {stats_loaded}")
        lines.append(f"Strict span validation: {strict_span_validation}")
        lines.append(f"Span mismatch count: {span_mismatch_count}")
        lines.append("Attention-free only: True")
        lines.append("")
        lines.append("Numeric feature statistics:")
        for key in numeric_fields:
            vals = numeric_values.get(key, [])
            if not vals:
                continue
            svals = sorted(vals)
            mean_val = sum(vals) / len(vals)
            median_val = svals[len(svals) // 2]
            min_val = min(vals)
            max_val = max(vals)
            lines.append(
                f"  {key}: mean={mean_val:.6f}, median={median_val:.6f}, min={min_val:.6f}, max={max_val:.6f}"
            )
        lines.append("")
        lines.append("Section type distribution:")
        for sec, count in sorted(section_counts.items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"  {sec}: {count}")
        lines.append("")

        spath = summary_path
        try:
            if os.path.isdir(spath):
                base = os.path.splitext(os.path.basename(output_path))[0]
                spath = os.path.join(spath, f"{base}_summary.txt")
        except Exception:
            pass
        with open(spath, "w", encoding="utf-8") as sf:
            sf.write("\n".join(lines))
        print(f"Wrote feature summary to {spath}")

    if summary_json_path:
        summary_obj: JsonObj = {
            "status": "complete",
            "input_jsonl": input_jsonl,
            "input_sha256": sha256_file(input_jsonl),
            "output_path": output_path,
            "output_sha256": sha256_file(output_path),
            "total_rows": len(rows),
            "total_records": total_records,
            "stats_loaded_from_train_stats_json": stats_loaded,
            "train_stats_json": train_stats_json,
            "save_stats_json": save_stats_json,
            "strict_span_validation": strict_span_validation,
            "span_mismatch_count": span_mismatch_count,
            "include_answer_hint_features": include_answer_hint_features,
            "attention_free_only": True,
            "feature_schema": feature_schema,
            "section_counts": dict(sorted(section_counts.items(), key=lambda x: (-x[1], x[0]))),
            "numeric_feature_stats": {},
        }
        for key in numeric_fields:
            vals = numeric_values.get(key, [])
            if not vals:
                continue
            svals = sorted(vals)
            summary_obj["numeric_feature_stats"][key] = {
                "mean": sum(vals) / len(vals),
                "median": svals[len(svals) // 2],
                "min": min(vals),
                "max": max(vals),
            }
        write_json(summary_json_path, summary_obj)
        print(f"Wrote feature summary JSON to {summary_json_path}")


def extract_features_from_grouped_labels(*args, **kwargs) -> None:
    extract_features_from_grouped_data(*args, **kwargs)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract AtFree features from preprocess grouped_data JSONL.")
    p.add_argument("--input_jsonl", required=True, help="Path to grouped_data.jsonl (preferred) or a grouped label file that still includes cleaned_prompt_text")
    p.add_argument("--output_path", required=True, help="Output JSONL path for feature records")
    p.add_argument("--tail_reference_chars", type=int, default=320, help="Tail length (characters) for tail overlap computation")
    # Adjusted default quantile for high-IDF threshold from 0.75 to 0.6 to increase sensitivity
    p.add_argument("--high_idf_quantile", type=float, default=0.6, help="Quantile threshold for high-IDF ratio")
    p.add_argument("--max_rows", type=int, default=0, help="Optional maximum number of grouped rows to process")
    p.add_argument("--summary_path", type=str, default=None, help="Path (or directory) to write a summary of feature statistics")
    p.add_argument("--train_stats_json", type=str, default="", help="Path to JSON file containing training IDF/entity statistics (for validation/test extraction)")
    p.add_argument("--save_stats_json", type=str, default="", help="Path to save computed IDF/entity statistics (when processing training set)")
    p.add_argument("--strict_span_validation", action=argparse.BooleanOptionalAction, default=True, help="Fail if selection_text does not match cleaned_prompt_text[start:end].")
    p.add_argument("--allow_promptless_input", action=argparse.BooleanOptionalAction, default=False, help="Allow legacy promptless grouped label input. Disabled by default to avoid silently losing tail/prompt features.")
    p.add_argument("--drop_prelabel_policy_features", action=argparse.BooleanOptionalAction, default=False, help="Drop policy-like prescore features for LongBench generalization ablations.")
    p.add_argument("--include_answer_hint_features", action=argparse.BooleanOptionalAction, default=False, help="Include answer-hint-derived features. Keep disabled for deployment-faithful Stage1 training.")
    p.add_argument("--feature_schema_json", type=str, default="", help="Optional path to save the extracted numeric feature schema.")
    p.add_argument("--summary_json", type=str, default="", help="Optional path to write a machine-readable feature extraction summary JSON.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    extract_features_from_grouped_data(
        input_jsonl=args.input_jsonl,
        output_path=args.output_path,
        tail_reference_chars=args.tail_reference_chars,
        high_idf_quantile=args.high_idf_quantile,
        max_rows=args.max_rows,
        summary_path=args.summary_path,
        train_stats_json=args.train_stats_json,
        save_stats_json=args.save_stats_json,
        strict_span_validation=args.strict_span_validation,
        include_answer_hint_features=args.include_answer_hint_features,
        feature_schema_json=args.feature_schema_json,
        summary_json_path=args.summary_json,
        allow_promptless_input=args.allow_promptless_input,
        drop_prelabel_policy_features=args.drop_prelabel_policy_features,
    )


if __name__ == "__main__":
    main()
