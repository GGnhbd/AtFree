#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re
from collections import Counter
from pathlib import Path

W={3:1.0,2:0.6,1:0.8,0:0.2}
STRONG_ALIGN={"sentence_level","span_level","paragraph_level"}
WEAK_ALIGN={"passage_level","section_level","title_level"}
WORD_RE=re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
STOP={"the","a","an","and","or","but","if","then","so","to","of","in","on","for","with","at","by","from","as","is","are","was","were","be","been","being","this","that","these","those","it","its","he","she","they","them","you","your","i","we","our","me","my","his","her","their","do","does","did","can","could","will","would","should","may","might","about","into","than","such","how","what","why","when","where","which","who","whom","also","there","here","have","has","had","not","no","yes","的","了","是","和","也","在","不","有"}

def norm(x): return "" if x is None else str(x).strip()
def key(x): return " ".join(norm(x).lower().split())
def si(x,d=0):
    try:return int(x)
    except:return d

def sf(x,d=0.0):
    try:return float(x)
    except:return d

def sb(x):
    if isinstance(x,bool): return x
    if isinstance(x,(int,float)): return x!=0
    return norm(x).lower() in {"1","true","yes","y"}

def words(t): return [m.group(0).lower() for m in WORD_RE.finditer(t or "")]
def cwords(t): return [x for x in words(t) if x not in STOP and (len(x)>1 or "\u4e00"<=x<="\u9fff")]
def overlap(a,b):
    a,b=set(a),set(b)
    return 0.0 if not a else len(a&b)/float(max(1,len(a)))

def load_jsonl(p):
    out=[]
    with Path(p).open("r",encoding="utf-8-sig") as f:
        for line in f:
            s=line.strip()
            if s: out.append(json.loads(s))
    return out

def write_jsonl(p,rows):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")

def write_json(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("w",encoding="utf-8") as f: json.dump(obj,f,ensure_ascii=False,indent=2)

def row_items(row):
    for k in ("semantic_chunks","items","remaining_items_stage1","original_items"):
        v=row.get(k)
        if isinstance(v,list) and v: return [dict(x) for x in v]
    return []

def item_text(it): return norm(it.get("selection_text") or it.get("text") or it.get("raw_selection_text") or it.get("chunk_text"))
def item_title(it):
    for k in ("current_section_title","section_title","section_name","title"):
        v=norm(it.get(k))
        if v:return v
    m=re.match(r"\s*Title:\s*(.+?)\n",item_text(it))
    return norm(m.group(1)) if m else ""

def answers(row):
    out=[]
    for k in ("recovered_target_text","target_text","target","answer"):
        v=norm(row.get(k))
        if v: out.append(v)
    for k in ("answers","all_answers"):
        v=row.get(k) or []
        if isinstance(v,list): out.extend(norm(x) for x in v if norm(x))
    return list(dict.fromkeys(out))

def titles(row):
    xs=row.get("supporting_titles") or []
    return list(dict.fromkeys(norm(x) for x in xs if norm(x)))

def query(row):
    for k in ("query_text","question","input"):
        v=norm(row.get(k))
        if v:return v
    p=norm(row.get("cleaned_prompt_text") or row.get("recovered_prompt_text") or row.get("raw_prompt_text"))
    m=re.search(r"(?:^|\n)Question:\s*(.+?)(?:\n\nContext:|$)",p,re.I|re.S)
    return m.group(1).strip() if m else ""

def answer_overlap(text,ans):
    tl,tw=text.lower(),cwords(text); best,exact=0.0,False
    for a in ans:
        s=norm(a)
        if not s: continue
        if len(s)>=4 and s.lower() in tl: exact=True
        aw=cwords(s)
        if aw: best=max(best,overlap(aw,tw),overlap(tw,aw))
    return best,exact

def query_overlap(it,row):
    q=sf(it.get("query_overlap_score",it.get("af_query_overlap",0.0)))
    return q if q>0.0 else overlap(cwords(query(row)),cwords(item_text(it)))

def align_q(it): return norm(it.get("best_direct_alignment_quality") or it.get("evidence_alignment_quality") or "none") or "none"
def recall_label_id(must,cand): return 1 if must else 2 if cand else 0
def align_bucket(aq):
    if aq in STRONG_ALIGN: return "strong_align"
    if aq in WEAK_ALIGN: return "weak_align"
    return "none"

def neg_type(it,row,args,ans_ov,ans_exact):
    if si(it.get("label_gain"))>0 or si(it.get("must_recall"))==1 or si(it.get("candidate_recall"))==1: return "positive"
    aq=align_q(it); qov=query_overlap(it,row)
    hard=any((
        si(it.get("label_gain"))==1,
        sb(it.get("has_direct_gold_evidence")) and aq in STRONG_ALIGN,
        sb(it.get("is_gold_context_candidate")),
        sb(it.get("same_gold_title")),
        aq in WEAK_ALIGN,
        key(item_title(it)) in {key(x) for x in titles(row)},
        ans_exact,
        ans_ov>=args.answer_overlap_threshold,
        qov>=args.query_overlap_threshold,
    ))
    return "hard_negative" if hard else "easy_negative"

def rec(row,it,args):
    q,ans,txt,ttl=query(row),answers(row),item_text(it),item_title(it)
    gain=max(0,min(3,si(it.get("label_gain"))))
    must,cand=si(it.get("must_recall"))==1,si(it.get("candidate_recall"))==1
    s1=1 if (must or cand) else 0
    pos="must_recall" if must else "candidate_recall_folded" if (cand and args.fold_candidate_into_must) else "candidate_recall" if cand else "negative"
    aov,aex=answer_overlap(txt,ans)
    aq,ab=align_q(it),align_bucket(align_q(it))
    nt=neg_type(it,row,args,aov,aex)
    s1w=1.0 if pos in {"must_recall","candidate_recall_folded"} else 0.6 if pos=="candidate_recall" else 0.8 if nt=="hard_negative" else 0.2
    return {
        "conversation_id":row.get("conversation_id",""),"group_id":row.get("conversation_id",""),"category":row.get("category",""),"split":row.get("split",""),
        "source_doc_id":it.get("source_doc_id",row.get("source_doc_id",row.get("conversation_id",""))),"query_text":q,"answers":ans,"supporting_titles":titles(row),
        "chunk_id":si(it.get("chunk_id",it.get("order_idx",0))),"order_idx":si(it.get("order_idx",it.get("chunk_id",0))),"current_section_title":ttl,"selection_text":txt,
        "stage1_label":s1,"stage1_binary_label":s1,"binary_label":s1,"stage1_positive_type":pos,"stage1_weight":s1w,"stage1_sample_weight":s1w,
        "stage2_gain":gain,"label_gain":gain,"true_label":si(it.get("true_label")),"recall_label":norm(it.get("recall_label")),"recall_label_id":recall_label_id(must,cand),"stage2_weight":W[gain],"sample_weight":W[gain],
        "must_recall":1 if must else 0,"candidate_recall":1 if cand else 0,"safe_drop":1 if si(it.get("safe_drop"))==1 else 0,"negative_type":nt,
        "label_quality":norm(it.get("label_quality")),"label_source":norm(it.get("label_source")),"has_direct_gold_evidence":sb(it.get("has_direct_gold_evidence")),"best_direct_alignment_quality":aq,"alignment_bucket":ab,
        "evidence_alignment_quality":norm(it.get("evidence_alignment_quality") or aq),"gold_overlap_token_ratio":sf(it.get("gold_overlap_token_ratio",0.0)),"gold_overlap_char_ratio":sf(it.get("gold_overlap_char_ratio",0.0)),
        "is_gold_context_candidate":sb(it.get("is_gold_context_candidate")),"distance_to_nearest_gold_chunk":si(it.get("distance_to_nearest_gold_chunk",-1)),"same_gold_title":sb(it.get("same_gold_title")),
        "query_overlap_score":query_overlap(it,row),"answer_overlap_score":sf(it.get("answer_overlap_score",aov)),"answer_exact_match":1 if aex else 0,
    }

def build(rows,args):
    grouped=[]; flat=[]; stage1=[]; stage2=[]; cnt=Counter(); ds=Counter(); aqc=Counter(); abc=Counter(); src=Counter(); neg=Counter(); pos=Counter(); rlc=Counter()
    for row in rows:
        items=row_items(row)
        if not items: cnt["rows_without_items"]+=1; continue
        rs=[rec(row,it,args) for it in items]
        rs.sort(key=lambda x:(si(x.get("order_idx",0)),si(x.get("chunk_id",0))))
        grouped.append({"conversation_id":row.get("conversation_id",""),"category":row.get("category",""),"split":row.get("split",""),"source_doc_id":row.get("source_doc_id",row.get("conversation_id","")),"query_text":query(row),"answers":answers(row),"supporting_titles":titles(row),"row_num_chunks":len(rs),"row_num_stage1_positive":sum(si(x.get("stage1_binary_label",0)) for x in rs),"row_num_stage2_positive":sum(1 for x in rs if si(x.get("stage2_gain",0))>0),"row_num_must_recall":sum(si(x.get("must_recall",0)) for x in rs),"row_num_candidate_recall":sum(si(x.get("candidate_recall",0)) for x in rs),"items":rs})
        flat.extend(rs); stage1.extend(rs); stage2.extend(rs); cnt["rows_written"]+=1; cnt["chunks_written"]+=len(rs); ds[str(row.get("category",""))]+=1
        for r in rs:
            cnt[f"stage1_binary_{si(r.get('stage1_binary_label',0))}"]+=1; cnt[f"stage2_gain_{si(r.get('stage2_gain',0))}"]+=1; aqc[str(r.get("best_direct_alignment_quality","none"))]+=1; abc[str(r.get("alignment_bucket","none"))]+=1; src[str(r.get("label_source",""))]+=1; neg[str(r.get("negative_type",""))]+=1; pos[str(r.get("stage1_positive_type",""))]+=1; rlc[str(r.get("recall_label",""))]+=1
    summary={"input_rows":len(rows),"rows_written":cnt.get("rows_written",0),"chunks_written":cnt.get("chunks_written",0),"dataset_counter":dict(ds),"counter":dict(cnt),"best_direct_alignment_quality_counter":dict(aqc),"alignment_bucket_counter":dict(abc),"label_source_counter":dict(src),"negative_type_counter":dict(neg),"stage1_positive_type_counter":dict(pos),"recall_label_counter":dict(rlc),"stage2_weights":W,"config":{"fold_candidate_into_must":bool(args.fold_candidate_into_must),"answer_overlap_threshold":float(args.answer_overlap_threshold),"query_overlap_threshold":float(args.query_overlap_threshold)},"notes":{"stage1_binary_rule":"1 if must_recall == 1 or candidate_recall == 1 else 0","stage1_weight_rule":{"must_recall":1.0,"candidate_recall":1.0 if args.fold_candidate_into_must else 0.6,"hard_negative":0.8,"easy_negative":0.2},"stage2_gain_rule":"reuse semantic_chunks[*].label_gain","sampling":"not applied here; this script builds full label tables only","ablation_hint":"run both --fold_candidate_into_must and --no-fold_candidate_into_must for comparison","priority":["gold evidence alignment","gold context candidate","chunk-produced recall labels","lexical overlap only for negative typing"]}}
    return grouped,flat,stage1,stage2,summary

def parse_args():
    ap=argparse.ArgumentParser(description="Build AtFree training labels from chunk labels.")
    ap.add_argument("--input_jsonl",required=True); ap.add_argument("--output_dir",required=True)
    ap.add_argument("--fold_candidate_into_must",action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument("--answer_overlap_threshold",type=float,default=0.85); ap.add_argument("--query_overlap_threshold",type=float,default=0.18)
    return ap.parse_args()

def main():
    a=parse_args(); rows=load_jsonl(a.input_jsonl); out=Path(a.output_dir)
    grouped,flat,stage1,stage2,summary=build(rows,a)
    write_jsonl(out/"grouped_binary.jsonl",grouped); write_jsonl(out/"flat_binary.jsonl",flat); write_jsonl(out/"stage1_train.jsonl",stage1); write_jsonl(out/"stage2_rank_train.jsonl",stage2); write_json(out/"binary_summary.json",summary); write_json(out/"label_summary.json",summary)
    for p in ("grouped_binary.jsonl","flat_binary.jsonl","stage1_train.jsonl","stage2_rank_train.jsonl","label_summary.json"): print(str(out/p))

if __name__=="__main__": main()
