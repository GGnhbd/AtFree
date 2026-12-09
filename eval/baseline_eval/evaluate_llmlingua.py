#!/usr/bin/env python3
"""Standalone LLMLingua evaluator using chunk-list compression."""
from __future__ import annotations
import argparse, json, math, sys, time, traceback, importlib.util
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

JsonObj=Dict[str,Any]
ROOT=Path(__file__).resolve().parents[2]; WS=ROOT.parent
for p in (ROOT/"eval", ROOT):
    if str(p) not in sys.path: sys.path.insert(0,str(p))
from eval.atfree_eval import evaluate_atfree_optimized as atfree
from eval.atfree_eval.evaluate_atfree_optimized import (DEFAULT_HF_MODEL,DEFAULT_INPUT,DEFAULT_OUTDIR,append_jsonl,best_reference_scores,build_qa_prompt,clean_generated_answer,compute_prediction_homogeneity,estimate_source_prompt_tokens,generate_answer,load_jsonl,normalize_text,prepare_items,prompt_fixed_parts,recover_question,recover_target_texts,resolve_prompt_template,sint,token_count,truncate_context_to_budget_with_suffix,write_json)

DEFAULT_OUT=DEFAULT_OUTDIR/"llmlingua_dedicated"
DEFAULT_L2="microsoft/llmlingua-2-xlm-roberta-large-meetingbank"

LONG_BENCH_OFFICIAL_MAX_NEW_TOKENS: Dict[str, int] = {}
LONG_BENCH_OFFICIAL_EVAL_MODULE: Any = None
LONG_BENCH_OFFICIAL_ROOT: Path | None = None

def apply_chat_template_for_model(prompt: str, tokenizer, mode: str = "none") -> str:
    """Wrap prompt with tokenizer chat template for Instruct models.
    
    Gracefully degrades to raw prompt for base models without chat_template.
    """
    mode = (mode or "").strip().lower()
    if mode == "none":
        return prompt
    if mode != "user_only":
        raise ValueError(f"Unsupported chat_template_mode={mode!r}")
    if not getattr(tokenizer, "chat_template", None):
        print(f"[WARN] chat_template_mode=user_only but tokenizer has no chat_template. "
              f"Using raw prompt. For Instruct models, use models like Llama-2-7B-Chat or Qwen2.5-7B-Instruct.", flush=True)
        return prompt
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    chat_tpl = getattr(tokenizer, "chat_template", "") or ""
    if "enable_thinking" in chat_tpl:
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        **kwargs,
    )

def is_longbench_official(args: argparse.Namespace | None = None, tmpl: str = "") -> bool:
    t = tmpl or (getattr(args, "prompt_template", "") if args is not None else "")
    return t == "longbench_official" or t.startswith("longbench_official_")

def _resolve_lb_dataset(row: JsonObj, args: argparse.Namespace | None = None) -> str:
    ds = ""
    if args is not None:
        ds = normalize_text(getattr(args, "longbench_dataset", "")).strip().lower()
    if not ds:
        ds = normalize_text(row.get("dataset_name") or row.get("task_group") or row.get("category") or row.get("dataset") or "").strip().lower()
    return ds.replace("longbench_", "")

def _row_with_dataset(row: JsonObj, args: argparse.Namespace) -> JsonObj:
    ds = _resolve_lb_dataset(row, args)
    if ds and not (row.get("dataset_name") or row.get("task_group") or row.get("category") or row.get("dataset")):
        r = dict(row)
        r["dataset"] = ds
        return r
    return row

def recover_prompt_input(row: JsonObj, args: argparse.Namespace) -> str:
    if is_longbench_official(args):
        for key in ("input", "question", "query", "instruction"):
            val = normalize_text(row.get(key, "")).strip()
            if val:
                return val
        ds = _resolve_lb_dataset(row, args)
        fallback_by_dataset = {
            "multi_news": "Please write a concise summary of the following news articles.",
            "samsum": "Please summarize the following dialogue.",
            "gov_report": "Please write a concise summary of the following report.",
            "qmsum": "Please write a concise summary of the following meeting transcript.",
            "multi_x_science_sum": "Please write a concise scientific summary of the following papers.",
        }
        return fallback_by_dataset.get(ds, "")
    return recover_question(row)

def load_longbench_official(args: argparse.Namespace) -> None:
    """Load official LongBench v1 prompt/maxlen/eval.py only for official mode."""
    global LONG_BENCH_OFFICIAL_MAX_NEW_TOKENS, LONG_BENCH_OFFICIAL_EVAL_MODULE, LONG_BENCH_OFFICIAL_ROOT
    if not is_longbench_official(args):
        return
    root = Path(args.longbench_root).expanduser()
    required = [
        root / "eval.py",
        root / "metrics.py",
        root / "config" / "dataset2prompt.json",
        root / "config" / "dataset2maxlen.json",
    ]
    missing = [str(x) for x in required if not x.exists()]
    if missing:
        msg = "Missing official LongBench files:\n  - " + "\n  - ".join(missing)
        if args.longbench_require_official_files:
            raise FileNotFoundError(msg)
        print("[WARN] " + msg, flush=True)
        return

    with (root / "config" / "dataset2prompt.json").open("r", encoding="utf-8") as f:
        atfree.LONGBENCH_OFFICIAL_PROMPTS = json.load(f)
        globals()["LONGBENCH_OFFICIAL_PROMPTS"] = atfree.LONGBENCH_OFFICIAL_PROMPTS
    with (root / "config" / "dataset2maxlen.json").open("r", encoding="utf-8") as f:
        LONG_BENCH_OFFICIAL_MAX_NEW_TOKENS = {str(k): int(v) for k, v in json.load(f).items()}
        if hasattr(atfree, "LONGBENCH_OFFICIAL_MAX_NEW_TOKENS"):
            atfree.LONGBENCH_OFFICIAL_MAX_NEW_TOKENS = dict(LONG_BENCH_OFFICIAL_MAX_NEW_TOKENS)

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("longbench_official_eval_for_llmlingua", root / "eval.py")
    if spec is None or spec.loader is None:
        if args.longbench_require_official_files:
            raise ImportError(f"Could not load official LongBench eval.py from {root}")
    else:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        LONG_BENCH_OFFICIAL_EVAL_MODULE = module
    LONG_BENCH_OFFICIAL_ROOT = root

def official_max_new_tokens(row: JsonObj, args: argparse.Namespace) -> int:
    latency_max_new = int(getattr(args, "latency_max_new_tokens", 0) or 0)
    if latency_max_new > 0:
        return latency_max_new
    if is_longbench_official(args):
        ds = _resolve_lb_dataset(row, args)
        if ds in LONG_BENCH_OFFICIAL_MAX_NEW_TOKENS:
            return int(LONG_BENCH_OFFICIAL_MAX_NEW_TOKENS[ds])
    return int(args.max_new_tokens)

def truncate_prompt_middle_to_budget(prompt: str, tok: Any, max_prompt_tokens: int) -> Tuple[str, bool, int]:
    ids = tok(prompt or "", add_special_tokens=False)["input_ids"]
    if max_prompt_tokens <= 0 or len(ids) <= max_prompt_tokens:
        return prompt, False, len(ids)
    half = max_prompt_tokens // 2
    prompt2 = tok.decode(ids[:half], skip_special_tokens=True) + tok.decode(ids[-half:], skip_special_tokens=True)
    return prompt2, True, token_count(prompt2, tok)

def build_final_prompt_lb(row: JsonObj, ctx: str, args: argparse.Namespace) -> str:
    src = normalize_text(row.get("cleaned_prompt_text", "")).strip()
    eff = resolve_prompt_template(row, args.prompt_template)
    return build_qa_prompt(recover_prompt_input(row, args), ctx, prompt_template=eff, source_text=src)

def longbench_eval_prediction(pred: str, dataset: str) -> str:
    if dataset in {"trec", "triviaqa", "samsum", "lsht"}:
        return normalize_text(pred).lstrip("\n").split("\n")[0]
    return pred

def longbench_official_score(row: JsonObj, pred: str, refs: List[str], args: argparse.Namespace) -> float | None:
    if not is_longbench_official(args) or LONG_BENCH_OFFICIAL_EVAL_MODULE is None:
        return None
    ds = _resolve_lb_dataset(row, args)
    metric_map = getattr(LONG_BENCH_OFFICIAL_EVAL_MODULE, "dataset2metric", {})
    if ds not in metric_map:
        return None
    metric = metric_map[ds]
    pred_eval = longbench_eval_prediction(pred, ds)
    all_classes = row.get("all_classes", None)
    best = 0.0
    for gold in refs:
        try:
            best = max(best, float(metric(pred_eval, gold, all_classes=all_classes)))
        except TypeError:
            best = max(best, float(metric(pred_eval, gold)))
    return 100.0 * best


def log(s:str,fp:Path|None=None)->None:
    line=f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"; print(line,flush=True)
    if fp: fp.open("a",encoding="utf-8").write(line+"\n")

def mean_num(rs:List[JsonObj],k:str)->float:
    xs=[float(r[k]) for r in rs if not r.get("skipped") and isinstance(r.get(k),(int,float))]
    return mean(xs) if xs else 0.0

def pct(xs:List[float],q:float)->float:
    if not xs: return 0.0
    xs=sorted(xs); pos=(len(xs)-1)*q; lo=math.floor(pos); hi=math.ceil(pos)
    return float(xs[lo]) if lo==hi else float(xs[lo]*(hi-pos)+xs[hi]*(pos-lo))

def parse_ratios(s:str)->List[float]:
    xs=[float(x) for x in (s or "").replace(","," ").split() if x.strip()]
    return xs or [0.3125]

def build_compressor(args:argparse.Namespace)->Any:
    if args.llmlingua_repo:
        repo=str(Path(args.llmlingua_repo).expanduser().resolve())
        if repo not in sys.path: sys.path.insert(0,repo)
    from llmlingua import PromptCompressor  # type: ignore
    dev="cuda" if args.llmlingua_device=="auto" and torch.cuda.is_available() else args.llmlingua_device
    if dev=="auto": dev="cpu"
    cfg={"trust_remote_code":True,"torch_dtype":torch.float16 if dev=="cuda" else torch.float32}
    l2cfg={"max_batch_size":args.llmlingua2_max_batch_size} if args.use_llmlingua2 else {}
    return PromptCompressor(args.llmlingua_model,device_map=dev,model_config=cfg,use_llmlingua2=args.use_llmlingua2,llmlingua2_config=l2cfg)

def official_context(row: JsonObj, args: argparse.Namespace) -> str:
    src = normalize_text(row.get("cleaned_prompt_text", "")).strip()
    if not src or not is_longbench_official(args):
        return ""
    try:
        eff = resolve_prompt_template(row, args.prompt_template)
        q = recover_prompt_input(row, args)
        pre, suf = prompt_fixed_parts(src, q, eff)
        if pre and src.startswith(pre):
            body = src[len(pre):]
            if suf and body.endswith(suf):
                return body[:-len(suf)].strip()
            if not suf:
                return body.strip()
    except Exception:
        return ""
    return ""

def raw_context(row:JsonObj, args: argparse.Namespace | None = None)->str:
    if args is not None and is_longbench_official(args):
        official_ctx = official_context(row, args)
        if official_ctx:
            return official_ctx
    p=normalize_text(row.get("cleaned_prompt_text","")).strip(); m="\n\nContext:\n"
    return p.split(m,1)[1].strip() if m in p else normalize_text(row.get("context","")).strip() or p

def get_chunks(row:JsonObj,tok:Any,mode:str,args: argparse.Namespace | None = None)->Tuple[List[str],JsonObj]:
    if mode=="raw":
        c=raw_context(row, args); return ([c] if c else []),{"llmlingua_context_items":"raw","llmlingua_input_chunks":1 if c else 0}
    src=dict(row)
    if mode=="original" and isinstance(row.get("original_items"),list) and row.get("original_items"):
        src["items"]=row.get("original_items")
    items=prepare_items(src,"stage1_only",tok); arr=[]
    for it in items:
        txt=normalize_text(it.get("_selection_text","")).strip()
        if txt: arr.append((sint(it.get("order_idx",10**9),10**9),sint(it.get("chunk_id",10**9),10**9),txt))
    arr.sort(key=lambda x:(x[0],x[1]))
    return [x[2] for x in arr],{"llmlingua_context_items":mode,"llmlingua_input_chunks":len(arr)}

def budget(row:JsonObj,tok:Any,tmpl:str,max_prompt:int,ratio:float,raw_toks:int,args:argparse.Namespace)->int:
    _ = (row, tok, tmpl, max_prompt, args)
    return max(1,int(round(max(1,raw_toks)*max(0.01,ratio))))

def compress(comp:Any,chunks:List[str],q:str,target:int,args:argparse.Namespace)->Tuple[str,JsonObj]:
    if not chunks: return "",{"llmlingua_origin_tokens":0,"llmlingua_compressed_tokens":0}
    if args.use_llmlingua2 and args.llmlingua2_official_longbench_config:
        ft=[x.replace("\\n","\n") for x in args.llmlingua2_force_tokens.split(",") if x!=""]
        # Use the per-call budget `target` (derived from the current budget ratio)
        # rather than the static args.llmlingua2_target_token, so that different
        # budget ratios actually produce different compression targets.
        used_target=max(1,int(target))
        res=comp.compress_prompt(chunks,rate=float(args.llmlingua2_rate),target_token=used_target,use_context_level_filter=args.llmlingua2_use_context_level_filter,use_token_level_filter=True,force_tokens=ft,drop_consecutive=args.llmlingua2_drop_consecutive,force_reserve_digit=args.llmlingua2_force_reserve_digit)
        text=normalize_text(res.get("compressed_prompt","")).strip() or "\n\n".join(chunks)
        return text,{"llmlingua_origin_tokens":sint(res.get("origin_tokens",0),0),"llmlingua_compressed_tokens":sint(res.get("compressed_tokens",0),0),"llmlingua_reported_ratio":normalize_text(res.get("ratio","")),"llmlingua_reported_rate":normalize_text(res.get("rate","")),"llmlingua2_config":"official_longbench","llmlingua2_used_target_token":used_target,"llmlingua2_used_rate":float(args.llmlingua2_rate),"llmlingua2_used_force_tokens":ft,"llmlingua2_used_context_level_filter":args.llmlingua2_use_context_level_filter,"llmlingua2_used_drop_consecutive":args.llmlingua2_drop_consecutive,"llmlingua2_used_force_reserve_digit":args.llmlingua2_force_reserve_digit}
    common={"target_token":float(max(1,target)),"use_context_level_filter":True}
    if args.use_llmlingua2:
        res=comp.compress_prompt(chunks,question=q,force_tokens=["\n",".","?","!",":"],drop_consecutive=False,force_reserve_digit=True,**common)
    else:
        res=comp.compress_prompt(chunks,question=q,condition_in_question="after_condition",reorder_context="original" if args.keep_original_order else "sort",dynamic_context_compression_ratio=0.4,condition_compare=True,context_budget="+100",rank_method="longllmlingua",concate_question=False,use_token_level_filter=True,use_sentence_level_filter=False,**common)
    text=normalize_text(res.get("compressed_prompt","")).strip() or "\n\n".join(chunks)
    return text,{"llmlingua_origin_tokens":sint(res.get("origin_tokens",0),0),"llmlingua_compressed_tokens":sint(res.get("compressed_tokens",0),0),"llmlingua_reported_ratio":normalize_text(res.get("ratio","")),"llmlingua_reported_rate":normalize_text(res.get("rate","")),"llmlingua2_config":"budget_target" if args.use_llmlingua2 else "longllmlingua"}

def fit(row:JsonObj,ctx:str,tok:Any,max_prompt:int,tmpl:str,args:argparse.Namespace)->Tuple[str,bool,int]:
    q=recover_prompt_input(row,args); src=normalize_text(row.get("cleaned_prompt_text","")).strip(); eff=resolve_prompt_template(row,tmpl)
    pre,suf=prompt_fixed_parts(src,q,eff); before=token_count(pre+ctx+suf,tok)
    if max_prompt<=0 or before<=max_prompt or is_longbench_official(args): return ctx,False,before
    tr=truncate_context_to_budget_with_suffix(pre,ctx,suf,tok,max_prompt)
    return tr,True,token_count(pre+tr+suf,tok)

def summarize(rs:List[JsonObj])->JsonObj:
    done=[r for r in rs if not r.get("skipped")]; skip=[r for r in rs if r.get("skipped")]
    lens=[float(r.get("prompt_tokens",0)) for r in done if isinstance(r.get("prompt_tokens"),(int,float))]
    out={"num_records":len(rs),"num_samples":len(done),"num_skipped":len(skip),"skip_rate":len(skip)/max(1,len(rs)),"median_prompt_tokens":median(lens) if lens else 0.0,"p90_prompt_tokens":pct(lens,.9),"p95_prompt_tokens":pct(lens,.95),"max_prompt_tokens":max(lens) if lens else 0.0}
    out.update({"avg_context_tokens":mean_num(rs,"target_context_tokens"),"avg_kept_chunks":mean_num(rs,"llmlingua_input_chunks"),"avg_select_context_s":mean_num(rs,"select_context_s"),"avg_context_compression_ratio":mean_num(rs,"target_context_tokens")/max(1.0,mean_num(rs,"source_prompt_tokens_est")),"avg_prompt_compression_ratio":mean_num(rs,"prompt_tokens")/max(1.0,mean_num(rs,"source_prompt_tokens_est")),"avg_context_tokens_saved_est":max(0.0,mean_num(rs,"source_prompt_tokens_est")-mean_num(rs,"target_context_tokens")),"avg_prompt_tokens_saved_est":max(0.0,mean_num(rs,"source_prompt_tokens_est")-mean_num(rs,"prompt_tokens"))})
    keys=["source_prompt_tokens_est","raw_context_tokens","target_context_tokens","prompt_tokens","llmlingua_input_chunks","llmlingua_origin_tokens","llmlingua_compressed_tokens","compress_s","select_context_s","latency_s","ttft_s","end_to_end_latency_s","end_to_end_ttft_s","peak_gpu_mem_mb","exact_match","token_f1","rouge_l_f1","longbench_official_score"]
    for k in keys: out[("avg_"+k) if k not in ("exact_match","token_f1","rouge_l_f1","longbench_official_score") else k]=mean_num(rs,k)
    out.update(compute_prediction_homogeneity(rs)); return out

def eval_one(rows:List[JsonObj],comp:Any,model:Any,tok:Any,r:float,args:argparse.Namespace,out_jsonl:Path,logf:Path)->JsonObj:
    if out_jsonl.exists() and args.overwrite: out_jsonl.unlink()
    rs=[] if not out_jsonl.exists() else [json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    seen={str(x.get("conversation_id","") ) for x in rs}; pending=[]; total=min(len(rows),args.max_samples) if args.max_samples>0 else len(rows)
    for i,row in enumerate(rows):
        if args.max_samples>0 and i>=args.max_samples: break
        cid=str(row.get("conversation_id",""))
        if cid in seen: continue
        try:
            row_eff=_row_with_dataset(row,args)
            if "all_classes" not in row_eff or row_eff.get("all_classes") is None:
                row_eff=dict(row_eff)
                row_eff["all_classes"]=[]
            if i%5==0: log(f"[INFO] phase={args.phase} b={r:.4f} {i+1}/{total} id={cid}",logf)
            if args.phase == "generate":
                prompt = normalize_text(row_eff.get("prompt_text", ""))
                refs = list(row_eff.get("reference_answers", []))
                raw_toks = sint(row_eff.get("raw_context_tokens", 0), 0)
                ptok_est = sint(row_eff.get("prompt_tokens_est", 0), 0)
                sample_max_new = sint(row_eff.get("max_new_tokens_used", args.max_new_tokens), args.max_new_tokens)
                comp_s = float(row_eff.get("compress_s", 0.0))
                cdiag = {}
                diag = {}
                trunc = bool(row_eff.get("post_truncated_to_prompt_budget", False))
                prompt_middle_truncated = bool(row_eff.get("official_middle_truncated", False))
            else:
                chunk_mode = "raw" if is_longbench_official(args) else args.context_items
                cs,cdiag=get_chunks(row_eff,tok,chunk_mode,args); raw="\n\n".join(cs); raw_toks=token_count(raw,tok) if raw else 0; tgt=budget(row_eff,tok,args.prompt_template,args.full_max_prompt_tokens,r,raw_toks,args)
                t0=time.perf_counter(); ctx,diag=compress(comp,cs,recover_prompt_input(row_eff,args),tgt,args); ctx,trunc,ptok_est=fit(row_eff,ctx,tok,args.full_max_prompt_tokens,args.prompt_template,args); comp_s=time.perf_counter()-t0
                prompt=build_final_prompt_lb(row_eff,ctx,args)
                prompt_middle_truncated=False
                if is_longbench_official(args):
                    prompt,prompt_middle_truncated,ptok_est=truncate_prompt_middle_to_budget(prompt,tok,args.full_max_prompt_tokens)
                refs=recover_target_texts(row_eff)
                sample_max_new=official_max_new_tokens(row_eff,args)
                if args.phase == "compress":
                    rec={"mode":"llmlingua","variant":"llmlingua2" if args.use_llmlingua2 else "longllmlingua","phase":"compress","budget_ratio":r,"conversation_id":row_eff.get("conversation_id",""),"dataset":_resolve_lb_dataset(row_eff,args),"prompt_template":args.prompt_template,"source_prompt_tokens_est":estimate_source_prompt_tokens(row_eff,tok),"raw_context_tokens":raw_toks,"target_context_tokens":tgt,"final_budget_ratio":r,"effective_stage2_budget_ratio":r,"stage1_keep_ratio":1.0,"prompt_tokens_est":ptok_est,"max_new_tokens_used":sample_max_new,"compress_s":comp_s,"select_context_s":comp_s,"end_to_end_latency_s":comp_s,"end_to_end_ttft_s":comp_s,"post_truncated_to_prompt_budget":trunc or prompt_middle_truncated,"official_middle_truncated":prompt_middle_truncated,"prompt_text":prompt,"reference_answers":refs,"answers":refs,"target_text":refs[0] if refs else "","all_classes":row_eff.get("all_classes", []),"length":row_eff.get("length", row_eff.get("prompt_length", row_eff.get("source_length", 0))),"skipped":False,**cdiag,**diag}
                    log(f"[COMPRESSED] b={r:.4f} id={cid} raw={raw_toks} target={tgt} prompt_est={ptok_est} comp_s={comp_s:.3f}",logf)
                    rs.append(rec); pending.append(rec)
                    if len(pending)>=max(1,args.write_batch_size): append_jsonl(out_jsonl,pending); pending.clear()
                    continue
            pred,lat,ttft,prefill,ptok,gtok,mem,timeout,err=generate_answer(model,tok,apply_chat_template_for_model(prompt,tok,getattr(args,"chat_template_mode","none")),sample_max_new,args.temperature,sample_timeout_s=args.sample_timeout_s,measure_prefill_time=args.measure_prefill_time)
            pred=pred if is_longbench_official(args) else clean_generated_answer(pred); skipped=bool(timeout or err)
            rec={"mode":"llmlingua","variant":"llmlingua2" if args.use_llmlingua2 else "longllmlingua","phase":"generate" if args.phase=="generate" else "full","budget_ratio":r,"conversation_id":row_eff.get("conversation_id",""),"dataset":_resolve_lb_dataset(row_eff,args),"prompt_template":args.prompt_template,"source_prompt_tokens_est":estimate_source_prompt_tokens(row_eff,tok),"raw_context_tokens":raw_toks,"target_context_tokens":tgt if args.phase != "generate" else sint(row_eff.get("target_context_tokens", 0), 0),"final_budget_ratio":r,"effective_stage2_budget_ratio":r,"stage1_keep_ratio":1.0,"prompt_tokens":ptok,"prompt_tokens_est":ptok_est,"generated_tokens":gtok,"max_new_tokens_used":sample_max_new,"compress_s":comp_s,"select_context_s":comp_s,"latency_s":lat,"ttft_s":ttft,"prefill_time_s":prefill,"end_to_end_latency_s":comp_s+lat,"end_to_end_ttft_s":comp_s+ttft,"peak_gpu_mem_mb":mem,"post_truncated_to_prompt_budget":trunc or prompt_middle_truncated,"official_middle_truncated":prompt_middle_truncated,"generation_timeout_hit":timeout,"generation_error":err,"skipped":skipped,"prediction":pred,"reference_answers":refs,"answers":refs,"target_text":refs[0] if refs else "","all_classes":row_eff.get("all_classes", []),"length":row_eff.get("length", row_eff.get("prompt_length", row_eff.get("source_length", 0))),**cdiag,**diag}
            official_score=longbench_official_score(row_eff,pred,refs,args)
            if official_score is not None: rec["longbench_official_score"]=official_score
            if skipped: rec.update({"skip_reason":"generation_timeout" if timeout else "generation_error","exact_match":None,"token_f1":None,"rouge_l_f1":None})
            else:
                em,f1,rouge,bref=best_reference_scores(pred,refs); rec.update({"exact_match":em,"token_f1":f1,"rouge_l_f1":rouge,"best_reference_text":bref})
            log(f"[DONE] phase={args.phase} b={r:.4f} id={cid} skip={skipped} raw={raw_toks} target={rec.get('target_context_tokens')} prompt={ptok} max_new={sample_max_new} comp_s={comp_s:.3f} e2e={comp_s+lat:.3f} f1={rec.get('token_f1')} lb_score={rec.get('longbench_official_score')}",logf)
        except Exception as e:
            rec={"mode":"llmlingua","budget_ratio":r,"conversation_id":row.get("conversation_id",""),"skipped":True,"skip_reason":"exception","exception":repr(e),"traceback":traceback.format_exc()}; log(f"[SKIP] phase={args.phase} b={r:.4f} id={cid} err={repr(e)}",logf)
        rs.append(rec); pending.append(rec)
        if len(pending)>=max(1,args.write_batch_size): append_jsonl(out_jsonl,pending); pending.clear()
    if pending: append_jsonl(out_jsonl,pending)
    return summarize(rs)

def main()->None:
    ap=argparse.ArgumentParser(description="Dedicated LLMLingua evaluator")
    ap.add_argument("--phase", default="full", choices=["full", "compress", "generate"])
    ap.add_argument("--input_jsonl",default=str(DEFAULT_INPUT)); ap.add_argument("--output_dir",default=str(DEFAULT_OUT)); ap.add_argument("--hf_model",default=DEFAULT_HF_MODEL)
    ap.add_argument("--llmlingua_repo",default=str(WS/"llmlingua")); ap.add_argument("--llmlingua_model",default=DEFAULT_L2); ap.add_argument("--llmlingua_device",default="cpu",choices=["auto","cpu","cuda"]); ap.add_argument("--use_llmlingua2",action="store_true"); ap.add_argument("--llmlingua2_max_batch_size",type=int,default=50)
    ap.add_argument("--llmlingua2_official_longbench_config",action="store_true",help="Use official LLMLingua-2 LongBench compression settings from experiments/llmlingua2/evaluation/scripts/compress.sh: target_token=2000 and force_tokens='\\n,?,!,.' unless overridden.")
    ap.add_argument("--llmlingua2_target_token",type=int,default=2000); ap.add_argument("--llmlingua2_rate",type=float,default=0.5); ap.add_argument("--llmlingua2_force_tokens",default="\\n,?,!,.")
    ap.add_argument("--llmlingua2_use_context_level_filter",action="store_true"); ap.add_argument("--llmlingua2_drop_consecutive",action="store_true"); ap.add_argument("--llmlingua2_force_reserve_digit",action="store_true")
    ap.add_argument("--context_items",default="original",choices=["original","raw"]); ap.add_argument("--keep_original_order",action="store_true"); ap.add_argument("--budget_ratios",default="0.5 0.40625 0.3125")
    ap.add_argument("--full_max_prompt_tokens",type=int,default=32768); ap.add_argument("--prompt_template",default="auto_longbench");
    ap.add_argument("--longbench_root",type=str,default=str(ROOT / "datasets" / "LongBench"))
    ap.add_argument("--longbench_official",action="store_true",help="Accepted for protocol compatibility; official mode is enabled by --prompt_template longbench_official.")
    ap.add_argument("--longbench_max_length",type=int,default=0,help="Official LongBench input prompt max length. If >0, overrides --full_max_prompt_tokens for official prompt middle truncation.")
    ap.add_argument("--longbench_require_official_files",action="store_true")
    ap.add_argument("--longbench_dataset",type=str,default="",help="Optional LongBench dataset short name, e.g. qasper/hotpotqa, used when input rows do not contain dataset metadata.")
    ap.add_argument("--sample_timeout_s",type=float,default=180.0); ap.add_argument("--temperature",type=float,default=0.0); ap.add_argument("--do_sample",action="store_true"); ap.add_argument("--max_new_tokens",type=int,default=128); ap.add_argument("--latency_max_new_tokens",type=int,default=0,help="If >0, override LongBench official generation length for TTFT latency runs."); ap.add_argument("--max_samples",type=int,default=0); ap.add_argument("--warmup_samples",type=int,default=0,help="Run untimed warm-up samples after model loading and before formal measurement."); ap.add_argument("--write_batch_size",type=int,default=10); ap.add_argument("--log_file",default=""); ap.add_argument("--overwrite",action="store_true"); ap.add_argument("--attn_implementation",default="flash_attention_2"); ap.add_argument("--chat_template_mode",default="user_only",choices=["none","user_only"],help="user_only applies apply_chat_template for Instruct models."); ap.add_argument("--measure_prefill_time",action="store_true"); ap.add_argument("--load_in_4bit",action="store_true",help="Load the generation model with bitsandbytes 4-bit quantization."); ap.add_argument("--bnb_4bit_quant_type",default="nf4",choices=["nf4","fp4"]); ap.add_argument("--bnb_4bit_compute_dtype",default="float16",choices=["float16","bfloat16","float32"]); ap.add_argument("--bnb_4bit_use_double_quant",action="store_true")
    args=ap.parse_args();
    if args.longbench_max_length and args.longbench_max_length > 0:
        args.full_max_prompt_tokens = int(args.longbench_max_length)
    if args.longbench_official and args.prompt_template != "longbench_official":
        args.prompt_template = "longbench_official"
    if args.prompt_template != "longbench_official":
        raise ValueError("evaluate_llmlingua_longbench_official.py requires --prompt_template longbench_official (or omit the flag to use the default).")
    load_longbench_official(args); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True); logf=Path(args.log_file) if args.log_file else out/"eval_llmlingua_progress.log"; rs=parse_ratios(args.budget_ratios)
    log(f"[START] phase={args.phase} out={out} model={args.llmlingua_model} l2={args.use_llmlingua2} context={args.context_items} ratios={rs}",logf)
    tok=AutoTokenizer.from_pretrained(args.hf_model,trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    summ={"input_jsonl":args.input_jsonl,"hf_model":args.hf_model,"llmlingua_repo":args.llmlingua_repo,"llmlingua_model":args.llmlingua_model,"llmlingua_device":args.llmlingua_device,"use_llmlingua2":args.use_llmlingua2,"variant":"llmlingua2" if args.use_llmlingua2 else "longllmlingua","context_items":args.context_items,"budget_ratios":rs,"max_samples":args.max_samples,"max_new_tokens":args.max_new_tokens,"latency_max_new_tokens":args.latency_max_new_tokens,"full_max_prompt_tokens":args.full_max_prompt_tokens,"prompt_template":args.prompt_template,"llmlingua2_official_longbench_config":args.llmlingua2_official_longbench_config,"llmlingua2_target_token":args.llmlingua2_target_token,"llmlingua2_rate":args.llmlingua2_rate,"llmlingua2_force_tokens":args.llmlingua2_force_tokens,"llmlingua2_use_context_level_filter":args.llmlingua2_use_context_level_filter,"llmlingua2_drop_consecutive":args.llmlingua2_drop_consecutive,"llmlingua2_force_reserve_digit":args.llmlingua2_force_reserve_digit,"longbench_root":args.longbench_root,"longbench_official":args.longbench_official,"longbench_max_length":args.longbench_max_length,"longbench_dataset":args.longbench_dataset,"longbench_official_loaded":LONG_BENCH_OFFICIAL_ROOT is not None,"longbench_official_eval_loaded":LONG_BENCH_OFFICIAL_EVAL_MODULE is not None,"phase":args.phase}
    rows=None
    comp=None
    model=None
    if args.phase in ("compress","full"):
        rows=load_jsonl(args.input_jsonl,limit=args.max_samples)
        comp=build_compressor(args)
    if args.phase in ("generate", "full"):
        kw={"low_cpu_mem_usage":True,"trust_remote_code":True}
        if args.load_in_4bit:
            compute_dtype={"float16":torch.float16,"bfloat16":torch.bfloat16,"float32":torch.float32}[args.bnb_4bit_compute_dtype]
            kw["quantization_config"]=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type=args.bnb_4bit_quant_type,bnb_4bit_compute_dtype=compute_dtype,bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant)
            kw["device_map"]="auto"
        else:
            kw.update({"dtype":torch.float16 if torch.cuda.is_available() else torch.float32,"device_map":"auto" if torch.cuda.is_available() else None})
        if args.attn_implementation!="auto": kw["attn_implementation"]=args.attn_implementation
        model=AutoModelForCausalLM.from_pretrained(args.hf_model,**kw); model.eval()
    if args.warmup_samples>0:
        if args.phase == "generate":
            raise ValueError("--warmup_samples is only supported for phase=full or phase=compress in evaluate_llmlingua.py")
        warmup_rows=(rows or [])[:int(args.warmup_samples)]
        warmup_dir=out/"warmup"; warmup_dir.mkdir(parents=True,exist_ok=True)
        log(f"[WARMUP_START] samples={len(warmup_rows)} ratios={rs}",logf)
        for r in rs:
            tag=str(r).replace(".","p")
            warmup_jsonl=warmup_dir/f"warmup_predictions_llmlingua_b{tag}.jsonl"
            if warmup_jsonl.exists(): warmup_jsonl.unlink()
            _=eval_one(warmup_rows,comp,model,tok,r,args,warmup_jsonl,logf)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        log(f"[WARMUP_DONE] samples={len(warmup_rows)} ratios={rs}",logf)
    for r in rs:
        tag=str(r).replace(".","p")
        phase_input_rows=rows
        if args.phase=="generate":
            phase_jsonl=out/f"compressed_llmlingua_b{tag}.jsonl"
            phase_input_rows=[json.loads(x) for x in phase_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
            out_jsonl=out/f"predictions_llmlingua_b{tag}.jsonl"
        elif args.phase=="compress":
            out_jsonl=out/f"compressed_llmlingua_b{tag}.jsonl"
        else:
            out_jsonl=out/f"predictions_llmlingua_b{tag}.jsonl"
        summ[("compress_b"+tag) if args.phase=="compress" else f"llmlingua_b{tag}"]=eval_one(phase_input_rows,comp,model,tok,r,args,out_jsonl,logf)
    write_json(out/"summary.json",summ); log(f"[DONE] wrote {out/'summary.json'}",logf)
if __name__=="__main__": main()