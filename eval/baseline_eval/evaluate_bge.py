#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
EVAL_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(ROOT_DIR))
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from eval.atfree_eval import evaluate_atfree_optimized as base

SUPPORTED_MODES=("bge",)
DEFAULT_BGE_MODEL="BAAI/bge-base-en-v1.5"

def apply_chat_template_for_model(prompt: str, tokenizer, mode: str = "none") -> str:
    mode = (mode or "").strip().lower()
    if mode == "none":
        return prompt
    if mode != "user_only":
        raise ValueError(f"Unsupported chat_template_mode={mode!r}")
    if not getattr(tokenizer, "chat_template", None):
        return prompt
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    chat_tpl = getattr(tokenizer, "chat_template", "") or ""
    if "enable_thinking" in chat_tpl:
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], **kwargs)

def parse_modes(raw):
    ms=list(raw or SUPPORTED_MODES); bad=[m for m in ms if m not in SUPPORTED_MODES]
    if bad: raise ValueError(f"Unsupported modes: {bad}. Allowed: {SUPPORTED_MODES}")
    return ms

def mean_pool(last_hidden_state, attention_mask):
    mask=attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    return (last_hidden_state*mask).sum(dim=1)/mask.sum(dim=1).clamp_min(1e-12)

@torch.inference_mode()
def encode_texts(texts, tokenizer, model, device, batch_size, max_length):
    if not texts: return torch.empty((0, getattr(model.config,"hidden_size",768)), dtype=torch.float32)
    outs=[]
    for i in range(0,len(texts),max(1,batch_size)):
        enc=tokenizer(texts[i:i+max(1,batch_size)],padding=True,truncation=True,max_length=max(8,int(max_length)),return_tensors="pt")
        enc={k:v.to(device) for k,v in enc.items()}
        pooled=mean_pool(model(**enc).last_hidden_state, enc["attention_mask"])
        outs.append(F.normalize(pooled,p=2,dim=1).detach().cpu())
    return torch.cat(outs,dim=0)

def bge_scores(items, query, emb_tokenizer, emb_model, emb_device, batch_size, max_length):
    docs=[str(x.get("_selection_text","")).strip() for x in items]
    if not query.strip() or not any(docs): return [0.0]*len(items)
    q_emb=encode_texts([query],emb_tokenizer,emb_model,emb_device,batch_size,max_length)
    d_emb=encode_texts(docs,emb_tokenizer,emb_model,emb_device,batch_size,max_length)
    if q_emb.shape[0]==0 or d_emb.shape[0]==0: return [0.0]*len(items)
    sims=torch.matmul(d_emb,q_emb[0].unsqueeze(-1)).squeeze(-1)
    return [float(x) for x in sims.tolist()]

def select_context(row,gen_tokenizer,mode,max_prompt_tokens,budget_ratio,prompt_template,emb_tokenizer,emb_model,emb_device,bge_batch_size,bge_max_length,bge_model_path):
    t_select0=time.perf_counter()
    t_prepare0=time.perf_counter()
    items=base.prepare_items(row,"full",gen_tokenizer)
    prepare_s=time.perf_counter()-t_prepare0
    t_prompt0=time.perf_counter()
    prompt_text=str(row.get("cleaned_prompt_text","") or "").strip(); q=base.recover_question(row)
    prefix,suffix=base.prompt_fixed_parts(prompt_text,q,base.resolve_prompt_template(row,prompt_template))
    fixed=base.token_count(prefix+suffix,gen_tokenizer)
    prompt_parts_s=time.perf_counter()-t_prompt0
    if mode=="full":
        marker="\n\nContext:\n"
        t_full0=time.perf_counter()
        ctx=prompt_text.split(marker,1)[1] if marker in prompt_text else (str(row.get("context","") or "").strip() or prompt_text)
        if max_prompt_tokens>0: ctx=base.truncate_context_to_budget_with_suffix(prefix,ctx,suffix,gen_tokenizer,max_prompt_tokens)
        full_fit_s=time.perf_counter()-t_full0
        select_context_s=time.perf_counter()-t_select0
        return ctx,len(items),base.token_count(prefix+ctx+suffix,gen_tokenizer),{"selection_mode":"full","bge_prepare_items_s":prepare_s,"bge_prompt_parts_s":prompt_parts_s,"bge_context_fit_s":full_fit_s,"select_context_s":select_context_s}
    total_ctx=sum(max(0,base.sint(it.get("_text_token_cost",0),0)) for it in items)
    raw_budget=max(1,int(round(total_ctx*budget_ratio)))
    if emb_device.type=="cuda": torch.cuda.synchronize(emb_device)
    t_embed0=time.perf_counter()
    scores=bge_scores(items,q,emb_tokenizer,emb_model,emb_device,bge_batch_size,bge_max_length)
    if emb_device.type=="cuda": torch.cuda.synchronize(emb_device)
    embedding_s=time.perf_counter()-t_embed0
    t_rank0=time.perf_counter()
    ranked=sorted(zip(scores,items),key=lambda x:x[0],reverse=True)
    ranking_s=time.perf_counter()-t_rank0
    t_pack0=time.perf_counter()
    selected=[]; used=0
    for score,it in ranked:
        cost=max(1,base.sint(it.get("_text_token_cost",it.get("token_cost",0)),0))
        if selected and used+cost>raw_budget: continue
        selected.append(dict(it,_baseline_score=float(score))); used+=cost
        if used>=raw_budget: break
    selected.sort(key=lambda x:(base.sint(x.get("order_idx",10**9),10**9),base.sint(x.get("chunk_id",10**9),10**9)))
    keyed=[((base.sint(it.get("chunk_id",-1),-1),base.sint(it.get("order_idx",-1),-1)),str(it.get("_selection_text","")).strip()) for it in selected if str(it.get("_selection_text","")).strip()]
    ctx,kept_keys,ctx_tokens=base.fit_keyed_texts_to_prompt_budget(prefix,keyed,gen_tokenizer,fixed+raw_budget,suffix=suffix)
    pack_fit_s=time.perf_counter()-t_pack0
    select_context_s=time.perf_counter()-t_select0
    diag={"selection_mode":mode,"target_context_tokens":raw_budget,"selected_chunk_ids":[it.get("chunk_id") for it in selected],"bge_model":str(bge_model_path),"bge_prepare_items_s":prepare_s,"bge_prompt_parts_s":prompt_parts_s,"bge_embedding_s":embedding_s,"bge_ranking_s":ranking_s,"bge_pack_fit_s":pack_fit_s,"select_context_s":select_context_s}
    return ctx,len(kept_keys),ctx_tokens,diag

def eval_mode(rows,mode,model,gen_tokenizer,args,out_jsonl,emb_tokenizer,emb_model,emb_device,lb_eval_module=None):
    print(f"[START] mode={mode} samples={min(len(rows), args.max_samples) if args.max_samples > 0 else len(rows)}", flush=True)
    latest={}; pending=[]
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            line=line.strip()
            if not line:
                continue
            try:
                rec=json.loads(line)
            except Exception:
                continue
            cid=str(rec.get("conversation_id",""))
            if cid:
                latest[cid]=rec
        if latest:
            print(f"[RESUME] mode={mode} loaded_existing={len(latest)} from {out_jsonl}", flush=True)
    for i,row in enumerate(rows):
        if args.max_samples>0 and i>=args.max_samples: break
        cid=str(row.get("conversation_id",""))
        if cid in latest:
            print(f"[SKIP_DONE] mode={mode} sample={i+1} id={cid}", flush=True)
            continue
        print(f"[RUN] mode={mode} sample={i+1} id={cid}", flush=True)
        try:
            ctx,kept_chunks,context_tokens,diag=select_context(row,gen_tokenizer,mode,args.full_max_prompt_tokens,args.default_budget_ratio,args.prompt_template,emb_tokenizer,emb_model,emb_device,args.bge_batch_size,args.bge_max_length,args.bge_model)
            prompt=base.build_final_prompt(row,ctx,mode,args.prompt_template)
            prompt=apply_chat_template_for_model(prompt,gen_tokenizer,args.chat_template_mode)
            gold_refs=base.recover_target_texts(row)
            base.reset_runtime_diagnostics(model)
            pred,lat,ttft,prefill,prompt_tokens,gen_tokens,mem,timeout_hit,gen_error=base.generate_answer(model,gen_tokenizer,prompt,args.max_new_tokens,args.temperature,sample_timeout_s=args.sample_timeout_s,measure_prefill_time=args.measure_prefill_time)
            pred=base.clean_generated_answer(pred); skipped=bool(timeout_hit or gen_error)
            select_context_s=float(diag.get("select_context_s",0.0))
            source_prompt_tokens_est=base.estimate_source_prompt_tokens(row,gen_tokenizer)
            rec={"mode":mode,"conversation_id":cid,"prompt_template":args.prompt_template,"chat_template_mode":args.chat_template_mode,"source_prompt_tokens_est":source_prompt_tokens_est,"raw_context_tokens":source_prompt_tokens_est if mode=="full" else diag.get("target_context_tokens",0)/max(1e-12,float(args.default_budget_ratio)),"target_context_tokens":0 if mode=="full" else diag.get("target_context_tokens",0),"final_budget_ratio":1.0 if mode=="full" else float(args.default_budget_ratio),"effective_stage2_budget_ratio":1.0 if mode=="full" else float(args.default_budget_ratio),"stage1_keep_ratio":1.0,"prompt_tokens":prompt_tokens,"prompt_tokens_est":base.token_count(prompt,gen_tokenizer),"generated_tokens":gen_tokens,"kept_chunks":kept_chunks,"context_tokens":context_tokens,"select_context_s":select_context_s,"end_to_end_latency_s":select_context_s+lat,"end_to_end_ttft_s":select_context_s+ttft,"prefill_time_s":prefill,"peak_gpu_mem_mb":mem,"latency_s":lat,"ttft_s":ttft,"generation_timeout_hit":timeout_hit,"generation_error":gen_error,"skipped":skipped,"prediction":pred,"target_text":gold_refs[0] if gold_refs else "","reference_answers":gold_refs,"answers":gold_refs,"num_reference_answers":len(gold_refs),"all_classes":row.get("all_classes", []),"length":row.get("length", row.get("prompt_length", row.get("source_length", 0)))}
            rec.update(diag); rec.update(base.collect_runtime_diagnostics(model))
            if skipped:
                rec["skip_reason"]="generation_timeout" if timeout_hit else "generation_error"
                rec["exact_match"]=rec["token_f1"]=rec["rouge_l_f1"]=rec["longbench_official_score"]=None
            else:
                em,f1,rouge,best_ref=base.best_reference_scores(pred,gold_refs)
                rec.update({"exact_match":em,"token_f1":f1,"rouge_l_f1":rouge,"best_reference_text":best_ref})
                lb_score=None
                if lb_eval_module is not None and args.longbench_dataset:
                    ds=args.longbench_dataset; metric_map=getattr(lb_eval_module,"dataset2metric",{})
                    if ds in metric_map:
                        metric=metric_map[ds]; all_classes=row.get("all_classes",None); best=0.0
                        for gold in gold_refs:
                            try: best=max(best,float(metric(pred,gold,all_classes=all_classes)))
                            except TypeError: best=max(best,float(metric(pred,gold)))
                        lb_score=100.0*best
                if lb_score is not None: rec["longbench_official_score"]=lb_score
                print(f"[DONE] mode={mode} sample={i+1} id={cid} prompt_tokens={prompt_tokens} ttft_s={ttft:.3f} token_f1={f1:.3f} lb_score={lb_score}", flush=True)
        except Exception as e:
            rec={"mode":mode,"conversation_id":cid,"skipped":True,"skip_reason":"exception","exception":repr(e)}
            print(f"[EXCEPTION] mode={mode} sample={i+1} id={cid} error={repr(e)}", flush=True)
        latest[cid]=rec; pending.append(rec)
        if len(pending)>=max(1,args.write_batch_size): base.append_jsonl(out_jsonl,pending); pending=[]
    if pending: base.append_jsonl(out_jsonl,pending)
    final=list(latest.values())
    completed=[r for r in final if not r.get("skipped",False)]
    prompt_lengths=[float(r.get("prompt_tokens",0.0)) for r in completed if isinstance(r.get("prompt_tokens"),(int,float))]
    summary={"num_records":len(final),"num_samples":len(completed),"num_skipped":sum(1 for r in final if r.get("skipped",False)),"skip_rate":sum(1 for r in final if r.get("skipped",False))/max(1,len(final)),"avg_source_prompt_tokens_est":base.mean_numeric(final,"source_prompt_tokens_est"),"avg_raw_context_tokens":base.mean_numeric(final,"raw_context_tokens"),"avg_target_context_tokens":base.mean_numeric(final,"target_context_tokens"),"avg_prompt_tokens":base.mean_numeric(final,"prompt_tokens"),"median_prompt_tokens":base.median(prompt_lengths) if prompt_lengths else 0.0,"p90_prompt_tokens":base.percentile(prompt_lengths,0.90),"p95_prompt_tokens":base.percentile(prompt_lengths,0.95),"max_prompt_tokens":max(prompt_lengths) if prompt_lengths else 0.0,"avg_kept_chunks":base.mean_numeric(final,"kept_chunks"),"avg_context_tokens":base.mean_numeric(final,"context_tokens"),"avg_select_context_s":base.mean_numeric(final,"select_context_s"),"avg_bge_prepare_items_s":base.mean_numeric(final,"bge_prepare_items_s"),"avg_bge_prompt_parts_s":base.mean_numeric(final,"bge_prompt_parts_s"),"avg_bge_embedding_s":base.mean_numeric(final,"bge_embedding_s"),"avg_bge_ranking_s":base.mean_numeric(final,"bge_ranking_s"),"avg_bge_pack_fit_s":base.mean_numeric(final,"bge_pack_fit_s"),"avg_bge_context_fit_s":base.mean_numeric(final,"bge_context_fit_s"),"avg_latency_s":base.mean_numeric(final,"latency_s"),"avg_ttft_s":base.mean_numeric(final,"ttft_s"),"avg_end_to_end_latency_s":base.mean_numeric(final,"end_to_end_latency_s"),"avg_end_to_end_ttft_s":base.mean_numeric(final,"end_to_end_ttft_s"),"avg_prefill_time_s":base.mean_numeric(final,"prefill_time_s"),"avg_peak_gpu_mem_mb":base.mean_numeric(final,"peak_gpu_mem_mb"),"avg_context_compression_ratio":base.mean_numeric(final,"context_tokens")/max(1.0,base.mean_numeric(final,"source_prompt_tokens_est")),"avg_prompt_compression_ratio":base.mean_numeric(final,"prompt_tokens")/max(1.0,base.mean_numeric(final,"source_prompt_tokens_est")),"avg_context_tokens_saved_est":max(0.0,base.mean_numeric(final,"source_prompt_tokens_est")-base.mean_numeric(final,"context_tokens")),"avg_prompt_tokens_saved_est":max(0.0,base.mean_numeric(final,"source_prompt_tokens_est")-base.mean_numeric(final,"prompt_tokens")),"exact_match":base.mean_numeric(final,"exact_match"),"token_f1":base.mean_numeric(final,"token_f1"),"rouge_l_f1":base.mean_numeric(final,"rouge_l_f1")}
    summary["longbench_official_score"]=base.mean_numeric(final,"longbench_official_score") if any(isinstance(r.get("longbench_official_score"),(int,float)) for r in final) else None
    summary.update(base.compute_prediction_homogeneity(final))
    return summary

def main():
    ap=argparse.ArgumentParser(description="Evaluate BGE baseline with AtFree protocol")
    ap.add_argument("--input_jsonl",default=str(base.DEFAULT_INPUT))
    ap.add_argument("--hf_model",default=base.DEFAULT_HF_MODEL)
    ap.add_argument("--bge_model",default=str(DEFAULT_BGE_MODEL))
    ap.add_argument("--output_dir",default=str(base.DEFAULT_OUTDIR/"bge_baselines"))
    ap.add_argument("--modes",nargs="*",default=list(SUPPORTED_MODES))
    ap.add_argument("--max_samples",type=int,default=0)
    ap.add_argument("--warmup_samples",type=int,default=0,help="Run untimed warm-up samples after model loading and before formal measurement.")
    ap.add_argument("--max_new_tokens",type=int,default=128)
    ap.add_argument("--temperature",type=float,default=0.0)
    ap.add_argument("--full_max_prompt_tokens",type=int,default=32768)
    ap.add_argument("--default_budget_ratio",type=float,default=0.50)
    ap.add_argument("--write_batch_size",type=int,default=20)
    ap.add_argument("--sample_timeout_s",type=float,default=600.0)
    ap.add_argument("--prompt_template",default="auto_longbench",choices=["grounded_qa","short_answer_qa","summary_qa","retrieval_qa","classification_qa","code_completion","chinese_grounded_qa","auto_longbench","longbench_official","legacy"])
    ap.add_argument("--chat_template_mode",default="user_only",choices=["none","user_only"])
    ap.add_argument("--longbench_official",action="store_true")
    ap.add_argument("--longbench_root",default=str(ROOT_DIR / "datasets" / "LongBench"))
    ap.add_argument("--longbench_dataset",default="")
    ap.add_argument("--longbench_max_length",type=int,default=0,help="Official LongBench input prompt max length; accepted for protocol compatibility.")
    ap.add_argument("--attn_implementation",default="flash_attention_2",choices=["flash_attention_2","sdpa","eager","auto"])
    ap.add_argument("--measure_prefill_time",action="store_true")
    ap.add_argument("--precheck_max_prompt_tokens",type=int,default=0)
    ap.add_argument("--bge_batch_size",type=int,default=32)
    ap.add_argument("--bge_max_length",type=int,default=512)
    ap.add_argument("--load_in_4bit",action="store_true",help="Load the generation model with bitsandbytes 4-bit quantization.")
    ap.add_argument("--bnb_4bit_quant_type",default="nf4",choices=["nf4","fp4"])
    ap.add_argument("--bnb_4bit_compute_dtype",default="float16",choices=["float16","bfloat16","float32"])
    ap.add_argument("--bnb_4bit_use_double_quant",action="store_true")
    args=ap.parse_args(); modes=parse_modes(args.modes); rows=base.load_jsonl(args.input_jsonl,limit=args.max_samples)
    lb_eval_module=None
    if args.longbench_official:
        base.load_longbench_official_eval_module(args.longbench_root)
        lb_eval_module=base.LONGBENCH_OFFICIAL_EVAL_MODULE
    gen_tokenizer=AutoTokenizer.from_pretrained(args.hf_model,trust_remote_code=True)
    if gen_tokenizer.pad_token_id is None: gen_tokenizer.pad_token=gen_tokenizer.eos_token
    emb_tokenizer=AutoTokenizer.from_pretrained(args.bge_model,trust_remote_code=True)
    emb_model=AutoModel.from_pretrained(args.bge_model,trust_remote_code=True)
    emb_device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_model.to(emb_device).eval()
    model_kwargs={"trust_remote_code":True}
    if args.load_in_4bit:
        compute_dtype={"float16":torch.float16,"bfloat16":torch.bfloat16,"float32":torch.float32}[args.bnb_4bit_compute_dtype]
        model_kwargs["low_cpu_mem_usage"]=True
        model_kwargs["quantization_config"]=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant,
        )
    else:
        model_kwargs["dtype"]=torch.float16 if torch.cuda.is_available() else torch.float32
        model_kwargs["device_map"]="auto" if torch.cuda.is_available() else None
    if args.attn_implementation!="auto": model_kwargs["attn_implementation"]=args.attn_implementation
    model=AutoModelForCausalLM.from_pretrained(args.hf_model,**model_kwargs); model.eval()
    out_dir=Path(args.output_dir); out_dir.mkdir(parents=True,exist_ok=True)
    if args.warmup_samples>0:
        warmup_rows=rows[:int(args.warmup_samples)]
        warmup_dir=out_dir/"warmup"; warmup_dir.mkdir(parents=True,exist_ok=True)
        print(f"[WARMUP_START] samples={len(warmup_rows)} modes={modes}",flush=True)
        for mode in modes:
            warmup_jsonl=warmup_dir/f"warmup_predictions_{mode}.jsonl"
            if warmup_jsonl.exists(): warmup_jsonl.unlink()
            _=eval_mode(warmup_rows,mode,model,gen_tokenizer,args,warmup_jsonl,emb_tokenizer,emb_model,emb_device,lb_eval_module=lb_eval_module)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        print(f"[WARMUP_DONE] samples={len(warmup_rows)} modes={modes}",flush=True)
    summary={"input_jsonl":args.input_jsonl,"hf_model":args.hf_model,"bge_model":args.bge_model,"modes":modes,"default_budget_ratio":args.default_budget_ratio,"warmup_samples":args.warmup_samples,"prompt_template":args.prompt_template,"chat_template_mode":args.chat_template_mode,"longbench_official":args.longbench_official,"longbench_root":args.longbench_root,"longbench_dataset":args.longbench_dataset,"longbench_max_length":args.longbench_max_length,"bge_batch_size":args.bge_batch_size,"bge_max_length":args.bge_max_length}
    for mode in modes: summary[mode]=eval_mode(rows,mode,model,gen_tokenizer,args,out_dir/f"predictions_{mode}.jsonl",emb_tokenizer,emb_model,emb_device,lb_eval_module=lb_eval_module)
    if "full" in summary:
        full=summary["full"]; full.update({"prompt_compression_ratio":0.0,"ttft_speedup_vs_full":1.0,"prefill_speedup_vs_full":1.0 if full.get("avg_prefill_time_s",0.0)>0 else 0.0,"mem_reduction_vs_full":0.0,"f1_delta_vs_full":0.0,"f1_relative_change_vs_full":0.0})
        if "bge" in summary:
            cur=summary["bge"]
            cur["prompt_compression_ratio"]=1.0-cur["avg_prompt_tokens"]/max(1.0,full["avg_prompt_tokens"])
            cur["ttft_speedup_vs_full"]=full["avg_ttft_s"]/max(1e-12,cur["avg_ttft_s"])
            cur["prefill_speedup_vs_full"]=full["avg_prefill_time_s"]/max(1e-12,cur["avg_prefill_time_s"]) if full.get("avg_prefill_time_s",0.0)>0 else 0.0
            cur["mem_reduction_vs_full"]=1.0-cur["avg_peak_gpu_mem_mb"]/max(1.0,full["avg_peak_gpu_mem_mb"])
            cur["f1_delta_vs_full"]=cur["token_f1"]-full["token_f1"]
            cur["f1_relative_change_vs_full"]=cur["f1_delta_vs_full"]/max(1e-12,full["token_f1"])
    base.write_json(out_dir/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=="__main__": main()
