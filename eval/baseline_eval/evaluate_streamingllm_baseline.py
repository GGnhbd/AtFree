#!/usr/bin/env python3
from __future__ import annotations
import argparse,importlib,json,sys,time,traceback
from pathlib import Path
from statistics import median
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
ROOT=Path(__file__).resolve().parents[2]
WORKSPACE=ROOT.parent
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from eval.atfree_eval import evaluate_atfree_optimized as base  # noqa:E402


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


def pct(xs,q):
    if not xs: return 0.0
    xs=sorted(float(x) for x in xs); p=max(0,min(1,q))*(len(xs)-1); i=int(p); j=min(i+1,len(xs)-1); f=p-i
    return xs[i]*(1-f)+xs[j]*f

def add_repo(path):
    root=Path(path).expanduser().resolve()
    if root.exists() and str(root) not in sys.path:
        sys.path.insert(0,str(root))
    return root

def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()

def dev(model):
    return torch.device(getattr(model,'device',next(model.parameters()).device))

def choose(logits,temp):
    z=logits[:,-1,:]
    if temp<=0: return torch.argmax(z,dim=-1,keepdim=True)
    return torch.multinomial(torch.softmax(z/temp,dim=-1),1)

def context(row):
    txt=base.normalize_text(row.get('cleaned_prompt_text','')).strip(); marker='\n\nContext:\n'
    return txt.split(marker,1)[1] if marker in txt else (base.normalize_text(row.get('context','')).strip() or txt)

def load_streamingllm_modules(repo_root: Path):
    if not repo_root.exists():
        raise FileNotFoundError(f'StreamingLLM repo not found: {repo_root}')
    try:
        enable_mod = importlib.import_module('streaming_llm.enable_streaming_llm')
        kv_mod = importlib.import_module('streaming_llm.kv_cache')
    except Exception as e:
        raise RuntimeError(f'Failed to import official StreamingLLM modules from {repo_root}: {repr(e)}') from e
    return enable_mod, kv_mod


SUPPORTED_STREAMING_MODELS = {'llama', 'mistral', 'mpt', 'gpt_neox', 'falcon', 'qwen3'}


class HFStartRecentKVCache:
    def __init__(self, start_size=4, recent_size=512, k_seq_dim=2, v_seq_dim=2, rotary_emb=None):
        self.start_size = int(start_size)
        self.recent_size = int(recent_size)
        self.cache_size = self.start_size + self.recent_size
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.rotary_emb = rotary_emb

    def _trim_tensor_for_space(self, x, seq_dim, num_coming):
        seq_len = int(x.size(seq_dim))
        if seq_len + num_coming <= self.cache_size:
            return x
        keep_recent = max(1, self.recent_size - int(num_coming))
        if seq_len <= self.start_size + keep_recent:
            return x
        return torch.cat(
            [
                x.narrow(seq_dim, 0, self.start_size),
                x.narrow(seq_dim, seq_len - keep_recent, keep_recent),
            ],
            dim=seq_dim,
        )

    def _trim_legacy(self, past_key_values, num_coming):
        trimmed = []
        for k, v in past_key_values:
            trimmed.append([
                self._trim_tensor_for_space(k, self.k_seq_dim, num_coming),
                self._trim_tensor_for_space(v, self.v_seq_dim, num_coming),
            ])
        return trimmed

    def _maybe_sync_seen_tokens(self, past_key_values):
        try:
            seq_len = int(past_key_values.get_seq_length())
        except Exception:
            return past_key_values
        for attr in ('_seen_tokens', 'seen_tokens'):
            if hasattr(past_key_values, attr):
                try:
                    setattr(past_key_values, attr, seq_len)
                except Exception:
                    pass
        return past_key_values

    def evict_for_space(self, past_key_values, num_coming):
        if past_key_values is None:
            return None
        num_coming = max(0, int(num_coming))
        if isinstance(past_key_values, (list, tuple)):
            return self._trim_legacy(past_key_values, num_coming)
        if hasattr(past_key_values, 'key_cache') and hasattr(past_key_values, 'value_cache'):
            for i, key in enumerate(past_key_values.key_cache):
                if key is None or key.numel() == 0:
                    continue
                past_key_values.key_cache[i] = self._trim_tensor_for_space(key, self.k_seq_dim, num_coming)
                past_key_values.value_cache[i] = self._trim_tensor_for_space(past_key_values.value_cache[i], self.v_seq_dim, num_coming)
            return self._maybe_sync_seen_tokens(past_key_values)
        if hasattr(past_key_values, 'layers'):
            for layer in past_key_values.layers:
                key = getattr(layer, 'keys', None)
                value = getattr(layer, 'values', None)
                if key is None or value is None or key.numel() == 0:
                    continue
                layer.keys = self._trim_tensor_for_space(key, self.k_seq_dim, num_coming)
                layer.values = self._trim_tensor_for_space(value, self.v_seq_dim, num_coming)
                if hasattr(layer, 'cumulative_length'):
                    try:
                        layer.cumulative_length = layer.keys.size(self.k_seq_dim)
                    except Exception:
                        pass
                # Pos-shift: trim pos_ids in lockstep and re-encode keys
                if self.rotary_emb is not None and hasattr(layer, '_streaming_pos_ids') and layer._streaming_pos_ids is not None:
                    layer._streaming_pos_ids = self._trim_tensor_for_space(
                        layer._streaming_pos_ids, 1, num_coming
                    )
                    try:
                        from streaming_llm.pos_shift.modify_llama import reapply_pos_shift
                        reapply_pos_shift(layer, self.rotary_emb)
                    except Exception:
                        pass
            return self._maybe_sync_seen_tokens(past_key_values)
        return past_key_values


def build_streaming_kv_cache(model, start_size: int, recent_size: int, enable_mod):
    model_type = str(getattr(model.config, 'model_type', '') or '').lower()
    if model_type not in SUPPORTED_STREAMING_MODELS:
        raise ValueError(
            'Official StreamingLLM repository does not support this model_type: '
            f'{model_type!r}. Supported model types are: {sorted(SUPPORTED_STREAMING_MODELS)}.'
        )
    # For llama (and any other model that uses the new transformers API with
    # past_key_values=... kwargs), the official StreamingLLM monkey-patch
    # replaces attention forward with a function that only accepts the old
    # past_key_value (singular) parameter, causing TypeError at runtime.
    # Use our HFStartRecentKVCache instead, which operates directly on the
    # DynamicCache tensors without touching the attention forward signature.
    if 'llama' in model_type:
        from streaming_llm.pos_shift.modify_llama import enable_llama_pos_shift_attention
        enable_llama_pos_shift_attention(model)
        # Extract rotary_emb for key re-encoding after eviction
        rotary_emb = None
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
        for _, mod in model.named_modules():
            if isinstance(mod, LlamaRotaryEmbedding):
                rotary_emb = mod
                break
        return HFStartRecentKVCache(start_size=start_size, recent_size=recent_size, rotary_emb=rotary_emb)
    if 'mistral' in model_type:
        from streaming_llm.pos_shift.modify_mistral import enable_mistral_pos_shift_attention
        enable_mistral_pos_shift_attention(model)
        return HFStartRecentKVCache(start_size=start_size, recent_size=recent_size)
    if 'qwen3' in model_type:
        return enable_mod.enable_streaming_llm(model, start_size=start_size, recent_size=recent_size)
    return enable_mod.enable_streaming_llm(model, start_size=start_size, recent_size=recent_size)


@torch.inference_mode()
def gen(model,tok,prompt,max_new,temp,kv_cache,window,timeout_s):
    ids=tok(prompt,return_tensors='pt',truncation=False).input_ids.to(dev(model))
    prompt_tokens=int(ids.shape[1]); eos=tok.eos_token_id
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    sync(); t0=time.perf_counter(); generated=[]; err=''; timeout=False; prefill=0.0
    try:
        past=None
        if kv_cache is not None:
            past=kv_cache.evict_for_space(past,prompt_tokens+max(0,int(max_new)))
        out=model(input_ids=ids,use_cache=True,past_key_values=past)
        sync(); prefill=time.perf_counter()-t0
        past=out.past_key_values
        if kv_cache is not None:
            past=kv_cache.evict_for_space(past,1)
        nxt=choose(out.logits,temp); generated.append(int(nxt.item())); ttft=time.perf_counter()-t0
        for _ in range(max(0,int(max_new)-1)):
            if eos is not None and int(nxt.item())==int(eos): break
            if timeout_s>0 and time.perf_counter()-t0>timeout_s:
                timeout=True; break
            if kv_cache is not None:
                past=kv_cache.evict_for_space(past,1)
            out=model(input_ids=nxt,past_key_values=past,use_cache=True)
            past=out.past_key_values; nxt=choose(out.logits,temp); generated.append(int(nxt.item())); sync()
        sync(); latency=time.perf_counter()-t0
    except Exception as e:
        ttft=time.perf_counter()-t0; latency=ttft; err=repr(e); err_tb=traceback.format_exc()
    else:
        err_tb=''
    mem=torch.cuda.max_memory_allocated()/(1024*1024) if torch.cuda.is_available() else 0.0
    text=tok.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=True)
    return text,latency,ttft,prefill,prompt_tokens,len(generated),mem,timeout,err,err_tb,window

def load_model(args):
    model_hint = str(args.hf_model).lower()
    tok=AutoTokenizer.from_pretrained(args.hf_model,trust_remote_code=True,use_fast=('mistral' in model_hint))
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    print(f"[DEBUG] args.load_in_4bit={args.load_in_4bit}, type={type(args.load_in_4bit)}", flush=True)
    kw={'trust_remote_code':True}
    if args.load_in_4bit:
        print(f"[INFO] Loading model in 4-bit mode with {args.bnb_4bit_quant_type}", flush=True)
        compute_dtype={'float16':torch.float16,'bfloat16':torch.bfloat16,'float32':torch.float32}[args.bnb_4bit_compute_dtype]
        kw['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type=args.bnb_4bit_quant_type,bnb_4bit_compute_dtype=compute_dtype,bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant)
        kw['device_map']='auto'
        kw['low_cpu_mem_usage']=True
    else:
        print(f"[INFO] Loading model in fp16 mode", flush=True)
        kw['torch_dtype']=torch.float16 if torch.cuda.is_available() else torch.float32
        if torch.cuda.is_available(): kw['device_map']='auto'
    if args.attn_implementation!='auto': kw['attn_implementation']=args.attn_implementation
    if args.load_in_4bit:
        model=AutoModelForCausalLM.from_pretrained(args.hf_model,**kw).eval()
    else:
        try:
            model=AutoModelForCausalLM.from_pretrained(args.hf_model,**kw).eval()
        except Exception:
            if kw.get('attn_implementation') == 'flash_attention_2':
                kw['attn_implementation'] = 'sdpa'
                model=AutoModelForCausalLM.from_pretrained(args.hf_model,**kw).eval()
            else:
                raise
    args.resolved_attn_implementation = kw.get('attn_implementation', 'auto')
    return model,tok

def evaluate(rows,model,tok,args,out_jsonl,log_file,enable_mod):
    if args.overwrite and out_jsonl.exists(): out_jsonl.unlink()
    latest={}; done=set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r=json.loads(line); cid=str(r.get('conversation_id','')); latest[cid]=r; done.add(cid)
    total=min(len(rows),args.max_samples) if args.max_samples>0 else len(rows); pending=[]
    model_type=str(getattr(model.config,'model_type','') or '').lower()
    base.log_event(f'[START] StreamingLLM samples={total} skip={len(done)} model_type={model_type}',log_file)
    for i,row in enumerate(rows):
        if args.max_samples>0 and i>=args.max_samples: break
        cid=str(row.get('conversation_id',''))
        if cid in done and not args.rerun_skipped: continue
        try:
            ds=base.normalize_longbench_dataset_name(args.longbench_dataset) if args.longbench_dataset else ''
            max_new=int(args.max_new_tokens)
            if args.longbench_official:
                ds=base.require_longbench_dataset_name(row,args.longbench_dataset); max_new=base.longbench_official_max_new_tokens_for(ds)
            prompt=base.build_final_prompt(row,context(row),'full',args.prompt_template,ds)
            prompt=base.maybe_apply_chat_template(prompt,tok,args.chat_template_mode)
            if args.longbench_official and args.longbench_max_length>0:
                prompt,_,_,_=base.truncate_prompt_middle_official(prompt,tok,args.longbench_max_length)
            src=base.estimate_source_prompt_tokens(row,tok); start=int(args.start_size); recent=int(args.recent_size)
            if args.cache_budget_ratio>0:
                cap=max(args.cache_capacity_floor,int(round(src*args.cache_budget_ratio)))
                if args.cache_capacity_ceiling>0: cap=min(cap,args.cache_capacity_ceiling)
                recent=max(1,cap-start)
            window=max(1,start+recent)
            kv_cache=build_streaming_kv_cache(model,start,recent,enable_mod)
            pred,lat,ttft,prefill,ptoks,gtoks,mem,timeout,err,err_tb,window=gen(model,tok,prompt,max_new,args.temperature,kv_cache,window,args.sample_timeout_s)
            pred=pred if args.longbench_official else base.clean_generated_answer(pred)
            refs=base.recover_target_texts(row); skipped=bool(timeout or err)
            rec={'mode':'streamingllm','baseline':'streamingllm','conversation_id':cid,'longbench_dataset':ds,'source_prompt_tokens_est':src,'raw_context_tokens':src,'target_context_tokens':window,'final_budget_ratio':float(args.cache_budget_ratio) if args.cache_budget_ratio>0 else 0.0,'streamingllm_start_size':start,'streamingllm_recent_size':recent,'streamingllm_cache_size':window,'streamingllm_impl':'official_repo','streamingllm_model_type':model_type,'prompt_tokens':ptoks,'prompt_tokens_est':base.token_count(prompt,tok),'generated_tokens':gtoks,'context_tokens':src,'select_context_s':0.0,'latency_s':lat,'ttft_s':ttft,'prefill_time_s':prefill,'end_to_end_latency_s':lat,'end_to_end_ttft_s':ttft,'peak_gpu_mem_mb':mem,'generation_timeout_hit':timeout,'generation_error':err,'generation_traceback':err_tb,'skipped':skipped,'prediction':pred,'reference_answers':refs,'answers':refs,'target_text':refs[0] if refs else ''}
            if skipped:
                rec.update({'skip_reason':'generation_timeout' if timeout else 'generation_error','exact_match':None,'token_f1':None,'rouge_l_f1':None})
                base.log_event(
                    f"[FAIL] StreamingLLM {i+1}/{total} id={cid} cache={window} ttft={ttft:.3f} "
                    f"prompt_tokens={ptoks} generated_tokens={gtoks} err={err!r}",
                    log_file,
                )
            else:
                em,f1,rouge,bref=base.best_reference_scores(pred,refs); rec.update({'exact_match':em,'token_f1':f1,'rouge_l_f1':rouge,'best_reference_text':bref})
                base.log_event(f"[DONE] StreamingLLM {i+1}/{total} id={cid} cache={window} ttft={ttft:.3f} f1={rec.get('token_f1')}",log_file)
        except Exception as e:
            rec={'mode':'streamingllm','baseline':'streamingllm','conversation_id':cid,'skipped':True,'skip_reason':'exception','exception':repr(e)}
            base.log_event(f'[SKIP] StreamingLLM {i+1}/{total} id={cid} err={repr(e)}',log_file)
        latest[cid]=rec; pending.append(rec)
        if len(pending)>=max(1,args.write_batch_size): base.append_jsonl(out_jsonl,pending); pending.clear()
    if pending: base.append_jsonl(out_jsonl,pending)
    final=list(latest.values()); comp=[r for r in final if not r.get('skipped',False)]
    lens=[float(r.get('prompt_tokens',0)) for r in comp if isinstance(r.get('prompt_tokens'),(int,float))]
    summary={'num_records':len(final),'num_samples':len(comp),'num_skipped':sum(1 for r in final if r.get('skipped',False)),'skip_rate':sum(1 for r in final if r.get('skipped',False))/max(1,len(final)),'avg_source_prompt_tokens_est':base.mean_numeric(final,'source_prompt_tokens_est'),'avg_raw_context_tokens':base.mean_numeric(final,'raw_context_tokens'),'avg_target_context_tokens':base.mean_numeric(final,'target_context_tokens'),'avg_prompt_tokens':base.mean_numeric(final,'prompt_tokens'),'median_prompt_tokens':median(lens) if lens else 0.0,'p90_prompt_tokens':pct(lens,0.9),'p95_prompt_tokens':pct(lens,0.95),'max_prompt_tokens':max(lens) if lens else 0.0,'avg_streamingllm_cache_size':base.mean_numeric(final,'streamingllm_cache_size'),'avg_latency_s':base.mean_numeric(final,'latency_s'),'avg_ttft_s':base.mean_numeric(final,'ttft_s'),'avg_end_to_end_latency_s':base.mean_numeric(final,'end_to_end_latency_s'),'avg_end_to_end_ttft_s':base.mean_numeric(final,'end_to_end_ttft_s'),'avg_prefill_time_s':base.mean_numeric(final,'prefill_time_s'),'avg_peak_gpu_mem_mb':base.mean_numeric(final,'peak_gpu_mem_mb'),'avg_cache_compression_ratio':base.mean_numeric(final,'streamingllm_cache_size')/max(1.0,base.mean_numeric(final,'source_prompt_tokens_est')),'exact_match':base.mean_numeric(final,'exact_match'),'token_f1':base.mean_numeric(final,'token_f1'),'rouge_l_f1':base.mean_numeric(final,'rouge_l_f1')}
    summary.update(base.compute_prediction_homogeneity(final))
    return summary

def main():
    ap=argparse.ArgumentParser(description='Evaluate StreamingLLM baseline with AtFree protocol')
    ap.add_argument('--input_jsonl',default=str(base.DEFAULT_INPUT)); ap.add_argument('--hf_model',required=True); ap.add_argument('--output_dir',required=True); ap.add_argument('--streamingllm_root',default=str(WORKSPACE/'streamingllm'))
    ap.add_argument('--start_size',type=int,default=4); ap.add_argument('--recent_size',type=int,default=2044); ap.add_argument('--cache_budget_ratio',type=float,default=0.0); ap.add_argument('--cache_capacity_floor',type=int,default=32); ap.add_argument('--cache_capacity_ceiling',type=int,default=0)
    ap.add_argument('--max_samples',type=int,default=0); ap.add_argument('--warmup_samples',type=int,default=0,help='Run untimed warm-up samples after model loading and before formal measurement.'); ap.add_argument('--max_new_tokens',type=int,default=128); ap.add_argument('--temperature',type=float,default=0.0); ap.add_argument('--prompt_template',default='auto_longbench',choices=['grounded_qa','short_answer_qa','summary_qa','retrieval_qa','classification_qa','code_completion','chinese_grounded_qa','auto_longbench','longbench_official','legacy']); ap.add_argument('--chat_template_mode',default='user_only',choices=['none','user_only'])
    ap.add_argument('--longbench_official',action='store_true'); ap.add_argument('--longbench_root',default=str(ROOT/'datasets'/'LongBench')); ap.add_argument('--longbench_dataset',default=''); ap.add_argument('--longbench_max_length',type=int,default=0); ap.add_argument('--attn_implementation',default='flash_attention_2',choices=['flash_attention_2','sdpa','eager','auto'])
    ap.add_argument('--write_batch_size',type=int,default=20); ap.add_argument('--sample_timeout_s',type=float,default=600.0); ap.add_argument('--overwrite',action='store_true'); ap.add_argument('--rerun_skipped',action='store_true'); ap.add_argument('--log_file',default='')
    ap.add_argument('--load_in_4bit',action='store_true',help='Load the model with bitsandbytes 4-bit quantization.'); ap.add_argument('--bnb_4bit_quant_type',default='nf4',choices=['nf4','fp4']); ap.add_argument('--bnb_4bit_compute_dtype',default='float16',choices=['float16','bfloat16','float32']); ap.add_argument('--bnb_4bit_use_double_quant',action='store_true')
    args=ap.parse_args(); root=add_repo(args.streamingllm_root)
    enable_mod, _kv_mod = load_streamingllm_modules(root)
    if args.longbench_official: base.load_longbench_official_eval_module(args.longbench_root)
    rows=base.load_jsonl(args.input_jsonl,limit=args.max_samples); out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True); log=Path(args.log_file) if args.log_file else out/'eval_progress.log'
    model,tok=load_model(args)
    if args.warmup_samples>0:
        warmup_rows=rows[:int(args.warmup_samples)]
        warmup_dir=out/'warmup'; warmup_dir.mkdir(parents=True,exist_ok=True)
        warmup_jsonl=warmup_dir/'warmup_predictions_streamingllm.jsonl'
        if warmup_jsonl.exists(): warmup_jsonl.unlink()
        base.log_event(f'[WARMUP_START] StreamingLLM samples={len(warmup_rows)}',log)
        _=evaluate(warmup_rows,model,tok,args,warmup_jsonl,log,enable_mod)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        base.log_event(f'[WARMUP_DONE] StreamingLLM samples={len(warmup_rows)}',log)
    model_type=str(getattr(model.config,'model_type','') or '').lower()
    summary={'baseline':'streamingllm','input_jsonl':args.input_jsonl,'hf_model':args.hf_model,'streamingllm_root':str(root),'streamingllm_impl':'official_repo','streamingllm_model_type':model_type,'streamingllm_supported_model_types':sorted(SUPPORTED_STREAMING_MODELS),'start_size':args.start_size,'recent_size':args.recent_size,'cache_budget_ratio':args.cache_budget_ratio,'cache_capacity_floor':args.cache_capacity_floor,'cache_capacity_ceiling':args.cache_capacity_ceiling,'prompt_template':args.prompt_template,'chat_template_mode':args.chat_template_mode,'longbench_official':args.longbench_official,'longbench_dataset':args.longbench_dataset,'attn_implementation':args.attn_implementation,'resolved_attn_implementation':getattr(args,'resolved_attn_implementation',args.attn_implementation)}
    summary['streamingllm']=evaluate(rows,model,tok,args,out/'predictions_streamingllm.jsonl',log,enable_mod)
    base.write_json(out/'summary.json',summary); print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
