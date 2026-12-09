#!/usr/bin/env python3
"""
AtFree Table 2 时延重测脚本
按照 AtFree_Table2_Latency_Measurement_Protocol_CN.md 执行多轮测试

Usage:
    python figure/latency_sweep/run_latency_protocol_sweep.py \
        --datasets hotpotqa triviaqa \
        --methods full_prompt bge llmlingua2 longllmlingua snapkv streamingllm atfree \
        --num_passes 3 \
        --output_dir outputs/latency_protocol_sweep
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Optional

# Add project root to path. This file lives in eval/latency_sweep/.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Table 2 latency sweep is restricted to these two datasets.
SUPPORTED_DATASETS = ["hotpotqa", "triviaqa"]

SUPPORTED_METHODS = [
    "full_prompt", "bge", "llmlingua2", "longllmlingua", 
    "snapkv", "streamingllm", "atfree"
]

# Method execution order rotation for different passes
METHOD_ROTATIONS = [
    ["full_prompt", "bge", "llmlingua2", "longllmlingua", "snapkv", "streamingllm", "atfree"],
    ["atfree", "streamingllm", "snapkv", "longllmlingua", "llmlingua2", "bge", "full_prompt"],
    ["bge", "full_prompt", "atfree", "snapkv", "streamingllm", "llmlingua2", "longllmlingua"],
]

NUM_WARMUP_SAMPLES = 5
DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("config_Qwen3_8B.json")
ATFREE_EVAL = ROOT / "eval" / "atfree_eval" / "evaluate_atfree_optimized.py"
BGE_EVAL = ROOT / "eval" / "baseline_eval" / "evaluate_bge.py"
LLMLINGUA_EVAL = ROOT / "eval" / "baseline_eval" / "evaluate_llmlingua.py"
SNAPKV_EVAL = ROOT / "eval" / "baseline_eval" / "evaluate_snapkv_baseline.py"
STREAMINGLLM_EVAL = ROOT / "eval" / "baseline_eval" / "evaluate_streamingllm_baseline.py"


def resolve_root_path(raw: str) -> str:
    path = Path(raw)
    if path.is_absolute():
        return str(path)
    return str(ROOT / path)


def load_config(path: Optional[str]) -> dict:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_budget_ratio(config: dict, method: str, dataset: str) -> float:
    if method == "full_prompt":
        return 1.0
    method_cfg = config.get("methods", {}).get(method, {})
    ds_cfg = method_cfg.get("per_dataset_budget", {}).get(dataset)
    if not ds_cfg:
        raise ValueError(f"No budget found for method={method}, dataset={dataset} in config")
    return float(ds_cfg["budget_ratio"])


def record_environment():
    """记录实验环境信息"""
    try:
        import torch
    except ImportError:
        torch = None
    try:
        import lightgbm
    except ImportError:
        lightgbm = None
    try:
        import transformers
    except ImportError:
        transformers = None

    cuda_available = bool(torch is not None and torch.cuda.is_available())
    env_info = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host": {
            "os": platform.system(),
            "os_version": platform.version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "gpu": {
            "available": cuda_available,
            "device_count": torch.cuda.device_count() if cuda_available else 0,
        },
        "software": {
            "pytorch": torch.__version__ if torch is not None else None,
            "cuda_version": torch.version.cuda if cuda_available else None,
            "cudnn_version": torch.backends.cudnn.version() if cuda_available else None,
            "lightgbm": lightgbm.__version__ if lightgbm is not None else None,
        },
        "environment_variables": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM"),
        }
    }
    
    if transformers:
        env_info["software"]["transformers"] = transformers.__version__
    
    if cuda_available:
        for i in range(torch.cuda.device_count()):
            env_info["gpu"][f"device_{i}_name"] = torch.cuda.get_device_name(i)
    
    return env_info


def save_environment_info(output_dir: Path):
    """保存环境信息到JSON文件"""
    env_info = record_environment()
    env_file = output_dir / "environment.json"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    with open(env_file, "w", encoding="utf-8") as f:
        json.dump(env_info, f, indent=2, ensure_ascii=False)
    print(f"[OK] Environment info saved to: {env_file}")
    return env_info


def read_text_tail(path: Path, max_chars: int = 4000) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-max_chars:]


def run_single_method_evaluation(
    method: str,
    dataset: str, 
    pass_id: int,
    args,
    output_dir: Path
) -> dict:
    """
    运行单个方法在单个数据集上的评估
    
    Returns:
        result_summary: dict with aggregated metrics
    """
    print(f"\n  [{pass_id}] Running {method} on {dataset}...")
    
    method_output_dir = output_dir / f"pass_{pass_id}" / method / dataset
    method_output_dir.mkdir(parents=True, exist_ok=True)
    
    start_time = time.time()
    
    try:
        # 调用对应的评估脚本
        result = invoke_method_evaluator(method, dataset, args, method_output_dir, args.config_data)
        
        elapsed = time.time() - start_time
        result["wall_time_s"] = elapsed
        result["status"] = "success"
        result["pass_id"] = pass_id
        result["method"] = method
        result["dataset"] = dataset
        
    except Exception as e:
        print(f"    ERROR: {e}")
        maybe_log_file = method_output_dir / "subprocess.log"
        log_tail = read_text_tail(maybe_log_file)
        if log_tail:
            print("    Subprocess log tail:")
            for line in log_tail.splitlines()[-40:]:
                print(f"      {line}")
        import traceback
        traceback.print_exc()
        result = {
            "status": "error",
            "error_message": str(e),
            "wall_time_s": time.time() - start_time,
            "pass_id": pass_id,
            "method": method,
            "dataset": dataset,
        }
    
    # 保存单次运行结果
    result_file = method_output_dir / "result.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    return result


def budget_tag(budget: float) -> str:
    return str(float(budget)).replace(".", "p")


def get_input_jsonl(config: dict, dataset: str) -> str:
    ds_cfg = config.get("datasets", {}).get(dataset)
    if not ds_cfg:
        raise ValueError(f"No dataset config for dataset={dataset}")
    return resolve_root_path(ds_cfg["source_path"])


def get_hf_model(config: dict, args) -> str:
    if args.model and args.model != "Qwen3-8B":
        return args.model
    return config.get("target_model", {}).get("hf_model") or config.get("target_model", {}).get("name") or args.model


def is_probably_local_path(raw: str) -> bool:
    if not raw:
        return False
    expanded = raw.startswith(".") or raw.startswith("~") or raw.startswith("/")
    return expanded or Path(raw).is_absolute()


def validate_runtime_inputs(config: dict, args) -> list[str]:
    issues: list[str] = []
    for dataset in args.datasets:
        try:
            input_jsonl = Path(get_input_jsonl(config, dataset))
        except Exception as exc:
            issues.append(str(exc))
            continue
        if not input_jsonl.exists():
            issues.append(f"Missing input_jsonl for {dataset}: {input_jsonl}")

    hf_model = get_hf_model(config, args)
    if is_probably_local_path(hf_model) and not Path(hf_model).exists():
        issues.append(
            f"Missing hf_model path: {hf_model}. Pass --model <local_model_path> if you are not running on the Linux server that owns this path."
        )

    if "bge" in args.methods:
        bge_model = config.get("methods", {}).get("bge", {}).get("bge_model", "")
        if is_probably_local_path(bge_model) and not Path(bge_model).exists():
            issues.append(f"Missing BGE model path: {bge_model}")

    longbench_root = Path(args.longbench_root)
    if is_probably_local_path(args.longbench_root) and not longbench_root.exists():
        issues.append(
            f"Missing longbench_root: {longbench_root}. Pass --longbench_root <path> if official LongBench files are stored elsewhere."
        )

    for method in args.methods:
        if method == "snapkv":
            snapkv_root = Path(args.snapkv_root) if args.snapkv_root else ROOT / "snapkv"
            candidates = [
                snapkv_root / "snapkv" / "monkeypatch" / "snapkv_utils.py",
                snapkv_root / "snapkv_utils.py",
            ]
            if not any(p.exists() for p in candidates):
                issues.append(
                    "SnapKV root is missing snapkv_utils.py. Tried: "
                    + ", ".join(str(p) for p in candidates)
                    + ". Pass --snapkv_root <path_to_snapkv_repo> or remove snapkv from --methods."
                )
        script_path = {
            "full_prompt": ATFREE_EVAL,
            "atfree": ATFREE_EVAL,
            "bge": BGE_EVAL,
            "llmlingua2": LLMLINGUA_EVAL,
            "longllmlingua": LLMLINGUA_EVAL,
            "snapkv": SNAPKV_EVAL,
            "streamingllm": STREAMINGLLM_EVAL,
        }[method]
        if not script_path.exists():
            issues.append(f"Missing evaluator script for {method}: {script_path}")
            continue
        if args.warmup_samples > 0:
            script_text = script_path.read_text(encoding="utf-8", errors="replace")
            if "--warmup_samples" not in script_text:
                issues.append(
                    f"Evaluator script for {method} does not support --warmup_samples yet: {script_path}. "
                    "Sync the updated evaluator file or run with --warmup_samples 0."
                )
    return issues


def enforce_runtime_inputs(config: dict, args) -> None:
    if args.skip_preflight:
        return
    issues = validate_runtime_inputs(config, args)
    if issues:
        detail = "\n  - ".join(issues)
        raise FileNotFoundError(f"Latency sweep preflight failed:\n  - {detail}")


def common_evaluator_args(method: str, dataset: str, args, output_dir: Path, config: dict) -> list[str]:
    common = [
        "--input_jsonl", get_input_jsonl(config, dataset),
        "--hf_model", get_hf_model(config, args),
        "--output_dir", str(output_dir),
        "--max_new_tokens", str(args.max_new_tokens),
        "--max_samples", str(args.max_samples or 0),
        "--warmup_samples", str(args.warmup_samples),
        "--temperature", "0.0",
        "--full_max_prompt_tokens", str(config.get("target_model", {}).get("max_context_length", 32768)),
        "--prompt_template", config.get("target_model", {}).get("prompt_template", "longbench_official"),
        "--chat_template_mode", config.get("target_model", {}).get("chat_template_mode", "user_only"),
        "--longbench_dataset", dataset,
        "--longbench_root", args.longbench_root,
        "--longbench_official",
        "--longbench_max_length", str(config.get("target_model", {}).get("max_context_length", 32768)),
        "--attn_implementation", method_attention_backend(config, method),
    ]
    return common


def method_attention_backend(config: dict, method: str) -> str:
    method_cfg = config.get("methods", {}).get(method, {})
    return method_cfg.get("attention_backend") or config.get("target_model", {}).get("attention_backend", "sdpa")


def build_eval_command(method: str, dataset: str, args, output_dir: Path, config: dict) -> tuple[list[str], str]:
    budget = get_budget_ratio(config, method, dataset)
    python = sys.executable

    if method == "full_prompt":
        return [
            python, str(ATFREE_EVAL),
            *common_evaluator_args(method, dataset, args, output_dir, config),
            "--modes", "full",
            "--final_budget_ratio", "1.0",
            "--compact_summary",
        ], "full"

    if method == "atfree":
        return [
            python, str(ATFREE_EVAL),
            *common_evaluator_args(method, dataset, args, output_dir, config),
            "--modes", "stage1_then_stage2_span",
            "--online_stage1",
            "--stage1_strict_feature_schema",
            "--stage1_features_jsonl", (resolve_root_path(config["datasets"][dataset]["stage1_features_path"]) if config["datasets"][dataset].get("stage1_features_path") else ""),
            "--final_budget_ratio", str(budget),
            "--stage1_keep_ratio", str(config["methods"]["atfree"].get("stage1_keep_ratio", 0.7)),
            "--stage1_model_txt", resolve_root_path(config["methods"]["atfree"].get("stage1_model", "models/stage1/stage1_ranker_coarse_gain.txt")),
            "--stage2_model_txt", resolve_root_path(config["methods"]["atfree"].get("stage2_model", "models/stage2/stage2_local_span_policy_dev.txt")),
            "--compact_summary",
        ], "stage1_then_stage2_span"

    if method == "bge":
        method_cfg = config["methods"]["bge"]
        return [
            python, str(BGE_EVAL),
            *common_evaluator_args(method, dataset, args, output_dir, config),
            "--modes", "bge",
            "--default_budget_ratio", str(budget),
            "--bge_model", method_cfg.get("bge_model", "BAAI/bge-base-en-v1.5"),
            "--bge_batch_size", str(method_cfg.get("bge_batch_size", 32)),
            "--bge_max_length", str(method_cfg.get("bge_max_length", 512)),
        ], "bge"

    if method in {"llmlingua2", "longllmlingua"}:
        method_cfg = config["methods"][method]
        cmd = [
            python, str(LLMLINGUA_EVAL),
            "--input_jsonl", get_input_jsonl(config, dataset),
            "--hf_model", get_hf_model(config, args),
            "--output_dir", str(output_dir),
            "--budget_ratios", str(budget),
            "--max_new_tokens", str(args.max_new_tokens),
            "--max_samples", str(args.max_samples or 0),
            "--warmup_samples", str(args.warmup_samples),
            "--temperature", "0.0",
            "--full_max_prompt_tokens", str(config.get("target_model", {}).get("max_context_length", 32768)),
            "--prompt_template", "longbench_official",
            "--chat_template_mode", config.get("target_model", {}).get("chat_template_mode", "user_only"),
            "--longbench_dataset", dataset,
            "--longbench_root", args.longbench_root,
            "--longbench_official",
            "--longbench_max_length", str(config.get("target_model", {}).get("max_context_length", 32768)),
            "--attn_implementation", method_attention_backend(config, method),
            "--llmlingua_device", method_cfg.get("aux_device", "cuda"),
        ]
        if method == "llmlingua2":
            cmd.extend(["--use_llmlingua2", "--llmlingua_model", method_cfg.get("aux_model", "microsoft/llmlingua-2-xlm-roberta-large-meetingbank")])
        else:
            cmd.extend(["--llmlingua_model", method_cfg.get("aux_model", "models/gpt2-dolly")])
        if args.measure_prefill_time:
            cmd.append("--measure_prefill_time")
        return cmd, f"llmlingua_b{budget_tag(budget)}"

    if method == "snapkv":
        snapkv_root = args.snapkv_root or str(ROOT / "snapkv")
        return [
            python, str(SNAPKV_EVAL),
            *common_evaluator_args(method, dataset, args, output_dir, config),
            "--snapkv_root", snapkv_root,
            "--snapkv_family", args.snapkv_family,
            "--kv_budget_ratio", str(budget),
        ], "snapkv_compressed"

    if method == "streamingllm":
        method_cfg = config["methods"]["streamingllm"]
        # StreamingLLM evaluator doesn't support --full_max_prompt_tokens, build command manually
        return [
            python, str(STREAMINGLLM_EVAL),
            "--input_jsonl", get_input_jsonl(config, dataset),
            "--hf_model", get_hf_model(config, args),
            "--output_dir", str(output_dir),
            "--max_new_tokens", str(args.max_new_tokens),
            "--max_samples", str(args.max_samples or 0),
            "--warmup_samples", str(args.warmup_samples),
            "--temperature", "0.0",
            "--prompt_template", config.get("target_model", {}).get("prompt_template", "longbench_official"),
            "--chat_template_mode", config.get("target_model", {}).get("chat_template_mode", "user_only"),
            "--longbench_dataset", dataset,
            "--longbench_root", args.longbench_root,
            "--longbench_official",
            "--longbench_max_length", str(config.get("target_model", {}).get("max_context_length", 32768)),
            "--attn_implementation", method_attention_backend(config, method),
            "--start_size", str(method_cfg.get("sink_size", 4)),
            "--cache_budget_ratio", str(budget),
        ], "streamingllm"

    raise ValueError(f"Unsupported method={method}")


def extract_method_metrics(summary: dict[str, Any], summary_key: str) -> dict[str, Any]:
    metrics = summary.get(summary_key)
    if not isinstance(metrics, dict):
        raise KeyError(f"summary key {summary_key!r} not found in summary.json")
    proc = float(metrics.get("avg_select_context_s") or 0.0)
    lm = float(metrics.get("avg_ttft_s") or 0.0)
    e2e = float(metrics.get("avg_end_to_end_ttft_s") or (proc + lm))
    return {
        "num_samples": metrics.get("num_samples", 0),
        "num_skipped": metrics.get("num_skipped", 0),
        "avg_proc_s": proc,
        "avg_lm_ttft_s": lm,
        "avg_e2e_ttft_s": e2e,
        "token_f1": metrics.get("token_f1"),
        "longbench_official_score": metrics.get("longbench_official_score"),
        "avg_prompt_tokens": metrics.get("avg_prompt_tokens"),
        "summary_metrics": metrics,
    }


def invoke_method_evaluator(method: str, dataset: str, args, output_dir: Path, config: dict) -> dict[str, Any]:
    command, summary_key = build_eval_command(method, dataset, args, output_dir, config)
    command_file = output_dir / "command.json"
    with open(command_file, "w", encoding="utf-8") as f:
        json.dump(command, f, indent=2, ensure_ascii=False)

    if args.dry_run:
        return {
            "num_samples": 0,
            "num_skipped": 0,
            "avg_proc_s": 0.0,
            "avg_lm_ttft_s": 0.0,
            "avg_e2e_ttft_s": 0.0,
            "token_f1": None,
            "longbench_official_score": None,
            "avg_prompt_tokens": None,
            "summary_metrics": {},
            "budget_ratio": get_budget_ratio(config, method, dataset),
            "backend": method_attention_backend(config, method),
            "target_dtype": config.get("target_model", {}).get("dtype"),
            "warmup_samples": args.warmup_samples,
            "input_jsonl": get_input_jsonl(config, dataset),
            "hf_model": get_hf_model(config, args),
            "e2e_minus_proc_lm_s": 0.0,
            "summary_key": summary_key,
            "summary_path": "",
            "command_path": str(command_file),
            "subprocess_log": "",
            "dry_run": True,
        }

    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_file = output_dir / "subprocess.log"
    log_file.write_text(completed.stdout or "", encoding="utf-8")

    if completed.returncode != 0:
        raise RuntimeError(f"Evaluator failed with exit code {completed.returncode}. See {log_file}")

    summary_path = output_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Expected summary not found: {summary_path}")
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    result = extract_method_metrics(summary, summary_key)
    proc = float(result.get("avg_proc_s") or 0.0)
    lm = float(result.get("avg_lm_ttft_s") or 0.0)
    e2e = float(result.get("avg_e2e_ttft_s") or 0.0)
    result.update({
        "budget_ratio": get_budget_ratio(config, method, dataset),
        "backend": method_attention_backend(config, method),
        "target_dtype": config.get("target_model", {}).get("dtype"),
        "warmup_samples": args.warmup_samples,
        "input_jsonl": get_input_jsonl(config, dataset),
        "hf_model": get_hf_model(config, args),
        "e2e_minus_proc_lm_s": e2e - (proc + lm),
        "summary_key": summary_key,
        "summary_path": str(summary_path),
        "command_path": str(command_file),
        "subprocess_log": str(log_file),
    })
    return result


def run_latency_sweep(args):
    """
    执行完整的多轮测试
    """
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    preflight_issues = validate_runtime_inputs(args.config_data, args)
    preflight_file = output_dir / "preflight.json"
    with open(preflight_file, "w", encoding="utf-8") as f:
        json.dump({"issues": preflight_issues, "dry_run": args.dry_run}, f, indent=2, ensure_ascii=False)
    if preflight_issues and not args.dry_run and not args.skip_preflight:
        detail = "\n  - ".join(preflight_issues)
        raise FileNotFoundError(f"Latency sweep preflight failed:\n  - {detail}")
    if preflight_issues:
        print(f"[WARN] Preflight found {len(preflight_issues)} issue(s). See: {preflight_file}")
    
    print("=" * 70)
    print("AtFree Table 2 Latency Measurement Protocol")
    print("=" * 70)
    env_info = save_environment_info(output_dir)
    
    datasets = args.datasets
    methods = args.methods
    num_passes = args.num_passes
    
    print(f"\nConfiguration:")
    print(f"  Datasets: {', '.join(datasets)}")
    print(f"  Methods: {', '.join(methods)}")
    print(f"  Passes: {num_passes}")
    print(f"  Model: {args.model}")
    print(f"  Warm-up samples: {args.warmup_samples}")
    print(f"  CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>')}")
    print(f"  Output: {output_dir}")
    print(f"  Dry run: {args.dry_run}")
    
    all_results = []
    
    for pass_id in range(1, num_passes + 1):
        print(f"\n{'=' * 70}")
        print(f"Pass {pass_id}/{num_passes}")
        print(f"{'=' * 70}")
        
        # 轮换方法顺序
        if pass_id <= len(METHOD_ROTATIONS):
            rotated = [m for m in METHOD_ROTATIONS[pass_id - 1] if m in methods]
            method_order = rotated + [m for m in methods if m not in rotated]
        else:
            method_order = methods
        
        print(f"Method order: {' -> '.join(method_order)}")
        
        for dataset in datasets:
            print(f"\n[Pass {pass_id}] Dataset: {dataset}")
            
            for method in method_order:
                result = run_single_method_evaluation(
                    method=method,
                    dataset=dataset,
                    pass_id=pass_id,
                    args=args,
                    output_dir=output_dir
                )
                
                all_results.append(result)
                
                if args.cooldown_seconds > 0 and not args.dry_run:
                    print(f"    Cooling down for {args.cooldown_seconds}s...")
                    time.sleep(args.cooldown_seconds)
    
    print(f"\n{'=' * 70}")
    print("Aggregating results...")
    print(f"{'=' * 70}")
    
    aggregate_results(all_results, output_dir, args)
    failed_results = [r for r in all_results if r.get("status") != "success"]
    if failed_results:
        failed_file = output_dir / "failed_results.json"
        with open(failed_file, "w", encoding="utf-8") as f:
            json.dump(failed_results, f, indent=2, ensure_ascii=False)
        print(f"\n[ERROR] {len(failed_results)} method run(s) failed. See: {failed_file}")
        raise SystemExit(1)
    
    print(f"\n[OK] All passes completed!")
    print(f"[OK] Results saved to: {output_dir}")


def aggregate_results(all_results: list, output_dir: Path, args):
    """
    汇总多轮测试结果
    """
    grouped = defaultdict(list)
    for r in all_results:
        key = (r["method"], r["dataset"])
        grouped[key].append(r)
    
    summary_rows = []
    
    for (method, dataset), results in sorted(grouped.items()):
        success_results = [r for r in results if r.get("status") == "success"]
        if not success_results:
            continue
        
        proc_times = [r["avg_proc_s"] for r in success_results]
        lm_times = [r["avg_lm_ttft_s"] for r in success_results]
        e2e_times = [r["avg_e2e_ttft_s"] for r in success_results]
        e2e_diffs = [abs(float(r.get("e2e_minus_proc_lm_s") or 0.0)) for r in success_results]
        
        summary_rows.append({
            "method": method,
            "dataset": dataset,
            "num_passes": len(success_results),
            "budget_ratio": success_results[0].get("budget_ratio"),
            "backend": success_results[0].get("backend"),
            "target_dtype": success_results[0].get("target_dtype"),
            "num_samples": success_results[0].get("num_samples"),
            "num_skipped": success_results[0].get("num_skipped"),
            "warmup_samples": success_results[0].get("warmup_samples"),
            "proc_mean": mean(proc_times) if proc_times else None,
            "proc_std": stdev(proc_times) if len(proc_times) > 1 else 0.0,
            "lm_mean": mean(lm_times) if lm_times else None,
            "lm_std": stdev(lm_times) if len(lm_times) > 1 else 0.0,
            "e2e_mean": mean(e2e_times) if e2e_times else None,
            "e2e_std": stdev(e2e_times) if len(e2e_times) > 1 else 0.0,
            "max_abs_e2e_minus_proc_lm_s": max(e2e_diffs) if e2e_diffs else 0.0,
            "ttft_s": None,
        })
    
    full_e2e_by_dataset = {
        row["dataset"]: row["e2e_mean"]
        for row in summary_rows
        if row["method"] == "full_prompt" and row.get("e2e_mean")
    }
    for row in summary_rows:
        full_e2e = full_e2e_by_dataset.get(row["dataset"])
        e2e_mean = row.get("e2e_mean")
        if full_e2e and e2e_mean:
            row["ttft_s"] = full_e2e / e2e_mean

    summary_csv = output_dir / "latency_summary.csv"
    fieldnames = [
        "dataset", "method", "num_passes", "num_samples", "num_skipped", "warmup_samples",
        "budget_ratio", "backend", "target_dtype",
        "proc_mean", "proc_std",
        "lm_mean", "lm_std", 
        "e2e_mean", "e2e_std", "ttft_s", "max_abs_e2e_minus_proc_lm_s"
    ]
    
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    
    print(f"[OK] Summary saved to: {summary_csv}")
    
    full_json = output_dir / "full_results.json"
    with open(full_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"[OK] Full results saved to: {full_json}")
    
    generate_latex_table(summary_rows, output_dir, args)


def generate_latex_table(summary_rows: list, output_dir: Path, args):
    """
    生成适合论文的 LaTeX 表格
    """
    by_dataset = defaultdict(list)
    for row in summary_rows:
        by_dataset[row["dataset"]].append(row)
    
    latex_lines = []
    latex_lines.append("% Generated by run_latency_protocol_sweep.py")
    latex_lines.append("% Datasets: " + ", ".join(sorted(by_dataset.keys())))
    latex_lines.append("")
    
    for dataset in sorted(by_dataset.keys()):
        rows = by_dataset[dataset]
        latex_lines.append(f"% {dataset.upper()}")
        
        for r in sorted(rows, key=lambda x: x["method"]):
            proc = f"{r['proc_mean']:.2f}" if r['proc_mean'] else "—"
            lm = f"{r['lm_mean']:.2f}" if r['lm_mean'] else "—"
            e2e = f"{r['e2e_mean']:.2f}" if r['e2e_mean'] else "—"
            spd = f"{r['ttft_s']:.2f}x" if r.get('ttft_s') else "—"
            
            latex_lines.append(
                f"{r['method']:<16} & {proc:>5} & {lm:>5} & {e2e:>5} & {spd:>6} \\\\"
            )
        
        latex_lines.append("")
    
    latex_file = output_dir / "latency_table.tex"
    latex_file.write_text("\n".join(latex_lines), encoding="utf-8")
    print(f"[OK] LaTeX table saved to: {latex_file}")


def main():
    parser = argparse.ArgumentParser(
        description="AtFree Table 2 Latency Protocol Sweep",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on HotpotQA and TriviaQA with 5 methods, 3 passes
  python figure/latency_sweep/run_latency_protocol_sweep.py \\
      --datasets hotpotqa triviaqa \\
      --methods full_prompt bge llmlingua2 longllmlingua snapkv streamingllm atfree \\
      --num_passes 3

  # Quick test with limited samples
  python figure/latency_sweep/run_latency_protocol_sweep.py \\
      --datasets hotpotqa \\
      --methods full_prompt atfree \\
      --num_passes 1 \\
      --max_samples 10
        """
    )
    
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["hotpotqa", "triviaqa"],
        choices=SUPPORTED_DATASETS,
        help="Datasets to evaluate"
    )
    
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["full_prompt", "bge", "llmlingua2", "longllmlingua", "snapkv", "streamingllm", "atfree"],
        choices=SUPPORTED_METHODS,
        help="Methods to evaluate"
    )
    
    parser.add_argument(
        "--num_passes",
        type=int,
        default=3,
        help="Number of complete evaluation passes (default: 3)"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen3-8B",
        help="Target LLM model name or path"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/latency_protocol_sweep",
        help="Output directory"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="Latency sweep config path"
    )
    
    parser.add_argument(
        "--cuda_visible_devices",
        type=str,
        default="",
        help="Optional CUDA_VISIBLE_DEVICES value, e.g. '0'. Empty means keep current environment."
    )
    
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum samples per dataset (None = all)"
    )
    
    parser.add_argument(
        "--warmup_samples",
        type=int,
        default=NUM_WARMUP_SAMPLES,
        help="Untimed same-process warm-up samples before formal measurement (default: 5)"
    )
    
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Maximum new tokens for generation, matching baseline_compare main table default (default: 128)"
    )
    
    parser.add_argument(
        "--longbench_root",
        type=str,
        default=str(ROOT / "datasets" / "LongBench"),
        help="Official LongBench root containing eval.py, metrics.py, and config files"
    )
    
    parser.add_argument(
        "--snapkv_family",
        type=str,
        default="qwen3",
        choices=["qwen2", "qwen3", "llama", "mistral", "mixtral"],
        help="SnapKV model family"
    )
    
    parser.add_argument(
        "--snapkv_root",
        type=str,
        default="",
        help="Optional SnapKV repository/root path. Default: <project_root>/snapkv"
    )
    
    parser.add_argument(
        "--measure_prefill_time",
        action="store_true",
        help="Ask evaluators to additionally measure standalone prefill time"
    )
    
    parser.add_argument(
        "--cooldown_seconds",
        type=int,
        default=5,
        help="Cooldown time between methods (seconds)"
    )
    
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Build commands, write preflight/command/result files, and skip evaluator subprocess execution."
    )
    
    parser.add_argument(
        "--skip_preflight",
        action="store_true",
        help="Do not fail before execution when local input/model/LongBench paths are missing."
    )
    
    args = parser.parse_args()
    args.config_data = load_config(args.config)
    if args.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    
    # 设置环境变量 - 按照协议要求
    if "OMP_NUM_THREADS" not in os.environ:
        os.environ["OMP_NUM_THREADS"] = "8"
    if "MKL_NUM_THREADS" not in os.environ:
        os.environ["MKL_NUM_THREADS"] = "8"
    if "OPENBLAS_NUM_THREADS" not in os.environ:
        os.environ["OPENBLAS_NUM_THREADS"] = "8"
    if "NUMEXPR_NUM_THREADS" not in os.environ:
        os.environ["NUMEXPR_NUM_THREADS"] = "8"
    if "TOKENIZERS_PARALLELISM" not in os.environ:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # 运行测试
    run_latency_sweep(args)


if __name__ == "__main__":
    main()
