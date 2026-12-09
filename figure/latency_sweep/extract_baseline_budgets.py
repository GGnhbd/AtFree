#!/usr/bin/env python3
"""
从 baseline_compare 目录提取实际使用的 budget 配置
生成用于时延测试的配置文件

Usage:
    python figure/latency_sweep/extract_baseline_budgets.py \
        --baseline_dir outputs/baseline_compare \
        --model Qwen3-8B \
        --output figure/latency_sweep/config_Qwen3_8B.json
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict

TABLE2_DATASETS = {"hotpotqa", "triviaqa"}


def extract_budget_from_path(dirname: str) -> float:
    """从目录名中提取 budget ratio
    
    Examples:
        bge_b0.3 -> 0.3
        llmlingua2_b0.10 -> 0.1
        snapkv_b1.0 -> 1.0
        fb0.3 -> 0.3
    """
    # 直接从目录名提取，不遍历整个路径
    parts = dirname.split('_')
    for part in parts:
        if part.startswith('b') and len(part) > 1:
            try:
                budget_str = part[1:].replace('p', '.')
                return float(budget_str)
            except:
                pass
    
    # 尝试 fb 格式（AtFree）
    if dirname.startswith('fb'):
        try:
            budget_str = dirname[2:].replace('p', '.')
            return float(budget_str)
        except:
            pass
    
    return None


def scan_baselines(baseline_dir: Path, model: str):
    """扫描 baseline 目录,提取每个方法在每个数据集上使用的 budget"""
    
    results = defaultdict(lambda: defaultdict(dict))
    
    # 扫描 baselines_longbench 目录
    baselines_dir = baseline_dir / "baselines_longbench" / model
    if baselines_dir.exists():
        print(f"  扫描目录: {baselines_dir}")
        for dataset_dir in baselines_dir.iterdir():
            if not dataset_dir.is_dir():
                continue
            
            dataset = dataset_dir.name
            if dataset not in TABLE2_DATASETS:
                continue
            
            for method_dir in dataset_dir.iterdir():
                if not method_dir.is_dir():
                    continue
                
                method_full = method_dir.name
                
                # 提取方法名
                if method_full.startswith('bge_'):
                    method = 'bge'
                elif method_full.startswith('llmlingua2_'):
                    method = 'llmlingua2'
                elif method_full.startswith('longllmlingua_'):
                    method = 'longllmlingua'
                elif method_full.startswith('snapkv_'):
                    method = 'snapkv'
                elif method_full.startswith('streamingllm_'):
                    method = 'streamingllm'
                else:
                    continue
                
                budget = extract_budget_from_path(method_full)
                if budget is None:
                    print(f"  Warning: 无法提取budget: {method_full}")
                    continue
                
                summary_file = method_dir / "summary.json"
                if not summary_file.exists():
                    print(f"  Warning: summary不存在: {summary_file}")
                    continue
                
                try:
                    with open(summary_file) as f:
                        summary = json.load(f)
                    
                    # 尝试多种可能的key
                    method_key = None
                    possible_keys = [
                        method,  # 直接匹配: 'bge', 'snapkv'
                        f"{method}_b{budget}",  # 'llmlingua_b0.1'
                        f"{method}_b{str(budget).replace('.', 'p')}",  # 'llmlingua_b0p1'
                    ]
                    
                    for key in summary.keys():
                        if key in possible_keys or method in key or key == method:
                            if isinstance(summary[key], dict) and 'token_f1' in summary[key]:
                                method_key = key
                                break
                    
                    if method_key:
                        metrics = summary[method_key]
                        token_f1 = metrics.get('token_f1')
                        
                        if token_f1 is not None:
                            results[dataset][method] = {
                                'budget_ratio': budget,
                                'token_f1': token_f1,
                                'path': str(method_dir.relative_to(baseline_dir))
                            }
                except Exception as e:
                    print(f"  Warning: Failed to read {summary_file}: {e}")
    
    # 扫描 atfree_longbench 目录
    atfree_dir = baseline_dir / "atfree_longbench" / model
    if atfree_dir.exists():
        for dataset_dir in atfree_dir.iterdir():
            if not dataset_dir.is_dir():
                continue
            
            dataset = dataset_dir.name
            if dataset not in TABLE2_DATASETS:
                continue
            
            for budget_dir in dataset_dir.iterdir():
                if not budget_dir.is_dir() or not budget_dir.name.startswith('fb'):
                    continue
                
                budget = extract_budget_from_path(budget_dir.name)
                if budget is None:
                    continue
                
                summary_file = budget_dir / "summary.json"
                if not summary_file.exists():
                    continue
                
                try:
                    with open(summary_file) as f:
                        summary = json.load(f)
                    
                    if 'stage1_then_stage2_span' in summary:
                        metrics = summary['stage1_then_stage2_span']
                        token_f1 = metrics.get('token_f1')
                        
                        if token_f1 is not None:
                            results[dataset]['atfree'] = {
                                'budget_ratio': budget,
                                'token_f1': token_f1,
                                'path': str(budget_dir.relative_to(baseline_dir))
                            }
                except Exception as e:
                    print(f"  Warning: Failed to read {summary_file}: {e}")
    
    return results


def generate_config(baseline_budgets: dict, model: str, output_file: Path):
    """生成配置文件"""
    
    config = {
        "description": f"AtFree Table 2 时延测试配置 - 基于 {model} baseline 实际结果",
        "protocol_version": "v1.0",
        "source": "Extracted from outputs/baseline_compare",
        
        "target_model": {
            "name": model,
            "dtype": "bfloat16",
            "attention_backend": "sdpa",
            "max_context_length": 32768
        },
        
        "datasets": {},
        "methods": {
            "full_prompt": {
                "enabled": True,
                "description": "无压缩基线",
                "budget_ratio": 1.0
            }
        },
        
        "evaluation": {
            "num_passes": 3,
            "num_warmup_samples": 5,
            "batch_size": 1,
            "cooldown_seconds": 5,
            "max_new_tokens_for_ttft": 1,
            "use_cuda_synchronize": True
        }
    }
    
    # 添加数据集配置
    for dataset in sorted(baseline_budgets.keys()):
        config["datasets"][dataset] = {
            "enabled": True,
            "max_samples": None,
            "source_path": f"data/longbench_atfree/{dataset}"
        }
    
    # 添加方法配置
    all_methods = set()
    for dataset, methods in baseline_budgets.items():
        all_methods.update(methods.keys())
    
    for method in sorted(all_methods):
        if method == 'atfree':
            config["methods"]["atfree"] = {
                "enabled": True,
                "description": "AtFree 两阶段方法",
                "per_dataset_budget": {}
            }
            
            for dataset, methods_dict in baseline_budgets.items():
                if 'atfree' in methods_dict:
                    config["methods"]["atfree"]["per_dataset_budget"][dataset] = {
                        "budget_ratio": methods_dict['atfree']['budget_ratio'],
                        "token_f1": methods_dict['atfree']['token_f1'],
                        "source_path": methods_dict['atfree']['path']
                    }
        
        elif method == 'bge':
            config["methods"]["bge"] = {
                "enabled": True,
                "description": "BGE 检索式方法",
                "per_dataset_budget": {}
            }
            
            for dataset, methods_dict in baseline_budgets.items():
                if 'bge' in methods_dict:
                    config["methods"]["bge"]["per_dataset_budget"][dataset] = {
                        "budget_ratio": methods_dict['bge']['budget_ratio'],
                        "token_f1": methods_dict['bge']['token_f1'],
                        "source_path": methods_dict['bge']['path']
                    }
        
        elif method in ['llmlingua2', 'longllmlingua', 'snapkv', 'streamingllm']:
            config["methods"][method] = {
                "enabled": True,
                "description": method,
                "per_dataset_budget": {}
            }
            
            for dataset, methods_dict in baseline_budgets.items():
                if method in methods_dict:
                    config["methods"][method]["per_dataset_budget"][dataset] = {
                        "budget_ratio": methods_dict[method]['budget_ratio'],
                        "token_f1": methods_dict[method]['token_f1'],
                        "source_path": methods_dict[method]['path']
                    }
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print(f"\n[OK] 配置文件已生成: {output_file}")
    return config


def print_summary(baseline_budgets: dict):
    """打印提取的 budget 摘要"""
    print("\n" + "=" * 70)
    print("提取的 Budget 配置摘要")
    print("=" * 70)
    
    for dataset in sorted(baseline_budgets.keys()):
        print(f"\n{dataset}:")
        methods = baseline_budgets[dataset]
        
        for method in sorted(methods.keys()):
            budget = methods[method]['budget_ratio']
            f1 = methods[method]['token_f1']
            print(f"  {method:<15} budget={budget:.2f}  F1={f1:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="从 baseline_compare 提取实际 budget 配置"
    )
    
    parser.add_argument(
        "--baseline_dir",
        type=str,
        default="outputs/baseline_compare",
        help="Baseline 结果目录"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen3-8B",
        choices=["Qwen3-8B", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3"],
        help="目标模型"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="figure/latency_sweep/config_Qwen3_8B.json",
        help="输出配置文件路径"
    )
    
    args = parser.parse_args()
    
    baseline_dir = Path(args.baseline_dir)
    output_file = Path(args.output)
    
    print(f"扫描 baseline 目录: {baseline_dir}")
    print(f"目标模型: {args.model}")
    
    baseline_budgets = scan_baselines(baseline_dir, args.model)
    
    if not baseline_budgets:
        print("\n[ERROR] 未找到任何 baseline 结果")
        return
    
    print_summary(baseline_budgets)
    config = generate_config(baseline_budgets, args.model, output_file)
    
    print("\n" + "=" * 70)
    print(f"配置已提取完成!")
    print(f"  数据集数量: {len(baseline_budgets)}")
    print(f"  方法数量: {len(config['methods'])}")
    print(f"  输出文件: {output_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
