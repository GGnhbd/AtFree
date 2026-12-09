#!/usr/bin/env python3
"""
检查时延测试环境是否满足协议要求

Usage:
    python figure/latency_sweep/check_latency_protocol_env.py
    python figure/latency_sweep/check_latency_protocol_env.py --config figure/latency_sweep/config_Qwen3_8B.json
"""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

def check_python_version():
    """检查 Python 版本"""
    version = sys.version_info
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("  ⚠️  建议使用 Python 3.8 或更高版本")
        return False
    return True

def check_pytorch():
    """检查 PyTorch 安装"""
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available: {torch.version.cuda}")
            print(f"  ✓ cuDNN version: {torch.backends.cudnn.version()}")
            print(f"  ✓ GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                name = torch.cuda.get_device_name(i)
                mem = torch.cuda.get_device_properties(i).total_memory / 1e9
                print(f"    - GPU {i}: {name} ({mem:.1f} GB)")
            return True
        else:
            print("  ⚠️  CUDA not available")
            return False
    except ImportError:
        print("✗ PyTorch not installed")
        return False

def check_transformers():
    """检查 Transformers 库"""
    try:
        import transformers
        print(f"✓ Transformers {transformers.__version__}")
        return True
    except ImportError:
        print("✗ Transformers not installed")
        return False

def check_lightgbm():
    """检查 LightGBM"""
    try:
        import lightgbm
        print(f"✓ LightGBM {lightgbm.__version__}")
        return True
    except ImportError:
        print("✗ LightGBM not installed (required for AtFree)")
        return False

def check_environment_variables():
    """检查环境变量设置"""
    print("\n环境变量:")
    
    required_vars = {
        "OMP_NUM_THREADS": "8",
        "MKL_NUM_THREADS": "8",
        "OPENBLAS_NUM_THREADS": "8",
        "NUMEXPR_NUM_THREADS": "8",
        "TOKENIZERS_PARALLELISM": "false",
    }
    
    all_ok = True
    for var, recommended in required_vars.items():
        current = os.environ.get(var)
        if current is None:
            print(f"  ⚠️  {var} not set (建议: {recommended})")
            all_ok = False
        elif current != recommended:
            print(f"  ℹ️  {var}={current} (建议: {recommended})")
        else:
            print(f"  ✓ {var}={current}")
    
    return all_ok

def check_cpu_info():
    """检查 CPU 信息"""
    print("\nCPU 信息:")
    print(f"  处理器: {platform.processor()}")
    print(f"  物理/逻辑核心: {os.cpu_count()}")
    
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                lines = f.readlines()
                model = [l for l in lines if "model name" in l]
                if model:
                    print(f"  型号: {model[0].split(':')[1].strip()}")
    except:
        pass
    
    return True

def check_disk_space(output_dir: str = "outputs"):
    """检查磁盘空间"""
    print("\n磁盘空间:")
    
    try:
        import shutil
        stat = shutil.disk_usage(output_dir if Path(output_dir).exists() else ".")
        free_gb = stat.free / (1024**3)
        total_gb = stat.total / (1024**3)
        print(f"  可用空间: {free_gb:.1f} GB / {total_gb:.1f} GB")
        
        if free_gb < 10:
            print("  ⚠️  可用空间不足 10GB，建议清理磁盘")
            return False
        else:
            print("  ✓ 磁盘空间充足")
            return True
    except:
        print("  无法检查磁盘空间")
        return True

def check_model_files(config: dict):
    """检查模型文件是否存在"""
    print("\n模型文件:")
    
    all_ok = True
    
    # 检查 target model
    target_model = config.get("target_model", {}).get("name")
    if target_model:
        print(f"  Target LLM: {target_model}")
        if Path(target_model).exists():
            print(f"    ✓ 本地路径存在")
        else:
            print(f"    ℹ️  将从 HuggingFace 下载")
    
    # 检查方法特定模型
    methods = config.get("methods", {})
    
    if methods.get("bge", {}).get("enabled"):
        bge_path = methods["bge"].get("model_path")
        if bge_path and Path(bge_path).exists():
            print(f"  ✓ BGE model: {bge_path}")
        else:
            print(f"  ⚠️  BGE model not found: {bge_path}")
            all_ok = False
    
    if methods.get("atfree", {}).get("enabled"):
        stage1_model = methods["atfree"].get("stage1_model")
        stage2_model = methods["atfree"].get("stage2_model")
        
        if stage1_model and Path(stage1_model).exists():
            print(f"  ✓ AtFree Stage1: {stage1_model}")
        else:
            print(f"  ⚠️  AtFree Stage1 not found: {stage1_model}")
            all_ok = False
        
        if stage2_model and Path(stage2_model).exists():
            print(f"  ✓ AtFree Stage2: {stage2_model}")
        else:
            print(f"  ⚠️  AtFree Stage2 not found: {stage2_model}")
            all_ok = False
    
    return all_ok

def check_dataset_files(config: dict):
    """检查数据集文件"""
    print("\n数据集文件:")
    
    all_ok = True
    datasets = config.get("datasets", {})
    
    for ds_name, ds_config in datasets.items():
        if not ds_config.get("enabled"):
            continue
        
        source_path = ds_config.get("source_path")
        if source_path and Path(source_path).exists():
            # 计算文件数
            jsonl_files = list(Path(source_path).glob("*.jsonl"))
            print(f"  ✓ {ds_name}: {source_path} ({len(jsonl_files)} files)")
        else:
            print(f"  ⚠️  {ds_name} not found: {source_path}")
            all_ok = False
    
    return all_ok

def print_protocol_checklist():
    """打印协议检查清单"""
    print("\n" + "=" * 70)
    print("协议要点检查清单:")
    print("=" * 70)
    
    checklist = [
        ("batch_size = 1", "在配置中设置"),
        ("3 次完整 pass", "在配置中设置"),
        ("5 个 warm-up 样本", "在配置中设置"),
        ("方法顺序轮换", "脚本自动处理"),
        ("记录环境信息", "脚本自动记录"),
        ("GPU 计时前后同步", "需在评估代码中实现"),
        ("Proc 包含所有在线处理", "需在评估代码中实现"),
        ("LM TTFT 仅测首 token", "需在评估代码中实现"),
        ("E2E = Proc + LM", "脚本自动验证"),
        ("报告 mean ± std", "脚本自动计算"),
        ("TTFT-S 使用均值之比", "脚本自动计算"),
    ]
    
    for item, status in checklist:
        print(f"  [ ] {item:<30} → {status}")

def generate_env_setup_script():
    """生成环境设置脚本"""
    bash_script = """#!/bin/bash
# 设置时延测试环境变量
# Usage: source scripts/setup_latency_env.sh

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

echo "✓ 环境变量已设置"
echo "  OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "  MKL_NUM_THREADS=$MKL_NUM_THREADS"
echo "  OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS"
echo "  NUMEXPR_NUM_THREADS=$NUMEXPR_NUM_THREADS"
echo "  TOKENIZERS_PARALLELISM=$TOKENIZERS_PARALLELISM"
"""
    
    output_path = Path("scripts/setup_latency_env.sh")
    output_path.write_text(bash_script)
    os.chmod(output_path, 0o755)
    print(f"\n✓ 已生成环境设置脚本: {output_path}")
    print(f"  使用方法: source {output_path}")

def main():
    parser = argparse.ArgumentParser(
        description="检查时延测试环境"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="figure/latency_sweep/config_Qwen3_8B.json",
        help="配置文件路径"
    )
    parser.add_argument(
        "--generate-setup-script",
        action="store_true",
        help="生成环境设置脚本"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("AtFree Table 2 时延测试环境检查")
    print("=" * 70)
    
    # 基础检查
    print("\n基础环境:")
    checks = []
    checks.append(check_python_version())
    checks.append(check_pytorch())
    checks.append(check_transformers())
    checks.append(check_lightgbm())
    
    check_cpu_info()
    checks.append(check_environment_variables())
    checks.append(check_disk_space())
    
    # 配置文件检查
    if Path(args.config).exists():
        print(f"\n配置文件: {args.config}")
        with open(args.config) as f:
            config = json.load(f)
        
        checks.append(check_model_files(config))
        checks.append(check_dataset_files(config))
    else:
        print(f"\n⚠️  配置文件不存在: {args.config}")
        config = {}
    
    # 打印协议检查清单
    print_protocol_checklist()
    
    # 生成设置脚本
    if args.generate_setup_script:
        generate_env_setup_script()
    
    # 总结
    print("\n" + "=" * 70)
    if all(checks):
        print("✓ 环境检查通过！可以开始测试")
    else:
        print("⚠️  存在问题，请检查上述警告项")
    print("=" * 70)

if __name__ == "__main__":
    main()
