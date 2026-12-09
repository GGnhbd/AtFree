# Repeated latency measurement

The supplied `config_Qwen3_8B.json` retains the original per-dataset budget records for HotpotQA and TriviaQA, with local model paths made portable. It is a starting point for reconstructing the repeated-latency protocol, not an independently verified record of all final paper experiments.

1. Install a compatible GPU environment and all required external baseline dependencies.
2. Set each dataset's `source_path` and `stage1_features_path` in the JSON. If `stage1_features_path` is null, the grouped rows must contain all Stage 1 features. Stage 1 inputs are validated strictly.
3. Set the actual model/checkpoint, attention backend, and LongBench v1 scorer directory. Use fresh output folders and avoid mixing runs.

From the repository root:

```bash
python figure/latency_sweep/check_latency_protocol_env.py \
  --config figure/latency_sweep/config_Qwen3_8B.json
python figure/latency_sweep/run_latency_protocol_sweep.py \
  --datasets hotpotqa triviaqa \
  --methods full_prompt atfree \
  --num_passes 3 \
  --longbench_root datasets/LongBench \
  --output_dir outputs/table2_latency
```

Extend `--methods` to BGE, LLMLingua-2, LongLLMLingua, SnapKV and StreamingLLM only after installing the matching dependencies and checkpoints. `run_latency_protocol_sweep.py --help` lists all options. The runner uses explicit per-dataset budgets, fixed sample order, warm-up runs, rotated method orders and repeated measurements. It checks evaluator files and input data before launching. Review every run's status and the skip rate before computing speedups.

The included environment configuration, warm-up counts, and historical outputs have not been validated against the final manuscript or rerun on GPU in this release-candidate preparation.
