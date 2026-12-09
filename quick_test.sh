#!/usr/bin/env bash
# Quick end-to-end test with user-provided grouped input and matching Stage1 features.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: bash quick_test.sh GROUPED_JSONL STAGE1_FEATURES_JSONL DATASET [LONGBENCH_ROOT]" >&2
    echo "For a no-LLM, no-data CPU test: python tests/smoke_test.py" >&2
    exit 2
fi
INPUT="$1"; FEATURES="$2"; DATASET="$3"; LB_ROOT="${4:-}"
HF_MODEL="${HF_MODEL:-Qwen/Qwen3-8B}"
ATTN="${ATTN_IMPLEMENTATION:-sdpa}"
OUT="${OUTPUT_DIR:-outputs/quick_test_${DATASET}_$(date +%Y%m%d_%H%M%S)}"
[[ -f "$INPUT" ]] || { echo "Missing grouped input: $INPUT" >&2; exit 2; }
[[ -f "$FEATURES" ]] || { echo "Missing Stage1 features: $FEATURES" >&2; exit 2; }
mkdir -p "$OUT"
extra=()
if [[ -n "$LB_ROOT" ]]; then
    [[ -f "$LB_ROOT/eval.py" && -f "$LB_ROOT/metrics.py" ]] || { echo "Invalid LongBench scorer root" >&2; exit 2; }
    extra+=(--longbench_official --longbench_root "$LB_ROOT" --prompt_template longbench_official)
else
    extra+=(--prompt_template auto_longbench)
    echo "No official LongBench scorer supplied; this is a functional smoke test, not a benchmark."
fi
"${PYTHON:-python}" -m eval.atfree_eval.evaluate_atfree_optimized \
    --input_jsonl "$INPUT" --stage1_features_jsonl "$FEATURES" \
    --hf_model "$HF_MODEL" --output_dir "$OUT" \
    --online_stage1 --stage1_strict_feature_schema \
    --stage1_model_txt models/stage1/stage1_ranker_coarse_gain.txt \
    --stage1_feature_schema models/stage1/stage1_ranker_coarse_gain.feature_schema.json \
    --stage2_model_txt models/stage2/stage2_local_span_policy_dev.txt \
    --stage2_feature_schema models/stage2/stage2_local_span_policy_dev.feature_schema.json \
    --stage2_policy_config data/stage2/stage2_candidates.config.json \
    --stage2_fallback_action use_selected --stage1_keep_ratio 0.70 \
    --final_budget_ratio "${BUDGET_RATIO:-0.5}" --modes full stage1_then_stage2_span \
    --longbench_dataset "$DATASET" --chat_template_mode user_only \
    --attn_implementation "$ATTN" --full_max_prompt_tokens 32768 \
    --sample_timeout_s 300 --max_samples "${MAX_SAMPLES:-10}" \
    "${extra[@]}" 2>&1 | tee "$OUT/test.log"
[[ -f "$OUT/summary.json" ]] || { echo "Missing summary.json" >&2; exit 1; }
echo "Summary: $OUT/summary.json"
