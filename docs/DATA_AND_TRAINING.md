# Data preparation and training

The commands below show how to prepare data and train the rankers from scratch. They are examples rather than the original experimental command log. Raw data, historical split manifests and training feature statistics are not distributed.

## Obtain source data

Acquire the appropriate versions of HotpotQA, 2WikiMultiHopQA, MuSiQue, and Qasper from their original distributors under their own terms. The supplied converter additionally supports QMSum; do not assume QMSum was part of the released ranker's training. Place source files under `datasets/` using the relative layout expected by `data/scripts/stage1/convert_datasets_to_atfree.py`:

- `hotpotqa/hotpot_qa-train-*.arrow` and `hotpot_qa-validation.arrow`
- `2WikiMulti/data_ids/train.json` and `dev.json`
- `MuSiQue/mu_si_que-train.arrow` and `mu_si_que-validation.arrow`
- `qasper/train.jsonl`, `validation.jsonl`, and `test.jsonl`
- Optional QMSum: `QMSum_official/data/ALL/jsonl/`

**Split caution:** The original converter aliases `val` and `test` to the same source split for HotpotQA, 2Wiki, and MuSiQue. Do not treat those duplicate source splits as disjoint. Use the actual disjoint split manifest from the experiment, or reconstruct disjoint conversation/document-aware partitions and audit overlaps before training. Keep the LongBench evaluation sets separate. The package does not contain the historical split manifest or the actual corpus-level leakage audit.

## Annotated training data preparation

The following example reconstructs disjoint splits from the annotated source training sets. Use the original sampling quotas, split map and tokenizer instead if available. Run the commands from the repository root.

```bash
for DATASET in hotpotqa 2wikimultihopqa musique qasper; do
  python data/scripts/stage1/convert_datasets_to_atfree.py \
    --dataset "$DATASET" --split train --output_dir data/converted
done
python data/scripts/stage1/merge_and_sample.py \
  --input_dir data/converted --output_dir data/merged
python data/scripts/stage1/atfree_data_preprocess.py \
  --input_jsonl data/merged/merged_train.jsonl \
  --output_dir data/prepared \
  --tokenizer_name_or_path Qwen/Qwen3-8B
python data/scripts/stage1/regenerate_binary_labels.py \
  --input_jsonl data/prepared/grouped_data.jsonl \
  --output_dir data/labeled
python data/scripts/stage1/split_atfree_dataset_by_conversation.py \
  --input_jsonl data/labeled/grouped_binary.jsonl \
  --output_dir data/splits --split_group_field source_doc_id \
  --write_split_map_jsonl data/splits/split_map.jsonl
```

Use `--quotas_json` to specify sampling quotas. Review the split summaries and audit document and context overlap before training. This example does not reconstruct the exact historical sample counts or split assignments.

## Stage 1

Use the final aligned grouped train, validation, and test JSONL. Build feature statistics from training data only:

```bash
python data/scripts/stage1/extract_features.py \
  --input_jsonl data/splits/train.jsonl \
  --output_path data/features/train.jsonl \
  --save_stats_json data/features/train_stats.json
python data/scripts/stage1/extract_features.py \
  --input_jsonl data/splits/val.jsonl \
  --output_path data/features/val.jsonl \
  --train_stats_json data/features/train_stats.json
python data/scripts/stage1/extract_features.py \
  --input_jsonl data/splits/test.jsonl \
  --output_path data/features/test.jsonl \
  --train_stats_json data/features/train_stats.json
```

Do not compute IDF/entity statistics from validation or test inputs for a deployment-faithful benchmark. The original `train_stats.json` was not included; reconstruct it from the identical training corpus for exact feature values, or clearly label the new statistics as reconstructed.

Train a new Stage 1 checkpoint without overwriting the supplied model:

```bash
mkdir -p models/retrained/stage1
python data/train/train_atfree_stage1_ranker.py \
  --train_features data/features/train.jsonl \
  --val_features data/features/val.jsonl \
  --test_features data/features/test.jsonl \
  --feature_schema_in models/stage1/stage1_ranker_coarse_gain.feature_schema.json \
  --model_out models/retrained/stage1/stage1_ranker_coarse_gain.txt \
  --learning_rate 0.05 --num_leaves 255 --max_depth 10 \
  --num_boost_round 3000 --early_stopping_rounds 200
```

Use matching labels JSONL via `--train_labels`, `--val_labels`, and `--test_labels` if supervision is not embedded in the feature rows. Preserve feature order and do not tune on the test split. The checkpoint's recorded hyperparameters can be inspected in `docs/checkpoint_manifest.json`.

## Stage 2

Apply the Stage 1 checkpoint and keep the same 0.70 fraction for all training partitions in this example:

```bash
mkdir -p data/stage1
for SPLIT in train val test; do
  python data/scripts/stage1/apply_stage1_scores_to_grouped.py \
    --input_grouped_jsonl "data/splits/${SPLIT}.jsonl" \
    --features_jsonl "data/features/${SPLIT}.jsonl" \
    --stage1_model_txt models/stage1/stage1_ranker_coarse_gain.txt \
    --stage1_feature_schema models/stage1/stage1_ranker_coarse_gain.feature_schema.json \
    --keep_ratio 0.70 --strict_feature_schema \
    --output_jsonl "data/stage1/grouped_${SPLIT}.jsonl"
done
python data/scripts/stage2/build_stage2_candidates.py \
  --train_jsonl data/stage1/grouped_train.jsonl \
  --val_jsonl data/stage1/grouped_val.jsonl \
  --test_jsonl data/stage1/grouped_test.jsonl \
  --policy_config_json data/stage2/stage2_candidates.config.json \
  --output_dir data/stage2/reconstructed
```

The candidate builder uses the optimized policy module and retains all 38 training features. The three oracle-derived inputs are fixed to zero during online inference. Use the supplied policy configuration and matching feature order.

Train Stage 2 using the generated training and validation data:

```bash
mkdir -p models/retrained/stage2
python data/train/train_stage2_local_span_policy.py \
  --train_jsonl data/stage2/reconstructed/stage2_candidates_train.jsonl \
  --val_jsonl data/stage2/reconstructed/stage2_candidates_val.jsonl \
  --feature_schema_json data/stage2/reconstructed/stage2_candidates.feature_schema.json \
  --output_prefix models/retrained/stage2/stage2_local_span_policy_dev \
  --objective rank_xendcg --label_mode oracle_margin \
  --lr 0.03 --num_leaves 63 --max_depth 8 \
  --num_boost_round 2200 --early_stopping_rounds 180
```

These hyperparameters follow the bundled checkpoint metadata; early stopping uses the trainer default. The commands produce a new checkpoint without overwriting the bundled model.

## LongBench evaluation input

Download [LongBench v1](https://huggingface.co/datasets/THUDM/LongBench) and the [official evaluation code](https://github.com/THUDM/LongBench). Place the scorer and configuration files in `datasets/LongBench/` and the extracted raw JSONL files in `datasets/LongBench/data/`. The included converter offers a simple character-length chunking path. For paper reproduction, use the original semantic preprocessing and group construction where applicable. For a functional example:

```bash
mkdir -p data/longbench_atfree/hotpotqa
python data/scripts/convert_longbench_to_atfree.py \
  --longbench_dir datasets/LongBench/data --subset hotpotqa \
  --output data/longbench_atfree/hotpotqa/grouped_hotpotqa_budget1.jsonl
python data/scripts/stage1/extract_features.py \
  --input_jsonl data/longbench_atfree/hotpotqa/grouped_hotpotqa_budget1.jsonl \
  --output_path data/longbench_atfree/hotpotqa/features_hotpotqa.jsonl \
  --train_stats_json data/features/train_stats.json
```

Then use `quick_test.sh` as described in the [README](../README.md). Repeat with the exact tokenizer, model revision, grouped corpus, fixed budgets and backend settings used in the paper to validate reported results. Do not use synthetic smoke-test performance as a benchmark.
