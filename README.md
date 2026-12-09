# AtFree

**Evidence Selection Before Prefill for Long-Context LLM Inference**

AAAI 2027

AtFree selects evidence before LLM prefill using two lightweight LightGBM rankers for chunk filtering and span scoring, followed by budget-aware evidence composition. Selection runs on CPU without accessing the target LLM's attention states or updating its parameters.

![AtFree architecture](./assets/framework.png)

## Installation

Run the following commands from the repository root using Python 3.10 or later in a compatible environment:

```bash
python -m pip install -r requirements.txt
```

Use a PyTorch build compatible with your CUDA environment. Install `flash-attn`, `bitsandbytes`, and third-party baseline dependencies separately when needed. Historical package versions are listed in `docs/requirements-original-lock.txt`.

For CPU-only checks without a target LLM or dataset:

```bash
python -m pip install -r requirements-core.txt
python tests/smoke\_test.py
python tests/preprocessing\_smoke\_test.py
python tests/training\_smoke\_test.py
```

## Data Preparation

Download [LongBench v1](https://huggingface.co/datasets/THUDM/LongBench) for evaluation and the [official evaluation code](https://github.com/THUDM/LongBench). For ranker training, obtain HotpotQA, 2WikiMultiHopQA, MuSiQue and Qasper from their original distributions.

Raw datasets, intermediate feature files and generated training samples are not included. Follow [Data and Training](docs/DATA_AND_TRAINING.md) to run the scripts in `data/` in order. Reuse training-derived feature statistics for validation and test data. The historical split manifests and feature statistics are not bundled.

## Evaluation

The pretrained rankers and their feature schemas are provided in `models/stage1/` and `models/stage2/`. Stage 1 uses 33 features; Stage 2 is trained with 38 features: 35 deployment-available features and three oracle-derived inputs fixed to zero at inference. Keep the bundled feature order unchanged.

After preparing grouped LongBench data and matching Stage 1 features, run:

```bash
HF\_MODEL=Qwen/Qwen3-8B MAX\_SAMPLES=10 BUDGET\_RATIO=0.5 \\
  bash quick\_test.sh \\
  data/longbench\_atfree/hotpotqa/grouped\_hotpotqa\_budget1.jsonl \\
  data/longbench\_atfree/hotpotqa/features\_hotpotqa.jsonl \\
  hotpotqa datasets/LongBench
```

The last argument points to the local LongBench v1 scorer (`eval.py`, `metrics.py` and `config/`). The example evaluates Full Prompt and AtFree; use `MAX\_SAMPLES=0` for the full split and adjust `BUDGET\_RATIO` for the desired context budget. Results are written to `outputs/`. The example uses SDPA; set `ATTN\_IMPLEMENTATION=flash\_attention\_2` when supported.

For additional options, run:

```bash
python -m eval.atfree\_eval.evaluate\_atfree\_optimized --help
```

Repeated latency measurement is described in [Latency Protocol](figure/latency_sweep/README.md). The CPU checks use synthetic inputs; full GPU benchmark reproduction has not been rerun for this release.

## Training

Training is optional when using the bundled rankers. See [Data and Training](docs/DATA_AND_TRAINING.md) for data conversion, preprocessing, label generation, disjoint splits, feature extraction, Stage 1 scoring, oracle rollout and ranker training. Analysis and ablation scripts are in `figure/`; held-out evaluation utilities are in `eval/proctrol/`.

## Third-Party Baselines

Evaluation adapters are provided in `eval/baseline\_eval/`. Obtain the upstream implementations and checkpoints as needed; third-party source code and model weights are not redistributed here.

|Baseline|Upstream source / model|Adapter|
|-|-|-|
|BGE|[bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5)|`evaluate\_bge.py`|
|LLMLingua-2 / LongLLMLingua|[LLMLingua](https://github.com/microsoft/LLMLingua)|`evaluate\_llmlingua.py`|
|Provence|[BERGEN](https://github.com/naver/bergen), [Provence model](https://huggingface.co/naver/provence-reranker-debertav3-v1)|`evaluate\_provence.py`|
|RECOMP|[RECOMP](https://github.com/carriex/recomp), [extractive model](https://huggingface.co/fangyuan/nq_extractive_compressor)|`evaluate\_recomp.py`|
|SnapKV|[SnapKV](https://github.com/FasterDecoding/SnapKV)|`evaluate\_snapkv\_baseline.py`|
|StreamingLLM|[StreamingLLM](https://github.com/mit-han-lab/streaming-llm)|`evaluate\_streamingllm\_baseline.py`|
|RAM|[RAM](https://github.com/Twilightaaa/RAM)|`evaluate\_ram.py`|

Follow the upstream installation instructions. Use compatible dependency versions and the model checkpoints specified in the paper. By default, external source directories are siblings of `AtFree/`, named `bergen`, `llmlingua`, `snapkv`, `streamingllm` and `RAM`. Override the source paths with `--bergen\_root`, `--snapkv\_root`, `--streamingllm\_root` or `--ram\_root` as appropriate. LLMLingua can also be installed as a Python package. Run the corresponding adapter with `--help` for its options. Historical upstream commit IDs are not included.

## Citation

```bibtex
@inproceedings{li2027atfree,
  title={AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference},
  author={Li, Quan and Cui, Qimei and Lyu, Xinchen and Nan, Guoshun and Tao, Xiaofeng and Zhang, Xinchen},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## License

AtFree code and documentation are released under the [MIT License](LICENSE). Third-party code, models and datasets remain subject to their respective licenses.

