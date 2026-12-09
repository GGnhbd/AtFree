#!/usr/bin/env python3
"""CPU-only synthetic smoke test using the released checkpoints and original selector.

This is not a LongBench experiment or a quality benchmark.
"""
from __future__ import annotations
import copy
import json
import math
from pathlib import Path
import sys
import lightgbm as lgb
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.scripts.stage1.apply_stage1_scores_to_grouped import apply_stage1_to_row
from data.scripts.stage2.build_stage2_candidates import FEATURE_NAMES
from selection.span_policy_core_atfree_optimized import (
    SpanPolicyConfig, prepare_row_items, select_spans_online, span_pool, static_features,
    build_oracle_training_rows,
)
from selection.span_policy_ablation import select_spans_online_ablation

ORACLE = ("must_count", "candidate_count", "safe_drop_count")


def load_ranker(stem, expected):
    schema = json.loads(stem.with_suffix('.feature_schema.json').read_text())['feature_names']
    metrics = json.loads(stem.with_suffix('.metrics.json').read_text())
    model = lgb.Booster(model_file=str(stem.with_suffix('.txt')))
    assert len(schema) == len(set(schema)) == model.num_feature() == expected
    assert model.feature_name() in (schema, [f'Column_{i}' for i in range(expected)])
    metric_schema = metrics.get('feature_names', metrics.get('feature_schema', {}).get('feature_names'))
    if metric_schema is not None:
        assert schema == metric_schema
    prediction = model.predict(np.zeros((1, expected), dtype=np.float32), num_threads=1)
    assert prediction.shape == (1,) and np.isfinite(prediction).all()
    print(f'Loaded {stem.name}: {expected} features, {model.num_trees()} trees')
    return model, schema


class AuditPredictor:
    """Record all actual Stage 2 inputs in this smoke test."""
    def __init__(self, model, names):
        self.model = model
        self.oracle_indices = [names.index(n) for n in ORACLE]
        self.best_iteration = model.best_iteration
        self.matrices = []

    def predict(self, matrix, **kwargs):
        matrix = np.asarray(matrix)
        assert matrix.ndim == 2 and matrix.shape[1] == 38, matrix.shape
        assert np.all(matrix[:, self.oracle_indices] == 0.0), 'Nonzero online Oracle input'
        assert np.isfinite(matrix).all()
        self.matrices.append(matrix.copy())
        result = self.model.predict(matrix, num_threads=1, **kwargs)
        assert np.isfinite(result).all()
        return result


def synthetic_row(names):
    texts = [
        'The fictional Cedar Observatory is in Aurora Valley.',
        'Cedar Observatory opened in 1998 and operates a telescope.',
        'Aurora Valley is a fictional region in the north.',
        'The annual lantern fair has a different venue.',
        'The fictional Harbor Museum was founded in 2010.',
        'The observatory telescope is used to study distant stars.',
        'A local bakery sells bread every morning.',
        'The fictional observatory director studies astronomy.',
    ]
    items = []
    for i, text in enumerate(texts):
        item = {name: 0.0 for name in names}
        item.update(chunk_id=i, order_idx=i, conversation_id='synthetic-smoke',
                    source_doc_id=f'doc-{i // 2}', selection_text=text, text=text,
                    token_cost=len(text.split()), num_words=len(text.split()),
                    relative_chunk_position=i / len(texts),
                    log_chunk_length=math.log1p(len(text.split())),
                    feat_query_overlap=float('Observatory' in text),
                    idf_query_term_overlap=float('Observatory' in text),
                    must_recall=int(i < 2), safe_drop=int(i >= 2), candidate_recall=1,
                    stage1_protected=int(i < 2))
        items.append(item)
    return {'conversation_id': 'synthetic-smoke', 'dataset_name': 'longbench_hotpotqa',
            'question': 'When did Cedar Observatory open?', 'items': items,
            'answers': ['1998'], 'target_text': '1998'}


def selected_ids(spans):
    return [tuple(it['chunk_id'] for it in span['items']) for span in spans]


def main():
    s1, names1 = load_ranker(ROOT / 'models/stage1/stage1_ranker_coarse_gain', 33)
    s2, names2 = load_ranker(ROOT / 'models/stage2/stage2_local_span_policy_dev', 38)
    candidate_schema = json.loads((ROOT / 'data/stage2/stage2_candidates.feature_schema.json').read_text())['feature_names']
    assert names2 == FEATURE_NAMES == candidate_schema
    assert [names2.index(n) for n in ORACLE] == [20, 21, 22]
    print('Stage 2 training schema, checkpoint schema and candidate builder agree (38 inputs).')
    raw = synthetic_row(names1)
    # Stage 1 real inference with synthetic input features (no LLM or corpus needed).
    row = apply_stage1_to_row(raw, s1, names1, {}, {}, 0.70, True)
    assert len(row['items']) == math.ceil(0.70 * len(raw['items']))
    print(f'Stage 1 selected {len(row["items"])} / {len(raw["items"])} synthetic chunks.')
    cfg = SpanPolicyConfig.from_json(ROOT / 'data/stage2/stage2_candidates.config.json')
    cfg.budget_ratio = 0.70
    orig_items = prepare_row_items(row, allow_oracle_signals=False)
    assert all(it[k] == 0 for it in orig_items for k in ('must_recall','candidate_recall','safe_drop','stage1_protected'))
    total = sum(it['token_cost'] for it in orig_items)
    spans = span_pool(orig_items, cfg, 'hotpotqa')
    assert spans
    for span in spans:
        sf = static_features(span, total)
        assert all(sf[n] == 0 for n in ORACLE)
    # Check label perturbation invariance of real selector predictions and selected spans.
    changed = copy.deepcopy(row)
    for it in changed['items']:
        for key in ('must_recall','candidate_recall','safe_drop','stage1_protected'):
            it[key] = 9 - it[key]
    for label, fn, mode in (
        ('full selector', select_spans_online, ''),
        ('ranker-only ablation', select_spans_online_ablation, 'ranker_only'),
        ('Stage1 + Stage2 ablation', select_spans_online_ablation, 'stage1_then_stage2'),
    ):
        conf = copy.deepcopy(cfg); conf.ablation_mode = mode
        a,b = AuditPredictor(s2,names2),AuditPredictor(s2,names2)
        sel_a,_ = fn(prepare_row_items(row, allow_oracle_signals=False), names2, a, conf, row=row)
        sel_b,_ = fn(prepare_row_items(changed, allow_oracle_signals=False), names2, b, conf, row=changed)
        assert a.matrices and len(a.matrices) == len(b.matrices)
        assert all(np.array_equal(x,y) for x,y in zip(a.matrices,b.matrices))
        assert selected_ids(sel_a) == selected_ids(sel_b)
        print(f'{label}: {sum(len(x) for x in a.matrices)} scored candidates, all three Oracle columns zero; label perturbation unchanged.')
    # Oracle pathway is deliberately separate and must retain nonzero gold-derived signals.
    offline = prepare_row_items(raw, allow_oracle_signals=True)
    offline_spans = span_pool(offline, cfg, 'hotpotqa')
    assert any(static_features(sp, sum(it['token_cost'] for it in offline))['must_count'] > 0 for sp in offline_spans)
    assert any(static_features(sp, sum(it['token_cost'] for it in offline))['safe_drop_count'] > 0 for sp in offline_spans)
    print('Offline Oracle path retains supervision fields as intended.')
    print('PASS: synthetic CPU smoke test (not a task-quality or latency benchmark).')

if __name__ == '__main__':
    main()
