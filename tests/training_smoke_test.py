#!/usr/bin/env python3
"""Run the original Stage2 training entry point on toy grouped data (temporary files)."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import lightgbm as lgb
ROOT=Path(__file__).resolve().parents[1]
SCHEMA=ROOT/'data/stage2/stage2_candidates.feature_schema.json'

def main():
    names=json.loads(SCHEMA.read_text())['feature_names']
    assert len(names)==38
    rng=random.Random(42)
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        for split,groups in [('train',24),('val',8)]:
            rows=[]
            for i in range(groups):
                for j in range(3):
                    row={name:rng.random() for name in names}
                    row.update(conversation_id=f'{split}-{i}',step_index=0,candidate_index=j,span_id=f'{split}-{i}-{j}',candidate_type='single',dataset='synthetic',target_keep=int(j==0),target_marginal_gain=(0.5 if j==0 else -float(j)),must_count=int(j==0),candidate_count=0,safe_drop_count=int(j!=0),span_cross_doc_pair=0,span_doc_coverage=1)
                    rows.append(row)
            (d/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        out=d/'toy'
        subprocess.run([sys.executable,str(ROOT/'data/train/train_stage2_local_span_policy.py'),'--train_jsonl',str(d/'train.jsonl'),'--val_jsonl',str(d/'val.jsonl'),'--feature_schema_json',str(SCHEMA),'--output_prefix',str(out),'--num_boost_round','5','--early_stopping_rounds','2','--num_leaves','7','--max_depth','3','--min_data_in_leaf','1','--num_threads','1'], check=True, cwd=str(ROOT), stdout=subprocess.DEVNULL, env={**os.environ,'OMP_NUM_THREADS':'1'})
        model=lgb.Booster(model_file=str(out.with_suffix('.txt')))
        saved=json.loads(out.with_suffix('.feature_schema.json').read_text())['feature_names']
        metrics=json.loads(out.with_suffix('.metrics.json').read_text())
        assert model.num_feature()==len(saved)==metrics['num_features']==38
        assert saved==names
        print('PASS: original Stage2 training CLI retains all 38 features on synthetic grouped data; temporary model discarded.')
if __name__=='__main__':main()
