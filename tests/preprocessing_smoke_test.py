#!/usr/bin/env python3
"""Exercise raw-text conversion, training-only feature statistics, and real Stage1 scoring."""
import json
from pathlib import Path
import tempfile
import sys
import lightgbm as lgb
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data.scripts.convert_longbench_to_atfree import convert_sample
from data.scripts.stage1.extract_features import extract_features_from_grouped_data
from data.scripts.stage1.apply_stage1_scores_to_grouped import apply_stage1_to_row, build_feature_maps

def main():
    train=convert_sample({'input':'What is the name of the fictional river?', 'context':'The fictional Alder River runs near the town. It is a quiet place. Local boats use the river. The region has trees and hills.', 'answers':['Alder River']}, 'hotpotqa',0,55)
    eval_row=convert_sample({'input':'When did the fictional Cedar Observatory open?', 'context':'The fictional Cedar Observatory opened in 1998. Its telescope studies stars. A separate museum opened in 2010. The town holds a fair in spring.', 'answers':['1998']}, 'hotpotqa',1,55)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for label,row in [('train',train),('eval',eval_row)]:
            (d/f'{label}.jsonl').write_text(json.dumps(row)+'\n')
        extract_features_from_grouped_data(str(d/'train.jsonl'), str(d/'train_features.jsonl'), save_stats_json=str(d/'train_stats.json'), strict_span_validation=True)
        extract_features_from_grouped_data(str(d/'eval.jsonl'), str(d/'eval_features.jsonl'), train_stats_json=str(d/'train_stats.json'), strict_span_validation=True)
        model_stem=ROOT/'models/stage1/stage1_ranker_coarse_gain'
        names=json.loads(model_stem.with_suffix('.feature_schema.json').read_text())['feature_names']
        maps=build_feature_maps(d/'eval_features.jsonl')
        model=lgb.Booster(model_file=str(model_stem.with_suffix('.txt')))
        out=apply_stage1_to_row(eval_row,model,names,*maps,0.70,True)
        assert out['stage1_online_applied'] and out['items']
        print(f"PASS: synthetic conversion, train-stat reuse, feature extraction and Stage1 scoring ({len(out['items'])}/{out['stage1_total_count']} chunks).")
if __name__=='__main__': main()
