# pyright: reportMissingImports=false
from __future__ import annotations
import argparse, json, math, pickle
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Sequence, Tuple
JsonObj = Dict[str, Any]

def load_jsonl(path: str | Path) -> List[JsonObj]:
    rows=[]
    with Path(path).open("r",encoding="utf-8") as f:
        for i,line in enumerate(f,1):
            s=line.strip()
            if s:
                try: rows.append(json.loads(s))
                except Exception as e: raise ValueError(f"bad json {path}:{i}: {e}") from e
    return rows

def write_json(path: str | Path, obj: JsonObj) -> None:
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")


def write_jsonl(path: str | Path, rows: Sequence[JsonObj]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def sfloat(x: Any, d: float=0.0) -> float:
    try:
        y=float(x); return d if math.isnan(y) or math.isinf(y) else y
    except Exception: return d

def sint(x: Any, d: int=0) -> int:
    try: return int(x)
    except Exception: return d

sf = sfloat
si = sint

def dataset_name_of(row: JsonObj) -> str:
    for key in ("dataset", "category", "source"):
        val = str(row.get(key, "") or "").strip().lower()
        if val:
            return val
    cid = str(row.get("conversation_id", "") or "")
    parts = cid.split("_")
    if len(parts) >= 2:
        prefix = parts[0].strip().lower()
        if prefix:
            return prefix
    return "unknown"


def feature_names(path: str | Path) -> List[str]:
    obj=json.loads(Path(path).read_text(encoding="utf-8"))
    names=[str(x) for x in obj.get("feature_names",[])]
    if not names: raise ValueError(f"empty feature_names in {path}")
    return names


def maybe_load_jsonl(path: str | Path) -> List[JsonObj]:
    path_str = str(path or "").strip()
    if not path_str:
        return []
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"jsonl not found: {p}")
    return load_jsonl(p)


def load_feature_schema_obj(path: str | Path) -> JsonObj:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ensure_init_model_schema_compatible(init_model: str | Path, feature_schema_path: str | Path, feature_names_list: Sequence[str]) -> None:
    init_path = Path(str(init_model or "").strip())
    if not str(init_path):
        return
    init_schema_path = init_path.with_suffix(".feature_schema.json")
    if not init_schema_path.exists():
        raise FileNotFoundError(
            f"Warm-start schema file not found next to init_model: {init_schema_path}"
        )
    init_schema = load_feature_schema_obj(init_schema_path)
    init_names = [str(x) for x in init_schema.get("feature_names", [])]
    if list(init_names) != list(feature_names_list):
        raise ValueError(
            f"Warm-start schema mismatch between current schema={feature_schema_path} and init_model schema={init_schema_path}. "
            f"current_num_features={len(feature_names_list)} init_num_features={len(init_names)}"
        )

def filter_teacher_features(names: List[str], allow: bool) -> Tuple[List[str], List[str]]:
    dropped=[n for n in names if n.startswith("teacher_")]
    return (names, []) if allow else ([n for n in names if not n.startswith("teacher_")], dropped)


def drop_requested_features(names: List[str], drop_csv: str) -> Tuple[List[str], List[str], List[str]]:
    requested = [x.strip() for x in str(drop_csv or "").split(",") if x.strip()]
    if not requested:
        return names, [], []
    requested_set = set(requested)
    kept = [n for n in names if n not in requested_set]
    dropped = [n for n in names if n in requested_set]
    missing = [n for n in requested if n not in set(names)]
    if not kept:
        raise ValueError("All features were dropped; at least one feature must remain.")
    return kept, dropped, missing

def sort_rows(rows: List[JsonObj]) -> List[JsonObj]:
    return sorted(rows, key=lambda r: (
        str(r.get("conversation_id", "")),
        sint(r.get("step_index", 0), 0),
        sint(r.get("candidate_index", r.get("span_start", 0)), 0),
        str(r.get("span_id", "")),
    ))

def teacher_confident(row: JsonObj, args: argparse.Namespace) -> bool:
    if not args.use_teacher_labels:
        return False
    conf = sfloat(row.get("teacher_confidence", 0.0), 0.0)
    margin = sfloat(row.get("teacher_margin_score", 0.0), 0.0)
    return conf >= args.min_teacher_confidence and margin >= args.min_teacher_margin_score

def compute_label_gain(args: argparse.Namespace) -> List[int]:
    if args.label_gain.strip():
        vals = [int(x) for x in args.label_gain.split(",") if x.strip()]
        if len(vals) <= args.max_relevance:
            raise ValueError(f"--label_gain must have at least {args.max_relevance + 1} values")
        return vals[: args.max_relevance + 1]
    vals = [0, 1]
    while len(vals) <= args.max_relevance:
        vals.append(vals[-1] * 2 + 1)
    return vals[: args.max_relevance + 1]


def infer_dataset_step_weights(rows: Sequence[JsonObj], mode: str) -> Dict[str, float]:
    if mode == "off":
        return {}
    counts: Counter[str] = Counter()
    seen_steps: set[Tuple[str, int]] = set()
    for row in rows:
        key = (str(row.get("conversation_id", "")), si(row.get("step_index", 0), 0))
        if key in seen_steps:
            continue
        seen_steps.add(key)
        counts[dataset_name_of(row)] += 1
    if not counts:
        return {}
    if mode == "equal":
        return {k: 1.0 for k in counts}
    if mode == "inverse":
        raw = {k: 1.0 / max(1.0, float(v)) for k, v in counts.items()}
    else:
        raw = {k: 1.0 / math.sqrt(max(1.0, float(v))) for k, v in counts.items()}
    avg = sum(raw.values()) / max(1, len(raw))
    return {k: v / max(1e-12, avg) for k, v in raw.items()}


def quantize_negative_gain(gain: float, args: argparse.Namespace) -> int:
    neg = max(0.0, -float(gain))
    if neg <= args.hard_negative_margin:
        return int(args.hard_negative_relevance)
    if neg <= args.medium_negative_margin:
        return int(args.medium_negative_relevance)
    if neg <= args.weak_negative_margin:
        return int(args.weak_negative_relevance)
    return 0


def gain_to_relevance(g: float, keep: int, teacher_top1: int, teacher_rank: int, args: argparse.Namespace, teacher_ok: bool = False, teacher_top2: int = 0) -> int:
    if args.label_mode == "oracle_only":
        return min(int(args.positive_relevance) if keep > 0 else 0, int(args.max_relevance))

    if keep > 0:
        rel = int(args.positive_relevance)
        if teacher_ok and teacher_top1 > 0 and args.label_mode == "teacher_regularized":
            rel = max(rel, int(args.teacher_supported_positive_relevance))
        return min(rel, int(args.max_relevance))

    base_rel = quantize_negative_gain(g, args)
    if args.label_mode != "teacher_regularized" or not args.use_teacher_labels or not teacher_ok:
        return min(int(base_rel), int(args.max_relevance))

    teacher_rel = 0
    if teacher_top1 > 0 or teacher_rank == 1:
        teacher_rel = int(args.teacher_top1_relevance)
    elif teacher_top2 > 0 or teacher_rank == 2:
        teacher_rel = int(args.teacher_top2_relevance)
    return min(max(int(base_rel), int(teacher_rel)), int(args.max_relevance))

def validate_rows(rows: Sequence[JsonObj], names: Sequence[str], split_name: str, strict: bool, target_field: str) -> JsonObj:
    missing_feature_counter: Counter[str] = Counter()
    missing_required_counter: Counter[str] = Counter()
    dataset_counter: Counter[str] = Counter()
    candidate_type_counter: Counter[str] = Counter()
    window_len_counter: Counter[str] = Counter()
    rows_missing_any_feature = 0
    for row in rows:
        dataset_counter[dataset_name_of(row)] += 1
        candidate_type_counter[str(row.get("candidate_type", "unknown"))] += 1
        window_len_counter[str(int(sfloat(row.get("window_len", 0.0), 0.0)))] += 1
        missing_any = False
        for req in ("conversation_id", "step_index", "target_keep", target_field):
            if row.get(req) is None or str(row.get(req)).strip() == "":
                missing_required_counter[req] += 1
        for name in names:
            if name not in row:
                missing_feature_counter[name] += 1
                missing_any = True
        if missing_any:
            rows_missing_any_feature += 1
    if strict and missing_required_counter:
        raise ValueError(f"{split_name}: missing required fields {dict(missing_required_counter)}")
    if strict and missing_feature_counter:
        top = missing_feature_counter.most_common(20)
        raise ValueError(f"{split_name}: missing feature columns top20={top}")
    return {
        "dataset_row_distribution": dict(dataset_counter),
        "candidate_type_distribution": dict(candidate_type_counter),
        "window_len_distribution": dict(window_len_counter),
        "rows_missing_any_feature": int(rows_missing_any_feature),
        "missing_feature_top20": missing_feature_counter.most_common(20),
        "missing_required_fields": dict(missing_required_counter),
    }


def build_split(rows, names, target, args, split_name):
    import numpy as np

    rows = sort_rows(rows)
    validation = validate_rows(rows, names, split_name, strict=bool(args.strict_feature_schema), target_field=target)
    dataset_step_weights = infer_dataset_step_weights(rows, args.dataset_weighting)

    x_rows = []
    y_gain = []
    y_rank = []
    keep = []
    teacher_top1 = []
    teacher_rank = []
    weights = []
    datasets = []
    candidate_types = []
    steps = []
    group = []
    pos_counts = []
    filtered_steps = 0
    filtered_rows = 0
    current_rows = []
    current_key = None

    def flush_step() -> None:
        nonlocal current_rows, current_key, filtered_steps, filtered_rows
        if not current_rows or current_key is None:
            return
        pos_idx = [i for i, row in enumerate(current_rows) if si(row.get("target_keep", 0), 0) > 0]
        if args.drop_invalid_steps and len(pos_idx) != 1:
            filtered_steps += 1
            filtered_rows += len(current_rows)
            current_rows = []
            return
        start = len(x_rows)
        step_dataset = dataset_name_of(current_rows[0])
        step_weight_base = dataset_step_weights.get(step_dataset, 1.0)
        step_positive_count = 0
        for row in current_rows:
            gain = sf(row.get(target, 0.0), 0.0)
            keep_i = si(row.get("target_keep", 0), 0)
            top1_i = si(row.get("teacher_is_top1", 0), 0)
            top2_i = si(row.get("teacher_is_top2", 0), 0)
            rank_i = si(row.get("teacher_rank", 0), 0)
            teacher_ok = teacher_confident(row, args)
            rel = gain_to_relevance(gain, keep_i, top1_i, rank_i, args, teacher_ok, top2_i)
            x_rows.append([sf(row.get(n, 0.0), 0.0) for n in names])
            y_gain.append(gain)
            y_rank.append(rel)
            keep.append(keep_i)
            teacher_top1.append(top1_i)
            teacher_rank.append(rank_i)
            datasets.append(step_dataset)
            candidate_types.append(str(row.get("candidate_type", "unknown")))
            row_weight = float(step_weight_base)
            if not args.uniform_row_weights:
                if keep_i > 0:
                    row_weight *= float(args.positive_row_weight)
                    step_positive_count += 1
                else:
                    neg_margin = max(0.0, -gain)
                    if neg_margin <= args.hard_negative_margin:
                        row_weight *= float(args.hard_negative_row_weight)
                    elif neg_margin <= args.medium_negative_margin:
                        row_weight *= float(args.medium_negative_row_weight)
                    else:
                        row_weight *= float(args.easy_negative_row_weight)
                if sf(row.get("span_cross_doc_pair", 0.0), 0.0) > 0.0:
                    row_weight *= float(args.cross_doc_pair_weight)
                if sf(row.get("must_count", 0.0), 0.0) > 0.0:
                    row_weight *= float(args.must_count_weight)
                if str(row.get("candidate_type", "")) == "sliding":
                    row_weight *= float(args.sliding_span_weight)
                if str(row.get("candidate_type", "")) == "single":
                    row_weight *= float(args.single_span_weight)
                if sf(row.get("span_reasoning_gap_fill", 0.0), 0.0) > 0.0:
                    row_weight *= float(args.reasoning_gap_fill_weight)
                if sf(row.get("span_doc_coverage", 1.0), 1.0) > 1.0:
                    row_weight *= float(args.multi_doc_span_weight)
            else:
                step_positive_count += keep_i
            weights.append(row_weight)
        cnt = len(current_rows)
        steps.append({"key": current_key, "start": start, "end": start + cnt, "positive_count": step_positive_count, "dataset": step_dataset})
        group.append(cnt)
        pos_counts.append(step_positive_count)
        current_rows = []

    for row in rows:
        key = (str(row.get("conversation_id", "")), si(row.get("step_index", 0), 0))
        if not key[0]:
            raise ValueError(f"{split_name}: empty conversation_id found")
        if current_key is None:
            current_key = key
        elif key != current_key:
            flush_step()
            current_key = key
        current_rows.append(row)
    flush_step()

    if not x_rows:
        raise ValueError(f"{split_name}: empty split after filtering")
    return {
        "X": np.asarray(x_rows, dtype=np.float32),
        "y_gain": np.asarray(y_gain, dtype=np.float32),
        "y_rank": np.asarray(y_rank, dtype=np.int32),
        "keep": np.asarray(keep, dtype=np.int32),
        "teacher_top1": np.asarray(teacher_top1, dtype=np.int32),
        "teacher_rank": np.asarray(teacher_rank, dtype=np.int32),
        "weights": np.asarray(weights, dtype=np.float32),
        "datasets": np.asarray(datasets, dtype=object),
        "candidate_types": np.asarray(candidate_types, dtype=object),
        "steps": steps,
        "group": group,
        "pos_counts": pos_counts,
        "raw_rows": rows,
        "validation": validation,
        "dataset_step_weights": dataset_step_weights,
        "filtered_steps": int(filtered_steps),
        "filtered_rows": int(filtered_rows),
    }

def fit(train: Dict[str, Any], val: Dict[str, Any], args: argparse.Namespace):
    import lightgbm as lgb

    dtrain=lgb.Dataset(train["X"],label=train["y_rank"],group=train["group"],weight=train.get("weights"),free_raw_data=False)
    dval=lgb.Dataset(val["X"],label=val["y_rank"],group=val["group"],weight=val.get("weights"),reference=dtrain,free_raw_data=False)
    label_gain_vals = compute_label_gain(args)
    params={"objective":args.objective,"metric":"ndcg","ndcg_eval_at":[1,3,5],"label_gain":label_gain_vals,"learning_rate":args.lr,"num_leaves":args.num_leaves,"max_depth":args.max_depth,"min_data_in_leaf":args.min_data_in_leaf,"feature_fraction":args.feature_fraction,"bagging_fraction":args.bagging_fraction,"bagging_freq":1,"lambda_l2":args.lambda_l2,"min_gain_to_split":args.min_gain_to_split,"verbosity":-1,"seed":args.seed,"feature_fraction_seed":args.seed,"bagging_seed":args.seed,"data_random_seed":args.seed,"force_row_wise":True,"num_threads":args.num_threads}
    
    init_model = None
    if args.init_model:
        init_model = lgb.Booster(model_file=str(args.init_model))
        print(f"Loaded init_model from {args.init_model} with {init_model.num_trees()} trees for warm-start")
    
    return lgb.train(params,dtrain,num_boost_round=args.num_boost_round,valid_sets=[dtrain,dval],valid_names=["train","val"],init_model=init_model,callbacks=[lgb.early_stopping(args.early_stopping_rounds),lgb.log_evaluation(args.log_every)])

def dcg_at(rels, k: int) -> float:
    import numpy as np

    if len(rels)==0: return 0.0
    rels=rels[:k]
    gains=np.power(2.0,rels.astype(np.float64))-1.0
    discounts=np.log2(np.arange(2,len(rels)+2,dtype=np.float64))
    return float(np.sum(gains/discounts)) if len(discounts) else 0.0

def ndcg_for_step(labels, scores, k: int) -> float:
    import numpy as np

    order=np.argsort(-scores); ideal=np.argsort(-labels)
    ideal_dcg=dcg_at(labels[ideal],k)
    if ideal_dcg<=0: return 0.0
    return dcg_at(labels[order],k)/ideal_dcg

def rank_corr(a, b) -> float:
    import numpy as np

    if len(a) < 2:
        return 0.0
    ar = np.argsort(np.argsort(a)).astype(np.float64)
    br = np.argsort(np.argsort(b)).astype(np.float64)
    if float(np.std(ar)) == 0.0 or float(np.std(br)) == 0.0:
        return 0.0
    return float(np.corrcoef(ar, br)[0, 1])

def binary_auc(y_true, y_score) -> float:
    import numpy as np

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true > 0
    neg = ~pos
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(y_score)
    ranks = np.empty(len(y_score), dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    pos_rank_sum = float(np.sum(ranks[pos]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def step_metrics(split, preds):
    import numpy as np

    top1 = []
    top2 = []
    top3 = []
    top5 = []
    mrr = []
    mean_rank = []
    margin = []
    ndcg1 = []
    ndcg3 = []
    ndcg5 = []
    teacher_top1_accuracy = []
    teacher_rank_correlation = []
    positive_margin_sign = []
    for st in split["steps"]:
        a, b = st["start"], st["end"]
        if b <= a:
            continue
        p = preds[a:b]
        k = split["keep"][a:b]
        labels = split["y_rank"][a:b]
        t_top1 = split["teacher_top1"][a:b]
        t_rank = split["teacher_rank"][a:b]
        order = np.argsort(-p)
        pos_idxs = np.where(k > 0)[0]
        if len(pos_idxs) > 0:
            ranks = [int(np.where(order == pos)[0][0]) + 1 for pos in pos_idxs]
            best_rank = min(ranks)
            top1.append(1.0 if best_rank <= 1 else 0.0)
            top2.append(1.0 if best_rank <= 2 else 0.0)
            top3.append(1.0 if best_rank <= 3 else 0.0)
            top5.append(1.0 if best_rank <= 5 else 0.0)
            mrr.append(1.0 / best_rank)
            mean_rank.append(float(best_rank))
            pos_best = float(np.max(p[pos_idxs]))
            neg_mask = np.ones(len(p), dtype=bool)
            neg_mask[pos_idxs] = False
            neg_best = float(np.max(p[neg_mask])) if bool(np.any(neg_mask)) else pos_best
            cur_margin = pos_best - neg_best
            margin.append(cur_margin)
            positive_margin_sign.append(1.0 if cur_margin > 0 else 0.0)
        ndcg1.append(ndcg_for_step(labels, p, 1))
        ndcg3.append(ndcg_for_step(labels, p, 3))
        ndcg5.append(ndcg_for_step(labels, p, 5))
        teacher_idx = np.where(t_top1 > 0)[0]
        if len(teacher_idx) > 0:
            teacher_top1_accuracy.append(1.0 if int(order[0]) == int(teacher_idx[0]) else 0.0)
        valid_mask = (t_rank > 0) & (t_rank <= len(p))
        if int(np.sum(valid_mask)) >= 2:
            model_rank = np.zeros(len(p), dtype=np.float64)
            model_rank[order] = np.arange(1, len(p) + 1)
            teacher_rank_correlation.append(rank_corr(t_rank[valid_mask].astype(np.float64), model_rank[valid_mask]))
    auc = 0.0
    try:
        if len(set(split["keep"].tolist())) > 1:
            auc = binary_auc(split["keep"], preds)
    except Exception:
        auc = 0.0
    result = {
        "top1_step_recall": mean(top1) if top1 else 0.0,
        "top2_step_recall": mean(top2) if top2 else 0.0,
        "top3_step_recall": mean(top3) if top3 else 0.0,
        "top5_step_recall": mean(top5) if top5 else 0.0,
        "mrr": mean(mrr) if mrr else 0.0,
        "mean_best_positive_rank": mean(mean_rank) if mean_rank else 0.0,
        "avg_best_positive_margin": mean(margin) if margin else 0.0,
        "positive_margin_win_rate": mean(positive_margin_sign) if positive_margin_sign else 0.0,
        "ndcg_at_1": mean(ndcg1) if ndcg1 else 0.0,
        "ndcg_at_3": mean(ndcg3) if ndcg3 else 0.0,
        "ndcg_at_5": mean(ndcg5) if ndcg5 else 0.0,
        "auc_keep": auc,
    }
    if teacher_top1_accuracy:
        result["teacher_agreement_top1"] = mean(teacher_top1_accuracy)
    if teacher_rank_correlation:
        result["teacher_rank_spearman"] = mean(teacher_rank_correlation)
    return result

def eval_by_subset(split, preds, subset_values, subset_name: str) -> JsonObj:
    import numpy as np

    out: JsonObj = {}
    grouped_indices: Dict[str, List[int]] = defaultdict(list)
    for idx, name in enumerate(subset_values):
        grouped_indices[str(name)].append(idx)
    for name, idxs in grouped_indices.items():
        if not idxs:
            continue
        y = split["keep"][idxs]
        p = preds[idxs]
        key = f"{subset_name}_{name}"
        out[f"{key}_rows"] = len(idxs)
        out[f"{key}_positive_rate"] = float(np.mean(y)) if len(y) else 0.0
        if len(set(y.tolist())) > 1:
            out[f"{key}_auc_keep"] = binary_auc(y, p)
    return out

def eval_split(name: str, model, split: Dict[str, Any]) -> JsonObj:
    import numpy as np

    preds=model.predict(split["X"],num_iteration=model.best_iteration)
    out={"mse_to_margin_gain":float(np.mean((preds-split["y_gain"])**2)) if len(preds) else 0.0,"mae_to_margin_gain":float(np.mean(np.abs(preds-split["y_gain"]))) if len(preds) else 0.0}
    out.update(step_metrics(split,preds))
    out.update(eval_by_subset(split, preds, split.get("datasets", []), "dataset"))
    out.update(eval_by_subset(split, preds, split.get("candidate_types", []), "candidate_type"))
    return {f"{name}_{k}":v for k,v in out.items()}


def build_prediction_rows(split: Dict[str, Any], preds) -> List[JsonObj]:
    rows: List[JsonObj] = []
    raw_rows = split.get("raw_rows", [])
    for idx, (row, pred) in enumerate(zip(raw_rows, preds.tolist())):
        rows.append({
            "conversation_id": str(row.get("conversation_id", "")),
            "step_index": si(row.get("step_index", 0), 0),
            "span_id": str(row.get("span_id", "")),
            "candidate_index": si(row.get("candidate_index", row.get("span_start", 0)), 0),
            "candidate_type": str(row.get("candidate_type", "unknown")),
            "score": float(pred),
            "target_keep": si(row.get("target_keep", 0), 0),
            "target_marginal_gain": sf(row.get("target_marginal_gain", 0.0), 0.0),
            "rank_label": int(split["y_rank"][idx]),
            "weight": float(split["weights"][idx]),
            "dataset": str(split["datasets"][idx]) if len(split.get("datasets", [])) else "",
        })
    return rows

def relevance_distribution(split: Dict[str, Any]) -> JsonObj:
    import numpy as np

    vals,counts=np.unique(split["y_rank"],return_counts=True)
    total=max(1,int(np.sum(counts)))
    return {f"rel_{int(v)}_ratio":float(c)/total for v,c in zip(vals,counts)}

def diagnostics(split: Dict[str, Any]) -> JsonObj:
    import numpy as np

    pos_counts=split.get("pos_counts",[])
    datasets=split.get("datasets",[])
    cands=split.get("candidate_types",[])
    return {
        "rows": int(split["X"].shape[0]),
        "steps": len(split["steps"]),
        "avg_rows_per_step": float(np.mean(split["group"])) if split["group"] else 0.0,
        "steps_with_no_positive": int(sum(1 for x in pos_counts if x == 0)),
        "steps_with_multi_positive": int(sum(1 for x in pos_counts if x > 1)),
        "filtered_steps": int(split.get("filtered_steps", 0)),
        "filtered_rows": int(split.get("filtered_rows", 0)),
        "dataset_distribution": dict(Counter(str(x) for x in datasets.tolist())) if len(datasets) else {},
        "candidate_type_distribution": dict(Counter(str(x) for x in cands.tolist())) if len(cands) else {},
        "validation": split.get("validation", {}),
        "dataset_step_weights": split.get("dataset_step_weights", {}),
    }

def feature_importance(model, names: List[str], topk: int = 40) -> List[JsonObj]:
    import numpy as np

    g=model.feature_importance(importance_type="gain")
    s=model.feature_importance(importance_type="split")
    order=np.argsort(-g)[:topk]
    return [{"feature": names[int(i)], "gain": float(g[int(i)]), "split": int(s[int(i)])} for i in order]

def main() -> None:
    ap=argparse.ArgumentParser(description="Train upgraded Stage2 local span policy on v2 Stage2 candidate data")
    ap.add_argument("--train_jsonl",required=True); ap.add_argument("--val_jsonl",required=True); ap.add_argument("--test_jsonl",default="",help="Optional held-out test JSONL. Leave empty during model development to avoid test leakage."); ap.add_argument("--feature_schema_json",required=True); ap.add_argument("--output_prefix",required=True)
    ap.add_argument("--target_field",default="target_marginal_gain"); ap.add_argument("--objective",choices=["lambdarank","rank_xendcg"],default="rank_xendcg"); ap.add_argument("--label_mode",choices=["oracle_only","oracle_margin","teacher_regularized"],default="oracle_margin"); ap.add_argument("--drop_invalid_steps",action=argparse.BooleanOptionalAction,default=True); ap.add_argument("--strict_feature_schema",action=argparse.BooleanOptionalAction,default=True); ap.add_argument("--num_boost_round",type=int,default=2200); ap.add_argument("--early_stopping_rounds",type=int,default=180)
    ap.add_argument("--lr",type=float,default=0.03); ap.add_argument("--num_leaves",type=int,default=63); ap.add_argument("--max_depth",type=int,default=8); ap.add_argument("--min_data_in_leaf",type=int,default=120); ap.add_argument("--feature_fraction",type=float,default=0.9); ap.add_argument("--bagging_fraction",type=float,default=0.85); ap.add_argument("--lambda_l2",type=float,default=2.5); ap.add_argument("--min_gain_to_split",type=float,default=0.0); ap.add_argument("--num_threads",type=int,default=0); ap.add_argument("--seed",type=int,default=20260620); ap.add_argument("--log_every",type=int,default=50)
    ap.add_argument("--positive_relevance",type=int,default=4); ap.add_argument("--weak_negative_margin",type=float,default=4.0); ap.add_argument("--medium_negative_margin",type=float,default=1.5); ap.add_argument("--hard_negative_margin",type=float,default=0.20); ap.add_argument("--weak_negative_relevance",type=int,default=1); ap.add_argument("--medium_negative_relevance",type=int,default=2); ap.add_argument("--hard_negative_relevance",type=int,default=3); ap.add_argument("--max_relevance",type=int,default=4); ap.add_argument("--label_gain",default="")
    ap.add_argument("--dataset_weighting",choices=["off","equal","inverse_sqrt","inverse"],default="inverse_sqrt")
    ap.add_argument("--uniform_row_weights",action="store_true",help="Use only dataset-level step weights; disable label- and feature-dependent row weighting for controlled supervision ablations")
    ap.add_argument("--positive_row_weight",type=float,default=1.8); ap.add_argument("--hard_negative_row_weight",type=float,default=1.25); ap.add_argument("--medium_negative_row_weight",type=float,default=1.0); ap.add_argument("--easy_negative_row_weight",type=float,default=0.75); ap.add_argument("--cross_doc_pair_weight",type=float,default=1.25); ap.add_argument("--must_count_weight",type=float,default=1.10); ap.add_argument("--sliding_span_weight",type=float,default=1.05); ap.add_argument("--single_span_weight",type=float,default=1.0); ap.add_argument("--multi_doc_span_weight",type=float,default=1.10); ap.add_argument("--reasoning_gap_fill_weight",type=float,default=1.10)
    ap.add_argument("--use_teacher_labels",action="store_true",help="Use teacher_* metadata to regularize relevance labels when present")
    ap.add_argument("--teacher_supported_positive_relevance",type=int,default=4,help="Relevance for oracle positives when teacher agrees")
    ap.add_argument("--teacher_top1_relevance",type=int,default=3,help="Relevance for teacher top1 spans (non-oracle)")
    ap.add_argument("--teacher_top2_relevance",type=int,default=2,help="Relevance for teacher top2 spans")
    ap.add_argument("--min_teacher_confidence",type=float,default=0.75)
    ap.add_argument("--min_teacher_margin_score",type=float,default=1.0)
    ap.add_argument("--allow_teacher_features",action="store_true",help="Allow teacher_* features in model (not recommended for deployment)")
    ap.add_argument("--drop_features",default="",help="Comma-separated feature names to drop for ablation, e.g. must_count,span_pre_score")
    ap.add_argument("--train_predictions_out",default="",help="Optional train prediction JSONL output path")
    ap.add_argument("--val_predictions_out",default="",help="Optional val prediction JSONL output path")
    ap.add_argument("--test_predictions_out",default="",help="Optional test prediction JSONL output path")
    ap.add_argument("--init_model",default="",help="Path to existing LightGBM .txt model for warm-start continued training")
    args=ap.parse_args()
    raw_names=feature_names(args.feature_schema_json)
    names,dropped_teacher_features=filter_teacher_features(raw_names,args.allow_teacher_features)
    names,dropped_ablation_features,missing_drop_features=drop_requested_features(names,args.drop_features)
    if args.init_model:
        ensure_init_model_schema_compatible(args.init_model, args.feature_schema_json, names)
    train=build_split(load_jsonl(args.train_jsonl),names,args.target_field,args,"train")
    val=build_split(load_jsonl(args.val_jsonl),names,args.target_field,args,"val")
    test_rows = maybe_load_jsonl(args.test_jsonl)
    test=build_split(test_rows,names,args.target_field,args,"test") if test_rows else None
    model=fit(train,val,args)
    policy_type=f"{args.objective}_{args.label_mode}_v2"
    metrics={"best_iteration":model.best_iteration,"total_trees":model.num_trees(),"warmstart_used":bool(args.init_model),"warmstart_init_model":str(args.init_model) if args.init_model else None,"policy_type":policy_type,"target_field":args.target_field,"rank_label_field":args.label_mode,"objective":args.objective,"positive_relevance":args.positive_relevance,"weak_negative_margin":args.weak_negative_margin,"medium_negative_margin":args.medium_negative_margin,"hard_negative_margin":args.hard_negative_margin,"weak_negative_relevance":args.weak_negative_relevance,"medium_negative_relevance":args.medium_negative_relevance,"hard_negative_relevance":args.hard_negative_relevance,"use_teacher_labels":bool(args.use_teacher_labels),"allow_teacher_features":bool(args.allow_teacher_features),"dropped_teacher_features":dropped_teacher_features,"dropped_ablation_features":dropped_ablation_features,"missing_drop_features":missing_drop_features,"teacher_supported_positive_relevance":args.teacher_supported_positive_relevance if args.use_teacher_labels else None,"teacher_top1_relevance":args.teacher_top1_relevance if args.use_teacher_labels else None,"teacher_top2_relevance":args.teacher_top2_relevance if args.use_teacher_labels else None,"max_relevance":args.max_relevance,"label_gain":compute_label_gain(args),"num_features":len(names),"feature_names":names,"num_train_rows":int(train["X"].shape[0]),"num_val_rows":int(val["X"].shape[0]),"num_test_rows":int(test["X"].shape[0]) if test is not None else 0,"num_train_steps":len(train["steps"]),"num_val_steps":len(val["steps"]),"num_test_steps":len(test["steps"]) if test is not None else 0,"train_diagnostics":diagnostics(train),"val_diagnostics":diagnostics(val),"test_diagnostics":diagnostics(test) if test is not None else None,"train_relevance_distribution":relevance_distribution(train),"val_relevance_distribution":relevance_distribution(val),"test_relevance_distribution":relevance_distribution(test) if test is not None else None,"feature_importance_top":feature_importance(model,names),"dataset_weighting":args.dataset_weighting}
    metrics.update(eval_split("train",model,train)); metrics.update(eval_split("val",model,val))
    if test is not None:
        metrics.update(eval_split("test",model,test))
    out=Path(args.output_prefix); out.parent.mkdir(parents=True,exist_ok=True); model.save_model(str(out.with_suffix(".txt")))
    train_preds = model.predict(train["X"], num_iteration=model.best_iteration)
    val_preds = model.predict(val["X"], num_iteration=model.best_iteration)
    test_preds = model.predict(test["X"], num_iteration=model.best_iteration) if test is not None else None
    train_predictions_out = args.train_predictions_out or str(out.with_suffix(".train_predictions.jsonl"))
    val_predictions_out = args.val_predictions_out or str(out.with_suffix(".val_predictions.jsonl"))
    test_predictions_out = (args.test_predictions_out or str(out.with_suffix(".test_predictions.jsonl"))) if test is not None else ""
    write_jsonl(train_predictions_out, build_prediction_rows(train, train_preds))
    write_jsonl(val_predictions_out, build_prediction_rows(val, val_preds))
    if test is not None and test_preds is not None:
        write_jsonl(test_predictions_out, build_prediction_rows(test, test_preds))
    with out.with_suffix(".pkl").open("wb") as f: pickle.dump({"feature_names":names,"best_iteration":model.best_iteration,"policy_type":policy_type,"use_teacher_labels":bool(args.use_teacher_labels),"dataset_weighting":args.dataset_weighting,"drop_features":args.drop_features},f)
    write_json(out.with_suffix(".feature_schema.json"),{"feature_names":names,"target_field":args.target_field,"source_field":"local_span_candidates_v2","policy_type":policy_type,"dropped_teacher_features":dropped_teacher_features,"dropped_ablation_features":dropped_ablation_features,"missing_drop_features":missing_drop_features,"label_mode":args.label_mode,"objective":args.objective})
    metrics["train_predictions_out"] = train_predictions_out
    metrics["val_predictions_out"] = val_predictions_out
    metrics["test_predictions_out"] = test_predictions_out if test is not None else None
    write_json(out.with_suffix(".metrics.json"),metrics)
    print(json.dumps(metrics,ensure_ascii=False,indent=2)); print(f"Saved model: {out.with_suffix('.txt')}")
if __name__=="__main__": main()
