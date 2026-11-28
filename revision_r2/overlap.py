#!/usr/bin/env python3
"""Exact and near-duplicate prompt overlap between the evaluation set and the training prompts (Section 4.1),
and model overlap between MT-Bench and the training data (Section 4.8).
Writes revision_r2/neardup_mask_12k.npy, which r2_tables.py uses for the clean-subset analysis.
    python3 revision_r2/overlap.py --data <folder with train.csv and mt_bench_human_judgments.parquet>"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, load_splits, labels

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
raw, ev, ca, tp = load_splits(a.data)
assert (ev.label.values == labels()[0]).all(), "split does not match frozen_labels.npz"


def joined(x):
    try:
        v = json.loads(str(x).replace("null", '""'))
        return " ".join(map(str, v)) if isinstance(v, list) else str(v)
    except Exception:
        return str(x)


pe = ev.prompt.map(joined).str[:2000]
pt12 = tp.prompt.iloc[:12000].map(joined).str[:2000]
ptall = tp.prompt.map(joined).str[:2000]
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(pd.concat([pe, ptall]))
E = vec.transform(pe)
for name, P in [("12k rows used", pt12), ("full pool", ptall)]:
    Mx = vec.transform(P); best = np.zeros(len(pe))
    for i in range(0, len(pe), 1000):
        best[i:i + 1000] = (E[i:i + 1000] @ Mx.T).max(1).toarray().ravel()
    if name == "12k rows used":
        np.save(os.path.join(HERE, "neardup_mask_12k.npy"), best >= 0.90)
    print(f"{name:13s} exact {100*pe.isin(set(P)).mean():.1f}%  cos>=0.95 {100*(best>=0.95).mean():.1f}%  "
          f"cos>=0.90 {100*(best>=0.90).mean():.1f}%  cos>=0.80 {100*(best>=0.80).mean():.1f}%")

mt = pd.read_parquet(os.path.join(a.data, "mt_bench_human_judgments.parquet"))
lm = sorted(set(raw.model_a) | set(raw.model_b))
print("MT-Bench models and their versions in the training data:")
for m in sorted(set(mt.model_a) | set(mt.model_b)):
    stem = {"claude-v1": "claude-1", "vicuna-13b-v1.2": "vicuna-13b"}.get(m, m)
    print(f"  {m:18s} -> {[x for x in lm if x.startswith(stem)]}")
print("MT-Bench distinct questions:", mt.question_id.nunique())
