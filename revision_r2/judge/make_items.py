#!/usr/bin/env python3
"""Build judge_items.jsonl for the zero-shot LLM-judge baseline (Section 4.4.2): a stratified sample of
2,000 evaluation and 600 calibration interactions, each conversation trimmed to its most recent turns
(6,000 characters per side), as in the paper's greedy context rule.
    python3 revision_r2/judge/make_items.py --data <folder with train.csv>"""
import argparse, json, os, sys
import numpy as np
from sklearn.model_selection import train_test_split
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from common import load_splits, labels
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
_, ev, ca, _ = load_splits(a.data)
YE, YC, _ = labels(); assert (ev.label.values == YE).all() and (ca.label.values == YC).all()
def conv(p, r, budget=6000):
    turns = [f"User: {x}\nAssistant: {y}" for x, y in zip(p, r)]
    out, used = [], 0
    for t in reversed(turns):
        if used + len(t) > budget and out: break
        out.append(t[-budget:]); used += len(t)
    return "\n\n".join(reversed(out))
_, evs = train_test_split(np.arange(len(ev)), test_size=2000, stratify=ev.label, random_state=0)
_, cas = train_test_split(np.arange(len(ca)), test_size=600, stratify=ca.label, random_state=0)
with open(os.path.join(HERE, "judge_items.jsonl"), "w") as f:
    for split, df, idx in [("eval", ev, evs), ("calib", ca, cas)]:
        for i in sorted(idx):
            r = df.iloc[i]
            f.write(json.dumps({"split": split, "idx": int(i), "label": int(r.label),
                                "A": conv(r.prompt_list, r.resp_a_list), "B": conv(r.prompt_list, r.resp_b_list)}) + "\n")
print("wrote", len(evs) + len(cas), "items")
