#!/usr/bin/env python3
"""Rebuild revision_r2/frozen_labels.npz (evaluation, calibration and MT-Bench labels in prediction-row order)
from the raw data, so that r2_tables.py can run without the 176 MB training file.
    python3 revision_r2/make_labels.py --data <folder with train.csv and mt_bench_human_judgments.parquet>"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, load_splits, mtbench_labels
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
raw, ev, ca, tp = load_splits(a.data)
ym = mtbench_labels(a.data)
np.savez(os.path.join(HERE, "frozen_labels.npz"), Y_EVAL=ev.label.values.astype(np.int16),
         Y_CALIB=ca.label.values.astype(np.int16), Y_MTBENCH=ym, eval_ids=ev.id.values)
print(f"wrote frozen_labels.npz: eval {len(ev)}, calib {len(ca)}, MT-Bench {len(ym)}; class balance {np.bincount(raw.label)/len(raw)}")
