#!/usr/bin/env python3
"""Non-neural baselines (Section 4.4.1) on the paper's exact split: same 12,000 training rows, temperature
fitted on the calibration split, evaluated on the 8,000 evaluation interactions. Flip consistency is
computed by scoring both input orders (A and B features exchanged) and mirroring the swapped prediction.
    python3 revision_r2/simple_baselines.py --data <folder with train.csv>"""
import argparse, glob, os, sys, time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss as skll
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PRED, load_splits, labels, norm, apply_T as aT, fit_T as fT

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
raw, ev, ca, tp = load_splits(a.data)
tp = tp.iloc[:12000]
for df in (ev, ca, tp):
    df["pt"] = df.prompt_list.map(" ".join); df["ta"] = df.resp_a_list.map(" ".join); df["tb"] = df.resp_b_list.map(" ".join)
YE, YC, _ = labels()
assert (ev.label.values == YE).all() and (ca.label.values == YC).all(), "split mismatch"
y = tp.label.values
MIR = [1, 0, 2]   # mirror a prediction made on (B, A) back to the original label space


def feats_len(df, swap=False):
    a, b = (df.tb, df.ta) if swap else (df.ta, df.tb)
    def f(t):
        return np.c_[t.str.len(), t.str.split().str.len(), t.str.count("\n"), t.str.count(r"\n\s*[-*\d]"),
                     t.str.count("```"), t.str.count("#"), t.str.count(r"\*\*"),
                     t.str.contains(r"(?i)\b(?:sorry|I can't|I cannot|as an AI)\b").astype(int)]
    fa, fb = f(a).astype(float), f(b).astype(float)
    return np.c_[fa, fb, fa - fb, np.log1p(fa) - np.log1p(fb), df.pt.str.len().values[:, None].astype(float)]


def lenonly(d, swap=False):
    a, b = (d.tb, d.ta) if swap else (d.ta, d.tb)
    la, lb = np.log1p(a.str.len().values), np.log1p(b.str.len().values)
    return np.c_[la - lb, la, lb]


def evaluate(name, fit, pred_both):
    t = time.time(); fit()
    pc, _ = pred_both(ca); T = fT(pc, YC)
    po, ps = pred_both(ev); po, ps = aT(po, T), aT(ps, T)
    pa = po.argmax(1)
    print(f"{name:32s} LL {skll(YE, po, labels=[0,1,2]):.4f}  Acc {100*(pa==YE).mean():.2f}  flip {(pa==ps.argmax(1)).mean():.3f}  "
          f"Acc|A {100*(pa[YE==0]==0).mean():.1f} Acc|B {100*(pa[YE==1]==1).mean():.1f}  T {T:.2f}  ({time.time()-t:.0f}s)")
    return po


gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
po_gb = evaluate("Length/format + GBM", lambda: gb.fit(feats_len(tp), y),
                 lambda d: (gb.predict_proba(feats_len(d)), gb.predict_proba(feats_len(d, swap=True))[:, MIR]))
lr0 = LogisticRegression(max_iter=2000)
evaluate("Response length only + LogReg", lambda: lr0.fit(lenonly(tp), y),
         lambda d: (lr0.predict_proba(lenonly(d)), lr0.predict_proba(lenonly(d, swap=True))[:, MIR]))
vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
def tf(d, swap=False):
    a, b = (d.tb, d.ta) if swap else (d.ta, d.tb); Xa, Xb = vec.transform(a), vec.transform(b)
    return sparse.hstack([Xa, Xb, Xa - Xb]).tocsr()
lr = LogisticRegression(max_iter=3000, C=0.5)
evaluate("TF-IDF (A,B,A-B) + LogReg", lambda: (vec.fit(pd.concat([tp.ta, tp.tb])), lr.fit(tf(tp), y)),
         lambda d: (lr.predict_proba(tf(d)), lr.predict_proba(tf(d, swap=True))[:, MIR]))
sc = StandardScaler()
def comb(d, swap=False): return sparse.hstack([tf(d, swap), sparse.csr_matrix(sc.transform(feats_len(d, swap)))]).tocsr()
lr2 = LogisticRegression(max_iter=3000, C=0.5)
po_comb = evaluate("TF-IDF + length/format + LogReg", lambda: (sc.fit(feats_len(tp)), lr2.fit(comb(tp), y)),
                   lambda d: (lr2.predict_proba(comb(d)), lr2.predict_proba(comb(d, swap=True))[:, MIR]))

# complete model (3 seeds, seed-averaged) against the two strongest baselines
P = []
for f in sorted(glob.glob(os.path.join(PRED, "A__swapaug_siam__deberta_v3_extra_small_en__n12000__e3__s*.npz"))):
    z = np.load(f); P.append(aT(norm(z["eval_orig"]), fT(norm(z["calib_orig"]), YC)))
full = norm(np.mean(P, 0)); rng = np.random.RandomState(1); n = len(YE)
for name, pb in [("TF-IDF+len", po_comb), ("len/format GBM", po_gb)]:
    d, acc = [], []
    for _ in range(5000):
        ix = rng.randint(0, n, n)
        d.append(skll(YE[ix], full[ix], labels=[0, 1, 2]) - skll(YE[ix], pb[ix], labels=[0, 1, 2]))
        acc.append((full[ix].argmax(1) == YE[ix]).mean() - (pb[ix].argmax(1) == YE[ix]).mean())
    print(f"complete model - {name}: dLL {skll(YE,full,labels=[0,1,2])-skll(YE,pb,labels=[0,1,2]):+.4f} CI {np.round(np.percentile(d,[2.5,97.5]),4)}  "
          f"dAcc {100*((full.argmax(1)==YE).mean()-(pb.argmax(1)==YE).mean()):+.2f}pp CI {np.round(100*np.percentile(acc,[2.5,97.5]),2)}")
