#!/usr/bin/env python3
"""Score the zero-shot LLM judge (judge_out.jsonl from llm_judge.py) on the same evaluation subset as our
models. First-token log-probabilities over A / B / C(tie) give a 3-class distribution; the swapped-order
answer is mirrored back (A<->B); a temperature is fitted on the 600 calibration pairs, as for every model.
    python3 revision_r2/judge/score_judge.py [judge_out.jsonl]"""
import glob, json, os, sys
import numpy as np
from sklearn.metrics import log_loss as skll
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from common import PRED, labels, norm as nm, apply_T as aT, fit_T as fT
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "judge_out.jsonl")
YE, YC, _ = labels()
def sm(lp):
    lp = np.maximum(np.asarray(lp, "float64"), -50); e = np.exp(lp - lp.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
R = [json.loads(l) for l in open(OUT)]
def arr(split):
    rs = sorted([r for r in R if r["split"] == split], key=lambda r: r["idx"])
    idx = np.array([r["idx"] for r in rs]); y = np.array([r["label"] for r in rs])
    return idx, y, sm([r["lp_orig"] for r in rs]), sm([r["lp_swap"] for r in rs])[:, [1, 0, 2]]
ei, ey, eo, es = arr("eval"); ci, cy, co, cs = arr("calib")
assert (ey == YE[ei]).all() and (cy == YC[ci]).all(), "labels do not match the frozen split"
print(f"judge records: eval {len(ei)}, calib {len(ci)}; records with no A/B/C log-probability: "
      f"{sum(1 for r in R if max(r['lp_orig']) < -1e8 or max(r['lp_swap']) < -1e8)}")
def report(name, p, q=None, y=ey):
    a = p.argmax(1); s = f"  {name:34s} LL {skll(y, nm(p), labels=[0,1,2]):.4f}  Acc {100*(a==y).mean():.2f}"
    if q is not None: s += f"  flip {(a == q.argmax(1)).mean():.4f}"
    print(s + f"  Acc|A {100*(a[y==0]==0).mean():.1f}  Acc|B {100*(a[y==1]==1).mean():.1f}  pred-rate A/B/tie {np.round(100*np.bincount(a,minlength=3)/len(a),1)}")
print("== zero-shot LLM judge (Qwen3.8 27B, thinking off), 2,000-pair evaluation subset")
report("judge raw, uncalibrated", eo, es)
T = fT(co, cy); report(f"judge calibrated (T={T:.2f})", aT(eo, T), aT(es, T))
Ts = fT(0.5 * (co + cs), cy); report(f"judge symmetrised + cal (T={Ts:.2f})", aT(0.5 * (eo + es), Ts))
print("== our models on the same 2,000 pairs (seed-averaged, calibrated)")
X = "__deberta_v3_extra_small_en__n12000__e3__s*.npz"
def seedavg(pats):
    P, Q = [], []
    for pat in pats:
        for f in sorted(glob.glob(os.path.join(PRED, pat))):
            z = np.load(f); t = fT(nm(z["calib_orig"]), YC); P.append(aT(nm(z["eval_orig"]), t)); Q.append(aT(nm(z["eval_swap"]), t))
    return nm(np.mean(P, 0))[ei], nm(np.mean(Q, 0))[ei]
models = {"baseline (7 seeds)": ["A__noaug_nosiam" + X, "F__noaug_nosiam" + X],
          "complete model (7 seeds)": ["A__swapaug_siam" + X, "F__swapaug_siam" + X],
          "symmetric head, no aug (7 seeds)": ["J__bt_noaug" + X]}
S = {k: seedavg(v) for k, v in models.items()}
for k, (p, q) in S.items(): report(k, p, q)
rng = np.random.RandomState(5); n = len(ey); pj = aT(eo, T); pm = S["complete model (7 seeds)"][0]
d = [skll(ey[ix], pm[ix], labels=[0,1,2]) - skll(ey[ix], pj[ix], labels=[0,1,2]) for ix in (rng.randint(0, n, n) for _ in range(5000))]
da = [100*((pm[ix].argmax(1)==ey[ix]).mean() - (pj[ix].argmax(1)==ey[ix]).mean()) for ix in (rng.randint(0, n, n) for _ in range(5000))]
print(f"  complete model - calibrated judge: dLL {skll(ey,pm,labels=[0,1,2])-skll(ey,pj,labels=[0,1,2]):+.4f} CI {np.round(np.percentile(d,[2.5,97.5]),4)}  "
      f"dAcc {100*((pm.argmax(1)==ey).mean()-(pj.argmax(1)==ey).mean()):+.2f} CI {np.round(np.percentile(da,[2.5,97.5]),2)}")
