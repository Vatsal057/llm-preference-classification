#!/usr/bin/env python3
"""Regenerate every number added in the second revision (APIN-D-26-05359R1 -> R2) from the stored
per-run predictions. No GPU and no raw data needed: labels are in frozen_labels.npz (make_labels.py).

    pip install numpy scipy scikit-learn
    python3 revision_r2/r2_tables.py            # all sections (~10 min)
    python3 revision_r2/r2_tables.py --quick    # fewer bootstrap resamples, for a fast check

Conventions are those of notebook_src.py: a temperature is fitted per run by NLL on the calibration split
and applied to the evaluation split; per-seed metrics are averaged over seeds; flip consistency and the
bootstrap intervals use predictions averaged over seeds; eval_swap is already mirrored back.
The CONTROL section reproduces published numbers first; it must print OK.
"""
import argparse, glob, os, sys
import numpy as np
from sklearn.metrics import log_loss as skll
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, PRED, labels, norm as nm, apply_T as aT, fit_T as fT

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); A = ap.parse_args()
B = 1000 if A.quick else 10000
BH = 500 if A.quick else 4000
YE, YC, YM = labels()
RNG = np.random.RandomState(2024); n = len(YE)
_cache = {}


def runs(pattern):
    """{seed: dict(c, w, mc, mw, T, u)}: calibrated eval, mirrored swap, MT-Bench probabilities."""
    if pattern in _cache:
        return _cache[pattern]
    out = {}
    for f in sorted(glob.glob(os.path.join(PRED, pattern))):
        z = np.load(f); T = fT(nm(z["calib_orig"]), YC); s = int(f.rsplit("__s", 1)[1][:-4])
        out[s] = dict(c=aT(nm(z["eval_orig"]), T), w=aT(nm(z["eval_swap"]), T), T=T,
                      mc=aT(nm(z["mtbench_orig"]), T), mw=aT(nm(z["mtbench_swap"]), T),
                      u=skll(YE, nm(z["eval_orig"]), labels=[0, 1, 2]))
    _cache[pattern] = out
    return out


LL = lambda p, y=YE: skll(y, nm(p), labels=[0, 1, 2])
AC = lambda p, y=YE: 100 * (nm(p).argmax(1) == y).mean()
avg = lambda R, k="c": nm(np.mean([r[k] for r in R.values()], 0))
flip = lambda R, a="c", b="w": (avg(R, a).argmax(1) == avg(R, b).argmax(1)).mean()
merge = lambda *ps: {k: v for p in ps for k, v in runs(p).items()}
sd = lambda x: np.std(x, ddof=1) if len(x) > 1 else 0.0


def row(name, R):
    L = [LL(r["c"]) for r in R.values()]; Acc = [AC(r["c"]) for r in R.values()]
    print(f"  {name:34s} n={len(R)}  LL {np.mean(L):.4f}±{sd(L):.4f}  Acc {np.mean(Acc):.2f}±{sd(Acc):.2f}  "
          f"flip {flip(R):.4f}  T {np.mean([r['T'] for r in R.values()]):.3f}  uncal {np.mean([r['u'] for r in R.values()]):.4f}")


def boot(Ra, Rb):
    pa, pb = avg(Ra), avg(Rb)
    d = np.array([skll(YE[ix], pa[ix], labels=[0, 1, 2]) - skll(YE[ix], pb[ix], labels=[0, 1, 2])
                  for ix in (RNG.randint(0, n, n) for _ in range(B))])
    p = max(1 / B, min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return LL(pa) - LL(pb), np.percentile(d, [2.5, 97.5]), p


def hier(Ra, Rb):
    Xa, Xb = [r["c"] for r in Ra.values()], [r["c"] for r in Rb.values()]; d = []
    for _ in range(BH):
        sa, sb, ix = RNG.randint(0, len(Xa), len(Xa)), RNG.randint(0, len(Xb), len(Xb)), RNG.randint(0, n, n)
        d.append(skll(YE[ix], np.mean([Xa[j] for j in sa], 0)[ix], labels=[0, 1, 2]) -
                 skll(YE[ix], np.mean([Xb[j] for j in sb], 0)[ix], labels=[0, 1, 2]))
    return np.percentile(d, [2.5, 97.5])


def paired(Ra, Rb):
    ks = sorted(set(Ra) & set(Rb)); a = [LL(Ra[k]["c"]) for k in ks]; b = [LL(Rb[k]["c"]) for k in ks]
    return np.mean(np.subtract(a, b)), stats.ttest_rel(a, b).pvalue, sum(x < y for x, y in zip(a, b)), len(ks)


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1, run)
    return adj


def cmp(name, Ra, Rb, h=True):
    d, ci, p = boot(Ra, Rb)
    extra = ""
    if h:
        hc = hier(Ra, Rb); extra = f"  hier [{hc[0]:+.4f},{hc[1]:+.4f}]"
    pm = paired(Ra, Rb) if set(Ra) & set(Rb) else None
    ptxt = f"  paired dLL {pm[0]:+.4f} p={pm[1]:.3f} better {pm[2]}/{pm[3]}" if pm and pm[3] > 1 else ""
    print(f"  {name:34s} dLL {d:+.4f} CI [{ci[0]:+.4f},{ci[1]:+.4f}] boot-p {p:.4f}{extra}{ptxt}")
    return p


X = "__deberta_v3_extra_small_en__n12000__e3__s*.npz"
base3, full3 = runs("A__noaug_nosiam" + X), runs("A__swapaug_siam" + X)
print("== CONTROL (published: baseline 1.0423, full 1.0384, flip 0.8245 / 0.9200)")
ok = (abs(np.mean([LL(r["c"]) for r in base3.values()]) - 1.0423) < 5e-4 and
      abs(np.mean([LL(r["c"]) for r in full3.values()]) - 1.0384) < 5e-4 and
      abs(flip(base3) - 0.8245) < 5e-4 and abs(flip(full3) - 0.9200) < 5e-4)
print("  CONTROL", "OK" if ok else "FAIL -- do not trust the numbers below")

print("\n== Table 3: comparisons vs baseline with Holm correction; complete model vs single components")
cells = {k: runs(f"A__{k}" + X) for k in ["noaug_siam", "dupaug_nosiam", "swapaug_nosiam", "swapaug_siam"]}
ps = [cmp(f"{k} - baseline", cells[k], base3, h=False) for k in cells]
print("  Holm-adjusted:", {k: round(float(v), 3) for k, v in zip(cells, holm(np.array(ps)))})
cmp("full - swap only", full3, cells["swapaug_nosiam"], h=False)
cmp("full - diff fusion only", full3, cells["noaug_siam"], h=False)

print("\n== Ablation (component removed - full) with Holm over 3; clean swap control (dup aug + diff fusion)")
dupS = runs("F__dupaug_siam" + X); nomt = runs("B__full_nomultiturn" + X)
ps = [cmp("swap (vs dup+diff fusion)", dupS, full3, h=False),
      cmp("difference fusion", cells["swapaug_nosiam"], full3, h=False),
      cmp("multi-turn", nomt, full3, h=False)]
print("  Holm-adjusted:", np.round(holm(np.array(ps)), 3), "| flip dup+diff fusion", round(flip(dupS), 4), "full", round(flip(full3), 4))

print("\n== Step-matched baseline, seed extension (7 seeds), training length x calibration")
b6 = runs("F__noaug_nosiam_e6__deberta_v3_extra_small_en__n12000__e6__s*.npz"); row("baseline 6 epochs", b6)
for k in ["noaug_nosiam", "dupaug_nosiam", "swapaug_nosiam", "swapaug_siam"]:
    row(f"{k} 3 epochs", runs(f"A__{k}" + X))
cmp("full - baseline 6 ep", full3, b6)
base7, full7 = merge("A__noaug_nosiam" + X, "F__noaug_nosiam" + X), merge("A__swapaug_siam" + X, "F__swapaug_siam" + X)
row("baseline 7 seeds", base7); row("full 7 seeds", full7); cmp("full - baseline (7 seeds)", full7, base7)
ks = sorted(full7)
print(f"  accuracy 7 seeds: paired p={stats.ttest_rel([AC(full7[k]['c']) for k in ks], [AC(base7[k]['c']) for k in ks]).pvalue:.3f}")

print("\n== Hardware control: original seeds re-run on the H100 (block I) vs the T4 runs (block A)")
for a, i in [("A__noaug_nosiam", "I__envctl_noaug_nosiam"), ("A__swapaug_siam", "I__envctl_swapaug_siam")]:
    Ra, Ri = runs(a + X), runs(i + X); ks = sorted(Ra)
    print(f"  {a[3:]:16s} T4 {np.mean([LL(Ra[k]['c']) for k in ks]):.4f}  H100 {np.mean([LL(Ri[k]['c']) for k in ks]):.4f}  "
          f"max |diff| {max(abs(LL(Ri[k]['c']) - LL(Ra[k]['c'])) for k in ks):.4f}  "
          f"paired p={stats.ttest_rel([LL(Ri[k]['c']) for k in ks], [LL(Ra[k]['c']) for k in ks]).pvalue:.3f}")

print("\n== Symmetric-by-construction head (block J), 7 seeds")
btn, bts = runs("J__bt_noaug" + X), runs("J__bt_swapaug" + X)
for nme, R in [("baseline", base7), ("full (diff fusion + swap)", full7), ("symmetric head, no aug", btn), ("symmetric head + swap", bts)]:
    row(nme, R); print(f"  {'':34s} MT-Bench acc {AC(avg(R, 'mc'), YM):.2f} flip {flip(R, 'mc', 'mw'):.4f}")
for nme, a, b in [("sym no-aug - baseline", btn, base7), ("sym no-aug - full", btn, full7),
                  ("sym+swap - baseline", bts, base7), ("sym+swap - full", bts, full7), ("sym+swap - sym no-aug", bts, btn)]:
    cmp(nme, a, b)

print("\n== Backbones: best development epoch (block G) vs final epoch (block C)")
for p in ["deberta_v3_extra_small_en", "bert_base_en_uncased", "roberta_base_en", "deberta_v3_small_en"]:
    row(f"G best-epoch {p}", runs(f"G__archbest_{p}__{p}__n5000__e3__s*.npz"))
    row(f"C final-epoch {p}", runs(f"C__arch_{p}__{p}__n5000__e3__s*.npz"))

print("\n== Full scale: 44,477 rows, sequence length 512")
Y = "__deberta_v3_extra_small_en__n44477__e3__s*.npz"
b5, f5, k5 = runs("H__full512_noaug_nosiam" + Y), runs("H__full512_swapaug_siam" + Y), runs("K__bt512_swapaug_full" + Y)
row("baseline 512", b5); row("full 512", f5); row("symmetric head + swap 512", k5)
cmp("full - baseline (512)", f5, b5, h=False)

print("\n== MT-Bench position transfer (3-seed models, as in the paper)")
for nme, R in [("baseline", base3), ("full", full3)]:
    pa = avg(R, "mc").argmax(1)
    print(f"  {nme:10s} flip {flip(R, 'mc', 'mw'):.4f}  Acc|A {100*(pa[YM==0]==0).mean():.1f}  Acc|B {100*(pa[YM==1]==1).mean():.1f}")

print("\n== 3-seed hierarchical bootstrap (seeds resampled jointly across cells): abstract, Sec 4.2, 5.2")
R2 = np.random.RandomState(12345); S3 = [42, 1337, 2024]
P3 = {k: [runs(f"A__{k}" + X)[s]["c"] for s in S3] for k in ["noaug_nosiam", "noaug_siam", "swapaug_nosiam", "swapaug_siam"]}
def hb(fn, Bn):
    out = []
    for _ in range(Bn):
        si = R2.randint(0, 3, 3); ix = R2.randint(0, n, n); out.append(fn(si, ix))
    return np.array(out)
cell = lambda k, si, ix: skll(YE[ix], np.mean([P3[k][j] for j in si], 0)[ix], labels=[0, 1, 2])
d_main = hb(lambda si, ix: cell("swapaug_siam", si, ix) - cell("noaug_nosiam", si, ix), B)
d_int = hb(lambda si, ix: (cell("swapaug_siam", si, ix) - cell("noaug_nosiam", si, ix))
           - ((cell("swapaug_nosiam", si, ix) - cell("noaug_nosiam", si, ix))
              + (cell("noaug_siam", si, ix) - cell("noaug_nosiam", si, ix))), B)
print(f"  full - baseline   hier CI [{np.percentile(d_main, 2.5):+.4f},{np.percentile(d_main, 97.5):+.4f}]")
print(f"  interaction       hier CI [{np.percentile(d_int, 2.5):+.4f},{np.percentile(d_int, 97.5):+.4f}]")

print("\n== Near-duplicate prompts (cosine >= 0.90 to a training prompt; mask built by overlap.py)")
M = np.load(os.path.join(HERE, "neardup_mask_12k.npy"))
for nme, R in [("baseline", base3), ("full", full3)]:
    pc, pw = avg(R), avg(R, "w"); f = lambda m: (pc[m].argmax(1) == pw[m].argmax(1)).mean()
    print(f"  {nme:9s} overlap({M.sum()}): LL {LL(pc[M], YE[M]):.4f} acc {AC(pc[M], YE[M]):.2f} flip {f(M):.4f} | "
          f"clean: LL {LL(pc[~M], YE[~M]):.4f} acc {AC(pc[~M], YE[~M]):.2f} flip {f(~M):.4f}")
R3 = np.random.RandomState(3); idx = np.where(~M)[0]; pf, pb = avg(full3), avg(base3)
d = [skll(YE[ix], pf[ix], labels=[0, 1, 2]) - skll(YE[ix], pb[ix], labels=[0, 1, 2])
     for ix in (R3.choice(idx, len(idx)) for _ in range(B // 2))]
print(f"  full - baseline on clean subset: {LL(pf[~M], YE[~M]) - LL(pb[~M], YE[~M]):+.4f} "
      f"CI [{np.percentile(d, 2.5):+.4f},{np.percentile(d, 97.5):+.4f}]")
