#!/usr/bin/env python3
"""Fig5: row-normalised confusion matrix of the complete model (calibrated, averaged over three seeds), 300 dpi.
    python3 revision_r2/make_fig5.py <output.png>"""
import glob, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PRED, labels, norm, apply_T, fit_T

YE, YC, _ = labels()
P = []
for f in sorted(glob.glob(os.path.join(PRED, "A__swapaug_siam__deberta_v3_extra_small_en__n12000__e3__s*.npz"))):
    z = np.load(f); P.append(apply_T(norm(z["eval_orig"]), fit_T(norm(z["calib_orig"]), YC)))
assert len(P) == 3, len(P)
cm = confusion_matrix(YE, norm(np.mean(P, 0)).argmax(1)); cmn = cm / cm.sum(1, keepdims=True)
print(np.round(cmn, 3))
fig, ax = plt.subplots(figsize=(4.6, 4))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=cmn.max())
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > cmn.max() * .6 else "black")
names = ["Slot A wins", "Slot B wins", "Tie"]
ax.set_xticks(range(3), names); ax.set_yticks(range(3), names)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
plt.colorbar(im, fraction=.046); plt.tight_layout(); plt.savefig(sys.argv[1], dpi=300)
