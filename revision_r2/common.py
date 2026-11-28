"""Shared helpers for the second-revision analyses: the paper's exact split, labels and calibration."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PRED = os.path.join(ROOT, "predictions")
SPLIT_SEED = 20260101
EPS = 1e-7


def parse_list(x):
    """Same parser as notebook_src.py (string-encoded JSON lists); returns a list of strings."""
    import pandas as pd
    if pd.isna(x):
        return [""]
    s = str(x)
    for fix in (lambda t: t.replace("null", '""'), lambda t: t.replace("null", '""').replace("\\/", "/")):
        try:
            v = json.loads(fix(s))
            return [str(e) for e in v] if isinstance(v, list) and v else [str(v)]
        except Exception:
            pass
    return [s]


def load_splits(data_dir):
    """Reproduce notebook_src.py's leakage-free partition exactly. Returns (raw, eval_df, calib_df, train_pool)."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    raw = pd.read_csv(os.path.join(data_dir, "train.csv"))
    P, A, B = (raw[c].map(parse_list) for c in ("prompt", "response_a", "response_b"))
    raw["n_turns"] = [min(len(p), len(a), len(b)) for p, a, b in zip(P, A, B)]
    raw["prompt_list"], raw["resp_a_list"], raw["resp_b_list"] = P, A, B
    raw = raw[raw.n_turns > 0].reset_index(drop=True)
    raw["label"] = raw[["winner_model_a", "winner_model_b", "winner_tie"]].values.argmax(1)
    rest, ev = train_test_split(raw, test_size=8000, stratify=raw.label, random_state=SPLIT_SEED)
    rest, ca = train_test_split(rest, test_size=3000, stratify=rest.label, random_state=SPLIT_SEED)
    tp, _dev = train_test_split(rest, test_size=2000, stratify=rest.label, random_state=SPLIT_SEED)
    tp = tp.sample(frac=1.0, random_state=SPLIT_SEED).reset_index(drop=True)
    return raw, ev.reset_index(drop=True), ca.reset_index(drop=True), tp


def mtbench_labels(data_dir):
    """MT-Bench labels in the row order used by notebook_src.py."""
    import pandas as pd
    mt = pd.read_parquet(os.path.join(data_dir, "mt_bench_human_judgments.parquet"))
    def turns(conv, role):
        out = []
        for t in (conv if conv is not None else []):
            if hasattr(t, "get") and str(t.get("role", "")) == role:
                out.append(str(t.get("content", "")))
        return out
    y = []
    for _, r in mt.iterrows():
        ca, cb = r.get("conversation_a"), r.get("conversation_b")
        p, ra, rb = turns(ca, "user"), turns(ca, "assistant"), turns(cb, "assistant")
        w = str(r.get("winner", "")).lower()
        lab = 0 if w == "model_a" else 1 if w == "model_b" else 2 if "tie" in w else -1
        if lab >= 0 and p and ra and rb:
            y.append(lab)
    return np.array(y, dtype=np.int16)


def labels():
    z = np.load(os.path.join(HERE, "frozen_labels.npz"))
    return z["Y_EVAL"].astype(int), z["Y_CALIB"].astype(int), z["Y_MTBENCH"].astype(int)


def norm(p):
    p = np.clip(np.asarray(p, "float64"), EPS, 1)
    return p / p.sum(1, keepdims=True)


def apply_T(p, T):
    z = np.log(np.clip(p, EPS, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_T(p, y):
    from scipy.optimize import minimize
    from sklearn.metrics import log_loss
    f = lambda t: log_loss(y, np.clip(apply_T(p, np.exp(t[0])), EPS, 1), labels=[0, 1, 2])
    return float(np.exp(minimize(f, [0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-6}).x[0]))
