"""Audit defect 4: the Duolingo per-subject logistic fit had no convergence check. Re-run with a
step-size stopping rule and report the item-disjoint split-half only on CONVERGED subjects, with
the shuffled-delay null computed the same way."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import numpy as np, pandas as pd
rng = np.random.default_rng(311)
d = pd.read_csv(f"{DATA}/Duolingo/duolingo_traces_subset.csv")
d = d[d.delta_s >= 100].copy(); d["y"] = (d.p_recall >= .999).astype(float)
d["ld"] = np.log(d.delta_s); d["lh"] = np.log(d.history_seen.clip(lower=1)); d["acc"] = d.history_correct/d.history_seen.clip(lower=1)
def slope(q):
    if len(q) < 60 or q.y.nunique() < 2: return np.nan
    X = np.c_[np.ones(len(q)), q.lh.values, q.acc.values, q.ld.values]; y = q.y.values; b = np.zeros(4)
    for _ in range(100):
        p = 1/(1+np.exp(-X@b)); Wt = np.clip(p*(1-p), 1e-6, None)
        step = np.linalg.solve((X*Wt[:,None]).T@X + 1e-2*np.eye(4), X.T@(y-p)); b += step
        if np.abs(step).max() < 1e-6: return b[3] if abs(b[3]) < 5 else np.nan
    return np.nan                                    # not converged -> excluded, not used
def split(frame, shuffle):
    a, b = [], []
    for sid, q in frame.groupby("subject"):
        items = q.item.unique()
        if len(items) < 20: continue
        rng.shuffle(items); h = len(items)//2
        A, B = q[q.item.isin(items[:h])], q[q.item.isin(items[h:])]
        if shuffle: A = A.assign(ld=rng.permutation(A.ld.values)); B = B.assign(ld=rng.permutation(B.ld.values))
        sa, sb = slope(A), slope(B)
        if np.isfinite(sa) and np.isfinite(sb): a.append(sa); b.append(sb)
    r = np.corrcoef(a, b)[0,1]; return r, 2*r/(1+r), len(a)
r, sb, n = split(d, False); r0, sb0, n0 = split(d, True)
print(f"converged subjects only: real r = {r:+.3f} -> SB {sb:+.3f} (n={n}) | shuffled-delay null r = {r0:+.3f} -> {sb0:+.3f} (n={n0})")
