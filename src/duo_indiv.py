"""PART D -- does an INDIVIDUAL forgetting rate exist in memory, tested without item leakage?

Retention in Duolingo decays as a straight line in log(delay), not exponentially, so the
individual quantity is a SLOPE per e-fold of delay rather than a tau. Per subject, the items are
split into two DISJOINT halves; the slope is fitted on each half with practice and past accuracy
as covariates; the two slopes are correlated across subjects. Items never cross the split, so
serial dependence within an item cannot inflate the agreement.

The null is the same split applied after shuffling delays within subject, which destroys any
delay effect while keeping every subject's items, counts and base rate.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import numpy as np, pandas as pd
RNG = np.random.default_rng(51)
d = pd.read_csv(f"{DATA}/Duolingo/duolingo_traces_subset.csv")
d = d[d.delta_s >= 100].copy()
d["y"] = (d.p_recall >= .999).astype(float)
d["ld"] = np.log(d.delta_s); d["lh"] = np.log(d.history_seen.clip(lower=1))
d["acc"] = d.history_correct / d.history_seen.clip(lower=1)


def slope(q):
    """log-odds slope on log delay, with practice and accuracy held; ridge-stabilised."""
    if len(q) < 60 or q.y.nunique() < 2: return np.nan
    X = np.c_[np.ones(len(q)), q.lh.values, q.acc.values, q.ld.values]; y = q.y.values
    b = np.zeros(4)
    for _ in range(30):
        p = 1/(1+np.exp(-X@b)); W = np.clip(p*(1-p), 1e-6, None)
        b += np.linalg.solve((X*W[:,None]).T@X + 1e-2*np.eye(4), X.T@(y-p))
    return b[3] if abs(b[3]) < 5 else np.nan


def split_reliability(frame, shuffle=False):
    a, b = [], []
    for sid, q in frame.groupby("subject"):
        items = q.item.unique()
        if len(items) < 20: continue
        RNG.shuffle(items); h = len(items)//2
        A, B = q[q.item.isin(items[:h])], q[q.item.isin(items[h:])]
        if shuffle:
            A = A.assign(ld=RNG.permutation(A.ld.values)); B = B.assign(ld=RNG.permutation(B.ld.values))
        sa, sb = slope(A), slope(B)
        if np.isfinite(sa) and np.isfinite(sb): a.append(sa); b.append(sb)
    r = np.corrcoef(a, b)[0,1]
    return r, 2*r/(1+r), len(a), np.median(a)


r, sbr, n, med = split_reliability(d)
r0, sb0, n0, _ = split_reliability(d, shuffle=True)
print(f"subjects with >= 20 items: {n}")
print(f"individual forgetting slope, disjoint-item split-half: r = {r:+.3f} -> Spearman-Brown {sbr:+.3f}")
print(f"  median slope {med:+.3f} logit per e-fold of delay (negative = forgetting)")
print(f"NULL, delays shuffled within subject:                 r = {r0:+.3f} -> {sb0:+.3f}  (n={n0})")
print("  -> " + ("an individual forgetting rate EXISTS" if sbr > 0.3 and sbr > sb0 + 0.15
      else "no reproducible individual forgetting rate at this depth"))
