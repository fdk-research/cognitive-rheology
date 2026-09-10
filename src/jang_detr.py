"""JANG follow-up: months-long records can carry life drift that a slow OU impersonates
(as the taper did in Kossakowski). Remove each person's 30-day block means per item and refit."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
src = open(f"{_HERE}/jang_slow.py").read()
exec(src[:src.index("pids = [p for p")])            # data x, items, idc, kal_joint, fit, grid, sim
def grid_d(pid, half=None):
    g = x[x[idc] == pid].sort_values("Date").dropna(subset=items).copy()
    if len(g) < 40: return None, None
    g["blk"] = ((g["Date"] - g["Date"].min()).dt.days // 30)
    for c in items: g[c] = g[c] - g.groupby("blk")[c].transform("mean")
    if half == 1: g = g.iloc[:len(g)//2]
    if half == 2: g = g.iloc[len(g)//2:]
    Y = g[items].values.T.astype(float); Y = (Y - Y.mean(1, keepdims=True))/(Y.std(1, keepdims=True)+1e-9)
    return Y, np.diff(g["Date"].values.astype("datetime64[h]").astype(float))
pids = [p for p in x[idc].unique() if grid_d(p)[0] is not None and grid_d(p)[0].shape[1] >= 120]
raw = pd.read_csv(f"{_HERE}/jang_slow.csv").set_index("id")
rows = []
for pid in pids:
    Y, g = grid_d(pid); t, om, _ = fit(Y, g)
    Y1, g1 = grid_d(pid, 1); Y2, g2 = grid_d(pid, 2)
    rows.append(dict(id=pid, tau=t, omega=om, t1=fit(Y1, g1)[0], t2=fit(Y2, g2)[0]))
R = pd.DataFrame(rows)
h = R.dropna(); r = np.corrcoef(np.log(h.t1), np.log(h.t2))[0,1]
print(f"DETRENDED (30-day block means removed), {len(R)} persons")
print(f"  tau median {R.tau.median():.1f} h ({R.tau.median()/24:.1f} d), IQR {R.tau.quantile(.25):.0f}-{R.tau.quantile(.75):.0f} h  [raw: {raw.tau.median():.1f} h, IQR {raw.tau.quantile(.25):.0f}-{raw.tau.quantile(.75):.0f}]")
print(f"  omega median {R.omega.median():.2f}  [raw {raw.omega.median():.2f}]")
print(f"  test-retest r = {r:+.3f} (n={len(h)}), Spearman-Brown {2*r/(1+r):+.3f}  [raw +0.395 / +0.567]")
print(f"  persons with tau > 240 h (10 d): {(R.tau > 240).sum()}  [raw {(raw.tau > 240).sum()}]")
