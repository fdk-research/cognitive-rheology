"""Audit defect 7: real data were detrended (block means removed) but the simulated nulls were not.
Redo the nulls WITH the same detrending, so the comparison is like-for-like.
  BAILON: 14-day block means removed from simulated series before fitting (one-scale and
          Kossakowski two-scale truths), on the 33 core persons' real grids.
  JANG:   30-day block means removed from simulated series (tau 50 h; 2 h + 50 h), 15 real grids.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
pass  # path handled below
rng = np.random.default_rng(347)

# ---------- BAILON
src = open(f"{_HERE}/twoscale_f.py").read()
exec(src[src.index("def kal_joint"):src.index("def person_grid")]); exec(src[src.index("def sim_joint"):src.index("pids = [p for p")])
d = pd.read_csv(f"{DATA}/BAILON_2020/0018_bailon_ts.tsv", sep="\t")
d["t"] = pd.to_datetime(d.timestamp_answer, errors="coerce", utc=True)
d = d.dropna(subset=["t","valence","arousal"]).sort_values(["id","t"]); d["h"] = (d.t - d.t.min()).dt.total_seconds()/3600.0
def bgrid(pid):
    g = d[d.id == pid].drop_duplicates("h")
    if len(g) < 200 or (g.h.max()-g.h.min()) < 45*24: return None
    return g.h.values
def detrend_blocks(Y, t, block_h):
    blk = ((t - t.min()) // block_h).astype(int); Z = Y.copy()
    for b in np.unique(blk):
        m = blk == b; Z[:, m] = Z[:, m] - Z[:, m].mean(axis=1, keepdims=True)
    return (Z - Z.mean(1, keepdims=True))/(Z.std(1, keepdims=True)+1e-9)
pids = [p for p in d.id.unique() if bgrid(p) is not None]
print(f"=== BAILON, {len(pids)} core persons, nulls DETRENDED (14-day blocks) like the real data")
for label, comps in (("ONE-SCALE 10 h", [(10.0, 1.0)]), ("KOSSAKOWSKI 2 + 30 h (0.36)", [(2.0, np.sqrt(.64)), (30.0, np.sqrt(.36))])):
    gains = []
    for pid in pids:
        t = bgrid(pid); g = np.diff(t)
        Ys = sim_joint(2, g, comps, 0.7, rng); Ys = detrend_blocks(Ys, t, 14*24)
        l1, _ = fit1(Ys, g); l2, *_ = fit2(Ys, g); gains.append(l2-l1)
    gains = np.array(gains)
    print(f"  {label:28s} gain > 3: {(gains>3).sum():2d}/{len(pids)} | median {np.median(gains):.1f}   [raw-null earlier: {'0/33' if 'ONE' in label else '7/33'}]")
print("  real detrended: 6/33, median 0.2")

# ---------- JANG
src = open(f"{_HERE}/jang_slow.py").read()
exec(src[src.index("def kal_joint"):src.index("def grid(")]); exec(src[src.index("def sim("):src.index("pids = [p for p")])
x = pd.read_excel(f"{DATA}/JANG/Emotion Diary.xlsx"); x.columns = [str(c).strip() for c in x.columns]
idc = [c for c in x.columns if "key" in c.lower()][0]; items = [c for c in x.columns if c not in (idc, "Date")]
x["Date"] = pd.to_datetime(x["Date"], errors="coerce"); x = x.dropna(subset=["Date"])
for c in items: x[c] = pd.to_numeric(x[c], errors="coerce")
x = x.groupby([idc, "Date"], as_index=False)[items].mean()
grids = []
for pid, g in x.groupby(idc):
    g = g.sort_values("Date").dropna(subset=items)
    if len(g) >= 120: grids.append(g["Date"].values.astype("datetime64[h]").astype(float))
grids = grids[:15]
print(f"\n=== JANG, 15 real daily grids, nulls DETRENDED (30-day blocks)")
for label, comps in (("tau 50 h", [(50.0, 1.0)]), ("2 h + 50 h (0.35)", [(2.0, np.sqrt(.65)), (50.0, np.sqrt(.35))])):
    taus, oms = [], []
    for t in grids:
        g = np.diff(t); Ys = sim(6, g, comps, 0.7, rng); Ys = detrend_blocks(Ys, t, 30*24)
        tau, om, _ = fit(Ys, g); taus.append(tau); oms.append(om)
    print(f"  {label:20s} tau median {np.median(taus):5.1f} h (IQR {np.percentile(taus,25):.0f}-{np.percentile(taus,75):.0f}) | omega {np.median(oms):.2f}   [raw-null earlier: {'45.5' if '50 h' == label[-4:] else '43.5'} h]")
print("  real detrended: tau 23.3 h, omega 0.64")
