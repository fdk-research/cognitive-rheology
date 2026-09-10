"""NEPAL 2024: 220 persons, daily for up to 441 days -- the slow scale as a POPULATION property.

Daily sampling is blind to the ~2 h scale; the object is the ~1-day scale. Per person, one OU +
error fitted jointly over the affect items (standardised, complete days), 30-day block means
removed. Nulls on the real daily grids (tau 50 h; 2 h + 50 h; 12 h with its omega = 1 flag).
Then: the distribution of tau, its test-retest between the first and second half of each person's
record (many months apart), a permutation null for that test-retest, and the disattenuated spread.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
pass  # path handled below
src = open(f"{_HERE}/jang_slow.py").read()
exec(src[src.index("def kal_joint"):src.index("def grid(")])             # kal_joint, fit
exec(src[src.index("def sim("):src.index("pids = [p for p")])            # sim
rng = np.random.default_rng(181)
d = pd.read_csv(f"{DATA}/NEPAL_2024/0040_nepal_ts.tsv", sep="\t")
d["Date"] = pd.to_datetime(d.date, errors="coerce"); d = d.dropna(subset=["Date"])
CAND = ["affect", "nervous", "worrying", "depressed", "anhedonia", "stressed", "feel_good", "social_level"]
items = [c for c in CAND if c in d.columns and pd.to_numeric(d[c], errors="coerce").notna().mean() > 0.5]
for c in items: d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.groupby(["id", "Date"], as_index=False)[items].mean()
print(f"{d.id.nunique()} persons, items {items}, {len(d)} person-days")


def grid(pid, half=None):
    g = d[d.id == pid].sort_values("Date").dropna(subset=items).copy()
    if len(g) < 120: return None, None
    g["blk"] = ((g["Date"] - g["Date"].min()).dt.days // 30)
    for c in items: g[c] = g[c] - g.groupby("blk")[c].transform("mean")
    if half == 1: g = g.iloc[:len(g)//2]
    if half == 2: g = g.iloc[len(g)//2:]
    Y = g[items].values.T.astype(float); Y = (Y - Y.mean(1, keepdims=True))/(Y.std(1, keepdims=True)+1e-9)
    return Y, np.diff(g["Date"].values.astype("datetime64[h]").astype(float))


pids = [p for p in d.id.unique() if grid(p)[0] is not None]
print(f"{len(pids)} persons with >= 120 complete days; median days {int(np.median([grid(p)[0].shape[1] for p in pids]))}\n")
print("=== NULLS on 15 real daily grids")
for label, comps in (("tau 50 h", [(50.0, 1.0)]), ("2 h + 50 h (0.35)", [(2.0, np.sqrt(.65)), (50.0, np.sqrt(.35))]), ("tau 12 h (below a day)", [(12.0, 1.0)])):
    taus, oms = [], []
    for pid in pids[:15]:
        Y, g = grid(pid); t, om, _ = fit(sim(Y.shape[0], g, comps, 0.7, rng), g); taus.append(t); oms.append(om)
    print(f"  {label:24s} tau median {np.median(taus):6.1f} h (IQR {np.percentile(taus,25):.0f}-{np.percentile(taus,75):.0f}) | omega median {np.median(oms):.2f}", flush=True)

print("\n=== REAL")
rows = []
for pid in pids:
    Y, g = grid(pid); t, om, _ = fit(Y, g)
    Y1, g1 = grid(pid, 1); Y2, g2 = grid(pid, 2)
    rows.append(dict(id=pid, days=Y.shape[1], tau=t, omega=om, t1=fit(Y1, g1)[0] if Y1 is not None else np.nan, t2=fit(Y2, g2)[0] if Y2 is not None else np.nan))
R = pd.DataFrame(rows); R.to_csv(f"{_HERE}/nepal_slow.csv", index=False)
print(f"  tau median {R.tau.median():.1f} h ({R.tau.median()/24:.1f} d), IQR {R.tau.quantile(.25):.0f}-{R.tau.quantile(.75):.0f} h | omega median {R.omega.median():.2f} | omega > 0.95 (unidentified): {(R.omega > .95).sum()}")
h = R.dropna(subset=["t1", "t2"]); h = h[(h.omega < .95)]
r = np.corrcoef(np.log(h.t1), np.log(h.t2))[0,1]
null = [np.corrcoef(np.log(h.t1), np.log(rng.permutation(h.t2.values)))[0,1] for _ in range(2000)]
print(f"  TEST-RETEST first vs second half: r = {r:+.3f} (n={len(h)}), Spearman-Brown {2*r/(1+r):+.3f} | permutation null {np.mean(null):+.3f} +/- {np.std(null):.3f}, p = {np.mean(np.array(null) >= r):.4f}")
print(f"  spread 10th-90th: x{np.exp(2*1.2816*np.log(h.tau).std()):.1f} observed, x{np.exp(2*1.2816*np.log(h.tau).std()*np.sqrt(max(r,0))):.1f} disattenuated")
