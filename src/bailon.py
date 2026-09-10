"""BAILON 2020 (CoVidAffect): the core persons -- >= 200 answers over >= 45 days at ~3.5 h --
put to the two-scale question. Two items only (valence, arousal on sliders), so the joint fit
pools just two series per person; what this design adds over FISCHER is SPAN (45-86 days).

Nulls on the real grids of the core persons: one scale (10 h); Kossakowski's process (2 h + 30 h,
0.36); a separable process (8 h + 60 h, 0.40). Then the real persons, raw and with 14-day block
means removed (a lockdown spring is not stationary).
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
pass  # path handled below
src = open(f"{_HERE}/twoscale_f.py").read()
exec(src[src.index("def kal_joint"):src.index("def person_grid")])        # kal_joint, fit1, fit2
exec(src[src.index("def sim_joint"):src.index("pids = [p for p")])        # sim_joint
rng = np.random.default_rng(173)
d = pd.read_csv(f"{DATA}/BAILON_2020/0018_bailon_ts.tsv", sep="\t")
d["t"] = pd.to_datetime(d.timestamp_answer, errors="coerce", utc=True)
d = d.dropna(subset=["t", "valence", "arousal"]).sort_values(["id", "t"])
d["h"] = (d.t - d.t.min()).dt.total_seconds()/3600.0
ITEMS = ["valence", "arousal"]


def grid(pid, detrend=False):
    g = d[d.id == pid].drop_duplicates("h").copy()
    if len(g) < 200 or (g.h.max()-g.h.min()) < 45*24: return None, None
    if detrend:
        g["blk"] = ((g.h - g.h.min()) // (14*24)).astype(int)
        for c in ITEMS: g[c] = g[c] - g.groupby("blk")[c].transform("mean")
    Y = g[ITEMS].values.T.astype(float); Y = (Y - Y.mean(1, keepdims=True))/(Y.std(1, keepdims=True)+1e-9)
    return Y, np.diff(g.h.values)


pids = [p for p in d.id.unique() if grid(p)[0] is not None]
spans = [(grid(p)[1].sum()/24, len(grid(p)[1])+1, np.median(grid(p)[1])) for p in pids]
print(f"{len(pids)} core persons | span median {np.median([s[0] for s in spans]):.0f} d, obs median {np.median([s[1] for s in spans]):.0f}, gap median {np.median([s[2] for s in spans]):.1f} h\n")

print("=== POWER on the core persons' real grids")
for label, comps in (("ONE-SCALE 10 h", [(10.0, 1.0)]), ("KOSSAKOWSKI 2 + 30 h (0.36)", [(2.0, np.sqrt(.64)), (30.0, np.sqrt(.36))]), ("SEPARABLE 8 + 60 h (0.40)", [(8.0, np.sqrt(.6)), (60.0, np.sqrt(.4))])):
    gains, t1s, tfs, tss = [], [], [], []
    for pid in pids:
        Y, g = grid(pid); Ys = sim_joint(2, g, comps, 0.7, rng)
        l1, t1 = fit1(Ys, g); l2, tf, tsl, sh = fit2(Ys, g); gains.append(l2-l1); t1s.append(t1); tfs.append(tf); tss.append(tsl)
    gains = np.array(gains)
    print(f"  {label:28s} gain > 3: {(gains > 3).sum():2d}/{len(pids)} | median {np.median(gains):4.1f} | one-scale tau {np.median(t1s):5.1f} h | two-scale {np.median(tfs):4.1f} / {np.median(tss):5.1f} h", flush=True)

for label, detr in (("REAL raw", False), ("REAL detrended (14-day blocks)", True)):
    rows = []
    for pid in pids:
        Y, g = grid(pid, detr); l1, t1 = fit1(Y, g); l2, tf, tsl, sh = fit2(Y, g)
        rows.append(dict(id=pid, tau1=t1, tf=tf, ts=tsl, share=sh, gain=l2-l1))
    R = pd.DataFrame(rows); W = R[R.gain > 3]
    print(f"\n=== {label}: gain > 3 in {len(W)}/{len(R)} (gain > 6: {(R.gain > 6).sum()}), median gain {R.gain.median():.1f}")
    print(f"  one-scale tau median {R.tau1.median():.1f} h | winners: tau_fast {W.tf.median():.1f} h, tau_slow {W.ts.median():.1f} h, slow share {W.share.median():.2f}")
    R.to_csv(f"{_HERE}/bailon_{'detr' if detr else 'raw'}.csv", index=False)
