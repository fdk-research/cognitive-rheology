"""Two follow-ups the first run demands.

MATCHED NULL. The 7 h + 30 h truth was too close to separate (ratio 4); the real fits separate
by 15. Simulate what was actually found -- 2 h + 31 h, slow share 0.36 -- on the real grids, and
read the gain and the recovery. This is the power the test really has against the real signal.

DRIFT CHECK. Four items return a slow scale of 180-780 h. The record spans a five-phase
medication taper; a slow OU can impersonate that trend. Remove each phase's mean per item and
refit both models. A slow component that survives detrending is a relaxation; one that collapses
was the taper.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize   # the extracted fit1/fit2 need it
pass  # path handled below
src = open(f"{_HERE}/twoscale_k.py").read()
exec(src[src.index("def kal("):src.index("K = pd.read_csv")])          # kal, fit1, fit2, sim
from kossa_omega import ITEMS
rng = np.random.default_rng(137)
K = pd.read_csv(f"{DATA}/Kossakowski/ESMdata.csv")
ts = pd.to_datetime(K.date+" "+K.resptime_s, format="%d/%m/%y %H:%M:%S", errors="coerce")
K = K[ts.notna()].copy(); K["h"] = (ts[ts.notna()]-ts.min()).dt.total_seconds()/3600.0
K = K.sort_values("h").reset_index(drop=True)

print("=== MATCHED NULL: truth 2 h + 31 h, slow share 0.36, on 8 real grids")
gains, tfs, tss, shs = [], [], [], []
for it in ITEMS[:8]:
    s = K[["h", it]].dropna(); t = s.h.values
    v = sim(t, [(2.0, np.sqrt(.64)), (31.0, np.sqrt(.36))], 0.8, rng)
    l1, _ = fit1(t, v); l2, tf, tsl, sh = fit2(t, v)
    gains.append(l2-l1); tfs.append(tf); tss.append(tsl); shs.append(sh)
print(f"  Delta logL median {np.median(gains):.1f} (range {min(gains):.1f}-{max(gains):.1f}) | "
      f"tau_fast {np.median(tfs):.1f} h, tau_slow {np.median(tss):.1f} h, slow share {np.median(shs):.2f}")
print("  real data gave: median gain ~7, tau_fast 1.9, tau_slow 30.8, share 0.36")

print("\n=== DRIFT CHECK: phase means removed, real data, 20 items")
print(f"{'item':14s} {'tau_slow raw':>13s} {'tau_slow detr':>14s} {'gain raw':>9s} {'gain detr':>10s}")
raw = pd.read_csv(f"{_HERE}/twoscale_k.csv").set_index("item")
rows = []
for it in ITEMS:
    s = K[["h", "phase", it]].dropna(); t = s.h.values
    v = s[it].values.astype(float) - s.groupby("phase")[it].transform("mean").values
    l1, t1 = fit1(t, v); l2, tf, tsl, sh = fit2(t, v)
    rows.append(dict(item=it, tau1=t1, tf=tf, ts=tsl, share=sh, gain=l2-l1))
    print(f"{it:14s} {raw.loc[it,'ts']:13.1f} {tsl:14.1f} {raw.loc[it,'gain']:9.1f} {l2-l1:10.1f}", flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{_HERE}/twoscale_k_detr.csv", index=False)
print(f"\ndetrended: two scales win in {(R.gain > 3).sum()}/20; medians tau_fast {R.tf.median():.1f} h, "
      f"tau_slow {R.ts.median():.1f} h, share {R.share.median():.2f}; items with tau_slow > 150 h: {(R.ts > 150).sum()} (raw: {(raw.ts > 150).sum()})")
