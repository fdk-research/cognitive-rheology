"""Three things at once, all on validated estimators.

DECIMATION. Does the estimated tau depend on how often one asks? Kossakowski is thinned by
keeping every k-th record (interval 2 -> 4, 6, 8, 12 h); tau per item by ML and by variogram.
CONTROL: a series with KNOWN tau = 7 h on the same full times, thinned the same way. If the real
tau rises with the interval while the control stays flat, the person's dynamics carry slower
components that only show when the fast ones are undersampled; if both rise, it is the estimator.

CONVERGENCE WITHIN ONE PERSON. ML vs variogram on the 6 x 20 Kossakowski cells.

FISCHER variogram cells saved for the figure.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
from taulib import simulate_ou
from scipy.optimize import curve_fit   # the variogram needs it; a bare except hid its absence
from kossa_omega import fit_full, ITEMS as KITEMS
src = open(f"{_HERE}/vario2.py").read(); exec(src[src.index("def tau_vario2"):src.index("K = pd.read_csv")].replace("except Exception: return np.nan, np.nan","except (RuntimeError, ValueError): return np.nan, np.nan"))
rng = np.random.default_rng(113)
K = pd.read_csv(f"{DATA}/Kossakowski/ESMdata.csv")
ts = pd.to_datetime(K.date+" "+K.resptime_s, format="%d/%m/%y %H:%M:%S", errors="coerce")
K = K[ts.notna()].copy(); K["h"] = (ts[ts.notna()]-ts.min()).dt.total_seconds()/3600.0
K = K.sort_values("h").reset_index(drop=True)

print("=== DECIMATION, Kossakowski (median of 20 items)")
print(f"{'keep 1/k':>9s} {'interval h':>11s} {'tau ML real':>12s} {'tau vario real':>15s} {'tau ML ctrl':>12s} {'tau vario ctrl':>15s}")
ctrl = {it: simulate_ou(K[["h",it]].dropna().h.values, 7.0, 1.0, 0.8, rng) for it in KITEMS}
for k in (1, 2, 3, 4, 6):
    r_ml, r_v, c_ml, c_v, ivs = [], [], [], [], []
    for it in KITEMS:
        s = K[["h", it]].dropna().reset_index(drop=True); z = ctrl[it]
        idx = np.arange(0, len(s), k); t = s.h.values[idx]; v = s[it].values[idx].astype(float)
        ivs.append(np.median(np.diff(t)))
        a, _ = fit_full(t, v); b, _ = tau_vario2(t, v, max_gap=72.0*max(1, k/2))
        c, _ = fit_full(t, z[idx]); d_, _ = tau_vario2(t, z[idx], max_gap=72.0*max(1, k/2))
        r_ml.append(a); r_v.append(b); c_ml.append(c); c_v.append(d_)
    print(f"{k:9d} {np.median(ivs):11.1f} {np.nanmedian(r_ml):12.1f} {np.nanmedian(r_v):15.1f} "
          f"{np.nanmedian(c_ml):12.1f} {np.nanmedian(c_v):15.1f}")
print("  control generated with tau = 7.0 h on the full times")

print("\n=== CONVERGENCE within one person (6 blocks x 20 items)")
K["block"] = pd.qcut(K.h, 6, labels=False)
ML = pd.read_csv(f"{_HERE}/kossa_omega_cells.csv")
rows = []
for b in range(6):
    for it in KITEMS:
        s = K[K.block==b][["h",it]].dropna(); tv, ov = tau_vario2(s.h.values, s[it].values.astype(float))
        rows.append(dict(item=it, block=b, ltau_v=np.log(tv), omega_v=ov))
V = pd.DataFrame(rows); M = ML.merge(V, on=["item","block"]).dropna()
print(f"  cells (n={len(M)}): tau r = {np.corrcoef(M.ltau, M.ltau_v)[0,1]:+.2f}, omega r = {np.corrcoef(M.omega, M.omega_v)[0,1]:+.2f}")
I = M.groupby("item")[["ltau","ltau_v","omega","omega_v"]].mean()
print(f"  items (n=20): tau r = {np.corrcoef(I.ltau, I.ltau_v)[0,1]:+.2f}, omega r = {np.corrcoef(I.omega, I.omega_v)[0,1]:+.2f}")
Bk = M.groupby("block")[["ltau","ltau_v"]].mean()
print(f"  blocks (n=6): tau r = {np.corrcoef(Bk.ltau, Bk.ltau_v)[0,1]:+.2f};  medians ML {np.exp(M.ltau.median()):.1f} h / vario {np.exp(M.ltau_v.median()):.1f} h")
M.to_csv(f"{_HERE}/kossa_both.csv", index=False)

# FISCHER variogram cells, saved for the figure
f = pd.read_csv(f"{DATA}/FISCHER/0033_fisher_ts.tsv", sep="\t")
tsf = pd.to_datetime(f.start, format="ISO8601", utc=True); f["h"] = (tsf-tsf.min()).dt.total_seconds()/3600.0
FM = pd.read_csv(f"{_HERE}/fischer_omega_cells.csv"); rows = []
for pid, g in f.groupby("id"):
    g = g.sort_values("h").drop_duplicates("h"); g["block"] = pd.qcut(g.h, 3, labels=False)
    for it in FM.item.unique():
        full = g[["h", it, "block"]].dropna()
        if len(full) < 45: continue
        for b in range(3):
            m = full.block.values == b; tv, ov = tau_vario2(full.h.values[m], full[it].values[m])
            rows.append(dict(id=pid, item=it, block=b, ltau_v=np.log(tv), omega_v=ov))
FM.merge(pd.DataFrame(rows), on=["id","item","block"]).to_csv(f"{_HERE}/fischer_both.csv", index=False)
print("\nsaved kossa_both.csv, fischer_both.csv")
