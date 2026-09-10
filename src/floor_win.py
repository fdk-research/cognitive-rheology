"""Windowed artefact floor: r(omega_hat, log tau_hat) from INDEPENDENT truths, with the same
admissibility window applied to the estimates as to the real FISCHER cells (0.85-6000 h)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
from kossa_omega import fit_full
from taulib import simulate_ou
rng = np.random.default_rng(331)
f = pd.read_csv(f"{DATA}/FISCHER/0033_fisher_ts.tsv", sep="\t")
ts = pd.to_datetime(f.start, format="ISO8601", utc=True); f["h"] = (ts - ts.min()).dt.total_seconds()/3600.0
grids = []
for pid, g in f.groupby("id"):
    g = g.sort_values("h").drop_duplicates("h"); g["block"] = pd.qcut(g.h, 3, labels=False)
    for b in range(3): grids.append(g.h.values[g.block.values == b])
est = []
for rep in range(4):
    for t in grids:
        if len(t) < 30: continue
        tau = float(np.exp(rng.normal(np.log(10.0), 0.8))); om = float(rng.uniform(0.25, 0.8))
        th, oh = fit_full(t, simulate_ou(t, tau, np.sqrt(om), np.sqrt(1-om), rng))
        if np.isfinite(th) and 0.85 < th < 6000: est.append((np.log(th), oh))
E = np.array(est)
print(f"windowed artefact floor on FISCHER grids: r(omega_hat, log tau_hat) = {np.corrcoef(E[:,1], E[:,0])[0,1]:+.3f}  (n={len(E)} cells, truths independent)")
print("real FISCHER, person-level, windowed: -0.504")
