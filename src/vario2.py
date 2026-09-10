"""Variogram, second attempt: sill pinned to the sample variance, gaps capped, short gaps dense.
Gate: recovery on real sampling times with independent truths. Nothing else is run unless it passes."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
from scipy.optimize import curve_fit
pass  # path handled below
from taulib import simulate_ou
from kossa_omega import ITEMS as KITEMS
rng = np.random.default_rng(101)

def tau_vario2(t, v, max_gap=72.0, nbin=18):
    t = np.asarray(t, float); v = np.asarray(v, float)
    if len(t) < 20 or np.std(v) < 1e-9: return np.nan, np.nan
    i, j = np.triu_indices(len(t), 1); gap = t[j]-t[i]; g = 0.5*(v[j]-v[i])**2
    ok = (gap > 0) & (gap <= max_gap); gap, g = gap[ok], g[ok]
    if len(gap) < 50: return np.nan, np.nan
    ed = np.unique(np.quantile(gap, np.linspace(0, 1, nbin+1)))        # linear quantiles: dense where pairs are
    idx = np.clip(np.digitize(gap, ed[1:-1]), 0, len(ed)-2)
    B = np.array([(gap[idx==b].mean(), g[idx==b].mean(), (idx==b).sum()) for b in range(len(ed)-1) if (idx==b).sum() >= 8])
    if len(B) < 5: return np.nan, np.nan
    sill = float(np.var(v))                                              # pinned: nugget + process = total
    f = lambda x, a, tau: a + (sill - a)*(1 - np.exp(-x/max(tau, 1e-9)))
    try:
        p, _ = curve_fit(f, B[:,0], B[:,1], p0=[0.3*sill, 6.0], sigma=1/np.sqrt(B[:,2]),
                         bounds=([0, 0.05], [sill, 1e4]), maxfev=20000)
    except Exception: return np.nan, np.nan
    a, tau = p
    if not (0.2*np.median(np.diff(t)) < tau < 20*(t[-1]-t[0])): return np.nan, np.nan
    return float(tau), float((sill-a)/sill)

K = pd.read_csv(f"{DATA}/Kossakowski/ESMdata.csv")
ts = pd.to_datetime(K.date+" "+K.resptime_s, format="%d/%m/%y %H:%M:%S", errors="coerce")
K = K[ts.notna()].copy(); K["h"] = (ts[ts.notna()]-ts.min()).dt.total_seconds()/3600.0
K = K.sort_values("h").reset_index(drop=True); K["block"] = pd.qcut(K.h, 6, labels=False)
est, tru = [], []
for rep in range(3):
    for b in range(6):
        for it in KITEMS:
            s = K[K.block==b][["h",it]].dropna(); t = s.h.values; sd = s[it].std()
            tau = float(np.exp(rng.normal(np.log(7.0), 0.7))); om = float(rng.uniform(0.25, 0.75))
            th, oh = tau_vario2(t, simulate_ou(t, tau, sd*np.sqrt(om), sd*np.sqrt(1-om), rng))
            if np.isfinite(th): est.append((np.log(th), oh)); tru.append((np.log(tau), om))
E, T = np.array(est), np.array(tru)
print(f"RECOVERY v2: {len(E)}/{3*6*len(KITEMS)} estimable")
print(f"  r(tau_hat, tau) = {np.corrcoef(E[:,0],T[:,0])[0,1]:.2f}   r(omega_hat, omega) = {np.corrcoef(E[:,1],T[:,1])[0,1]:.2f}")
print(f"  bias log tau {np.mean(E[:,0]-T[:,0]):+.2f}   bias omega {np.mean(E[:,1]-T[:,1]):+.2f}")
print(f"  artefact floor r(omega_hat, log tau_hat) = {np.corrcoef(E[:,1],E[:,0])[0,1]:+.2f}")
print("  GATE: " + ("PASS" if np.corrcoef(E[:,0],T[:,0])[0,1] > 0.5 and abs(np.mean(E[:,0]-T[:,0])) < 0.5 else "FAIL"))
