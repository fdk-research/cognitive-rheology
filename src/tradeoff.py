"""Is the negative omega-tau correlation real, or does the estimator manufacture it?

Under the model, rho(gap) = omega * exp(-gap/tau): one observed lag-1 correlation can be shared
between omega and tau in more than one way, so the two estimates may be pushed apart even when
the truths are unrelated. Test: draw tau and omega INDEPENDENTLY (true r = 0), generate on the
real Kossakowski sampling times, refit, and read the correlation of the ESTIMATES. Whatever
negative correlation appears here is artefact; the real data's -0.74 is compared against it.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
from kossa_omega import fit_full, ITEMS
from taulib import simulate_ou
rng = np.random.default_rng(83)
d = pd.read_csv(f"{DATA}/Kossakowski/ESMdata.csv")
ts = pd.to_datetime(d.date + " " + d.resptime_s, format="%d/%m/%y %H:%M:%S", errors="coerce")
d = d[ts.notna()].copy(); d["h"] = (ts[ts.notna()] - ts.min()).dt.total_seconds()/3600.0
d = d.sort_values("h").reset_index(drop=True); d["block"] = pd.qcut(d.h, 6, labels=False)
cells = [(b, it) for b in range(6) for it in ITEMS]
rs, biases = [], []
for rep in range(3):
    est, tru = [], []
    for b, it in cells:
        s = d[d.block == b][["h", it]].dropna(); t = s.h.values; sd = s[it].std()
        tau = float(np.exp(rng.normal(np.log(7.0), 0.7)))        # independent draws
        om = float(rng.uniform(0.25, 0.75))
        z = simulate_ou(t, tau, sd*np.sqrt(om), sd*np.sqrt(1-om), rng)
        th, oh = fit_full(t, z)
        if np.isfinite(th) and np.isfinite(oh): est.append((np.log(th), oh)); tru.append((np.log(tau), om))
    E, T = np.array(est), np.array(tru)
    rs.append(np.corrcoef(E[:,1], E[:,0])[0,1])
    biases.append((np.corrcoef(E[:,0], T[:,0])[0,1], np.corrcoef(E[:,1], T[:,1])[0,1]))
print(f"truth: r(omega, log tau) = 0 by construction, {len(E)} cells per rep")
print(f"estimates: r(omega_hat, log tau_hat) = {np.mean(rs):+.2f} +/- {np.std(rs):.2f}   <- artefact floor")
print(f"recovery: r(tau_hat, tau) = {np.mean([b[0] for b in biases]):.2f}, r(omega_hat, omega) = {np.mean([b[1] for b in biases]):.2f}")
print(f"\nreal data gave r = -0.74 across cells, -0.77 across items")
print("-> " + ("mostly ARTEFACT: the estimator alone produces it" if np.mean(rs) < -0.5
      else "mostly REAL: the estimator does not produce it from independent truths"))
