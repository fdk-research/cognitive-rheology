"""Is a tau returned on white noise a tau at all? The process-variance share settles it.

The OU-plus-error fit has two variances: the process's and the measurement layer's. On a series
with NO temporal structure the likelihood is flat in tau -- any tau fits equally once the process
variance is set to zero -- so the optimiser returns an arbitrary number near where it started.
That is what the time-shuffled null produced: a median "tau" of 4.9 h from destroyed data.

The share omega = process / (process + error) is therefore reported beside every tau. On shuffled
data it must sit near zero; on real data, well above. A tau is only READ when omega clears a floor.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
pass  # path handled below
from taulib import simulate_ou
RNG = np.random.default_rng(61)


def fit_full(t, v):
    t = np.asarray(t, float); v = np.asarray(v, float)
    if len(t) < 20 or np.std(v) < 1e-9: return np.nan, np.nan
    y = v - v.mean(); gaps = np.diff(t)
    def nll(th):
        th = np.clip(th, -25, 25); tau, s2, se = np.exp(th)
        x, P, ll = 0.0, s2, 0.0
        for k in range(len(y)):
            if k > 0:
                a = np.exp(-gaps[k-1]/tau); x, P = a*x, a*a*P + s2*(1-a*a)
            S = P + se
            if not np.isfinite(S) or S <= 0: return 1e12
            r = y[k]-x; ll += -0.5*(np.log(2*np.pi*S) + r*r/S)
            K = P/S; x, P = x + K*r, (1-K)*P
        return -ll
    v0 = float(np.var(y)); best = None
    for t0 in (3.0, 30.0, 300.0):
        r = minimize(nll, [np.log(t0), np.log(.7*v0), np.log(.3*v0)], method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-4, maxiter=3000))
        if best is None or r.fun < best.fun: best = r
    tau, s2, se = np.exp(np.clip(best.x, -25, 25))
    return float(tau), float(s2/(s2+se))


ITEMS = ["mood_relaxed","mood_down","mood_irritat","mood_satisfi","mood_lonely","mood_anxious",
         "mood_enthus","mood_suspic","mood_cheerf","mood_guilty","mood_doubt","mood_strong",
         "pat_restl","pat_agitate","pat_worry","pat_concent","se_selflike","se_ashamed","se_selfdoub","se_handle"]
d = pd.read_csv(f"{DATA}/Kossakowski/ESMdata.csv")
ts = pd.to_datetime(d.date + " " + d.resptime_s, format="%d/%m/%y %H:%M:%S", errors="coerce")
d = d[ts.notna()].copy(); d["h"] = (ts[ts.notna()] - ts.min()).dt.total_seconds()/3600.0
d = d.sort_values("h").reset_index(drop=True); d["block"] = pd.qcut(d.h, 6, labels=False)

out = {"real": [], "shuffled": [], "constant tau": []}
for b in range(6):
    q = d[d.block == b]
    for it in ITEMS:
        s = q[["h", it]].dropna(); t, v = s.h.values, s[it].values.astype(float)
        out["real"].append(fit_full(t, v))
        out["shuffled"].append(fit_full(t, RNG.permutation(v)))
        out["constant tau"].append(fit_full(t, simulate_ou(t, 7.2, v.std()*.8, v.std()*.6, RNG)))
print(f"{'':14s} {'omega median':>13s} {'omega>0.3':>10s} {'tau median (omega>0.3)':>24s} {'n':>5s}")
for k, L in out.items():
    A = np.array(L); om, ta = A[:,1], A[:,0]
    ok = om > 0.3
    print(f"{k:14s} {np.nanmedian(om):13.2f} {np.mean(ok):10.0%} "
          f"{np.nanmedian(ta[ok]) if ok.any() else np.nan:24.1f} {len(A):5d}")
print("\nRead: shuffled data should show omega ~ 0 -- then its 'tau' is not a measurement.")
print("Real data with omega well above 0 carries a tau; its value is read only on those cells.")
