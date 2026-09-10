"""Does this person's mood carry TWO relaxation times? Decimation said so indirectly; this asks
the likelihood directly, on the full 239-day record, item by item.

    one scale   x = OU(tau) + white error                      3 parameters
    two scales  x = OU(tau_fast) + OU(tau_slow) + white error  5 parameters, tau_slow > tau_fast

Exact Kalman likelihood with the real irregular gaps. Nested, so Delta logL on 2 df.

Nulls first, on the real sampling times of each item:
  ONE-SCALE TRUTH  tau = 7 h            -> two-scale fit must NOT win (its gain stays small)
  TWO-SCALE TRUTH  7 h + 30 h, 60/40    -> two-scale fit must win AND recover both taus
Only then the real data. Consistency check: the recovered slow tau should be where the
one-scale estimate went under decimation (20-40 h).
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
pass  # path handled below
from kossa_omega import ITEMS
rng = np.random.default_rng(131)


def kal(y, gaps, taus, s2s, se):
    """log-likelihood of a sum of independent OU states plus white error."""
    d = len(taus); x = np.zeros(d); P = np.diag(s2s); H = np.ones(d); ll = 0.0
    for k in range(len(y)):
        if k > 0:
            a = np.exp(-gaps[k-1] / np.asarray(taus))
            x = a * x; P = (a[:, None] * P) * a[None, :]; P[np.arange(d), np.arange(d)] += np.asarray(s2s) * (1 - a*a)
        S = H @ P @ H + se
        if not np.isfinite(S) or S <= 0: return -1e12
        r = y[k] - H @ x; ll += -0.5*(np.log(2*np.pi*S) + r*r/S)
        K = (P @ H) / S; x = x + K*r; P = P - np.outer(K, H @ P)
    return ll


def fit1(t, v):
    y = v - v.mean(); g = np.diff(t); v0 = float(np.var(y))
    obj = lambda th: -kal(y, g, [np.exp(np.clip(th[0], -8, 12))], [np.exp(np.clip(th[1], -20, 20))], np.exp(np.clip(th[2], -20, 20)))
    best = None
    for t0 in (3.0, 20.0):
        r = minimize(obj, [np.log(t0), np.log(.6*v0), np.log(.4*v0)], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4, maxiter=2500))
        if best is None or r.fun < best.fun: best = r
    return -best.fun, float(np.exp(best.x[0]))


def fit2(t, v):
    y = v - v.mean(); g = np.diff(t); v0 = float(np.var(y))
    def obj(th):
        tf = np.exp(np.clip(th[0], -8, 12)); ts = tf * (1 + np.exp(np.clip(th[1], -10, 10)))
        return -kal(y, g, [tf, ts], [np.exp(np.clip(th[2], -20, 20)), np.exp(np.clip(th[3], -20, 20))], np.exp(np.clip(th[4], -20, 20)))
    best = None
    for tf0, ratio in ((4.0, 5.0), (2.0, 15.0)):
        r = minimize(obj, [np.log(tf0), np.log(ratio-1), np.log(.35*v0), np.log(.35*v0), np.log(.3*v0)],
                     method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4, maxiter=6000, maxfev=6000))
        if best is None or r.fun < best.fun: best = r
    tf = float(np.exp(best.x[0])); ts = tf * (1 + float(np.exp(best.x[1])))
    s2f, s2s = float(np.exp(best.x[2])), float(np.exp(best.x[3]))
    return -best.fun, tf, ts, s2s / (s2f + s2s)


def sim(t, comps, se, rng):
    z = np.zeros(len(t))
    for tau, sd in comps:
        x = np.empty(len(t)); x[0] = rng.normal(0, sd)
        for k in range(1, len(t)):
            a = np.exp(-(t[k]-t[k-1])/tau); x[k] = rng.normal(a*x[k-1], sd*np.sqrt(max(1-a*a, 1e-12)))
        z += x
    return z + rng.normal(0, se, len(t))


K = pd.read_csv(f"{DATA}/Kossakowski/ESMdata.csv")
ts = pd.to_datetime(K.date+" "+K.resptime_s, format="%d/%m/%y %H:%M:%S", errors="coerce")
K = K[ts.notna()].copy(); K["h"] = (ts[ts.notna()]-ts.min()).dt.total_seconds()/3600.0
K = K.sort_values("h").reset_index(drop=True)
series = {it: (K[["h", it]].dropna().h.values, K[["h", it]].dropna()[it].values.astype(float)) for it in ITEMS}

print("=== NULLS on real sampling times (8 items' time grids)")
for label, comps in (("ONE-SCALE truth 7 h", [(7.0, 1.0)]), ("TWO-SCALE truth 7 h + 30 h", [(7.0, np.sqrt(.6)), (30.0, np.sqrt(.4))])):
    gains, tfs, tss, shares = [], [], [], []
    for it in ITEMS[:8]:
        t = series[it][0]; v = sim(t, comps, 0.8, rng)
        l1, _ = fit1(t, v); l2, tf, tsl, sh = fit2(t, v)
        gains.append(l2 - l1); tfs.append(tf); tss.append(tsl); shares.append(sh)
    print(f"  {label:28s} Delta logL median {np.median(gains):5.1f} (range {min(gains):.1f}-{max(gains):.1f}) | "
          f"tau_fast {np.median(tfs):5.1f} h, tau_slow {np.median(tss):5.1f} h, slow share {np.median(shares):.2f}")
print("  read: a one-scale truth should gain little (< ~3 on 2 df); a two-scale truth should gain much and land near 7 / 30 / 0.40")

print("\n=== REAL, 20 items, full 239-day record")
print(f"{'item':14s} {'tau_1':>7s} {'tau_fast':>9s} {'tau_slow':>9s} {'slow share':>11s} {'Delta logL':>11s}")
rows = []
for it in ITEMS:
    t, v = series[it]
    l1, t1 = fit1(t, v); l2, tf, tsl, sh = fit2(t, v)
    rows.append(dict(item=it, tau1=t1, tf=tf, ts=tsl, share=sh, gain=l2-l1))
    print(f"{it:14s} {t1:7.1f} {tf:9.1f} {tsl:9.1f} {sh:11.2f} {l2-l1:11.1f}", flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{_HERE}/twoscale_k.csv", index=False)
print(f"\nitems where two scales win (Delta > 3): {(R.gain > 3).sum()} / 20")
print(f"medians: tau_fast {R.tf.median():.1f} h, tau_slow {R.ts.median():.1f} h, slow share {R.share.median():.2f}, one-scale tau {R.tau1.median():.1f} h")
print("consistency: one-scale tau under decimation went 10 -> 26-43 h; the slow component should sit in that range")
