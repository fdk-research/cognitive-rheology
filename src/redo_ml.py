"""The real data, re-analysed with the estimator that works.

Simulation at these designs gives the binned estimator a test-retest reliability of 0.04 where
maximum likelihood reaches 0.55. Every negative conclusion drawn with the binned version has to be
re-drawn, since a measure cannot be shown to be unmeasurable by an instrument that cannot measure
it.

  FISCHER   split-half reliability of tau, per person per item, and its person/item shares
  GESCHWIND test-retest across the two independent waves, then neuroticism with a real ceiling
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr


def tau_ml(t, v):
    """OU with a white measurement layer, exact irregular spacing, by maximum likelihood."""
    if len(t) < 20 or np.std(v) < 1e-9: return np.nan
    y = v - v.mean(); gaps = np.diff(t)
    def nll(th):
        tau, s2, se = np.exp(th)
        x, P, ll = 0.0, s2, 0.0
        for k in range(len(y)):
            if k > 0:
                a = np.exp(-gaps[k-1]/tau)
                x, P = a*x, a*a*P + s2*(1-a*a)
            S = P + se
            if not np.isfinite(S) or S <= 0: return 1e12
            r = y[k] - x
            ll += -0.5*(np.log(2*np.pi*S) + r*r/S)
            K = P/S; x, P = x + K*r, (1-K)*P
        return -ll
    v0 = float(np.var(y)); best = None
    for t0 in (5.0, 40.0, 200.0):
        r = minimize(nll, [np.log(t0), np.log(.7*v0), np.log(.3*v0)], method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-4, maxiter=3000))
        if best is None or r.fun < best.fun: best = r
    tau = float(np.exp(best.x[0]))
    return tau if 0.2 < tau < 20*(t[-1]-t[0]) else np.nan


print("=== FISCHER")
f = pd.read_csv(f"{DATA}/FISCHER/0033_fisher_ts.tsv", sep="\t")
ts = pd.to_datetime(f.start, format="ISO8601", utc=True)
f["h"] = (ts - ts.min()).dt.total_seconds()/3600.
ITEMS = [c for c in f.columns if c not in ("id", "start", "finish", "hours", "h")]
rows = []
for pid, g in f.groupby("id"):
    g = g.sort_values("h")
    for item in ITEMS:
        s = g[["h", item]].dropna()
        if len(s) < 60: continue
        t, v = s.h.values.astype(float), s[item].values.astype(float)
        k = len(t)//2
        rows.append(dict(id=pid, item=item, tau=tau_ml(t, v),
                         t1=tau_ml(t[:k], v[:k]), t2=tau_ml(t[k:], v[k:])))
R = pd.DataFrame(rows)
h = R.dropna(subset=["t1", "t2"])
r = np.corrcoef(np.log(h.t1), np.log(h.t2))[0,1]
sb = 2*r/(1+r)
print(f"  split-half r = {r:+.3f} (n={len(h)}) -> full-series reliability {sb:+.3f}"
      f"   [binned gave 0.31]")
A = R.dropna(subset=["tau"]).copy(); A["lt"] = np.log(A.tau)
vp = A.groupby("id")["lt"].mean().var(ddof=1); vi = A.groupby("item")["lt"].mean().var(ddof=1)
vt = A["lt"].var(ddof=1)
print(f"  person share {vp/vt:.0%}, item share {vi/vt:.0%}   (n={len(A)} person-items)")
print(f"  median tau {np.exp(A['lt'].median()):.0f} h; observed 10-90 x{np.exp(2*1.2816*A['lt'].std()):.0f}"
      f"; true x{np.exp(2*1.2816*A['lt'].std()*np.sqrt(max(sb,0))):.1f}")

print("\n=== GESCHWIND (waves kept apart)")
g = pd.read_csv(f"{DATA}/GESCHWIND/0010_geschwind_ts.tsv", sep="\t")
st = (pd.read_csv(f"{DATA}/GESCHWIND/0010_geschwind_static.tsv",
                  sep="\t").groupby("id").mean().reset_index())
g["h"] = (g.day - 1)*24.0 + (g.beep - 1)*1.5
GI = ["cheerful", "pleasantness", "worried", "fearful", "sad", "relaxed"]
rows = []
for (pid, per), q in g.groupby(["id", "study_period"]):
    q = q.sort_values("h"); lt = []
    for item in GI:
        s = q[["h", item]].dropna()
        if len(s) < 40: continue
        tv = tau_ml(s.h.values.astype(float), s[item].values.astype(float))
        if np.isfinite(tv): lt.append(np.log(tv))
    rows.append(dict(id=pid, wave=per, tau=np.mean(lt) if lt else np.nan))
W = pd.DataFrame(rows).pivot(index="id", columns="wave", values="tau").dropna()
rw = np.corrcoef(W[0], W[1])[0,1]; rel = 2*rw/(1+rw)
print(f"  test-retest across waves r = {rw:+.3f} (n={len(W)})"
      f" -> both waves averaged {rel:+.3f}   [binned gave -0.01]")
M = W.mean(axis=1).rename("tau").reset_index().merge(st, on="id").dropna()
rn = np.corrcoef(M.tau, M.neuroticism)[0,1]
ceil = np.sqrt(max(rel, 0))
print(f"  median tau {np.exp(M.tau.median()):.1f} h")
print(f"  neuroticism vs tau: r = {rn:+.3f} (n={len(M)}), Spearman "
      f"{spearmanr(M.tau, M.neuroticism).statistic:+.3f}, ceiling {ceil:.2f}, "
      f"disattenuated {rn/ceil if ceil > 0 else np.nan:+.3f}")
