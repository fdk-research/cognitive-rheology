"""JANG, daily emotion diary, 49 persons, 6-8 months: is the SLOW scale a stable person property?

Daily sampling cannot see the ~2 h scale; whatever it folds into error. What it can see is the
1-3 day scale FISCHER and Kossakowski exposed. So the model is one OU + error, fitted per person
JOINTLY over the six items (shared tau, standardised items, complete days), with time in hours.

Nulls on the real daily grids (persons with >= 120 days):
  tau = 50 h            slow scale only          -> must be recovered
  2 h + 50 h (0.35)     Kossakowski-like process -> fast must fold into error, 50 h recovered
  tau = 12 h            below the sampling step  -> must pin at the floor / be flagged, not invent
Then the real persons: tau, omega, share pinned at the floor, and the test-retest of tau between
the first and second half of each person's months, plus a permutation null on the person share.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
pass  # path handled below
rng = np.random.default_rng(163)
x = pd.read_excel(f"{DATA}/JANG/Emotion Diary.xlsx")
x.columns = [str(c).strip() for c in x.columns]
idc = [c for c in x.columns if "key" in c.lower()][0]
items = [c for c in x.columns if c not in (idc, "Date")]
x["Date"] = pd.to_datetime(x["Date"], errors="coerce"); x = x.dropna(subset=["Date"])
for c in items: x[c] = pd.to_numeric(x[c], errors="coerce")
x = x.groupby([idc, "Date"], as_index=False)[items].mean()
print(f"{x[idc].nunique()} persons, items {items}, {len(x)} person-days")


def kal_joint(Y, gaps, tau, s2, se):
    n, T = Y.shape; X = np.zeros(n); P = s2; ll = 0.0
    for k in range(T):
        if k > 0:
            a = np.exp(-gaps[k-1]/tau); X = a*X; P = a*a*P + s2*(1-a*a)
        S = P + se
        if not np.isfinite(S) or S <= 0: return -1e12
        r = Y[:, k] - X; ll += -0.5*(n*np.log(2*np.pi*S) + (r*r).sum()/S)
        K = P/S; X = X + K*r; P = (1-K)*P
    return ll


def fit(Y, g):
    obj = lambda th: -kal_joint(Y, g, np.exp(np.clip(th[0], -4, 10)), np.exp(np.clip(th[1], -12, 6)), np.exp(np.clip(th[2], -12, 6)))
    best = None
    for t0 in (12.0, 48.0, 200.0):
        r = minimize(obj, [np.log(t0), np.log(.6), np.log(.4)], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4, maxiter=2000))
        if best is None or r.fun < best.fun: best = r
    tau, s2, se = np.exp(best.x[0]), np.exp(best.x[1]), np.exp(best.x[2])
    return float(tau), float(s2/(s2+se)), -best.fun


def grid(pid, half=None):
    g = x[x[idc] == pid].sort_values("Date")
    if half == 1: g = g.iloc[:len(g)//2]
    if half == 2: g = g.iloc[len(g)//2:]
    g = g.dropna(subset=items)
    if len(g) < 40: return None, None
    Y = g[items].values.T.astype(float); Y = (Y - Y.mean(1, keepdims=True))/(Y.std(1, keepdims=True)+1e-9)
    return Y, np.diff(g["Date"].values.astype("datetime64[h]").astype(float))


def sim(n, gaps, comps, se, rng):
    T = len(gaps)+1; Y = np.zeros((n, T))
    for tau, sd in comps:
        z = np.empty((n, T)); z[:, 0] = rng.normal(0, sd, n)
        for k in range(1, T):
            a = np.exp(-gaps[k-1]/tau); z[:, k] = rng.normal(a*z[:, k-1], sd*np.sqrt(max(1-a*a, 1e-12)))
        Y += z
    Y += rng.normal(0, se, Y.shape); return (Y-Y.mean(1, keepdims=True))/Y.std(1, keepdims=True)


pids = [p for p in x[idc].unique() if grid(p)[0] is not None and grid(p)[0].shape[1] >= 120]
FLOOR = 0.2*24
print(f"{len(pids)} persons with >= 120 complete days; median days {int(np.median([grid(p)[0].shape[1] for p in pids]))}\n")
print("=== NULLS on the real daily grids")
for label, comps in (("tau 50 h only", [(50.0, 1.0)]), ("2 h + 50 h (0.35)", [(2.0, np.sqrt(.65)), (50.0, np.sqrt(.35))]), ("tau 12 h (below a day)", [(12.0, 1.0)])):
    taus, oms = [], []
    for pid in pids[:10]:
        Y, g = grid(pid); t, om, _ = fit(sim(Y.shape[0], g, comps, 0.7, rng), g); taus.append(t); oms.append(om)
    taus = np.array(taus)
    print(f"  {label:24s} tau median {np.median(taus):6.1f} h (IQR {np.percentile(taus,25):.0f}-{np.percentile(taus,75):.0f}) | omega {np.median(oms):.2f} | pinned at floor: {np.mean(taus < FLOOR*1.5):.0%}")

print("\n=== REAL")
rows = []
for pid in pids:
    Y, g = grid(pid); t, om, _ = fit(Y, g)
    Y1, g1 = grid(pid, 1); Y2, g2 = grid(pid, 2)
    t1 = fit(Y1, g1)[0] if Y1 is not None else np.nan; t2 = fit(Y2, g2)[0] if Y2 is not None else np.nan
    rows.append(dict(id=pid, days=Y.shape[1], tau=t, omega=om, t1=t1, t2=t2))
R = pd.DataFrame(rows); R.to_csv(f"{_HERE}/jang_slow.csv", index=False)
ok = R.tau > FLOOR*1.5
print(f"  tau median {R.tau.median():.1f} h ({R.tau.median()/24:.1f} d), IQR {R.tau.quantile(.25):.0f}-{R.tau.quantile(.75):.0f} h | omega median {R.omega.median():.2f}")
print(f"  pinned at the floor (< {FLOOR*1.5:.0f} h): {(~ok).sum()} / {len(R)} persons -> slow scale not resolvable there")
h = R[ok].dropna(subset=["t1", "t2"]); h = h[(h.t1 > FLOOR*1.5) & (h.t2 > FLOOR*1.5)]
r = np.corrcoef(np.log(h.t1), np.log(h.t2))[0,1]
print(f"  TEST-RETEST, first vs second half (months apart), persons with a resolved slow scale: r = {r:+.3f} (n={len(h)}), Spearman-Brown {2*r/(1+r):+.3f}")
print(f"  spread among resolved: 10th-90th x{np.exp(2*1.2816*np.log(R[ok].tau).std()):.1f} observed, x{np.exp(2*1.2816*np.log(R[ok].tau).std()*np.sqrt(max(r,0))):.1f} disattenuated")
