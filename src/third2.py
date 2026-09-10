"""The third estimator, validated before it is believed, then set against the first.

1. RECOVERY. Known (tau, omega) drawn independently on the real Kossakowski sampling times;
   the variogram must recover both, and its own omega-tau artefact floor is measured -- it need
   not equal the likelihood's.
2. CONVERGENCE on FISCHER. Person-level tau and omega by ML (saved cells) against the variogram,
   computed on the identical person x block x item cells.
3. The omega-tau gradient across Kossakowski items, by the variogram, against its own floor.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
from taulib import simulate_ou
from scipy.optimize import curve_fit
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


tau_vario = tau_vario2
from kossa_omega import ITEMS as KITEMS
from scipy.stats import spearmanr
rng = np.random.default_rng(97)
K = pd.read_csv(f"{DATA}/Kossakowski/ESMdata.csv")
ts = pd.to_datetime(K.date + " " + K.resptime_s, format="%d/%m/%y %H:%M:%S", errors="coerce")
K = K[ts.notna()].copy(); K["h"] = (ts[ts.notna()] - ts.min()).dt.total_seconds()/3600.0
K = K.sort_values("h").reset_index(drop=True); K["block"] = pd.qcut(K.h, 6, labels=False)

print("=== 1. RECOVERY on real sampling times (truths independent, r = 0)")
est, tru = [], []
for rep in range(3):
    for b in range(6):
        for it in KITEMS:
            s = K[K.block == b][["h", it]].dropna(); t = s.h.values; sd = s[it].std()
            tau = float(np.exp(rng.normal(np.log(7.0), 0.7))); om = float(rng.uniform(0.25, 0.75))
            th, oh = tau_vario(t, simulate_ou(t, tau, sd*np.sqrt(om), sd*np.sqrt(1-om), rng))
            if np.isfinite(th): est.append((np.log(th), oh)); tru.append((np.log(tau), om))
E, T = np.array(est), np.array(tru)
print(f"  {len(E)} of {3*6*len(KITEMS)} cells estimable")
print(f"  r(tau_hat, tau) = {np.corrcoef(E[:,0],T[:,0])[0,1]:.2f}   r(omega_hat, omega) = {np.corrcoef(E[:,1],T[:,1])[0,1]:.2f}")
print(f"  bias in log tau {np.mean(E[:,0]-T[:,0]):+.2f}, in omega {np.mean(E[:,1]-T[:,1]):+.2f}")
floor = np.corrcoef(E[:,1], E[:,0])[0,1]   # v2 floor, ~-0.58
print(f"  artefact floor r(omega_hat, log tau_hat) = {floor:+.2f}   [ML floor was -0.40]")

print("\n=== 2. CONVERGENCE, FISCHER person x block x item")
ML = pd.read_csv(f"{_HERE}/fischer_omega_cells.csv")
f = pd.read_csv(f"{DATA}/FISCHER/0033_fisher_ts.tsv", sep="\t")
tsf = pd.to_datetime(f.start, format="ISO8601", utc=True); f["h"] = (tsf - tsf.min()).dt.total_seconds()/3600.0
rows = []
for pid, g in f.groupby("id"):
    g = g.sort_values("h").drop_duplicates("h"); g["block"] = pd.qcut(g.h, 3, labels=False)
    for it in ML.item.unique():
        full = g[["h", it, "block"]].dropna()
        if len(full) < 45: continue
        for b in range(3):
            m = full.block.values == b
            tv, ov = tau_vario(full.h.values[m], full[it].values[m])
            rows.append(dict(id=pid, item=it, block=b, tau_v=tv, omega_v=ov))
V = pd.DataFrame(rows); V["ltau_v"] = np.log(V.tau_v)
M = ML.merge(V, on=["id","item","block"])
print(f"  {len(M)} cells; variogram estimable {M.tau_v.notna().mean():.0%} (ML {M.tau.notna().mean():.0%})")
c = M.dropna(subset=["ltau","ltau_v","omega","omega_v"])
print(f"  cell level (n={len(c)}): r(tau ML, tau vario) = {np.corrcoef(c.ltau,c.ltau_v)[0,1]:+.2f}   "
      f"r(omega ML, omega vario) = {np.corrcoef(c.omega,c.omega_v)[0,1]:+.2f}")
P = M.groupby("id")[["ltau","ltau_v","omega","omega_v"]].mean().dropna()
print(f"  PERSON level (n={len(P)}): tau  r = {np.corrcoef(P.ltau,P.ltau_v)[0,1]:+.2f}, Spearman {spearmanr(P.ltau,P.ltau_v).statistic:+.2f}")
print(f"                          omega r = {np.corrcoef(P.omega,P.omega_v)[0,1]:+.2f}, Spearman {spearmanr(P.omega,P.omega_v).statistic:+.2f}")
print(f"  medians: tau ML {np.exp(P.ltau.median()):.0f} h / vario {np.exp(P.ltau_v.median()):.0f} h;  omega ML {P.omega.median():.2f} / vario {P.omega_v.median():.2f}")
print(f"  omega-tau across persons, VARIOGRAM: r = {np.corrcoef(P.omega_v,P.ltau_v)[0,1]:+.2f}  (its floor {floor:+.2f})")
Pf = M[M.omega > 0.3].groupby("id")[["ltau","ltau_v"]].mean().dropna()
print(f"  with ML omega floor: person tau r = {np.corrcoef(Pf.ltau,Pf.ltau_v)[0,1]:+.2f} (n={len(Pf)})")

print("\n=== 3. Kossakowski items, VARIOGRAM")
rows = []
for b in range(6):
    for it in KITEMS:
        s = K[K.block == b][["h", it]].dropna(); tv, ov = tau_vario(s.h.values, s[it].values.astype(float))
        rows.append(dict(item=it, block=b, ltau=np.log(tv), omega=ov))
Kv = pd.DataFrame(rows); itv = Kv.groupby("item")[["omega","ltau"]].mean()
print(f"  across items: r(omega, log tau) = {np.corrcoef(itv.omega, itv.ltau)[0,1]:+.2f}  (floor {floor:+.2f}; ML gave -0.77 with floor -0.40)")
Km = pd.read_csv(f"{_HERE}/kossa_omega_cells.csv").groupby("item")[["omega","ltau"]].mean()
J = itv.join(Km, lsuffix="_v", rsuffix="_ml")
print(f"  item tau, ML vs vario: r = {np.corrcoef(J.ltau_ml, J.ltau_v)[0,1]:+.2f};  item omega: r = {np.corrcoef(J.omega_ml, J.omega_v)[0,1]:+.2f}  (n=20 items)")
