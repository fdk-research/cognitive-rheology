import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "..", "data"))
"""Post-audit recomputation of the draft's load-bearing FISCHER numbers.

Audit defects 3 and 6: fit_full returned tau without an admissibility window (7% of cells at
exp(+-25) carried 62% of the variance), and the omega > 0.3 floor selects on tau's own artefact
partner. The defensible numbers are WINDOWED (same window as taulib.tau_ml: 0.2 x median gap to
20 x span) and UNFLOORED. Everything reported here follows that rule.
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
SP = _HERE
rng = np.random.default_rng(307)
F = pd.read_csv(f"{SP}/fischer_both.csv")          # ML tau/omega + variogram tau/omega, person x block x item
LO, HI = 0.85, 6000.0                               # the audit's window for FISCHER (0.2 x 4.3 h .. 20 x ~300 h)
F["ok"] = (F.tau > LO) & (F.tau < HI)
W = F[F.ok].copy()
print(f"cells {len(F)}, windowed {len(W)} ({len(W)/len(F):.0%}); dropped {len(F)-len(W)}")

def share(A, col, key):
    y = A[col]; gm = y.mean(); m = A.groupby(key)[col].transform("mean")
    return float(((m-gm)**2).sum()/((y-gm)**2).sum())
def perm_person(A, col, reps=300):
    null = []
    for _ in range(reps):
        B = A.copy(); B["id"] = B.groupby(["block","item"])["id"].transform(lambda s: rng.permutation(s.values))
        null.append(share(B, col, "id"))
    return np.mean(null), np.std(null)
def perm_block(A, col, reps=300):
    null = []
    for _ in range(reps):
        B = A.copy(); B["block"] = B.groupby(["id","item"])["block"].transform(lambda s: rng.permutation(s.values))
        y = B[col]; gm = y.mean(); pm = B.groupby("id")[col].transform("mean"); pbm = B.groupby(["id","block"])[col].transform("mean")
        null.append(float(((pbm-pm)**2).sum()/((y-gm)**2).sum()))
    return np.mean(null), np.std(null)

for col, lab in (("ltau", "log tau (ML)"), ("omega", "omega (ML)")):
    obs = share(W, col, "id"); m, s = perm_person(W, col)
    y = W[col]; gm = y.mean(); pm = W.groupby("id")[col].transform("mean"); pbm = W.groupby(["id","block"])[col].transform("mean")
    bobs = float(((pbm-pm)**2).sum()/((y-gm)**2).sum()); bm, bs = perm_block(W, col)
    print(f"\n{lab}: person share {obs:.1%} | null {m:.1%} +/- {s:.1%} | z = {(obs-m)/s:.1f}")
    print(f"{'':14s} block|person {bobs:.1%} | null {bm:.1%} +/- {bs:.1%} | z = {(bobs-bm)/bs:.1f}")
    print(f"{'':14s} item share {share(W, col, 'item'):.1%}")

# person-level: temporal stability, internal consistency, convergence
P = W.groupby(["id","block"])[["ltau","omega","ltau_v"]].mean().unstack()
for col in ("ltau", "omega"):
    ok = P[(col,0)].notna() & P[(col,2)].notna()
    print(f"\n{col}: person-level block 1 vs block 3 r = {np.corrcoef(P[(col,0)][ok], P[(col,2)][ok])[0,1]:+.3f} (n={ok.sum()})")
items = W.item.unique(); rs = {"ltau": [], "omega": []}
for _ in range(300):
    it = rng.permutation(items); h = len(it)//2
    for col in rs:
        a = W[W.item.isin(it[:h])].groupby("id")[col].mean(); b = W[W.item.isin(it[h:])].groupby("id")[col].mean()
        j = pd.concat([a,b],axis=1).dropna(); rs[col].append(np.corrcoef(j.iloc[:,0], j.iloc[:,1])[0,1])
for col in rs:
    r = float(np.mean(rs[col])); print(f"{col}: item-split internal consistency r = {r:+.3f} -> Spearman-Brown {2*r/(1+r):+.3f}")
pm = W.groupby("id")[["ltau","ltau_v","omega","omega_v"]].mean().dropna()
print(f"\nCONVERGENCE person-level, windowed, unfloored: tau r = {np.corrcoef(pm.ltau, pm.ltau_v)[0,1]:+.3f}, "
      f"Spearman {spearmanr(pm.ltau, pm.ltau_v).statistic:+.3f} (n={len(pm)}); omega r = {np.corrcoef(pm.omega, pm.omega_v)[0,1]:+.3f}")
print(f"  medians: tau ML {np.exp(pm.ltau.median()):.1f} h / vario {np.exp(pm.ltau_v.median()):.1f} h; omega ML {pm.omega.median():.2f} / vario {pm.omega_v.median():.2f}")
print(f"  omega-tau across persons (ML) r = {np.corrcoef(pm.omega, pm.ltau)[0,1]:+.3f}   [artefact floor to be re-measured windowed]")
# single-item reliability, windowed (from fischer_ml_taus.csv, mood items only)
S = pd.read_csv(f"{SP}/fischer_ml_taus.csv"); S = S[~S.item.isin(["day","beep","h"])]
S = S[(S.t1 > LO) & (S.t1 < HI) & (S.t2 > LO) & (S.t2 < HI)]
r = np.corrcoef(np.log(S.t1), np.log(S.t2))[0,1]
print(f"\nsingle person-item tau, windowed split-half: r = {r:+.3f} (n={len(S)}) -> SB {2*r/(1+r):+.3f}")
