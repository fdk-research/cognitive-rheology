"""PART B -- forty persons. Do PERSONS differ in tau beyond what one shared tau would produce?
   PART C -- convergent validity: two estimators with nothing in common must agree on WHO is slow.

FISCHER, 25 whitelisted items, time from the recorded clock. Each person's record is cut into
three consecutive blocks. tau per person x block x item, by both estimators.

Variance of log tau is decomposed into person, block-within-person, item, and residual. The
person component is judged against a SURROGATE panel in which every person is simulated from the
SAME tau, on their own real sampling times with their own amplitude and noise: whatever person
variance the surrogate shows is what estimation alone manufactures.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
from taulib import tau_ml, tau_ac1, simulate_ou
RNG = np.random.default_rng(41)
ITEMS = ["energetic","enthusiastic","content","irritable","restless","worried","guilty","afraid",
         "anhedonia","angry","hopeless","down","positive","fatigue","muscle_tension",
         "difficulty_concentrating","accepted","threatened","rumination","avoid_activity",
         "reassure","procrastination","difficult","unsatisfy"]
f = pd.read_csv(f"{DATA}/FISCHER/0033_fisher_ts.tsv", sep="\t")
ts = pd.to_datetime(f.start, format="ISO8601", utc=True)
f["h"] = (ts - ts.min()).dt.total_seconds()/3600.0
ITEMS = [i for i in ITEMS if i in f.columns]
NB = 3
rows = []
for pid, g in f.groupby("id"):
    g = g.sort_values("h").drop_duplicates("h")
    g["block"] = pd.qcut(g.h, NB, labels=False)
    for it in ITEMS:
        full = g[["h", it, "block"]].dropna()
        if len(full) < 45: continue
        sdv = full[it].std()
        zs = simulate_ou(full.h.values, 30.0, sdv*0.8, sdv*0.6, RNG)     # shared tau = 30 h
        for b in range(NB):
            m = full.block.values == b
            t, v = full.h.values[m], full[it].values[m]
            rows.append(dict(id=pid, item=it, block=b,
                             ml=tau_ml(t, v), ac=tau_ac1(t, v), sur=tau_ml(t, zs[m])))
R = pd.DataFrame(rows)
for c in ("ml", "ac", "sur"): R["l"+c] = np.log(R[c])
print(f"{R.id.nunique()} persons x {R.item.nunique()} items x {NB} blocks = {len(R)} cells; "
      f"estimable: ML {R.ml.notna().mean():.0%}, AC1 {R.ac.notna().mean():.0%}, surrogate {R.sur.notna().mean():.0%}")


def decompose(col):
    A = R.dropna(subset=[col]).copy(); y = A[col]
    gm = y.mean()
    pm = A.groupby("id")[col].transform("mean")
    pbm = A.groupby(["id", "block"])[col].transform("mean")
    im = A.groupby("item")[col].transform("mean")
    sst = ((y-gm)**2).sum()
    return dict(person=((pm-gm)**2).sum()/sst, block=((pbm-pm)**2).sum()/sst,
                item=((im-gm)**2).sum()/sst, n=len(A))

print(f"\n{'':12s} {'person':>8s} {'block|person':>13s} {'item':>6s} {'n':>6s}")
for lab, col in (("REAL (ML)", "lml"), ("REAL (AC1)", "lac"), ("SURROGATE, one tau", "lsur")):
    dd = decompose(col)
    print(f"{lab:12s} {dd['person']:8.1%} {dd['block']:13.1%} {dd['item']:6.1%} {dd['n']:6d}")
print("  person share in the surrogate = what estimation noise alone attributes to persons")

# person-level tau: consistency across blocks (matched items) and across estimators
P = R.dropna(subset=["lml"]).groupby(["id", "block"])["lml"].mean().unstack()
P = P.dropna()
rb = np.corrcoef(P[0], P[2])[0, 1]
print(f"\nPERSON tau, block 1 vs block 3 (weeks apart): r = {rb:+.3f}  (n={len(P)})")
pm_ml = R.dropna(subset=["lml"]).groupby("id")["lml"].mean()
pm_ac = R.dropna(subset=["lac"]).groupby("id")["lac"].mean()
J = pd.concat([pm_ml, pm_ac], axis=1).dropna()
from scipy.stats import spearmanr
print(f"CONVERGENT: person tau by ML vs by lag-1 autocorrelation: r = {np.corrcoef(J.iloc[:,0], J.iloc[:,1])[0,1]:+.3f}, "
      f"Spearman {spearmanr(J.iloc[:,0], J.iloc[:,1]).statistic:+.3f}  (n={len(J)})")
print(f"  median person tau: ML {np.exp(pm_ml.median()):.0f} h, AC1 {np.exp(pm_ac.median()):.0f} h")
R.to_csv(f"{_HERE}/fischer3_cells.csv", index=False)
