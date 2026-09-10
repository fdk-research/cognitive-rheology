"""(tau, omega) per person x block x item on FISCHER -- is omega an individual property too?

omega is the share of a person's mood variance that persists from one occasion to the next.
Read with tau, it makes a two-dimensional signature: how long the state remembers itself, and
how much of what is reported is that state at all.

Same cells as fischer3.py; the fit now returns both quantities. Then, for omega exactly as was
done for tau: person share against a permutation null, stability across blocks, and whether the
two dimensions are independent across persons.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
from kossa_omega import fit_full
ITEMS = ["energetic","enthusiastic","content","irritable","restless","worried","guilty","afraid",
         "anhedonia","angry","hopeless","down","positive","fatigue","muscle_tension",
         "difficulty_concentrating","accepted","threatened","rumination","avoid_activity",
         "reassure","procrastination","difficult","unsatisfy"]
f = pd.read_csv(f"{DATA}/FISCHER/0033_fisher_ts.tsv", sep="\t")
ts = pd.to_datetime(f.start, format="ISO8601", utc=True)
f["h"] = (ts - ts.min()).dt.total_seconds()/3600.0
ITEMS = [i for i in ITEMS if i in f.columns]
rows = []
for pid, g in f.groupby("id"):
    g = g.sort_values("h").drop_duplicates("h"); g["block"] = pd.qcut(g.h, 3, labels=False)
    for it in ITEMS:
        full = g[["h", it, "block"]].dropna()
        if len(full) < 45: continue
        for b in range(3):
            m = full.block.values == b
            tau, om = fit_full(full.h.values[m], full[it].values[m])
            rows.append(dict(id=pid, item=it, block=b, tau=tau, omega=om))
R = pd.DataFrame(rows); R["ltau"] = np.log(R.tau)
R.to_csv(f"{_HERE}/fischer_omega_cells.csv", index=False)
print(f"{len(R)} cells, omega median {R.omega.median():.2f}, share omega>0.3: {(R.omega>0.3).mean():.0%}")

rng = np.random.default_rng(71)
def share(A, col, key):
    y = A[col]; gm = y.mean(); m = A.groupby(key)[col].transform("mean")
    return float(((m-gm)**2).sum()/((y-gm)**2).sum())
for col in ("omega", "ltau"):
    A = R.dropna(subset=[col]).copy(); obs = share(A, col, "id"); null = []
    for _ in range(200):
        B = A.copy(); B["id"] = B.groupby(["block","item"])["id"].transform(lambda s: rng.permutation(s.values))
        null.append(share(B, col, "id"))
    null = np.array(null)
    print(f"{col:6s} person share {obs:.1%} | permutation null {null.mean():.1%} +/- {null.std():.1%} | z = {(obs-null.mean())/null.std():.1f}")

P = R.groupby(["id","block"])[["omega","ltau"]].mean().unstack()
for col in ("omega", "ltau"):
    a, c = P[(col,0)], P[(col,2)]; ok = a.notna() & c.notna()
    print(f"{col:6s} person-level, block 1 vs block 3: r = {np.corrcoef(a[ok], c[ok])[0,1]:+.3f} (n={ok.sum()})")
pm = R.groupby("id")[["omega","ltau"]].mean().dropna()
from scipy.stats import spearmanr
print(f"\nacross persons, omega vs log tau: r = {np.corrcoef(pm.omega, pm.ltau)[0,1]:+.3f}, "
      f"Spearman {spearmanr(pm.omega, pm.ltau).statistic:+.3f} (n={len(pm)})")
# tau re-read with the omega floor
F = R[R.omega > 0.3]
print(f"\ntau with omega floor (>0.3): {len(F)} of {len(R)} cells kept; person tau median "
      f"{np.exp(F.groupby('id').ltau.mean().median()):.0f} h (all cells: {np.exp(R.groupby('id').ltau.mean().median()):.0f} h)")
A = F.copy(); obs = share(A, "ltau", "id"); null = []
for _ in range(200):
    B = A.copy(); B["id"] = B.groupby(["block","item"])["id"].transform(lambda s: rng.permutation(s.values))
    null.append(share(B, "ltau", "id"))
print(f"  person share of tau on floored cells {obs:.1%} | null {np.mean(null):.1%} | z = {(obs-np.mean(null))/np.std(null):.1f}")
