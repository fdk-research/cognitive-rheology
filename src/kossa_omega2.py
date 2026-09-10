"""omega for the single subject: is it the same across blocks and across items, like tau was?
Same 6 blocks x 20 items; both quantities kept; the item x block table of omega is decomposed
the same way as tau's, and the two are correlated across cells and across items."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
from kossa_omega import fit_full, ITEMS
d = pd.read_csv(f"{DATA}/Kossakowski/ESMdata.csv")
ts = pd.to_datetime(d.date + " " + d.resptime_s, format="%d/%m/%y %H:%M:%S", errors="coerce")
d = d[ts.notna()].copy(); d["h"] = (ts[ts.notna()] - ts.min()).dt.total_seconds()/3600.0
d = d.sort_values("h").reset_index(drop=True); d["block"] = pd.qcut(d.h, 6, labels=False)
rows = []
for b in range(6):
    q = d[d.block == b]
    for it in ITEMS:
        s = q[["h", it]].dropna(); tau, om = fit_full(s.h.values, s[it].values.astype(float))
        rows.append(dict(item=it, block=b, tau=tau, omega=om))
R = pd.DataFrame(rows); R["ltau"] = np.log(R.tau)
R.to_csv(f"{_HERE}/kossa_omega_cells.csv", index=False)
def shares(col):
    y = R[col]; gm = y.mean()
    im = R.groupby("item")[col].transform("mean"); bm = R.groupby("block")[col].transform("mean")
    sst = ((y-gm)**2).sum()
    return ((im-gm)**2).sum()/sst, ((bm-gm)**2).sum()/sst
for col in ("omega", "ltau"):
    si, sb = shares(col)
    print(f"{col:6s} median {R[col].median():.2f} | between items {si:.0%} | between blocks {sb:.0%} | residual {1-si-sb:.0%}")
print(f"\nomega by block: " + " ".join(f"{v:.2f}" for v in R.groupby('block').omega.median()))
it = R.groupby("item")[["omega","ltau"]].mean()
print(f"across items (n=20): r(omega, log tau) = {np.corrcoef(it.omega, it.ltau)[0,1]:+.2f}")
print(f"across all cells (n={len(R)}): r = {np.corrcoef(R.omega, R.ltau)[0,1]:+.2f}")
print("\nitems ranked by omega:")
print(it.sort_values("omega", ascending=False).assign(tau_h=lambda x: np.exp(x.ltau)).round(2)[["omega","tau_h"]].to_string())
