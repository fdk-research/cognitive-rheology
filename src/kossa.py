"""PART A -- one person, in depth. Does this individual have a relaxation time?

Kossakowski/Wichers: one participant, 1476 ESM records over 238 days, a medication taper in five
phases. Twenty mood and self-esteem items on a WHITELIST (nothing else enters).

The time axis is built from the recorded date and response clock -- nothing invented. The record
is cut into six consecutive blocks of equal length, and tau is estimated for every block x item.

Three questions, each with its null:
  1. Is tau the same across blocks, within an item?      null: time shuffled within block
  2. Is tau the same across items, within a block?       (the person's tau, not the item's)
  3. Does the across-block spread exceed what ONE constant tau would produce on these exact
     sampling times?  null: simulated from a single tau, same times, same amplitude, same noise
Then validity: does tau track the medication phase?
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
from taulib import tau_ml, simulate_ou

RNG = np.random.default_rng(31)
ITEMS = ["mood_relaxed","mood_down","mood_irritat","mood_satisfi","mood_lonely","mood_anxious",
         "mood_enthus","mood_suspic","mood_cheerf","mood_guilty","mood_doubt","mood_strong",
         "pat_restl","pat_agitate","pat_worry","pat_concent",
         "se_selflike","se_ashamed","se_selfdoub","se_handle"]
d = pd.read_csv(f"{DATA}/Kossakowski/ESMdata.csv")
ts = pd.to_datetime(d.date + " " + d.resptime_s, format="%d/%m/%y %H:%M:%S", errors="coerce")
d = d[ts.notna()].copy(); ts = ts[ts.notna()]
d["h"] = (ts - ts.min()).dt.total_seconds()/3600.0
d = d.sort_values("h").reset_index(drop=True)
assert d.h.is_monotonic_increasing
print(f"{len(d)} records, {d.h.max()/24:.0f} days, median gap {np.median(np.diff(d.h)):.2f} h, "
      f"phases {sorted(d.phase.unique())}")
NB = 6
d["block"] = pd.qcut(d.h, NB, labels=False)

# ---- tau per block x item, real data
T = pd.DataFrame(index=ITEMS, columns=range(NB), dtype=float)
for b in range(NB):
    q = d[d.block == b]
    for it in ITEMS:
        s = q[["h", it]].dropna()
        T.loc[it, b] = tau_ml(s.h.values, s[it].values)
L = np.log(T.astype(float))
print(f"\nlog tau, {NB} blocks x {len(ITEMS)} items: {L.notna().values.mean():.0%} estimable")
print("block medians (h):", " ".join(f"{np.exp(L[b].median()):6.1f}" for b in range(NB)))
print(f"person tau over everything: {np.exp(np.nanmedian(L.values)):.1f} h")

def icc_rows(M):
    """share of variance between rows (items) vs within rows (across blocks)"""
    M = M.dropna(thresh=3)
    gm = np.nanmean(M.values); rm = M.mean(axis=1)
    ssb = np.nansum((M.notna().sum(axis=1)) * (rm-gm)**2)
    ssw = np.nansum((M.sub(rm, axis=0))**2)
    return ssb/(ssb+ssw), len(M)

# ---- 1 & 2: consistency; null = time shuffled within block
icc_item, n_it = icc_rows(L)
icc_block, n_bl = icc_rows(L.T)
print(f"\nCONSISTENCY  variance between items (vs across blocks): {icc_item:.2f}  (n={n_it} items)")
print(f"             variance between blocks (vs across items): {icc_block:.2f}  (n={n_bl} blocks)")
Tn = pd.DataFrame(index=ITEMS, columns=range(NB), dtype=float)
for b in range(NB):
    q = d[d.block == b]
    for it in ITEMS:
        s = q[["h", it]].dropna()
        v = s[it].values.copy(); RNG.shuffle(v)             # same values, time destroyed
        Tn.loc[it, b] = tau_ml(s.h.values, v)
Ln = np.log(Tn.astype(float))
print(f"NULL (time shuffled): {Ln.notna().values.mean():.0%} estimable, "
      f"median tau {np.exp(np.nanmedian(Ln.values)):.2f} h  -> "
      f"{'no structure survives' if Ln.notna().values.mean() < 0.3 or np.exp(np.nanmedian(Ln.values)) < 1 else 'CHECK'}")

# ---- 3: does tau vary across blocks MORE than a constant tau would produce?
obs_sd = float(np.nanstd(L.values - L.mean(axis=1).values[:, None]))     # within-item across-block
tau0 = float(np.exp(np.nanmedian(L.values)))
sds = []
for rep in range(30):
    S = pd.DataFrame(index=ITEMS, columns=range(NB), dtype=float)
    for it in ITEMS:
        full = d[["h", it]].dropna(); sdv = full[it].std()
        z = simulate_ou(full.h.values, tau0, sdv*0.8, sdv*0.6, RNG)
        blk = d.loc[full.index, "block"].values
        for b in range(NB):
            m = blk == b
            S.loc[it, b] = tau_ml(full.h.values[m], z[m])
    Ls = np.log(S.astype(float))
    sds.append(float(np.nanstd(Ls.values - Ls.mean(axis=1).values[:, None])))
print(f"\nACROSS-BLOCK spread of log tau: observed {obs_sd:.2f}   "
      f"constant-tau null {np.mean(sds):.2f} +/- {np.std(sds):.2f}")
print("  -> " + ("tau CHANGES over the study beyond estimation noise" if obs_sd > np.mean(sds)+2*np.std(sds)
      else "consistent with ONE tau throughout"))

# ---- validity: tau against medication phase
ph = d.groupby("block").phase.median(); conc = d.groupby("block").concentrat.median()
print(f"\nVALIDITY  block:  " + "  ".join(f"{b}" for b in range(NB)))
print(f"          phase:  " + "  ".join(f"{int(ph[b])}" for b in range(NB)))
print(f"          dose :  " + "  ".join(f"{int(conc[b])}" for b in range(NB)))
print(f"          tau  :  " + "  ".join(f"{np.exp(L[b].median()):.0f}" for b in range(NB)))
from scipy.stats import spearmanr
print(f"  Spearman(dose, block tau) = {spearmanr(conc.values, [L[b].median() for b in range(NB)]).statistic:+.2f}  (6 blocks)")
T.to_csv(f"{_HERE}/kossa_tau.csv")
