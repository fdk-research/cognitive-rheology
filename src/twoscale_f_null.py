"""Turn '14 of 29 persons gain > 3' into a probability.

The one-scale truth is simulated on ALL 29 real grids, three times each, and the two-scale test
run exactly as on the real data. The count of persons exceeding 3 (and 6) under that null is the
reference. The Kossakowski two-scale truth is run the same way, so the real count can be placed
between 'no second scale anywhere' and 'the second scale Kossakowski showed, in everyone'.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
pass  # path handled below
src = open(f"{_HERE}/twoscale_f.py").read()
exec(src[:src.index('pids = [p for p')])                    # data, kal_joint, fit1, fit2, person_grid, sim_joint
pids = [p for p in f.id.unique() if person_grid(p)[0] is not None]
rng = np.random.default_rng(151)
REAL = pd.read_csv(f"{_HERE}/twoscale_f.csv")
print(f"REAL: {(REAL.gain > 3).sum()} / {len(REAL)} above 3, {(REAL.gain > 6).sum()} above 6, median gain {REAL.gain.median():.1f}\n")
for label, comps in (("ONE-SCALE 10 h", [(10.0, 1.0)]),
                     ("KOSSAKOWSKI 2 h + 30 h (0.36)", [(2.0, np.sqrt(.64)), (30.0, np.sqrt(.36))])):
    counts3, counts6, meds = [], [], []
    for rep in range(3):
        gains = []
        for pid in pids:
            Y, g = person_grid(pid); Ys = sim_joint(Y.shape[0], g, comps, 0.7, rng)
            l1, _ = fit1(Ys, g); l2, *_ = fit2(Ys, g); gains.append(l2 - l1)
        gains = np.array(gains); counts3.append((gains > 3).sum()); counts6.append((gains > 6).sum()); meds.append(np.median(gains))
        print(f"  {label:30s} rep {rep+1}: {counts3[-1]:2d}/{len(pids)} above 3, {counts6[-1]:2d} above 6, median {meds[-1]:.1f}", flush=True)
    print(f"  {label:30s} -> above 3: {np.mean(counts3):.1f} +/- {np.std(counts3):.1f}; above 6: {np.mean(counts6):.1f}; median gain {np.mean(meds):.1f}\n")
