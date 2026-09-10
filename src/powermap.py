"""The power map, redone properly: what design makes a PERSON-LEVEL tau reliable?

The first map was Monte-Carlo noise (every cell within 1.5 SE of every other). This one uses the
validated ML estimator, averages tau over k items per person (the aggregation that made tau
reliable on FISCHER), draws enough persons and replicates for a standard error of ~0.03 on each
cell, and reports that error beside the value.

Truth per person: two scales, 2 h + 30 h, slow share 0.36 (what the data showed), item
reliability 0.7, true between-person spread of log tau_slow 0.6. What is scored is the
test-retest correlation across persons of the person-level ONE-scale tau (what a study would
report) between two independent records of the same design -- the ceiling any design can give.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np
from scipy.optimize import minimize
pass  # path handled below
from taulib import tau_ml
rng = np.random.default_rng(211)
N_PERS, REPS = 60, 3


def record(taus_person, n_items, n_obs, span_h, share, omega, rng):
    t = np.sort(rng.uniform(0, span_h, n_obs)); tf, ts = taus_person
    Y = np.empty((n_items, n_obs))
    for i in range(n_items):
        z = np.zeros(n_obs)
        for tau, sd in ((tf, np.sqrt(1-share)), (ts, np.sqrt(share))):
            x = np.empty(n_obs); x[0] = rng.normal(0, sd)
            for k in range(1, n_obs):
                a = np.exp(-(t[k]-t[k-1])/tau); x[k] = rng.normal(a*x[k-1], sd*np.sqrt(max(1-a*a, 1e-12)))
            z += x
        Y[i] = z + rng.normal(0, np.sqrt((1-omega)/omega), n_obs)
    return t, Y


def person_tau(t, Y):
    v = [np.log(tau_ml(t, y)) for y in Y]; v = [x for x in v if np.isfinite(x)]
    return np.mean(v) if len(v) >= max(1, Y.shape[0]//2) else np.nan


def cell(n_items, interval_h, span_d):
    n_obs = int(span_d*16/interval_h)            # waking-hours sampling
    rs = []
    for _ in range(REPS):
        ts_true = np.exp(rng.normal(np.log(30.0), 0.6, N_PERS)); tf_true = np.exp(rng.normal(np.log(2.0), 0.3, N_PERS))
        a, b = [], []
        for p in range(N_PERS):
            x = person_tau(*record((tf_true[p], ts_true[p]), n_items, n_obs, span_d*24, 0.36, 0.7, rng))
            y = person_tau(*record((tf_true[p], ts_true[p]), n_items, n_obs, span_d*24, 0.36, 0.7, rng))
            if np.isfinite(x) and np.isfinite(y): a.append(x); b.append(y)
        rs.append(np.corrcoef(a, b)[0,1] if len(a) > 20 else np.nan)
    return np.nanmean(rs), np.nanstd(rs)/np.sqrt(REPS), n_obs


print(f"test-retest of the person-level tau (one-scale ML, averaged over items); {N_PERS} persons x {REPS} reps per cell")
print(f"truth: 2 h + 30 h per person, slow share 0.36, item reliability 0.7, spread of log tau_slow 0.6\n")
DESIGNS = [(6, 3.0, 30), (6, 3.0, 90), (12, 3.0, 30), (12, 3.0, 90), (12, 1.5, 30), (12, 1.5, 90), (24, 3.0, 40), (24, 3.0, 90), (12, 6.0, 90), (12, 24.0, 180)]
print(f"{'items':>5s} {'interval h':>10s} {'span d':>7s} {'obs':>6s} {'reliability':>12s} {'+/- SE':>7s}")
for ni, iv, sp in DESIGNS:
    r, se, n = cell(ni, iv, sp)
    print(f"{ni:5d} {iv:10.1f} {sp:7d} {n:6d} {r:12.2f} {se:7.2f}", flush=True)
print("\nFISCHER sits near (24 items, 6-7 h, 40 d); Kossakowski near (20 items, 2 h, 240 d, one person).")
