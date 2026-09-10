"""Do FISCHER's forty persons carry two relaxation times too -- and can 40 days at 7 h tell?

Per person, the two-scale model is fitted JOINTLY over that person's items: the same tau_fast and
tau_slow for every item, each item standardised to unit variance so one variance decomposition
(fast / slow / error) is shared. Rows are the occasions where every item was answered, so all
items share one time grid and the Kalman covariance recursion runs once, vectorised over items.

Power first, on the real grids of 8 persons:
  ONE-SCALE truth   10 h                      -> the two-scale fit must gain ~0
  KOSSAKOWSKI truth 2 h + 30 h, share 0.36    -> what a 7-h design makes of a 2-h component
  SEPARABLE truth   8 h + 60 h, share 0.40    -> what this design CAN resolve
Then the real persons.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
rng = np.random.default_rng(149)
ITEMS = ["energetic","enthusiastic","content","irritable","restless","worried","guilty","afraid",
         "anhedonia","angry","hopeless","down","positive","fatigue","muscle_tension",
         "difficulty_concentrating","accepted","threatened","rumination","avoid_activity",
         "reassure","procrastination","difficult","unsatisfy"]
f = pd.read_csv(f"{DATA}/FISCHER/0033_fisher_ts.tsv", sep="\t")
ts = pd.to_datetime(f.start, format="ISO8601", utc=True); f["h"] = (ts - ts.min()).dt.total_seconds()/3600.0
ITEMS = [i for i in ITEMS if i in f.columns]


def kal_joint(Y, gaps, taus, s2s, se):
    """Y: (n_items, T) standardised; shared grid; returns total log-likelihood."""
    d = len(taus); n, T = Y.shape
    X = np.zeros((n, d)); P = np.diag(s2s).astype(float); H = np.ones(d); ll = 0.0
    for k in range(T):
        if k > 0:
            a = np.exp(-gaps[k-1] / np.asarray(taus))
            X = X * a; P = (a[:, None] * P) * a[None, :]; P[np.arange(d), np.arange(d)] += np.asarray(s2s) * (1 - a*a)
        S = H @ P @ H + se
        if not np.isfinite(S) or S <= 0: return -1e12
        r = Y[:, k] - X @ H; ll += -0.5 * (n * np.log(2*np.pi*S) + (r*r).sum()/S)
        K = (P @ H) / S; X = X + np.outer(r, K); P = P - np.outer(K, H @ P)
    return ll


def fit1(Y, g):
    obj = lambda th: -kal_joint(Y, g, [np.exp(np.clip(th[0], -6, 10))], [np.exp(np.clip(th[1], -12, 6))], np.exp(np.clip(th[2], -12, 6)))
    best = None
    for t0 in (5.0, 30.0):
        r = minimize(obj, [np.log(t0), np.log(.6), np.log(.4)], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-4, maxiter=2000))
        if best is None or r.fun < best.fun: best = r
    return -best.fun, float(np.exp(best.x[0]))


def fit2(Y, g):
    def obj(th):
        tf = np.exp(np.clip(th[0], -6, 10)); tsl = tf * (1 + np.exp(np.clip(th[1], -8, 8)))
        return -kal_joint(Y, g, [tf, tsl], [np.exp(np.clip(th[2], -12, 6)), np.exp(np.clip(th[3], -12, 6))], np.exp(np.clip(th[4], -12, 6)))
    best = None
    for tf0, ratio in ((4.0, 6.0), (10.0, 6.0)):
        r = minimize(obj, [np.log(tf0), np.log(ratio-1), np.log(.35), np.log(.35), np.log(.3)], method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-4, maxiter=5000, maxfev=5000))
        if best is None or r.fun < best.fun: best = r
    tf = float(np.exp(best.x[0])); tsl = tf * (1 + float(np.exp(best.x[1])))
    s2f, s2s = float(np.exp(best.x[2])), float(np.exp(best.x[3]))
    return -best.fun, tf, tsl, s2s / (s2f + s2s)


def person_grid(pid):
    g = f[f.id == pid].sort_values("h").drop_duplicates("h")
    keep = [i for i in ITEMS if g[i].isna().mean() < 0.2]        # drop items this person rarely answered
    full = g[["h"] + keep].dropna()
    if len(full) < 50 or len(keep) < 10: return None, None
    Y = full[keep].values.T.astype(float); Y = (Y - Y.mean(axis=1, keepdims=True)) / (Y.std(axis=1, keepdims=True) + 1e-9)
    return Y, np.diff(full.h.values)


def sim_joint(n_items, gaps, comps, se, rng):
    T = len(gaps) + 1; Y = np.zeros((n_items, T))
    for tau, sd in comps:
        x = np.empty((n_items, T)); x[:, 0] = rng.normal(0, sd, n_items)
        for k in range(1, T):
            a = np.exp(-gaps[k-1]/tau); x[:, k] = rng.normal(a*x[:, k-1], sd*np.sqrt(max(1-a*a, 1e-12)))
        Y += x
    Y += rng.normal(0, se, Y.shape)
    return (Y - Y.mean(axis=1, keepdims=True)) / Y.std(axis=1, keepdims=True)


pids = [p for p in f.id.unique() if person_grid(p)[0] is not None]
print(f"{len(pids)} persons with >= 60 complete occasions; "
      f"median T = {int(np.median([person_grid(p)[0].shape[1] for p in pids[:10]]))}, median gap "
      f"{np.median(np.concatenate([person_grid(p)[1] for p in pids[:10]])):.1f} h\n")

print("=== POWER on 8 real grids (joint over items)")
for label, comps in (("ONE-SCALE 10 h", [(10.0, 1.0)]),
                     ("KOSSAKOWSKI 2 h + 30 h (0.36)", [(2.0, np.sqrt(.64)), (30.0, np.sqrt(.36))]),
                     ("SEPARABLE 8 h + 60 h (0.40)", [(8.0, np.sqrt(.6)), (60.0, np.sqrt(.4))])):
    gains, tfs, tss, shs, t1s = [], [], [], [], []
    for pid in pids[:8]:
        Y, g = person_grid(pid); Ys = sim_joint(Y.shape[0], g, comps, 0.7, rng)
        l1, t1 = fit1(Ys, g); l2, tf, tsl, sh = fit2(Ys, g)
        gains.append(l2-l1); tfs.append(tf); tss.append(tsl); shs.append(sh); t1s.append(t1)
    print(f"  {label:30s} gain median {np.median(gains):6.1f} (range {min(gains):.1f}-{max(gains):.1f}) | "
          f"one-scale tau {np.median(t1s):5.1f} h | two-scale {np.median(tfs):4.1f} / {np.median(tss):5.1f} h, share {np.median(shs):.2f}", flush=True)

print("\n=== REAL, per person, joint over items")
rows = []
for pid in pids:
    Y, g = person_grid(pid); l1, t1 = fit1(Y, g); l2, tf, tsl, sh = fit2(Y, g)
    rows.append(dict(id=pid, T=Y.shape[1], tau1=t1, tf=tf, ts=tsl, share=sh, gain=l2-l1))
R = pd.DataFrame(rows); R.to_csv(f"{_HERE}/twoscale_f.csv", index=False)
print(f"  persons where two scales win (gain > 3): {(R.gain > 3).sum()} / {len(R)}   (gain > 6: {(R.gain > 6).sum()})")
print(f"  gain median {R.gain.median():.1f}, IQR [{R.gain.quantile(.25):.1f}, {R.gain.quantile(.75):.1f}]")
W = R[R.gain > 3]
print(f"  among winners: tau_fast median {W.tf.median():.1f} h, tau_slow median {W.ts.median():.1f} h, slow share {W.share.median():.2f}")
print(f"  one-scale tau median {R.tau1.median():.1f} h (all persons)")
