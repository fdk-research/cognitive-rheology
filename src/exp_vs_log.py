"""Exponential or scale-free? A held-out comparison of the two shapes.

On the log-odds scale the two hypotheses are straight lines against different axes:

    exponential   logit p = b0 - b1 * delay          one characteristic time, 1/b1
    scale-free    logit p = b0 - b1 * log(delay)     no characteristic time at all

Both get the same covariates (practice, past accuracy) and the same rows. The comparison is made
on HELD-OUT subjects, not in-sample, so a shape cannot win by flexibility. A third fit adds both
terms: if the exponential term earns nothing once log-delay is present, the decay has no scale.

Within-session re-tests (delay under 100 s) are dropped: an item answered wrongly is re-shown at
once, so that region is selection, not forgetting.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import numpy as np, pandas as pd

d = pd.read_csv(f"{DATA}/Duolingo/duolingo_traces_subset.csv")
d = d[(d.delta_s >= 100) & d.p_recall.between(0, 1)].copy()
d["acc"] = d.history_correct / d.history_seen.clip(lower=1)
d["logdt"] = np.log(d.delta_s)
d["logh"] = np.log(d.history_seen.clip(lower=1))
d["y"] = (d.p_recall >= 0.999).astype(float)          # recalled or not
print(f"{len(d):,} events, {d.subject.nunique():,} subjects, "
      f"delay {d.delta_s.min():.0f}s to {d.delta_s.max():,.0f}s")

rng = np.random.default_rng(4)
subs = d.subject.unique(); rng.shuffle(subs)
test = set(subs[: len(subs) // 4])
tr, te = d[~d.subject.isin(test)], d[d.subject.isin(test)]
print(f"train {len(tr):,} events / test {len(te):,} events (subjects held out)\n")


def logistic(X, y, iters=60):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = np.clip(p * (1 - p), 1e-6, None)
        b += np.linalg.solve((X * W[:, None]).T @ X + 1e-6*np.eye(X.shape[1]), X.T @ (y - p))
    return b


def design(f, names):
    return np.c_[np.ones(len(f)), f.logh.values, f.acc.values,
                 *[f[n].values for n in names]]


def dev(f, b, names):
    p = np.clip(1 / (1 + np.exp(-design(f, names) @ b)), 1e-9, 1 - 1e-9)
    y = f.y.values
    return -2 * np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


d["dt_scaled"] = d.delta_s / 86400.0                   # days, so the coefficient is readable
tr, te = d[~d.subject.isin(test)], d[d.subject.isin(test)]
models = {"covariates only": [], "exponential (delay)": ["dt_scaled"],
          "scale-free (log delay)": ["logdt"], "both": ["dt_scaled", "logdt"]}
base = None
print(f"{'model':26s} {'held-out deviance':>18s} {'gain vs covariates':>20s}")
fits = {}
for name, nm in models.items():
    b = logistic(design(tr, nm), tr.y.values)
    fits[name] = (b, nm)
    D = dev(te, b, nm)
    if base is None:
        base = D
    print(f"{name:26s} {D:18.5f} {base-D:20.5f}")

b, nm = fits["both"]
print(f"\n'both' coefficients: exponential {b[3]:+.4f} per day, "
      f"scale-free {b[4]:+.4f} per e-fold of delay")
b1, _ = fits["exponential (delay)"]
print(f"implied characteristic time if exponential: {-1/b1[3]:.1f} days "
      f"-- compare with the {d.delta_s.max()/86400:.0f}-day span of the data")
