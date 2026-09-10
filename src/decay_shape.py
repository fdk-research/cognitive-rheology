"""Does retention decay with a characteristic time, or without one?

An exponential decay has a half-life: a scale. A power law has none -- it looks the same over
every decade, and there is no relaxation time to estimate. Duolingo can separate the two because
its delays span seven orders of magnitude, from one second to eleven months.

Two confounds have to be held off or the answer is an artefact:
  - PRACTICE. Items seen many times are both better retained and reviewed at longer delays, so
    delay is entangled with history. Stratify on history_seen.
  - SELECTION. An item answered wrongly comes back sooner, so short delays over-sample weak items.
    Stratifying on history_correct/history_seen (past accuracy) absorbs most of that.

Retention is read on the log-odds scale, where an exponential in time is a straight line against
DELAY and a power law is a straight line against LOG DELAY. Fitting both to the same binned data
and comparing on held-out bins says which shape the data actually take.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import numpy as np, pandas as pd

d = pd.read_csv(f"{DATA}/Duolingo/duolingo_traces_subset.csv")
d = d[(d.delta_s > 0) & d.p_recall.between(0, 1)].copy()
d["acc"] = d.history_correct / d.history_seen.clip(lower=1)
d["logdt"] = np.log10(d.delta_s)

print(f"{len(d):,} events | delay {d.delta_s.min():.0f}s to {d.delta_s.max():,.0f}s "
      f"({d.logdt.max()-d.logdt.min():.1f} decades)")
print(f"mean recall {d.p_recall.mean():.3f}\n")

# --- retention against delay, within strata of practice and past accuracy
d["h_bin"] = pd.cut(d.history_seen, [0, 5, 15, 40, 10**9], labels=["1-5", "6-15", "16-40", "40+"])
d["a_bin"] = pd.cut(d.acc, [-.01, .8, .92, 1.01], labels=["low", "mid", "high"])
d["t_bin"] = pd.cut(d.logdt, np.arange(0, 8.0, 0.5))

print(f"{'practice':>9s} {'accuracy':>9s} " + "".join(f"{c.mid:>7.2f}" for c in
      d.t_bin.cat.categories) + "   (log10 delay, seconds)")
for h in d.h_bin.cat.categories:
    for a in d.a_bin.cat.categories:
        s = d[(d.h_bin == h) & (d.a_bin == a)]
        if len(s) < 2000:
            continue
        g = s.groupby("t_bin", observed=False).p_recall.agg(["mean", "size"])
        row = "".join(f"{m:7.3f}" if n >= 60 else "      ." for m, n in
                      zip(g["mean"], g["size"]))
        print(f"{h:>9s} {a:>9s} {row}")
