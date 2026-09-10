"""One estimator, used by every script below, so nothing differs between analyses but the data.

tau_ml: Ornstein-Uhlenbeck latent state with a white measurement layer, filtered observation by
observation with the exact irregular gaps, fitted by maximum likelihood from three starts.
Returns nan when the series is too short, constant, or the fit lands outside the window the
data can see -- below one fifth of the median gap, or beyond twenty times the span.

tau_ac1: an INDEPENDENT estimator sharing no code or model with tau_ml -- the plain correlation
of consecutive observations whose gap falls in a narrow band, converted through
tau = -gap / ln(r). Crude, but if it ranks persons the same way tau_ml does, the ranking is not
an artefact of either method.
"""
import numpy as np
from scipy.optimize import minimize


def tau_ml(t, v):
    t = np.asarray(t, float); v = np.asarray(v, float)
    if len(t) < 20 or np.std(v) < 1e-9: return np.nan
    y = v - v.mean(); gaps = np.diff(t)
    if np.any(gaps <= 0): return np.nan
    def nll(th):
        th = np.clip(th, -25, 25)
        tau, s2, se = np.exp(th)
        x, P, ll = 0.0, s2, 0.0
        for k in range(len(y)):
            if k > 0:
                a = np.exp(-gaps[k-1]/tau)
                x, P = a*x, a*a*P + s2*(1-a*a)
            S = P + se
            if not np.isfinite(S) or S <= 0: return 1e12
            r = y[k] - x
            ll += -0.5*(np.log(2*np.pi*S) + r*r/S)
            K = P/S; x, P = x + K*r, (1-K)*P
        return -ll
    v0 = float(np.var(y)); best = None
    for t0 in (3.0, 30.0, 300.0):
        r = minimize(nll, [np.log(t0), np.log(.7*v0), np.log(.3*v0)], method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-4, maxiter=3000))
        if best is None or r.fun < best.fun: best = r
    tau = float(np.exp(np.clip(best.x[0], -25, 25)))
    lo, hi = 0.2*np.median(gaps), 20*(t[-1]-t[0])
    return tau if lo < tau < hi else np.nan


def tau_ac1(t, v, lo=1.0, hi=6.0, min_pairs=15):
    t = np.asarray(t, float); v = np.asarray(v, float)
    if len(t) < 20 or np.std(v) < 1e-9: return np.nan
    g = np.diff(t); ok = (g >= lo) & (g <= hi)
    if ok.sum() < min_pairs: return np.nan
    a, b = v[:-1][ok], v[1:][ok]
    if np.std(a) < 1e-9 or np.std(b) < 1e-9: return np.nan
    r = np.corrcoef(a, b)[0, 1]
    if not (0.02 < r < 0.98): return np.nan
    return float(-np.median(g[ok]) / np.log(r))


def simulate_ou(t, tau, sd_lat, sd_err, rng):
    """A series with KNOWN tau on the real sampling times -- the null for every test."""
    t = np.asarray(t, float); n = len(t)
    z = np.empty(n); z[0] = rng.normal(0, sd_lat)
    for k in range(1, n):
        a = np.exp(-(t[k]-t[k-1])/tau)
        z[k] = rng.normal(a*z[k-1], sd_lat*np.sqrt(max(1-a*a, 1e-12)))
    return z + rng.normal(0, sd_err, n)


def tau_vario(t, v, max_gap=None, nbin=24, min_pairs=10):
    """THIRD estimator, on a different principle: the variogram.

    For every pair of observations, half the squared difference against the time between them.
    For a remembering process plus white error this curve is
        gamma(gap) = s2_err + s2_proc * (1 - exp(-gap / tau))
    a nugget (error), a sill (error + process) and a range (tau). All pairs, all lags, no
    filtering, no likelihood, no choice of neighbours -- nothing shared with tau_ml or tau_ac1.
    Pairs are binned by log gap and the curve fitted by least squares weighted by pair count.
    Returns (tau, omega) with omega = s2_proc / (s2_proc + s2_err)."""
    from scipy.optimize import curve_fit
    t = np.asarray(t, float); v = np.asarray(v, float)
    if len(t) < 20 or np.std(v) < 1e-9: return np.nan, np.nan
    i, j = np.triu_indices(len(t), 1)
    gap, g = t[j] - t[i], 0.5 * (v[j] - v[i]) ** 2
    ok = gap > 0
    if max_gap is not None: ok &= gap <= max_gap
    gap, g = gap[ok], g[ok]
    if len(gap) < 50: return np.nan, np.nan
    ed = np.unique(np.quantile(np.log(gap), np.linspace(0, 1, nbin + 1)))
    idx = np.clip(np.digitize(np.log(gap), ed[1:-1]), 0, len(ed) - 2)
    B = np.array([(np.exp(np.mean(np.log(gap[idx == b]))), g[idx == b].mean(), (idx == b).sum())
                  for b in range(len(ed) - 1) if (idx == b).sum() >= min_pairs])
    if len(B) < 6: return np.nan, np.nan
    f = lambda x, a, b, tau: a + b * (1 - np.exp(-x / max(tau, 1e-9)))
    var = float(np.var(v))
    try:
        p, _ = curve_fit(f, B[:, 0], B[:, 1], p0=[0.3 * var, 0.7 * var, np.median(B[:, 0])],
                         sigma=1 / np.sqrt(B[:, 2]), bounds=([0, 0, 1e-3], [3 * var, 3 * var, 1e6]),
                         maxfev=20000)
    except Exception:
        return np.nan, np.nan
    a, b, tau = p
    if b <= 0 or not (0.2 * np.median(np.diff(t)) < tau < 20 * (t[-1] - t[0])): return np.nan, np.nan
    return float(tau), float(b / (a + b))
