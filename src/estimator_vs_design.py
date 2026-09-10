"""Is tau unmeasurable, or was my estimator the bottleneck?

Everything above used the same crude estimator: bin the pair products by log lag, least-squares
an exponential through the bins. Binning discards information and the fit is unstable, so a
reliability of 0.1 may say more about the method than about the design.

The comparison is against exact maximum likelihood -- an Ornstein-Uhlenbeck latent state with a
white measurement layer, filtered observation by observation, irregular spacing entered exactly.
Same simulated records, same true taus, same two independent replicates per person.

If ML reaches a usable reliability where binning does not, then tau IS measurable and the
literature's problem is the estimator. If neither does, the design is the wall.
"""
import numpy as np
from scipy.optimize import curve_fit, minimize

RNG = np.random.default_rng(23)
fexp = lambda x, c, a, tau: c + a * np.exp(-x / max(tau, 1e-9))
N_PERS, TAU_MED, TAU_SD, OMEGA = 120, 80.0, 0.95, 0.7


def record(tau, n, span, rng):
    t = np.sort(rng.uniform(0, span, n))
    z = np.empty(n); z[0] = rng.normal()
    for k in range(1, n):
        a = np.exp(-(t[k]-t[k-1])/tau)
        z[k] = rng.normal(a*z[k-1], np.sqrt(max(1-a*a, 1e-9)))
    return t, z + rng.normal(0, np.sqrt((1-OMEGA)/OMEGA), n)


def tau_binned(t, v, nb=9, minn=10):
    v = v - v.mean(); i, j = np.triu_indices(len(t), 1)
    lag, prod = t[j]-t[i], v[i]*v[j]
    ok = lag > 0; lag, prod = lag[ok], prod[ok]
    ed = np.unique(np.quantile(np.log(lag), np.linspace(0, 1, nb+1)))
    if len(ed) < 5: return np.nan
    idx = np.clip(np.digitize(np.log(lag), ed[1:-1]), 0, len(ed)-2)
    B = np.array([(np.exp(np.mean(np.log(lag[idx==b]))), prod[idx==b].mean())
                  for b in range(len(ed)-1) if (idx==b).sum() >= minn])
    if len(B) < 6: return np.nan
    try: p,_ = curve_fit(fexp, B[:,0], B[:,1],
                         p0=[B[:,1].min(), np.ptp(B[:,1]), np.median(B[:,0])], maxfev=40000)
    except Exception: return np.nan
    return p[2] if 0.3 < p[2] < 5*B[-1,0] else np.nan


def tau_ml(t, v):
    """Exact OU + white noise, one series, by maximum likelihood."""
    y = v - v.mean(); gaps = np.diff(t)
    def nll(th):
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
    for t0 in (10.0, 80.0, 400.0):
        r = minimize(nll, [np.log(t0), np.log(.7*v0), np.log(.3*v0)], method="Nelder-Mead",
                     options=dict(xatol=1e-4, fatol=1e-4, maxiter=3000))
        if best is None or r.fun < best.fun: best = r
    tau = float(np.exp(best.x[0]))
    return tau if 0.3 < tau < 20*(t[-1]-t[0]) else np.nan


print(f"true tau lognormal(median {TAU_MED:.0f} h, SD log {TAU_SD:.2f}); rating reliability {OMEGA}")
print(f"\n{'occasions':>10s} {'span (d)':>9s} {'binned fit':>12s} {'maximum likelihood':>20s}")
for n, span in [(120, 480), (130, 960), (250, 960), (500, 2400)]:
    taus = np.exp(RNG.normal(np.log(TAU_MED), TAU_SD, N_PERS))
    ab = [[], []]; am = [[], []]
    for tau in taus:
        r1, r2 = record(tau, n, span, RNG), record(tau, n, span, RNG)
        b1, b2 = tau_binned(*r1), tau_binned(*r2)
        m1, m2 = tau_ml(*r1), tau_ml(*r2)
        if np.isfinite(b1) and np.isfinite(b2): ab[0].append(np.log(b1)); ab[1].append(np.log(b2))
        if np.isfinite(m1) and np.isfinite(m2): am[0].append(np.log(m1)); am[1].append(np.log(m2))
    rb = np.corrcoef(*ab)[0,1] if len(ab[0]) > 20 else np.nan
    rm = np.corrcoef(*am)[0,1] if len(am[0]) > 20 else np.nan
    print(f"{n:10d} {span/24:9.0f} {rb:12.2f} {rm:20.2f}")
print("\nEntries are test-retest reliability. FISCHER sits near the second row.")
