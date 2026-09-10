import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
# optimiser noise in profile_s: re-run profile_at(0.60) and (0.02) with two different simplex steps / starts
import sys, io, contextlib, numpy as np
from scipy.optimize import minimize
sys.path.insert(0,f"{_HERE}/ordinal")
src=open("profile_s.py").read()
with contextlib.redirect_stdout(io.StringIO()):
    exec(src[:src.index("print(f\"{'s_logtau':>9s}")])
print(f"free fit logL {ll_free:.1f} at s=0.599")
def prof(s_fixed, x0, step):
    def obj(x):
        th=fit._thresholds(x[:K],NCAT); theta=np.array([x[K],np.exp(x[K+1]),x[K+2],np.exp(x[K+3]),x[K+4],s_fixed])
        v=-fit.total_loglik(Y,GAPS,th,theta,NCAT); return v if np.isfinite(v) else 1e12
    simplex=np.vstack([x0]+[x0+np.eye(len(x0))[i]*step[i] for i in range(len(x0))])
    r=minimize(obj,x0,method="Nelder-Mead",options=dict(maxiter=10000,maxfev=10000,xatol=1e-4,fatol=1e-3,initial_simplex=simplex))
    return -r.fun, r.nfev
# start 1: as in profile_s (thresholds at 0 = equal spacing); start 2: from the free-fit thresholds
x_free=Z["x"] if "x" in Z.files else None
x0a=np.array([0.,0.,0.,0.,free_theta[0],np.log(free_theta[1]),free_theta[2],np.log(free_theta[3]),free_theta[4]])
# free-fit thresholds [0,.183,.409,.663,1] -> increments .183,.226,.254,.337 -> softmax logits
inc=np.diff(free_th); x0b=x0a.copy(); x0b[:K]=np.log(inc)-np.log(inc).mean()
for s in (0.60, 0.02):
    for lab,x0,st in (("start=equal thr, step .6",x0a,np.r_[np.full(K,.6),[.2,.3,.3,.3,.3]]),("start=free thr, step .3",x0b,np.r_[np.full(K,.3),[.1,.15,.15,.15,.15]])):
        ll,nf=prof(s,x0,st); print(f"s={s:.2f} {lab:28s} logL {ll:.1f} (rel free {ll-ll_free:+.1f}, nfev {nf})", flush=True)
