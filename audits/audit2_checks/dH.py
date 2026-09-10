import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "..", "data"))
# one-scale truth with CORRELATED items (common factor) -> Delta logL of the joint two-scale test
import numpy as np, pandas as pd, sys, warnings; warnings.simplefilter("ignore")
S=_HERE
src=open(f"{S}/twoscale_f.py").read(); exec(src[:src.index('pids = [p for p')])
pids=[p for p in f.id.unique() if person_grid(p)[0] is not None]
rng=np.random.default_rng(7)
def sim_corr(n_items,gaps,tau,rho,se,rng):
    """one OU scale; items = sqrt(rho)*common OU + sqrt(1-rho)*item OU, same tau; + white error"""
    T=len(gaps)+1
    def ou(m):
        x=np.empty((m,T)); x[:,0]=rng.normal(0,1,m)
        for k in range(1,T):
            a=np.exp(-gaps[k-1]/tau); x[:,k]=rng.normal(a*x[:,k-1],np.sqrt(max(1-a*a,1e-12)))
        return x
    Y=np.sqrt(rho)*ou(1)+np.sqrt(1-rho)*ou(n_items)+rng.normal(0,se,(n_items,T))
    return (Y-Y.mean(1,keepdims=True))/Y.std(1,keepdims=True)
for rho in (0.0,0.3,0.6):
    gains=[]
    for pid in pids[:6]:
        Y,g=person_grid(pid); Ys=sim_corr(Y.shape[0],g,10.0,rho,0.7,rng)
        l1,_=fit1(Ys,g); l2,*_=fit2(Ys,g); gains.append(l2-l1)
    print(f"one-scale truth 10 h, item correlation rho={rho}: gains {np.round(gains,1)}  >3: {(np.array(gains)>3).sum()}/6", flush=True)
