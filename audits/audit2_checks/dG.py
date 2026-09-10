import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "..", "data"))
import numpy as np, sys
from scipy.optimize import minimize
from scipy.stats import multivariate_normal
S=_HERE
src=open(f"{S}/twoscale_k.py").read(); exec(src[src.index("def kal("):src.index("K = pd.read_csv")])
src2=open(f"{S}/twoscale_f.py").read(); exec(src2[src2.index("def kal_joint"):src2.index("def fit1")])
rng=np.random.default_rng(3)
t=np.cumsum(rng.uniform(1,5,40)); g=np.diff(t); y=rng.normal(size=40)
# exact Gaussian likelihood for sum of OU components + white
def exact(y,t,taus,s2s,se):
    C=np.zeros((len(t),len(t)))
    for tau,s2 in zip(taus,s2s): C+=s2*np.exp(-np.abs(t[:,None]-t[None,:])/tau)
    C+=se*np.eye(len(t)); return multivariate_normal(np.zeros(len(t)),C).logpdf(y)
for taus,s2s,se in (([5.0],[1.2],0.5),([2.0,30.0],[0.7,0.5],0.4),([3.0,300.0],[0.2,1.5],0.9)):
    print(f"taus={taus}: kal={kal(y,g,taus,s2s,se):.6f} exact={exact(y,t,taus,s2s,se):.6f}")
# taulib nll vs kal d=1
sys.path.insert(0,S); from taulib import tau_ml
Y=np.vstack([y,rng.normal(size=40),rng.normal(size=40)])
print("kal_joint vs sum of kal:", kal_joint(Y,g,[2.0,30.0],[0.7,0.5],0.4), sum(kal(Y[i],g,[2.0,30.0],[0.7,0.5],0.4) for i in range(3)))
# swap check: can fit2 return tau_slow<tau_fast? by construction ts=tf*(1+exp(.)) > tf.  Check the component share when th[1] hits its clip -10: ts = tf*(1+4.5e-5)
print("ts/tf at clip -10:",1+np.exp(-10), " at +10:",1+np.exp(10))
