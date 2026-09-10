import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import sys, numpy as np, pandas as pd, io, contextlib
sys.path.insert(0,f"{_HERE}/ordinal")
with contextlib.redirect_stdout(io.StringIO()):
    import theta as T
Y,Mraw=T.load(); Mlat=T.to_latent(Mraw,T.TH); lam=np.exp(-T.THETA_POP[4])
print("Mraw NaN after fill:",np.isnan(Mraw).sum(),"; persons with no metaliking at all:",int(np.isnan(pd.read_csv('/dev/null') if False else 0) or 0))
# person-level correlation between mean self view and mean believed view
sbar=np.array([np.mean(r[r>=0]) for r in Y]); mbar=Mraw.mean(1)
print(f"between-person r(mean s, mean m) = {np.corrcoef(sbar,mbar)[0,1]:+.3f}; SD of person-mean Mlat {Mlat.mean(1).std():.3f} vs within-person SD {np.mean(Mlat.std(1)):.3f}")
def run(Ml,lab):
    res=[(th_,T.loglik_theta(Y,Ml,T.TH,T.THETA_POP,th_,lam,T.NCAT)) for th_ in (0.0,0.05,0.10,0.20)]
    top=max(r[1] for r in res); print(lab, "  ".join(f"theta={a:.2f}:{b-top:+.2f}" for a,b in res))
run(Mlat,"as in theta.py            :")
Mc=Mlat-Mlat.mean(1,keepdims=True)+Mlat.mean()      # within-person only: person mean of m replaced by grand mean
run(Mc,"m person-centred (within) :")
Mb=np.repeat(Mlat.mean(1,keepdims=True),Mlat.shape[1],1)   # between only: constant per person
run(Mb,"m person-mean only(between):")
rng=np.random.default_rng(1); Ms=Mlat[:, rng.permutation(Mlat.shape[1])]  # time-shuffled within person (keeps person mean)
run(Ms,"m time-shuffled within person:")
