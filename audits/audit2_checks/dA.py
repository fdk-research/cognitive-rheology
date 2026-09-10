import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "..", "data"))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
S=_HERE
B=pd.read_csv(f"{S}/fischer_both.csv")
print(B.columns.tolist(), len(B))
def rep(M,lab):
    P=M.groupby("id")[["ltau","ltau_v","omega","omega_v"]].mean().dropna()
    print(f"{lab:45s} n_cells={len(M):5d} persons={len(P)} tau r={np.corrcoef(P.ltau,P.ltau_v)[0,1]:+.2f} rho={spearmanr(P.ltau,P.ltau_v).statistic:+.2f} | omega r={np.corrcoef(P.omega,P.omega_v)[0,1]:+.2f} | omega-tau(ML) r={np.corrcoef(P.omega,P.ltau)[0,1]:+.2f}")
    return P
M=B.dropna(subset=["ltau","ltau_v","omega","omega_v"])
rep(M,"as in third2 (all cells, no window)")
W=M[(M.tau>0.85)&(M.tau<6000)]; rep(W,"ML window 0.2*gap<tau<20*span (~0.85-6000 h)")
W2=M[(M.tau>0.5)&(M.tau<1000)]; rep(W2,"ML window 0.5-1000 h")
rep(M[M.omega>0.3],"ML omega>0.3 (as in third2)")
rep(W[W.omega>0.3],"window + omega>0.3")
# how much do the +25 cells drive person means?
P=M.groupby("id").ltau.mean(); Pw=W.groupby("id").ltau.mean()
print("person-mean ltau: SD all",P.std().round(3),"SD windowed",Pw.std().round(3),"r between",np.corrcoef(P,Pw.reindex(P.index))[0,1].round(3))
print("persons with >=1 cell at ltau=25:",M[M.ltau>24].id.nunique())
# fischer_omega.py results recomputed with the window
R=pd.read_csv(f"{S}/fischer_omega_cells.csv"); rng=np.random.default_rng(71)
def share(A,col,key):
    y=A[col]; gm=y.mean(); m=A.groupby(key)[col].transform("mean"); return float(((m-gm)**2).sum()/((y-gm)**2).sum())
for lab,A in (("all cells",R),("windowed",R[(R.tau>0.85)&(R.tau<6000)]),("omega>0.3",R[R.omega>.3]),("windowed & omega>0.3",R[(R.tau>0.85)&(R.tau<6000)&(R.omega>.3)])):
    obs=share(A,"ltau","id"); null=[]
    for _ in range(100):
        Bq=A.copy(); Bq["id"]=Bq.groupby(["block","item"])["id"].transform(lambda s: rng.permutation(s.values)); null.append(share(Bq,"ltau","id"))
    Pp=A.groupby(["id","block"]).ltau.mean().unstack(); ok=Pp[0].notna()&Pp[2].notna()
    print(f"fischer_omega ltau {lab:22s}: n={len(A)} person share {obs:.1%} null {np.mean(null):.1%} z={(obs-np.mean(null))/np.std(null):.1f} | block1 vs 3 r={np.corrcoef(Pp[0][ok],Pp[2][ok])[0,1]:+.3f} | median person tau {np.exp(A.groupby('id').ltau.mean().median()):.1f} h")
