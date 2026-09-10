import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
from scipy.stats import spearmanr
S=_HERE
B=pd.read_csv(f"{S}/fischer_both.csv")
P=B.groupby("id")[["ltau","ltau_v","omega","omega_v"]].mean().dropna()   # exactly as third2: ML mean over ALL cells incl. boundary
print(f"third2 exact: person tau r={np.corrcoef(P.ltau,P.ltau_v)[0,1]:+.2f}, rho={spearmanr(P.ltau,P.ltau_v).statistic:+.2f}; omega r={np.corrcoef(P.omega,P.omega_v)[0,1]:+.2f}")
Bw=B.copy(); Bw.loc[~((B.tau>0.85)&(B.tau<6000)),"ltau"]=np.nan
P=Bw.groupby("id")[["ltau","ltau_v","omega","omega_v"]].mean().dropna()
print(f"third2 with ML window applied: person tau r={np.corrcoef(P.ltau,P.ltau_v)[0,1]:+.2f}, rho={spearmanr(P.ltau,P.ltau_v).statistic:+.2f}")
Pf=B[B.omega>0.3].groupby("id")[["ltau","ltau_v"]].mean().dropna(); print(f"third2 omega floor exact: r={np.corrcoef(Pf.ltau,Pf.ltau_v)[0,1]:+.2f} (n={len(Pf)})")
print("\n=== duo_indiv: reproduce and test StringArray shuffle")
d=pd.read_csv(f"{DATA}/Duolingo/duolingo_traces_subset.csv")
q=d[d.subject==d.subject.iloc[0]]; items=q.item.unique(); before=list(items); rng=np.random.default_rng(0); rng.shuffle(items)
print("StringArray shuffle changed order?", list(items)!=before, "| type", type(items).__name__)
src=open(f"{S}/duo_indiv.py").read()
exec(src[:src.index("r, sbr, n, med = split_reliability(d)")])
r,sbr,n,med=split_reliability(d); r0,sb0,n0,_=split_reliability(d,shuffle=True)
print(f"reproduce: real r={r:+.3f} n={n}; null r={r0:+.3f} n={n0}")
# same with object arrays
RNG=np.random.default_rng(51)
def split2(frame, shuffle=False):
    a,b=[],[]
    for sid,q in frame.groupby("subject"):
        items=np.array(list(q.item.unique()),dtype=object)
        if len(items)<20: continue
        RNG.shuffle(items); h=len(items)//2
        A,B_=q[q.item.isin(items[:h])],q[q.item.isin(items[h:])]
        if shuffle: A=A.assign(ld=RNG.permutation(A.ld.values)); B_=B_.assign(ld=RNG.permutation(B_.ld.values))
        sa,sb=slope(A),slope(B_)
        if np.isfinite(sa) and np.isfinite(sb): a.append(sa); b.append(sb)
    rr=np.corrcoef(a,b)[0,1]; return rr,len(a)
print("object-array split: real",split2(d),"null",split2(d,True))
# is the StringArray split time-ordered? compare first-half items to earliest-seen items
q=d[d.subject==d.subject.iloc[0]].sort_values("timestamp") if "timestamp" in d.columns else None
print("columns:",d.columns.tolist())
