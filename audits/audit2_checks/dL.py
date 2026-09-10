import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
d=pd.read_csv(f"{DATA}/Duolingo/duolingo_traces_subset.csv")
d=d[d.delta_s>=100].copy(); d["y"]=(d.p_recall>=.999).astype(float); d["ld"]=np.log(d.delta_s); d["lh"]=np.log(d.history_seen.clip(lower=1)); d["acc"]=d.history_correct/d.history_seen.clip(lower=1)
def slope_diag(q):
    if len(q)<60 or q.y.nunique()<2: return np.nan,np.nan,np.nan
    X=np.c_[np.ones(len(q)),q.lh.values,q.acc.values,q.ld.values]; y=q.y.values; b=np.zeros(4)
    for _ in range(30):
        p=1/(1+np.exp(-X@b)); W=np.clip(p*(1-p),1e-6,None); old=b.copy()
        b+=np.linalg.solve((X*W[:,None]).T@X+1e-2*np.eye(4),X.T@(y-p))
    return b[3], np.abs(b-old).max(), q.y.mean()
RNG=np.random.default_rng(51); rows=[]
for sid,q in d.groupby("subject"):
    items=np.array(list(q.item.unique()),dtype=object)
    if len(items)<20: continue
    RNG.shuffle(items); h=len(items)//2
    A,B=q[q.item.isin(items[:h])],q[q.item.isin(items[h:])]
    An=A.assign(ld=RNG.permutation(A.ld.values)); Bn=B.assign(ld=RNG.permutation(B.ld.values))
    ra,ca,ya=slope_diag(A); rb,cb,yb=slope_diag(B); na,cna,_=slope_diag(An); nb,cnb,_=slope_diag(Bn)
    rows.append(dict(sa=ra,sb=rb,na=na,nb=nb,conv=max(ca,cb,cna,cnb),ybar=q.y.mean(),n=len(q),nA=len(A),nB=len(B)))
R=pd.DataFrame(rows)
ok=R[["sa","sb"]].abs().lt(5).all(1)&R[["sa","sb"]].notna().all(1); okn=R[["na","nb"]].abs().lt(5).all(1)&R[["na","nb"]].notna().all(1)
print("real r",np.corrcoef(R.sa[ok],R.sb[ok])[0,1].round(3),"null r",np.corrcoef(R.na[okn],R.nb[okn])[0,1].round(3))
print("share subjects with last-iteration step > 1e-3 (not converged):",(R.conv>1e-3).mean().round(3),"; > 0.1:",(R.conv>0.1).mean().round(3))
print("null slope SD",R.na[okn].std().round(3),"real slope SD",R.sa[ok].std().round(3))
print("null: r(na, ybar)",np.corrcoef(R.na[okn],R.ybar[okn])[0,1].round(3)," r(na, log n)",np.corrcoef(R.na[okn],np.log(R.n[okn]))[0,1].round(3))
# null r when restricting to converged subjects
c=okn&(R.conv<1e-3); print("null r among converged only:",np.corrcoef(R.na[c],R.nb[c])[0,1].round(3),"n",c.sum())
c2=ok&(R.conv<1e-3); print("real r among converged only:",np.corrcoef(R.sa[c2],R.sb[c2])[0,1].round(3),"n",c2.sum())
# Spearman
from scipy.stats import spearmanr
print("null Spearman",spearmanr(R.na[okn],R.nb[okn]).statistic.round(3),"real Spearman",spearmanr(R.sa[ok],R.sb[ok]).statistic.round(3))
print("quantiles of null slope:",np.round(np.percentile(R.na[okn],[1,5,50,95,99]),2))
