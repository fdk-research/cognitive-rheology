import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import numpy as np, pandas as pd, warnings
warnings.simplefilter("ignore")
d=pd.read_csv(f"{DATA}/Duolingo/duolingo_traces_subset.csv")
print("dtype item:",d.item.dtype, type(d.item.unique()))
RNG=np.random.default_rng(51)
d=d[d.delta_s>=100].copy()
dups=0; overlap=0; tot=0
for sid,q in d.groupby("subject"):
    items=q.item.unique()
    if len(items)<20: continue
    orig=set(items); RNG.shuffle(items); h=len(items)//2
    tot+=1
    if len(set(items))!=len(orig): dups+=1
    if set(items[:h])&set(items[h:]): overlap+=1
print(f"subjects {tot}; shuffle produced duplicates in {dups}; halves overlapping in {overlap}")
# the null anomaly: fit slope on shuffled ld, see if slope correlates with subject-level stuff
d["y"]=(d.p_recall>=.999).astype(float); d["ld"]=np.log(d.delta_s); d["lh"]=np.log(d.history_seen.clip(lower=1)); d["acc"]=d.history_correct/d.history_seen.clip(lower=1)
def slope(q):
    if len(q)<60 or q.y.nunique()<2: return np.nan
    X=np.c_[np.ones(len(q)),q.lh.values,q.acc.values,q.ld.values]; y=q.y.values; b=np.zeros(4)
    for _ in range(30):
        p=1/(1+np.exp(-X@b)); W=np.clip(p*(1-p),1e-6,None)
        b+=np.linalg.solve((X*W[:,None]).T@X+1e-2*np.eye(4),X.T@(y-p))
    return b[3] if abs(b[3])<5 else np.nan
rng=np.random.default_rng(5); a=[];b=[];ybar=[];n=[]
for sid,q in d.groupby("subject"):
    items=np.array(list(q.item.unique()),dtype=object)
    if len(items)<20: continue
    rng.shuffle(items); h=len(items)//2
    A=q[q.item.isin(items[:h])]; B=q[q.item.isin(items[h:])]
    A=A.assign(ld=rng.permutation(A.ld.values)); B=B.assign(ld=rng.permutation(B.ld.values))
    sa,sb=slope(A),slope(B)
    if np.isfinite(sa) and np.isfinite(sb): a.append(sa); b.append(sb); ybar.append(q.y.mean()); n.append(len(q))
a,b,ybar=np.array(a),np.array(b),np.array(ybar)
print(f"null (proper object-array shuffle): r(a,b)={np.corrcoef(a,b)[0,1]:+.3f} n={len(a)}; r(a, subject mean y)={np.corrcoef(a,ybar)[0,1]:+.3f}; r(a, log n)={np.corrcoef(a,np.log(n))[0,1]:+.3f}; median a {np.median(a):+.3f}")
print("=> null slope correlates with subject base rate: the ridge (1e-2 on an unscaled ld~10-16 column) shrinks b3 toward a value that depends on the subject's mean y, so the 'null' r is not 0.")
print("subject share of y==1:",d.y.mean().round(3), "ld range", d.ld.min().round(1), d.ld.max().round(1))
