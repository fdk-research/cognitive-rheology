import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
# claim 1: can person differences in OMEGA alone (one shared tau=30h) generate the person share of tau_hat?
import sys, numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
S=_HERE
sys.path.insert(0,S); from taulib import tau_ml, simulate_ou
RNG=np.random.default_rng(41)
ITEMS=["energetic","enthusiastic","content","irritable","restless","worried","guilty","afraid","anhedonia","angry","hopeless","down","positive","fatigue","muscle_tension","difficulty_concentrating","accepted","threatened","rumination","avoid_activity","reassure","procrastination","difficult","unsatisfy"]
f=pd.read_csv(f"{DATA}/FISCHER/0033_fisher_ts.tsv",sep="\t")
ts=pd.to_datetime(f.start,format="ISO8601",utc=True); f["h"]=(ts-ts.min()).dt.total_seconds()/3600; ITEMS=[i for i in ITEMS if i in f.columns]
C=pd.read_csv(f"{S}/fischer_omega_cells.csv"); C=C[(C.tau>0.85)&(C.tau<6000)]
pom=C.groupby("id").omega.mean(); print("person-level ML omega: min/median/max",pom.min().round(2),pom.median().round(2),pom.max().round(2))
rows=[]
for pid,g in f.groupby("id"):
    g=g.sort_values("h").drop_duplicates("h"); g["block"]=pd.qcut(g.h,3,labels=False); om=float(np.clip(pom.get(pid,0.6),0.1,0.95))
    for it in ITEMS:
        full=g[["h",it,"block"]].dropna()
        if len(full)<45: continue
        sdv=full[it].std(); zs=simulate_ou(full.h.values,30.0,sdv*np.sqrt(om),sdv*np.sqrt(1-om),RNG)
        for b in range(3):
            m=full.block.values==b; rows.append(dict(id=pid,block=b,item=it,sur=tau_ml(full.h.values[m],zs[m])))
R=pd.DataFrame(rows); R["l"]=np.log(R.sur); A=R.dropna(subset=["l"])
y=A.l; gm=y.mean(); pm=A.groupby("id").l.transform("mean"); pbm=A.groupby(["id","block"]).l.transform("mean"); sst=((y-gm)**2).sum()
print(f"SURROGATE one tau=30h, person-specific omega from real fits: person share {((pm-gm)**2).sum()/sst:.1%}, block|person {((pbm-pm)**2).sum()/sst:.1%}, estimable {R.sur.notna().mean():.0%}  (fischer3 surrogate with common omega: 2.3% / 2.6%; real 8.3% / 7.5%)")
P=A.groupby("id").l.mean(); print("r(person mean surrogate log tau, person omega) =",np.corrcoef(P,pom.reindex(P.index).fillna(.6))[0,1].round(2))
