import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "data"))   # see README: put datasets under data/
import numpy as np, pandas as pd, sys
S=_HERE
print("=== fischer_omega_cells (fit_full, no admissibility window)")
R=pd.read_csv(f"{S}/fischer_omega_cells.csv")
print(R.tau.describe(percentiles=[.01,.05,.5,.95,.99]).round(3).to_string())
print("tau<0.5h:",(R.tau<0.5).sum()," tau>1000h:",(R.tau>1000).sum()," tau>5000:",(R.tau>5000).sum(), " ltau range",R.ltau.min(),R.ltau.max())
print("omega<=0.3 cells: tau median",R[R.omega<=.3].tau.median()," omega>0.3: tau median",R[R.omega>.3].tau.median())
print("corr(omega, ltau) cells:",np.corrcoef(R.omega,R.ltau)[0,1].round(3))
# variance share of ltau contributed by extreme cells
y=R.ltau; gm=y.mean(); ext=(R.tau<0.5)|(R.tau>1000)
print("share of SST from extreme cells:",(((y-gm)**2)[ext].sum()/((y-gm)**2).sum()).round(3), "n ext",ext.sum())
print("\n=== fischer3_cells: permutation null for ml person share (within block x item)")
F=pd.read_csv(f"{S}/fischer3_cells.csv"); rng=np.random.default_rng(0)
def dec(A,col):
    y=A[col]; gm=y.mean(); pm=A.groupby("id")[col].transform("mean"); pbm=A.groupby(["id","block"])[col].transform("mean")
    sst=((y-gm)**2).sum(); return ((pm-gm)**2).sum()/sst, ((pbm-pm)**2).sum()/sst
for col in ("lml","lsur"):
    A=F.dropna(subset=[col]).copy(); obs=dec(A,col); null=[]
    for _ in range(100):
        B=A.copy(); B["id"]=B.groupby(["block","item"])["id"].transform(lambda s: rng.permutation(s.values)); null.append(dec(B,col))
    null=np.array(null)
    print(f"{col}: person {obs[0]:.3f} null {null[:,0].mean():.3f}+/-{null[:,0].std():.3f} z={(obs[0]-null[:,0].mean())/null[:,0].std():.1f} | block|person {obs[1]:.3f} null {null[:,1].mean():.3f}")
print("ml tau range",F.ml.min(),F.ml.max(), " n cells at window edges?")
print("\n=== Fischer times")
f=pd.read_csv(f"{DATA}/FISCHER/0033_fisher_ts.tsv",sep="\t")
ts=pd.to_datetime(f.start,format="ISO8601",utc=True); f["h"]=(ts-ts.min()).dt.total_seconds()/3600
print("rows",len(f),"persons",f.id.nunique(),"dup (id,h):",f.duplicated(["id","h"]).sum(),"null start:",f.start.isna().sum())
g=f.sort_values(["id","h"]); gaps=g.groupby("id").h.diff().dropna()
print("gap median",gaps.median().round(2),"q10/q90",gaps.quantile(.1).round(2),gaps.quantile(.9).round(2),"span per person days median",(g.groupby("id").h.max()-g.groupby("id").h.min()).median()/24)
print("nonmonotone within id after sort by h (by original row order)?", (f.groupby("id").h.diff()<0).sum())
# cross-item correlation within person (standardised)
IT=["energetic","enthusiastic","content","irritable","restless","worried","guilty","afraid","anhedonia","angry","hopeless","down","positive","fatigue","muscle_tension","difficulty_concentrating","accepted","threatened","rumination","avoid_activity","reassure","procrastination","difficult","unsatisfy"]
IT=[i for i in IT if i in f.columns]
cs=[]
for pid,q in f.groupby("id"):
    keep=[i for i in IT if q[i].isna().mean()<0.2]; full=q[keep].dropna()
    if len(full)<50 or len(keep)<10: continue
    C=np.corrcoef(full.values.T); iu=np.triu_indices(len(keep),1); cs.append(np.abs(C[iu]).mean())
print("Fischer within-person mean |r| between items (complete rows):",np.round(np.median(cs),3), "IQR",np.round(np.percentile(cs,[25,75]),3))
