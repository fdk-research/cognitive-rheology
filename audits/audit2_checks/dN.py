import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _sys.path.insert(0, _HERE)
DATA = _os.environ.get("DATA_DIR", _os.path.join(_HERE, "..", "..", "data"))
import numpy as np, pandas as pd, warnings; warnings.simplefilter("ignore")
S=_HERE
src=open(f"{S}/twoscale_f.py").read(); exec(src[:src.index('pids = [p for p')])
pids=[p for p in f.id.unique() if person_grid(p)[0] is not None]
ga,gc,drop=[],[],[]
for p in pids:
    g=f[f.id==p].sort_values("h").drop_duplicates("h"); Y,gg=person_grid(p)
    ga.append(np.median(np.diff(g.h.values))); gc.append(np.median(gg)); drop.append(1-(len(gg)+1)/len(g))
print(f"Fischer complete-row selection: occasions dropped median {np.median(drop):.0%} (max {max(drop):.0%}); median gap all rows {np.median(ga):.2f} h vs complete rows {np.median(gc):.2f} h; share of complete-row gaps > 12 h: {np.mean(np.concatenate([np.diff(f[f.id==p].sort_values('h').h.values) for p in pids])>12):.2f} vs {np.mean(np.concatenate([person_grid(p)[1] for p in pids])>12):.2f}")
# time-of-day / diurnal check: is there a 24 h periodic component in the joint standardised residual? mean by hour-of-day
ts=pd.to_datetime(f.start,format="ISO8601",utc=True); f["hod"]=ts.dt.hour
it=[i for i in ITEMS if f[i].notna().mean()>.8]
z=f[it].sub(f.groupby("id")[it].transform("mean")).div(f.groupby("id")[it].transform("std")+1e-9)
print("diurnal: SD of hour-of-day means of standardised items (0 = none):", z.groupby(f.hod).mean().std().median().round(3), "| between hour-of-day range", z.groupby(f.hod).mean().mean(1).round(2).to_dict())
