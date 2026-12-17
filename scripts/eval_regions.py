"""Errors in active regions (|B| > 300 G) and quiet Sun, per product, frame and method.

Uses the trials of p2_core_tuned; the four tuning frames are left out. Run from the repository root:
    python scripts/eval_regions.py results/regions_active_quiet.csv 5
"""
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd, run_infill_eval as ev
from concurrent.futures import ProcessPoolExecutor, as_completed
from hmi_infill.infill import run
a={"out":"trials/p2_core_tuned","n_past":3,"n_future":1}
NAMES=["fse","dmve","dmve+proj","dmve_derot+proj","mc3dfse+proj","cstr_tv"]
def job(i):
    import numba; numba.set_num_threads(1)
    M=ev.methods(); C=ev.coupled_methods()["cstr_tv+coupling"]; rows=[]; start={}; X={}
    tb=ev.problem(a,"bmag",i,30).trial; B=tb.truth*tb.meta['prep']['scale']; vb=tb.valid
    def add(p,n,e,t):
        s=t.meta['prep']['scale']; per=ev.PERIOD.get(p); m=t.mask_lost&t.valid&vb&ev.on_disk(t); d=(e-t.truth)*s
        if per: d=(d+per/2)%per-per/2
        for r,q in (("activ",m&(B>300)),("linistit",m&(B<=300))):
            rows.append(dict(product=p,frame=i,method=n,region=r,sse=float((d[q]**2).sum()),n=int(q.sum())))
    for p in ev.PRODUCTS:
        x=ev.problem(a,p,i,30)
        if p in ev.MAGNETIC: X[p]=x.with_mask("mask_uncertain")
        hit=x.trial.mask_lost.any()
        for n in (NAMES if hit else ["cstr_tv"] if p in ev.MAGNETIC else []):
            y=x.with_mask(M[n][2]); e=run(M[n][0],y) if y.mask.any() else y.damaged.astype(float)
            if n=="cstr_tv": start[p]=e
            if hit: add(p,n,e,x.trial)
    for p,e in C(X,{p:start[p] for p in X if p!="bazi"}).items():
        if X[p].trial.mask_lost.any(): add(p,"cstr_tv+coupling",e,X[p].trial)
    return rows
if __name__=='__main__':
    fr=[i for i in range(1,29) if i not in (5,12,19,26)]; R=[]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for f in as_completed([ex.submit(job,i) for i in fr]):
            R+=f.result(); pd.DataFrame(R).to_csv(sys.argv[1],index=False); print(len(R),flush=True)
