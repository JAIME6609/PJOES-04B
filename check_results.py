"""Reproduce archive accounting, threshold comparisons, physical constraints and summary checks."""
from study import OUT,SC,features,clouds,diagnostics,m
import numpy as np, pandas as pd, json

def run():
    main=pd.read_csv(OUT/'main.csv')
    data=np.load(OUT/'allocations.npz')
    assert len(main)==len(data.files)==450
    audit=[]; comp=[]; rows=[]; check=[]
    for sc in SC:
        d=m.case(sc)
        for t in range(6):
            D=d['D'][:,t]; L=d['L'][:,t].sum(); required=D@d['min_coverage']
            rows.append(dict(scenario=sc,period=t+1,volume_to_meet_floors=required,cap=L,gap=required-L))
        for seed in range(1,31):
            z,_=m.search(d,'FHO',seed)
            unique=len(m.top(z,600,600)[0])
            f,x=m.top(z,600,160)
            n=int(np.sum(f[:80]<=1.03*f[0]))
            with np.load(OUT/'archives'/f'{sc}_{seed}.npz') as a:
                assert np.allclose(f,a['f'],rtol=0,atol=1e-9) and np.allclose(x,a['x'],rtol=1e-9,atol=1e-7), 'Different archive. Check numerical backend and software versions.'
            p=features(x[:n],d)
            audit.append(dict(scenario=sc,seed=seed,distinct=unique,duplicates=600-unique,eligible=n,objective_ties=len(f)-len(np.unique(f)),minimum_phi_ties=int(np.sum(p['phi']==min(p['phi']))-1)))
            for method in ['FHO','TFHO','DE','MS','GA']:
                xv=data[f'{sc}_{seed}_{method}']
                a=m.evaluate_primary(xv,d); r=main.query('scenario==@sc and seed==@seed and method==@method').iloc[0]
                diag=diagnostics(xv,d)
                v=features(xv,d)
                for k in v: assert np.isclose(v[k][0],r[k],rtol=1e-9,atol=1e-10)
                rel=.36*r.cost_norm+.34*r.vulnerability+.30*r.environment+r.penalty
                assert abs(a['objective']-r.F)<1e-10 and abs(rel-r.F)<1e-10
                q=clouds(xv,d)[0,:,:4]
                check.append(dict(scenario=sc,seed=seed,method=method,F=r.F,rebuilt=rel,error=abs(rel-r.F),zero_flows=sum(q.sum(1)==0),ties=sum((q==q.max(1,keepdims=True)).sum(1)>1)))
    pd.DataFrame(check).to_csv(OUT/'reconstruction.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'duplicates.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'service_balance.csv',index=False)
    # Compare the same 12 end-use cells at their sector limits and the common illustrative nitrate limit.
    for _,r in pd.read_csv(OUT/'nitrate_screen.csv').iterrows():
        z=np.array([[r[f'{j}_P{t}_mg_N_L'] for t in range(1,7)] for j in ['res','public']])
        risk=z*.45/11
        q=np.array([.45,.50])[:,None]
        comp.append(dict(scenario=r.scenario,seed=r.seed,method=r.method,sector_events=int((risk>q+1e-10).sum()),common_events=int((z>11+1e-9).sum()),public_extra=int(((risk[1]<=.5+1e-10)&(z[1]>11+1e-9)).sum())))
    c=pd.DataFrame(comp)
    assert (c.common_events==c.sector_events+c.public_extra).all()
    c.to_csv(OUT/'screen_comparison.csv',index=False)
    print(pd.DataFrame(audit).agg({'duplicates':['sum','min','max'],'eligible':['min','max'],'objective_ties':'sum','minimum_phi_ties':'sum'}))
    print(c.query('method=="TFHO"').groupby('scenario')[['sector_events','common_events','public_extra']].sum())
    print(pd.DataFrame(check)[['error','ties','zero_flows']].max())
if __name__=='__main__':run()
