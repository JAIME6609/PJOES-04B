"""Matched one-factor-at-a-time re-optimisation, plus budget-by-population experiments."""
from study import m,SC,METHODS,OUT,features,diagnostics,clouds,tp,pick
from concurrent.futures import ProcessPoolExecutor
import argparse, numpy as np, pandas as pd

def run_case(args):
    sc,seed,variant,factor,mult,pop,maximum=args
    d=m.case(sc,variant)
    if factor!='none':
        i=m.NAMES.index(factor)
        w=d['weights']; w[i]*=mult
        if i<3:w[:3]/=w[:3].sum()
    rows=[]
    for meth in METHODS:
        if meth=='MS' and pop!=24:continue
        ev,_=m.search(d,meth,seed,maximum,pop)
        for budget in ([600,1200,5000] if maximum==5000 else [600]):
            f,x=m.top(ev,budget,80 if meth=='FHO' else 1)
            indices={meth:0}
            if meth=='FHO':
                n=(f<=1.03*f[0]).sum()
                indices['TFHO']=pick(f[:n],tp.batch(clouds(x[:n],d)))
            for name,k in indices.items():
                v=x[k]
                a=m.evaluate_primary(v,d)
                assert abs(f[k]-a['objective'])<1e-9
                features1=features(v,d)
                diag=diagnostics(v,d)
                row=dict(scenario=sc,seed=seed,variant=variant,weight=factor,factor=mult,population=pop if name!='MS' else 0,budget=budget,method=name,F=f[k],**{key:t[0] for key,t in features1.items()},**{key:t[0] for key,t in diag.items() if key.endswith('_count')},penalty=a['penalty'])
                if variant=='segregated':
                    assert np.max(v[2,[0,3]])<1e-7
                    # Construct an illustrative nitrate-N scale, with residential
                    # reference 0.45 mapped to 11 mg N/L. No empirical calibration.
                    conc=11.0*d['R']/.45
                    drinking=(v[:,[0,3],:]*conc[:,None,:]).sum(0)/np.maximum(1e-9,v[:,[0,3],:].sum(0))
                    row.update(nitrate_exceedances=int(np.sum(drinking>11+1e-9)),nitrate_peak=drinking.max(),nitrate_mean=drinking.mean())
                    for sector,pos in [('res',0),('public',1)]:
                        for t in range(6):row[f'{sector}_P{t+1}_mg_N_L']=drinking[pos,t]
                rows.append(row)
    return rows
def run(workers=6):
    tasks=[]
    for sc in SC:
        for seed in range(1,31):
            for pop in (12,24,48):
                tasks.append((sc,seed,'original','none',1,pop,5000))
            for name in m.NAMES:
                for mul in (.8,1.2):tasks.append((sc,seed,'original',name,mul,24,600))
            tasks.append((sc,seed,'segregated','none',1,24,600))
            if sc=='compound':tasks.append((sc,seed,'single','none',1,24,600))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,res in enumerate(pool.map(run_case,tasks)):
            rows.extend(res)
            if (i+1)%200==0:print(i+1,'of',len(tasks),flush=True)
    a=pd.DataFrame(rows)
    for fn,mask in [('budget_population',(a.weight=='none')&(a.variant=='original')),('weight_sensitivity',a.weight!='none'),('single_import',a.variant=='single'),('nitrate_screen',a.variant=='segregated')]:
        df=a[mask].dropna(axis=1,how='all')
        df.to_csv(OUT/(fn+'.csv'),index=False)
        df.groupby(['scenario','weight','factor','population','budget','method']).mean(numeric_only=True).drop(columns='seed').to_csv(OUT/(fn+'_means.csv'))
    base=pd.read_csv(OUT/'main.csv')
    check=a[(a.budget==600)&(a.weight=='none')&(a.variant=='original')&(a.population.isin([24,0]))].merge(base,on=['method','seed','scenario'])
    assert len(check)==450
    for metric in ['F','phi','area']:
        assert np.allclose(check[metric+'_x'],check[metric+'_y'],atol=1e-9)
    print('Matched all 450 primary plans at the 600-evaluation checkpoint.')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=6)
    run(parser.parse_args().workers)
