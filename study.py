"""Primary experiment and matched control rules. Run in this folder with Python 3.11+."""
import os, time, platform, subprocess, sys, json, argparse, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, scipy, matplotlib
import original as src, model as m, topology as tp
OUT=Path(__file__).resolve().parent/'results'
SC=('baseline','pollution','compound')
METHODS=('MS','DE','GA','FHO')
GROUP=np.array([[1,0,0,1,0],[0,1,1,0,0],[0,0,0,0,1.]])
def clouds(X,d):
    """Vectorised version of the original state representation. Group order nested in time."""
    x=np.asarray(X).reshape(-1,4,5,6)
    q=d['quality_limits'];D=d['D']
    groupvol=x.transpose(0,1,3,2) @ GROUP.T # plan, source, period, group
    delivered=groupvol.sum(1)
    groupdem=D.T@GROUP.T
    risk=((x*d['R'][None,:,None,:]).sum(1)/q[None,:,None]).transpose(0,2,1)@GROUP.T
    p=np.empty((len(x),6,3,9))
    p[:,:,:,:4]=groupvol.transpose(0,2,3,1)/np.maximum(delivered[:,:,:,None],1e-9)
    p[:,:,:,4]=delivered/groupdem
    p[:,:,:,5]=1-risk/np.maximum(delivered,1e-9)
    p[:,:,:,6]=groupdem/groupdem.sum(1,keepdims=True)
    p[:,:,:,7]=np.arange(6)[:,None]/5
    p[:,:,:,8]=np.arange(3)/2
    return p.reshape(-1,18,9)

def violations(X,d):
    """Per-cell positive exceedances. Coverage is fractional, others relative to their bounds."""
    x=np.asarray(X).reshape(-1,4,5,6)
    supplied=x.sum(1);used=x.sum(2)
    r=(x*d['R'][None,:,None,:]).sum(1)/np.maximum(supplied,1e-9)
    qs=d['quality_limits'][:,None];u=x[:,2,[1,4],:].sum((1,2))/np.maximum(supplied[:,[1,4]].sum((1,2)),1e-9)
    v={'withdrawal':used/d['L']-1,'budget':(x*d['C'][None,:,None,:]).sum((1,2))/d['budget']-1,
       'floor':d['min_coverage'][:,None]-supplied/d['D'],'quality':r/qs-1,
       'aquifer':used[:,1].sum(1)/d['annual_gw_cap']-1,'reuse':1-u/d['reuse_min_share']}
    hard={'negative':-x,'compatibility':x-d['compatibility'][:,:,None]*d['D'],'supply':used-d['A'],'demand':supplied-d['D']}
    return {k:np.maximum(0,a.reshape(len(x),-1)) for k,a in {**hard,**v}.items()}
def diagnostics(X,d):
    v=violations(X,d);ans={}
    for k,a in v.items():
        hard=k in ['negative','compatibility','supply','demand']
        ans[k+'_count']=(a>(1e-7 if hard else 1e-10)).sum(1)
        ans[k+'_max']=a.max(1);ans[k+'_mean']=a.mean(1)
        if hard and ans[k+'_count'].max():raise ArithmeticError(k)
    return ans
def features(X,d,pts=None,topo=None):
    x=np.asarray(X).reshape(-1,4,5,6)
    pts=clouds(x,d) if pts is None else pts
    P=pts.reshape(-1,6,3,9)[:,:,:,:4]
    T=tp.batch(pts) if topo is None else topo
    cov=x.sum(1)/d['D']
    reuse=x[:,2,[1,4],:].sum((1,2))/np.maximum(x[:,:,[1,4],:].sum((1,2,3)),1e-9)
    return dict(phi=T[:,0],area=T[:,1],p0=T[:,2],p1=T[:,3],
        switches=(np.diff(P.argmax(-1),axis=1)!=0).sum((1,2)),
        distance=np.linalg.norm(np.diff(P,axis=1),axis=-1).mean((1,2)),
        coverage=cov.mean((1,2)),reuse=reuse,shortage=np.maximum(0,1-cov).mean((1,2)),
        worst=1-cov.min((1,2)),import_share=x[:,3].sum((1,2))/x.sum((1,2,3)))
def pick(f,top):
    return int(np.lexsort((f,top[:,1],top[:,0]))[0])
def study_one(job):
    sc,seed=job
    data=m.case(sc)
    tag=dict(scenario=sc,seed=seed)
    plans={};main=[];history=[];bars=[];viol=[];counts=[];selectors=[];archives=[]
    for method in METHODS:
        ev,elapsed=m.search(data,method,seed)
        history.extend([(sc,seed,method,i,v) for i,v in enumerate(np.minimum.accumulate(ev.scores),1)])
        # Every evaluation, including every rejected trial, must respect all hard bounds.
        checks=diagnostics(ev.volumes,data)
        counts.append(dict(**tag,method=method,calls=ev.evals,**{k:checks[k+'_max'].max() for k in ['negative','compatibility','supply','demand']}))
        if method=='FHO':
            tic=time.perf_counter()
            f,x=m.top(ev,600,80)
            n=int(np.sum(f<=1.03*f[0]))
            P=clouds(x[:n],data)
            T=tp.batch(P); winner=pick(f[:n],T)
            audit=time.perf_counter()-tic
            plans['TFHO']=(x[winner],elapsed,audit,f[winner])
            f,x=m.top(ev,600,160)
            assert len(f)==160
            feats=features(x,data)
            frontier=(feats['phi']<np.r_[np.inf,np.minimum.accumulate(feats['phi'])[:-1]])
            for i in range(len(f)):
                archives.append(dict(**tag,rank=i+1,F=f[i],**{k:v[i] for k,v in feats.items()},pareto=int(frontier[i]),eligible=int(i<n)))
            choices={'FHO':0,'TFHO':winner,'Coverage':np.argmax(feats['coverage'][:n]),'Reuse':np.argmax(feats['reuse'][:n]),
                     'Median':(n-1)//2,'Random':np.random.default_rng(seed+235000).integers(n,size=100),'Shortfall':np.argmin(feats['worst'][:n])}
            for label,i in choices.items():
                selectors.append(dict(**tag,method=label,eligible=n,rank=(int(i)+1 if label!='Random' else np.nan),F=f[i].mean(),**{k:v[i].mean() for k,v in feats.items()}))
            np.savez_compressed(OUT/'archives'/f'{sc}_{seed}.npz',x=x,f=f)
        i=int(ev.scores.argmin())
        plans[method]=(ev.volumes[i],elapsed,0.,ev.scores[i])
    for method,(vol,elapsed,audit,score) in plans.items():
        r=m.evaluate_primary(vol,data)
        assert abs(r['objective']-score)<1e-10
        rec=features(vol,data)
        c=m.case(sc)
        phi=tp.compute(clouds(vol,c)[0])
        assert abs(phi['phi']-rec['phi'][0])<1e-8
        for birth,death in phi['h1']:bars.append(dict(**tag,method=method,birth=birth,death=death,lifetime=death-birth))
        main.append(dict(**tag,method=method,F=score,**{k:v[0] for k,v in rec.items()},**{k:r[k] for k in ['cost_norm','vulnerability','environment','penalty','direct_cost','gw_use']},
         search_s=elapsed,audit_s=audit,total_s=elapsed+audit))
        viol.append(dict(**tag,method=method,**{k:v[0] for k,v in diagnostics(vol,data).items()}))
    return main,history,selectors,archives,bars,viol,counts,{f'{sc}_{seed}_{name}':row[0] for name,row in plans.items()}
def execute():
    OUT.mkdir(exist_ok=True);(OUT/'archives').mkdir(exist_ok=True)
    rows=[[] for i in range(7)];plans={}
    # Serial timing, with both shared libraries already loaded.
    for sc in SC:
        for s in range(1,31):
            ans=study_one((sc,s))
            for a,b in zip(rows,ans):a.extend(b)
            plans.update(ans[-1])
        print('Finished',sc,flush=True)
    for i,(r,name) in enumerate(zip(rows,['main','history','selectors','archive','intervals','violations','hard_constraint_checks'])):
        df=pd.DataFrame(r,columns=['scenario','seed','method','evaluation','F'] if i==1 else None)
        df.to_csv(OUT/(name+'.csv'),index=False)
    np.savez_compressed(OUT/'allocations.npz',**plans)
    cpu=platform.processor()
    if Path('/proc/cpuinfo').exists():cpu=next(s.split(':')[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name'))
    env=dict(cpu=cpu,system=platform.platform(),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,scipy=scipy.__version__,topology=tp.BACKEND,native_allocation=bool(m.fast))
    (OUT/'environment.json').write_text(json.dumps(env,indent=2))
if __name__=='__main__':execute()
