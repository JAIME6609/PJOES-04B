"""Geometric controls on fixed archives. No additional synthetic city is generated."""
from study import m,SC,OUT,features,clouds,tp,pick
import numpy as np,pandas as pd,argparse
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import spearmanr,rankdata
def one(job):
    sc,seed=job;d=m.case(sc)
    data=np.load(OUT/'archives'/f'{sc}_{seed}.npz')
    x,f=data['x'],data['f']
    pts=clouds(x,d)
    T=tp.batch(pts)
    feats=features(x,d,pts,T)
    tag=dict(scenario=sc,seed=seed)
    choice=[];sensitivity=[];null=[];stability=[];ranges=[]
    for size in [20,40,80,160]:
        for eps in [.01,.03,.05,.10]:
            n=int((f[:size]<=f[0]*(1+eps)).sum())
            k=pick(f[:n],T[:n])
            choice.append(dict(**tag,size=size,epsilon=eps,eligible=n,rank=k+1,F=f[k],F_base=f[0],phi_base=T[0,0],**{a:b[k] for a,b in feats.items()}))
    n=int((f[:80]<=1.03*f[0]).sum())
    pts,f,T=pts[:n],f[:n],T[:n]
    ref=pick(f,T)
    for j,lab in enumerate(['reservoir','aquifer','reclaimed','imported','coverage','slack','demand_fraction','time','group']):
        ranges.append(dict(**tag,coordinate=lab,low=pts[:,:,j].min(),high=pts[:,:,j].max()))
    z=pts-pts.mean(1,keepdims=True)
    z=z/np.maximum(1e-12,z.std(1,keepdims=True))
    mm=(pts-pts.min(1,keepdims=True))/np.maximum(1e-12,np.ptp(pts,axis=1,keepdims=True))
    clr=pts.copy();log=np.log(np.maximum(pts[:,:,:4],1e-6));clr[:,:,:4]=log-log.mean(2,keepdims=True)
    cat=np.concatenate([pts[:,:,:8],np.eye(3)[np.arange(18)%3][None,:,:].repeat(n,0)/np.sqrt(2)],axis=2)
    for name,p,g,c in [('default',pts,300,1),('no_group',pts[:,:,:8],300,1),('no_time',np.delete(pts,7,axis=2),300,1),('neither',pts[:,:,:7],300,1),('one_hot',cat,300,1),('z_score',z,300,1),('min_max',mm,300,1),('CLR',clr,300,1),('grid150',pts,150,1),('grid600',pts,600,1),('cut040',pts,300,.4),('cut050',pts,300,.5),('cut075',pts,300,.75)]:
        t=tp.batch(p,g,c)
        k=pick(f,t)
        cens=tp.compute(p[k],g,c)['censored']
        rho=spearmanr(T[:,0],t[:,0]).statistic if np.ptp(t[:,0])>0 and np.ptp(T[:,0])>0 else np.nan
        sensitivity.append(dict(**tag,setting=name,rank=k+1,changed=int(k!=ref),F=f[k],phi=t[k,0],area=t[k,1],phi_FHO=t[0,0],fixed_TFHO=t[ref,0],rho=rho,censored=cens,switches=feats['switches'][k],distance=feats['distance'][k]))
    # One time permutation per group and draw, shared across all competing archive plans.
    rng=np.random.default_rng(88700+seed)
    perm=np.argsort(rng.random((199,3,6)),axis=2).transpose(0,2,1)
    ids=(3*perm+np.arange(3)).reshape(199,18)
    pp=np.broadcast_to(pts,(199,n,18,9)).copy()
    pp[:,:,:,:4]=pts[:,ids,:4].transpose(1,0,2,3)
    nt=tp.batch(pp.reshape(-1,18,9)).reshape(199,n,4)
    for b,t in enumerate(nt):
        for label,j in [('FHO',0),('TFHO',pick(f,t))]:
            maxlife=max((v-u for u,v in tp.compute(pp[b,j])['h1']),default=0.)
            null.append(dict(**tag,method=label,rep=b+1,phi=t[j,0],area=t[j,1],max_life=maxlife,rank=j+1))
    # Perturb the compositional block only. Preserve its unit sum and group/period labels.
    rng=np.random.default_rng(76200+seed)
    for sd in [.01,.05]:
        pp=np.broadcast_to(pts,(100,n,18,9)).copy()
        a=pp[:,:,:,:4]
        a*=np.exp(rng.normal(0,sd,size=(100,1,18,4)))
        a/=a.sum(3,keepdims=True)
        nt=tp.batch(pp.reshape(-1,18,9)).reshape(100,n,4)
        ranks=rankdata(nt[:,:,0],axis=1);ranks-=ranks.mean(1,keepdims=True)
        observed=rankdata(T[:,0]);observed-=observed.mean()
        denom=np.linalg.norm(ranks,axis=1)*np.linalg.norm(observed)
        rho=(ranks@observed)/np.where(denom>0,denom,np.nan)
        for b,t in enumerate(nt):
            j=pick(f,t)
            stability.append(dict(**tag,log_sd=sd,rep=b+1,rank=j+1,changed=int(j!=ref),rho=rho[b],phi=t[j,0],area=t[j,1],fixed_phi=t[ref,0],fixed_area=t[ref,1],original_phi=T[ref,0],original_area=T[ref,1]))
    return choice,sensitivity,null,stability,ranges

def run(workers):
    rows=[[] for _ in range(5)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,res in enumerate(pool.map(one,[(s,i) for s in SC for i in range(1,31)])):
            for a,b in zip(rows,res):a.extend(b)
            if i%10==9:print('Archives processed',i+1,flush=True)
    for vals,name in zip(rows,['tolerance','geometry','null','perturbation','coordinate_ranges']):
        pd.DataFrame(vals).to_csv(OUT/(name+'.csv'), index=False)
    mdf=pd.read_csv(OUT/'main.csv')
    null=pd.DataFrame(rows[2])
    control=[]
    for (sc,s,met),g in null.groupby(['scenario','seed','method']):
        a=mdf[(mdf.scenario==sc)&(mdf.seed==s)&(mdf.method==met)].iloc[0]
        for key in ['phi','area']:
            l,u=np.quantile(g[key],[.025,.975])
            control.append(dict(scenario=sc,seed=s,method=met,metric=key,observed=a[key],low=l,high=u,inside=int(l<=a[key]<=u),below=int(a[key]<l),above=int(a[key]>u)))
    pd.DataFrame(control).to_csv(OUT/'null_envelopes.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4)
    run(p.parse_args().workers)
