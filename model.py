"""Budget-capped searches. The readable NumPy implementation also checks the native kernel."""
import ctypes as ct, os, platform, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import original as src
ROOT=Path(__file__).resolve().parent
DEFAULT=np.array([.36,.34,.30,10,8,14,11,6,4])
NAMES=['cost','vulnerability','environment','withdrawal','budget','floor','quality','aquifer','reuse']
def kernel():
    cpp=ROOT/'allocation.cpp'
    so=ROOT/'__pycache__'/('allocation'+('.dll' if os.name=='nt' else '.so'))
    if os.environ.get('WATER_PURE_PYTHON'):return None
    try:
        so.parent.mkdir(exist_ok=True)
        if not so.exists() or so.stat().st_mtime<cpp.stat().st_mtime:
            temp=so.with_name(str(os.getpid())+so.name)
            subprocess.run(['g++','-O3','-std=c++17','-shared','-ffp-contract=off','-fPIC',str(cpp),'-o',str(temp)],check=True)
            os.replace(temp,so)
        fn=ct.CDLL(str(so)).evaluate
        fn.argtypes=[ct.c_void_p]*3
        fn.restype=ct.c_double
        return fn
    except (OSError,subprocess.SubprocessError):
        return None
fast=kernel()

def case(scenario,variant='original'):
    """Retain the monthly generator and apply only explicitly labelled scenario checks."""
    d=src.build_case_data(scenario,True,42)
    d['compatibility']=src.COMPATIBILITY.copy()
    if variant=='single':
        if scenario!='compound':raise ValueError('Only compound has two import factors')
        d['A'][3,2:5]/=1.08
        d['L']=d['A']*src.CAP_FACTOR
    elif variant=='segregated':
        d['compatibility'][2,[0,3]]=0.
    elif variant!='original':raise ValueError(variant)
    d['weights']=DEFAULT.copy()
    d['templates']={}
    for mode in ['balanced','cost','risk','reuse']:
        R,C,A=d['R'],d['C'],d['A']
        if mode=='cost':a=1/(C+1e-6)
        elif mode=='risk':a=np.clip(1.05-R,.05,None)
        elif mode=='reuse':a=np.clip(1-R,.05,None)/(C+1e-6)
        else:a=np.clip(1.05-R,.05,None)/(C+1e-6)*(A/A.max(axis=0))**.4
        sc=np.repeat(a[:,None,:],5,axis=1)
        if mode in ('reuse','balanced'):sc[2,[1,4]]*=1.5 if mode=='reuse' else 1.35
        if mode=='balanced':sc[3,[0,3]]*=1.15;sc[1,[0,3]]*=1.10
        d['templates'][mode]=sc*d['compatibility'][:,:,None]
    return d

def pack(d):
    arr=np.concatenate([d[k].ravel() for k in ['A','D','R','C','L','compatibility','quality_limits','min_coverage','budget']]+[[d['annual_gw_cap'],d['reuse_min_share']],d['weights']])
    assert arr.shape==(173,) and np.all(np.isfinite(arr))
    return np.ascontiguousarray(arr,dtype=float)

def heuristic_candidate(data,mode,rng):
    noise=rng.normal(size=(6,5,4)).transpose(2,1,0)
    z=np.maximum(1e-4,data['templates'][mode]*(1+.08*noise))
    return ((z-z.min())/(z.max()-z.min()+1e-9)).ravel()

def decode_preferences(z, data):
    A, D, U = data["A"], data["D"], data["compatibility"]
    S, T = A.shape
    J = D.shape[0]
    pref = np.asarray(z, dtype=float).reshape(S, J, T)
    pref = np.clip(pref, 1e-6, None)
    x = np.zeros((S, J, T), dtype=float)
    for t in range(T):
        for j in range(J):
            w = pref[:, j, t] * U[:, j] + 1e-9
            x[:, j, t] = D[j, t] * w / w.sum()
            max_alloc = U[:, j] * D[j, t]
            x[:, j, t] = np.minimum(x[:, j, t], max_alloc)
            if x[:, j, t].sum() < D[j, t]:
                rem = D[j, t] - x[:, j, t].sum()
                resid = np.maximum(0, max_alloc - x[:, j, t])
                if resid.sum() > 0:
                    x[:, j, t] += min(rem, resid.sum()) * resid / resid.sum()
        src_use = x[:, :, t].sum(axis=1)
        for s in range(S):
            if src_use[s] > A[s, t]:
                x[s, :, t] *= A[s, t] / src_use[s]
        for _ in range(3):
            deficits = np.maximum(0, D[:, t] - x[:, :, t].sum(axis=0))
            slacks = np.maximum(0, A[:, t] - x[:, :, t].sum(axis=1))
            if deficits.sum() < 1e-8 or slacks.sum() < 1e-8:
                break
            for j in data["priority_order"]:
                deficit = deficits[j]
                if deficit <= 1e-8:
                    continue
                desir = pref[:, j, t] * U[:, j]
                capacity = np.minimum(slacks, U[:, j] * D[j, t] - x[:, j, t])
                capacity = np.maximum(0, capacity)
                if capacity.sum() <= 1e-8:
                    continue
                w = desir * capacity + 1e-12
                add = deficit * w / w.sum()
                add = np.minimum(add, capacity)
                if add.sum() < deficit and capacity.sum() > add.sum():
                    rem = deficit - add.sum()
                    resid = np.maximum(0, capacity - add)
                    if resid.sum() > 0:
                        add += min(rem, resid.sum()) * resid / resid.sum()
                x[:, j, t] += add
                slacks -= add
        for s in range(S):
            su = x[s, :, t].sum()
            if su > A[s, t]:
                x[s, :, t] *= A[s, t] / su
        for j in range(J):
            dj = x[:, j, t].sum()
            if dj > D[j, t]:
                x[:, j, t] *= D[j, t] / dj
    return x


def evaluate_primary(x, data):
    A, D, R, C, L = data["A"], data["D"], data["R"], data["C"], data["L"]
    S, J, T = x.shape
    direct_cost = float((x * C[:, None, :]).sum())
    max_cost = float((D.sum(axis=0) * C.max(axis=0)).sum())
    cost_norm = direct_cost / max_cost

    supplied = x.sum(axis=0)
    coverage = supplied / np.maximum(D, 1e-9)
    shortage = np.maximum(0, 1 - coverage)
    shares = x / np.maximum(supplied[None, :, :], 1e-9)
    hhi = (shares ** 2).sum(axis=0)
    stress = x.sum(axis=1) / np.maximum(A, 1e-9)
    vulnerability = 0.56 * shortage.mean() + 0.24 * ((hhi - 1 / S) / (1 - 1 / S)).mean() + 0.20 * np.minimum(stress, 1.5).mean()

    delivered_risk = (x * R[:, None, :]).sum(axis=0) / np.maximum(supplied, 1e-9)
    risk_ratio = delivered_risk / data["quality_limits"][:, None]
    pressure = x.sum(axis=1) / np.maximum(L, 1e-9)
    environment = 0.58 * np.average(np.minimum(risk_ratio, 2.0), weights=np.maximum(supplied, 1e-9)) + 0.42 * np.mean(np.minimum(pressure, 2.0))
    environment /= 2.0

    penalty = 0.0
    vio = {}

    env_ex = np.maximum(0, x.sum(axis=1) - L)
    vio["env_cap"] = float(env_ex.sum() / np.maximum(L.sum(), 1e-9))
    penalty += data["weights"][3] * float(np.mean((env_ex / np.maximum(L, 1e-9)) ** 2))

    period_cost = (x * C[:, None, :]).sum(axis=(0, 1))
    budget_ex = np.maximum(0, period_cost - data["budget"])
    vio["budget"] = float(budget_ex.sum() / np.maximum(data["budget"].sum(), 1e-9))
    penalty += data["weights"][4] * float(np.mean((budget_ex / np.maximum(data["budget"], 1e-9)) ** 2))

    cov_floor_ex = np.maximum(0, data["min_coverage"][:, None] - coverage)
    vio["coverage_floor"] = float(cov_floor_ex.mean())
    penalty += data["weights"][5] * float(np.mean(cov_floor_ex ** 2))

    qual_ex = np.maximum(0, delivered_risk - data["quality_limits"][:, None])
    vio["quality"] = float((qual_ex / np.maximum(data["quality_limits"][:, None], 1e-9)).mean())
    penalty += data["weights"][6] * float(np.mean((qual_ex / np.maximum(data["quality_limits"][:, None], 1e-9)) ** 2))

    gw_use = float(x[1].sum())
    gw_ex = max(0.0, gw_use - float(data["annual_gw_cap"]))
    vio["gw_annual"] = gw_ex / max(float(data["annual_gw_cap"]), 1e-9)
    penalty += data["weights"][7] * (gw_ex / max(float(data["annual_gw_cap"]), 1e-9)) ** 2

    np_served = float(x[:, data["nonpotable_idx"], :].sum())
    reuse_share = float(x[2, data["nonpotable_idx"], :].sum() / max(np_served, 1e-9))
    reuse_ex = max(0.0, data["reuse_min_share"] - reuse_share)
    vio["reuse_min_share"] = reuse_ex / max(float(data["reuse_min_share"]), 1e-9)
    penalty += data["weights"][8] * (reuse_ex / max(float(data["reuse_min_share"]), 1e-9)) ** 2

    objective = np.dot(data["weights"][:3], [cost_norm, vulnerability, environment]) + penalty

    return {
        "objective": float(objective), "direct_cost": direct_cost, "cost_norm": float(cost_norm),
        "vulnerability": float(vulnerability), "environment": float(environment), "penalty": float(penalty),
        "coverage_mean": float(coverage.mean()), "shortage_ratio": float(shortage.mean()), "hhi_mean": float(hhi.mean()),
        "pressure_mean": float(pressure.mean()), "quality_ratio_mean": float(risk_ratio.mean()), "reuse_share": reuse_share,
        "gw_use": gw_use, "period_cost": period_cost, "coverage": coverage, "delivered_risk": delivered_risk,
        "violations": vio, "x": x
    }


class Evaluator:
    def __init__(self,data,budget):
        self.data=data
        self.budget=budget
        self.constants=pack(data)
        self.cp=self.constants.ctypes.data
        self.volumes=np.empty((budget,4,5,6))
        self.address=self.volumes.ctypes.data
        self.scores=np.empty(budget)
        self.evals=0
    def evaluate(self,z):
        k=self.evals
        if k>=self.budget:raise ValueError('Objective budget exhausted')
        z=np.ascontiguousarray(z,dtype=np.float64)
        if z.size!=120:raise ValueError('Expected 120 preferences')
        if fast:
            y=fast(z.ctypes.data,self.cp,self.address+k*960)
        else:
            self.volumes[k]=decode_preferences(z,self.data)
            y=evaluate_primary(self.volumes[k],self.data)['objective']
        if not np.isfinite(y):raise ArithmeticError('Non-finite score or capacity error')
        self.scores[k]=y
        self.evals+=1
        return {'objective':y}

def run_ms(data,seed,budget,pop_size):
    rng=np.random.default_rng(seed)
    ev=Evaluator(data,budget)
    for k in range(budget):
        mode=['balanced','cost','risk','reuse'][(k//8)%4]
        z=heuristic_candidate(data,mode,rng)
        ev.evaluate(np.clip(z+rng.normal(0,.04,120),0,1))
    return ev
def run_de(data, seed=1, budget=600, pop_size=24):
    rng = np.random.default_rng(seed)
    d = data["A"].shape[0] * data["D"].shape[0] * data["A"].shape[1]
    ev = Evaluator(data,budget)
    pop = []
    fit = []
    heur_modes = ["balanced", "cost", "risk", "reuse"]
    for i in range(pop_size):
        if i < len(heur_modes):
            z = heuristic_candidate(data, heur_modes[i], rng)
            z = np.clip(z + rng.normal(0, 0.05, size=d), 0, 1)
        else:
            z = rng.random(d)
        res = ev.evaluate(z)
        pop.append(z)
        fit.append(res["objective"])
        if ev.evals >= budget:
            break
    pop = np.array(pop)
    fit = np.array(fit)
    F = 0.65
    CR = 0.85
    gen = 0
    while ev.evals < budget:
        for i in range(len(pop)):
            if ev.evals >= budget:
                break
            ids = [idx for idx in range(len(pop)) if idx != i]
            a, b, c = pop[rng.choice(ids, 3, replace=False)]
            mutant = np.clip(a + F * (b - c), 0, 1)
            mask = rng.random(d) < CR
            mask[rng.integers(d)] = True
            trial = np.where(mask, mutant, pop[i])
            res = ev.evaluate(trial)
            if res["objective"] < fit[i]:
                pop[i] = trial
                fit[i] = res["objective"]
        gen += 1
        if gen % 10 == 0:
            F = 0.55 + 0.25 * rng.random()
            CR = 0.75 + 0.20 * rng.random()
    return ev


def run_ga(data, seed=1, budget=600, pop_size=24):
    rng = np.random.default_rng(seed)
    d = data["A"].shape[0] * data["D"].shape[0] * data["A"].shape[1]
    ev = Evaluator(data,budget)
    pop = []
    fit = []
    heur_modes = ["balanced", "cost", "risk", "reuse"]
    for i in range(pop_size):
        if i < len(heur_modes):
            z = heuristic_candidate(data, heur_modes[i], rng)
            z = np.clip(z + rng.normal(0, 0.05, size=d), 0, 1)
        else:
            z = rng.random(d)
        res = ev.evaluate(z)
        pop.append(z)
        fit.append(res["objective"])
        if ev.evals >= budget:
            break
    pop = np.array(pop)
    fit = np.array(fit)
    while ev.evals < budget:
        ranks = np.argsort(np.argsort(fit))
        sel_prob = (len(fit) - ranks) / (len(fit) * (len(fit) + 1) / 2)
        new_pop = []
        elite_idx = np.argsort(fit)[:2]
        new_pop.extend(pop[elite_idx])
        while len(new_pop) < len(pop) and ev.evals < budget:
            p1, p2 = pop[rng.choice(len(pop), 2, replace=False, p=sel_prob)]
            cut = rng.integers(1, d - 1)
            child = np.r_[p1[:cut], p2[cut:]]
            mut_mask = rng.random(d) < 0.08
            child[mut_mask] = np.clip(child[mut_mask] + rng.normal(0, 0.18, mut_mask.sum()), 0, 1)
            if rng.random() < 0.25:
                child = 0.85 * child + 0.15 * heuristic_candidate(data, "balanced", rng)
                child = np.clip(child, 0, 1)
            new_pop.append(child)
        pop = np.array(new_pop[:len(pop)])
        fit = np.array([ev.evaluate(ind)["objective"] for ind in pop[:budget-ev.evals]])
    return ev


def local_improve(z, data, rng, ev, step=0.12, tries=2):
    best_z = z.copy()
    best = ev.evaluate(best_z)
    for _ in range(tries):
        if ev.evals>=ev.budget: break
        cand = np.clip(best_z + rng.normal(0, step, size=best_z.size), 0, 1)
        res = ev.evaluate(cand)
        if res["objective"] < best["objective"]:
            best = res
            best_z = cand
            step *= 0.85
        else:
            step *= 0.92
    return best_z, best


def run_fho(data, seed=1, budget=600, pop_size=24):
    rng = np.random.default_rng(seed)
    d = data["A"].shape[0] * data["D"].shape[0] * data["A"].shape[1]
    ev = Evaluator(data,budget)
    pop = []
    fit = []
    modes = ["balanced", "cost", "risk", "reuse"]
    for i in range(pop_size):
        mode = modes[i % len(modes)]
        base = heuristic_candidate(data, mode, rng)
        noise = rng.normal(0, 0.07 if i < len(modes) else 0.18, size=d)
        z = np.clip(base + noise, 0, 1) if i < pop_size // 2 else rng.random(d)
        res = ev.evaluate(z)
        pop.append(z)
        fit.append(res["objective"])
        if ev.evals >= budget:
            break
    pop = np.array(pop)
    fit = np.array(fit)
    gen = 0
    while ev.evals < budget:
        order = np.argsort(fit)
        pop = pop[order]
        fit = fit[order]
        elite = pop[:max(4, len(pop) // 4)]
        new_pop = [elite[0].copy(), elite[1].copy()]
        while len(new_pop) < len(pop) and ev.evals < budget:
            u = rng.random()
            if u < 0.40:
                ids = rng.choice(len(elite), 3, replace=False)
                a, b, c = elite[ids]
                cand = np.clip(a + 0.62 * (b - c) + rng.normal(0, 0.03, size=d), 0, 1)
            elif u < 0.75:
                p1, p2 = elite[rng.choice(len(elite), 2, replace=False)]
                alpha = rng.random()
                cand = np.clip(alpha * p1 + (1 - alpha) * p2 + rng.normal(0, 0.04, size=d), 0, 1)
            else:
                cand = np.clip(0.75 * heuristic_candidate(data, "balanced", rng) + 0.25 * rng.random(d), 0, 1)
            if rng.random() < 0.30:
                cand = np.clip(cand + rng.normal(0, 0.12, size=d), 0, 1)
            new_pop.append(cand)
        pop = np.array(new_pop[:len(pop)])
        fit = np.zeros(len(pop))
        for i in range(len(pop)):
            if ev.evals >= budget:
                break
            res = ev.evaluate(pop[i])
            fit[i] = res["objective"]
        gen += 1
        if gen % 8 == 0:
            top_ids = np.argsort(fit)[:2]
            for idx in top_ids:
                if ev.evals >= budget:
                    break
                z_new, res_new = local_improve(pop[idx], data, rng, ev, step=0.10, tries=2)
                pop[idx] = z_new
                fit[idx] = res_new["objective"]
    return ev


def search(data,method,seed,budget=600,pop=24):
    if budget<pop or pop<8:raise ValueError('Budget or population too small')
    fn={'MS':run_ms,'DE':run_de,'GA':run_ga,'FHO':run_fho}[method]
    t=time.perf_counter()
    ev=fn(data,seed,budget,pop)
    elapsed=time.perf_counter()-t
    assert ev.evals==budget
    return ev,elapsed

def top(ev,budget,n):
    idx=[];seen=set()
    for i in np.argsort(ev.scores[:budget],kind='stable'):
        # Collapse numerically identical decisions, retaining the best encountered.
        key=ev.volumes[i].round(8).tobytes()
        if key in seen:continue
        idx.append(i);seen.add(key)
        if len(idx)>=n:break
    return ev.scores[idx],ev.volumes[idx]
