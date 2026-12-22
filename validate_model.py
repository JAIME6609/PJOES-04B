"""Check the repaired decoder independently, including a tight budget and zero capacity."""
import model as m, numpy as np,json
def verify():
 rng=np.random.default_rng(173)
 dx=dy=0.;n=0
 for sc in ['compound','pollution','baseline']:
  for mode in ['original','segregated']:
   d=m.case(sc,mode)
   d['weights']*=rng.uniform(.8,1.2,9)
   ev=m.Evaluator(d,34)
   for z in [np.zeros(120),np.ones(120),*rng.random((32,120))]:
    f=ev.evaluate(z)['objective']
    x=m.decode_preferences(z,d)
    dx=max(dx,np.max(abs(x-ev.volumes[ev.evals-1])))
    dy=max(dy,abs(m.evaluate_primary(x,d)['objective']-f))
    n+=1
 for meth in ['MS','DE','GA','FHO']:
  for budget in [200,217]:
   ev,_=m.search(d,meth,12,budget,24)
   assert len(ev.scores)==ev.evals==budget
 assert dx<1e-7 and dy<1e-10
 return dict(checked=n,native=bool(m.fast),max_allocation_difference=float(dx),max_objective_difference=float(dy),budget_checks=8)
if __name__=='__main__':print(json.dumps(verify(),indent=2))
