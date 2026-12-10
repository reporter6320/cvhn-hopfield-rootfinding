"""Degenerate ghost with a 4-neuron cluster: starts along the flat directions v = r a (1,1,-1,-1) of the
leading cubic, plus a small random perturbation. These are the directions where the proof of Theorem 19 fails."""
import sys, json, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from multiprocessing import Pool
import cvhn_extras as X
rng=np.random.default_rng(12)
z,c,f,d2,d3=X.build_degenerate_pattern([4],6,0.05,rng)   # same ghost as the first ghost2 case
Estar=0.5*np.linalg.norm(f)**2
tasks=[]; meta=[]
for r in (1e-2,1e-1):
    for eps in (1e-8,1e-5):
        for k in range(50):
            g=np.random.default_rng(k+int(1e4*r)+int(1e9*eps))
            a=np.exp(2j*np.pi*g.uniform())
            v=np.zeros(6,complex); v[:4]=r*a*np.array([1,1,-1,-1])
            pert=eps*(g.normal(size=6)+1j*g.normal(size=6))
            tasks.append(((z+v+pert),)); meta.append((r,eps))
def run(args):
    z0,=args
    def rhs(zz):
        e=X.S.esym(zz); return -X.S.vieta_jac(zz,e).conj().T@(e-c)
    def ev(zz): return np.log10(np.linalg.norm(X.S.esym(zz)-c)/(1e-10*np.linalg.norm(c))+1e-300)
    zz,t,nf,why=X.S.flow(rhs,z0,ev,max_nfev=200000,wall=60,rtol=1e-10,atol=1e-13)
    return 0.5*np.linalg.norm(X.S.esym(zz)-c)**2, why
with Pool(4) as p: out=p.map(run,tasks)
res={}
for (r,eps),(E,why) in zip(meta,out):
    k=f"r={r},eps={eps}"; d=res.setdefault(k,dict(starts=0,to_roots=0,to_ghost=0,budget=0))
    d['starts']+=1; d['to_roots']+=int(E<1e-12); d['to_ghost']+=int(abs(E-Estar)<1e-6*Estar); d['budget']+=int(why!='converged')
print(json.dumps(res))
json.dump(res,open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'output', 'extras_ghost2_flat.json'),'w'),indent=1)
