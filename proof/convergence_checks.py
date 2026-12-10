import numpy as np, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))  # repo root
import cvhn_scaling as S
from scipy.integrate import solve_ivp
rng=np.random.default_rng(1)
# 1. dE/dt = -eta ||J^H f||^2 for Vieta, by finite difference
N=6; a=rng.normal(size=N+1)+1j*rng.normal(size=N+1); a/=a[0]; c=S.vieta_targets(a)
E=lambda z:0.5*np.linalg.norm(S.esym(z)-c)**2
z=rng.normal(size=N)+1j*rng.normal(size=N); J=S.vieta_jac(z); g=J.conj().T@(S.esym(z)-c)
h=1e-7; print('dE/dt fd', (E(z-h*g)-E(z+h*g))/(2*h), ' -||J^H f||^2', -np.linalg.norm(g)**2)
# 2. det J = +-Vandermonde
V=np.prod([z[i]-z[j] for i in range(N) for j in range(i+1,N)]); print('|detJ|/|Vandermonde|', abs(np.linalg.det(J))/abs(V))
# 3. equal neurons stay equal
z0=z.copy(); z0[1]=z0[0]
rhs=lambda t,y:(lambda zz:(lambda v:np.concatenate([v.real,v.imag]))(-S.vieta_jac(zz).conj().T@(S.esym(zz)-c)))(y[:N]+1j*y[N:])
sol=solve_ivp(rhs,(0,20),np.concatenate([z0.real,z0.imag]),rtol=1e-10,atol=1e-12); zf=sol.y[:N,-1]+1j*sol.y[N:,-1]
print('|z1-z2| at t=20', abs(zf[0]-zf[1]), ' E', E(zf))
# 4. single neuron: p(z(t))/p(z0) real positive
p=np.array([1,-2,4,-8],complex); dp=np.polyder(p)
f=lambda t,y:(lambda zz:(lambda v:[v.real,v.imag])(-np.conj(np.polyval(dp,zz))*np.polyval(p,zz)))(y[0]+1j*y[1])
z0=0.3+1.5j; sol=solve_ivp(f,(0,0.5),[z0.real,z0.imag],rtol=1e-11,atol=1e-13,dense_output=True)
r=[np.polyval(p,complex(*sol.sol(t)))/np.polyval(p,z0) for t in [0.01,0.05,0.1,0.2]]
print('p(z(t))/p(z0):',np.round(r,10))
# 5. Weierstrass formula J^{-1} f = p(z_i)/(a_N prod(z_i - z_j))
w=np.linalg.solve(J,S.esym(z)-c); pc=np.concatenate([[1],(-1)**np.arange(1,N+1)*c])
Wf=np.array([np.polyval(pc,z[i])/np.prod([z[i]-z[j] for j in range(N) if j!=i]) for i in range(N)])
print('|J^-1 f - W|', np.max(abs(w-Wf)))
# 6. Theorem (triple-cluster degenerate ghost), step 3: critical points of F = Re e3 on S^3
#    in unitary coordinates v_j = (w om^j + w' om^-j)/sqrt3, e3 = (w^3 + w'^3)/(3 sqrt3)
from scipy.optimize import minimize
om=np.exp(2j*np.pi/3)
def e3w(x):
    w,w2=x[0]+1j*x[1],x[2]+1j*x[3]; v=np.array([(w*om**j+w2*om**(-j))/np.sqrt(3) for j in range(3)])
    return np.prod(v)
def Fs(x): return (e3w(x/np.linalg.norm(x))).real
def sgrad(x,h=1e-6):
    return np.array([(Fs(x+h*e)-Fs(x-h*e))/(2*h) for e in np.eye(4)])
crit=[]
rng=np.random.default_rng(3)
for t in range(400):
    x0=rng.normal(size=4); x0/=np.linalg.norm(x0)
    r=minimize(lambda x:np.sum(sgrad(x)**2),x0,method='BFGS',options={'gtol':1e-14})
    x=r.x/np.linalg.norm(r.x)
    if np.linalg.norm(sgrad(x))<1e-7 and not any(np.linalg.norm(x-y)<1e-4 for y in crit): crit.append(x)
pos=[x for x in crit if Fs(x)>0]
def shess_min(x,h=1e-4):
    B=np.linalg.svd(np.eye(4)-np.outer(x,x))[0][:,:3]   # tangent basis
    Hm=np.zeros((3,3))
    for i in range(3):
        for j in range(3):
            f=lambda a,b: Fs(x+a*B[:,i]+b*B[:,j])
            Hm[i,j]=(f(h,h)-f(h,-h)-f(-h,h)+f(-h,-h))/(4*h*h)
    return np.linalg.eigvalsh(Hm).min()
c0=1/(3*np.sqrt(3))
print('critical points of F on S^3:',len(crit),' with F>0:',len(pos),
      ' F values/c:',sorted(set(np.round([Fs(x)/c0 for x in crit],4))))
print('min over F>0 points of lambda_min(spherical Hessian)/(-9F) (>= 1 means lambda_min <= -9F):',
      min(shess_min(x)/(-9*Fs(x)) for x in pos))
