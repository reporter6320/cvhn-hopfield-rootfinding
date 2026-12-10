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
