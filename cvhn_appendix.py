#!/usr/bin/env python3
"""
Appendix experiments for the paper: six worked examples run in complex and in real variables,
and a set of failure probes (oscillation, slow convergence, traps).

Part A (comparison). Each example is a square system F(z) = c with REAL coefficients and a real
right-hand side that has at least one real solution. The same system is solved by the gradient
flow on E = 1/2 ||F - c||^2 twice:
    complex network   dz/dt = -J(z)^H (F(z) - c),  z in C^n,  complex random starts
    real network      dx/dt = -J(x)^T (F(x) - c),  x in R^n,  real random starts
Each run ends in one of: solution (||F-c|| < 1e-6), spurious local minimum (gradient ~ 0, F != c,
Hessian positive semidefinite), saddle (gradient ~ 0, Hessian indefinite), not converged by T.

Part B (failure probes). Each probe isolates one mechanism that makes the network fail, oscillate
or slow down, and measures it.

Run:  python3 cvhn_appendix.py [--out output] [--starts 100]     (a few minutes)
Writes output/appendix.json and prints LaTeX table rows.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

T_END = 200.0
T_LONG = 5000.0
TOL_SOL = 1e-6
TOL_GRAD = 1e-6


# ----------------------------------------------------------------------------
# systems: F and J written so that they work for real and complex arguments
# ----------------------------------------------------------------------------
class Poly1:
    """One neuron, one polynomial p(z) = c with c = 0."""
    def __init__(self, coeffs, name):
        self.a = np.asarray(coeffs, float)
        self.da = np.polyder(self.a)
        self.n, self.name = 1, name
        self.c = np.zeros(1)

    def F(self, z):
        return np.array([np.polyval(self.a, z[0])])

    def J(self, z):
        return np.array([[np.polyval(self.da, z[0])]])

    def H(self, z):  # second derivatives T[i,a,b]
        return np.array([[[np.polyval(np.polyder(self.da), z[0])]]])


def esym(z):
    e = np.zeros(len(z) + 1, dtype=np.result_type(z, float))
    e[0] = 1
    for zi in z:
        e[1:] = e[1:] + zi * e[:-1]
    return e[1:]


class Vieta:
    """N neurons, F_k(z) = e_k(z) (elementary symmetric), c_k from the coefficients."""
    def __init__(self, roots, name):
        self.roots = np.asarray(roots, float)
        self.n, self.name = len(roots), name
        self.c = esym(self.roots)

    def F(self, z):
        return esym(z)

    def J(self, z):
        N = len(z)
        Jm = np.empty((N, N), dtype=np.result_type(z, float))
        for i in range(N):
            Jm[0, i] = 1.0
            Jm[1:, i] = esym(np.delete(z, i))
        return Jm


class PolySys:
    """Random square polynomial system with real coefficients (same family as cvhn_general.py)."""
    def __init__(self, n, d, seed, name):
        from itertools import combinations_with_replacement
        rng = np.random.default_rng(seed)
        self.n, self.d, self.name = n, d, name
        mons = [m for k in range(d + 1) for m in combinations_with_replacement(range(n), k)]
        k = len(mons)
        C = rng.normal(size=(n, k))
        for i in range(n):
            C[i, mons.index(tuple([i] * d))] += 3.0
        self.C = C / np.sqrt(k)
        self.E = np.zeros((k, n), int)
        for j, m in enumerate(mons):
            for i in m:
                self.E[j, i] += 1
        self.x_true = rng.normal(size=n)
        self.c = self.F(self.x_true)

    def F(self, z):
        return self.C @ np.prod(z[None, :] ** self.E, axis=1)

    def J(self, z):
        k, n = self.E.shape
        D = np.zeros((k, n), dtype=np.result_type(z, float))
        for i in range(n):
            e = self.E.copy()
            ci = e[:, i].astype(float)
            e[:, i] = np.maximum(e[:, i] - 1, 0)
            D[:, i] = ci * np.prod(z[None, :] ** e, axis=1)
        return self.C @ D


class Collapsed:
    """F(z1,z2) = (z1+z2, (z1+z2)^2): F is constant on lines, so Prop. 2.2 does not apply."""
    def __init__(self, c, name):
        self.n, self.name = 2, name
        self.c = np.asarray(c, float)

    def F(self, z):
        s = z[0] + z[1]
        return np.array([s, s * s])

    def J(self, z):
        s = z[0] + z[1]
        return np.array([[1.0, 1.0], [2 * s, 2 * s]])


# ----------------------------------------------------------------------------
# flows
# ----------------------------------------------------------------------------
def grad(P, z, cplx):
    f = P.F(z) - P.c
    Jm = P.J(z)
    return (Jm.conj().T if cplx else Jm.T) @ f


def energy(P, z):
    f = P.F(z) - P.c
    return 0.5 * float(np.vdot(f, f).real)


def to_real(z, cplx):
    return np.concatenate([z.real, z.imag]) if cplx else np.asarray(z, float)


def from_real(y, n, cplx):
    return y[:n] + 1j * y[n:] if cplx else y


def flow(P, z0, cplx, T=T_END, rtol=1e-9, atol=1e-13, stop=True, tie=None, method="LSODA"):
    """Gradient flow. tie=(i, j) averages the i and j components of the gradient, which keeps
    z_i = z_j exactly (the flow restricted to the invariant set z_i = z_j)."""
    n = P.n

    def rhs(t, y):
        g = -grad(P, from_real(y, n, cplx), cplx)
        if tie is not None:
            i, j = tie
            g[i] = g[j] = 0.5 * (g[i] + g[j])
        return to_real(g, cplx)

    def solved(t, y):
        z = from_real(y, n, cplx)
        return np.linalg.norm(P.F(z) - P.c) - 1e-9
    solved.terminal = True
    solved.direction = -1
    sol = solve_ivp(rhs, (0, T), to_real(np.asarray(z0), cplx), method=method, rtol=rtol, atol=atol,
                    events=solved if stop else None)
    z = from_real(sol.y[:, -1], n, cplx)
    t_hit = float(sol.t_events[0][0]) if (stop and len(sol.t_events[0])) else None
    return z, t_hit, sol


def real_hessian(P, z, cplx, h=1e-6):
    n = P.n
    x = to_real(z, cplx)
    m = x.size
    Hm = np.zeros((m, m))
    for j in range(m):
        e = np.zeros(m)
        e[j] = h
        gp = to_real(grad(P, from_real(x + e, n, cplx), cplx), cplx)
        gm = to_real(grad(P, from_real(x - e, n, cplx), cplx), cplx)
        Hm[:, j] = (gp - gm) / (2 * h)
    return 0.5 * (Hm + Hm.T)


def classify(P, z, cplx):
    r = np.linalg.norm(P.F(z) - P.c)
    if r < TOL_SOL:
        return "solution", r
    g = np.linalg.norm(grad(P, z, cplx))
    if g > TOL_GRAD or r < 1e-3:
        # a small gradient with a small residual is a slow approach to an ill-conditioned root
        return "not converged", r
    lam = np.linalg.eigvalsh(real_hessian(P, z, cplx))
    scale = max(1.0, np.abs(lam).max())
    return ("spurious min" if lam[0] > -1e-6 * scale else "saddle"), r


def distinct(points, tol=1e-4):
    reps = []
    for p in points:
        if not any(np.linalg.norm(p - q) < tol for q in reps):
            reps.append(p)
    return reps


# ----------------------------------------------------------------------------
# Part A: six examples, complex against real
# ----------------------------------------------------------------------------
def examples():
    return [
        ("E1", Poly1([1, 0, -2, 2], "cubic $z^3-2z+2$"), 1.5,
         "one real root $-1.769$, two complex roots"),
        ("E2", Poly1([1, 0, -5, 0, 4, 3], "quintic $z^5-5z^3+4z+3$"), 1.5,
         "three real roots, two complex"),
        ("E3", PolySys(2, 2, 11, "random $n=2$, $d=2$"), 1.5, "$c=F(x_{\\rm true})$, $x_{\\rm true}$ real"),
        ("E4", PolySys(2, 3, 12, "random $n=2$, $d=3$"), 1.5, "$c=F(x_{\\rm true})$, $x_{\\rm true}$ real"),
        ("E5", PolySys(3, 2, 13, "random $n=3$, $d=2$"), 1.5, "$c=F(x_{\\rm true})$, $x_{\\rm true}$ real"),
        ("E6", Vieta([-2, -1, 0.5, 1.5, 3], "Vieta, $N=5$"), 2.0, "roots $-2,-1,\\tfrac12,\\tfrac32,3$ (all real)"),
    ]


def run_example(tag, P, scale, note, starts, rng):
    row = dict(tag=tag, name=P.name, note=note, n=P.n, starts=starts)
    for cplx in (True, False):
        key = "complex" if cplx else "real"
        counts = dict(solution=0, **{"slow solution": 0, "spurious min": 0, "saddle": 0, "not converged": 0})
        times, sols, traps, trap_E = [], [], [], []
        for _ in range(starts):
            z0 = scale * (rng.normal(size=P.n) + (1j * rng.normal(size=P.n) if cplx else 0))
            z, t_hit, _ = flow(P, z0, cplx)
            cls, r = classify(P, z, cplx)
            if cls == "not converged":          # slow, not stuck? continue to T_LONG
                z, t2, _ = flow(P, z, cplx, T=T_LONG - T_END)
                cls, r = classify(P, z, cplx)
                if cls == "solution":
                    cls = "slow solution"
            counts[cls] += 1
            if cls in ("solution", "slow solution"):
                if cls == "solution":
                    times.append(t_hit if t_hit is not None else T_END)
                if isinstance(P, Vieta):
                    sols.append(np.sort_complex(z.astype(complex)))
                else:
                    sols.append(z)
            elif cls == "spurious min":
                traps.append(z)
                trap_E.append(energy(P, z))
        row[key] = dict(counts=counts,
                        median_time=float(np.median(times)) if times else None,
                        p90_time=float(np.percentile(times, 90)) if times else None,
                        distinct_solutions=len(distinct(sols)),
                        distinct_traps=len(distinct(traps, 1e-3)),
                        trap_energy=[float(e) for e in sorted(set(np.round(trap_E, 6)))])
    return row


# ----------------------------------------------------------------------------
# Part B: failure probes
# ----------------------------------------------------------------------------
def euler(P, z0, h, iters, cplx=True):
    z = np.array(z0, complex if cplx else float)
    hist = []
    for k in range(iters):
        z = z - h * grad(P, z, cplx)
        if not np.all(np.isfinite(z)) or np.linalg.norm(z) > 1e6:
            return z, hist, "diverged"
        if k >= iters - 64:
            hist.append(z.copy())
    return z, hist, None


def euler_outcome(P, z0, h, iters=4000):
    z, hist, flag = euler(P, z0, h, iters)
    if flag:
        return flag
    if np.linalg.norm(P.F(z) - P.c) < 1e-8:
        return "converged"
    H = np.array(hist)
    for per in (2, 4, 8):
        if np.max(np.abs(H[per:] - H[:-per])) < 1e-8:
            return f"period-{per} cycle"
    return "bounded, aperiodic"


def probe_step(rng, starts):
    """Discrete network z <- z - h J^H f on E1: oscillation once h exceeds 2/|p'(r)|^2."""
    P = Poly1([1, 0, -2, 2], "")
    roots = np.roots(P.a)
    dp = np.abs(np.polyval(P.da, roots))
    h_star = 2.0 / dp.max() ** 2      # local stability limit of the most stiff root
    out = dict(h_star=float(h_star), h_star_each=[float(2 / d ** 2) for d in dp], rows=[])
    for ratio in (0.5, 0.9, 1.1, 1.5, 2.5, 4.0):
        h = ratio * h_star
        tally = {}
        for _ in range(starts):
            z0 = rng.uniform(-1.5, 1.5) + 1j * rng.uniform(-1.5, 1.5)
            o = euler_outcome(P, np.array([z0]), h)
            tally[o] = tally.get(o, 0) + 1
        out["rows"].append(dict(ratio=ratio, h=float(h), tally=tally))
    # one trajectory each side of h_star near the real root, for the text
    r = roots[np.argmax(dp)]
    traj = {}
    for ratio in (0.9, 1.1):
        z = np.array([r + 1e-3])
        xs = []
        for _ in range(400):
            z = z - ratio * h_star * grad(P, z, True)
            xs.append(complex(z[0]))
        traj[str(ratio)] = dict(last=[[v.real, v.imag] for v in xs[-4:]],
                                amp=float(abs(xs[-1] - xs[-2]) / 2))
    out["traj"] = traj
    return out


def probe_ghost_slowdown():
    """Start at distance delta from the spurious equilibrium of E1 (p'(z)=0, p != 0)."""
    P = Poly1([1, 0, -2, 2], "")
    g = np.sqrt(2 / 3)                  # p'(g) = 0, p(g) = 0.911
    rows = []
    for delta in (1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        _, t, _ = flow(P, np.array([g + 1j * delta]), True, T=1e4, rtol=1e-11, atol=1e-15)
        rows.append(dict(delta=delta, time=t))
    lam = np.linalg.eigvalsh(real_hessian(P, np.array([g + 0j]), True))
    return dict(ghost=g, p_at_ghost=float(np.polyval(P.a, g)), hess_eigs=[float(x) for x in lam], rows=rows)


def probe_real_axis():
    """Complex network started exactly on the real axis stays real and inherits the real trap."""
    P = Poly1([1, 0, -2, 2], "")
    rows = []
    for eps in (0.0, 1e-12, 1e-6, 1e-2):
        z, t, _ = flow(P, np.array([1.2 + 1j * eps]), True, T=1e3)
        cls, r = classify(P, z, True)
        rows.append(dict(eps=eps, outcome=cls, residual=float(r), time=t, z=[z[0].real, z[0].imag]))
    return rows


def probe_double_root():
    """p = (z-1)^2 (z+2): J is singular at the root, so convergence is algebraic, not exponential."""
    rows = []
    for name, a, root in (("simple: $(z-1)(z+2)(z-3)$", np.poly([1, -2, 3]), 1.0),
                          ("double: $(z-1)^2(z+2)$", np.poly([1, 1, -2]), 1.0)):
        P = Poly1(a, "")
        errs = {}
        for tt in (10, 100, 1000, 10000):
            z, _, _ = flow(P, np.array([1.4 + 0.3j]), True, T=tt, rtol=1e-12, atol=1e-18, stop=False)
            errs[str(tt)] = float(abs(z[0] - root))
        rows.append(dict(name=name, err=errs))
    return rows


def probe_ill_conditioned():
    """Vieta network on Wilkinson polynomials: the time budget runs out when sigma_min(J) is tiny."""
    rows = []
    for N in (3, 4, 5, 6):
        roots = np.arange(1, N + 1, dtype=float)
        P = Vieta(roots, "")
        Jr = P.J(roots.astype(complex))
        smin = float(np.linalg.svd(Jr, compute_uv=False)[-1])
        rng = np.random.default_rng(N)
        z0 = (N / 2) + 1.0 * (rng.normal(size=N) + 1j * rng.normal(size=N))
        t0 = time.time()
        z, t, _ = flow(P, z0, True, T=1e3, rtol=1e-10, atol=1e-14)
        zs = np.sort_complex(z)
        err = float(np.max(np.abs(zs - roots)))
        rows.append(dict(N=N, sigma_min=smin, pred_time=float(30 / smin ** 2), time=t, root_err=err,
                         residual=float(np.linalg.norm(P.F(z) - P.c)), wall=time.time() - t0))
    return rows


def probe_collapsed(rng, starts):
    """F = (s, s^2), s = z1+z2, with c = (1, 2): no exact solution; the energy has two separate minima."""
    P = Collapsed([1.0, 2.0], "")
    finals = []
    for _ in range(starts):
        z0 = 1.5 * (rng.normal(size=2) + 1j * rng.normal(size=2))
        z, _, _ = flow(P, z0, True, T=T_END)
        finals.append(z[0] + z[1])
    finals = np.array(finals)
    reps = distinct(finals, 1e-3)
    out = []
    for s in reps:
        k = int(np.sum(np.abs(finals - s) < 1e-3))
        out.append(dict(s=[float(s.real), float(s.imag)],
                        energy=float(0.5 * (abs(s - 1) ** 2 + abs(s * s - 2) ** 2)), count=k))
    return sorted(out, key=lambda d: d["energy"])


def probe_tied_neurons():
    """Vieta network started with two equal neurons: the set z1 = z2 is invariant."""
    P = Vieta([-2, -1, 0.5, 1.5, 3], "")
    base = np.array([0.3 + 0.2j, 0.3 + 0.2j, -1.0 + 0.5j, 1.0 - 0.4j, 2.0 + 0.1j])
    rows = []
    zt, _, _ = flow(P, base, True, T=1e3, tie=(0, 1))
    cls, r = classify(P, zt, True)
    lam = np.linalg.eigvalsh(real_hessian(P, zt, True))
    rows.append(dict(eps="tied", method="LSODA", z=[[float(v.real), float(v.imag)] for v in zt], outcome=cls, residual=float(r), time=None, gap=0.0,
                     n_negative=int(np.sum(lam < -1e-6 * np.abs(lam).max())), min_eig=float(lam[0])))
    # untied runs started at the tied equilibrium, split by eps along the real direction (the
    # Hessian's negative eigenvector) and along the imaginary direction (a stable direction).
    for eps, meth in ((0.0, "RK45"), (1e-12, "RK45"), (1e-8, "RK45"), (1e-12j, "RK45"), (1e-4j, "RK45")):
        z0 = zt.copy()
        z0[0] -= eps / 2
        z0[1] += eps / 2
        z, t, _ = flow(P, z0, True, T=1e3, method=meth)
        cls, r = classify(P, z, True)
        rows.append(dict(eps=str(eps), method=meth, outcome=cls, residual=float(r), time=t,
                         gap=float(abs(z[0] - z[1]))))
    return rows


def probe_real_traps(row_e1):
    """Where the real network gets stuck on E1: x = sqrt(2/3), E = p(x)^2/2."""
    g = np.sqrt(2 / 3)
    p = g ** 3 - 2 * g + 2
    return dict(x=g, energy=float(0.5 * p * p), second_derivative=float((3 * g * g - 2) ** 2 + p * 6 * g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "output"))
    ap.add_argument("--starts", type=int, default=100)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    res = dict(starts=a.starts, T=T_END, comparison=[])
    for tag, P, scale, note in examples():
        t0 = time.time()
        row = run_example(tag, P, scale, note, a.starts, rng)
        res["comparison"].append(row)
        print(tag, row["complex"]["counts"], row["real"]["counts"], f"{time.time()-t0:.0f}s", flush=True)
    res["step"] = probe_step(rng, a.starts)
    print("step", res["step"]["rows"], flush=True)
    res["ghost_slowdown"] = probe_ghost_slowdown()
    print("ghost", res["ghost_slowdown"], flush=True)
    res["real_axis"] = probe_real_axis()
    print("axis", res["real_axis"], flush=True)
    res["double_root"] = probe_double_root()
    print("double", res["double_root"], flush=True)
    res["collapsed"] = probe_collapsed(rng, a.starts)
    print("collapsed", res["collapsed"], flush=True)
    res["tied"] = probe_tied_neurons()
    print("tied", res["tied"], flush=True)
    res["real_trap_e1"] = probe_real_traps(None)
    res["ill_conditioned"] = probe_ill_conditioned()
    print("ill", res["ill_conditioned"], flush=True)
    (out / "appendix.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
