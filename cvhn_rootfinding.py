#!/usr/bin/env python3
"""
Simulation of root finding with a complex-valued Hopfield network (CVHN).

Reproduces
  * Paper:  "Complex-Valued Hopfield Networks: Theory and Applications", Section 4
            (squared-residual energy, W = A^H A, theta = A^H b, dz/dt = -eta J^H f,
            one-neuron runs and the 3-neuron Vieta network on
            p(z) = z^3 - 2z^2 + 4z - 8 = (z - 2)(z^2 + 4)).
  * New section: "When Can a Complex-Valued Hopfield Network Get Stuck?"
            (Mishra-Kalra cubic, ghost false roots of (z-2)(z^2+lam), slowdown table,
            trap-test table, step-size / period-2 table, no-Hopf eigenvalue check).

Every root the network returns is checked against numpy.roots.

Run:   python3 cvhn_rootfinding.py [--out DIR] [--quick]
Needs: numpy, scipy, matplotlib.
Writes figures (PNG) and results.json into DIR (default: ./output).
"""
from __future__ import annotations

import argparse
import json
import time
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TOL_P = 1e-8          # stopping rule of the new section: |p| < 1e-8
RESULTS: dict = {}


# ----------------------------------------------------------------------------
# Generic squared-residual network  f(z) = A phi(z) - b   (paper, Section 4)
# ----------------------------------------------------------------------------
class ResidualCVHN:
    """Continuous CVHN for f(z) = A phi(z) - b, z in C^n.

    phi(z) is a vector of monomials given by integer exponent rows.
    Network parameters (paper eq. in Sec. 4):  W = A^H A (Hermitian),  theta = A^H b.
    Energy  E = 1/2 ||f||^2 = 1/2 phi^H W phi - Re(phi^H theta) + c.
    Dynamics  tau dz/dt = -eta J_f^H f = -eta J_phi^H (W phi - theta).
    """

    def __init__(self, A, b, exponents, eta=1.0, tau=1.0):
        self.A = np.asarray(A, complex)
        self.b = np.asarray(b, complex)
        self.exps = np.asarray(exponents, int)          # (m, n)
        self.W = self.A.conj().T @ self.A
        self.theta = self.A.conj().T @ self.b
        self.c = 0.5 * np.vdot(self.b, self.b).real
        self.eta, self.tau = eta, tau
        self.n = self.exps.shape[1]

    def phi(self, z):
        return np.prod(z[None, :] ** self.exps, axis=1)

    def jphi(self, z):
        """d phi_m / d z_j  (holomorphic Jacobian of the monomial vector)."""
        m, n = self.exps.shape
        J = np.zeros((m, n), complex)
        for j in range(n):
            e = self.exps.copy()
            coef = e[:, j].astype(float)
            e[:, j] = np.maximum(e[:, j] - 1, 0)
            J[:, j] = coef * np.prod(z[None, :] ** e, axis=1)
        return J

    def f(self, z):
        return self.A @ self.phi(z) - self.b

    def energy(self, z):
        ph = self.phi(z)
        return (0.5 * np.vdot(ph, self.W @ ph) - np.vdot(ph, self.theta)).real + self.c

    def energy_direct(self, z):
        r = self.f(z)
        return 0.5 * np.vdot(r, r).real

    def velocity(self, z):
        ph = self.phi(z)
        return -(self.eta / self.tau) * self.jphi(z).conj().T @ (self.W @ ph - self.theta)


def monomials(n, deg):
    """All exponent rows of total degree <= deg in n variables (highest first)."""
    rows = []
    for d in range(deg, -1, -1):
        for combo in combinations_with_replacement(range(n), d):
            e = [0] * n
            for k in combo:
                e[k] += 1
            rows.append(e)
    return rows


# ----------------------------------------------------------------------------
# Polynomial helpers
# ----------------------------------------------------------------------------
def polyfun(coeffs):
    c = np.asarray(coeffs, complex)
    dc = np.polyder(c)
    return (lambda z: np.polyval(c, z)), (lambda z: np.polyval(dc, z))


def single_neuron_rhs(p, dp, eta=1.0):
    """dz/dt = -eta conj(p'(z)) p(z)  (paper Sec. 4 example)."""
    return lambda z: -eta * np.conj(dp(z)) * p(z)


def esym(z):
    """Elementary symmetric polynomials e_1..e_N."""
    e = np.zeros(len(z) + 1, complex)
    e[0] = 1
    for zi in z:
        e[1:] = e[1:] + zi * e[:-1]
    return e[1:]


def vieta_targets(coeffs):
    a = np.asarray(coeffs, complex)
    N = len(a) - 1
    return np.array([(-1) ** k * a[k] / a[0] for k in range(1, N + 1)])


def vieta_jac(z):
    """J[k, i] = d e_{k+1} / d z_i = e_k(z without z_i)."""
    N = len(z)
    J = np.empty((N, N), complex)
    for i in range(N):
        J[0, i] = 1.0
        if N > 1:
            J[1:, i] = esym(np.delete(z, i))
    return J


def vieta_rhs(c, eta=1.0):
    def rhs(z):
        r = esym(z) - c
        return -eta * vieta_jac(z).conj().T @ r
    return rhs


def vieta_energy(z, c):
    r = esym(z) - c
    return 0.5 * np.vdot(r, r).real


# ----------------------------------------------------------------------------
# ODE integration of complex flows (real-split so stiff solvers can be used)
# ----------------------------------------------------------------------------
class _Budget(Exception):
    pass


def integrate(rhs, z0, T, event=None, method="LSODA", rtol=1e-10, atol=1e-14,
              dense_pts=None, max_step=np.inf, max_nfev=None):
    """Integrate dz/dt = rhs(z) for complex z. Optional terminal event (z -> float,
    stop when it falls through 0) and an evaluation budget (stops early, returns last state)."""
    z0 = np.atleast_1d(np.asarray(z0, complex))
    n = z0.size
    state = {"n": 0, "t": 0.0, "y": None}

    def fr(t, y):
        state["n"] += 1
        if max_nfev is not None and state["n"] > max_nfev:
            raise _Budget
        state["t"], state["y"] = t, y
        v = rhs(y[:n] + 1j * y[n:])
        return np.concatenate([v.real, v.imag])

    ev = None
    if event is not None:
        def ev(t, y):
            return event(y[:n] + 1j * y[n:])
        ev.terminal = True
        ev.direction = -1
    try:
        sol = solve_ivp(fr, (0, T), np.concatenate([z0.real, z0.imag]), method=method,
                        rtol=rtol, atol=atol, events=ev, t_eval=dense_pts, max_step=max_step)
    except _Budget:
        y = state["y"]
        return np.array([state["t"]]), (y[:n] + 1j * y[n:])[:, None], None
    Z = sol.y[:n] + 1j * sol.y[n:]
    t_hit = sol.t_events[0][0] if (event is not None and len(sol.t_events[0])) else None
    return sol.t, Z, t_hit


def match_roots(found, true):
    """Max distance after greedy matching of found roots to true roots."""
    found, true = list(np.atleast_1d(found)), list(np.atleast_1d(true))
    err = 0.0
    for f in found:
        k = int(np.argmin([abs(f - r) for r in true]))
        err = max(err, abs(f - true[k]))
        true.pop(k)
    return err


def fmt(z, d=6):
    z = complex(z)
    re, im = round(z.real, d) + 0.0, round(z.imag, d) + 0.0
    if im == 0:
        return f"{re:g}"
    if re == 0:
        return f"{im:g}i"
    return f"{re:g}{'+' if im > 0 else '-'}{abs(im):g}i"


# ============================================================================
# Experiment 1: paper Sec. 4, one neuron on the cubic
# ============================================================================
CUBIC = [1, -2, 4, -8]   # z^3 - 2z^2 + 4z - 8 = (z - 2)(z^2 + 4)


def exp1_single_neuron(out):
    p, dp = polyfun(CUBIC)
    rhs = single_neuron_rhs(p, dp)
    true = np.roots(CUBIC)
    starts = [1.5 + 0.1j, 0.3 + 1.5j, 0.3 - 1.5j]
    rows, trajs = [], []
    for z0 in starts:
        ts = np.linspace(0, 5, 2001)
        t, Z, t_hit = integrate(rhs, z0, 50, event=lambda z: abs(p(z[0])) - TOL_P)
        t2, Z2, _ = integrate(rhs, z0, t_hit,
                              dense_pts=np.concatenate([[0], np.geomspace(1e-5, t_hit, 800)]))
        zf = Z[0, -1]
        r = true[np.argmin(abs(true - zf))]
        rows.append(dict(start=fmt(z0), root=fmt(zf, 8), numpy_root=fmt(r, 8),
                         error=float(abs(zf - r)), t_to_tol=float(t_hit)))
        trajs.append((t2, Z2[0]))

    # Matrix form of the same problem: phi = [z^3, z^2, z, 1], A = [1,-2,4,-8], b = 0
    net = ResidualCVHN(np.array([CUBIC]), [0], [[3], [2], [1], [0]])
    zt = np.array([0.7 - 0.4j])
    mat = dict(
        W_hermitian=bool(np.allclose(net.W, net.W.conj().T)),
        W=net.W.real.astype(int).tolist(),
        energy_matrix_vs_direct=float(abs(net.energy(zt) - 0.5 * abs(p(zt[0])) ** 2)),
        velocity_matrix_vs_direct=float(abs(net.velocity(zt)[0] - rhs(zt[0]))),
    )
    RESULTS["exp1_single_neuron"] = dict(rows=rows, numpy_roots=[fmt(r, 8) for r in true],
                                         matrix_form_check=mat)

    # --- Figure: trajectories over |p| landscape + energy decay
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    x, y = np.meshgrid(np.linspace(-1, 3.2, 400), np.linspace(-3, 3, 400))
    Zg = x + 1j * y
    cs = ax[0].contourf(x, y, np.log10(0.5 * abs(p(Zg)) ** 2 + 1e-12), 30, cmap="Greys")
    fig.colorbar(cs, ax=ax[0], label=r"$\log_{10} E$")
    cols = ["#d62728", "#1f77b4", "#2ca02c"]
    for (t, z), z0, c in zip(trajs, starts, cols):
        ax[0].plot(z.real, z.imag, color=c, lw=2, label=f"start {fmt(z0)}")
        ax[0].plot(z0.real, z0.imag, "o", color=c)
    ax[0].plot(true.real, true.imag, "k*", ms=14, label="numpy.roots")
    ax[0].set(xlabel="Re z", ylabel="Im z", title=r"One neuron, $p(z)=z^3-2z^2+4z-8$")
    ax[0].legend(fontsize=8, loc="upper right")
    for (t, z), c in zip(trajs, cols):
        ax[1].semilogy(t, 0.5 * abs(p(z)) ** 2, color=c)
    ax[1].set(xlabel="t", ylabel="E(t)", title="Energy is monotone (Lyapunov)")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig1_single_neuron.png", dpi=150)
    plt.close(fig)

    # --- Figure: basins of attraction of the gradient flow.
    # The flow direction -conj(p')p equals |p'|^2 * (Newton direction -p/p'), a positive
    # rescaling of time, so the trajectories (hence basins) are those of dz/ds = -p/p'.
    x, y = np.meshgrid(np.linspace(-4, 4, 320), np.linspace(-4, 4, 320))
    z = (x + 1j * y).ravel()
    ds = 0.025
    for _ in range(1000):
        def F(w):
            d = dp(w)
            v = -p(w) / np.where(abs(d) < 1e-12, 1e-12, d)
            m = abs(v)
            return np.where(m > 1, v / m, v)      # cap speed; same trajectory
        k1 = F(z); k2 = F(z + ds / 2 * k1); k3 = F(z + ds / 2 * k2); k4 = F(z + ds * k3)
        z = z + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    lab = np.argmin(abs(z[:, None] - true[None, :]), axis=1)
    ok = np.min(abs(z[:, None] - true[None, :]), axis=1) < 1e-6
    lab = np.where(ok, lab, -1).reshape(x.shape)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    from matplotlib.colors import ListedColormap
    order = np.argsort([np.angle(r) for r in true])
    cmap = ListedColormap(["#000000", "#fdd0a2", "#c6dbef", "#c7e9c0"])
    ax.imshow(lab, extent=[-4, 4, -4, 4], origin="lower", cmap=cmap, vmin=-1, vmax=2)
    ax.plot(true.real, true.imag, "k*", ms=12)
    for z0 in starts:
        ax.plot(z0.real, z0.imag, "ko", mfc="w")
    for i, r in enumerate(true):
        ax.annotate(fmt(r, 3), (r.real, r.imag), xytext=(6, 6), textcoords="offset points")
    ax.set(xlabel="Re z", ylabel="Im z", title="Basins of the one-neuron flow")
    fig.tight_layout()
    fig.savefig(out / "fig2_basins.png", dpi=150)
    plt.close(fig)
    RESULTS["exp1_single_neuron"]["basin_fraction_unconverged"] = float(np.mean(lab == -1))


# ============================================================================
# Experiment 2: paper Sec. 4, 3-neuron Vieta network (all roots in one run)
# ============================================================================
def exp2_vieta(out, rng):
    c = vieta_targets(CUBIC)               # -> e1 = 2, e2 = 4, e3 = 8
    true = np.roots(CUBIC)
    z0 = rng.normal(size=3) + 1j * rng.normal(size=3)
    rhs = vieta_rhs(c)
    t, Z, t_hit = integrate(rhs, z0, 200, event=lambda z: vieta_energy(z, c) - 1e-24,
                            dense_pts=None)
    tt = np.concatenate([[0], np.geomspace(1e-4, t_hit, 800)])
    t, Z, _ = integrate(rhs, z0, t_hit, dense_pts=tt)
    zf = Z[:, -1]

    # same network with bounded split-complex tanh activation, Cauchy radius (rule 2)
    Rc = 1 + max(abs(np.asarray(CUBIC[1:]) / CUBIC[0]))

    def g(u):
        return Rc * (np.tanh(u.real / Rc) + 1j * np.tanh(u.imag / Rc))

    def rhs_act(u):
        z = g(u)
        v = rhs(z)                         # -J^H f evaluated at the outputs
        return (1 - np.tanh(u.real / Rc) ** 2) * v.real + 1j * (1 - np.tanh(u.imag / Rc) ** 2) * v.imag
    gi = lambda z: Rc * (np.arctanh(z.real / Rc) + 1j * np.arctanh(z.imag / Rc))
    _, U, t_hit_act = integrate(rhs_act, gi(z0), 500,
                                event=lambda u: vieta_energy(g(u), c) - 1e-24)
    zact = g(U[:, -1])

    RESULTS["exp2_vieta"] = dict(
        targets=[fmt(x) for x in c], start=[fmt(x, 4) for x in z0],
        roots=[fmt(x, 8) for x in np.sort_complex(zf)],
        numpy_roots=[fmt(x, 8) for x in np.sort_complex(true)],
        max_error=float(match_roots(zf, true)), t_to_E_below_1e24=float(t_hit),
        tanh_activation=dict(cauchy_radius=float(Rc), max_error=float(match_roots(zact, true)),
                             t=float(t_hit_act)))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for k, col in enumerate(["#d62728", "#1f77b4", "#2ca02c"]):
        ax[0].plot(Z[k].real, Z[k].imag, color=col, lw=2, label=f"neuron {k+1}")
        ax[0].plot(z0[k].real, z0[k].imag, "o", color=col)
    ax[0].plot(true.real, true.imag, "k*", ms=14, label="numpy.roots")
    ax[0].set(xlabel="Re z", ylabel="Im z", title="Vieta network: 3 neurons, one run")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3)
    E = [vieta_energy(Z[:, i], c) for i in range(Z.shape[1])]
    ax[1].semilogy(t, E, "k")
    ax[1].set(xlabel="t", ylabel="E(t)", title=r"$E=\frac{1}{2}\sum_k|e_k-c_k|^2$, targets (2, 4, 8)")
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig3_vieta.png", dpi=150)
    plt.close(fig)


# ============================================================================
# Experiment 3: new section Sec. 2, real network vs complex (Mishra-Kalra cubic)
# ============================================================================
def exp3_mishra_kalra(out):
    coeffs = [1, -6, 11, -2]
    p, dp = polyfun(coeffs)
    true = np.roots(coeffs)
    crit = np.roots(np.polyder(coeffs)).real            # p' = 0 on the real line
    ghost = crit[np.argmax(crit)]                          # local min of p, p > 0 -> ghost
    rhs = single_neuron_rhs(p, dp)
    real_rows, cplx_rows = [], []
    for x0 in [-2.0, -1.0, 0.0, 0.5, 1.0, 1.4, 1.5, 2.0, 3.0, 4.0, 5.0]:
        _, Z, _ = integrate(rhs, x0, 2000)
        xf = Z[0, -1].real
        real_rows.append(dict(start=x0, final=round(xf, 5), p_final=float(abs(p(xf))),
                              is_root=bool(abs(p(xf)) < 1e-6)))
    for z0 in [-1 + 0.5j, 3 + 1j, 3 - 1j, 5 + 0.1j, 1.5 + 0.01j]:
        _, Z, th = integrate(rhs, z0, 2000, event=lambda z: abs(p(z[0])) - TOL_P)
        zf = Z[0, -1]
        cplx_rows.append(dict(start=fmt(z0), root=fmt(zf, 5),
                              error_vs_numpy=float(np.min(abs(true - zf))), t=float(th)))
    RESULTS["exp3_mishra_kalra"] = dict(
        numpy_roots=[fmt(r, 5) for r in true], real_critical_points=[round(c, 5) for c in crit],
        ghost=round(float(ghost), 5), E_at_ghost=float(0.5 * abs(p(ghost)) ** 2),
        real_network=real_rows, complex_network=cplx_rows)

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    xs = np.linspace(-0.5, 4.2, 600)
    ax.plot(xs, 0.5 * abs(p(xs)) ** 2, "k")
    ax.axvline(true[np.isreal(true)].real[0], color="g", ls="--", label="real root 0.2037")
    ax.axvline(ghost, color="r", ls="--", label=f"ghost x = {ghost:.4f} (E > 0)")
    ax.set(xlabel="x (real network)", ylabel=r"$E=\frac{1}{2} p(x)^2$",
           title=r"$x^3-6x^2+11x-2$ on the real line", ylim=(0, 20))
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig4_mishra_kalra_real_line.png", dpi=150)
    plt.close(fig)


# ============================================================================
# Experiment 4: new section Sec. 2 and 4, ghosts of (z-2)(z^2+lam) and slowdown
# ============================================================================
def exp4_ghost_and_slowdown(out):
    rows = []
    for lam in [0.1, 0.01, 0.001]:
        coeffs = np.polymul([1, -2], [1, 0, lam])
        p, dp = polyfun(coeffs)
        rhs = single_neuron_rhs(p, dp)
        x1 = (2 - np.sqrt(4 - 3 * lam)) / 3
        _, Z, _ = integrate(rhs, -1.0, 1e6)          # real network from x = -1
        xr = Z[0, -1].real
        res = dict(lam=lam, ghost_formula=x1, real_final=xr, real_p=float(abs(p(xr))))
        for name, z0 in [("near_ghost", -1 + 0.001j), ("far", 0.5 + 3j)]:
            _, Z, th = integrate(rhs, z0, 1e6, event=lambda z: abs(p(z[0])) - TOL_P)
            zf = Z[0, -1]
            res[name + "_t"] = float(th)
            res[name + "_root"] = fmt(zf, 5)
            res[name + "_err"] = float(np.min(abs(np.roots(coeffs) - zf)))
        res["predicted_t"] = float(np.log(1e8) / (16 * lam))
        # refined: the slow phase starts when |z - r| ~ sqrt(lam), i.e. |p| ~ 4 lam
        res["predicted_t_refined"] = float(np.log(4 * lam / TOL_P) / (16 * lam))
        rows.append(res)

    # repeated root lam = 0: |z| ~ (16 t)^(-1/2)
    p0, dp0 = polyfun([1, -2, 0, 0])
    tt = np.logspace(-1, 5, 200)
    _, Z, _ = integrate(single_neuron_rhs(p0, dp0), 0.3 + 0.2j, tt[-1], dense_pts=tt)
    d = abs(Z[0])
    slope = np.polyfit(np.log(tt[100:]), np.log(d[100:]), 1)[0]
    RESULTS["exp4_ghost_slowdown"] = dict(rows=rows, repeated_root_loglog_slope=float(slope))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    lams = np.logspace(-3.5, -0.3, 14)
    t_far = []
    for lam in lams:
        coeffs = np.polymul([1, -2], [1, 0, lam])
        p, dp = polyfun(coeffs)
        _, _, th = integrate(single_neuron_rhs(p, dp), 0.5 + 3j, 1e7,
                             event=lambda z: abs(p(z[0])) - TOL_P)
        t_far.append(th)
    ax[0].loglog(lams, t_far, "o-", label="simulated, start 0.5+3i")
    ax[0].loglog(lams, np.log(1e8) / (16 * lams), "k--", label=r"$\ln(10^8)/(16\lambda)$ (paper)")
    ax[0].loglog(lams, np.log(4 * lams / TOL_P) / (16 * lams), "r:", lw=2,
                 label=r"$\ln(4\lambda/10^{-8})/(16\lambda)$ (refined)")
    ax[0].set(xlabel=r"$\lambda$", ylabel=r"time to $|p|<10^{-8}$",
              title=r"Slowdown near the pair $\pm i\sqrt{\lambda}$")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3, which="both")
    ax[1].loglog(tt, d, label=r"$|z(t)|$, repeated root at 0")
    ax[1].loglog(tt, 1 / np.sqrt(16 * tt), "k--", label=r"$(16t)^{-1/2}$")
    ax[1].set(xlabel="t", ylabel="distance to root", title=r"$\lambda=0$: algebraic, not exponential")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=.3, which="both")
    fig.tight_layout()
    fig.savefig(out / "fig5_slowdown.png", dpi=150)
    plt.close(fig)
    RESULTS["exp4_ghost_slowdown"]["sweep"] = dict(lam=lams.tolist(), t_far=list(map(float, t_far)))


# ============================================================================
# Experiment 5: new section Sec. 3, trap tests (table "Numerical evidence")
# ============================================================================
def run_to_rest(rhs, energy, z0, T=2e4, max_nfev=200_000):
    """Integrate the gradient flow until E < 1e-24, time T or the evaluation budget.
    Returns final z and E."""
    _, Z, _ = integrate(rhs, z0, T, event=lambda z: np.log10(energy(z) + 1e-300) + 24,
                        rtol=1e-9, atol=1e-12, max_nfev=max_nfev)
    z = Z[:, -1]
    return z, energy(z)


def exp5_trap_tests(rng, quick=False):
    scale = 0.25 if quick else 1.0
    table = []

    # Classification of a run (the "ended away from a solution" column):
    #   solved  : neurons match numpy.roots to relative error 1e-6
    #   slow    : neurons match to 1e-3 but the flow had not yet reached E < 1e-16 within the
    #             evaluation budget (close roots or very large roots); not a trap
    #   failed  : anything else (ended away from a solution)
    def vieta_case(a, z0):
        c = vieta_targets(a)
        z, E = run_to_rest(vieta_rhs(c), lambda z: vieta_energy(z, c), z0)
        r = np.roots(a)
        rel = match_roots(z, r) / max(1, np.max(abs(r)))
        if rel < 1e-6 or E < 1e-16:
            return "solved", rel
        return ("slow" if rel < 1e-3 else "failed"), rel

    # (a) Vieta, random complex coefficients, N = 3, 5, 8, 12 -- 800 runs total
    n_each = int(200 * scale)
    counts = dict(solved=0, slow=0, failed=0)
    for N in [3, 5, 8, 12]:
        for _ in range(n_each):
            a = rng.normal(size=N + 1) + 1j * rng.normal(size=N + 1)
            z0 = rng.normal(size=N) + 1j * rng.normal(size=N)
            counts[vieta_case(a, z0)[0]] += 1
    table.append(dict(test="Vieta network, random complex coefficients, N = 3, 5, 8, 12",
                      runs=4 * n_each, failed=counts["failed"], slow=counts["slow"]))

    # (b) random 2 quadratic equations in 2 complex unknowns, using the W = A^H A network
    exps = monomials(2, 2)            # x^2, xy, y^2, x, y, 1
    n_sys = int(1500 * scale)
    counts = dict(solved=0, slow=0, failed=0)
    for _ in range(n_sys):
        A = rng.normal(size=(2, 6)) + 1j * rng.normal(size=(2, 6))
        net = ResidualCVHN(A[:, :5], -A[:, 5], [e for e in exps if sum(e) > 0])
        z0 = rng.normal(size=2) + 1j * rng.normal(size=2)
        z, E = run_to_rest(net.velocity, net.energy_direct, z0)
        res = np.linalg.norm(net.f(z))
        counts["solved" if res < 1e-8 else ("slow" if res < 1e-4 else "failed")] += 1
    table.append(dict(test="Random systems of 2 quadratic equations in 2 complex unknowns "
                           "(W = A^H A, theta = A^H b)", runs=n_sys,
                      failed=counts["failed"], slow=counts["slow"]))

    # (c)/(d) Vieta N = 4, real coefficients, complex vs real starts
    n4 = int(200 * scale)
    for label, cplx in [("complex starts", True), ("real starts", False)]:
        counts = dict(solved=0, slow=0, failed=0)
        n_all_real = 0
        for _ in range(n4):
            a = rng.normal(size=5)
            n_all_real += int(np.all(abs(np.roots(a).imag) < 1e-9))
            z0 = rng.normal(size=4) + (1j * rng.normal(size=4) if cplx else 0)
            counts[vieta_case(a, z0)[0]] += 1
        table.append(dict(test=f"Vieta network, real coefficients, {label}, N = 4",
                          runs=n4, failed=counts["failed"], slow=counts["slow"],
                          polys_with_all_roots_real=n_all_real))

    # (e) degenerate system: 1 - u^2/4 = 0, u(2 - u) = 0, u = x + y
    A = np.array([[-0.25, -0.5, -0.25, 0, 0, 1],      # 1 - (x+y)^2/4
                  [-1, -2, -1, 2, 2, 0]], complex)    # 2(x+y) - (x+y)^2
    net = ResidualCVHN(A, [0, 0], exps)
    z, E = run_to_rest(net.velocity, net.energy_direct, np.array([0.05 + 0.02j, -0.03 - 0.01j]))
    table.append(dict(test="Degenerate system, start near x + y = 0", runs=1,
                      failed=int(E > 1e-10), final_E=float(E),
                      final_x_plus_y=fmt(z.sum(), 8)))

    # (f)/(g) Vieta N = 4, all neurons equal, then with a 1e-6 random shift
    a = np.array([1, -1.0, 2.0, 0.5, -3.0]) + 0j
    c = vieta_targets(a)
    zeq = np.full(4, 0.4 + 0.7j)
    z, E = run_to_rest(vieta_rhs(c), lambda z: vieta_energy(z, c), zeq, T=200)
    Jfin = vieta_rhs(c)(z)
    table.append(dict(test="Vieta network, N = 4, all neurons started equal", runs=1,
                      failed=int(E > 1e-10), final_E=float(E),
                      grad_norm=float(np.linalg.norm(Jfin)),
                      neuron_spread=float(np.ptp(abs(z)))))
    z0 = zeq + 1e-6 * (rng.normal(size=4) + 1j * rng.normal(size=4))
    z, E = run_to_rest(vieta_rhs(c), lambda z: vieta_energy(z, c), z0)
    table.append(dict(test="Same start plus a random shift of size 1e-6", runs=1,
                      failed=int(E > 1e-10), final_E=float(E),
                      max_root_error_vs_numpy=float(match_roots(z, np.roots(a)))))
    RESULTS["exp5_trap_tests"] = table


# ============================================================================
# Experiment 6: new section Sec. 5, step size, period-2 cycles
# ============================================================================
def exp6_step_size(out, rng):
    p, dp = polyfun(CUBIC)
    ddp = lambda z: 6 * z - 4
    true = np.roots(CUBIC)
    # L = max eigenvalue of the real Hessian of E = |p|^2/2, = |p'|^2 + |p p''|, on |p| <= 30
    x, y = np.meshgrid(np.linspace(-5, 5, 1500), np.linspace(-5, 5, 1500))
    Zg = x + 1j * y
    region = abs(p(Zg)) <= 30
    L = float(np.max((abs(dp(Zg)) ** 2 + abs(p(Zg) * ddp(Zg)))[region]))
    rows = []

    # global safe step: 296 starts in the region
    cand = Zg[region]
    starts = cand[rng.choice(cand.size, 296, replace=False)]
    for fac in [0.9, 1.0]:
        h = fac * 2 / L
        z = starts.copy()
        E = 0.5 * abs(p(z)) ** 2
        mono = True
        for _ in range(200000):
            z = z - h * np.conj(dp(z)) * p(z)
            En = 0.5 * abs(p(z)) ** 2
            mono &= bool(np.all(En <= E + 1e-15))
            E = En
            if np.all(abs(p(z)) < TOL_P):
                break
        conv = int(np.sum(np.min(abs(z[:, None] - true[None]), axis=1) < 1e-6))
        rows.append(dict(h=f"{fac} x 2/L = {h:.3e}", outcome=f"{conv}/296 converged; "
                         f"energy never increased: {mono}"))

    h0 = 2 / abs(dp(2)) ** 2
    for fac in [0.98, 1.05, 1.2]:
        h = fac * h0
        z = 2 + 0.05 + 0.05j
        orbit = []
        for k in range(20000):
            z = z - h * np.conj(dp(z)) * p(z)
            if k >= 19998:
                orbit.append(z)
        if abs(orbit[-1] - 2) < 1e-8:
            out_s = "converges to the root 2"
        else:
            out_s = f"period-2 cycle between {fmt(orbit[0], 3)} and {fmt(orbit[1], 3)}"
        rows.append(dict(h=f"{fac} x 2/|p'(2)|^2 = {h:.5f}", outcome=out_s))
    RESULTS["exp6_step_size"] = dict(L=L, local_threshold=h0, ratio=h0 / (2 / L), rows=rows)

    # Figure: bifurcation diagram of the discrete map near root 2
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for fac in np.linspace(0.9, 1.25, 300):
        h = fac * h0
        z = 2 + 0.05 + 0.05j
        for _ in range(3000):
            z = z - h * np.conj(dp(z)) * p(z)
        pts = []
        for _ in range(8):
            z = z - h * np.conj(dp(z)) * p(z)
            pts.append(abs(z - 2))
        ax.plot([fac] * len(pts), pts, "k.", ms=1.5)
    ax.axvline(1.0, color="r", ls="--", lw=1)
    ax.set(xlabel=r"$h\,/\,(2/|p'(2)|^2)$", ylabel=r"$|z_k-2|$ (late iterates)",
           title=r"Flip (period-doubling) bifurcation at $h = 2/|p'(2)|^2$")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out / "fig6_step_size_bifurcation.png", dpi=150)
    plt.close(fig)


# ============================================================================
# Experiment 7: new section Sec. 5, no Hopf bifurcation with Hermitian W
# ============================================================================
def real_form(W):
    """Interleaved real 2n x 2n matrix of complex multiplication by W."""
    n = W.shape[0]
    M = np.zeros((2 * n, 2 * n))
    M[0::2, 0::2] = W.real
    M[0::2, 1::2] = -W.imag
    M[1::2, 0::2] = W.imag
    M[1::2, 1::2] = W.real
    return M


def act_derivative(u, kind):
    n = u.size
    D = np.zeros((2 * n, 2 * n))
    for k, uk in enumerate(u):
        if kind == "split":
            D[2 * k, 2 * k] = 1 / np.cosh(uk.real) ** 2
            D[2 * k + 1, 2 * k + 1] = 1 / np.cosh(uk.imag) ** 2
        else:   # amplitude-phase: tanh(|u|) e^{i arg u}
            r = abs(uk)
            e = np.array([uk.real, uk.imag]) / r
            P = np.outer(e, e)
            D[2 * k:2 * k + 2, 2 * k:2 * k + 2] = P / np.cosh(r) ** 2 + (np.tanh(r) / r) * (np.eye(2) - P)
    return D


def exp7_no_hopf(rng, quick=False):
    n_cases = 500 if quick else 2000
    res = {}
    for kind in ["split", "amplitude-phase"]:
        worst = 0.0
        for _ in range(n_cases):
            n = rng.integers(2, 7)
            B = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            W = (B + B.conj().T) / 2
            R = rng.uniform(0.2, 5)
            u = rng.normal(size=n) + 1j * rng.normal(size=n)
            Jac = -np.eye(2 * n) / R + real_form(W) @ act_derivative(u, kind)
            worst = max(worst, np.max(abs(np.linalg.eigvals(Jac).imag)))
        res[kind] = dict(cases=n_cases, max_abs_imag_eigenvalue=float(worst))
    n = 4
    W = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    u = rng.normal(size=n) + 1j * rng.normal(size=n)
    ev = np.linalg.eigvals(-np.eye(2 * n) + real_form(W) @ act_derivative(u, "split"))
    res["non_hermitian_example"] = [fmt(e, 3) for e in ev if abs(e.imag) > 1e-6][:4]
    RESULTS["exp7_no_hopf"] = res


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    ap.add_argument("--quick", action="store_true", help="fewer random runs")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    steps = [("1 one neuron", lambda: exp1_single_neuron(out)),
             ("2 Vieta", lambda: exp2_vieta(out, rng)),
             ("3 Mishra-Kalra", lambda: exp3_mishra_kalra(out)),
             ("4 ghost/slowdown", lambda: exp4_ghost_and_slowdown(out)),
             ("5 trap tests", lambda: exp5_trap_tests(rng, args.quick)),
             ("6 step size", lambda: exp6_step_size(out, rng)),
             ("7 no Hopf", lambda: exp7_no_hopf(rng, args.quick))]
    for name, fn in steps:
        t0 = time.time()
        fn()
        print(f"[{time.time() - t0:7.1f}s] experiment {name}")
    RESULTS["meta"] = dict(seed=args.seed, quick=args.quick, numpy=np.__version__)
    (out / "results.json").write_text(json.dumps(RESULTS, indent=2, default=float))
    print(json.dumps(RESULTS, indent=2, default=float))


if __name__ == "__main__":
    main()
