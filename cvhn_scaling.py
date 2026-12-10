#!/usr/bin/env python3
"""
Scaling study: how does root finding with a complex-valued Hopfield network (CVHN) behave
as the polynomial degree N grows (N = 5 ... 100)?

Two networks are compared on the same polynomials and the same random starts:

  * one neuron + deflation:  dz/dt = -conj(q'(z)) q(z),  q(z) = p(z) / prod_j (z - r_j)
    (implicit deflation by the roots r_j found so far; N sequential one-neuron runs),
    plus a plain multi-start variant without deflation (random restarts, no memory);
  * N-neuron Vieta network:  E = 1/2 sum_k |e_k(z) - c_k|^2, dz/dt = -J^H (e(z) - c).

Polynomial families: random complex (Gaussian) coefficients, random real coefficients,
Wilkinson prod (z - k), a near-repeated cluster plus random roots, and z^N - 1.

Every run is checked against numpy.roots (and against the exact roots where they are known).
Uses the integrator conventions of cvhn_rootfinding.py (SciPy LSODA on the real split).

Run:   python3 cvhn_scaling.py [--out DIR] [--quick] [--workers 4]      (about 45 min on 4 cores)
       python3 cvhn_scaling.py --long 75 77 1500     one long-budget Vieta run (N, seed, seconds)
       python3 cvhn_scaling.py --replot              redraw the figures from DIR/scaling.json
Writes scaling.json, scaling_long.json, fig7_scaling.png and fig8_scaling_conditioning.png.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment

EPS = np.finfo(float).eps
BACKWARD = 1e4 * EPS     # backward-error stop: z is an exact root of p with coefficients
                         # perturbed by at most 2e-12 relative
FAMILIES = ["random complex", "random real", "Wilkinson", "cluster", "roots of unity"]
DEGREES = [5, 10, 15, 20, 30, 50, 75, 100]
WILK_MAX = 20            # prod (z - k) has coefficients beyond 2^53 above N = 20


# ----------------------------------------------------------------------------
# Test polynomials
# ----------------------------------------------------------------------------
def make_poly(family, N, rng):
    """Return (coefficients high->low, exact roots or None)."""
    if family == "random complex":
        return rng.normal(size=N + 1) + 1j * rng.normal(size=N + 1), None
    if family == "random real":
        return rng.normal(size=N + 1) + 0j, None
    if family == "Wilkinson":
        r = np.arange(1, N + 1).astype(complex)
        return np.poly(r).astype(complex), r
    if family == "cluster":
        # 3 roots within 1e-3 of 0.5 (near-repeated) and N - 3 random roots in the unit disc
        m = 3
        cl = 0.5 + 1e-3 * np.exp(2j * np.pi * (np.arange(m) / m + 0.1))
        u = np.sqrt(rng.uniform(0.04, 1, N - m)) * np.exp(2j * np.pi * rng.uniform(size=N - m))
        r = np.concatenate([cl, u])
        return np.poly(r).astype(complex), r
    if family == "roots of unity":
        a = np.zeros(N + 1, complex)
        a[0], a[-1] = 1, -1
        return a, np.exp(2j * np.pi * np.arange(N) / N)
    raise ValueError(family)


def root_conditions(a, r):
    """Relative condition number of each simple root: sum|a_k||r|^k / (|r| |p'(r)|)."""
    dp = np.polyval(np.polyder(a), r)
    s = np.polyval(np.abs(a), np.abs(r))
    with np.errstate(divide="ignore"):
        return s / (np.maximum(np.abs(r), 1e-300) * np.abs(dp))


def match_err(found, ref):
    """Optimal one-to-one matching; returns per-reference-root relative errors."""
    found, ref = np.asarray(found, complex), np.asarray(ref, complex)
    D = np.abs(found[:, None] - ref[None, :])
    i, j = linear_sum_assignment(D)
    err = np.full(len(ref), np.inf)
    err[j] = D[i, j] / np.maximum(1.0, np.abs(ref[j]))
    return err


# ----------------------------------------------------------------------------
# Integrator with an evaluation and wall-clock budget
# ----------------------------------------------------------------------------
class _Budget(Exception):
    pass


def flow(rhs, z0, event, T=1e15, max_nfev=200_000, wall=60.0, rtol=1e-10, atol=1e-14):
    """Integrate dz/dt = rhs(z), z complex, with LSODA on the real split.
    Stops at the terminal event (event(z) falls through 0), at time T, after max_nfev
    right-hand-side evaluations or after `wall` seconds. Returns (z, t, nfev, reason)."""
    z0 = np.atleast_1d(np.asarray(z0, complex))
    n = z0.size
    st = {"n": 0, "t": 0.0, "y": np.concatenate([z0.real, z0.imag]), "t0": time.perf_counter()}

    def fr(t, y):
        st["n"] += 1
        if st["n"] > max_nfev or (st["n"] % 64 == 0 and time.perf_counter() - st["t0"] > wall):
            raise _Budget
        if not np.all(np.isfinite(y)):
            raise _Budget
        st["t"], st["y"] = t, y
        v = rhs(y[:n] + 1j * y[n:])
        return np.concatenate([v.real, v.imag])

    def ev(t, y):
        return event(y[:n] + 1j * y[n:])
    ev.terminal, ev.direction = True, -1
    try:
        with np.errstate(all="ignore"):
            sol = solve_ivp(fr, (0, T), st["y"].copy(), method="LSODA", rtol=rtol, atol=atol,
                            events=ev)
    except _Budget:
        y = st["y"]
        return y[:n] + 1j * y[n:], st["t"], st["n"], "budget"
    except ValueError:
        # the event root-finder can fail when the event function is at rounding noise; the
        # state is then already at the stopping threshold or within noise of it
        y = st["y"]
        z = y[:n] + 1j * y[n:]
        return z, st["t"], st["n"], ("converged" if event(z) <= 0.5 else "fail")
    y = sol.y[:, -1]
    reason = "converged" if len(sol.t_events[0]) else ("T" if sol.status == 0 else "fail")
    return y[:n] + 1j * y[n:], sol.t[-1], st["n"], reason


# ----------------------------------------------------------------------------
# One neuron (gradient flow of |q|^2/2) with implicit deflation
# ----------------------------------------------------------------------------
def one_neuron_root(a, found, z0, wall, s_max=2000.0):
    """One neuron, dz/dt = -conj(q'(z)) q(z) with q = p / prod(z - r_j) (implicit deflation).

    The gradient flow and the continuous Newton flow dz/ds = -q/q' have the same trajectories
    (-conj(q')q = |q'|^2 (-q/q')), with dt/ds = 1/|q'|^2. Phase 1 integrates the trajectory in
    the Newton time s (q decays like e^{-s} near a root, so it is not stiff however small or large
    |q'| is), with the speed capped at 0.1 max(1,|z|) (a further positive time rescaling g, so the
    path is unchanged; it keeps the solver finite near critical points of q, the saddles of the
    energy). The network's own time t is integrated alongside as dt/ds = g/|q'|^2. Phase 1 ends
    when the Newton step is below 1e-6 max(1,|z|). Phase 2 is the forward-Euler discretisation of
    the same flow in s with step 1/2, z <- z - q/(2q'), dt = 1/(2|q'|^2), run until the backward
    error |p(z)| / sum |a_k||z|^k stops decreasing (rounding level)."""
    da = np.polyder(a)
    absa = np.abs(a)
    fr = np.asarray(found, complex)
    t0 = time.perf_counter()
    nf = [0]
    last = [complex(z0)]

    def logderiv(z):
        p, dp = np.polyval(a, z), np.polyval(da, z)
        ld = dp / p - (np.sum(1.0 / (z - fr)) if fr.size else 0.0)       # q'/q
        q = p / (np.prod(z - fr) if fr.size else 1.0)
        return ld, q

    def rhs(s, y):
        nf[0] += 1
        if nf[0] % 64 == 0 and time.perf_counter() - t0 > wall:
            raise _Budget
        z = y[0] + 1j * y[1]
        last[0] = z
        ld, q = logderiv(z)
        step = -1.0 / ld                                                  # -q/q'
        g = 1.0 / (1.0 + abs(step) / (0.1 * max(1.0, abs(z))))
        return [g * step.real, g * step.imag, g / (abs(ld) ** 2 * abs(q) ** 2)]

    def event(s, y):
        z = y[0] + 1j * y[1]
        ld, _ = logderiv(z)
        return np.log10(1.0 / (abs(ld) * 1e-6 * max(1.0, abs(z))) + 1e-300)
    event.terminal, event.direction = True, -1
    try:
        with np.errstate(all="ignore"):
            sol = solve_ivp(rhs, (0, s_max), [z0.real, z0.imag, 0.0], method="RK45",
                            rtol=1e-8, atol=1e-12, events=event)
    except _Budget:
        return last[0], float("nan"), nf[0], "budget"
    y = sol.y[:, -1]
    if not len(sol.t_events[0]) or not np.all(np.isfinite(y)):
        return complex(y[0], y[1]), float(y[2]), nf[0], "no convergence"
    z, t = complex(y[0], y[1]), float(y[2])
    bwd = lambda z: abs(np.polyval(a, z)) / np.polyval(absa, abs(z))
    best, bz, bt, stall = bwd(z), z, t, 0
    with np.errstate(all="ignore"):
        for _ in range(300):
            ld, q = logderiv(z)
            nf[0] += 1
            if not np.isfinite(ld) or ld == 0:
                break
            z = z - 0.5 / ld
            t += 0.5 / (abs(ld) ** 2 * abs(q) ** 2)
            b = bwd(z)
            if b < best:
                best, bz, bt, stall = b, z, t, 0
            else:
                stall += 1
                if stall >= 8:
                    break
    return bz, bt, nf[0], "converged"


def run_one_neuron_deflation(a, starts, wall_total):
    N = len(a) - 1
    found, t_tot, nfev, fails, near_found = [], 0.0, 0, 0, 0
    t0 = time.perf_counter()
    k = 0
    while len(found) < N and time.perf_counter() - t0 < wall_total:
        z0 = starts[k % len(starts)] * (1 + 0.01 * (k // len(starts)))
        k += 1
        z, t, nf, why = one_neuron_root(a, found, z0, wall=max(1.0, wall_total / N))
        nfev += nf
        if why != "converged":
            fails += 1
            if found and np.min(np.abs(z - np.asarray(found))) < 1e-3 * max(1.0, abs(z)):
                near_found += 1   # stalled at the pole-zero dipole of an inexact found root
            if fails > 2 * N:
                break
            continue
        if found and np.min(np.abs(z - np.asarray(found))) < 1e-6 * max(1.0, abs(z)):
            fails += 1        # landed on the zero of the deflation dipole next to a found root
            continue
        t_tot += t
        found.append(z)
    return dict(roots=found, t=t_tot, nfev=nfev, restarts=fails, stalled_at_dipole=near_found,
                wall=time.perf_counter() - t0, n_found=len(found))


def run_one_neuron_multistart(a, ref, rng, R, max_starts, wall_total):
    """No deflation: fresh random start, uniform in the disc |z| < R, until every root of ref
    has been hit."""
    N = len(a) - 1
    hit = np.zeros(N, bool)
    t0 = time.perf_counter()
    k = 0
    while not hit.all() and k < max_starts and time.perf_counter() - t0 < wall_total:
        z0 = R * np.sqrt(rng.uniform()) * np.exp(2j * np.pi * rng.uniform())
        z, t, nf, why = one_neuron_root(a, [], z0, wall=5.0)
        k += 1
        if why == "converged":
            d = np.abs(z - ref) / np.maximum(1, abs(ref))
            hit[np.argmin(d)] = True
    return dict(starts=k, frac_found=float(hit.mean()), all_found=bool(hit.all()),
                wall=time.perf_counter() - t0)


# ----------------------------------------------------------------------------
# N-neuron Vieta network, O(N^2) per evaluation
# ----------------------------------------------------------------------------
def leja_order(z):
    """Leja ordering: start with the largest |z_i|, then repeatedly take the point that maximises
    the product of distances to the points already taken. Multiplying out prod (x - z_i) in this
    order keeps the intermediate coefficients small; in the order numpy.roots or a random start
    returns, the rounding error in e_k reaches 1e-9 to 1e+6 (relative) at N = 100, which is
    larger than the residual the network is trying to drive to zero."""
    z = np.asarray(z, complex)
    n = z.size
    idx = np.empty(n, int)
    idx[0] = int(np.argmax(np.abs(z)))
    free = np.ones(n, bool)
    free[idx[0]] = False
    prod = np.abs(z - z[idx[0]])
    for m in range(1, n):
        k = int(np.argmax(np.where(free, prod, -1.0)))
        idx[m], free[k] = k, False
        prod = prod * np.abs(z - z[k])
        if m % 16 == 0:                       # rescale to avoid overflow/underflow
            s = np.max(prod[free]) if free.any() else 1.0
            prod = prod / (s if s > 0 else 1.0)
    return idx


def esym(z):
    """e_1..e_N from the monic polynomial prod (x - z_i), multiplied out in Leja order (O(N^2))."""
    z = np.asarray(z, complex)
    c = np.poly(z[leja_order(z)])
    return c[1:] * (-1.0) ** np.arange(1, len(z) + 1)


def vieta_targets(a):
    N = len(a) - 1
    return np.array([(-1) ** k * a[k] / a[0] for k in range(1, N + 1)])


def vieta_jac(z, e=None):
    """J[k, i] = d e_{k+1}/d z_i = e_k(z without z_i). Recurrence E_k = e_k - z_i E_{k-1}
    (forward, for |z_i| <= 1) or E_{k-1} = (e_k - E_k)/z_i (backward, for |z_i| > 1),
    vectorised over i, so the whole Jacobian costs O(N^2)."""
    N = len(z)
    e = esym(z) if e is None else e
    J = np.empty((N, N), complex)
    small = np.abs(z) <= 1
    zs = z[small]
    E = np.ones(zs.size, complex)
    J[0, small] = 1
    for k in range(1, N):
        E = e[k - 1] - zs * E
        J[k, small] = E
    zb = z[~small]
    E = e[N - 1] / zb
    J[N - 1, ~small] = E
    for k in range(N - 1, 0, -1):
        E = (e[k - 1] - E) / zb
        J[k - 1, ~small] = E
    return J


def run_vieta(a, z0, wall, max_nfev):
    c = vieta_targets(a)

    def rhs(z):
        e = esym(z)
        return -vieta_jac(z, e).conj().T @ (e - c)

    ref = np.roots(a)
    floor = np.linalg.norm(esym(ref) - c)          # residual numpy.roots itself reaches
    stop = max(10 * floor, 1e-12 * np.linalg.norm(c))

    def event(z):
        return np.log10(np.linalg.norm(esym(z) - c) / stop + 1e-300)

    t0 = time.perf_counter()
    z, t, nf, why = flow(rhs, z0, event, wall=wall, max_nfev=max_nfev, rtol=1e-9, atol=1e-12)
    return dict(roots=z, t=t, nfev=nf, reason=why, wall=time.perf_counter() - t0,
                residual=float(np.linalg.norm(esym(z) - c) / np.linalg.norm(c)),
                residual_floor=float(floor / np.linalg.norm(c)))


# ----------------------------------------------------------------------------
# One task = one polynomial, both networks, same starts
# ----------------------------------------------------------------------------
def task(args):
    family, N, seed, quick = args
    rng = np.random.default_rng(seed)
    a, exact = make_poly(family, N, rng)
    a = a / a[0]
    ref_np = np.roots(a)
    ref = exact if exact is not None else ref_np
    kappa = root_conditions(a, ref)
    kmax = float(np.max(kappa))
    rho = float(abs(a[-1]) ** (1.0 / N))           # geometric mean of root moduli
    tol = np.maximum(1e-6, 1e3 * EPS * kappa)       # attainable accuracy per root
    starts = rho * np.sqrt(rng.uniform(size=N)) * np.exp(2j * np.pi * rng.uniform(size=N))

    out = dict(family=family, N=N, seed=seed, kappa_max=kmax,
               kappa_median=float(np.median(kappa)))
    if exact is not None:
        out["numpy_err_vs_exact"] = float(np.max(match_err(ref_np, exact)))
    # sigma_min of the Vieta Jacobian at the solution sets the slowest decay rate exp(-sigma^2 t)
    with np.errstate(all="ignore"):
        sv = np.linalg.svd(vieta_jac(ref.astype(complex)), compute_uv=False)
    out["vieta_log10_rate"] = float(2 * np.log10(sv[-1]))
    out["vieta_cond_J"] = float(sv[0] / sv[-1])
    # one neuron: slowest local rate |p'(r)|^2
    with np.errstate(all="ignore"):
        out["one_neuron_log10_rate_min"] = float(
            2 * np.min(np.log10(np.abs(np.polyval(np.polyder(a), ref)))))

    # --- one neuron + deflation
    d = run_one_neuron_deflation(a, starts, wall_total=(20 if quick else 60))
    if d["n_found"] == N:
        err = match_err(d["roots"], ref)
        ok = bool(np.all(err <= tol))
        e_np = float(np.max(match_err(d["roots"], ref_np)))
    else:
        err, ok, e_np = np.array([np.inf]), False, float("inf")
    out["one_neuron"] = dict(success=ok, n_found=d["n_found"], t=d["t"], wall=d["wall"],
                             nfev=d["nfev"], restarts=d["restarts"],
                             stalled_at_dipole=d["stalled_at_dipole"],
                             max_err=float(np.max(err)), max_err_vs_numpy=e_np)

    # --- one neuron, multi-start without deflation (only up to N = 30, it is a coupon collector)
    if N <= 30:
        out["one_neuron_multistart"] = run_one_neuron_multistart(
            a, ref, rng, 1.1 * float(np.max(np.abs(ref))), max_starts=10 * N, wall_total=(20 if quick else 60))

    # --- Vieta network
    wall_v = (30 if quick else 120)
    v = run_vieta(a, starts.copy(), wall=wall_v, max_nfev=(100_000 if quick else 300_000))
    err = match_err(v["roots"], ref)
    ok = bool(np.all(err <= tol))
    out["vieta"] = dict(success=ok, reason=v["reason"], t=v["t"], wall=v["wall"], nfev=v["nfev"],
                        max_err=float(np.max(err)),
                        frac_roots_ok=float(np.mean(err <= tol)),
                        max_err_vs_numpy=float(np.max(match_err(v["roots"], ref_np))),
                        residual=v["residual"], residual_floor=v["residual_floor"])
    return out


def plan(quick):
    tasks, seed = [], 1000
    for fam in FAMILIES:
        for N in DEGREES:
            if fam == "Wilkinson" and N > WILK_MAX:
                continue
            if fam in ("Wilkinson", "roots of unity"):
                n = 2                                   # same polynomial, different starts
            elif quick:
                n = 2
            else:
                n = 6 if N <= 20 else (4 if N <= 50 else 3)
            for _ in range(n):
                tasks.append((fam, N, seed, quick))
                seed += 1
    return tasks


# ----------------------------------------------------------------------------
# Summary + figures
# ----------------------------------------------------------------------------
def summarise(rows):
    table = []
    for fam in FAMILIES:
        for N in DEGREES:
            rs = [r for r in rows if r["family"] == fam and r["N"] == N]
            if not rs:
                continue
            g = lambda m, k: [r[m][k] for r in rs]
            med = lambda x: float(np.median(x))
            row = dict(family=fam, N=N, polys=len(rs),
                       kappa_max=med([r["kappa_max"] for r in rs]),
                       cond_J=med([r["vieta_cond_J"] for r in rs]),
                       one_success=int(sum(g("one_neuron", "success"))),
                       one_t=med(g("one_neuron", "t")), one_wall=med(g("one_neuron", "wall")),
                       one_err=med(g("one_neuron", "max_err")),
                       vieta_success=int(sum(g("vieta", "success"))),
                       vieta_frac=med(g("vieta", "frac_roots_ok")),
                       vieta_t=med(g("vieta", "t")), vieta_wall=med(g("vieta", "wall")),
                       vieta_err=med(g("vieta", "max_err")),
                       vieta_budget=int(sum(r["vieta"]["reason"] != "converged" for r in rs)),
                       vieta_resid_floor=med(g("vieta", "residual_floor")))
            if "numpy_err_vs_exact" in rs[0]:
                row["numpy_err"] = med([r["numpy_err_vs_exact"] for r in rs])
            if "one_neuron_multistart" in rs[0]:
                ms = [r["one_neuron_multistart"] for r in rs]
                row["multi_all_found"] = int(sum(m["all_found"] for m in ms))
                row["multi_starts"] = med([m["starts"] for m in ms])
                row["multi_frac"] = med([m["frac_found"] for m in ms])
            table.append(row)
    return table


def figures(rows, table, out, long_runs=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = dict(zip(FAMILIES, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]))

    fig, ax = plt.subplots(2, 2, figsize=(11, 8.2))
    for fam in FAMILIES:
        T = [r for r in table if r["family"] == fam]
        Ns = [r["N"] for r in T]
        ax[0, 0].plot(Ns, [r["one_success"] / r["polys"] for r in T], "o-", c=col[fam], label=fam)
        ax[0, 0].plot(Ns, [r["vieta_success"] / r["polys"] for r in T], "s--", c=col[fam], mfc="w")
        ax[0, 1].semilogy(Ns, [r["one_wall"] for r in T], "o-", c=col[fam])
        ax[0, 1].semilogy(Ns, [r["vieta_wall"] for r in T], "s--", c=col[fam], mfc="w")
        ax[1, 0].semilogy(Ns, [max(r["one_err"], 1e-17) for r in T], "o-", c=col[fam])
        ax[1, 0].semilogy(Ns, [min(max(r["vieta_err"], 1e-17), 1e3) for r in T], "s--",
                          c=col[fam], mfc="w")
    ax[0, 0].text(0.98, 0.3, "Vieta at N = 75, 100 (random families):\n120 s compute budget hit;\n"
                  "longer runs converge (stars, right)", transform=ax[0, 0].transAxes,
                  ha="right", va="center", fontsize=7.5, color="0.3",
                  bbox=dict(fc="white", ec="0.8", alpha=0.9))
    for lr in long_runs:
        mk = "*" if lr["max_err"] < 1e-6 else "x"
        ax[0, 1].semilogy(lr["N"], lr["wall"], mk, c="k", ms=11)
    if long_runs:
        ax[0, 1].plot([], [], "k*", ms=11, label="Vieta, long run (converged)")
        ax[0, 1].legend(fontsize=8, loc="lower right")
    ax[0, 0].set(title="Success rate (all N roots to attainable accuracy)", xlabel="degree N",
                 ylabel="fraction of polynomials", ylim=(-0.05, 1.05))
    ax[0, 0].plot([], [], "ko-", label="one neuron + deflation")
    ax[0, 0].plot([], [], "ks--", mfc="w", label="N-neuron Vieta")
    ax[0, 0].legend(fontsize=7.5, loc="center left")
    ax[0, 1].set(title="Wall clock per polynomial (median, s)", xlabel="degree N",
                 ylabel="seconds")
    ax[1, 0].set(title="Max relative root error (median)", xlabel="degree N",
                 ylabel="error vs exact / numpy.roots")
    # integration time vs predicted 1/sigma^2
    for r in rows:
        v = r["vieta"]
        if v["reason"] == "converged" and v["t"] > 0:
            ax[1, 1].plot(-r["vieta_log10_rate"], np.log10(v["t"]), "s", c=col[r["family"]],
                          mfc="w", ms=5)
        o = r["one_neuron"]
        if o["success"] and o["t"] > 0:
            ax[1, 1].plot(-r["one_neuron_log10_rate_min"], np.log10(o["t"]), "o",
                          c=col[r["family"]], ms=4)
    lim = np.array([-20, 45])
    ax[1, 1].plot(lim, lim + np.log10(30), "k:", lw=0.8, label="t = 30 / rate")
    ax[1, 1].set_xlim(-20, 45)
    ax[1, 1].set_ylim(-5, 45)
    ax[1, 1].set(title="Integration time vs slowest local rate",
                 xlabel=r"$\log_{10}$(1/rate)   (Vieta: rate $=\sigma_{min}(J)^2$, "
                        r"one neuron: $\min_i|p'(r_i)|^2$)",
                 ylabel=r"$\log_{10}$ integration time t")
    ax[1, 1].legend(fontsize=8)
    for a_ in ax.flat:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig7_scaling.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for fam in FAMILIES:
        T = [r for r in table if r["family"] == fam]
        Ns = [r["N"] for r in T]
        ax[0].semilogy(Ns, [r["cond_J"] for r in T], "o-", c=col[fam], label=fam)
        ax[1].semilogy(Ns, [r["kappa_max"] for r in T], "o-", c=col[fam], label=fam)
    ax[0].set(title=r"Vieta network: cond$(J)$ at the solution", xlabel="degree N")
    ax[1].set(title=r"Root conditioning $\max_i \kappa(r_i)$", xlabel="degree N")
    ax[0].legend(fontsize=8)
    for a_ in ax:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig8_scaling_conditioning.png", dpi=150)
    plt.close(fig)


def long_vieta(N, seed, wall):
    """One Vieta run on a random complex polynomial with a long compute budget."""
    rng = np.random.default_rng(seed)
    a, _ = make_poly("random complex", N, rng)
    a = a / a[0]
    rho = abs(a[-1]) ** (1 / N)
    starts = rho * np.sqrt(rng.uniform(size=N)) * np.exp(2j * np.pi * rng.uniform(size=N))
    v = run_vieta(a, starts, wall=wall, max_nfev=5_000_000)
    err = match_err(v["roots"], np.roots(a))
    return dict(family="random complex", N=N, seed=seed, reason=v["reason"], t=float(v["t"]),
                wall=v["wall"], nfev=v["nfev"], residual=v["residual"],
                max_err=float(err.max()), frac_roots_ok=float(np.mean(err < 1e-6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--long", nargs=3, metavar=("N", "SEED", "WALL"), type=float,
                    help="one Vieta run with a long budget; appends to scaling_long.json")
    ap.add_argument("--replot", action="store_true", help="redraw figures from scaling.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lpath = out / "scaling_long.json"
    long_runs = json.loads(lpath.read_text()) if lpath.exists() else []
    if args.long:
        r = long_vieta(int(args.long[0]), int(args.long[1]), args.long[2])
        print(json.dumps(r))
        long_runs = [x for x in long_runs if (x["N"], x["seed"]) != (r["N"], r["seed"])] + [r]
        lpath.write_text(json.dumps(long_runs, indent=1))
        return
    if args.replot:
        res = json.loads((out / "scaling.json").read_text())
        figures(res["runs"], res["summary"], out, long_runs)
        return
    tasks = plan(args.quick)
    t0 = time.time()
    rows = []
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(task, tasks):
            rows.append(r)
            print(f"[{time.time() - t0:7.1f}s] {r['family']:15s} N={r['N']:3d} "
                  f"one={r['one_neuron']['success']!s:5} ({r['one_neuron']['wall']:.1f}s) "
                  f"vieta={r['vieta']['success']!s:5} ({r['vieta']['reason']}, "
                  f"{r['vieta']['wall']:.1f}s, err {r['vieta']['max_err']:.1e})", flush=True)
    rows.sort(key=lambda r: (FAMILIES.index(r["family"]), r["N"], r["seed"]))
    table = summarise(rows)
    figures(rows, table, out, long_runs)
    res = dict(summary=table, runs=rows,
               meta=dict(quick=args.quick, numpy=np.__version__, runtime_s=time.time() - t0))
    (out / "scaling.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(table, indent=1, default=float))


if __name__ == "__main__":
    main()
