#!/usr/bin/env python3
"""
Sensitivity to initial conditions: how the outcome (which root each neuron ends at) depends on the
start, for the continuous networks and for their discrete counterparts.

For each system we take M random base starts x and, for each epsilon, a perturbed start x + eps*u
(u a random unit vector). A base start is "eps-uncertain" if the two starts end at different outcomes.
The uncertain fraction f(eps) scales like eps^alpha; alpha = 1 means smooth basin boundaries,
alpha < 1 means fractal boundaries (uncertainty exponent, Grebogi et al. 1983).

  one neuron      continuous flow (computed along its orbits, the Newton flow) vs discrete Newton
  Vieta network   continuous gradient flow vs discrete Durand-Kerner (h = 1); outcome = assignment
                  of neurons to roots
  general system  n = 2, degree 3: continuous gradient flow vs discrete Newton

Run:  python3 cvhn_sensitivity.py [--out output] [--workers 4]   (about 25 min on 4 cores)
Writes output/sensitivity.json and output/fig15_sensitivity.png.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import cvhn_scaling as S
import cvhn_general as G

EPS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]
MS = {"one": 8000, "vieta": 2000, "gen": 3000}   # base starts per system
MIN_COUNT = 5                                       # fit alpha only where >= 5 starts changed outcome
SEED = 2027

# ---------------------------------------------------------------- systems
rng0 = np.random.default_rng(SEED)
P1 = np.poly(rng0.normal(size=6) + 1j * rng0.normal(size=6))          # one neuron, degree 6
R1 = np.roots(P1)
PV = np.poly(rng0.normal(size=4) + 1j * rng0.normal(size=4))          # Vieta, N = 4
RV = np.roots(PV)
CV = np.array([(-1) ** k * PV[k] for k in range(1, 5)])
PG = G.PolySys(2, 3, np.random.default_rng(SEED + 1))                # general system
CG = np.random.default_rng(SEED + 2).normal(size=2) + 1j * np.random.default_rng(SEED + 3).normal(size=2)


def label_nearest(z, roots, tol=1e-4):
    d = np.abs(roots - z)
    k = int(np.argmin(d))
    return k if d[k] < tol else -1


# one neuron ---------------------------------------------------------------
def one_flow(z0):
    dp = np.polyder(P1)

    def rhs(s, x):                       # orbits of -conj(p')p are those of the Newton flow -p/p'
        z = x[0] + 1j * x[1]
        v = -np.polyval(P1, z) / np.polyval(dp, z)
        v = v / max(1.0, abs(v))         # speed cap near critical points (same orbits)
        return [v.real, v.imag]
    sol = solve_ivp(rhs, (0, 60), [z0.real, z0.imag], rtol=1e-9, atol=1e-12)
    z = sol.y[0, -1] + 1j * sol.y[1, -1]
    return label_nearest(z, R1)


def one_newton(z0):
    dp = np.polyder(P1)
    z = z0
    for _ in range(500):
        with np.errstate(all="ignore"):
            z = z - np.polyval(P1, z) / np.polyval(dp, z)
        if not np.isfinite(z):
            return -2
    return label_nearest(z, R1)


# Vieta --------------------------------------------------------------------
def vieta_assign(z):
    lab = tuple(label_nearest(zi, RV, 1e-3) for zi in z)
    return lab if -1 not in lab else None


def vieta_flow(z0):
    def rhs(t, x):
        z = x[:4] + 1j * x[4:]
        e = S.esym(z)
        v = -S.vieta_jac(z, e).conj().T @ (e - CV)
        return np.concatenate([v.real, v.imag])
    sol = solve_ivp(rhs, (0, 400), np.concatenate([z0.real, z0.imag]), method="LSODA", rtol=1e-8, atol=1e-11)
    z = sol.y[:4, -1] + 1j * sol.y[4:, -1]
    return vieta_assign(z)


def vieta_dk(z0):
    z = z0.copy()
    for _ in range(2000):
        D = z[:, None] - z[None, :]
        np.fill_diagonal(D, 1)
        with np.errstate(all="ignore"):
            z = z - np.polyval(PV, z) / D.prod(1)
        if not np.all(np.isfinite(z)):
            return None
    return vieta_assign(z)


# general system ----------------------------------------------------------
SOLS = []


def gen_flow(z0):
    def rhs(t, x):
        z = x[:2] + 1j * x[2:]
        v = -G.grad_c(PG, z, CG)
        return np.concatenate([v.real, v.imag])
    sol = solve_ivp(rhs, (0, 400), np.concatenate([z0.real, z0.imag]), method="LSODA", rtol=1e-9, atol=1e-12)
    z = sol.y[:2, -1] + 1j * sol.y[2:, -1]
    return z


def gen_newton(z0):
    z = z0.copy()
    for _ in range(300):
        with np.errstate(all="ignore"):
            try:
                z = z - np.linalg.solve(PG.J(z), PG.F(z) - CG)
            except np.linalg.LinAlgError:
                return None
        if not np.all(np.isfinite(z)) or np.linalg.norm(z) > 1e8:
            return None
    return z


def gen_label(z, sols):
    if z is None or np.linalg.norm(PG.F(z) - CG) > 1e-6:
        return -1
    d = [np.linalg.norm(z - s) for s in sols]
    k = int(np.argmin(d))
    return k if d[k] < 1e-4 else -1


# ---------------------------------------------------------------- driver
def pair_task(args):
    kind, x, u = args
    out = {}
    if kind == "one_flow":
        f = one_flow
    elif kind == "one_newton":
        f = one_newton
    elif kind == "vieta_flow":
        f = vieta_flow
    elif kind == "vieta_dk":
        f = vieta_dk
    elif kind == "gen_flow":
        f = gen_flow
    else:
        f = gen_newton
    base = f(x)
    out["base"] = base if not isinstance(base, np.ndarray) else base.tolist()
    out["pert"] = {}
    for e in EPS:
        r = f(x + e * u)
        out["pert"][str(e)] = r if not isinstance(r, np.ndarray) else r.tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    rng = np.random.default_rng(SEED + 10)
    res = {}
    t0 = time.time()
    dims = {"one": 1, "vieta": 4, "gen": 2}
    scale = {"one": 1.5, "vieta": 1.5, "gen": 1.5}
    for sysname in ("one", "vieta", "gen"):
        n = dims[sysname]
        M = MS[sysname]
        xs = scale[sysname] * (rng.normal(size=(M, n)) + 1j * rng.normal(size=(M, n)))
        us = rng.normal(size=(M, n)) + 1j * rng.normal(size=(M, n))
        us /= np.linalg.norm(us, axis=1, keepdims=True)
        for method in (("flow", "newton") if sysname != "vieta" else ("flow", "dk")):
            kind = f"{sysname}_{method}"
            tasks = [(kind, (xs[i, 0] if n == 1 else xs[i]), (us[i, 0] if n == 1 else us[i])) for i in range(M)]
            with Pool(args.workers) as pool:
                runs = pool.map(pair_task, tasks)
            if sysname == "gen":
                # solutions = distinct converged endpoints of all runs
                sols = []
                for r in runs:
                    for z in [r["base"]] + list(r["pert"].values()):
                        if z is None:
                            continue
                        z = np.array(z, complex)
                        if np.linalg.norm(PG.F(z) - CG) < 1e-6 and not any(np.linalg.norm(z - s) < 1e-4 for s in sols):
                            sols.append(z)
                if method == "flow":
                    gen_sols = sols
                lab = lambda z: gen_label(None if z is None else np.array(z, complex), gen_sols)
                runs = [dict(base=lab(r["base"]), pert={k: lab(v) for k, v in r["pert"].items()}) for r in runs]
            frac = {}
            for e in EPS:
                frac[str(e)] = float(np.mean([r["base"] != r["pert"][str(e)] for r in runs]))
            fail = float(np.mean([r["base"] in (None, -1, -2) for r in runs]))
            cnt = {str(e): int(round(frac[str(e)] * M)) for e in EPS}
            use = [e for e in EPS if cnt[str(e)] >= MIN_COUNT]
            alpha = float(np.polyfit(np.log10(use), np.log10([frac[str(e)] for e in use]), 1)[0]) if len(use) >= 2 else float("nan")
            res[kind] = dict(M=M, frac=frac, counts=cnt, eps_used_in_fit=use, alpha=alpha, no_root_fraction=fail,
                             n_outcomes=len(set(str(r["base"]) for r in runs)))
            print(f"[{time.time() - t0:6.1f}s] {kind}: alpha = {alpha:.2f}, f(eps) = "
                  + ", ".join(f"{frac[str(e)]:.3f}" for e in EPS) + f", no root: {fail:.3f}", flush=True)
    (out / "sensitivity.json").write_text(json.dumps(dict(eps=EPS, M=MS, min_count=MIN_COUNT, results=res), indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    titles = {"one": "one neuron (degree 6)", "vieta": "Vieta network (N = 4)", "gen": "2 x 2 system, degree 3"}
    for k, sysname in enumerate(("one", "vieta", "gen")):
        for kind, mk, name in ((f"{sysname}_flow", "o-", "continuous flow"),
                               (f"{sysname}_newton", "s--", "discrete Newton"),
                               (f"{sysname}_dk", "s--", "discrete Durand-Kerner")):
            if kind not in res:
                continue
            ee = [e for e in EPS if res[kind]["counts"][str(e)] > 0]
            fr = [res[kind]["frac"][str(e)] for e in ee]
            ax[k].loglog(ee, fr, mk, label=f"{name}, alpha = {res[kind]['alpha']:.2f}")
        ax[k].loglog(EPS, np.array(EPS) * 2, "k:", lw=1, label="slope 1")
        ax[k].set_title(titles[sysname])
        ax[k].set_xlabel("perturbation of the start, eps")
        ax[k].legend(fontsize=7)
    ax[0].set_ylabel("fraction of starts whose outcome changes")
    fig.tight_layout()
    fig.savefig(out / "fig15_sensitivity.png", dpi=130)


if __name__ == "__main__":
    main()
