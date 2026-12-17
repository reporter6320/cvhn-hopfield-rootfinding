#!/usr/bin/env python3
"""
Remaining analyses for the CVHN root finder.

  step     discrete-time networks: largest stable step against N
           (gradient Vieta z <- z - h J^H f, one neuron z <- z - h conj(p')p, Weierstrass z <- z - h W)
  noise    analog noise: Euler-Maruyama runs of the Weierstrass and gradient networks near the roots,
           and the predicted noise floor for all 138 scaling polynomials
  quant    coefficient (weight) quantisation: root error against bits, for all 138 polynomials
  compare  numpy.roots, Durand-Kerner and Aberth-Ehrlich on the 138 polynomials, against
           high-precision reference roots (mpmath), next to the network results
  ghost2   degenerate ghosts with a cluster of 4 or 5, or two triple clusters, and their basins
  ghost    degenerate ghosts: explicit construction of a "monkey saddle" ghost of the Vieta energy
           (all beta_2 = 0) and a test of its basin

Run:  python3 cvhn_extras.py all [--out DIR] [--workers 4]      (about 30 min on 4 cores)
      python3 cvhn_extras.py step|noise|quant|compare|ghost|ghost2|figs   (figs only redraws from the JSON)
Needs numpy, scipy, matplotlib, mpmath. Writes extras_<name>.json and fig11..fig14 into DIR.
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import cvhn_scaling as S

EPS = S.EPS


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def poly_and_ref(family, N, seed):
    """Same polynomial as cvhn_scaling.task(family, N, seed); reference roots in high precision."""
    rng = np.random.default_rng(seed)
    a, exact = S.make_poly(family, N, rng)
    a = a / a[0]
    rho = float(abs(a[-1]) ** (1.0 / N))
    disc = rho * np.sqrt(rng.uniform(size=N)) * np.exp(2j * np.pi * rng.uniform(size=N))
    return a, exact, rho, disc


def mp_reference(a, guess, dps=60, steps=60):
    """Polish each root with Newton's method in mpmath (dps digits). Returns complex128 roots."""
    import mpmath as mp
    mp.mp.dps = dps
    coef = [mp.mpc(complex(c).real, complex(c).imag) for c in a]
    out = []
    for g in guess:
        x = mp.mpc(g.real, g.imag)
        for _ in range(steps):
            p, dp = mp.mpc(0), mp.mpc(0)
            for c in coef:
                dp = dp * x + p
                p = p * x + c
            if dp == 0:
                break
            dx = p / dp
            x -= dx
            if abs(dx) < mp.mpf(10) ** (-dps + 10) * max(1, abs(x)):
                break
        out.append(complex(x))
    return np.array(out)


def circle(rho, N):
    return rho * np.exp(1j * (2 * np.pi * np.arange(N) / N + np.pi / (2 * N)))


def weierstrass(a, z):
    D = z[:, None] - z[None, :]
    np.fill_diagonal(D, 1.0)
    return np.polyval(a, z) / D.prod(axis=1)


def durand_kerner(a, z0, h=1.0, maxit=3000, tol=1e-15):
    z = z0.copy()
    for k in range(maxit):
        with np.errstate(all="ignore"):
            d = h * weierstrass(a, z)
        if not np.all(np.isfinite(d)):
            return z, k, False
        z = z - d
        if np.max(np.abs(d) / np.maximum(1, np.abs(z))) < tol:
            return z, k + 1, True
    return z, maxit, False


def aberth(a, z0, maxit=3000, tol=1e-15):
    da = np.polyder(a)
    z = z0.copy()
    for k in range(maxit):
        with np.errstate(all="ignore"):
            w = np.polyval(a, z) / np.polyval(da, z)
            D = z[:, None] - z[None, :]
            np.fill_diagonal(D, np.inf)
            s = (1.0 / D).sum(axis=1)
            d = w / (1 - w * s)
        if not np.all(np.isfinite(d)):
            return z, k, False
        z = z - d
        if np.max(np.abs(d) / np.maximum(1, np.abs(z))) < tol:
            return z, k + 1, True
    return z, maxit, False


def tasks_138():
    return [(f, n, s) for (f, n, s, _) in S.plan(False)]


# ----------------------------------------------------------------------------
# 6. comparison with standard solvers
# ----------------------------------------------------------------------------
def compare_task(args):
    family, N, seed = args
    a, exact, rho, _ = poly_and_ref(family, N, seed)
    t0 = time.perf_counter()
    rn = np.roots(a)
    t_np = time.perf_counter() - t0
    ref = exact if exact is not None else mp_reference(a, rn)
    kappa = S.root_conditions(a, ref)
    tol = np.maximum(1e-6, 1e3 * EPS * kappa)
    out = dict(family=family, N=N, seed=seed, kappa_max=float(kappa.max()))

    def rec(name, z, dt, ok=True, its=None):
        err = S.match_err(z, ref)
        # judged by accuracy only: on Wilkinson the iteration stalls at rounding level
        out[name] = dict(err=float(err.max()), solved=bool(np.all(err <= tol)), wall=dt,
                         its=its)

    rec("numpy", rn, t_np)
    for name, fn in (("durand_kerner", durand_kerner), ("aberth", aberth)):
        t0 = time.perf_counter()
        z, its, ok = fn(a, circle(rho, N))
        rec(name, z, time.perf_counter() - t0, ok, its)
    return out


def run_compare(out, workers):
    with Pool(workers) as pool:
        rows = list(pool.imap_unordered(compare_task, tasks_138()))
    rows.sort(key=lambda r: (S.FAMILIES.index(r["family"]), r["N"], r["seed"]))
    pre = {(r["family"], r["N"], r["seed"]): r for r in
           json.loads((out / "precond.json").read_text())["runs"]}
    for r in rows:
        p = pre[(r["family"], r["N"], r["seed"])]
        r["W_network"] = dict(err=p["W_circle"]["max_err"], solved=p["W_circle"]["success"],
                              wall=p["W_circle"]["wall"])
        r["one_neuron"] = dict(err=p["one_disc"]["max_err"], solved=p["one_disc"]["success"],
                               wall=p["one_disc"]["wall"])
        r["grad_network"] = dict(err=p["grad_disc"]["max_err"], solved=p["grad_disc"]["success"],
                                 wall=p["grad_disc"]["wall"])
    meths = ["numpy", "aberth", "durand_kerner", "W_network", "one_neuron", "grad_network"]
    table = []
    for fam in S.FAMILIES:
        for N in S.DEGREES:
            rs = [r for r in rows if r["family"] == fam and r["N"] == N]
            if not rs:
                continue
            row = dict(family=fam, N=N, polys=len(rs))
            for m in meths:
                row[m + "_solved"] = int(sum(r[m]["solved"] for r in rs))
                row[m + "_err"] = float(np.median([r[m]["err"] for r in rs]))
                row[m + "_wall"] = float(np.median([r[m]["wall"] for r in rs]))
            table.append(row)
    (out / "extras_compare.json").write_text(json.dumps(dict(summary=table, runs=rows), indent=1,
                                                         default=float))
    return table


# ----------------------------------------------------------------------------
# 4. step size of the discrete networks
# ----------------------------------------------------------------------------
STEP_FAMS = ["random complex", "random real", "roots of unity"]
STEP_NS = [5, 10, 20, 30, 50, 100]


def step_task(args):
    family, N, seed = args
    rng = np.random.default_rng(seed)
    a, exact = S.make_poly(family, N, rng)
    a = a / a[0]
    ref = exact if exact is not None else mp_reference(a, np.roots(a))
    rho = float(abs(a[-1]) ** (1.0 / N))
    J = S.vieta_jac(ref.astype(complex))
    sv = np.linalg.svd(J, compute_uv=False)
    dp = np.abs(np.polyval(np.polyder(a), ref))
    out = dict(family=family, N=N, seed=seed, sigma_max=float(sv[0]), sigma_min=float(sv[-1]),
               h_grad=float(2 / sv[0] ** 2),
               grad_iters_pred=float(np.log(1e12) * (sv[0] / sv[-1]) ** 2),
               h_one_all_roots=float(2 / dp.max() ** 2), h_one_easiest=float(2 / dp.min() ** 2))
    # Weierstrass discrete: theory says locally stable for 0 < h < 2 at every N
    wres = {}
    for h in (0.5, 1.0, 1.5, 1.9, 2.1):
        z, its, ok = durand_kerner(a, circle(rho, N), h=h, maxit=5000, tol=1e-14)
        err = S.match_err(z, ref).max()
        wres[str(h)] = dict(converged=bool(ok and err < 1e-8), its=its, err=float(err))
    out["weierstrass"] = wres
    # gradient discrete, only for small N (it needs ~ cond^2 iterations)
    if N <= 10:
        c = S.vieta_targets(a)
        gres = {}
        for alpha in (0.5, 0.9, 1.1, 1.5):
            h = alpha * out["h_grad"]
            z = ref + 1e-3 * (rng.normal(size=N) + 1j * rng.normal(size=N))   # local test
            e0 = np.linalg.norm(z - ref)
            for _ in range(3000):
                e = S.esym(z)
                z = z - h * S.vieta_jac(z, e).conj().T @ (e - c)
                if not np.all(np.isfinite(z)) or np.linalg.norm(z - ref) > 1:
                    break
            d = np.linalg.norm(z - ref) if np.all(np.isfinite(z)) else np.inf
            gres[str(alpha)] = dict(contracted=bool(d < e0), final_dist=float(d))
        out["grad_local"] = gres
    return out


def run_step(out, workers):
    tasks, seed = [], 5000
    for fam in STEP_FAMS:
        for N in STEP_NS:
            for _ in range(1 if fam == "roots of unity" else 3):
                tasks.append((fam, N, seed))
                seed += 1
    with Pool(workers) as pool:
        rows = list(pool.imap_unordered(step_task, tasks))
    rows.sort(key=lambda r: (STEP_FAMS.index(r["family"]), r["N"], r["seed"]))
    (out / "extras_step.json").write_text(json.dumps(rows, indent=1, default=float))
    return rows


# ----------------------------------------------------------------------------
# 5. noise and quantisation
# ----------------------------------------------------------------------------
def noise_floor_pred(a, ref):
    """Stationary rms root error per unit noise sigma (OU linearisation at the roots).
    W network: linearisation -I, so E||w||^2 = sigma^2 N / 2.
    grad network: linearisation -J^H J, so E||w||^2 = sigma^2 tr((J^H J)^{-1}) / 2."""
    N = len(ref)
    J = S.vieta_jac(ref.astype(complex))
    sv = np.linalg.svd(J, compute_uv=False)
    return float(np.sqrt(N / 2)), float(np.sqrt(np.sum(1 / sv ** 2) / 2))


def em_run(rhs, z0, ref, sigma, dt, T, burn, rng):
    z = z0.copy()
    n = int(T / dt)
    nb = int(burn / dt)
    acc, cnt = 0.0, 0
    sq = sigma * np.sqrt(dt / 2)
    for k in range(n):
        z = z + dt * rhs(z) + sq * (rng.normal(size=z.size) + 1j * rng.normal(size=z.size))
        if not np.all(np.isfinite(z)):
            return np.inf
        if k >= nb:
            acc += np.sum(np.abs(z - ref) ** 2)
            cnt += 1
    return float(np.sqrt(acc / cnt))


def noise_sim(args):
    family, N, seed, kind, sigma = args
    a, exact, rho, _ = poly_and_ref(family, N, seed)
    ref = exact if exact is not None else mp_reference(a, np.roots(a))
    rng = np.random.default_rng(seed + 7)
    c = S.vieta_targets(a)
    predW, predG = noise_floor_pred(a, ref)
    z0 = ref + sigma * (rng.normal(size=N) + 1j * rng.normal(size=N))
    if kind == "W":
        rms = em_run(lambda z: -weierstrass(a, z), z0, ref, sigma, 0.01, 60, 10, rng)
        pred = predW * sigma
    else:
        J = S.vieta_jac(ref.astype(complex))
        sv = np.linalg.svd(J, compute_uv=False)
        dt = 0.5 / sv[0] ** 2
        T = min(10 / sv[-1] ** 2, 2e5 * dt)

        def rhs(z):
            e = S.esym(z)
            return -S.vieta_jac(z, e).conj().T @ (e - c)
        rms = em_run(rhs, z0, ref, sigma, dt, T, T / 5, rng)
        pred = predG * sigma
    return dict(family=family, N=N, seed=seed, kind=kind, sigma=sigma, rms=rms, pred=pred)


def run_noise(out, workers):
    # predicted floors for all 138 polynomials
    pred = []
    for (f, n, s) in tasks_138():
        a, exact, rho, _ = poly_and_ref(f, n, s)
        ref = exact if exact is not None else np.roots(a)
        pw, pg = noise_floor_pred(a, ref)
        pred.append(dict(family=f, N=n, seed=s, W=pw, grad=pg))
    sims = []
    for (f, n, s) in [("random complex", 10, 1006), ("random complex", 30, 1024),
                      ("random complex", 100, 1036), ("cluster", 10, 1094),
                      ("roots of unity", 30, 1130), ("random real", 50, 1062)]:
        for sigma in (1e-3, 1e-5):
            sims.append((f, n, s, "W", sigma))
    for (f, n, s) in [("random complex", 5, 1000), ("random complex", 10, 1006),
                      ("random real", 10, 1044)]:
        sims.append((f, n, s, "grad", 1e-5))
    with Pool(workers) as pool:
        res = list(pool.imap_unordered(noise_sim, sims))
    (out / "extras_noise.json").write_text(json.dumps(dict(pred=pred, sims=res), indent=1,
                                                       default=float))
    return pred, res


def quantise(x, bits):
    """Round real and imaginary parts to `bits` significant bits."""
    def q(v):
        m, e = np.frexp(v)
        return np.ldexp(np.round(m * 2.0 ** bits) / 2.0 ** bits, e)
    return q(x.real) + 1j * q(x.imag)


def run_quant(out):
    rows = []
    for (f, n, s) in tasks_138():
        a, exact, rho, _ = poly_and_ref(f, n, s)
        ref = exact if exact is not None else mp_reference(a, np.roots(a))
        kappa = S.root_conditions(a, ref).max()
        row = dict(family=f, N=n, seed=s, kappa_max=float(kappa))
        # Aberth from circle starts (numpy.roots itself fails on the big clusters, see compare)
        for b in (8, 12, 16, 24, 32, 53):
            aq = a.copy()
            if b < 53:
                aq[1:] = quantise(a[1:], b)
            rq, _, _ = aberth(aq, circle(rho, n))
            row[f"err_{b}"] = float(S.match_err(rq, ref).max())
        rows.append(row)
    (out / "extras_quant.json").write_text(json.dumps(rows, indent=1, default=float))
    return rows


# ----------------------------------------------------------------------------
# open case: a degenerate (monkey-saddle) ghost
# ----------------------------------------------------------------------------
def signed(coefs, N):
    """Coefficient vector (highest first, monic part dropped) -> d e_k direction, k = 1..N."""
    v = np.zeros(N, complex)
    L = len(coefs)
    for k in range(1, N + 1):
        idx = k - (N + 1 - L)
        if 0 <= idx < L:
            v[k - 1] = (-1) ** k * coefs[idx]
    return v


def build_degenerate_ghost(N, scale, rng):
    """Ghost with a triple cluster z1 = z2 = z3 = u and beta_2 = 0, beta_3 != 0.
    Q(x) = (x-u)^3 + q2 (x-u) + q3 (in-cluster deformation), R = prod_{j>3}(x - z_j).
    Choose f* orthogonal (Hermitian) to the stratum Jacobian columns and to dG/dq2;
    then c = e(z*) - f* has z* as an equilibrium of the Vieta network."""
    u = 0.3 + 0.4j
    rest = rng.normal(size=N - 3) + 1j * rng.normal(size=N - 3)
    z = np.concatenate([[u, u, u], rest])
    J = S.vieta_jac(z)
    cols = [J[:, 0]] + [J[:, j] for j in range(3, N)]
    R = np.poly(rest)
    d2 = signed(np.convolve([1, -u], R), N)       # dG/dq2: coefficients of (x-u) R
    d3 = signed(R, N)                             # dG/dq3: coefficients of R
    A = np.array(cols + [d2]).conj()              # rows: <col, f> = 0
    _, _, Vh = np.linalg.svd(A)
    f = Vh[-1].conj()                             # null vector
    f = scale * f / np.linalg.norm(f)
    c = S.esym(z) - f
    return z, c, f, d2, d3


def ghost_basin_task(args):
    z_star, c, radius, seed = args
    rng = np.random.default_rng(seed)
    N = len(z_star)
    z0 = z_star + radius * (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2)

    def rhs(z):
        e = S.esym(z)
        return -S.vieta_jac(z, e).conj().T @ (e - c)

    def ev(z):
        return np.log10(np.linalg.norm(S.esym(z) - c) / (1e-10 * np.linalg.norm(c)) + 1e-300)
    z, t, nf, why = S.flow(rhs, z0, ev, max_nfev=200_000, wall=30, rtol=1e-10, atol=1e-13)
    E = 0.5 * np.linalg.norm(S.esym(z) - c) ** 2
    return dict(E=float(E), reason=why, t=float(t),
                dist_to_ghost=float(np.min([np.linalg.norm(z[list(p)] - z_star)
                                            for p in [range(N)]])))


def run_ghost(out, workers):
    import cvhn_ghosts as G
    rng = np.random.default_rng(11)
    res = []
    for N in (5, 6, 8):
        z, c, f, d2, d3 = build_degenerate_ghost(N, 0.05, rng)
        g = np.linalg.norm(G.grad(z, c))
        H = G.hessian(z, c, h=1e-5)
        lam = np.linalg.eigvalsh(H)
        Estar = 0.5 * np.linalg.norm(f) ** 2
        info = dict(N=N, grad=float(g), E_star=float(Estar), beta2=float(abs(np.vdot(d2, f))),
                    beta3=float(abs(np.vdot(d3, f))), hessian_eigs=[float(x) for x in lam],
                    n_negative=int(np.sum(lam < -1e-6 * lam[-1])),
                    n_zero=int(np.sum(np.abs(lam) <= 1e-6 * lam[-1])))
        # basin test: random starts in balls around the ghost
        tasks = [(z, c, r, 100 * N + k) for r in (1e-2, 1e-1, 1.0) for k in range(150)]
        with Pool(workers) as pool:
            runs = list(pool.imap_unordered(ghost_basin_task, tasks))
        info["basin"] = {}
        for k, r in enumerate((1e-2, 1e-1, 1.0)):
            rr = runs[150 * k:150 * (k + 1)]
            info["basin"][str(r)] = dict(starts=len(rr),
                                         to_roots=int(sum(x["E"] < 1e-12 for x in rr)),
                                         to_ghost=int(sum(abs(x["E"] - Estar) < 1e-6 * Estar
                                                          for x in rr)),
                                         budget=int(sum(x["reason"] != "converged" for x in rr)))
        res.append(info)
        print(json.dumps({k: v for k, v in info.items() if k != "hessian_eigs"}), flush=True)
    (out / "extras_ghost.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def build_degenerate_pattern(sizes, N, scale, rng):
    """Ghost with clusters of the given sizes (each >= 3) at random distinct points, the other
    neurons simple, and beta_2 = 0 in every cluster. f* is orthogonal to the stratum Jacobian
    columns (one per distinct value) and to dG/dq2 of every cluster."""
    K = len(sizes)
    u = 0.6 * (rng.normal(size=K) + 1j * rng.normal(size=K))
    rest = rng.normal(size=N - sum(sizes)) + 1j * rng.normal(size=N - sum(sizes))
    z = np.concatenate([np.repeat(u, sizes), rest])
    vals = np.concatenate([u, rest])
    mult = np.concatenate([sizes, np.ones(len(rest), int)])

    def poly_with(a, drop):
        P = np.array([1.0 + 0j])
        for b in range(len(vals)):
            k = mult[b] - (drop if b == a else 0)
            for _ in range(k):
                P = np.convolve(P, [1, -vals[b]])
        return P

    cols = [signed(poly_with(a, 1), N) for a in range(len(vals))]      # stratum columns
    d2 = [signed(poly_with(a, 2), N) for a in range(K)]
    d3 = [signed(poly_with(a, 3), N) for a in range(K)]
    A = np.array(cols + d2).conj()
    _, sv, Vh = np.linalg.svd(A)
    f = Vh[-1].conj()
    f = scale * f / np.linalg.norm(f)
    c = S.esym(z) - f
    return z, c, f, d2, d3


def run_ghost2(out, workers):
    """Degenerate ghosts beyond Theorem 19: one cluster of 4 or 5, two triple clusters."""
    import cvhn_ghosts as G
    rng = np.random.default_rng(12)
    cases = [((4,), 6), ((4,), 8), ((5,), 7), ((3, 3), 7), ((3, 3), 8)]
    radii = (1e-3, 1e-2, 1e-1, 1.0)
    res = []
    for sizes, N in cases:
        z, c, f, d2, d3 = build_degenerate_pattern(list(sizes), N, 0.05, rng)
        g = np.linalg.norm(G.grad(z, c))
        H = G.hessian(z, c, h=1e-5)
        lam = np.linalg.eigvalsh(H)
        Estar = 0.5 * np.linalg.norm(f) ** 2
        info = dict(sizes=list(sizes), N=N, grad=float(g), E_star=float(Estar),
                    beta2=[float(abs(np.vdot(d, f))) for d in d2],
                    beta3=[float(abs(np.vdot(d, f))) for d in d3],
                    hessian_eigs=[float(x) for x in lam],
                    n_negative=int(np.sum(lam < -1e-6 * lam[-1])),
                    n_zero=int(np.sum(np.abs(lam) <= 1e-6 * lam[-1])),
                    expected_zero=int(2 * sum(m - 1 for m in sizes)))
        tasks = [(z, c, r, 1000 * N + 100 * len(sizes) + k) for r in radii for k in range(150)]
        with Pool(workers) as pool:
            runs = list(pool.imap(ghost_basin_task, tasks))
        info["basin"] = {}
        for k, r in enumerate(radii):
            rr = runs[150 * k:150 * (k + 1)]
            info["basin"][str(r)] = dict(starts=len(rr),
                                         to_roots=int(sum(x["E"] < 1e-12 for x in rr)),
                                         to_ghost=int(sum(abs(x["E"] - Estar) < 1e-6 * Estar for x in rr)),
                                         budget=int(sum(x["reason"] != "converged" for x in rr)))
        res.append(info)
        print(json.dumps({k: v for k, v in info.items() if k != "hessian_eigs"}), flush=True)
    (out / "extras_ghost2.json").write_text(json.dumps(res, indent=1, default=float))
    return res


# ----------------------------------------------------------------------------
# figures (fig11..fig14), redrawn from the JSON files
# ----------------------------------------------------------------------------
FAMS = ["random complex", "random real", "Wilkinson", "cluster", "roots of unity"]


def run_figs(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # fig11: solver comparison, fraction solved and wall time per family
    c = json.loads((out / "extras_compare.json").read_text())["summary"]
    ms = [("numpy", "numpy.roots"), ("aberth", "Aberth"), ("durand_kerner", "Durand-Kerner"),
          ("W_network", "W network (ODE)"), ("one_neuron", "one neuron + deflation"),
          ("grad_network", "gradient Vieta network")]
    fig, ax = plt.subplots(2, 5, figsize=(18, 6.5), sharex=True)
    for j, fam in enumerate(FAMS):
        rows = sorted([r for r in c if r["family"] == fam], key=lambda r: r["N"])
        Ns = [r["N"] for r in rows]
        for m, lab in ms:
            ax[0, j].plot(Ns, [r[m + "_solved"] / r["polys"] for r in rows], "o-", ms=3, label=lab)
            ax[1, j].semilogy(Ns, [r[m + "_wall"] for r in rows], "o-", ms=3, label=lab)
        ax[0, j].set_title(fam)
        ax[0, j].set_ylim(-0.05, 1.05)
        ax[1, j].set_xlabel("degree N")
    ax[0, 0].set_ylabel("fraction solved")
    ax[1, 0].set_ylabel("median wall time [s]")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig11_compare.png", dpi=130)
    plt.close(fig)

    # fig12: discrete step size
    st = json.loads((out / "extras_step.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    hs = ["0.5", "1.0", "1.5", "1.9", "2.1"]
    for k, fam in enumerate(FAMS):
        rows = [r for r in st if r["family"] == fam]
        if not rows:
            continue
        ax[0].semilogy([r["N"] for r in rows], [r["h_grad"] for r in rows], "o", color=f"C{k}",
                       label=f"{fam}: gradient net, 2/smax^2")
        ax[0].semilogy([r["N"] for r in rows], [max(r["h_one_all_roots"], 1e-160) for r in rows], "x",
                       color=f"C{k}", label=f"{fam}: one neuron, 2/max|p'|^2")
    ax[0].axhline(2, color="k", lw=1, ls="--", label="W network: h < 2 for every polynomial")
    ax[0].set_xlabel("degree N")
    ax[0].set_ylabel("largest locally stable step h")
    ax[0].legend(fontsize=6)
    rate = [np.mean([r["weierstrass"][h]["converged"] for r in st]) for h in hs]
    its = [np.median([r["weierstrass"][h]["its"] for r in st if r["weierstrass"][h]["converged"]] or [np.nan])
           for h in hs]
    x = np.arange(len(hs))
    ax[1].bar(x - 0.2, rate, 0.4, label="fraction converged")
    ax2 = ax[1].twinx()
    ax2.bar(x + 0.2, its, 0.4, color="C1", label="median iterations")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(hs)
    ax[1].set_xlabel("step h of the discrete Weierstrass network")
    ax[1].set_ylabel("fraction converged (blue)")
    ax2.set_ylabel("median iterations (orange)")
    ax[1].set_title("discrete W network: stable for 0 < h < 2, fastest at h = 1")
    fig.tight_layout()
    fig.savefig(out / "fig12_step.png", dpi=130)
    plt.close(fig)

    # fig13: weight quantisation
    q = json.loads((out / "extras_quant.json").read_text())
    B = [8, 12, 16, 24, 32, 53]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, fam in enumerate(FAMS):
        rows = [r for r in q if r["family"] == fam]
        for i, r in enumerate(rows):
            ax[0].semilogy(B, [max(r[f"err_{b}"], 1e-17) for b in B], "-", color=f"C{k}", alpha=0.4,
                           label=fam if i == 0 else None)
        xs = np.array([r["kappa_max"] * 2.0 ** -16 for r in rows])
        ys = np.array([max(r["err_16"], 1e-17) for r in rows])
        ax[1].loglog(xs, ys, "o", color=f"C{k}", ms=4, label=fam)
    ax[0].set_xlabel("mantissa bits of the weights (coefficients)")
    ax[0].set_ylabel("max root error")
    ax[0].legend(fontsize=7)
    g = np.logspace(-7, 8, 10)
    ax[1].loglog(g, g, "k--", lw=1, label="error = kappa 2^-b")
    ax[1].set_xlabel("first-order prediction kappa_max 2^-16")
    ax[1].set_ylabel("measured error with 16-bit weights")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig13_quant.png", dpi=130)
    plt.close(fig)

    # fig14: analog noise floor
    n = json.loads((out / "extras_noise.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, fam in enumerate(FAMS):
        rows = [r for r in n["pred"] if r["family"] == fam]
        ax[0].semilogy([r["N"] for r in rows], [r["grad"] for r in rows], "o", color=f"C{k}", label=fam)
    Ns = np.array([5, 100])
    ax[0].semilogy(Ns, np.sqrt(Ns / 2), "k-", label="W network sqrt(N/2), any polynomial")
    ax[0].set_xlabel("degree N")
    ax[0].set_ylabel("rms root error per unit noise sigma")
    ax[0].set_title("predicted noise floor (markers: gradient network)")
    ax[0].legend(fontsize=7)
    for r in n["sims"]:
        ax[1].loglog(r["pred"], r["rms"], "o" if r["kind"] == "W" else "s",
                     color="C0" if r["kind"] == "W" else "C3")
    g = np.logspace(-6, -1.5, 10)
    ax[1].loglog(g, g, "k--", lw=1)
    ax[1].set_xlabel("predicted rms error")
    ax[1].set_ylabel("simulated rms error (Euler-Maruyama)")
    ax[1].set_title("circles: W network, squares: gradient network")
    fig.tight_layout()
    fig.savefig(out / "fig14_noise.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["all", "step", "noise", "quant", "compare", "ghost", "ghost2", "figs"])
    ap.add_argument("--out", default="output")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = ["compare", "step", "quant", "noise", "ghost", "ghost2", "figs"] if args.what == "all" else [args.what]
    for w in todo:
        t0 = time.time()
        {"compare": lambda: run_compare(out, args.workers), "step": lambda: run_step(out, args.workers),
         "quant": lambda: run_quant(out), "noise": lambda: run_noise(out, args.workers),
         "ghost": lambda: run_ghost(out, args.workers), "figs": lambda: run_figs(out),
         "ghost2": lambda: run_ghost2(out, args.workers)}[w]()
        print(f"[{time.time() - t0:7.1f}s] {w}", flush=True)


if __name__ == "__main__":
    main()
