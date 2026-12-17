#!/usr/bin/env python3
"""
Ghost equilibria of the Vieta network: are they strict saddles?

A ghost is an equilibrium J^H f = 0 with f != 0. They can only sit where neurons coincide
(det J = +-prod (z_i - z_j)), and each coincidence pattern ("stratum", e.g. z1 = z2) is invariant
under the flow. So a ghost is found by running the gradient flow restricted to a stratum to rest.
At each ghost we compute the full real 2N x 2N Hessian of E (central differences of the exact
gradient) and record its smallest eigenvalue. A strict saddle has a negative eigenvalue.

Theory (proof note, Sec. 9): for a single coincident pair z1 = z2 = u with the other neurons simple,
the Hessian on the antisymmetric plane z1 - z2 has eigenvalues +-|gamma|, gamma = f^H b,
b_k = d f_k / d(v^2) = -(-1)^k [x^{N-k}] q(x), q = prod_{k>2} (x - z_k), and gamma != 0 is forced.
We check gamma against the Hessian too.

Run:  python3 cvhn_ghosts.py [--out DIR]       (about 5 min)
Writes ghosts.json into DIR.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import cvhn_scaling as S

PATTERNS = {3: [(2,), (3,)], 4: [(2,), (3,), (2, 2), (4,)], 5: [(2,), (3,), (2, 2), (5,)],
            6: [(2,), (3,), (2, 2), (3, 2), (6,)], 8: [(2,), (3,), (2, 2), (4,), (3, 2)],
            10: [(2,), (3,), (2, 2, 2), (4,)], 12: [(2,), (3,), (2, 2)]}


def grad(z, c):
    e = S.esym(z)
    return S.vieta_jac(z, e).conj().T @ (e - c)       # = grad_x E + i grad_y E


def hessian(z, c, h=1e-6):
    N = len(z)
    H = np.zeros((2 * N, 2 * N))
    for k in range(2 * N):
        d = np.zeros(N, complex)
        d[k % N] = h * (1 if k < N else 1j) * max(1.0, abs(z[k % N]))
        gp, gm = grad(z + d, c), grad(z - d, c)
        col = (gp - gm) / (2 * abs(d[k % N]))
        H[:, k] = np.concatenate([col.real, col.imag])
    return 0.5 * (H + H.T)


def find_ghost(a, pattern, rng):
    """Run the flow inside the stratum: integrate only the distinct cluster values u_a, with
    z = (u_1 repeated m_1 times, ..., simple neurons). In full coordinates the solver's rounding
    breaks the symmetry and, because the ghost is unstable, the neurons then separate and run
    to the roots; the reduced flow is the same flow restricted to the invariant stratum."""
    N = len(a) - 1
    c = S.vieta_targets(a)
    rho = abs(a[-1]) ** (1 / N)
    mult = list(pattern) + [1] * (N - sum(pattern))
    K = len(mult)
    u0 = rho * (rng.normal(size=K) + 1j * rng.normal(size=K)) / np.sqrt(2)
    first = np.cumsum([0] + mult[:-1])

    def expand(u):
        return np.repeat(u, mult)

    def ev(u):
        return np.log10(np.linalg.norm(grad(expand(u), c)) / (1e-11 * np.linalg.norm(c)) + 1e-300)
    u, t, nf, why = S.flow(lambda u: -grad(expand(u), c)[first], u0, ev, max_nfev=400_000,
                           wall=60, rtol=1e-11, atol=1e-14)
    return expand(u), why


def single_pair_gamma(z, c):
    """gamma = f^H b for a ghost with z[0] == z[1] (the theory's prediction for +-|gamma|)."""
    N = len(z)
    q = np.poly(z[2:])                     # degree N-2, highest first
    b = np.zeros(N, complex)
    for k in range(2, N + 1):
        b[k - 1] = -((-1) ** k) * q[k - 2]
    f = S.esym(z) - c
    return np.vdot(f, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    ap.add_argument("--trials", type=int, default=6)
    args = ap.parse_args()
    rng = np.random.default_rng(7)
    rows = []
    for N, pats in PATTERNS.items():
        for pattern in pats:
            for coef in ["complex", "real"]:
                for _ in range(args.trials):
                    a = rng.normal(size=N + 1) + (1j * rng.normal(size=N + 1) if coef == "complex" else 0)
                    a = a / a[0]
                    c = S.vieta_targets(a)
                    z, why = find_ghost(a, pattern, rng)
                    f = S.esym(z) - c
                    E = 0.5 * np.linalg.norm(f) ** 2
                    g = np.linalg.norm(grad(z, c)) / np.linalg.norm(c)
                    H = hessian(z, c)
                    lam = np.linalg.eigvalsh(H)
                    row = dict(N=N, pattern=list(pattern), coef=coef, reason=why, E=float(E),
                               rel_E=float(np.linalg.norm(f) / np.linalg.norm(c)), grad_rel=float(g),
                               lam_min=float(lam[0]), lam_max=float(lam[-1]),
                               lam_min_rel=float(lam[0] / lam[-1]),
                               n_negative=int(np.sum(lam < -1e-6 * lam[-1])))
                    if tuple(pattern) == (2,):
                        gam = single_pair_gamma(z, c)
                        # Hessian on the antisymmetric plane spanned by (e1 - e2)/sqrt2, real and imag
                        v = np.zeros((2 * N, 2))
                        v[0, 0], v[1, 0] = 1 / np.sqrt(2), -1 / np.sqrt(2)
                        v[N, 1], v[N + 1, 1] = 1 / np.sqrt(2), -1 / np.sqrt(2)
                        mu = np.linalg.eigvalsh(v.T @ H @ v)
                        row.update(abs_gamma=float(abs(gam)), plane_eigs=[float(mu[0]), float(mu[1])])
                    rows.append(row)
                    print(f"N={N:2d} {str(pattern):10s} {coef:7s} {why:9s} E/|c|={row['rel_E']:.2e} "
                          f"|grad|={g:.1e} lam_min/lam_max={row['lam_min_rel']:+.2e} "
                          f"neg={row['n_negative']}"
                          + (f" |gamma|={row['abs_gamma']:.3e} plane={mu[0]:+.3e},{mu[1]:+.3e}"
                             if tuple(pattern) == (2,) else ""), flush=True)
    ok = [r for r in rows if r["reason"] == "converged" and r["rel_E"] > 1e-6]
    summ = dict(ghosts=len(ok), runs=len(rows),
                strict=int(sum(r["n_negative"] > 0 for r in ok)),
                min_lam_min_rel=float(max(r["lam_min_rel"] for r in ok)) if ok else None)
    print(summ)
    Path(args.out).mkdir(exist_ok=True, parents=True)
    (Path(args.out) / "ghosts.json").write_text(json.dumps(dict(summary=summ, ghosts=rows), indent=1))


if __name__ == "__main__":
    main()
