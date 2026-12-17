#!/usr/bin/env python3
"""
Numerical checks for the general theorem (Section 12 of the proof note): gradient flow of
E = 1/2 ||F(z) - c||^2 for random square polynomial systems F : C^n -> C^n.

  ghosts   find non-root critical points ("ghosts") by Newton's method on grad E = 0 (as a real
           system), and check at each one that the number of negative Hessian eigenvalues is at
           least the complex rank of Q_f(w) = f^H D^2F(z)[w, w] on ker J (Theorem G).
  basins   random starts: fraction of complex gradient-flow runs that reach a solution, against the
           same systems with real coefficients solved in real variables, with a right-hand side chosen
           so that a real solution exists (there, spurious local minima are common).

Run:  python3 cvhn_general.py [--out output]       (about 5 min)
Writes output/general.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


# ----------------------------------------------------------------------------
# random polynomial systems: F_i(z) = sum over monomials of degree <= d, plus a pure power z_i^d
# so that the top-degree part has only the trivial common zero (F is proper)
# ----------------------------------------------------------------------------
def monomials(n, d):
    from itertools import combinations_with_replacement
    return [m for k in range(d + 1) for m in combinations_with_replacement(range(n), k)]


class PolySys:
    def __init__(self, n, d, rng, real=False):
        self.n, self.d = n, d
        self.mons = [m for m in monomials(n, d)]
        k = len(self.mons)
        C = rng.normal(size=(n, k)) + (0 if real else 1j * rng.normal(size=(n, k)))
        # strengthen the pure powers so the top-degree part is "diagonal-dominant"
        for i in range(n):
            C[i, self.mons.index(tuple([i] * d))] += 3.0
        self.C = C / np.sqrt(k)
        self.exps = np.zeros((k, n), int)
        for j, m in enumerate(self.mons):
            for i in m:
                self.exps[j, i] += 1

    def F(self, z):
        return self.C @ np.prod(z[None, :] ** self.exps, axis=1)

    def J(self, z):
        k, n = self.exps.shape
        D = np.zeros((k, n), complex)
        for i in range(n):
            e = self.exps.copy()
            ci = e[:, i].astype(float)
            e[:, i] = np.maximum(e[:, i] - 1, 0)
            D[:, i] = ci * np.prod(z[None, :] ** e, axis=1)
        return self.C @ D

    def D2(self, z):
        """Second derivatives: T[i, a, b] = d^2 F_i / dz_a dz_b."""
        k, n = self.exps.shape
        T = np.zeros((self.n, n, n), complex)
        for a in range(n):
            for b in range(n):
                e = self.exps.copy().astype(float)
                coef = e[:, a].copy()
                e[:, a] = np.maximum(e[:, a] - 1, 0)
                coef = coef * e[:, b]
                e[:, b] = np.maximum(e[:, b] - 1, 0)
                T[:, a, b] = self.C @ (coef * np.prod(z[None, :] ** e, axis=1))
        return T


def grad_c(P, z, c):
    """Complex gradient direction: dz/dt = -J^H f."""
    return P.J(z).conj().T @ (P.F(z) - c)


def real_hessian(P, z, c, h=1e-6):
    n = P.n
    x = np.concatenate([z.real, z.imag])

    def g(x):
        zz = x[:n] + 1j * x[n:]
        v = grad_c(P, zz, c)
        return np.concatenate([v.real, v.imag])   # = gradient of E in real coordinates
    H = np.zeros((2 * n, 2 * n))
    for j in range(2 * n):
        e = np.zeros(2 * n)
        e[j] = h
        H[:, j] = (g(x + e) - g(x - e)) / (2 * h)
    return 0.5 * (H + H.T)


def find_critical(P, c, z0, iters=80):
    """Newton on the real system grad E = 0."""
    n = P.n
    x = np.concatenate([z0.real, z0.imag])
    for _ in range(iters):
        zz = x[:n] + 1j * x[n:]
        v = grad_c(P, zz, c)
        g = np.concatenate([v.real, v.imag])
        if np.linalg.norm(g) < 1e-13:
            break
        H = real_hessian(P, zz, c)
        try:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
        x = x - step
        if not np.all(np.isfinite(x)) or np.linalg.norm(x) > 1e3:
            return None
    zz = x[:n] + 1j * x[n:]
    return zz if np.linalg.norm(grad_c(P, zz, c)) < 1e-10 else None


def ghost_report(P, c, z):
    f = P.F(z) - c
    J = P.J(z)
    U, s, Vh = np.linalg.svd(J)
    ker = Vh[s < 1e-6 * max(1.0, s[0])].conj().T          # columns span ker J (numerically)
    if ker.shape[1] == 0:
        # numerically, ker J is the right singular vector of the smallest singular value
        ker = Vh[-1:].conj().T
    T = P.D2(z)
    Q = np.einsum("i,iab->ab", f.conj(), T)                 # Q_f(w) = w^T Q w
    Qk = ker.T @ Q @ ker
    rank = int(np.sum(np.linalg.svd(Qk, compute_uv=False) > 1e-8 * max(1.0, np.abs(Q).max())))
    lam = np.linalg.eigvalsh(real_hessian(P, z, c))
    return dict(f_norm=float(np.linalg.norm(f)), sigma_min=float(s[-1]),
                corank=int(ker.shape[1]), rank_Q=rank,
                n_negative=int(np.sum(lam < -1e-7 * np.abs(lam).max())),
                min_eig=float(lam[0]), gamma=float(np.abs(Qk).max()))


def run_ghosts(rng):
    rows = []
    for (n, d) in [(2, 2), (2, 3), (3, 2), (3, 3), (4, 2)]:
        for trial in range(6):
            P = PolySys(n, d, rng)
            c = rng.normal(size=n) + 1j * rng.normal(size=n)
            found = []
            for _ in range(300):
                z0 = 1.5 * (rng.normal(size=n) + 1j * rng.normal(size=n))
                z = find_critical(P, c, z0)
                if z is None or np.linalg.norm(P.F(z) - c) < 1e-8:
                    continue
                if any(np.linalg.norm(z - y) < 1e-6 for y in found):
                    continue
                found.append(z)
            for z in found:
                r = ghost_report(P, c, z)
                r.update(n=n, d=d, trial=trial)
                rows.append(r)
    return rows


def flow_to_end(P, c, z0, real=False, T=200.0):
    n = P.n

    def rhs(t, x):
        if real:
            v = P.J(x.astype(complex)).real.T @ (P.F(x.astype(complex)).real - c.real)
            return -v
        zz = x[:n] + 1j * x[n:]
        v = -grad_c(P, zz, c)
        return np.concatenate([v.real, v.imag])
    x0 = z0.real.copy() if real else np.concatenate([z0.real, z0.imag])

    def big(t, x):
        return 1e4 - np.linalg.norm(x)
    big.terminal = True
    sol = solve_ivp(rhs, (0, T), x0, method="LSODA", rtol=1e-8, atol=1e-11, events=big)
    x = sol.y[:, -1]
    zz = x.astype(complex) if real else x[:n] + 1j * x[n:]
    res = np.linalg.norm(P.F(zz) - c) / max(1.0, np.linalg.norm(c))
    g = np.linalg.norm(rhs(0, x))
    return res, g


def run_basins(rng):
    rows = []
    for (n, d) in [(2, 2), (2, 3), (3, 2), (3, 3)]:
        for trial in range(4):
            seed = int(rng.integers(1 << 30))
            Pc = PolySys(n, d, np.random.default_rng(seed))
            Pr = PolySys(n, d, np.random.default_rng(seed), real=True)
            c = rng.normal(size=n) + 1j * rng.normal(size=n)
            # real right-hand side with a guaranteed real solution x_true, so a fair comparison
            x_true = rng.normal(size=n)
            cr = Pr.F(x_true.astype(complex)).real + 0j
            out = dict(n=n, d=d, trial=trial, starts=40)
            ok_c = ok_r = 0
            stuck_r = 0
            for _ in range(40):
                z0 = 1.5 * (rng.normal(size=n) + 1j * rng.normal(size=n))
                res, _ = flow_to_end(Pc, c, z0)
                ok_c += res < 1e-6
                res, g = flow_to_end(Pr, cr, z0.real.astype(complex), real=True)
                ok_r += res < 1e-6
                stuck_r += (res >= 1e-6) and (g < 1e-6)
            out.update(complex_solved=int(ok_c), real_solved=int(ok_r), real_stuck_at_false_min=int(stuck_r))
            rows.append(out)
            print(out, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    t0 = time.time()
    g = run_ghosts(rng)
    print(f"[{time.time() - t0:6.1f}s] ghosts: {len(g)} found; all strict saddles: "
          f"{all(r['n_negative'] >= 1 for r in g)}; n_negative >= rank Q on ker J in every case: "
          f"{all(r['n_negative'] >= r['rank_Q'] for r in g)}", flush=True)
    b = run_basins(rng)
    print(f"[{time.time() - t0:6.1f}s] basins done", flush=True)
    (out / "general.json").write_text(json.dumps(dict(ghosts=g, basins=b), indent=1, default=float))


if __name__ == "__main__":
    main()
