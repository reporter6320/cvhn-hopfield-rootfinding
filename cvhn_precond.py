#!/usr/bin/env python3
"""
Preconditioned Vieta network and start-point design, on the 138 polynomials of cvhn_scaling.py.

Networks (all on the Vieta energy E = 1/2 ||e(z) - c||^2, f = e(z) - c, J = de/dz):
  grad : dz/dt = -J^H f                              (the paper's network, as in cvhn_scaling.py)
  LM   : dz/dt = -(J^H J + mu I)^{-1} J^H f,  mu = (||f||/||c||)^2 ||J||_F^2  (Levenberg-Marquardt;
         E is still a Lyapunov function: dE/dt = -g^H (J^H J + mu I)^{-1} g with g = J^H f)
  W    : dz/dt = -J^{-1} f,  i.e. dz_i/dt = -p(z_i) / prod_{j != i} (z_i - z_j)
         (the mu -> 0 limit: continuous-time Weierstrass / Durand-Kerner. Then f(z(t)) = f(z0) e^{-t}
         exactly, and the neurons are the roots of p + e^{-t}(q0 - p), q0 = prod (x - z0_i).)
One neuron + deflation is rerun with the new starts for comparison.

Starts: "disc"   = uniform in |z| < rho (exactly the starts of cvhn_scaling.py, same seeds),
        "circle" = rho * exp(i(2 pi k/N + pi/(2N))), k = 0..N-1  (Aberth's choice),
        rho = |a_0/a_N|^{1/N}.

Run:   python3 cvhn_precond.py [--out DIR] [--workers 4] [--replot]   (about 1 hour on 4 cores)
Writes precond.json and fig9_precond.png into DIR; reads DIR/scaling.json for the disc-start
gradient and one-neuron runs, so run cvhn_scaling.py first (or use the committed output/).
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


def weierstrass(a, z):
    D = z[:, None] - z[None, :]
    np.fill_diagonal(D, 1.0)
    return np.polyval(a, z) / D.prod(axis=1)


def run_net(kind, a, z0, wall, max_nfev):
    """kind in {'grad', 'LM', 'W'}. grad uses cvhn_scaling.run_vieta unchanged; LM and W stop when
    the residual is within 3x of the residual at numpy.roots (rounding level)."""
    if kind == "grad":
        return S.run_vieta(a, z0, wall=wall, max_nfev=max_nfev)
    c = S.vieta_targets(a)
    N = len(z0)

    if kind == "W":
        def rhs(z):
            return -weierstrass(a, z)
    else:
        def rhs(z):
            e = S.esym(z)
            f = e - c
            J = S.vieta_jac(z, e)
            # (J^H J + mu I)^{-1} J^H f is the least-squares solution of [J; sqrt(mu) I] d = [f; 0];
            # solving it that way (QR/SVD) avoids squaring cond(J).
            mu = (np.linalg.norm(f) / np.linalg.norm(c)) ** 2 * np.linalg.norm(J) ** 2  # scale-free
            A = np.vstack([J, np.sqrt(mu) * np.eye(N)])
            d = np.linalg.lstsq(A, np.concatenate([f, np.zeros(N)]), rcond=None)[0]
            return -d

    ref = np.roots(a)
    floor = np.linalg.norm(S.esym(ref) - c)
    stop = max(3 * floor, 1e-15 * np.linalg.norm(c))    # down to rounding level

    def event(z):
        return np.log10(np.linalg.norm(S.esym(z) - c) / stop + 1e-300)

    t0 = time.perf_counter()
    z, t, nf, why = S.flow(rhs, z0, event, wall=wall, max_nfev=max_nfev, rtol=1e-9, atol=1e-12)
    return dict(roots=z, t=t, nfev=nf, reason=why, wall=time.perf_counter() - t0,
                residual=float(np.linalg.norm(S.esym(z) - c) / np.linalg.norm(c)))


def task(args):
    family, N, seed = args
    rng = np.random.default_rng(seed)
    a, exact = S.make_poly(family, N, rng)
    a = a / a[0]
    ref = exact if exact is not None else np.roots(a)
    kappa = S.root_conditions(a, ref)
    tol = np.maximum(1e-6, 1e3 * EPS * kappa)
    rho = float(abs(a[-1]) ** (1.0 / N))
    disc = rho * np.sqrt(rng.uniform(size=N)) * np.exp(2j * np.pi * rng.uniform(size=N))
    circle = rho * np.exp(1j * (2 * np.pi * np.arange(N) / N + np.pi / (2 * N)))
    out = dict(family=family, N=N, seed=seed)

    def judge(roots):
        err = S.match_err(roots, ref)
        return bool(np.all(err <= tol)), float(np.max(err))

    for kind, start, z0, wall in [("W", "disc", disc, 60), ("W", "circle", circle, 60),
                                  ("LM", "circle", circle, 60),
                                  ("grad", "circle", circle, 120)]:
        r = run_net(kind, a, z0.copy(), wall=wall, max_nfev=300_000)
        ok, err = judge(r["roots"])
        out[f"{kind}_{start}"] = dict(success=ok, max_err=err, t=float(r["t"]), wall=r["wall"],
                                      nfev=r["nfev"], reason=r["reason"])
    d = S.run_one_neuron_deflation(a, circle, wall_total=60)
    if d["n_found"] == N:
        ok, err = judge(d["roots"])
    else:
        ok, err = False, float("inf")
    out["one_circle"] = dict(success=ok, max_err=err, t=d["t"], wall=d["wall"],
                             n_found=d["n_found"])
    return out


METHODS = [("grad_disc", "gradient, disc starts"), ("grad_circle", "gradient, circle starts"),
           ("LM_circle", "LM, circle starts"),
           ("W_disc", "Weierstrass, disc starts"), ("W_circle", "Weierstrass, circle starts"),
           ("one_disc", "one neuron, disc starts"), ("one_circle", "one neuron, circle starts")]


def merge_scaling(rows, scaling):
    """Attach the disc-start gradient and one-neuron results from scaling.json (same polys)."""
    old = {(r["family"], r["N"], r["seed"]): r for r in scaling["runs"]}
    for r in rows:
        o = old[(r["family"], r["N"], r["seed"])]
        r["grad_disc"] = {k: o["vieta"][k] for k in ("success", "max_err", "t", "wall", "reason")}
        r["one_disc"] = {k: o["one_neuron"][k] for k in ("success", "max_err", "t", "wall")}
    return rows


def summarise(rows):
    table = []
    for fam in S.FAMILIES:
        for N in S.DEGREES:
            rs = [r for r in rows if r["family"] == fam and r["N"] == N]
            if not rs:
                continue
            row = dict(family=fam, N=N, polys=len(rs))
            for m, _ in METHODS:
                row[m + "_solved"] = int(sum(r[m]["success"] for r in rs))
                row[m + "_t"] = float(np.median([r[m]["t"] for r in rs]))
                row[m + "_wall"] = float(np.median([r[m]["wall"] for r in rs]))
                row[m + "_err"] = float(np.median([r[m]["max_err"] for r in rs]))
            table.append(row)
    return table


def figures(rows, table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = dict(zip(S.FAMILIES, ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]))
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4))
    panels = [("grad_disc", "Gradient Vieta (paper), disc starts"),
              ("grad_circle", "Gradient Vieta, circle starts"),
              ("LM_circle", r"LM: $-(J^HJ+\mu I)^{-1}J^Hf$, circle starts"),
              ("W_circle", "Weierstrass limit: $-J^{-1}f$, circle starts"),
              ("W_disc", "Weierstrass limit, disc starts"),
              ("one_circle", "One neuron + deflation, circle starts")]
    for k, (m, title) in enumerate(panels):
        a_ = ax.flat[k]
        for fam in S.FAMILIES:
            T = [r for r in table if r["family"] == fam]
            a_.plot([r["N"] for r in T], [r[m + "_solved"] / r["polys"] for r in T], "o-",
                    c=col[fam], label=fam)
        a_.set(title=title, xlabel="degree N", ylim=(-0.05, 1.05))
        a_.grid(alpha=0.3)
        if k % 3 == 0:
            a_.set_ylabel("fraction solved")
    ax.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig9_precond.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for fam in S.FAMILIES:
        T = [r for r in table if r["family"] == fam]
        Ns = [r["N"] for r in T]
        ax[0].semilogy(Ns, [r["grad_disc_wall"] for r in T], "s--", c=col[fam], mfc="w")
        ax[0].semilogy(Ns, [r["W_circle_wall"] for r in T], "o-", c=col[fam], label=fam)
        for m, sty in (("grad_disc", dict(marker="s", ls="--", mfc="w")),
                       ("W_circle", dict(marker="o", ls="-"))):
            xs, ys = [], []
            for n in Ns:
                ts = [r[m]["t"] for r in rows if r["family"] == fam and r["N"] == n
                      and r[m]["success"] and r[m].get("reason") == "converged"]
                if ts:
                    xs.append(n)
                    ys.append(np.median(ts))
            ax[1].semilogy(xs, ys, c=col[fam], **sty)
    ax[0].plot([], [], "ks--", mfc="w", label="gradient, disc (paper)")
    ax[0].plot([], [], "ko-", label="Weierstrass, circle")
    ax[0].set(title="Wall clock per polynomial (median, s)", xlabel="degree N")
    ax[1].set(title="Network time to converge (median over solved runs)", xlabel="degree N")
    ax[0].legend(fontsize=8)
    for a_ in ax:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig10_precond_time.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    scaling = json.loads((out / "scaling.json").read_text())
    if args.replot:
        res = json.loads((out / "precond.json").read_text())
        figures(res["runs"], res["summary"], out)
        return
    tasks = [(f, n, s) for (f, n, s, _) in S.plan(False)]
    part = out / "precond_partial.jsonl"          # resume after an interruption
    rows = [json.loads(l) for l in part.read_text().splitlines()] if part.exists() else []
    done = {(r["family"], r["N"], r["seed"]) for r in rows}
    tasks = [t for t in tasks if t not in done]
    t0 = time.time()
    with Pool(args.workers) as pool, part.open("a") as fh:
        for r in pool.imap_unordered(task, tasks):
            rows.append(r)
            fh.write(json.dumps(r, default=float) + "\n")
            fh.flush()
            print(f"[{time.time() - t0:7.1f}s] {r['family']:15s} N={r['N']:3d} " +
                  " ".join(f"{k}={'Y' if r[k]['success'] else 'n'}({r[k]['wall']:.0f}s)"
                           for k in ("W_disc", "W_circle", "LM_circle",
                                     "grad_circle", "one_circle")), flush=True)
    rows.sort(key=lambda r: (S.FAMILIES.index(r["family"]), r["N"], r["seed"]))
    rows = merge_scaling(rows, scaling)
    table = summarise(rows)
    figures(rows, table, out)
    (out / "precond.json").write_text(json.dumps(
        dict(summary=table, runs=rows, meta=dict(runtime_s=time.time() - t0)), indent=1,
        default=float))
    part.unlink()
    print(json.dumps(table, indent=1, default=float))


if __name__ == "__main__":
    main()
