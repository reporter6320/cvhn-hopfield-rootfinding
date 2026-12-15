"""Matrix inversion with complex-valued Hopfield networks.

Route 1 (eigenvalue network, then Cayley-Hamilton):
  neurons z_1..z_n, energy 1/2 sum_k |p_k(z) - tr(A^k)|^2 with p_k(z) = sum_i z_i^k.
  By Newton's identities the solutions are exactly the eigenvalues of A (in some order).
  The network is the gradient flow  dz/dt = -J^H (p(z) - c),  J_{ki} = k z_i^{k-1},
  a square holomorphic system of the kind studied in the paper (det J = n! prod_{i<j}(z_j - z_i)).
  Invertibility: no eigenvalue is 0.  Inverse: Vieta map lambda -> char. poly, then Cayley-Hamilton.

Route 2 (direct inverse network):
  neurons X (n x n complex), energy 1/2 ||A X - I||_F^2, flow dX/dt = -A^H (A X - I).
  From X(0) = 0 it converges to A^{-1} (to the Moore-Penrose pseudoinverse if A is singular),
  with error decaying like exp(-sigma_min(A)^2 t).

Writes output/matrix_inverse_cvhn.json.
"""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linear_sum_assignment

OUT = Path(__file__).resolve().parent / "output"


def power_sums_of_matrix(A):
    n = len(A)
    c, P = np.zeros(n, complex), np.eye(n, dtype=complex)
    for k in range(n):
        P = P @ A
        c[k] = np.trace(P)
    return c


def p_and_J(z):
    n = len(z)
    k = np.arange(1, n + 1)[:, None]
    zp = z[None, :] ** (k - 1)          # z_i^{k-1}
    return (zp * z[None, :]).sum(1), k * zp


def eig_network(c, z0, T=2000.0):
    n = len(c)

    def rhs(t, y):
        z = y[:n] + 1j * y[n:]
        p, J = p_and_J(z)
        g = -J.conj().T @ (p - c)
        return np.concatenate([g.real, g.imag])

    def done(t, y):
        z = y[:n] + 1j * y[n:]
        return np.linalg.norm(p_and_J(z)[0] - c) - 1e-9 * (1 + np.linalg.norm(c))
    done.terminal = True
    s = solve_ivp(rhs, (0, T), np.concatenate([z0.real, z0.imag]), method="LSODA",
                  rtol=1e-10, atol=1e-12, events=done)
    z = s.y[:n, -1] + 1j * s.y[n:, -1]
    return z, float(s.t[-1])


def newton_polish(z, c, steps=5):
    for _ in range(steps):
        p, J = p_and_J(z)
        try:
            z = z - np.linalg.solve(J, p - c)
        except np.linalg.LinAlgError:
            break
    return z


def match_err(z, lam):
    D = np.abs(z[:, None] - lam[None, :])
    r, col = linear_sum_assignment(D)
    return float(D[r, col].max())


def charpoly(lam):
    a = np.zeros(len(lam) + 1, complex)
    a[0] = 1
    for l in lam:
        a[1:] = a[1:] - l * a[:-1]
    return a


def inv_cayley_hamilton(A, lam):
    n = len(A)
    a = charpoly(lam)
    B = np.eye(n, dtype=complex)
    for k in range(1, n):
        B = A @ B + a[k] * np.eye(n)
    return -B / a[n]


def direct_network(A, tol=1e-10, T=None):
    """dX/dt = -A^H (A X - I), X(0) = 0, solved column-wise with the exact linear solution
    checked against numerical integration for small n."""
    n = len(A)
    M = A.conj().T @ A
    s2 = np.linalg.svd(A, compute_uv=False) ** 2
    s2min = s2[s2 > 1e-12 * s2.max()].min()
    if T is None:
        T = np.log(1 / tol) / s2min      # time for the slowest mode to decay to tol
    w, U = np.linalg.eigh(M)
    # X(t) = U diag((1 - e^{-w t})/w) U^H A^H   (limit t for w = 0 terms: 0 from X(0) = 0)
    f = np.where(w > 1e-12 * w.max(), (1 - np.exp(-w * T)) / np.where(w > 0, w, 1), 0.0)
    X = (U * f) @ U.conj().T @ A.conj().T
    return X, float(T)


def direct_network_ode(A, T):
    n = len(A)

    def rhs(t, y):
        X = (y[:n * n] + 1j * y[n * n:]).reshape(n, n)
        G = -A.conj().T @ (A @ X - np.eye(n))
        return np.concatenate([G.real.ravel(), G.imag.ravel()])
    s = solve_ivp(rhs, (0, T), np.zeros(2 * n * n), method="LSODA", rtol=1e-11, atol=1e-13)
    return (s.y[:n * n, -1] + 1j * s.y[n * n:, -1]).reshape(n, n)


def resid(X, A):
    return float(np.linalg.norm(X @ A - np.eye(len(A))))


def main():
    rng = np.random.default_rng(1)
    res = {"random": [], "special": {}}
    for n in [3, 4, 5, 6, 8, 10]:
        for trial in range(5):
            A = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2 * n)
            lam_true = np.linalg.eigvals(A)
            c = power_sums_of_matrix(A)
            starts, solved, flow_only, ts, errs = 10, 0, 0, [], []
            best = None
            for s in range(starts):
                z0 = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.7
                z, t = eig_network(c, z0)
                zp = newton_polish(z, c)
                e_flow, e_pol = match_err(z, lam_true), match_err(zp, lam_true)
                if t < 2000.0 and e_flow < 1e-6:
                    flow_only += 1
                if e_pol < 1e-8:
                    solved += 1
                    ts.append(t)
                    errs.append(e_flow)
                    if best is None or e_pol < best[1]:
                        best = (zp, e_pol)
            row = {"n": n, "trial": trial, "solved": solved, "flow_only": flow_only, "starts": starts,
                   "median_t": float(np.median(ts)) if ts else None,
                   "median_flow_eig_err": float(np.median(errs)) if errs else None}
            if best is not None:
                lam = best[0]
                row["eig_err"] = best[1]
                row["min_abs_eig"] = float(np.abs(lam).min())
                row["ch_resid"] = resid(inv_cayley_hamilton(A, lam), A)
            gaps = np.abs(lam_true[:, None] - lam_true[None, :]) + np.eye(n) * 1e9
            row["min_eig_gap"] = float(gaps.min())
            row["sigma_min_J_at_eigs"] = float(np.linalg.svd(p_and_J(lam_true)[1], compute_uv=False).min())
            Xd, T = direct_network(A)
            row["direct_resid"], row["direct_T"] = resid(Xd, A), T
            row["sigma_min2"] = float(np.linalg.svd(A, compute_uv=False).min() ** 2)
            row["lu_resid"] = resid(np.linalg.inv(A), A)
            res["random"].append(row)
            print(n, trial, solved, flow_only, row['median_t'], row['min_eig_gap'], row['sigma_min_J_at_eigs'])

    # check the closed-form direct network against numerical integration
    A = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) / np.sqrt(8)
    Xc, T = direct_network(A)
    Xo = direct_network_ode(A, T)
    res["special"]["direct_ode_vs_closed_form"] = float(np.linalg.norm(Xc - Xo))

    # singular matrix: eigenvalue network detects lambda = 0; direct network gives the pseudoinverse
    B = rng.standard_normal((4, 3)) + 1j * rng.standard_normal((4, 3))
    S = B @ (rng.standard_normal((3, 4)) + 1j * rng.standard_normal((3, 4))) / 3
    c = power_sums_of_matrix(S)
    z = newton_polish(eig_network(c, rng.standard_normal(4) + 1j * rng.standard_normal(4))[0], c, 8)
    Xs, _ = direct_network(S)
    res["special"]["singular"] = {
        "smallest_abs_eig_found": float(np.abs(z).min()),
        "eig_err": match_err(z, np.linalg.eigvals(S)),
        "direct_vs_pinv": float(np.linalg.norm(Xs - np.linalg.pinv(S))),
    }

    # defective matrix (Jordan block plus a distinct eigenvalue): equal eigenvalues are a
    # spurious-equilibrium-type point of the eigenvalue network; check what it does
    Jd = np.array([[1.0, 1, 0], [0, 1, 0], [0, 0, -0.5]], complex)
    Q = np.linalg.qr(rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))[0]
    D = Q @ Jd @ Q.conj().T
    c = power_sums_of_matrix(D)
    out = []
    for s in range(10):
        z, t = eig_network(c, rng.standard_normal(3) + 1j * rng.standard_normal(3))
        out.append(match_err(z, np.array([1, 1, -0.5])))
    zdef = z
    lam = np.array([1, 1, -0.5], complex)
    res["special"]["defective"] = {"flow_eig_err_median": float(np.median(out)),
                                   "flow_eig_err_max": float(np.max(out)),
                                   "ch_resid_exact_eigs": resid(inv_cayley_hamilton(D, lam), D),
                                   "ch_resid_network_eigs": resid(inv_cayley_hamilton(D, zdef), D),
                                   "direct_resid": resid(direct_network(D)[0], D)}
    print(res["special"])
    OUT.mkdir(exist_ok=True)
    (OUT / "matrix_inverse_cvhn.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
