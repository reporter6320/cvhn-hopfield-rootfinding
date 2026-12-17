"""Matrix inversion from eigenvalues (Cayley-Hamilton), compared with other routes.

The eigenvalues give the characteristic polynomial through the Vieta map
(elementary symmetric polynomials), and Cayley-Hamilton then gives
A^{-1} = -(A^{n-1} + a1 A^{n-2} + ... + a_{n-1} I) / a_n.
Writes output/matrix_inverse.json.
"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "output"


def charpoly_from_eigs(lam):
    """Coefficients [1, a1, ..., an] of prod(x - lam_i): the Vieta map."""
    a = np.zeros(len(lam) + 1, complex)
    a[0] = 1
    for l in lam:
        a[1:] = a[1:] - l * a[:-1]
    return a


def inv_cayley_hamilton(A):
    n = len(A)
    a = charpoly_from_eigs(np.linalg.eigvals(A))
    if a[n] == 0:
        raise ValueError("singular: an eigenvalue is zero")
    B = np.eye(n, dtype=complex)
    for k in range(1, n):  # Horner evaluation of A^{n-1} + a1 A^{n-2} + ... + a_{n-1} I
        B = A @ B + a[k] * np.eye(n)
    return -B / a[n]


def inv_eigvec(A):
    lam, V = np.linalg.eig(A)
    return V @ np.diag(1 / lam) @ np.linalg.inv(V)


def inv_hermitian(S):
    lam, V = np.linalg.eigh(S)
    return (V / lam) @ V.conj().T


def resid(X, M):
    return float(np.linalg.norm(X @ M - np.eye(len(M))))


def main():
    rng = np.random.default_rng(0)
    rows = []
    for n in [3, 5, 10, 15, 20, 30, 40]:
        r = {"n": n, "ch": [], "eigvec": [], "herm": [], "standard": [], "cond": []}
        for _ in range(10):
            A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            S = A @ A.conj().T + np.eye(n)
            r["ch"].append(resid(inv_cayley_hamilton(A), A))
            r["eigvec"].append(resid(inv_eigvec(A), A))
            r["herm"].append(resid(inv_hermitian(S), S))
            r["standard"].append(resid(np.linalg.inv(A), A))
            r["cond"].append(float(np.linalg.cond(A)))
        rows.append({k: (float(np.median(v)) if isinstance(v, list) else v) for k, v in r.items()})
    Jb = np.array([[2, 1, 0], [0, 2, 1], [0, 0, 2]], complex)
    jordan = {"ch": resid(inv_cayley_hamilton(Jb), Jb), "eigvec": resid(inv_eigvec(Jb), Jb)}
    res = {"median_over_10_matrices": rows, "jordan_block_3x3": jordan}
    OUT.mkdir(exist_ok=True)
    (OUT / "matrix_inverse.json").write_text(json.dumps(res, indent=1))
    for r in rows:
        print(f"n={r['n']:3d}  CH {r['ch']:.1e}  eigvec {r['eigvec']:.1e}  herm {r['herm']:.1e}  "
              f"standard {r['standard']:.1e}  cond {r['cond']:.0e}")
    print("Jordan block:", jordan)


if __name__ == "__main__":
    main()
