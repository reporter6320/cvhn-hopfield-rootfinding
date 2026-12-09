# Complex-valued Hopfield network: root-finding simulation

Reproduces Section 4 of *Complex-Valued Hopfield Networks: Theory and Applications* and the numerical
claims of *New Section — When Can a Complex-Valued Hopfield Network Get Stuck?*.
Script: [`cvhn_rootfinding.py`](cvhn_rootfinding.py) (`python3 cvhn_rootfinding.py`, about 9 min;
`--quick` for a 2-min run). Raw numbers: [`output/results.json`](output/results.json).
Write-up: [`report/cvhn_rootfinding_report.pdf`](report/cvhn_rootfinding_report.pdf) (LaTeX source alongside).

## Model

- Equation written as `f(z) = A φ(z) − b`; energy `E = ½‖f‖² = ½ φᴴWφ − Re(φᴴθ) + c` with **W = AᴴA** (Hermitian) and **θ = Aᴴb**.
- Dynamics `dz/dt = −η Jᴴ f = −η J_φᴴ (Wφ − θ)`, η = τ = 1. One neuron: `dz/dt = −conj(p′(z)) p(z)`.
- Vieta network: N neurons, `E = ½ Σ |e_k(z) − c_k|²`, `c_k = (−1)ᵏ a_{N−k}/a_N` → targets (2, 4, 8) for the paper's cubic.
- Integrated with SciPy LSODA (rtol 1e-10). Every root checked against `numpy.roots`.

## Paper Section 4: p(z) = z³ − 2z² + 4z − 8 = (z − 2)(z² + 4)

| Start | Paper | Reached | error vs numpy.roots | t to \|p\| < 1e-8 |
|---|---|---|---|---|
| 1.5 + 0.1i | 2 | 2 | 1.3e-9 | 0.32 |
| 0.3 + 1.5i | 2i | 2i | 8.8e-10 | 0.17 |
| 0.3 − 1.5i | −2i | −2i | 8.8e-10 | 0.17 |

Vieta network (3 neurons, one run, random complex start): roots 2, 2i, −2i, max error **7.9e-13**.
Same with bounded split-tanh activation at the Cauchy radius R = 9: same roots, error 7.9e-13.

![one neuron](output/fig1_single_neuron.png)
![basins](output/fig2_basins.png)
![vieta](output/fig3_vieta.png)

## New section: getting stuck

**Mishra–Kalra cubic** x³ − 6x² + 11x − 2 (roots 0.20368, 2.89816 ± 1.19167i). The real network
returns 0.2037 only from starts x < 1.4226; from 1.5, 2, 3, 4, 5 it stops at a **second ghost x = 2.5774**
(p = 3.615, E = 6.53), which the new section does not mention. The complex network finds all three roots.

![mishra-kalra](output/fig4_mishra_kalra_real_line.png)

**Ghosts and slowdown**, p_λ = (z − 2)(z² + λ). Paper values in brackets.

| λ | real network stops at | complex, start −1+0.001i | complex, start 0.5+3i | ln(1e8)/(16λ) | ln(4λ/1e-8)/(16λ) |
|---|---|---|---|---|---|
| 0.1 | 0.02549 (0.026) | 18.7 (19) | 10.7 (11) | 11.5 | 10.9 |
| 0.01 | 0.002505 (0.0025) | 173.7 (174) | 94.7 (95) | 115.1 | 95.0 |
| 0.001 | 0.000250 (0.0003) | 1601.6 (1600) | 800.9 (800) | 1151.3 | 806.0 |

The paper's estimate only fits λ = 0.1; the refined estimate (slow phase starts at |p| ≈ 4λ) fits all three.
Repeated root (λ = 0): distance ∝ t^−0.503 (predicted t^−1/2).

![slowdown](output/fig5_slowdown.png)

**Trap tests** ("ended away from a solution")

| Test | Runs | Ours | Paper |
|---|---|---|---|
| Vieta, random complex coeffs, N = 3, 5, 8, 12 | 800 | 0 | 0 |
| 2 random quadratics in 2 complex unknowns (W = AᴴA network) | 1500 | 0 | 0 |
| Vieta, real coeffs, complex starts, N = 4 | 200 | 0 (1 slow, at roots) | 0 |
| Vieta, real coeffs, real starts, N = 4 | 200 | 193 (exactly the 7 all-real-root polys solved) | 191 |
| Degenerate system, start near x + y = 0 | 1 | 1 (E = 0.5) | 1 |
| Vieta N = 4, all neurons equal | 1 | 1 (saddle, E = 5.58, ‖∇E‖ = 7e-16) | 1 |
| Same + 1e-6 random shift | 1 | 0 | 0 |

**Step size** (discrete network): L = 1802.3 on |p| ≤ 30 (paper ≈ 1802); 2/|p′(2)|² = 0.03125 is 28.2× larger than 2/L.

| h | Ours | Paper |
|---|---|---|
| 0.9 × 2/L, 2/L (296 starts) | 296/296 converge, E never increases | same |
| 0.98 × 0.03125 | converges to 2 | same |
| 1.05 × 0.03125 | period-2 cycle 1.952 ± 0.304i | same |
| 1.2 × 0.03125 | period-2 cycle 1.828 ± 0.549i | same |

![bifurcation](output/fig6_step_size_bifurcation.png)

**No Hopf**: 2000 random Hermitian W per activation (split tanh, amplitude–phase): max |Im eigenvalue| = 0.
A random non-Hermitian W gives complex pairs, e.g. −1.335 ± 1.897i.
