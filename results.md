# Complex-valued Hopfield network: root-finding simulation

Reproduces Section 4 of *Complex-Valued Hopfield Networks: Theory and Applications* and the numerical
claims of *New Section — When Can a Complex-Valued Hopfield Network Get Stuck?*.
Script: [`cvhn_rootfinding.py`](cvhn_rootfinding.py) (`python3 cvhn_rootfinding.py`, about 9 min;
`--quick` for a 2-min run). Raw numbers: [`output/results.json`](output/results.json).
Write-up: [`report/cvhn_rootfinding_report.pdf`](report/cvhn_rootfinding_report.pdf) (LaTeX source alongside).
Convergence proof (Lyapunov): [`proof/cvhn_convergence_proof.pdf`](proof/cvhn_convergence_proof.pdf).
Preconditioned (Weierstrass) network, circle starts, ghost saddles: [below](#preconditioned-network-start-design-and-ghost-saddles).
Scaling study (degrees 5 to 100): [below](#scaling-to-bigger-polynomials-n--5-to-100), script [`cvhn_scaling.py`](cvhn_scaling.py).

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

## Scaling to bigger polynomials (N = 5 to 100)

Script: [`cvhn_scaling.py`](cvhn_scaling.py) (`python3 cvhn_scaling.py`, about 45 min on 4 cores).
Raw numbers: [`output/scaling.json`](output/scaling.json) (every run) and
[`output/scaling_long.json`](output/scaling_long.json) (long-budget Vieta runs).

**Setup.** 138 polynomials, degrees 5, 10, 15, 20, 30, 50, 75, 100, in five families: random complex
Gaussian coefficients, random real coefficients, Wilkinson ∏(z − k) (N ≤ 20; above that the
coefficients no longer fit in double precision), a near-repeated cluster (3 roots within 1e-3 of 0.5)
plus N − 3 random roots in the unit disc, and z^N − 1. Both networks get the same random starts,
uniform in the disc of radius ρ = |a₀/a_N|^{1/N}.

- **One neuron + deflation**: dz/dt = −conj(q′) q with q = p / ∏(z − r_j) over the roots found so far,
  run N times. The trajectory is integrated in Newton time (same path as the gradient flow, which is
  not stiff), and the network's own time t is integrated alongside as dt = ds/|q′|².
  Budget 60 s per polynomial.
- **One neuron, multi-start** (no deflation, N ≤ 30): fresh random starts in |z| < 1.1 max|r| until
  every root has been hit, capped at 10N starts.
- **Vieta network**: N neurons, LSODA, stop when ‖e(z) − c‖ is down to 10× the residual at numpy's
  roots. Budget 120 s or 3·10⁵ right-hand-side evaluations per polynomial.
- A polynomial counts as **solved** when all N roots match the reference (exact roots where known,
  otherwise `numpy.roots`) to max(1e-6, 1000·ε·κ(r)), where κ(r) = Σ|a_k||r|^k / (|r||p′(r)|) is the
  root's condition number, i.e. to the accuracy floating point allows.

**Implementation note.** The Vieta energy needs e_k(z) for all k. Multiplying out ∏(x − z_i) in the
order the neurons happen to be in loses up to 19 digits at N = 100 (relative residual 1e6 at numpy's
own roots), which is more than the residual the network is driving to zero. With the factors taken in
Leja order the error stays at 1e-13. A first run without this fix made the Vieta network look like
it failed from N = 50; the numbers below use the Leja order.

> Note (11 December 2026): the one random real N = 100 polynomial that one neuron + deflation missed
> (seed 1075, 99 of 100 roots) is solved when rerun alone with the same 60 s budget: all 100 roots in
> 8.7 s, error 5.9e-15. The miss was CPU contention in the parallel run. See `cvhn_rerun_seed1075.py`.

### How it scales, in short

- **Well-conditioned polynomials (random coefficients, z^N − 1): the network time does not grow
  with N.** One neuron + deflation solved every random polynomial up to N = 100 to machine precision
  (max error ≤ 1e-14), with total network time t ≈ 50–170 for all N roots together. The Vieta
  network solved every random polynomial up to N = 50 (error 1e-12, or 1e-7 when the budget ran out
  first) in network time t ≈ 20–60, and long runs at N = 75 and N = 100 also converged
  (t = 87 and 19, error 1.3e-11 and 5.0e-12).
- **What grows is the cost of simulating it.** Wall clock grows like N^2 for one neuron + deflation
  (N runs, each O(N) per step): 0.1 s at N = 5, 32 s at N = 100. For the Vieta network it grows like
  N^2.6 up to N = 50 (0.3 s to 43 s) and then much faster: 745 s at N = 75 and 1290 s at N = 100.
  Each step costs O(N²), and the flow is stiff, so the solver also builds 2N × 2N Jacobians.
- **Conditioning, not degree, decides success.** Near a solution the Vieta energy decays like
  exp(−2σ_min(J)² t), and the one-neuron energy like exp(−2|p′(r)|² t). The measured integration times
  follow t ≈ 30/rate over about 35 orders of magnitude (Fig. 7, bottom right; the z^N − 1 runs
  sit above the line because of the plateau described below). For random polynomials
  cond(J) at the solution grows slowly (8 at N = 5, about 100 at N = 100). For Wilkinson and clustered roots
  it reaches 3·10¹¹ at N = 10 and 10²⁵ at N = 100, so the **Vieta network fails from N = 10 (Wilkinson)
  and from N = 5 (cluster: 1 of 6 solved)**. One neuron + deflation still solves Wilkinson to N = 15,
  with error 1.1e-7 (numpy.roots: 6.3e-7), and clusters to N = 20. But the network time it needs on clusters
  is 10¹² to 10³⁷: a physical network would effectively never finish. The simulation finishes only
  because a one-neuron path can be integrated in Newton time.
- **z^N − 1** is perfectly conditioned (cond J = 1), but the energy is almost flat inside the unit
  circle (|p′| = N|z|^{N−1}), so starts near 0 crawl: one-neuron network time reaches 10⁶–10²³ at
  N ≥ 30, and the Vieta network ran out of budget from N = 50.
- **Multi-start without deflation does not scale.** It behaves like a coupon collector. With 10N random
  starts it found every root in only 1 of 4 random polynomials at N = 30. Deflation is needed.
- **Failures are budget cut-offs.** Every failed run stopped because it hit its compute budget
  while still moving. None stopped because the flow came to rest. These slow runs were not followed
  further, so a few could be passing a saddle. The exceptions are the Vieta runs at N = 75 and 100:
  rerun with a longer budget, both converged. The one-neuron failures at N = 100 (random real: 1 of 3;
  z^N − 1: both) found 99, 63 and 71 of the 100 roots before the 60 s budget ran out. A long
  Vieta run was going on the same 4 cores at the time. The same 5 polynomials all finished (23–38 s,
  error ≤ 8e-15) in the first run, when nothing else was running.

### Results table

Medians over the polynomials of each row. t = network (integration) time, wall = seconds on one core,
max err = largest relative root error (vs exact roots for Wilkinson, cluster and z^N − 1, else vs
`numpy.roots`). "budget" = stopped at 120 s / 3·10⁵ evaluations before converging.

| Family | N | polys | max κ | cond J | one: solved | one: t | one: wall s | one: max err | Vieta: solved | Vieta: t | Vieta: wall s | Vieta: max err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random complex | 5 | 6 | 1.99 | 8.17 | 6/6 | 46.3 | 0.11 | 1.3e-15 | 6/6 | 25.7 | 0.29 | 2.1e-12 |
|  | 10 | 6 | 1.61 | 9.53 | 6/6 | 68.6 | 0.26 | 2.0e-15 | 6/6 | 42.4 | 0.67 | 1.7e-12 |
|  | 15 | 6 | 2.04 | 13 | 6/6 | 56.7 | 0.43 | 2.9e-15 | 6/6 | 58.1 | 1.7 | 2.1e-12 |
|  | 20 | 6 | 1.78 | 19.3 | 6/6 | 72.9 | 0.89 | 2.9e-15 | 6/6 | 24.4 | 3.5 | 2.6e-12 |
|  | 30 | 4 | 1.36 | 19.6 | 4/4 | 63.5 | 1.6 | 4.2e-15 | 4/4 | 22.4 | 9.7 | 1.9e-12 |
|  | 50 | 4 | 1.87 | 50.8 | 4/4 | 64 | 3.8 | 4.3e-15 | 4/4 | 30 | 43 | 4.2e-12 |
|  | 75 | 3 | 1.8 | 121 | 3/3 | 84.2 | 8.4 | 5.9e-15 | 0/3 (3 budget) | 0.917 | 120 | 0.944 |
|  | 100 | 3 | 2.49 | 101 | 3/3 | 173 | 32 | 8.1e-15 | 0/3 (3 budget) | 0.703 | 121 | 0.957 |
| random real | 5 | 6 | 2.05 | 4.94 | 6/6 | 81 | 0.46 | 1.5e-15 | 6/6 | 33 | 1.1 | 1.3e-12 |
|  | 10 | 6 | 2.07 | 16.6 | 6/6 | 77.4 | 0.74 | 2.4e-15 | 6/6 | 22.2 | 8 | 3.0e-12 |
|  | 15 | 6 | 1.95 | 35.2 | 6/6 | 51.2 | 0.63 | 2.4e-15 | 6/6 | 21.2 | 4.7 | 2.3e-12 |
|  | 20 | 6 | 1.77 | 19.3 | 6/6 | 83.9 | 0.83 | 2.2e-15 | 6/6 | 25.4 | 10 | 2.3e-12 |
|  | 30 | 4 | 1.6 | 37.4 | 4/4 | 50.5 | 1.6 | 4.7e-15 | 4/4 | 18.4 | 71 | 7.3e-9 |
|  | 50 | 4 | 1.31 | 30.9 | 4/4 | 93.9 | 3.2 | 4.2e-15 | 4/4 | 23.2 | 120 | 1.1e-7 |
|  | 75 | 3 | 1.8 | 51.8 | 3/3 | 112 | 11 | 5.4e-15 | 0/3 (3 budget) | 0.892 | 121 | 0.941 |
|  | 100 | 3 | 2.28 | 129 | 2/3 | 73.2 | 50 | 7.7e-15 | 0/3 (3 budget) | 0.0177 | 121 | 0.995 |
| Wilkinson | 5 | 2 | 630 | 1.6e4 | 2/2 | 94.3 | 1.4 | 7.0e-15 | 2/2 | 7.5e4 | 18 | 4.2e-9 |
|  | 10 | 2 | 2.3e6 | 2.9e11 | 2/2 | 51.5 | 2.7 | 3.3e-11 | 0/2 (2 budget) | 0.0142 | 120 | 4.59 |
|  | 15 | 2 | 1.1e10 | 3.2e18 | 2/2 | 41.2 | 9.8 | 1.1e-7 | 0/2 (2 budget) | 4.5e-14 | 120 | 20.5 |
|  | 20 | 2 | 5.4e13 | 3.0e21 | 0/2 | 6.4e-21 | 62 | – | 0/2 (2 budget) | 4.7e-27 | 120 | 25.5 |
| cluster | 5 | 6 | 1.2e6 | 8.8e6 | 6/6 | 9.2e12 | 0.37 | 1.9e-11 | 1/6 (5 budget) | 1.6e12 | 85 | 3.1e-4 |
|  | 10 | 6 | 2.2e6 | 1.2e8 | 6/6 | 9.1e13 | 0.81 | 7.8e-11 | 0/6 (6 budget) | 2.9e11 | 96 | 3.0e-3 |
|  | 15 | 6 | 5.7e6 | 1.6e9 | 6/6 | 1.6e14 | 0.6 | 1.3e-10 | 0/6 (6 budget) | 4.6e10 | 94 | 0.0141 |
|  | 20 | 6 | 1.2e6 | 4.9e9 | 6/6 | 4.1e16 | 0.99 | 3.5e-11 | 0/6 (6 budget) | 2.8e10 | 120 | 0.0276 |
|  | 30 | 4 | 2.5e8 | 1.1e13 | 3/4 | 4.3e18 | 4.5 | 4.9e-9 | 0/4 (4 budget) | 1.7e7 | 120 | 0.275 |
|  | 50 | 4 | 6.0e9 | 2.1e18 | 2/4 | 1.2e26 | 36 | – | 0/4 (4 budget) | 520 | 120 | 0.533 |
|  | 75 | 3 | 1.4e8 | 1.4e21 | 2/3 | 2.4e30 | 22 | 6.0e-6 | 0/3 (3 budget) | 3.4e-3 | 121 | 0.72 |
|  | 100 | 3 | 4.3e8 | 1.1e25 | 0/3 | 6.3e37 | 60 | – | 0/3 (3 budget) | 5.4e-3 | 121 | 0.692 |
| roots of unity | 5 | 2 | 0.4 | 1 | 2/2 | 65.3 | 0.53 | 2.2e-16 | 2/2 | 10.5 | 0.61 | 2.3e-13 |
|  | 10 | 2 | 0.2 | 1 | 2/2 | 151 | 1.2 | 3.3e-16 | 2/2 | 1350 | 3.8 | 1.6e-13 |
|  | 15 | 2 | 0.133 | 1 | 2/2 | 188 | 2 | 7.6e-16 | 2/2 | 1630 | 10 | 1.6e-13 |
|  | 20 | 2 | 0.1 | 1 | 2/2 | 464 | 5.6 | 7.9e-16 | 2/2 | 4.7e6 | 35 | 1.1e-13 |
|  | 30 | 2 | 0.0667 | 1 | 2/2 | 2.2e6 | 8.7 | 7.6e-16 | 2/2 | 5.4e9 | 89 | 1.2e-13 |
|  | 50 | 2 | 0.04 | 1 | 2/2 | 1.4e23 | 8.3 | 9.2e-16 | 0/2 (2 budget) | 1.7e9 | 120 | 0.895 |
|  | 75 | 2 | 0.0267 | 1 | 2/2 | 1.0e7 | 22 | 7.6e-16 | 0/2 (2 budget) | 47.5 | 121 | 0.997 |
|  | 100 | 2 | 0.02 | 1 | 0/2 | 1.1e6 | 61 | – | 0/2 (2 budget) | 12.1 | 120 | 0.941 |

Long-budget Vieta runs (random complex coefficients, same setup, up to 50 min):

| N | converged | network time t | wall s | max err |
|---|---|---|---|---|
| 75 | yes | 86.9 | 745 | 1.3e-11 |
| 100 | yes | 19.5 | 1289 | 5.0e-12 |

`numpy.roots` error against the exact roots, for comparison: Wilkinson 7.0e-14, 5.6e-11, 6.3e-7, 1.4e-3
at N = 5, 10, 15, 20; cluster 4.9e-11 at N = 5 rising to 0.27 at N = 100. The one-neuron network
matches or beats numpy.roots wherever it finishes.

One neuron, multi-start without deflation (random starts until every root is hit, cap 10N):

| Family | N | all roots found (polys) | starts used (median, cap 10N) | fraction of roots found |
|---|---|---|---|---|
| random complex | 5 | 6/6 | 28 | 1.00 |
|  | 10 | 4/6 | 56 | 1.00 |
|  | 15 | 5/6 | 102 | 1.00 |
|  | 20 | 3/6 | 162 | 0.97 |
|  | 30 | 1/4 | 300 | 0.97 |
| random real | 5 | 6/6 | 14 | 1.00 |
|  | 10 | 5/6 | 43 | 1.00 |
|  | 15 | 5/6 | 86 | 1.00 |
|  | 20 | 5/6 | 104 | 1.00 |
|  | 30 | 2/4 | 294 | 0.98 |
| Wilkinson | 5 | 1/2 | 38 | 0.90 |
|  | 10 | 1/2 | 86 | 0.95 |
|  | 15 | 1/2 | 146 | 0.97 |
|  | 20 | 0/2 | 33 | 0.38 |
| cluster | 5 | 5/6 | 10 | 1.00 |
|  | 10 | 3/6 | 90 | 0.95 |
|  | 15 | 5/6 | 120 | 1.00 |
|  | 20 | 4/6 | 150 | 1.00 |
|  | 30 | 1/4 | 238 | 0.97 |
| roots of unity | 5 | 2/2 | 10 | 1.00 |
|  | 10 | 2/2 | 22 | 1.00 |
|  | 15 | 2/2 | 75 | 1.00 |
|  | 20 | 2/2 | 53 | 1.00 |
|  | 30 | 2/2 | 140 | 1.00 |

![scaling](output/fig7_scaling.png)
![conditioning](output/fig8_scaling_conditioning.png)

## Preconditioned network, start design and ghost saddles

Scripts: [`cvhn_precond.py`](cvhn_precond.py) (same 138 polynomials and seeds as the scaling study,
about 1.5 h on 4 cores) and [`cvhn_ghosts.py`](cvhn_ghosts.py). Data: [`output/precond.json`](output/precond.json),
[`output/ghosts.json`](output/ghosts.json). Proofs: sections 8 to 10 of
[`proof/cvhn_convergence_proof.pdf`](proof/cvhn_convergence_proof.pdf).

**Networks compared** (all on the Vieta energy E = ½‖e(z) − c‖²):

- **grad**: the paper's network, dz/dt = −Jᴴf.
- **LM**: dz/dt = −(JᴴJ + μI)⁻¹Jᴴf with μ = (‖f‖/‖c‖)²‖J‖²_F. E is still a Lyapunov function
  (dE/dt = −gᴴ(JᴴJ + μI)⁻¹g, g = Jᴴf) with the same equilibria.
- **W** (the μ → 0 limit): dz_i/dt = −p(z_i) / (a_N ∏_{j≠i}(z_i − z_j)), the continuous-time
  Weierstrass / Durand–Kerner method. Each neuron needs only p at its own state and its distances to
  the other neurons: O(N²) per step, with no matrix to invert. Exact solution: f(z(t)) = f(z₀)e^{−t}, so
  E(t) = E₀e^{−2t} for every polynomial, and the neurons are the roots of p + e^{−t}(q₀ − p),
  q₀ = ∏(x − z₀ᵢ).

**Starts:** *disc* is uniform in |z| < ρ (the scaling study's starts). *Circle* puts the neurons
equally spaced on |z| = ρ, with an offset of π/(2N) (Aberth's choice). Here ρ = |a₀/a_N|^{1/N}.

### What we found

- **The Weierstrass network removes the bottleneck for well-conditioned polynomials.** It solved
  all 76 random polynomials up to N = 100, accurate to 1e-12 or better, in network time t ≈ 30 to 95 at
  every degree. Wall clock at N = 100 is 2.4 s, against a 120 s budget overrun for the paper's network,
  which needed 21 min in a long run. That is about 500 times faster.
- **It also handles conditioning the paper's network cannot.** Near-repeated clusters: all solved
  up to N = 15, against 0 of 6 for the gradient network from N = 10. Wilkinson N = 10: solved, against 0 of 2.
  The failures that remain (clusters at N ≥ 20, Wilkinson at N ≥ 15) are simulation-budget cut-offs;
  Wilkinson N ≥ 15 is also at the edge of double precision (numpy.roots is off by 6e-7 and 1.4e-3 there).
  Near-collisions along the homotopy make the ODE stiff to integrate, but they do not change the
  network time.
  One neuron with deflation is still the most robust on Wilkinson (solved up to N = 15) and on large clusters.
- **Circle starts fix the flat-region problem.** With circle starts the paper's gradient network solves
  z^N − 1 at every N up to 100, against 0 of 2 from N = 50 with disc starts, and it runs
  faster in wall clock (5 times at random N = 50, 70 times on z^N − 1 at N = 30). They do not help with ill-conditioning. For one neuron with deflation they
  barely change success or wall clock, but the network time grows to 10⁶ to 10¹⁶ for N ≥ 50, so disc
  starts are better there.
- **LM** works up to N = 50 on well-conditioned polynomials and on clusters up to N = 10 (6 of 6). Each step
  needs an O(N³) solve, so it hits the budget at N ≥ 75. It is mainly useful for the theory: it is the
  regularised network that is defined everywhere.
- **Ghosts (item 2):** 324 ghost equilibria found across N = 3 to 12 and 8 coincidence patterns, all strict
  saddles. The number of negative Hessian eigenvalues is always exactly Σ(m_a − 1), as predicted. For
  the 84 single-pair ghosts the Hessian eigenvalues on the pair's plane equal ±|γ| to 2e-10, as the
  proof gives. Proved: every ghost whose only coincidence is one pair is a strict saddle. If all
  ghosts are strict saddles, the network reaches the roots from almost every start. The case
  left open here (a degenerate saddle at a cluster of 3 or more neurons) is settled in the next section.
- A side observation: in full coordinates a ghost cannot even be held. The solver's rounding
  breaks the z₁ = z₂ symmetry at the 1e-16 level, and the neurons separate and run to the roots.
  Ghosts had to be found by integrating inside the stratum.

### Solved counts (same 138 polynomials)

grad, LM and W are the Vieta networks above; one = one neuron + deflation. Wall clock in seconds
(median). Budgets: grad 120 s, LM, W and one 60 s.

| Family | N | grad disc | grad circle | LM circle | W disc | W circle | one disc | one circle | wall: grad disc | wall: W circle |
|---|---|---|---|---|---|---|---|---|---|---|
| random complex | 5 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.29 | 0.044 |
|  | 10 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.67 | 0.07 |
|  | 15 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1.7 | 0.1 |
|  | 20 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 3.5 | 0.14 |
|  | 30 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 9.7 | 0.22 |
|  | 50 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 43 | 0.48 |
|  | 75 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 120 | 1.9 |
|  | 100 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 121 | 2.4 |
| random real | 5 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1.1 | 0.059 |
|  | 10 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 8 | 0.11 |
|  | 15 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 4.7 | 0.1 |
|  | 20 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 10 | 0.16 |
|  | 30 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 71 | 0.25 |
|  | 50 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 120 | 0.27 |
|  | 75 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 121 | 0.74 |
|  | 100 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | 2/3 | 3/3 | 121 | 0.8 |
| Wilkinson | 5 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 18 | 0.082 |
|  | 10 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 | 120 | 1 |
|  | 15 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 2/2 | 2/2 | 120 | 16 |
|  | 20 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 | 120 | 18 |
| cluster | 5 | 1/6 | 1/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 85 | 0.81 |
|  | 10 | 0/6 | 0/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 96 | 13 |
|  | 15 | 0/6 | 0/6 | 2/6 | 6/6 | 6/6 | 6/6 | 6/6 | 94 | 15 |
|  | 20 | 0/6 | 0/6 | 2/6 | 4/6 | 4/6 | 6/6 | 6/6 | 120 | 18 |
|  | 30 | 0/4 | 0/4 | 0/4 | 1/4 | 2/4 | 3/4 | 3/4 | 120 | 22 |
|  | 50 | 0/4 | 0/4 | 0/4 | 1/4 | 1/4 | 2/4 | 2/4 | 120 | 33 |
|  | 75 | 0/3 | 0/3 | 0/3 | 1/3 | 1/3 | 2/3 | 2/3 | 121 | 60 |
|  | 100 | 0/3 | 0/3 | 0/3 | 1/3 | 1/3 | 0/3 | 0/3 | 121 | 60 |
| roots of unity | 5 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.61 | 0.11 |
|  | 10 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 3.8 | 0.22 |
|  | 15 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 10 | 0.22 |
|  | 20 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 35 | 0.3 |
|  | 30 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 89 | 0.42 |
|  | 50 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 120 | 0.62 |
|  | 75 | 0/2 | 2/2 | 0/2 | 2/2 | 2/2 | 2/2 | 2/2 | 121 | 1 |
|  | 100 | 0/2 | 2/2 | 0/2 | 2/2 | 2/2 | 0/2 | 2/2 | 120 | 10 |

![precond](output/fig9_precond.png)
![precond time](output/fig10_precond_time.png)


## Remaining analyses: standard solvers, discrete time, noise, weight precision, degenerate ghosts

Script: [`cvhn_extras.py`](cvhn_extras.py) (`python3 cvhn_extras.py all`, about 10 min on 4 cores; needs
mpmath for the reference roots). Data: `output/extras_{compare,step,quant,noise,ghost}.json`.
Proofs: sections 8, 9 and 11 of [`proof/cvhn_convergence_proof.pdf`](proof/cvhn_convergence_proof.pdf).

### What we found

- **Standard solvers (item 6).** On the same 138 polynomials, judged by the same accuracy test
  against 60-digit reference roots: Aberth 138/138, Durand–Kerner 132, numpy.roots 129, Weierstrass
  network 123, one neuron + deflation 126, the paper's gradient network 77. Aberth is the only method
  that solves every polynomial, including the N = 100 clusters, where numpy.roots (companion-matrix
  eigenvalues) fails from N = 50 and Durand–Kerner overflows at N ≥ 75. At N = 100 Aberth takes about 6 ms;
  the Weierstrass network takes 1 to 10 s *to simulate*. That wall-clock gap says nothing about analog
  hardware, where the network time (t ≈ 30 to 95, independent of N) is what counts. The networks are
  not a better way to find roots on a CPU; their case is parallel analog hardware.
- **Discrete time (item 4).** Proved and checked:
  - gradient network: stable iff h < 2/σ_max(J)², sharp in all 14 tested cases (0.9 × bound contracts, 1.1 × does not);
    it then needs about ½·cond(J)²·ln(1/ε) steps, which is the conditioning bottleneck again;
  - Weierstrass network: linearisation (1 − h)I for *every* polynomial, so stable iff 0 < h < 2, quadratic at
    h = 1 (Durand–Kerner). From circle starts it converged in 42/42 cases at h = 0.5, 41/42 at h = 1 and 1.5,
    39/42 at h = 1.9, 0/42 at h = 2.1, with the fewest iterations at h = 1. One random real N = 100 case
    blew up in the first steps for h ≥ 1: the step result is local, not global. Global convergence
    cannot be proved because it is false: Reinke, Schleicher and Stoll (Math. Comp. 2023,
    [arXiv:2004.04777](https://arxiv.org/abs/2004.04777)) showed that the Weierstrass iteration has
    attracting period-4 cycles for open sets of polynomials (for example near z³ + z + 180);
  - one neuron: h < 2/max|p′(r)|², which is as small as 1e-150 at N = 20 to 100. A fixed-step one-neuron
    network is impractical; it needs the Newton-time rescaling we used in the simulations.
- **Analog noise (item 5).** With white noise σ on the state, the error near the roots settles at
  σ√(N/2) for the Weierstrass network, for any polynomial, and at σ·√(½ tr (JᴴJ)⁻¹) for the gradient
  network, which reaches 10⁶ to 10²¹ σ on the clustered polynomials. Euler–Maruyama runs agree within
  10 % (one exception: a cluster at σ = 1e-3, where the noise is as large as the root spacing).
- **Weight precision (item 5).** Every network converges to the roots of the *stored* polynomial, so
  b-bit weights move each root by about κ·2^-b whatever the dynamics. Measured error / (κ·2^-b): median 0.14,
  max 0.40 on random polynomials. Random polynomials need about 24 bits for 1e-6 accuracy; Wilkinson
  N ≥ 15 and most clusters do not reach it even at 32 bits. Preconditioning removes conditioning
  from the dynamics and from state noise, but not from the weights: precision is the hardware limit.
- **Degenerate ghosts (the open case).** They exist: a triple cluster with β₂ = 0 can be built on
  purpose (N = 5, 6, 8; gradient 1e-15, β₃ = 0.01 to 0.07, Hessian with 4 zero and no negative eigenvalues).
  New theorem: the polynomials that have one form a set of measure zero (a dimension count:
  N − s complex parameters map onto the N coefficients). So for almost every polynomial, almost every start
  reaches the roots: this is now proved, not conditional. At the built examples, 1350 starts at distances
  0.01, 0.1 and 1 all reached the roots, none the ghost. Second new theorem (Theorem 19 of the proof
  note): a degenerate ghost whose clusters all have odd size (3, 5, 7, ...), with β₃ ≠ 0 and a nonsingular
  Hessian along the stratum, attracts only a measure-zero set of starts. The proof uses a centre
  manifold and a blow-up. The key facts: the real part of a holomorphic cubic has no positive local
  minimum on the sphere (rotate the phase), and for odd cluster sizes the cubic has no flat directions.
- **Even-size clusters are the remaining open case** (stated as a conjecture in the note). For a
  cluster of 4 the cubic is flat exactly along v = α(1, 1, −1, −1), the directions in which the cluster
  splits into two coincident pairs. Evidence: degenerate ghosts built with a 4-neuron cluster (N = 6, 8),
  a 5-neuron cluster and two triple clusters, 600 starts each at distances 0.001 to 1: 0 of 3000 reached
  the ghost. 200 starts placed on the flat directions themselves (plus perturbations of 1e-8 and
  1e-5) all reached the roots too. Data: `output/extras_ghost2.json`, `output/extras_ghost2_flat.json`.

### Solved counts (same 138 polynomials)

Median wall clock in seconds for numpy, Aberth and the W network (ODE simulation).

| Family | N | numpy.roots | Aberth | Durand–Kerner | W network | one neuron | grad network | wall numpy | wall Aberth | wall W |
|---|---|---|---|---|---|---|---|---|---|---|
| random complex | 5 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.0009 | 0.0004 | 0.044 |
|  | 10 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.0002 | 0.0005 | 0.07 |
|  | 15 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.0002 | 0.0007 | 0.1 |
|  | 20 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.0004 | 0.0006 | 0.14 |
|  | 30 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 0.0006 | 0.001 | 0.22 |
|  | 50 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 0.002 | 0.002 | 0.48 |
|  | 75 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 0/3 | 0.004 | 0.005 | 1.9 |
|  | 100 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 0/3 | 0.01 | 0.006 | 2.4 |
| random real | 5 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.0001 | 0.0004 | 0.059 |
|  | 10 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.0002 | 0.0006 | 0.11 |
|  | 15 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.0003 | 0.0008 | 0.1 |
|  | 20 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0.0004 | 0.001 | 0.16 |
|  | 30 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 0.0006 | 0.001 | 0.25 |
|  | 50 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 | 0.002 | 0.002 | 0.27 |
|  | 75 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 0/3 | 0.004 | 0.005 | 0.74 |
|  | 100 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 | 0/3 | 0.01 | 0.006 | 0.8 |
| Wilkinson | 5 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.0002 | 0.0007 | 0.082 |
|  | 10 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0.0002 | 0.2 | 1 |
|  | 15 | 2/2 | 2/2 | 2/2 | 0/2 | 2/2 | 0/2 | 0.0002 | 0.3 | 16 |
|  | 20 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0/2 | 0.0004 | 0.6 | 18 |
| cluster | 5 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1/6 | 0.0002 | 0.1 | 0.81 |
|  | 10 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0/6 | 0.0002 | 0.2 | 13 |
|  | 15 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0/6 | 0.0003 | 0.2 | 15 |
|  | 20 | 6/6 | 6/6 | 6/6 | 4/6 | 6/6 | 0/6 | 0.0003 | 0.2 | 18 |
|  | 30 | 4/4 | 4/4 | 4/4 | 2/4 | 3/4 | 0/4 | 0.0007 | 0.4 | 22 |
|  | 50 | 1/4 | 4/4 | 4/4 | 1/4 | 2/4 | 0/4 | 0.002 | 0.6 | 33 |
|  | 75 | 0/3 | 3/3 | 0/3 | 1/3 | 2/3 | 0/3 | 0.004 | 0.9 | 60 |
|  | 100 | 0/3 | 3/3 | 0/3 | 1/3 | 0/3 | 0/3 | 0.01 | 1 | 60 |
| roots of unity | 5 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.0001 | 0.0003 | 0.11 |
|  | 10 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.0002 | 0.0004 | 0.22 |
|  | 15 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.0003 | 0.0004 | 0.22 |
|  | 20 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.0003 | 0.0006 | 0.3 |
|  | 30 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0.003 | 0.0008 | 0.42 |
|  | 50 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0.002 | 0.001 | 0.62 |
|  | 75 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0.003 | 0.002 | 1 |
|  | 100 | 2/2 | 2/2 | 2/2 | 2/2 | 0/2 | 0/2 | 0.02 | 0.002 | 10 |

![compare](output/fig11_compare.png)
![step](output/fig12_step.png)
![quant](output/fig13_quant.png)
![noise](output/fig14_noise.png)


## General square holomorphic systems (11 December 2026)

Script: [`cvhn_general.py`](cvhn_general.py) (about 2 min). Data: `output/general.json`. Proofs: Section 12 of
[`proof/cvhn_convergence_proof.pdf`](proof/cvhn_convergence_proof.pdf).

The ghost results are not special to the Vieta network. For any square system F(z) = c of holomorphic
equations, gradient descent on ½‖F − c‖² behaves the same way:

- **Theorem 30.** At a false equilibrium, the Hessian along ker J is the real part of the complex
  quadratic form fᴴD²F[w, w]. The real part of a nonzero complex quadratic form always takes both signs,
  so the equilibrium is a strict saddle unless that form vanishes.
- **Theorems 32 and 33, Proposition 34.** For almost every square polynomial system of degree ≥ 2,
  every false equilibrium is a strict saddle, and gradient flow reaches a solution from almost every
  start. The Vieta map is a special case, so Theorem 17 follows.
- **Conjecture 36.** The same holds for every proper holomorphic system and every right-hand side.
- **Numerics.** On 30 random complex systems (n = 2 to 4, degree 2 and 3), we found 670 false
  equilibria, and all of them are strict saddles. From 640 random starts, all 640 complex runs reached a
  solution. On real versions of the same systems (real variables, with a real solution guaranteed),
  only 414 of 640 did, and 154 stopped at spurious local minima. Holomorphy is what removes the spurious
  minima.

## Sensitivity to initial conditions (11 December 2026)

Script: [`cvhn_sensitivity.py`](cvhn_sensitivity.py) (about 15 min on 4 cores). Data: `output/sensitivity.json`.

The test: pick a random start x and a random direction u, and ask whether x and x + εu end at different
answers (a different root, or a different assignment of neurons to roots). If the fraction f(ε) of such
starts scales like ε^α, then α = 1 means smooth basin boundaries and α < 1 means fractal ones.

| System | Continuous network | Discrete method |
|---|---|---|
| one neuron, degree 6 (8000 starts) | α = 1.19 | Newton: α = 0.49 |
| Vieta network, N = 4 (2000 starts) | α = 1.09 | Durand–Kerner: α = 0.74 |
| 2 × 2 system, degree 3 (3000 starts) | α = 1.10 | Newton: α = 0.58 |

- The continuous networks have smooth basin boundaries (α ≈ 1; the small excess comes from low counts
  at small ε). At ε = 10⁻³ only about 0.1 % of starts change their answer.
- The discrete methods have fractal boundaries. At ε = 10⁻³, 0.5 to 1.6 % of starts change their answer,
  5 to 30 times more.
- Proved (paper, Proposition 9.1): for one neuron the boundary is a finite union of analytic arcs, so
  α = 1 exactly. Near a simple root, nearby starts converge together at rate e^(−σ_min(J)² t).
- No start failed to reach a solution with any method.

![sensitivity](output/fig15_sensitivity.png)

## Matrix inversion from eigenvalues

`matrix_inverse_eig.py`. A is invertible iff no eigenvalue is zero. The eigenvalues give the characteristic
polynomial through the Vieta map, and Cayley-Hamilton gives A^-1 = -(A^{n-1} + a1 A^{n-2} + ... + a_{n-1} I)/a_n.
Median residual ||XA - I|| over 10 random complex matrices: n = 10: 2e-12, n = 20: 2e-9, n = 40: 2e-3
(eigenvector route V Λ^-1 V^-1 and LU stay below 2e-13). Exact on a 3x3 Jordan block, where V Λ^-1 V^-1 has error 0.71.
Fine for small n; numerically unstable for larger n. Paper Section "Application: inverting a matrix from its eigenvalues".

### Matrix inversion with a complex Hopfield network

`cvhn_matrix_inverse.py`. Eigenvalue network: neurons z, energy 1/2 sum_k |sum_i z_i^k - tr(A^k)|^2 (solutions = eigenvalues,
Newton's identities), then Vieta map + Cayley-Hamilton. 30 random complex matrices, n = 3..10, 10 starts each, budget t = 2000:
270/300 runs found all eigenvalues (200/200 for n <= 6); the 30 unfinished runs come from 3 matrices with close eigenvalues
(sigma_min(J) = 0.03-0.08, so t ~ 30/sigma^2 exceeds the budget); Newton polish recovered 24 of them. Inverse residual
1e-15 to 3e-13. Singular matrix: eigenvalue 2e-15 found, flagged singular; direct network dX/dt = -A^H(AX - I) gives the
pseudoinverse (2e-10). Repeated eigenvalue (Jordan block): eigenvalue network slow, eigenvalues to 7e-3, inverse residual
2e-4; direct network fine. Direct network time ln(1e10)/sigma_min(A)^2 = 200 to 62,000.
