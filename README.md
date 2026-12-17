# Root finding with a complex-valued Hopfield network

A single Python script that simulates a complex-valued Hopfield network (CVHN) used as a
polynomial root finder, and checks every root it returns against `numpy.roots`.

It reproduces:

1. **Section 4 of "Complex-Valued Hopfield Networks: Theory and Applications"**: the
   squared-residual energy with W = AᴴA and θ = Aᴴb, the one-neuron runs, and the 3-neuron
   Vieta network on p(z) = z³ − 2z² + 4z − 8 = (z − 2)(z² + 4).
2. **The numerical claims of "New Section: When Can a Complex-Valued Hopfield Network Get Stuck?"**:
   the Mishra–Kalra cubic, ghost false roots of (z − 2)(z² + λ), the slowdown table, the
   trap-test table, the step-size / period-2 table, and the no-Hopf eigenvalue check.

3. **A scaling study** (`cvhn_scaling.py`): 138 polynomials of degree 5 to 100 (random complex,
   random real, Wilkinson, clustered roots, z^N − 1), comparing one neuron with deflation against
   the N-neuron Vieta network on success rate, network time, wall-clock time, accuracy and
   conditioning. See [the scaling section of `results.md`](results.md#scaling-to-bigger-polynomials-n--5-to-100).

4. **A convergence proof** ([`proof/cvhn_convergence_proof.pdf`](proof/cvhn_convergence_proof.pdf),
   LaTeX source alongside): Lyapunov analysis in the complex domain (Wirtinger calculus). The energy
   decreases, every trajectory converges to one equilibrium, only roots are stable, and one neuron
   reaches a root from almost every start; numerical checks in `proof/convergence_checks.py`.

5. **A preconditioned network and ghost analysis** (`cvhn_precond.py`, `cvhn_ghosts.py`): the
   continuous Weierstrass (Durand–Kerner) network, the μ → 0 limit of a Levenberg–Marquardt Hopfield
   network, against the paper's gradient network, with disc and circle starts, on the same 138 polynomials;
   and a search for ghost equilibria of the Vieta network (all strict saddles).
   See [the section in `results.md`](results.md#preconditioned-network-start-design-and-ghost-saddles).

6. **Remaining analyses** (`cvhn_extras.py`): comparison with numpy.roots, Aberth and Durand–Kerner;
   the largest stable step of the discrete networks; analog noise floors; weight (coefficient)
   precision; and degenerate "monkey-saddle" ghosts, which exist but only for a measure-zero set of
   polynomials. See [the section in `results.md`](results.md#remaining-analyses-standard-solvers-discrete-time-noise-weight-precision-degenerate-ghosts).

**Paper draft:** [`paper/paper.pdf`](paper/paper.pdf) (LaTeX source [`paper/paper.tex`](paper/paper.tex);
figures redrawn by `paper/make_figures.py`). Appendices A and B are reproduced by
`python3 cvhn_appendix.py` (a few minutes; raw results in `output/appendix.json`).

**What is new and what is not:** see [`NOVELTY.md`](NOVELTY.md), a check of each result against the
literature, with corrections to earlier summaries.

The papers themselves are not included in this repository.

A summary of the numbers is in [`results.md`](results.md), and a full write-up is in
[`report/cvhn_rootfinding_report.pdf`](report/cvhn_rootfinding_report.pdf)
(LaTeX source: [`report/cvhn_rootfinding_report.tex`](report/cvhn_rootfinding_report.tex)).

## Quick start

Needs Python 3.9 or newer.

```bash
git clone https://github.com/reporter6320/cvhn-hopfield-rootfinding.git
cd cvhn-hopfield-rootfinding
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python3 cvhn_rootfinding.py --quick --out my_run    # about 2 minutes, fewer random trials
python3 cvhn_rootfinding.py --out my_run            # full run, about 9 minutes
```

Options:

| Flag | Default | Meaning |
|---|---|---|
| `--out DIR` | `output` | where figures and `results.json` are written |
| `--quick` | off | fewer random runs in the trap tests and the no-Hopf check |
| `--seed N` | `2026` | random seed (the committed results use 2026) |

The script prints the time for each of the 7 experiments and then all results as JSON.

Scaling study (separate script, about 45 minutes on 4 cores):

```bash
python3 cvhn_scaling.py --out my_run              # full study, 138 polynomials
python3 cvhn_scaling.py --quick --out my_run      # 2 polynomials per row, shorter budgets
python3 cvhn_scaling.py --long 75 77 1500         # one Vieta run, N = 75, seed 77, 1500 s budget
python3 cvhn_scaling.py --replot --out my_run     # redraw the figures from my_run/scaling.json
python3 cvhn_precond.py --out my_run              # needs my_run/scaling.json; about 1.5 h on 4 cores
python3 cvhn_ghosts.py --out my_run               # about 10 min
python3 cvhn_extras.py all --out my_run           # about 10 min; needs mpmath
python3 cvhn_extras.py figs --out my_run          # redraw fig11 to fig14 from the JSON
```
Running with `--out output` overwrites the reference results committed in `output/`;
use another folder (for example `my_run`) to compare your run against them.

## Model

- A system of polynomial equations is written as f(z) = A φ(z) − b, where φ(z) is a vector of
  monomials. Energy E = ½‖f‖² = ½ φᴴWφ − Re(φᴴθ) + c, with **W = AᴴA** (Hermitian) and **θ = Aᴴb**.
- Continuous dynamics dz/dt = −η Jᴴ f = −η J_φᴴ (Wφ − θ), with η = τ = 1.
  For one neuron this is dz/dt = −conj(p′(z)) p(z).
- Vieta network: N neurons, E = ½ Σ |e_k(z) − c_k|², where e_k are the elementary symmetric
  polynomials and c_k = (−1)ᵏ a_{N−k}/a_N. At E = 0 the neurons are the N roots.
- Integrated with SciPy LSODA (rtol 1e-10). A run stops when |p| < 1e-8.

## What each experiment and figure shows

| # | Experiment | Figure | What it shows |
|---|---|---|---|
| 1 | One neuron on (z − 2)(z² + 4) | [`fig1_single_neuron.png`](output/fig1_single_neuron.png) | Trajectories from the paper's three starts reach 2, 2i and −2i; energy decays to 0. |
| 1 | Basins of attraction | [`fig2_basins.png`](output/fig2_basins.png) | Which root each start point in the complex plane flows to. |
| 2 | Vieta network, 3 neurons | [`fig3_vieta.png`](output/fig3_vieta.png) | All three roots found at once from one random start (error ~1e-12), also with a bounded split-tanh activation. |
| 3 | Mishra–Kalra cubic x³ − 6x² + 11x − 2 | [`fig4_mishra_kalra_real_line.png`](output/fig4_mishra_kalra_real_line.png) | The real-valued network gets stuck at false minima (including one at x ≈ 2.5774); the complex network finds all three roots. |
| 4 | Ghosts and slowdown, (z − 2)(z² + λ) | [`fig5_slowdown.png`](output/fig5_slowdown.png) | Real network stops at a ghost near 0; the complex network escapes but slows as λ → 0. Compares measured times with ln(1e8)/(16λ) and a refined estimate. Repeated root: distance ∝ t^−1/2. |
| 5 | Trap tests | (table in `results.json`) | Random Vieta and two-equation systems: how many runs end away from a solution, with real vs complex starts, plus degenerate and saddle cases. |
| 6 | Step size of the discrete network | [`fig6_step_size_bifurcation.png`](output/fig6_step_size_bifurcation.png) | Convergence below 2/L; period-2 cycles appear just above 2/\|p′(2)\|². |
| 7 | No Hopf bifurcation | (numbers in `results.json`) | For random Hermitian W the Jacobian has only real eigenvalues; a non-Hermitian W gives complex pairs. |
| 8 | Scaling, N = 5 to 100 (`cvhn_scaling.py`) | [`fig7_scaling.png`](output/fig7_scaling.png), [`fig8_scaling_conditioning.png`](output/fig8_scaling_conditioning.png) | Success rate, wall clock, accuracy and network time against degree for one neuron + deflation and the Vieta network; integration time follows 30/(slowest local rate); Vieta Jacobian conditioning vs root conditioning. |
| 9 | Preconditioned network (`cvhn_precond.py`) | [`fig9_precond.png`](output/fig9_precond.png), [`fig10_precond_time.png`](output/fig10_precond_time.png) | Weierstrass / LM networks and circle starts against the paper's network on the 138 polynomials. |
| 10 | Ghost equilibria (`cvhn_ghosts.py`) | (data in `ghosts.json`) | 324 ghosts, all strict saddles; Hessian matches the proof. |
| 11 | Standard solvers (`cvhn_extras.py compare`) | [`fig11_compare.png`](output/fig11_compare.png) | numpy.roots, Aberth, Durand–Kerner against the networks on the 138 polynomials. |
| 12 | Discrete step size (`cvhn_extras.py step`) | [`fig12_step.png`](output/fig12_step.png) | Largest stable step: 2/σ_max² (gradient), 2/max\|p′\|² (one neuron), 0 < h < 2 (Weierstrass). |
| 13 | Weight precision (`cvhn_extras.py quant`) | [`fig13_quant.png`](output/fig13_quant.png) | Root error against coefficient bits; follows κ·2^-b. |
| 14 | Analog noise (`cvhn_extras.py noise`) | [`fig14_noise.png`](output/fig14_noise.png) | Noise floor σ√(N/2) for the Weierstrass network vs σ√(½tr(JᴴJ)⁻¹) for the gradient network; simulation agrees. |
| 15 | Degenerate ghosts (`cvhn_extras.py ghost`) | (data in `extras_ghost.json`) | Explicit monkey-saddle ghosts; none of 1350 starts converge to one. |

## Files

```
cvhn_rootfinding.py   the simulation (all 7 experiments)
cvhn_scaling.py       scaling study, degrees 5 to 100 (imports nothing from the first script)
cvhn_precond.py       preconditioned / Weierstrass network and circle starts (uses cvhn_scaling.py)
cvhn_ghosts.py        ghost equilibria of the Vieta network and their Hessians
cvhn_extras.py        solver comparison, discrete step size, noise, weight precision, degenerate ghosts
cvhn_general.py       general square holomorphic systems: ghost Hessians, complex vs real gradient descent
cvhn_sensitivity.py   sensitivity to initial conditions: uncertainty exponents, flows vs discrete methods
cvhn_matrix_inverse.py, matrix_inverse_eig.py
                      matrix inversion through eigenvalues (paper, Section 10)
cvhn_appendix.py      paper Appendices A and B: six worked examples in complex vs real variables,
                      and failure probes (oscillation, slowdown, traps); writes output/appendix.json
paper/                paper draft (LaTeX + PDF) and its figures
requirements.txt      numpy, scipy, matplotlib
results.md            results tables, compared with the values in the papers
output/               reference run: 8 figures, results.json (seed 2026, full run),
                      scaling.json and scaling_long.json (scaling study),
                      precond.json, ghosts.json, fig9, fig10 (preconditioned network),
                      extras_*.json, fig11 to fig14 (remaining analyses)
report/               write-up in LaTeX and PDF
proof/                convergence proof (LaTeX + PDF) and its numerical checks
```

To rebuild the PDF: `cd report && pdflatex cvhn_rootfinding_report.tex`
(figures are read from `../output/`).
