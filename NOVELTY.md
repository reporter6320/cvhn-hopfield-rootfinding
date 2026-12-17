# What is new here, and what is not

This page is a check, made on 11 December 2026, of each result in this repository against the
literature. "No prior work found" means that targeted searches (web, arXiv, Crossref, Semantic
Scholar) found nothing. It does not prove the result is new: a specialist should still look,
especially in the dynamical-systems literature on Durand–Kerner and Newton flows.

The proofs and code were developed with the help of an AI assistant (Claude, Anthropic) and
checked numerically. The two main theorems (17 and 19 of the proof note) need checking by an expert
before they are submitted anywhere.

## Probably new (no prior work found)

| Result | Where | Notes |
|---|---|---|
| Ghosts of the Vieta energy E = ½‖e(z) − c‖²: they lie only on the diagonals, the Hessian is block diagonal, the in-cluster eigenvalues are ±\|β₂\| with exactly Σ(m_a − 1) negative ones, and a single pair always gives a strict saddle | Proof note, Section 8 (Theorem 16); checked on 324 ghosts | The tools (Schur's lemma, the resultant) are standard; the classification of this energy's critical points was not found anywhere. |
| Degenerate ("monkey-saddle") ghosts exist, with an explicit construction, but only for a measure-zero set of polynomials | Theorem 17 | Dimension count; built examples for N = 5 to 8. |
| Degenerate ghosts made of clusters of odd size attract only a measure-zero set of starts | Theorem 19 | Centre manifold, stable fibres, blow-up. The key step is that the real part of a holomorphic cubic has no positive local minimum on the sphere, and for odd clusters it has no flat directions. It relies on a cited C¹ stable-foliation result (Fenichel; Hirsch–Pugh–Shub) whose hypotheses an expert should confirm. |
| Conjecture: no ghost attracts a set of positive measure, for every polynomial | Conjecture 22 | Open for clusters of even size. Evidence: 0 of 4,550 starts near degenerate ghosts converged to them, including 200 on the directions where the proof fails. |
| Corrections to the draft "When can a CVHN get stuck?" | `results.md` | A second false minimum of the Mishra–Kalra cubic at x ≈ 2.5774 (a local minimum of p², since p·p″ > 0 there), and a slowdown estimate ln(4λ/10⁻⁸)/(16λ) that fits all three λ values. |
| Scaling study of the CVHN root finder, degree 5 to 100, 138 polynomials | `results.md` | An empirical result about these networks; no comparable study was found. |

## New in the general section (Section 12 of the proof note), 11 December 2026

| Result | Where | Notes |
|---|---|---|
| For any square holomorphic system F(z) = c, a false equilibrium of ½‖F − c‖² has at least ρ negative Hessian eigenvalues, where ρ is the complex rank of Q_f(w) = fᴴD²F[w, w] on ker J. So it is a strict saddle unless that form vanishes | Theorem 30 | Three-line proof (Taylor, Takagi, Courant–Fischer). Closest prior work: X. Liu, [arXiv:2103.07287](https://arxiv.org/abs/2103.07287), shows that complex weights turn spurious minima into saddles for shallow quadratic networks. We found no general statement. |
| For "tame" proper F and almost every c, every false equilibrium is a strict saddle, and gradient flow reaches a solution from almost every start | Theorems 32, 33 (Proposition 34) | Tameness is a dimension condition on the singular set; it holds for the Vieta map (so Theorem 17 is a special case) and for almost every polynomial system of degree ≥ 2 (Thom–Boardman transversality). |
| Conjecture: for every proper holomorphic F and every c, false equilibria attract a null set | Conjecture 36 | Proved for n = 1, for tame F with generic c, and for odd-cluster Vieta ghosts. |
| Numerical contrast between complex and real variables | `cvhn_general.py` | 640 of 640 complex runs reached a solution; on real versions of the same systems, 414 of 640 did, and 154 stopped at spurious minima. |

The blow-up idea in Theorem 19 was published by Achour, Hryniewicz and Westdickenberg
([arXiv:2511.23268](https://arxiv.org/abs/2511.23268), 2025) and should be cited. Their theorem does not
apply directly to our degenerate ghosts, because there the leading jet of the energy is a positive
semidefinite Hessian; we apply the idea to the flow on the centre manifold instead.

## Sensitivity to initial conditions

That continuous Newton-type flows have smooth basin boundaries while discrete Newton has fractal ones
(Julia sets) is known qualitatively (Shub–Tischler–Williams 1988; Hubbard–Schleicher–Sutherland 2001).
Here it is quantified with uncertainty exponents (Grebogi et al. 1983) for the CVHN networks and the
Durand–Kerner iteration (`cvhn_sensitivity.py`), and α = 1 is proved for one neuron. This is a
useful observation, not a new theorem.

## Known: the method is standard; applying it to this network may still be worth a remark

| Result | Prior work |
|---|---|
| Lyapunov function, convergence to a single equilibrium (Łojasiewicz), only roots are stable, almost every start avoids strict saddles | Łojasiewicz; Absil, Mahony and Andrews (2005); Absil and Kurdyka (2006); Lee et al. and Panageas and Piliouras (2017). Applying them to the CVHN is new to the draft, not to mathematics. |
| One neuron: the exact formula p(z(t)) = p(z₀)e^{−S(t)}, and convergence from almost every start | This is the continuous Newton flow up to a change of time; see Shub, Tischler and Williams, "The Newtonian graph of a complex polynomial" (SIAM J. Math. Anal. 1988), and Jongen, Jonker and Twilt (continuous desingularised Newton method). |
| Discrete step size, analog noise floor and weight-precision bound | Standard linearisation arguments (stability of a linear iteration, the Ornstein–Uhlenbeck/Lyapunov equation, first-order root perturbation in the style of Wilkinson). The specific comparison between the two networks is ours. |

## Known

| Result | Prior work |
|---|---|
| J⁻¹f is the Weierstrass correction (Durand–Kerner is Newton's method on the Vieta system), and det J = ±Vandermonde | Kerner (1966); classical. |
| The continuous Weierstrass network and its exponential decay f(t) = f₀e^{−t} | The decay holds for any continuous Newton flow. A continuous-time all-roots algorithm built on this system is in Menini, Possieri and Tornambè, *Automatica* 2021 ([doi:10.1016/j.automatica.2021.109681](https://doi.org/10.1016/j.automatica.2021.109681)). We could not read the full text; it should be checked. The "500× faster than the gradient network" comparison is ours. |
| The discrete Weierstrass iteration does not always converge | Reinke, Schleicher and Stoll, *Math. Comp.* 2023 ([arXiv:2004.04777](https://arxiv.org/abs/2004.04777)). |
| Circle starts, Aberth's method, Leja ordering | Aberth (1973); Leja ordering is standard for evaluating products stably. |
| Earlier neural-network root finders | D.-S. Huang and coauthors (constrained-learning neural root finders, root moments, 2000s), which should be cited as related work. |

## Corrections to earlier summaries

- In the scaling run, one neuron with deflation solved 75 of 76 random polynomials up to degree 100;
  one random real polynomial of degree 100 (seed 1075) hit its time budget with 99 of 100 roots.
  Rerun alone with the same 60 s budget it finds all 100 roots in 8.7 s, with error 5.9e-15
  (`cvhn_rerun_seed1075.py`, `output/rerun_random_real_N100_seed1075.json`). The miss was CPU
  contention from running 4 jobs in parallel, not a failure of the method, so all 76 are solved.
- On a CPU, Aberth's method is about 100 to 1000 times faster than simulating the Weierstrass
  network, not "about 1000 times".
- The degenerate-ghost basin tests total 4,550 starts: 1,350 for triple clusters, 3,000 for the
  other cases and 200 on the flat directions.
