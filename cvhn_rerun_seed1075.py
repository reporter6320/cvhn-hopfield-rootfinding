"""Rerun of the one polynomial that one neuron + deflation missed in the scaling study
(random real, N = 100, seed 1075), alone on the machine, with the original 60 s budget and with 300 s."""
import sys, json, numpy as np
import os; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cvhn_scaling as S
seed, N = 1075, 100
rng = np.random.default_rng(seed)
a, exact = S.make_poly("random real", N, rng); a = a / a[0]
ref = np.roots(a); kappa = S.root_conditions(a, ref); tol = np.maximum(1e-6, 1e3 * S.EPS * kappa)
rho = float(abs(a[-1]) ** (1.0 / N))
starts = rho * np.sqrt(rng.uniform(size=N)) * np.exp(2j * np.pi * rng.uniform(size=N))
out = {}
for W in (60, 300):
    d = S.run_one_neuron_deflation(a, starts.copy(), wall_total=W)
    if d["n_found"] == N:
        err = S.match_err(d["roots"], ref); ok = bool(np.all(err <= tol)); me = float(err.max())
    else:
        ok, me = False, float("inf")
    out[W] = dict(n_found=d["n_found"], success=ok, max_err=me, wall=d["wall"], t=float(d["t"]), restarts=d["restarts"])
    print(W, out[W], flush=True)
json.dump(out, open(os.path.join(HERE, 'output', 'rerun_random_real_N100_seed1075.json'), 'w'), indent=1)
