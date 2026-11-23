"""Sanity check: sample sessions from a known 2-state HMM, fit with the solver, evaluate."""
import itertools
import numpy as np
from solver.data_processor import Observations
from solver.algorithm_solver import AlgorithmSolver, Result
from solver.evaluator import Evaluator, roc_auc_binary

rng = np.random.default_rng(1)
A = np.array([[0.95, 0.05], [0.10, 0.90]])
B = np.array([[0.85, 0.10, 0.04, 0.01], [0.05, 0.15, 0.30, 0.50]])
pi = np.array([0.5, 0.5])


def sample(T):
    s, out = rng.choice(2, p=pi), []
    for _ in range(T):
        out.append(int(rng.choice(4, p=B[s])))
        s = rng.choice(2, p=A[s])
    return Observations(out, 4, None, {"user_id": 0})


sessions = [sample(40) for _ in range(30)]
ev = Evaluator()


def fit(n, train, iters=60, restarts=3):
    """AlgorithmSolver.solve() is ONE EM step with no restarts, so iterate it (feeding each Result back in)
    and keep the best of a few random starts, since EM can get stuck in poor local optima."""
    best = None
    for seed in range(restarts):
        solver, result = AlgorithmSolver(n=n, seed=seed), None
        for _ in range(iters):
            result = solver.solve(train, result)
        if best is None or ev.log_likelihood(train, result) > ev.log_likelihood(train, best):
            best = result
    return best


# 1. forward LL matches brute-force enumeration over all state paths
tiny = Observations([0, 2, 3, 1], 4, None, {})
truth = Result(A, B, pi)
brute = sum(
    np.prod([pi[p[0]] * B[p[0], tiny.observations[0]]] + [A[p[t-1], p[t]] * B[p[t], tiny.observations[t]] for t in range(1, 4)])
    for p in itertools.product(range(2), repeat=4)
)
assert np.isclose(ev.log_likelihood(tiny, truth), np.log(brute)), "forward LL wrong"

# 2. AUC sanity
assert roc_auc_binary(np.array([0, 0, 1, 1]), np.array([.1, .4, .35, .8])) == 0.75
assert roc_auc_binary(np.array([0, 1, 0, 1]), np.array([.5, .5, .5, .5])) == 0.5

# 3. true model vs fitted vs wrong-size models
print("=== TRUE model, all data"); print(ev.evaluate_full(sessions, truth).summary())
fit_res = fit(2, sessions[:20])
print("\n=== FITTED n=2, held-out sessions"); print(ev.evaluate_full(sessions[20:], fit_res, train=sessions[:20]).summary())

print("\n=== ablation (n=1..4)")
table = ev.compare_models(sessions, {f"n={n}": (lambda tr, n=n: fit(n, tr)) for n in (1, 2, 3, 4)}, k=5)
for r in table:
    print(f"{r['name']}: params {r['n_params']:3d}  train LL/sym {r['train_ll_per_symbol']:.4f}  "
          f"heldout {r['heldout_ll_per_symbol']:.4f} ± {r['heldout_ll_std']:.4f}  AIC {r['aic']:.1f}  BIC {r['bic']:.1f}")
assert min(table, key=lambda r: r["bic"])["name"] in ("n=2", "n=3"), "BIC should not pick n=1"
print("\nOK")
