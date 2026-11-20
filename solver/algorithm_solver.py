# The algorithm Solver, will take a set of observations, and a prospective model size n and return the final State transition matrix (nxn), and observation matrix (nxd)
from solver.data_processor import Observations
from dataclasses import dataclass
import numpy as np
from typing import Optional


@dataclass
class Result:
    A: np.ndarray  # ML estimate state transition matrix (n,n), A[i, j] = P(s_{t+1}=j | s_t=i)
    B: np.ndarray  # ML estimate observation matrix (n,d), B[i, k] = P(o_t=k | s_t=i)
    pi: Optional[np.ndarray] = None  # ML estimate initial state distribution (n,)
    log_likelihood: Optional[float] = None  # total log P(O | A, B, pi) over all fitted sequences


# Solve using an HMM on a single set of observations
# Optionally we may pass in a prior set of results to feed as the initial state of the current
# If we go in that direction, result will be passed in otherwise just focus on solving the basic HMM.
class AlgorithmSolver:
    """
    Discrete-observation HMM fit with Baum-Welch (EM), implemented in numpy.

    solve() accepts either one Observations or a list[Observations]. With a list, every
    sequence (e.g. every academic session) is treated as an independent run of the same
    HMM and one shared A, B, pi is learned from all of them. This matters because single
    sessions are short (often 5-30 bins), which is too little data for an n-state model.

    n:          number of hidden states
    max_iter:   maximum number of EM iterations
    tol:        stop when the log-likelihood improves by less than this
    n_restarts: number of random initializations to try; the best log-likelihood wins
                (ignored when a prior Result is passed to solve)
    seed:       seed for the random initialization, for reproducibility
    """

    def __init__(
        self,
        n: int,
        max_iter: int = 200,
        tol: float = 1e-6,
        n_restarts: int = 5,
        seed: Optional[int] = None,
    ):
        self.n = n
        self.max_iter = max_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.rng = np.random.default_rng(seed)

    def solve(
        self,
        observations: Observations | list[Observations],
        result: Optional[Result] = None,
    ) -> Result:
        obs_list = observations if isinstance(observations, list) else [observations]
        if len(obs_list) == 0:
            raise ValueError("No observation sequences given.")
        d = obs_list[0].dimensions
        if any(o.dimensions != d for o in obs_list):
            raise ValueError("All observation sequences must have the same dimensions.")
        seqs = [s for s in (self._to_symbols(o.observations, d) for o in obs_list) if s.size > 0]
        if not seqs:
            raise ValueError("All observation sequences are empty.")

        if result is not None:
            # Warm start from a previous run (e.g. a previous session of observations)
            starts = [self._from_result(result, d)]
        else:
            starts = [self._random_init(d) for _ in range(max(1, self.n_restarts))]

        best: Optional[Result] = None
        for A, B, pi in starts:
            candidate = self._baum_welch(seqs, A, B, pi)
            if best is None or candidate.log_likelihood > best.log_likelihood:
                best = candidate
        return best

    # ---------- input handling ----------

    @staticmethod
    def _to_symbols(values, d: int) -> np.ndarray:
        # Observations may arrive as floats (e.g. [1.0, 0.0, 2.0]) or as a (1,T)/(T,1) array
        arr = np.asarray(values, dtype=float).ravel()
        sym = np.rint(arr)
        if not np.allclose(arr, sym):
            raise ValueError("Observations must be integer symbols (encode/bin them before solving).")
        sym = sym.astype(int)
        if sym.size and (sym.min() < 0 or sym.max() >= d):
            raise ValueError(f"Observations must be integers in [0, {d - 1}].")
        return sym

    # ---------- initialization ----------

    def _random_init(self, d: int):
        n = self.n
        A = self.rng.dirichlet(np.ones(n), size=n)
        B = self.rng.dirichlet(np.ones(d), size=n)
        pi = self.rng.dirichlet(np.ones(n))
        return A, B, pi

    def _from_result(self, result: Result, d: int):
        A = np.array(result.A, dtype=float)
        B = np.array(result.B, dtype=float)
        if A.shape != (self.n, self.n) or B.shape != (self.n, d):
            raise ValueError(
                f"Prior result has A{A.shape}, B{B.shape}; expected A({self.n},{self.n}), B({self.n},{d})."
            )
        pi = np.full(self.n, 1.0 / self.n) if result.pi is None else np.array(result.pi, dtype=float)
        # Smooth slightly so zero entries can still be updated by EM
        eps = 1e-6
        A = _normalize(A + eps, axis=1)
        B = _normalize(B + eps, axis=1)
        pi = _normalize(pi + eps, axis=0)
        return A, B, pi

    # ---------- EM ----------

    def _baum_welch(self, seqs: list[np.ndarray], A: np.ndarray, B: np.ndarray, pi: np.ndarray) -> Result:
        n, d = B.shape
        prev_ll = -np.inf
        for _ in range(self.max_iter):
            # E-step: accumulate expected counts over every sequence
            pi_acc = np.zeros(n)
            A_acc = np.zeros((n, n))
            B_acc = np.zeros((n, d))
            ll = 0.0
            for obs in seqs:
                alpha, beta, c = _forward_backward(obs, A, B, pi)
                ll += float(np.sum(np.log(c)))

                gamma = alpha * beta  # (T, n), posterior P(s_t = i | O)
                gamma /= gamma.sum(axis=1, keepdims=True)
                pi_acc += gamma[0]
                np.add.at(B_acc.T, obs, gamma)  # B_acc[:, k] += sum of gamma_t over t with o_t = k

                if obs.size > 1:
                    # sum_t xi_t(i,j), xi_t(i,j) = alpha_t(i) A(i,j) B(j, o_{t+1}) beta_{t+1}(j) / c_{t+1}
                    weighted = (B[:, obs[1:]].T * beta[1:]) / c[1:, None]  # (T-1, n)
                    A_acc += A * (alpha[:-1].T @ weighted)

            # M-step
            pi = pi_acc / pi_acc.sum()
            A = _normalize(A_acc, axis=1)
            B = _normalize(B_acc, axis=1)

            if ll - prev_ll < self.tol:
                break
            prev_ll = ll

        final_ll = sum(float(np.sum(np.log(_forward_backward(o, A, B, pi)[2]))) for o in seqs)
        return Result(A=A, B=B, pi=pi, log_likelihood=final_ll)


def _forward_backward(obs: np.ndarray, A: np.ndarray, B: np.ndarray, pi: np.ndarray):
    """Scaled forward-backward. Returns alpha_hat, beta_hat and the scaling factors c, where log P(O) = sum(log c)."""
    T = obs.size
    n = A.shape[0]
    alpha = np.zeros((T, n))
    beta = np.zeros((T, n))
    c = np.zeros(T)

    alpha[0] = pi * B[:, obs[0]]
    c[0] = alpha[0].sum()
    alpha[0] /= c[0]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A) * B[:, obs[t]]
        c[t] = alpha[t].sum()
        alpha[t] /= c[t]

    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[:, obs[t + 1]] * beta[t + 1])) / c[t + 1]

    return alpha, beta, c


def _normalize(M: np.ndarray, axis: int) -> np.ndarray:
    """Normalize to sum to 1 along axis; rows that are all zero (e.g. a state never visited) become uniform."""
    s = M.sum(axis=axis, keepdims=True)
    size = M.shape[axis]
    return np.where(s > 0, M / np.where(s > 0, s, 1.0), 1.0 / size)
