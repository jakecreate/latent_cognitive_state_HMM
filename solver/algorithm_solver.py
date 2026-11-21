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
    # log_likelihood: Optional[float] = None  total log P(O | A, B, pi) over all fitted sequences


# Solve using an HMM on a single set of observations
# Optionally we may pass in a prior set of results to feed as the initial state of the current
# If we go in that direction, result will be passed in otherwise just focus on solving the basic HMM.
class AlgorithmSolver:
    def __init__(self, n: int, seed: Optional[int] = None):
        self.n = n  # number of hidden states
        self.rng = np.random.default_rng(seed)

    def solve(self, observations: Observations | list[Observations], result: Optional[Result] = None) -> Result:
        # Now accept list of observations being passed into the solver
        if not isinstance(observations, list):
            observations = [observations]
        sessions = [np.asarray(o.observations, dtype=int).ravel() for o in observations]
        n, d = self.n, observations[0].dimensions

        if result is None:
            # Random start, in align with whatever seed orchestrator use
            A = self.rng.dirichlet(np.ones(n), size=n)
            B = self.rng.dirichlet(np.ones(d), size=n)
            pi = self.rng.dirichlet(np.ones(n))
        else:
            A, B = np.asarray(result.A, float), np.asarray(result.B, float)
            pi = np.full(n, 1 / n) if result.pi is None else np.asarray(result.pi, float)

        # Expected counts, summed over every session on the list
        pi_count = np.zeros(n) # expected times each state starts a session
        A_count = np.zeros((n, n)) # expected transition
        B_count = np.zeros((n, d)) # expected times state i shows k

        for O in sessions:
            T = len(O)

            # --------------- Estep ---------------
            alpha = np.zeros((T, n))
            beta = np.zeros((T, n))
            c = np.zeros(T)  # alpha normalizer

            # forward pass
            alpha[0] = pi * B[:, O[0]]  
            c[0] = alpha[0].sum()
            alpha[0] /= c[0] # normalize
            for t in range(1, T):
                alpha[t] = (alpha[t - 1] @ A) * B[:, O[t]] 
                c[t] = alpha[t].sum()
                alpha[t] /= c[t] # normalize

            # backward pass
            beta[T - 1] = 1.0 
            for t in range(T - 2, -1, -1):
                beta[t] = A @ (B[:, O[t + 1]] * beta[t + 1]) 
                beta[t] /= c[t + 1]

            # P(St = i | O1, ... , Ot)
            gamma = alpha * beta
            gamma /= gamma.sum(axis=1, keepdims=True)

            pi_count += gamma[0]

            # Add respective switch prob to count
            for t in range(T - 1):
                xi = np.outer(alpha[t], B[:, O[t + 1]] * beta[t + 1]) * A
                A_count += xi / xi.sum() # noramlize

            # Add respective emission to count
            for k in range(d):
                B_count[:, k] += gamma[O == k].sum(axis=0)

        # --------------- Mstep ---------------
        new_pi = pi_count / pi_count.sum()  
        new_A = A_count / A_count.sum(axis=1, keepdims=True)
        new_B = B_count / B_count.sum(axis=1, keepdims=True)

        return Result(A=new_A, B=new_B, pi=new_pi)