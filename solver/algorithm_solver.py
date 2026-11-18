# The algorithm Solver, will take a set of observations, and a prospective model size n and return the final State transition matrix (nxn), and observation matrix (nxd)
from data_processor import Observations
from dataclasses import dataclass
import numpy as np
from typing import Optional

@dataclass
class Result:
    A: np.ndarray # ML estimate state transition matrix (n,n)
    B: np.ndarray # ML estimate observation matrix (n,d)


# Solve using an HMM on a single set of observations
# Optionally we may pass in a prior set of results to feed as the initial state of the current
# If we go in that direction, result will be passed in otherwise just focus on solving the basic HMM.
class AlgorithmSolver:
    def __init__(self, n: int):
        self.n = n
        self.result

    def solve(self, observations: Observations, result: Optional[Result]) -> Result:
        raise NotImplementedError

