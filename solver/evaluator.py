"""Score one trained model on its training sequence and on the held-out sequences.

The plotted values are the scalar fields on LocalEvaluation and GlobalEvaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from solver.data_processor import Observation
from solver.algorithm_solver import AlgorithmSolver, Result


@dataclass
class Evaluation:
    """Shared printing for a local or global score. Every field is shown as stored."""

    def metrics(self) -> dict[str, Any]:
        """Scalar fields, in declaration order. These are the values a plot can draw."""
        return {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if isinstance(getattr(self, item.name), (int, float)) and not isinstance(getattr(self, item.name), bool)
        }

    def labeled(self) -> str:
        return "  ".join(f"{name} {value}" for name, value in self.metrics().items())


@dataclass
class LocalEvaluation(Evaluation):
    """Scores for one observation sequence. AIC and BIC use this sequence as the sample."""
    log_likelihood: float                 # log P(O | model) for this sequence
    ll_per_symbol: float                  # log_likelihood / n_symbols
    perplexity: float                     # exp(-ll_per_symbol)
    aic: float                            # 2k - 2 LL
    bic: float                            # k ln(T) - 2 LL


@dataclass
class GlobalEvaluation(Evaluation):
    """Scores on every sequence. Likelihood is the mean across sequences, and the per-symbol rate is the total / total symbols.
    AIC and BIC describe the model on the whole collection."""
    log_likelihood: float                 # mean of the per-sequence log-likelihoods
    ll_per_symbol: float                  # total log-likelihood / n_symbols
    perplexity: float
    aic: float                            # 2k - 2 LL   (lower is better)
    bic: float                            # k ln(N) - 2 LL (lower is better)


class Evaluator:
    """Local score for the training sequence, global score for the testing sequences."""

    @staticmethod
    def log_likelihood(observation: Observation, result: Result) -> float:
        seq = np.asarray(observation.observations, dtype=int)
        if seq.size == 0:
            return 0.0
        n = result.A.shape[0]
        # c_t = P(o_t | o_1 ... o_{t-1}, lambda), so sum_t log c_t = log P(O | lambda)
        _, c = AlgorithmSolver.forward(result.A, result.B, result.pi, seq, n)
        return float(np.log(c).sum())

    @staticmethod
    def n_params(result: Result) -> int:
        n, d = result.B.shape
        # free parameters of lambda: A has n(n-1), B has n(d-1), π has (n-1)
        return n * (n - 1) + n * (d - 1) + (n - 1)

    def evaluate_from_single_observation(self, observation: Observation, result: Result) -> LocalEvaluation:
        # log P(O | lambda) for this one sequence
        ll = self.log_likelihood(observation, result)
        n_symbols = len(observation.observations)
        # (1/T) log P(O | lambda)
        ll_per = ll / n_symbols if n_symbols else float("nan")
        k = self.n_params(result)
        return LocalEvaluation(
            log_likelihood=ll,
            ll_per_symbol=ll_per,
            # P(O | lambda)^{-1/T}
            perplexity=float(np.exp(-ll_per)) if n_symbols else float("nan"),
            # 2k - 2 log P(O | lambda)
            aic=(2 * k - 2 * ll) if n_symbols else float("nan"),
            # k ln(T) - 2 log P(O | lambda)
            bic=(k * np.log(n_symbols) - 2 * ll) if n_symbols else float("nan"),
        )

    def evaluate_from_all_observations(self, observations: list[Observation], result: Result) -> GlobalEvaluation:
        counted = [observation for observation in observations if len(observation.observations)]
        # N = total symbols over these sequences. M = len(counted)
        n = sum(len(observation.observations) for observation in counted)
        total = 0.0
        for observation in counted:
            total += self.log_likelihood(observation, result)
        # (1/N) sum_m log P(O^{(m)} | lambda)
        ll_per = total / n if n else float("nan")
        # (1/M) sum_m log P(O^{(m)} | lambda)
        mean = total / len(counted) if counted else float("nan")
        # k is a property of lambda, so AIC/BIC are computed once on the whole collection
        k = self.n_params(result)
        return GlobalEvaluation(
            log_likelihood=mean,
            ll_per_symbol=ll_per,
            # exp( -(1/N) sum_m log P(O^{(m)} | lambda) )
            perplexity=float(np.exp(-ll_per)) if n else float("nan"),
            # 2k - 2 sum_m log P(O^{(m)} | lambda)
            aic=(2 * k - 2 * total) if n else float("nan"),
            # k ln(N) - 2 sum_m log P(O^{(m)} | lambda)
            bic=(k * np.log(n) - 2 * total) if n else float("nan"),
        )

    def evaluate(self, training: Observation, testing: list[Observation], result: Result):
        """Score the training sequence on its own, and the testing sequences as the global mean."""
        return (
            self.evaluate_from_single_observation(training, result),
            self.evaluate_from_all_observations(testing, result),
        )
