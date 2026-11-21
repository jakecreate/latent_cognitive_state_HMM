"""
The evaluator's role is to take a result and an observation or set of observations, and compute via some heuristic and evaluation of the model.

A very trivial example is the log liklihood of a result given the observations,
A non-trivial example would be the log liklihood of all sets of observations to determine generality.

Because the HMM is unsupervised there are no ground-truth state labels, so "accuracy / precision / recall / F1 / ROC-AUC"
are computed on a task we DO have labels for: one-step-ahead prediction of the next observation symbol
(the forward filter gives P(o_{t+1} | o_1..o_t) and the true o_{t+1} is the label). The same metrics are
computed for baselines (marginal frequencies, observation bigram) so a score means something.

Only numpy is required.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Callable, Optional

import numpy as np

from solver.data_processor import Observation
from solver.algorithm_solver import AlgorithmSolver, Result


# ---------------------------------------------------------------- helpers

def roc_auc_binary(y_true: np.ndarray, score: np.ndarray) -> float:
    """AUC via the Mann-Whitney rank statistic (ties get average rank). NaN if only one class present."""
    y_true = np.asarray(y_true).astype(bool)
    pos, neg = y_true.sum(), (~y_true).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(score))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y_true].sum() - pos * (pos + 1) / 2) / (pos * neg))


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """
    y_true (N,) integer labels, probs (N,d) predicted class probabilities.
    Returns accuracy, macro precision/recall/F1 (classes absent from y_true and never predicted are skipped),
    macro one-vs-rest ROC-AUC (classes with only one label value skipped), and per-class detail.
    """
    d = probs.shape[1]
    y_pred = probs.argmax(axis=1)
    per_class, precs, recs, f1s, aucs = {}, [], [], [], []
    for k in range(d):
        tp = int(np.sum((y_pred == k) & (y_true == k)))
        fp = int(np.sum((y_pred == k) & (y_true != k)))
        fn = int(np.sum((y_pred != k) & (y_true == k)))
        support = tp + fn
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / (tp + fn) if support else float("nan")
        f = 2 * p * r / (p + r) if (p + r) and not np.isnan(p + r) else (0.0 if support or tp + fp else float("nan"))
        auc = roc_auc_binary(y_true == k, probs[:, k])
        per_class[k] = dict(precision=p, recall=r, f1=f, auc=auc, support=support)
        if support or tp + fp:
            precs.append(0.0 if np.isnan(p) else p)
            recs.append(0.0 if np.isnan(r) else r)
            f1s.append(0.0 if np.isnan(f) else f)
        if not np.isnan(auc):
            aucs.append(auc)
    return dict(
        accuracy=float(np.mean(y_pred == y_true)) if len(y_true) else float("nan"),
        precision_macro=float(np.mean(precs)) if precs else float("nan"),
        recall_macro=float(np.mean(recs)) if recs else float("nan"),
        f1_macro=float(np.mean(f1s)) if f1s else float("nan"),
        roc_auc_macro=float(np.mean(aucs)) if aucs else float("nan"),
        per_class=per_class,
    )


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

    def summary(self) -> str:
        return "\n".join(f"{name} {value}" for name, value in self.metrics().items())


@dataclass
class LocalEvaluation(Evaluation):
    """Scores for one observation sequence. Every field here is also defined on a collection by pooling the sequences."""
    log_likelihood: float                 # log P(O | model) for this sequence
    ll_per_symbol: float                  # log_likelihood / n_symbols
    perplexity: float                     # exp(-ll_per_symbol)
    # prediction: dict[str, Any] = field(default_factory=dict)  # one-step-ahead metrics on this sequence
    # states: dict[str, Any] = field(default_factory=dict)      # viterbi occupancy + dwell on this sequence


@dataclass
class GlobalEvaluation(Evaluation):
    """The same scores on every sequence, pooled. Likelihood is the mean across sequences, and the per-symbol rate is the total / total symbols.
    AIC, BIC, and baselines have no single-sequence version: they describe the model on the whole collection."""
    log_likelihood: float                 # mean of the per-sequence log-likelihoods
    ll_per_symbol: float                  # total log-likelihood / n_symbols
    perplexity: float
    aic: float                            # 2k - 2 LL   (lower is better)
    bic: float                            # k ln(N) - 2 LL (lower is better)
    # prediction: dict[str, Any] = field(default_factory=dict)       # one-step-ahead metrics pooled over every sequence
    # baselines: dict[str, dict] = field(default_factory=dict)       # marginal / bigram, fit on the train sequences
    # states: dict[str, Any] = field(default_factory=dict)           # viterbi occupancy + dwell pooled over every path
    # locals: list[LocalEvaluation] = field(default_factory=list)


# ---------------------------------------------------------------- evaluator

class Evaluator:
    """
    log_likelihood()                     -> float, log P(one sequence | model). The helper both evaluations use.
    evaluate() / evaluate_from_single_observation() -> LocalEvaluation for one sequence.
    evaluate_from_all_observations()     -> GlobalEvaluation, the local scores pooled over every sequence.
    evaluate_full()                      -> same global evaluation. Baselines use sequences with testing=False.
    cross_validate()                     -> held-out scores: fit a fresh model on train sessions, score on test sessions.
    compare_models()                     -> AIC/BIC/held-out LL for several n (and anything else you vary), for the ablation.
    """

    # ---- core scoring -----------------------------------------------------

    @staticmethod
    def log_likelihood(observation: Observation | list[Observation], result: Result) -> float:
        sequences = observation if isinstance(observation, list) else [observation]
        total = 0.0
        n = result.A.shape[0]
        for obs in sequences:
            seq = np.asarray(obs.observations, dtype=int)
            if seq.size == 0:
                continue
            _, c = AlgorithmSolver.forward(result.A, result.B, result.pi, seq, n)
            total += float(np.log(c).sum())
        return total

    @staticmethod
    def n_params(result: Result) -> int:
        n, d = result.B.shape
        return n * (n - 1) + n * (d - 1) + (n - 1)

    # Evaluate locally from one observation how the result matches the observation
    def evaluate_from_single_observation(self, observation: Observation, result: Result) -> LocalEvaluation:
        ll = self.log_likelihood(observation, result)
        n_symbols = len(observation.observations)
        ll_per = ll / n_symbols if n_symbols else float("nan")
        return LocalEvaluation(
            log_likelihood=ll,
            ll_per_symbol=ll_per,
            perplexity=float(np.exp(-ll_per)) if n_symbols else float("nan"),
        )

    # Evaluate globally from all observations, how well the results perform on everything
    def evaluate_from_all_observations(self, observations: list[Observation], result: Result) -> GlobalEvaluation:
        counted = [observation for observation in observations if len(observation.observations)]
        n = sum(len(observation.observations) for observation in counted)
        total = 0.0
        for observation in counted:
            total += self.log_likelihood(observation, result)
        ll_per = total / n if n else float("nan")
        mean = total / len(counted) if counted else float("nan")
        k = self.n_params(result)
        return GlobalEvaluation(
            log_likelihood=mean,
            ll_per_symbol=ll_per,
            perplexity=float(np.exp(-ll_per)) if n else float("nan"),
            aic=(2 * k - 2 * total) if n else float("nan"),
            bic=(k * np.log(n) - 2 * total) if n else float("nan"),
        )

    def evaluate_full(
        self,
        observations: Observation | list[Observation],
        results: Result,
    ) -> GlobalEvaluation:
        """
        observations: sequences to score. testing=False marks a training sequence, used to fit the baselines.
        testing=True marks a sequence to score. If none are marked testing, every sequence is scored in-sample.
        """
        obs_in = observations if isinstance(observations, list) else [observations]
        obs_in = [o for o in obs_in if len(o.observations)]
        # train_obs = [o for o in obs_in if not o.testing]
        held_out = [o for o in obs_in if o.testing]
        obs = held_out if held_out else obs_in
        # A, B, pi = results.A, results.B, results.pi
        # d = B.shape[1]

        ll = self.log_likelihood(obs, results)
        N = sum(len(o.observations) for o in obs)
        k = self.n_params(results)

        # one-step-ahead prediction: P(o_{t+1}=j | o_1..t) = filtered_alpha_t @ A @ B[:, j]
        # y, probs = [], []
        # for o in obs:
        #     seq = np.asarray(o.observations, dtype=int)
        #     if seq.size < 2:
        #         continue
        #     alpha, _ = AlgorithmSolver.forward(A, B, pi, seq, A.shape[0])
        #     y.append(seq[1:])
        #     probs.append((alpha[:-1] @ A) @ B)
        # y = np.concatenate(y) if y else np.array([], dtype=int)
        # probs = np.vstack(probs) if probs else np.zeros((0, d))
        #
        # prediction = {**classification_metrics(y, probs), "n": int(len(y))} if len(y) else {}
        # baselines = self._baselines(train_obs, obs, d)
        #
        # # state decoding
        # n = A.shape[0]
        # paths = [AlgorithmSolver.viterbi(A, B, pi, np.asarray(o.observations, dtype=int), n) for o in obs]
        # states = self._state_stats(paths, A.shape[0])

        return GlobalEvaluation(
            log_likelihood=ll / max(len(obs), 1),
            ll_per_symbol=ll / max(N, 1),
            perplexity=float(np.exp(-ll / max(N, 1))),
            aic=2 * k - 2 * ll, bic=k * np.log(max(N, 1)) - 2 * ll,
            # prediction=prediction, baselines=baselines, states=states,
        )

    # ---- baselines & state stats -----------------------------------------

    @staticmethod
    def _baselines(train: list[Observation], test: list[Observation], d: int) -> dict[str, dict]:
        """'marginal': predict from symbol frequencies. 'bigram': first-order Markov chain on the observations
        themselves (no hidden state). If the HMM can't beat these, the hidden states aren't adding anything."""
        alpha = 1.0  # Laplace smoothing
        counts = np.full(d, alpha)
        bi = np.full((d, d), alpha)
        for o in train:
            s = np.asarray(o.observations, dtype=int)
            np.add.at(counts, s, 1)
            if s.size > 1:
                np.add.at(bi, (s[:-1], s[1:]), 1)
        marg = counts / counts.sum()
        bigram = bi / bi.sum(axis=1, keepdims=True)

        ys, pm, pb, ll_m, ll_b, n_ll = [], [], [], 0.0, 0.0, 0
        for o in test:
            s = np.asarray(o.observations, dtype=int)
            if s.size < 2:
                continue
            ys.append(s[1:])
            pm.append(np.tile(marg, (s.size - 1, 1)))
            pb.append(bigram[s[:-1]])
            ll_m += float(np.log(marg[s[1:]]).sum())
            ll_b += float(np.log(bigram[s[:-1], s[1:]]).sum())
            n_ll += s.size - 1
        if not ys:
            return {}
        y = np.concatenate(ys)
        out = {}
        for name, p, ll in (("marginal", np.vstack(pm), ll_m), ("bigram", np.vstack(pb), ll_b)):
            m = classification_metrics(y, p)
            m["ll_per_symbol"] = ll / n_ll  # note: over symbols 2..T, so compare to the HMM's `prediction` numbers
            out[name] = m
        return out

    @staticmethod
    def _state_stats(paths: list[np.ndarray], n: int) -> dict[str, Any]:
        all_states = np.concatenate(paths) if paths else np.array([], dtype=int)
        occupancy = np.bincount(all_states, minlength=n) / max(len(all_states), 1)
        runs = [[] for _ in range(n)]
        for p in paths:
            if p.size == 0:
                continue
            start = 0
            for t in range(1, p.size + 1):
                if t == p.size or p[t] != p[start]:
                    runs[p[start]].append(t - start)
                    start = t
        mean_dwell = np.array([np.mean(r) if r else 0.0 for r in runs])
        return dict(occupancy=occupancy, mean_dwell=mean_dwell, paths=paths)

    # ---- generalization ---------------------------------------------------

    def cross_validate(
        self,
        observations: list[Observation],
        solve: Callable[[list[Observation]], Result],
        k: int = 5,
        seed: int = 0,
    ) -> dict[str, Any]:
        """
        K-fold over *sessions* (never split inside a session: that would leak temporal structure).
        `solve` maps a list of training sessions -> Result, e.g. `lambda tr: AlgorithmSolver(n=3, seed=0).solve(tr)`.
        Reports held-out LL/symbol (the generalization number) next to the train LL/symbol of each fold;
        a large gap means overfitting.
        """
        sessions = [o for o in observations if len(o.observations)]
        if len(sessions) < 2:
            raise ValueError("Need at least 2 sessions for cross-validation.")
        k = min(k, len(sessions))
        idx = np.random.default_rng(seed).permutation(len(sessions))
        folds = np.array_split(idx, k)
        rows = []
        for f in folds:
            test = [sessions[i] for i in f]
            train = [sessions[i] for i in idx if i not in set(f)]
            res = solve(train)
            ev = self.evaluate_full(test, res)
            rows.append(dict(
                train_ll_per_symbol=self.evaluate_from_all_observations(train, res).ll_per_symbol,
                test_ll_per_symbol=ev.ll_per_symbol,
                # test_accuracy=ev.prediction.get("accuracy", float("nan")),
                # test_f1_macro=ev.prediction.get("f1_macro", float("nan")),
                # test_auc_macro=ev.prediction.get("roc_auc_macro", float("nan")),
                # bigram_ll_per_symbol=ev.baselines.get("bigram", {}).get("ll_per_symbol", float("nan")),
            ))
        keys = rows[0].keys()
        return dict(
            folds=rows,
            mean={key: float(np.nanmean([r[key] for r in rows])) for key in keys},
            std={key: float(np.nanstd([r[key] for r in rows])) for key in keys},
        )

    def compare_models(
        self,
        observations: list[Observation],
        solvers: dict[str, Callable[[list[Observation]], Result]],
        k: int = 5,
        seed: int = 0,
    ) -> list[dict[str, Any]]:
        """Ablation table: for each named configuration (e.g. 'n=2', 'n=3'), fit on everything for AIC/BIC and
        cross-validate for held-out LL. Caveat: configs that change the bin size change the observations and
        therefore N, so compare *per-symbol* numbers across bin sizes, never raw LL/AIC/BIC."""
        table = []
        for name, solve in solvers.items():
            res = solve(observations)
            full = self.evaluate_full(observations, res)
            cv = self.cross_validate(observations, solve, k=k, seed=seed)
            table.append(dict(
                name=name, n_params=self.n_params(res), train_ll_per_symbol=full.ll_per_symbol,
                aic=full.aic, bic=full.bic,
                heldout_ll_per_symbol=cv["mean"]["test_ll_per_symbol"],
                heldout_ll_std=cv["std"]["test_ll_per_symbol"],
            ))
        return table

