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

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from solver.data_processor import Observations
from solver.algorithm_solver import Result


# ---------------------------------------------------------------- helpers

def _as_list(observations: Observations | list[Observations]) -> list[Observations]:
    return observations if isinstance(observations, list) else [observations]


def _symbols(obs: Observations) -> np.ndarray:
    return np.rint(np.asarray(obs.observations, dtype=float).ravel()).astype(int)


def _forward(seq: np.ndarray, A: np.ndarray, B: np.ndarray, pi: np.ndarray):
    """Scaled forward pass. Returns filtered alpha (T,n) and scale factors c (T,); log P(O)=sum(log c)."""
    T, n = seq.size, A.shape[0]
    alpha = np.zeros((T, n))
    c = np.zeros(T)
    a = pi * B[:, seq[0]]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[:, seq[t]]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c


def viterbi(seq: np.ndarray, A: np.ndarray, B: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Most likely hidden state path (log space)."""
    T, n = seq.size, A.shape[0]
    with np.errstate(divide="ignore"):
        lA, lB, lpi = np.log(A), np.log(B), np.log(pi)
    delta = np.zeros((T, n))
    psi = np.zeros((T, n), dtype=int)
    delta[0] = lpi + lB[:, seq[0]]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + lA  # (from, to)
        psi[t] = scores.argmax(axis=0)
        delta[t] = scores.max(axis=0) + lB[:, seq[t]]
    path = np.zeros(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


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
    """Everything the evaluator knows about one (model, observations) pair."""
    log_likelihood: float                 # total log P(O | model) over all sequences
    n_symbols: int                        # total number of observed symbols
    ll_per_symbol: float                  # log_likelihood / n_symbols  (comparable across datasets sizes)
    perplexity: float                     # exp(-ll_per_symbol); "effective number of choices" per step
    n_params: int                         # free parameters of the model
    aic: float                            # 2k - 2 LL   (lower is better)
    bic: float                            # k ln(N) - 2 LL (lower is better)
    prediction: dict[str, Any] = field(default_factory=dict)       # one-step-ahead classification metrics
    baselines: dict[str, dict] = field(default_factory=dict)       # same metrics for marginal / bigram baselines
    states: dict[str, Any] = field(default_factory=dict)           # viterbi occupancy + dwell times

    def summary(self) -> str:
        p = self.prediction
        lines = [
            f"log-likelihood      {self.log_likelihood:12.3f}   ({self.ll_per_symbol:.4f} / symbol, perplexity {self.perplexity:.3f})",
            f"params / AIC / BIC  {self.n_params:5d} / {self.aic:.2f} / {self.bic:.2f}",
        ]
        if p:
            lines.append(
                f"next-symbol  acc {p['accuracy']:.3f}  P {p['precision_macro']:.3f}  R {p['recall_macro']:.3f}  "
                f"F1 {p['f1_macro']:.3f}  AUC {p['roc_auc_macro']:.3f}   (N={p['n']})"
            )
        for name, b in self.baselines.items():
            lines.append(
                f"  baseline {name:<9} acc {b['accuracy']:.3f}  F1 {b['f1_macro']:.3f}  AUC {b['roc_auc_macro']:.3f}  "
                f"LL/sym {b['ll_per_symbol']:.4f}"
            )
        if self.states:
            lines.append(f"state occupancy     {np.round(self.states['occupancy'], 3).tolist()}")
            lines.append(f"mean dwell (bins)   {np.round(self.states['mean_dwell'], 2).tolist()}")
        return "\n".join(lines)


# ---------------------------------------------------------------- evaluator

class Evaluator:
    """
    evaluate()           -> float, mean held-in log-likelihood per symbol (keeps the Orchestrator contract).
    evaluate_full()      -> Evaluation, all metrics on the given observations.
    cross_validate()     -> held-out scores: fit a fresh model on train sessions, score on test sessions.
    compare_models()     -> AIC/BIC/held-out LL for several n (and anything else you vary), for the ablation.
    """

    # ---- core scoring -----------------------------------------------------

    @staticmethod
    def log_likelihood(observations: Observations | list[Observations], result: Result) -> float:
        total = 0.0
        for o in _as_list(observations):
            seq = _symbols(o)
            if seq.size:
                total += float(np.log(_forward(seq, result.A, result.B, _pi(result))[1]).sum())
        return total

    @staticmethod
    def n_params(result: Result) -> int:
        n, d = result.B.shape
        return n * (n - 1) + n * (d - 1) + (n - 1)

    def evaluate(self, observations: Observations | list[Observations], results: Result) -> float:
        obs = _as_list(observations)
        n = sum(_symbols(o).size for o in obs)
        return self.log_likelihood(obs, results) / max(n, 1)

    def evaluate_full(
        self,
        observations: Observations | list[Observations],
        results: Result,
        train: Optional[Observations | list[Observations]] = None,
    ) -> Evaluation:
        """
        observations: what to score. train: what the model was fit on (used for the baselines and BIC's N);
        defaults to `observations` (then everything is in-sample; use cross_validate for honest numbers).
        """
        obs = [o for o in _as_list(observations) if _symbols(o).size]
        train_obs = [o for o in _as_list(train if train is not None else observations) if _symbols(o).size]
        A, B, pi = results.A, results.B, _pi(results)
        d = B.shape[1]

        ll = self.log_likelihood(obs, results)
        N = sum(_symbols(o).size for o in obs)
        k = self.n_params(results)

        # one-step-ahead prediction: P(o_{t+1}=j | o_1..t) = filtered_alpha_t @ A @ B[:, j]
        y, probs = [], []
        for o in obs:
            seq = _symbols(o)
            if seq.size < 2:
                continue
            alpha, _ = _forward(seq, A, B, pi)
            y.append(seq[1:])
            probs.append((alpha[:-1] @ A) @ B)
        y = np.concatenate(y) if y else np.array([], dtype=int)
        probs = np.vstack(probs) if probs else np.zeros((0, d))

        prediction = {**classification_metrics(y, probs), "n": int(len(y))} if len(y) else {}
        baselines = self._baselines(train_obs, obs, d)

        # state decoding
        paths = [viterbi(_symbols(o), A, B, pi) for o in obs]
        states = self._state_stats(paths, A.shape[0])

        return Evaluation(
            log_likelihood=ll, n_symbols=N, ll_per_symbol=ll / max(N, 1),
            perplexity=float(np.exp(-ll / max(N, 1))), n_params=k,
            aic=2 * k - 2 * ll, bic=k * np.log(max(N, 1)) - 2 * ll,
            prediction=prediction, baselines=baselines, states=states,
        )

    # ---- baselines & state stats -----------------------------------------

    @staticmethod
    def _baselines(train: list[Observations], test: list[Observations], d: int) -> dict[str, dict]:
        """'marginal': predict from symbol frequencies. 'bigram': first-order Markov chain on the observations
        themselves (no hidden state). If the HMM can't beat these, the hidden states aren't adding anything."""
        alpha = 1.0  # Laplace smoothing
        counts = np.full(d, alpha)
        bi = np.full((d, d), alpha)
        for o in train:
            s = _symbols(o)
            np.add.at(counts, s, 1)
            if s.size > 1:
                np.add.at(bi, (s[:-1], s[1:]), 1)
        marg = counts / counts.sum()
        bigram = bi / bi.sum(axis=1, keepdims=True)

        ys, pm, pb, ll_m, ll_b, n_ll = [], [], [], 0.0, 0.0, 0
        for o in test:
            s = _symbols(o)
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
        observations: list[Observations],
        solve: Callable[[list[Observations]], Result],
        k: int = 5,
        seed: int = 0,
    ) -> dict[str, Any]:
        """
        K-fold over *sessions* (never split inside a session: that would leak temporal structure).
        `solve` maps a list of training sessions -> Result, e.g. `lambda tr: AlgorithmSolver(n=3, seed=0).solve(tr)`.
        Reports held-out LL/symbol (the generalization number) next to the train LL/symbol of each fold;
        a large gap means overfitting.
        """
        sessions = [o for o in observations if _symbols(o).size]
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
            ev = self.evaluate_full(test, res, train=train)
            rows.append(dict(
                train_ll_per_symbol=self.evaluate(train, res),
                test_ll_per_symbol=ev.ll_per_symbol,
                test_accuracy=ev.prediction.get("accuracy", float("nan")),
                test_f1_macro=ev.prediction.get("f1_macro", float("nan")),
                test_auc_macro=ev.prediction.get("roc_auc_macro", float("nan")),
                bigram_ll_per_symbol=ev.baselines.get("bigram", {}).get("ll_per_symbol", float("nan")),
            ))
        keys = rows[0].keys()
        return dict(
            folds=rows,
            mean={key: float(np.nanmean([r[key] for r in rows])) for key in keys},
            std={key: float(np.nanstd([r[key] for r in rows])) for key in keys},
        )

    def compare_models(
        self,
        observations: list[Observations],
        solvers: dict[str, Callable[[list[Observations]], Result]],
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
                name=name, n_params=full.n_params, train_ll_per_symbol=full.ll_per_symbol,
                aic=full.aic, bic=full.bic,
                heldout_ll_per_symbol=cv["mean"]["test_ll_per_symbol"],
                heldout_ll_std=cv["std"]["test_ll_per_symbol"],
            ))
        return table


def _pi(result: Result) -> np.ndarray:
    if result.pi is not None:
        return np.asarray(result.pi, dtype=float)
    n = result.A.shape[0]
    return np.full(n, 1.0 / n)
