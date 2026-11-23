"""
The evaluator's role is to take a result and an observation or set of observations, and compute via some heuristic and evaluation of the model.

A very trivial example is the log liklihood of a result given the observations,
A non-trivial example would be the log liklihood of all sets of observations to determine generality.

Metrics, in plain words (O = observation sequence, N = total number of observed symbols, k = free parameters):

  log-likelihood   log P(O | A, B, pi). How probable the model says the data is. Closer to 0 is better.
                   Always improves as the model gets bigger, so it can't pick the model size on its own.
  LL per symbol    log-likelihood / N. Same thing but comparable between datasets of different length
                   (e.g. 5-minute bins vs 15-minute bins).
  perplexity       exp(-LL per symbol). The model's "effective number of choices" per step. With d = 4 symbols,
                   4.0 means the model is no better than guessing uniformly and 1.0 means perfect prediction.
  AIC              2k - 2 LL.        Penalises parameters. Lower is better.
  BIC              k ln(N) - 2 LL.   Penalises parameters harder than AIC once N > 7. Lower is better.
  held-out LL      LL per symbol on sessions the model was NOT fit on. The honest generalization number.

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
    # Everything below works on a list of sessions; a single Observations is a list of one.
    return observations if isinstance(observations, list) else [observations]


def _symbols(obs: Observations) -> np.ndarray:
    # Observations may be stored as floats or as a (1,T) array; flatten and round to integer symbols 0..d-1.
    return np.rint(np.asarray(obs.observations, dtype=float).ravel()).astype(int)


def _forward(seq: np.ndarray, A: np.ndarray, B: np.ndarray, pi: np.ndarray):
    """
    Scaled forward pass.
    alpha[t, i] = P(s_t = i | o_1..o_t)   (the "filtered" belief about the hidden state)
    c[t]        = P(o_t | o_1..o_{t-1})   (how surprised the model was by o_t)
    Dividing by c[t] at every step keeps numbers from underflowing on long sequences, and
    log P(O) = sum_t log c[t] falls out for free.
    """
    T, n = seq.size, A.shape[0]
    alpha = np.zeros((T, n))
    c = np.zeros(T)

    # t = 0: start from the initial state distribution, weight by how likely each state is to emit o_0
    a = pi * B[:, seq[0]]
    c[0] = a.sum()
    alpha[0] = a / c[0]

    for t in range(1, T):
        # predict: push last step's belief through the transition matrix (alpha[t-1] @ A),
        # update: weight by how likely each state is to emit o_t, then renormalize
        a = (alpha[t - 1] @ A) * B[:, seq[t]]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c


def viterbi(seq: np.ndarray, A: np.ndarray, B: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """Most likely hidden state path (the single best path, not the per-step best state). Done in log space."""
    T, n = seq.size, A.shape[0]
    with np.errstate(divide="ignore"):  # log(0) = -inf is fine here, it just rules a path out
        lA, lB, lpi = np.log(A), np.log(B), np.log(pi)

    # delta[t, j] = log-prob of the best path that ends in state j at time t
    # psi[t, j]   = which state that best path was in at t-1 (so we can walk backwards later)
    delta = np.zeros((T, n))
    psi = np.zeros((T, n), dtype=int)
    delta[0] = lpi + lB[:, seq[0]]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + lA  # scores[i, j]: best path ending in i, then i -> j
        psi[t] = scores.argmax(axis=0)       # best predecessor of each state j
        delta[t] = scores.max(axis=0) + lB[:, seq[t]]

    # backtrack: best final state, then follow the stored predecessors back to t = 0
    path = np.zeros(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


def roc_auc_binary(y_true: np.ndarray, score: np.ndarray) -> float:
    """
    ROC-AUC = probability that a random positive gets a higher score than a random negative.
    Computed with the rank-sum (Mann-Whitney U) formula, so no sklearn is needed.
    Ties get the average rank. NaN if only one class is present (AUC is undefined then).
    """
    y_true = np.asarray(y_true).astype(bool)
    pos, neg = y_true.sum(), (~y_true).sum()
    if pos == 0 or neg == 0:
        return float("nan")

    # assign ranks 1..N by score, giving tied scores the average of the ranks they span
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(score))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:  # extend over a run of ties
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1

    # U = (sum of positive ranks) - (smallest possible sum); AUC = U / (pos * neg)
    return float((ranks[y_true].sum() - pos * (pos + 1) / 2) / (pos * neg))


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """
    y_true (N,) integer labels, probs (N,d) predicted class probabilities.
    Returns accuracy, macro precision/recall/F1 (classes absent from y_true and never predicted are skipped),
    macro one-vs-rest ROC-AUC (classes with only one label value skipped), and per-class detail.
    "Macro" = compute per class, then average, so rare classes count as much as common ones.
    """
    d = probs.shape[1]
    y_pred = probs.argmax(axis=1)  # hard prediction = most probable symbol
    per_class, precs, recs, f1s, aucs = {}, [], [], [], []
    for k in range(d):
        # one-vs-rest confusion counts for class k
        tp = int(np.sum((y_pred == k) & (y_true == k)))
        fp = int(np.sum((y_pred == k) & (y_true != k)))
        fn = int(np.sum((y_pred != k) & (y_true == k)))
        support = tp + fn  # how many true examples of class k there are
        p = tp / (tp + fp) if tp + fp else float("nan")   # of what we called k, how much was k
        r = tp / (tp + fn) if support else float("nan")   # of the real k, how much did we find
        f = 2 * p * r / (p + r) if (p + r) and not np.isnan(p + r) else (0.0 if support or tp + fp else float("nan"))
        auc = roc_auc_binary(y_true == k, probs[:, k])    # uses the soft probability, not just the argmax
        per_class[k] = dict(precision=p, recall=r, f1=f, auc=auc, support=support)

        # only average over classes that actually occur (true or predicted); undefined precision counts as 0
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
        # Sessions are treated as independent runs of the same HMM, so their log-likelihoods add.
        total = 0.0
        for o in _as_list(observations):
            seq = _symbols(o)
            if seq.size:
                # log P(O) = sum_t log c[t]  (see _forward)
                total += float(np.log(_forward(seq, result.A, result.B, _pi(result))[1]).sum())
        return total

    @staticmethod
    def n_params(result: Result) -> int:
        # Free parameters: every row of A and B and the vector pi sums to 1, so each loses one degree of freedom.
        #   A: n rows * (n-1)    B: n rows * (d-1)    pi: n-1
        n, d = result.B.shape
        return n * (n - 1) + n * (d - 1) + (n - 1)

    def evaluate(self, observations: Observations | list[Observations], results: Result) -> float:
        # The single-number score the Orchestrator expects: mean log-likelihood per symbol.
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
        observations: what to score. train: what the model was fit on (used for the baselines);
        defaults to `observations` (then everything is in-sample; use cross_validate for honest numbers).
        """
        # drop empty sessions so they can't break the forward pass
        obs = [o for o in _as_list(observations) if _symbols(o).size]
        train_obs = [o for o in _as_list(train if train is not None else observations) if _symbols(o).size]
        A, B, pi = results.A, results.B, _pi(results)
        d = B.shape[1]

        # --- 1. likelihood-based scores ---
        ll = self.log_likelihood(obs, results)
        N = sum(_symbols(o).size for o in obs)
        k = self.n_params(results)

        # --- 2. one-step-ahead prediction ---
        # For each t: take the belief about the state at t (alpha[t]), step it forward with A, and read off
        # the symbol distribution with B:  P(o_{t+1}=j | o_1..t) = (alpha_t @ A @ B)[j].
        # The label we score against is the symbol that actually happened at t+1.
        y, probs = [], []
        for o in obs:
            seq = _symbols(o)
            if seq.size < 2:  # need at least one next symbol to predict
                continue
            alpha, _ = _forward(seq, A, B, pi)
            y.append(seq[1:])                    # true next symbols
            probs.append((alpha[:-1] @ A) @ B)   # predicted next-symbol distributions
        y = np.concatenate(y) if y else np.array([], dtype=int)
        probs = np.vstack(probs) if probs else np.zeros((0, d))

        prediction = {**classification_metrics(y, probs), "n": int(len(y))} if len(y) else {}

        # --- 3. baselines: what would a model with no hidden states score? ---
        baselines = self._baselines(train_obs, obs, d)

        # --- 4. decode hidden states and summarize how the model uses them ---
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
        # count symbols (marginal) and symbol pairs (bigram) in the TRAIN data only; start at 1 = Laplace smoothing
        # so no probability is ever exactly 0 (which would make the log-likelihood -inf)
        alpha = 1.0
        counts = np.full(d, alpha)
        bi = np.full((d, d), alpha)
        for o in train:
            s = _symbols(o)
            np.add.at(counts, s, 1)
            if s.size > 1:
                np.add.at(bi, (s[:-1], s[1:]), 1)
        marg = counts / counts.sum()                     # P(o)
        bigram = bi / bi.sum(axis=1, keepdims=True)      # P(o_{t+1} | o_t)

        # score both on the TEST data, exactly like the HMM's one-step-ahead task (symbols 2..T)
        ys, pm, pb, ll_m, ll_b, n_ll = [], [], [], 0.0, 0.0, 0
        for o in test:
            s = _symbols(o)
            if s.size < 2:
                continue
            ys.append(s[1:])
            pm.append(np.tile(marg, (s.size - 1, 1)))  # marginal ignores history: same distribution every step
            pb.append(bigram[s[:-1]])                  # bigram looks only at the previous symbol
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
        """Occupancy = fraction of time steps spent in each state. Dwell = average length of an unbroken run in a state."""
        all_states = np.concatenate(paths) if paths else np.array([], dtype=int)
        occupancy = np.bincount(all_states, minlength=n) / max(len(all_states), 1)

        # split every path into runs of the same state and record each run's length
        runs = [[] for _ in range(n)]
        for p in paths:
            if p.size == 0:
                continue
            start = 0
            for t in range(1, p.size + 1):
                if t == p.size or p[t] != p[start]:  # the run [start, t) just ended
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
        `solve` maps a list of training sessions -> a fully fitted Result, e.g.
        `lambda tr: fit_hmm(AlgorithmSolver(n=3, seed=0), tr, iters=50)` (AlgorithmSolver.solve is ONE EM step).
        Reports held-out LL/symbol (the generalization number) next to the train LL/symbol of each fold;
        a large gap means overfitting.
        """
        sessions = [o for o in observations if _symbols(o).size]
        if len(sessions) < 2:
            raise ValueError("Need at least 2 sessions for cross-validation.")
        k = min(k, len(sessions))

        # shuffle session indices once, then cut into k roughly equal folds
        idx = np.random.default_rng(seed).permutation(len(sessions))
        folds = np.array_split(idx, k)
        rows = []
        for f in folds:
            held = set(f.tolist())
            test = [sessions[i] for i in f]
            train = [sessions[i] for i in idx if i not in held]

            res = solve(train)  # fit ONLY on the training sessions
            ev = self.evaluate_full(test, res, train=train)  # score on sessions the model has never seen
            rows.append(dict(
                train_ll_per_symbol=self.evaluate(train, res),
                test_ll_per_symbol=ev.ll_per_symbol,
                test_accuracy=ev.prediction.get("accuracy", float("nan")),
                test_f1_macro=ev.prediction.get("f1_macro", float("nan")),
                test_auc_macro=ev.prediction.get("roc_auc_macro", float("nan")),
                bigram_ll_per_symbol=ev.baselines.get("bigram", {}).get("ll_per_symbol", float("nan")),
            ))

        # average each metric over folds (nan-aware: a fold can lack a class)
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
            # in-sample fit on all sessions -> AIC / BIC (these penalize size on their own)
            res = solve(observations)
            full = self.evaluate_full(observations, res)
            # out-of-sample check -> held-out LL (penalizes overfitting directly)
            cv = self.cross_validate(observations, solve, k=k, seed=seed)
            table.append(dict(
                name=name, n_params=full.n_params, train_ll_per_symbol=full.ll_per_symbol,
                aic=full.aic, bic=full.bic,
                heldout_ll_per_symbol=cv["mean"]["test_ll_per_symbol"],
                heldout_ll_std=cv["std"]["test_ll_per_symbol"],
            ))
        return table


def _pi(result: Result) -> np.ndarray:
    # pi is optional on Result; fall back to a uniform start distribution if the solver didn't provide one.
    if result.pi is not None:
        return np.asarray(result.pi, dtype=float)
    n = result.A.shape[0]
    return np.full(n, 1.0 / n)
