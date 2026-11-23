from multiprocessing import Manager
from pathlib import Path
import csv
import json
import sys

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

import matplotlib.pyplot as plt
import numpy as np

from solver.algorithm_solver import AlgorithmSolver

FIELDS = [
    "n_obs",
    "n_states",
    "iteration",
    "user_id",
    "train_fraction",
    "observations",
    "test_observations",
    "local_log_likelihood",
    "local_ll_per_symbol",
    "local_perplexity",
    "global_log_likelihood",
    "global_ll_per_symbol",
    "global_perplexity",
    "global_aic",
    "global_bic",
    "A",
    "B",
    "pi",
    "viterbi_train",
    "viterbi_test",
]


class DataAnalyzer:
    """Reads and writes one experiment's metrics, parameters, Viterbi paths, and plots."""

    def __init__(self, experiment: str):
        root = Path(__file__).resolve().parents[1]
        self.directory = root / "results" / experiment
        self.directory.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.directory / "metrics.csv"
        self._manager = Manager()
        self.cache = self._manager.dict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_manager"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def save(self, data: dict) -> None:
        """Store one iteration under data['identifier']. Each identifier owns its own list."""
        identifier = data["identifier"]
        testing = data.get("testing")
        result = data["result"]
        training = data["training"]
        train_path = self.viterbi_sequences(result, training)[0]["path"]
        test_paths = self.viterbi_sequences(result, testing) if testing else []
        test_observations = testing[0].observations if testing is not None and len(testing) == 1 else None
        row = self.metric_row(
            data["n_obs"],
            data["n_states"],
            data["iteration"],
            data.get("user_id", identifier),
            data["local"].metrics(),
            data["glob"].metrics(),
            result,
            training.observations,
            train_path,
            test_paths,
            test_observations,
            data.get("train_fraction", ""),
        )
        stored = list(self.cache.get(identifier, []))
        stored.append(row)
        self.cache[identifier] = stored

    def _flush(self, rows: list[dict]) -> None:
        path = self.metrics_path
        existing = self.read()
        incoming = {
            (str(row["n_obs"]), str(row["n_states"]), str(row["iteration"]), str(row["user_id"]), str(row.get("train_fraction", ""))): row
            for row in rows
        }
        kept = []
        for old in existing:
            key = (old["n_obs"], old["n_states"], old["iteration"], old["user_id"], old.get("train_fraction", ""))
            if key not in incoming:
                kept.append({field: old.get(field, "") for field in FIELDS})
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for row in kept:
                writer.writerow(row)
            for row in incoming.values():
                writer.writerow({field: row.get(field, "") for field in FIELDS})
            handle.flush()

    def read(self) -> list[dict]:
        if not self.metrics_path.exists():
            return []
        with self.metrics_path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def plot(self, name: str, title: str | None = None) -> None:
        """Plot the scalar metrics currently cached, write them to the CSV, and clear the cache."""
        cached = [(identifier, list(series)) for identifier, series in self.cache.items()]
        if not cached:
            return
        rows = [row for _, series in cached for row in series]
        self._flush(rows)
        metric_names = self._metric_names()
        identifiers = [identifier for identifier, series in cached if series]
        colors = plt.colormaps["turbo"](np.linspace(0, 1, max(len(identifiers), 1)))
        color_for_identifier = dict(zip(identifiers, colors))

        fig, axes = plt.subplots(len(metric_names), 2, sharex=True, figsize=(22, 4.2 * len(metric_names)), squeeze=False)
        legend_handles = []
        legend_labels = []
        for row_index, metric_name in enumerate(metric_names):
            for column, prefix in enumerate(("local", "global")):
                ax = axes[row_index, column]
                field = f"{prefix}_{metric_name}"
                if field not in FIELDS:
                    ax.set_visible(False)
                    continue
                drew = False
                values = []
                for identifier, series_rows in cached:
                    series = self._iteration_series(series_rows, field)
                    if series.size == 0:
                        continue
                    line, = ax.plot(series, color=color_for_identifier[identifier], linewidth=1.2, label=str(identifier))
                    values.append(series)
                    drew = True
                    if row_index == 0 and column == 0:
                        legend_handles.append(line)
                        legend_labels.append(str(identifier))
                if not drew:
                    ax.set_visible(False)
                    continue
                raw = np.concatenate(values)
                ax.set_title(f"{prefix} {metric_name}  (max {np.max(raw):.6g}, min {np.min(raw):.6g})")
                ax.set_xlabel("iteration")
                ax.grid(True, alpha=0.3)
        fig.legend(
            legend_handles,
            legend_labels,
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            ncol=2,
            fontsize=8,
            title="student",
        )
        sample = rows[0]
        fig.suptitle(title or f"n={sample['n_states']}, n_obs={sample['n_obs']}. Each line is one subtask.")
        self._save(fig, name)
        self.cache.clear()

    def plot_aggregate(self, n_obs: int, n_states: int, name: str, train_fraction=None, title: str | None = None) -> None:
        """Mean and standard deviation across students at each iteration."""
        rows = self._selected(n_obs, n_states, train_fraction)
        if not rows:
            return
        metric_names = self._metric_names()
        iterations = sorted({int(row["iteration"]) for row in rows})
        fig, axes = plt.subplots(len(metric_names), 2, sharex=True, figsize=(16, 3.6 * len(metric_names)), squeeze=False)
        for row_index, metric_name in enumerate(metric_names):
            for column, prefix in enumerate(("local", "global")):
                ax = axes[row_index, column]
                field = f"{prefix}_{metric_name}"
                if field not in FIELDS:
                    ax.set_visible(False)
                    continue
                xs, means, stds = [], [], []
                for iteration in iterations:
                    values = np.array([
                        float(row[field])
                        for row in rows
                        if int(row["iteration"]) == iteration and row.get(field, "") != ""
                    ], dtype=float)
                    values = values[np.isfinite(values)]
                    if values.size == 0:
                        continue
                    xs.append(iteration)
                    means.append(float(np.mean(values)))
                    stds.append(float(np.std(values, ddof=1)) if values.size > 1 else 0.0)
                if not xs:
                    ax.set_visible(False)
                    continue
                mean = np.array(means)
                std = np.array(stds)
                ax.plot(xs, mean, color="C0", linewidth=1.8, label="mean")
                ax.fill_between(xs, mean - std, mean + std, color="C0", alpha=0.25, label="std")
                ax.set_title(f"{prefix} {metric_name}  (max {np.max(mean):.6g}, min {np.min(mean):.6g})")
                ax.set_xlabel("iteration")
                ax.grid(True, alpha=0.3)
                if row_index == 0 and column == 0:
                    ax.legend(fontsize=8)
        fig.suptitle(title or f"n={n_states}, n_obs={n_obs}. Mean and standard deviation across students.")
        self._save(fig, name)

    def average_standard_deviation(
        self,
        n_obs: int,
        n_states: int,
        train_fraction=None,
        n_iterations: int | None = None,
    ) -> dict[str, float]:
        """Mean, across students, of each metric's standard deviation over iterations."""
        rows = self._selected(n_obs, n_states, train_fraction)
        fields = [name for name in FIELDS if name.startswith("local_") or name.startswith("global_")]
        by_user: dict[str, list[dict]] = {}
        for row in rows:
            by_user.setdefault(row["user_id"], []).append(row)
        spread = {field: [] for field in fields}
        for series_rows in by_user.values():
            series_rows.sort(key=lambda row: int(row["iteration"]))
            if n_iterations is not None:
                series_rows = [row for row in series_rows if int(row["iteration"]) < n_iterations]
            for field in fields:
                series = np.array([float(row[field]) for row in series_rows if row.get(field, "") != ""], dtype=float)
                finite = np.isfinite(series)
                if series.size and not finite.all():
                    series = series[:int(np.argmax(~finite))]
                if series.size < 2:
                    continue
                spread[field].append(float(np.std(series, ddof=1)))
        return {field: float(np.mean(values)) for field, values in spread.items() if values}

    @staticmethod
    def parameters(row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return np.array(json.loads(row["A"])), np.array(json.loads(row["B"])), np.array(json.loads(row["pi"]))

    @staticmethod
    def training_observations(row: dict) -> np.ndarray:
        return np.array(json.loads(row["observations"]), dtype=int)

    @staticmethod
    def heldout_observations(row: dict) -> np.ndarray:
        return np.array(json.loads(row["test_observations"]), dtype=int)

    @staticmethod
    def viterbi_train(row: dict) -> np.ndarray:
        return np.array(json.loads(row["viterbi_train"]), dtype=int)

    @staticmethod
    def viterbi_test(row: dict) -> list[dict]:
        return [
            {"user_id": item["user_id"], "path": np.array(item["path"], dtype=int)}
            for item in json.loads(row["viterbi_test"])
        ]

    @staticmethod
    def viterbi_sequences(result, observations) -> list[dict]:
        sequences = observations if isinstance(observations, list) else [observations]
        n = int(result.A.shape[0])
        decoded = []
        for observation in sequences:
            sequence = np.asarray(observation.observations, dtype=int)
            user_id = observation.metadata.get("user_id")
            if sequence.size == 0:
                decoded.append({"user_id": user_id, "path": []})
                continue
            path = AlgorithmSolver.viterbi(result.A, result.B, result.pi, sequence, n)
            decoded.append({"user_id": user_id, "path": path.astype(int).tolist()})
        return decoded

    @staticmethod
    def metric_row(
        n_obs,
        n_states,
        iteration,
        user_id,
        local: dict,
        glob: dict,
        result,
        observations,
        viterbi_train,
        viterbi_test,
        test_observations=None,
        train_fraction="",
    ) -> dict:
        row = {
            "n_obs": n_obs,
            "n_states": n_states,
            "iteration": iteration,
            "user_id": user_id,
            "train_fraction": train_fraction,
            "observations": json.dumps(np.asarray(observations, dtype=int).tolist()),
            "test_observations": "" if test_observations is None else json.dumps(np.asarray(test_observations, dtype=int).tolist()),
            "viterbi_train": json.dumps(np.asarray(viterbi_train, dtype=int).tolist()),
            "viterbi_test": json.dumps(viterbi_test),
            "A": json.dumps(np.asarray(result.A).tolist()),
            "B": json.dumps(np.asarray(result.B).tolist()),
            "pi": json.dumps(np.asarray(result.pi).tolist()),
        }
        for name, value in local.items():
            row[f"local_{name}"] = value
        for name, value in glob.items():
            row[f"global_{name}"] = value
        return row

    def _selected(self, n_obs: int, n_states: int, train_fraction) -> list[dict]:
        fraction = None if train_fraction is None else f"{train_fraction:g}"
        return [
            row for row in self.read()
            if int(row["n_obs"]) == n_obs and int(row["n_states"]) == n_states
            and (fraction is None or row.get("train_fraction", "") == fraction)
        ]

    @staticmethod
    def _metric_names() -> list[str]:
        local_names = [name for name in FIELDS if name.startswith("local_")]
        global_names = [name for name in FIELDS if name.startswith("global_")]
        metric_names = [name.removeprefix("global_") for name in global_names]
        for name in local_names:
            plain = name.removeprefix("local_")
            if plain not in metric_names:
                metric_names.append(plain)
        return metric_names

    @staticmethod
    def _iteration_series(series_rows: list[dict], field: str) -> np.ndarray:
        kept = [row for row in series_rows if row.get(field, "") != ""]
        kept.sort(key=lambda row: int(row["iteration"]))
        series = np.array([float(row[field]) for row in kept], dtype=float)
        finite = np.isfinite(series)
        if series.size and not finite.all():
            series = series[:int(np.argmax(~finite))]
        return series

    def _save(self, fig, name: str) -> None:
        stem = self.directory / name
        fig.tight_layout()
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {stem.with_suffix('.pdf')}")
        print(f"saved {stem.with_suffix('.png')}")
