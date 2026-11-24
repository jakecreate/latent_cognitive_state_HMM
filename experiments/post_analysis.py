"""Read each experiment's metrics.csv and write the students the model represents best.

An evaluation is one (n_obs, n_states) setting. The maximal evaluation for a score is the setting that contains the best value of that score.

Local ranking uses the per-symbol log-likelihood. The joint local log-likelihood grows with the number of symbols, so a short sequence would otherwise outrank a long sequence the model actually fits. The reported probability is exp(local_ll_per_symbol), the geometric-mean probability of one symbol.

Global ranking uses the global log-likelihood, as stored. Inside the setting where that value is highest, each student is scored by their own maximum over iterations. The five distinct students with the highest of those maxima are kept, at that maximal evaluation. Their plotted probability is exp(global_ll_per_symbol). The joint probability exp(global_log_likelihood) underflows for these sequence lengths.
"""

from pathlib import Path
import csv
import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TOP_K = 5

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

EXTRA_FIELDS = [
    "criterion",
    "rank",
    "is_peak",
    "peak_iteration",
    "peak_score",
    "sequence_length",
    "local_probability",
    "global_probability",
]


def load_scores(path: Path) -> list[dict]:
    scores = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            scores.append({
                "user_id": row["user_id"],
                "n_obs": int(row["n_obs"]),
                "n_states": int(row["n_states"]),
                "iteration": int(row["iteration"]),
                "local_ll_per_symbol": float(row["local_ll_per_symbol"]),
                "global_log_likelihood": float(row["global_log_likelihood"]),
                "global_ll_per_symbol": float(row["global_ll_per_symbol"]),
            })
    return scores


def maximal_evaluation(scores: list[dict], field: str) -> tuple[int, int]:
    """Setting that contains the single best value of field."""
    best = max(scores, key=lambda row: (row[field], -row["n_states"], -row["n_obs"]))
    return best["n_obs"], best["n_states"]


def top_students(scores: list[dict], n_obs: int, n_states: int, field: str) -> list[dict]:
    """Up to TOP_K students in this setting, each represented by the iteration where field peaks."""
    peaks: dict[str, dict] = {}
    for row in scores:
        if row["n_obs"] != n_obs or row["n_states"] != n_states or not math.isfinite(row[field]):
            continue
        current = peaks.get(row["user_id"])
        if current is None or row[field] > current[field]:
            peaks[row["user_id"]] = row
    ranked = sorted(peaks.values(), key=lambda row: (-row[field], int(row["user_id"])))
    return ranked[:TOP_K]


def probabilities(row: dict) -> tuple[float, float]:
    return math.exp(float(row["local_ll_per_symbol"])), math.exp(float(row["global_ll_per_symbol"]))


def write_top_results(
    metrics_path: Path,
    selections: dict[str, tuple[tuple[int, int], list[dict]]],
    results_name: str | None = "top_results.csv",
    peaks_name: str | None = "top_peaks.csv",
) -> None:
    """Copy every iteration of each chosen student at the chosen setting, and add the probability columns."""
    wanted: dict[tuple[str, int, int], list[tuple[str, int, int, float]]] = {}
    for criterion, ((n_obs, n_states), peaks) in selections.items():
        field = "local_ll_per_symbol" if criterion == "local" else "global_log_likelihood"
        for rank, peak in enumerate(peaks, start=1):
            wanted.setdefault((peak["user_id"], n_obs, n_states), []).append(
                (criterion, rank, peak["iteration"], peak[field])
            )
    grouped: dict[tuple[str, str], list[dict]] = {}
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        original = list(reader.fieldnames or [])
        for row in reader:
            key = (row["user_id"], int(row["n_obs"]), int(row["n_states"]))
            for criterion, rank, peak_iteration, peak_score in wanted.get(key, []):
                local_probability, global_probability = probabilities(row)
                grouped.setdefault((criterion, row["user_id"]), []).append({
                    "criterion": criterion,
                    "rank": rank,
                    "is_peak": int(int(row["iteration"]) == peak_iteration),
                    "peak_iteration": peak_iteration,
                    "peak_score": peak_score,
                    "sequence_length": len(json.loads(row["observations"])),
                    "local_probability": local_probability,
                    "global_probability": global_probability,
                    **{field: row.get(field, "") for field in original},
                })
    order = {"local": 0, "global": 1}
    written = []
    for key in sorted(grouped, key=lambda item: (order[item[0]], int(grouped[item][0]["rank"]), int(grouped[item][0]["iteration"]))):
        written.extend(sorted(grouped[key], key=lambda row: int(row["iteration"])))
    fieldnames = EXTRA_FIELDS + original
    if results_name is not None:
        destination = metrics_path.with_name(results_name)
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(written)
        print(f"saved {destination}  ({len(written)} rows)")
    if peaks_name is not None:
        peaks = [row for row in written if int(row["is_peak"]) == 1]
        peak_destination = metrics_path.with_name(peaks_name)
        with peak_destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(peaks)
        print(f"saved {peak_destination}  ({len(peaks)} rows)")


def _setting_curves(scores: list[dict], field: str) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    buckets: dict[tuple[int, int], dict[int, list[float]]] = {}
    for row in scores:
        buckets.setdefault((row["n_obs"], row["n_states"]), {}).setdefault(row["iteration"], []).append(math.exp(row[field]))
    curves = {}
    for setting, by_iteration in buckets.items():
        iterations = sorted(by_iteration)
        means, stds = [], []
        for iteration in iterations:
            values = np.asarray(by_iteration[iteration], dtype=float)
            values = values[np.isfinite(values)]
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)) if values.size > 1 else 0.0)
        curves[setting] = (np.asarray(iterations), np.asarray(means), np.asarray(stds))
    return curves


def plot_mean_std(directory: Path, experiment: str, scores: list[dict]) -> None:
    settings = sorted({(row["n_obs"], row["n_states"]) for row in scores})
    fig, axes = plt.subplots(len(settings), 2, sharex=True, figsize=(12, 3.2 * len(settings)), squeeze=False)
    for row_index, setting in enumerate(settings):
        for column, (field, label) in enumerate((
            ("local_ll_per_symbol", "local probability"),
            ("global_ll_per_symbol", "global probability"),
        )):
            ax = axes[row_index, column]
            iterations, mean, std = _setting_curves(scores, field)[setting]
            ax.plot(iterations, mean, color="C0", linewidth=1.8, label="mean")
            ax.fill_between(iterations, mean - std, mean + std, color="C0", alpha=0.25, label="std")
            n_obs, n_states = setting
            ax.set_title(f"n={n_states}, n_obs={n_obs}  {label}  (max {mean.max():.4g}, min {mean.min():.4g})")
            ax.set_xlabel("iteration")
            ax.set_ylabel("exp(ll per symbol)")
            ax.grid(True, alpha=0.3)
            if row_index == 0 and column == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"{experiment}. Mean and standard deviation of per-symbol probability across students.")
    _save(fig, directory / f"{experiment}_probability_mean_std")


def plot_top(directory: Path, experiment: str, scores: list[dict], criterion: str, setting: tuple[int, int], peaks: list[dict]) -> None:
    n_obs, n_states = setting
    chosen = {peak["user_id"]: peak for peak in peaks}
    by_user: dict[str, list[dict]] = {user_id: [] for user_id in chosen}
    for row in scores:
        if row["user_id"] in chosen and row["n_obs"] == n_obs and row["n_states"] == n_states:
            by_user[row["user_id"]].append(row)
    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(12, 4.5), squeeze=False)
    colors = plt.colormaps["turbo"](np.linspace(0, 1, max(len(peaks), 1)))
    for column, (field, label) in enumerate((
        ("local_ll_per_symbol", "local probability"),
        ("global_ll_per_symbol", "global probability"),
    )):
        ax = axes[0, column]
        for color, peak in zip(colors, peaks):
            series = sorted(by_user[peak["user_id"]], key=lambda row: row["iteration"])
            ax.plot(
                [row["iteration"] for row in series],
                [math.exp(row[field]) for row in series],
                color=color,
                linewidth=1.6,
                label=f"student {peak['user_id']}  peak iter {peak['iteration']}",
            )
        ax.set_title(f"n={n_states}, n_obs={n_obs}  {label}")
        ax.set_xlabel("iteration")
        ax.set_ylabel("exp(ll per symbol)")
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    score = "local per-symbol log-likelihood" if criterion == "local" else "global log-likelihood"
    fig.suptitle(f"{experiment}. Top {len(peaks)} by {score}, every iteration of the maximal evaluation.")
    _save(fig, directory / f"{experiment}_top_{criterion}_probability")


def plot_top_stack(directory: Path, n_states: int, n_obs: int) -> None:
    """One sheet: the local top students above the global top students, each with its own title."""
    experiment = directory.name
    scores = [
        row for row in load_scores(directory / "metrics.csv")
        if row["n_states"] == n_states and row["n_obs"] == n_obs
    ]
    if not scores:
        print(f"{experiment}: no rows for n={n_states} n_obs={n_obs}")
        return
    selections = []
    for criterion, field in (("local", "local_ll_per_symbol"), ("global", "global_log_likelihood")):
        peaks = top_students(scores, n_obs, n_states, field)
        score_name = "local per-symbol log-likelihood" if criterion == "local" else "global log-likelihood"
        title = f"{experiment}. Top {len(peaks)} by {score_name}, every iteration of n={n_states}, n_obs={n_obs}."
        selections.append((title, peaks))
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(12, 10.4), squeeze=False)
    for row_index, (title, peaks) in enumerate(selections):
        by_user = {peak["user_id"]: [] for peak in peaks}
        for row in scores:
            if row["user_id"] in by_user:
                by_user[row["user_id"]].append(row)
        colors = plt.colormaps["turbo"](np.linspace(0, 1, max(len(peaks), 1)))
        for column, (field, label) in enumerate((
            ("local_ll_per_symbol", "local probability"),
            ("global_ll_per_symbol", "global probability"),
        )):
            ax = axes[row_index, column]
            for color, peak in zip(colors, peaks):
                series = sorted(by_user[peak["user_id"]], key=lambda item: item["iteration"])
                ax.plot(
                    [item["iteration"] for item in series],
                    [math.exp(item[field]) for item in series],
                    color=color,
                    linewidth=1.6,
                    label=f"student {peak['user_id']}  peak iter {peak['iteration']}",
                )
            ax.set_title(f"n={n_states}, n_obs={n_obs}  {label}", pad=10)
            ax.set_xlabel("iteration")
            ax.set_ylabel("exp(ll per symbol)")
            ax.grid(True, alpha=0.3)
        axes[row_index, 0].legend(fontsize=8)
    fig.subplots_adjust(top=0.88, bottom=0.06, hspace=0.72, wspace=0.22)
    for row_index, (title, _) in enumerate(selections):
        left = axes[row_index, 0].get_position()
        right = axes[row_index, 1].get_position()
        fig.text((left.x0 + right.x1) / 2, left.y1 + 0.045, title, ha="center", va="bottom", fontsize=11)
    stem = directory / f"{experiment}_top_probability_n{n_states}_obs{n_obs}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {stem.with_suffix('.pdf')}")
    print(f"saved {stem.with_suffix('.png')}")


def _save(fig, stem: Path) -> None:
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {stem.with_suffix('.pdf')}")
    print(f"saved {stem.with_suffix('.png')}")


def write_setting_peaks(directory: Path, scores: list[dict], n_states: int | None = None, n_obs: int | None = None) -> None:
    """Same peak ranking as top_peaks, restricted to a state count, an observation count, or both."""
    metrics_path = directory / "metrics.csv"
    experiment = directory.name
    chosen = scores
    if n_states is not None:
        chosen = [row for row in chosen if row["n_states"] == n_states]
    if n_obs is not None:
        chosen = [row for row in chosen if row["n_obs"] == n_obs]
    label = "_".join(part for part in (None if n_states is None else f"n{n_states}", None if n_obs is None else f"obs{n_obs}") if part)
    if not chosen:
        print(f"{experiment}: no rows for {label}")
        return
    selections = {}
    for criterion, field in (("local", "local_ll_per_symbol"), ("global", "global_log_likelihood")):
        setting = maximal_evaluation(chosen, field)
        peaks = top_students(chosen, *setting, field)
        selections[criterion] = (setting, peaks)
        setting_obs, setting_states = setting
        print(f"{experiment}  {label}  {criterion}  n={setting_states} n_obs={setting_obs}  students {len(peaks)}")
        for rank, peak in enumerate(peaks, start=1):
            shown = peak["local_ll_per_symbol"] if criterion == "local" else peak["global_log_likelihood"]
            print(f"  {rank}  student {peak['user_id']}  iteration {peak['iteration']}  {field} {shown:.6g}")
    write_top_results(metrics_path, selections, results_name=None, peaks_name=f"top_peaks_{label}.csv")


def write_state_peaks(directory: Path, n_states: int) -> None:
    """Same peak ranking as top_peaks, restricted to one number of hidden states."""
    write_setting_peaks(directory, load_scores(directory / "metrics.csv"), n_states=n_states)


METRIC_NAMES = ["log_likelihood", "ll_per_symbol", "perplexity", "aic", "bic"]


def load_metric_frame(path: Path) -> list[dict]:
    """Scalar metrics only. The observation and path columns are left unread in memory."""
    frame = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            item = {
                "n_obs": int(row["n_obs"]),
                "n_states": int(row["n_states"]),
                "iteration": int(row["iteration"]),
            }
            for name in METRIC_NAMES:
                for prefix in ("local", "global"):
                    text = row.get(f"{prefix}_{name}", "")
                    item[f"{prefix}_{name}"] = float(text) if text not in ("", None) else math.nan
            frame.append(item)
    return frame


def _mean_std(rows: list[dict], field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    by_iteration: dict[int, list[float]] = {}
    for row in rows:
        value = row[field]
        if math.isfinite(value):
            by_iteration.setdefault(row["iteration"], []).append(value)
    iterations = sorted(by_iteration)
    means, stds = [], []
    for iteration in iterations:
        values = np.asarray(by_iteration[iteration], dtype=float)
        means.append(float(np.mean(values)))
        stds.append(float(np.std(values, ddof=1)) if values.size > 1 else 0.0)
    return np.asarray(iterations), np.asarray(means), np.asarray(stds)


def _draw_mean(ax, rows: list[dict], field: str) -> None:
    iterations, mean, std = _mean_std(rows, field)
    ax.plot(iterations, mean, color="C0", linewidth=1.8, label="mean")
    ax.fill_between(iterations, mean - std, mean + std, color="C0", alpha=0.25, label="std")
    ax.set_title(f"{field.replace('_', ' ')}  (max {mean.max():.6g}, min {mean.min():.6g})")
    ax.set_xlabel("iteration")
    ax.grid(True, alpha=0.3)


def plot_log_likelihood_means(directory: Path) -> None:
    """Mean and standard deviation of log-likelihood across students, one row per setting."""
    frame = load_metric_frame(directory / "metrics.csv")
    experiment = directory.name
    settings = sorted({(row["n_obs"], row["n_states"]) for row in frame})
    fig, axes = plt.subplots(len(settings), 2, sharex=True, figsize=(12, 3.2 * len(settings)), squeeze=False)
    for row_index, (n_obs, n_states) in enumerate(settings):
        chosen = [row for row in frame if row["n_obs"] == n_obs and row["n_states"] == n_states]
        for column, prefix in enumerate(("local", "global")):
            ax = axes[row_index, column]
            _draw_mean(ax, chosen, f"{prefix}_log_likelihood")
            ax.set_title(f"n={n_states}, n_obs={n_obs}  " + ax.get_title())
            if row_index == 0 and column == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"{experiment}. Log-likelihood averaged across students.")
    _save(fig, directory / f"{experiment}_log_likelihood_mean")


def plot_setting_metric_means(directory: Path, n_states: int, n_obs: int) -> None:
    """One sheet: mean and standard deviation of every local and global metric at one setting."""
    frame = [
        row for row in load_metric_frame(directory / "metrics.csv")
        if row["n_states"] == n_states and row["n_obs"] == n_obs
    ]
    experiment = directory.name
    fig, axes = plt.subplots(len(METRIC_NAMES), 2, sharex=True, figsize=(12, 3.4 * len(METRIC_NAMES)), squeeze=False)
    for row_index, name in enumerate(METRIC_NAMES):
        for column, prefix in enumerate(("local", "global")):
            ax = axes[row_index, column]
            _draw_mean(ax, frame, f"{prefix}_{name}")
            if row_index == 0 and column == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"{experiment}. n={n_states}, n_obs={n_obs}. Mean and standard deviation across students.")
    _save(fig, directory / f"{experiment}_n{n_states}_obs{n_obs}_mean")


def analyze(directory: Path) -> None:
    metrics_path = directory / "metrics.csv"
    experiment = directory.name
    scores = load_scores(metrics_path)
    if not scores:
        print(f"{experiment}: no rows")
        return
    selections = {}
    for criterion, field in (("local", "local_ll_per_symbol"), ("global", "global_log_likelihood")):
        setting = maximal_evaluation(scores, field)
        peaks = top_students(scores, *setting, field)
        selections[criterion] = (setting, peaks)
        n_obs, n_states = setting
        print(f"{experiment}  {criterion}  n={n_states} n_obs={n_obs}  students {len(peaks)} of {len({row['user_id'] for row in scores})}")
        for rank, peak in enumerate(peaks, start=1):
            print(f"  {rank}  student {peak['user_id']}  iteration {peak['iteration']}  {field} {peak[field]:.6g}  probability {math.exp(peak['local_ll_per_symbol'] if criterion == 'local' else peak['global_ll_per_symbol']):.6g}")
    write_top_results(metrics_path, selections)
    plot_mean_std(directory, experiment, scores)
    for criterion, (setting, peaks) in selections.items():
        plot_top(directory, experiment, scores, criterion, setting, peaks)


def main() -> None:
    directories = [path.parent for path in sorted(RESULTS.glob("*/metrics.csv"))]
    for directory in directories:
        analyze(directory)
        scores = load_scores(directory / "metrics.csv")
        write_setting_peaks(directory, scores, n_states=3)
        write_setting_peaks(directory, scores, n_obs=4)
        write_setting_peaks(directory, scores, n_states=3, n_obs=4)
        write_setting_peaks(directory, scores, n_states=4)


if __name__ == "__main__":
    main()
