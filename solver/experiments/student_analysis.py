from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from solver.data_processor import Observation
from solver.observation_generator import ObservationGenerator
from solver.algorithm_solver import AlgorithmSolver
from solver.evaluator import Evaluator

N_ITERATIONS = 25
STATE_COUNTS = (2, 3, 4)
OBSERVATION_COUNTS = (3, 4)
SESSION_BOUNDARY = "session boundary"
PLOT_DIR = Path(__file__).resolve().parent / "plots"


def concatenate_with_session_boundaries(observations: list[Observation]) -> Observation:
    """Join sessions in order, with one extra symbol between each pair.

    That symbol is the end of one session and the beginning of the next, so the
    chain does not treat the gap as an activity-to-activity transition.
    """
    pieces = []
    n_sessions = 0
    boundary = observations[0].dimensions
    for observation in observations:
        sequence = np.asarray(observation.observations, dtype=int)
        if sequence.size == 0:
            continue
        if pieces:
            pieces.append(np.array([boundary], dtype=int))
        pieces.append(sequence)
        n_sessions += 1
    descriptions = list(observations[0].descriptions or [])
    descriptions.append(SESSION_BOUNDARY)
    return Observation(
        observations=np.concatenate(pieces),
        dimensions=boundary + 1,
        descriptions=descriptions,
        metadata={
            **observations[0].metadata,
            "n_sessions": n_sessions,
            "session_boundary": boundary,
        },
    )


def others_besides(concatenations: list[Observation], training_observation: Observation) -> list[Observation]:
    global_observations = []
    for observation in concatenations:
        if observation is training_observation:
            continue
        global_observations.append(observation)
    return global_observations


def train_one_student(task):
    state_count, training_observation, global_observations, n_iterations, seed = task
    solver = AlgorithmSolver(n=state_count, seed=seed)
    evaluator = Evaluator()
    result = None
    local_metrics = []
    global_metrics = []
    for _ in range(n_iterations):
        result = solver.solve(training_observation, result)
        local_metrics.append(evaluator.evaluate_from_single_observation(training_observation, result).metrics())
        global_metrics.append(evaluator.evaluate_from_all_observations(global_observations, result).metrics())
    return training_observation.metadata["user_id"], local_metrics, global_metrics


def metric_matrix(histories: dict[int, list], name: str) -> dict[int, np.ndarray]:
    columns = {}
    for user_id, evaluations in histories.items():
        if name not in evaluations[0]:
            continue
        series = np.array([evaluation[name] for evaluation in evaluations], dtype=float)
        finite = np.isfinite(series)
        if not finite.all():
            series = series[:int(np.argmax(~finite))]
        if series.size == 0:
            continue
        columns[user_id] = series
    return columns


def save_comparison(local_histories, global_histories, state_count, observation_count):
    local_names = list(next(iter(local_histories.values()))[0])
    global_names = list(next(iter(global_histories.values()))[0])
    metric_names = list(global_names)
    for name in local_names:
        if name not in metric_names:
            metric_names.append(name)
    user_ids = sorted(set(local_histories) | set(global_histories))
    colors = plt.colormaps["turbo"](np.linspace(0, 1, len(user_ids)))
    color_for_user = dict(zip(user_ids, colors))

    fig, axes = plt.subplots(len(metric_names), 2, sharex=True, figsize=(22, 4.2 * len(metric_names)), squeeze=False)
    legend_handles = []
    legend_labels = []
    for row, name in enumerate(metric_names):
        for column, (side, histories) in enumerate((("local", local_histories), ("global", global_histories))):
            ax = axes[row, column]
            drawn = metric_matrix(histories, name)
            if not drawn:
                ax.set_visible(False)
                continue
            for user_id, series in drawn.items():
                line, = ax.plot(series, color=color_for_user[user_id], linewidth=1.2, label=str(user_id))
                if row == 0 and column == 0:
                    legend_handles.append(line)
                    legend_labels.append(str(user_id))
            raw = np.concatenate(list(drawn.values()))
            ax.set_title(f"{side} {name}  (max {np.max(raw):.6g}, min {np.min(raw):.6g})")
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
    fig.suptitle(f"n={state_count}, n_obs={observation_count}. Each line trains on one student and scores the others.")
    fig.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    stem = PLOT_DIR / f"student_analysis_n{state_count}_obs{observation_count}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {stem.with_suffix('.pdf')}")
    print(f"saved {stem.with_suffix('.png')}")


def labeled(metrics: dict) -> str:
    return "  ".join(f"{name} {value}" for name, value in metrics.items())


def main():
    for observation_count in OBSERVATION_COUNTS:
        processor = ObservationGenerator(
            dataset_dir=str(ROOT / "dataset"),
            bin_size=15,
            minimum_duration=30,
            n_obs=observation_count,
        )
        observations = processor.process_data()
        sessions_by_user = {}
        for observation in observations:
            sessions_by_user.setdefault(observation.metadata["user_id"], []).append(observation)
        user_concatenations = [
            concatenate_with_session_boundaries(sessions_by_user[user_id])
            for user_id in sorted(sessions_by_user)
        ]
        print(f"n_obs {observation_count}  students {len(user_concatenations)}  sessions {len(observations)}")
        for state_count in STATE_COUNTS:
            tasks = [
                (state_count, training_observation, others_besides(user_concatenations, training_observation), N_ITERATIONS, 0)
                for training_observation in user_concatenations
            ]
            workers = min(len(tasks), os.cpu_count() or 1)
            print(f"n {state_count}  n_obs {observation_count}  workers {workers}")
            local_histories = {}
            global_histories = {}
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(train_one_student, task) for task in tasks]
                for finished, future in enumerate(as_completed(futures), start=1):
                    user_id, local_metrics, global_metrics = future.result()
                    local_histories[user_id] = local_metrics
                    global_histories[user_id] = global_metrics
                    print(f"finished {finished}/{len(tasks)}  student {user_id}")
                    print(f"iteration {N_ITERATIONS - 1:02d}  local   {labeled(local_metrics[-1])}")
                    print(f"iteration {N_ITERATIONS - 1:02d}  global  {labeled(global_metrics[-1])}")
            save_comparison(local_histories, global_histories, state_count, observation_count)


if __name__ == "__main__":
    main()
