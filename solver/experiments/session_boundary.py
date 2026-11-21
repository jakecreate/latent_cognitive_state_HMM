from pathlib import Path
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
N = 3
SESSION_BOUNDARY = "session boundary"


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


processor = ObservationGenerator(
    dataset_dir=str(ROOT / "dataset"),
    bin_size=15,
    minimum_duration=30,
    n_obs=4,
)
solver = AlgorithmSolver(n=N, seed=0)
evaluator = Evaluator()

available_user_ids = processor.available_user_ids()
observations = processor.process_data()
sessions_by_user = {}
for observation in observations:
    sessions_by_user.setdefault(observation.metadata["user_id"], []).append(observation)
user_concatenations = [
    concatenate_with_session_boundaries(sessions_by_user[user_id])
    for user_id in sorted(sessions_by_user)
]
training_observation = max(user_concatenations, key=lambda observation: len(observation.observations))
global_observations = []
for observation in user_concatenations:
    if observation is training_observation:
        continue
    global_observations.append(observation)

print(f"users available: {available_user_ids}")
print(f"users concatenated: {len(user_concatenations)}")
print(f"sequences: {len(observations)}")
print(f"training user: {training_observation.metadata['user_id']}")
print(f"training sequence length: {len(training_observation.observations)}")
print(f"shape: {training_observation.observations.shape}")
print(f"dimensions: {training_observation.dimensions}")
print(f"symbols present: {np.unique(training_observation.observations).tolist()}")
print(f"descriptions: {training_observation.descriptions}")
print(f"metadata: {training_observation.metadata}")
print(f"testing: {training_observation.testing}")
print(
    "user concatenation lengths: "
    + " ".join(
        f"{concatenation.metadata['user_id']}:{len(concatenation.observations)}"
        for concatenation in user_concatenations
    )
)

result = None
local_evaluations = []
global_evaluations = []
for iteration in range(N_ITERATIONS):
    result = solver.solve(training_observation, result)
    local_evaluation = evaluator.evaluate_from_single_observation(training_observation, result)
    global_evaluation = evaluator.evaluate_from_all_observations(global_observations, result)
    local_evaluations.append(local_evaluation)
    global_evaluations.append(global_evaluation)
    print(f"iteration {iteration:02d}  local   {local_evaluation.labeled()}")
    print(f"iteration {iteration:02d}  global  {global_evaluation.labeled()}")

print()
print(result.summary())

local_series = {
    name: [evaluation.metrics()[name] for evaluation in local_evaluations]
    for name in local_evaluations[0].metrics()
}
global_series = {
    name: [evaluation.metrics()[name] for evaluation in global_evaluations]
    for name in global_evaluations[0].metrics()
}
plot_fields = list(global_series)
plot_fields += [name for name in local_series if name not in global_series]

fig, axes = plt.subplots(1, len(plot_fields), sharex=True, figsize=(4 * len(plot_fields), 4))
for ax, name in zip(axes, plot_fields):
    present = []
    if name in local_series:
        present.append(("local", local_series[name]))
    if name in global_series:
        present.append(("global", global_series[name]))
    scale_each = len(present) == 2
    drew = False
    for label, series in present:
        series = np.asarray(series, dtype=float)
        finite = np.isfinite(series)
        if not finite.all():
            series = series[:int(np.argmax(~finite))]
        if series.size == 0:
            continue
        raw_max = float(np.max(series))
        raw_min = float(np.min(series))
        if scale_each:
            denominator = raw_max - raw_min
            series = np.zeros_like(series) if denominator == 0 else (series - raw_min) / denominator
        label = f"{label} (max {raw_max:.6g}, min {raw_min:.6g})"
        ax.plot(series, label=label)
        drew = True
    ax.set_title(name)
    ax.set_xlabel("iteration")
    if drew:
        ax.legend(fontsize=7)
fig.suptitle("Longest student held out of the global score")
fig.tight_layout()
plt.show()
