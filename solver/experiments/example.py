from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np

from solver.observation_generator import ObservationGenerator
from solver.algorithm_solver import AlgorithmSolver
from solver.evaluator import Evaluator

N_ITERATIONS = 100
N = 2


processor = ObservationGenerator(
    dataset_dir=str(ROOT / "dataset"),
    bin_size=15,
    minimum_duration=30,
    n_obs=4,
)
solver = AlgorithmSolver(n=N, seed=0)
evaluator = Evaluator()

available_user_ids = processor.available_user_ids()
user_id = min(available_user_ids)
observations = processor.process_data(user_id)
user_observations = observations
training_observation = max(user_observations, key=lambda observation: len(observation.observations))
remainder_observations = [
    observation for observation in user_observations if observation is not training_observation
]
testing_observations = remainder_observations + [training_observation]

print(f"users available: {available_user_ids}")
print(f"user: {user_id}")
print(f"sequences for user: {len(user_observations)}")
print(f"remainder sequences: {len(remainder_observations)}")
print(f"testing sequences: {len(testing_observations)}")
print(f"training sequence length: {len(training_observation.observations)}")
print(f"shape: {training_observation.observations.shape}")
print(f"dimensions: {training_observation.dimensions}")
print(f"symbols present: {np.unique(training_observation.observations).tolist()}")
print(f"descriptions: {training_observation.descriptions}")
print(f"metadata: {training_observation.metadata}")
print(f"testing: {training_observation.testing}")

result = None
local_evaluations = []
global_evaluations = []
for iteration in range(N_ITERATIONS):
    result = solver.solve(training_observation, result)
    local_evaluation = evaluator.evaluate_from_single_observation(training_observation, result)
    global_evaluation = evaluator.evaluate_from_all_observations(testing_observations, result)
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

fig, axes = plt.subplots(len(plot_fields), 1, sharex=True, figsize=(8, 12))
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
        if scale_each:
            denominator = float(np.max(series) - np.min(series))
            series = np.zeros_like(series) if denominator == 0 else (series - np.min(series)) / denominator
            label = f"{label} (max-min {denominator:.6g})"
        ax.plot(series, label=label)
        drew = True
    ax.set_ylabel(f"{name} relative" if scale_each else name)
    if drew:
        ax.legend()
axes[-1].set_xlabel("iteration")
fig.suptitle("Longest sequence of one user, scored on that sequence and on every sequence of that user")
fig.tight_layout()
plt.show()
