from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solver.data_analyzer import DataAnalyzer
from solver.observation_generator import ObservationGenerator
from solver.algorithm_solver import AlgorithmSolver
from solver.evaluator import Evaluator

N_ITERATIONS = 100
N = 2
N_OBS = 4
BIN_SIZE = 15
MINIMUM_DURATION = 30
STATIONARY_THRESH = 0.8
LEFTOVER_THRESH = 0.5
EXPERIMENT_DIRECTORY = "single_student_analysis"


def train_one_student(task):
    processor, solver, evaluator, analyzer, state_count, n_obs, identifier, training, testing, n_iterations, train_fraction = task
    solver.n = state_count
    result = None
    last_local = None
    last_global = None
    for iteration in range(n_iterations):
        result = solver.solve(training, result)
        local, glob = evaluator.evaluate(training, testing, result)
        analyzer.save({
            "identifier": identifier,
            "n_obs": n_obs,
            "n_states": state_count,
            "iteration": iteration,
            "user_id": identifier,
            "train_fraction": train_fraction,
            "local": local,
            "glob": glob,
            "result": result,
            "training": training,
            "testing": testing,
        })
        last_local = local
        last_global = glob
    return identifier, last_local, last_global


def main():
    processor = ObservationGenerator(dataset_dir=str(ROOT / "dataset"))
    solver = AlgorithmSolver(n=N, seed=0)
    evaluator = Evaluator()
    analyzer = DataAnalyzer(EXPERIMENT_DIRECTORY)
    user_id = min(processor.available_user_ids())
    observations = processor.process_data(
        user_id,
        n_obs=N_OBS,
        bin_size=BIN_SIZE,
        minimum_duration=MINIMUM_DURATION,
        stationary_thresh=STATIONARY_THRESH,
        leftover_thresh=LEFTOVER_THRESH,
    )
    training = max(observations, key=lambda observation: len(observation.observations))
    print(f"n_obs {N_OBS}  student {user_id}")
    user_id, local, glob = train_one_student((processor, solver, evaluator, analyzer, N, N_OBS, user_id, training, observations, N_ITERATIONS, ""))
    print(f"finished 1/1  student {user_id}")
    print(f"iteration {N_ITERATIONS - 1:02d}  local   {local.labeled()}")
    print(f"iteration {N_ITERATIONS - 1:02d}  global  {glob.labeled()}")
    analyzer.plot(
        f"single_student_analysis_n{N}_obs{N_OBS}",
        title=f"n={N}, n_obs={N_OBS}. Longest session of one student, scored on that student's sessions.",
    )


if __name__ == "__main__":
    main()
