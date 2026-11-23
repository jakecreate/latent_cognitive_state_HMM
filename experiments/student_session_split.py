from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solver.data_analyzer import DataAnalyzer
from solver.observation_generator import ObservationGenerator
from solver.algorithm_solver import AlgorithmSolver
from solver.evaluator import Evaluator

N_ITERATIONS = 25
STATE_COUNTS = (2, 3, 4)
OBSERVATION_COUNTS = (3, 4)
TRAIN_FRACTION = 0.5
BIN_SIZE = 15
MINIMUM_DURATION = 30
STATIONARY_THRESH = 0.8
LEFTOVER_THRESH = 0.5
EXPERIMENT_DIRECTORY = "student_session_split"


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
    solver = AlgorithmSolver(n=STATE_COUNTS[0], seed=0)
    evaluator = Evaluator()
    analyzer = DataAnalyzer(EXPERIMENT_DIRECTORY)
    for observation_count in OBSERVATION_COUNTS:
        users = processor.session_splits(
            train_fraction=TRAIN_FRACTION,
            n_obs=observation_count,
            bin_size=BIN_SIZE,
            minimum_duration=MINIMUM_DURATION,
            stationary_thresh=STATIONARY_THRESH,
            leftover_thresh=LEFTOVER_THRESH,
        )["users"]
        print(f"n_obs {observation_count}  students {len(users)}")
        for state_count in STATE_COUNTS:
            tasks = [
                (processor, solver, evaluator, analyzer, state_count, observation_count, user_id, split["training"], split["testing"], N_ITERATIONS, f"{TRAIN_FRACTION:g}")
                for user_id, split in users.items()
            ]
            workers = min(len(tasks), os.cpu_count() or 1)
            print(f"n {state_count}  n_obs {observation_count}  workers {workers}")
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(train_one_student, task) for task in tasks]
                for finished, future in enumerate(as_completed(futures), start=1):
                    user_id, local, glob = future.result()
                    print(f"finished {finished}/{len(tasks)}  student {user_id}")
                    print(f"iteration {N_ITERATIONS - 1:02d}  local   {local.labeled()}")
                    print(f"iteration {N_ITERATIONS - 1:02d}  global  {glob.labeled()}")
            analyzer.plot(
                f"student_session_split_n{state_count}_obs{observation_count}",
                title=f"n={state_count}, n_obs={observation_count}. Each line trains on the earlier sessions of one student and scores the remainder.",
            )


if __name__ == "__main__":
    main()
