from pathlib import Path

from solver.orchestrator import Orchestrator, Experiment
from solver.observation_generator import ObservationGenerator
from solver.algorithm_solver import AlgorithmSolver
from solver.evaluator import Evaluator

ROOT = Path(__file__).resolve().parents[2]

orchestrator = Orchestrator(
    processor=ObservationGenerator(
        dataset_dir=str(ROOT / "dataset"),
        bin_size=15,
        minimum_duration=30,
        user_id=2, 
        n_obs=3
    ),
    solver=AlgorithmSolver(n=10),
    evaluator=Evaluator(),
)

experiment: Experiment = orchestrator.orchestrate()
