"""
Orchestrator will handle the end to end process of data acquisition, algorithm running in different paradigms, and evaluation.
The simplest orchestrator will gather a set of observations, run HMM once to get the transition probabilities and evaluate the model.
More complex orchestrators will feed forward a last iterations states as the initialization of then next inference of another set of observation,
or run the algorithm on different sets of observations, to find the best performing model. 
"""

from solver.data_processor import DataProcessor, Observations
from solver.algorithm_solver import AlgorithmSolver, Result
from solver.evaluator import Evaluator
from dataclasses import dataclass

@dataclass
class Experiment:
    observations: Observations
    result: Result
    evaluation: float


class Orchestrator:
    def __init__(
        self, 
        processor: DataProcessor,
        solver: AlgorithmSolver,
        evaluator: Evaluator,
    ):
        self.processor = processor
        self.solver = solver
        self.evaluator = evaluator

    def orchestrate(self) -> Experiment:
        observations: Observations | list[Observations] = self.processor.process_data()
        # For simplicity we will keep the set of observations set to 1.
        if isinstance(observations, list):
            observations = observations[0]
        result: Result = self.solver.solve(observations)
        evaluation: float = self.evaluator.evaluate(observations, result)
        return Experiment(observations, result, evaluation)
        