"""
Orchestrator will handle the end to end process of data acquisition, algorithm running in different paradigms, and evaluation.
The simplest orchestrator will gather a set of observations, run HMM once to get the transition probabilities and evaluate the model.
More complex orchestrators will feed forward a last iterations states as the initialization of then next inference of another set of observation,
or run the algorithm on different sets of observations, to find the best performing model. 
"""

from solver.data_processor import DataProcessor, DataInterpreter, DataLoader, Observations
from solver.algorithm_solver import AlgorithmSolver, Result
from solver.evaluator import Evaluator
from solver.writer import Writer, Experiment


class Orchestrator:
    def __init__(
        self, 
        loader: DataLoader,
        interpreter: DataInterpreter,
        solver: AlgorithmSolver,
        evaluator: Evaluator,
        writer: Writer,
    ):
        self.data_processor = DataProcessor(loader, interpreter)
        self.interpreter = interpreter
        self.solver = solver
        self.evaluator = evaluator
        self.writer = writer

    def orchestrate(self) -> None:
        observations: Observations | list[Observations] = self.data_processor.process_data()
        # For simplicity we will keep the set of observations set to 1.
        if isinstance(observations, list):
            observations = observations[0]
        result: Result = self.solver.solve(observations)
        evaluation: float = self.evaluator.evaluate(observations, result)
        self.writer.save_experiment(Experiment(observations, result, evaluation))
        