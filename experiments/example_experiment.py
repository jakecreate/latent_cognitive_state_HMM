
from solver.orchestrator import Orchestrator
from solver.data_processor import DataInterpreter, DataLoader, Observations
from solver.algorithm_solver import AlgorithmSolver, Result
from solver.evaluator import Evaluator
from solver.writer import Writer
import pandas as pd
from pathlib import Path

class ExampleInterpreter(DataInterpreter):
    def interpret(self, dataframes: list[pd.DataFrame]) -> Observations:
        primary_dataframe = dataframes[0]
        T = len(primary_dataframe[0])
        labels = ["active", "sleepy", "something"]
        return Observations(primary_dataframe[0], T, labels)

class ExampleEvaluator(Evaluator):
    def evaluate(self, observations: Observations | list[Observations], results: Result) -> float:
        return 1.0


FILE_NAMES = ["data_file_1.csv", "data_file_2.csv"]

if __name__ == "__main__":
    orchestrator = Orchestrator(
        loader=DataLoader(
            file_names= FILE_NAMES
        ),
        interpreter=ExampleInterpreter(),
        solver=AlgorithmSolver(n=10),
        evaluator=ExampleEvaluator(),
        writer=Writer(
            Path("experiment_data/")
        ),
    )
    orchestrator.orchestrate()