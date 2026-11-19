# The writer serves the purpose of saving the results of our experiements into different directories, saving the transition and observation matrices
# And the results of each iteration. This will handle any generic plotting and save all information in a way that can store the results for interpretation later.
from pathlib import Path
from solver.data_processor import Observations
from solver.algorithm_solver import Result
from typing import Optional
from dataclasses import dataclass


@dataclass
class Experiment:
    observations: Observations
    result: Result
    evaluation: float


class Writer:
    def __init__(self, experiment_directory: Path):
        self.experiment_directory = experiment_directory

    def save_experiment(self, experiment: Experiment, iteration: Optional[int] = None) -> None:
        raise NotImplementedError

    # TODO figure out what we want to plot or show on the papter.
    def plot_something(self, *args, **kwargs) -> None:
        raise NotImplementedError