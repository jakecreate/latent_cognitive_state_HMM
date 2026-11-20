"""
The evaluator's role is to take a result and an observation or set of observations, and compute via some heuristic and evaluation of the model.

A very trivial example is the log liklihood of a result given the observations, 
A non-trivial example would be the log liklihood of all sets of observations to determine generality. 

"""
from solver.data_processor import Observations
from solver.algorithm_solver import Result

class Evaluator:
    def evaluate(self, observations: Observations | list[Observations], results: Result) -> float:
        user_id = observations[0].metadata["user_id"]
        raise NotImplementedError

