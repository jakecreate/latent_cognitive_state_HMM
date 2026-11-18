"""
The evaluator's role is to take a result and an observation or set of observations, and compute via some heuristic and evaluation of the model.

A very trivial example is the log liklihood of a result given the observations, 
A non-trivial example would be the log liklihood of all sets of observations to determine generality. 

"""
from data_processor import Observations
from algorithm_solver import Result

class Evaluator:
    def evaluate(self, observations: Observations, results: Result) -> float:
        raise NotImplementedError

# Some evaluations may involve evaluating over different sets of observations. This will be what we use in that scenario
# class Evaluator:
#     def evaluate(self, observations: list[Observations], results: Result) -> float:
#         raise NotImplementedError