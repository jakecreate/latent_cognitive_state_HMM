"""
The data processor class will load the data from file or pre-load the data if the dataset file has not been downloaded in the dataset/ directory.
It will then handle the creation of observations from the data O_T. In two paradigms, it will load different sessions of observations O_{t, k}
In order to be expansive and to not perform constant modifications of the base class, I will be seperating the process into a Data Loader, Data Transformer
and Data Interpreter. 

The Data Loader will simply load the data from the specific format. 
The Data Interpreter transform the loaded data and will represent the data as observations. 
"""

import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

@dataclass
class Observations:
    observations: list[int] # Tx1 observations array, for now, we will simplify to say they are just integer representations of some set.
    dimensions: int # Dimension of the possible observations set eg {0, 1, 2, 3} has dimension = 4
    descriptions: Optional[list[str]] # If we want to interpret results later we can label what we mean by each integer as labels.


# Here is an abstract class for an interpreter, you use this to perform heuristics to transform the data into observations.
class DataInterpreter:
    def interpret(data: list[pd.DataFrame]) -> Observations:
        raise NotImplemented

# For the case where we may have multiple sets of observations
# class MultiObservationInterpreter:
#     def interpret(data: list[pd.DataFrame]) -> list[Observations]:
#         raise NotImplemented


# This abstract data loader will allow you to pick and choose from different files if correlation is needed for an experiment.
class DataLoader:
    def __init__(self, file_names: list[str], data_path:  Path = Path("./dataset/")):
        self.file_names = file_names
        self.data_path = data_path

    # Using the file names relevant and the path to the data, load the data into varios pd.Dataframe objects
    # I would suggest universally loading as data frames, and handling the transformation into numpy downstream.
    def load_dataframes(self) -> list[pd.DataFrame]:
        raise NotImplementedError

    # Download the data and store it in the directory. 
    # If the process is more involved than an http request, 
    # raise Exception("Follow the instructions in the README to download the data")
    def fetch_data(self) -> None:
        raise NotImplementedError

    # Intermediate handler to check if the data is already loaded.
    def load_dataframes(self) -> list[pd.DataFrame]:
        if not self.path.exists():
            self.fetch_data()
            assert self.path.exists()
        return self.load_dataframes()


class DataProcessor:
    def __init__(self,  loader: DataLoader, interpreter: DataInterpreter ):
        self.interpreter = interpreter
        self.loader = loader

    def process_data(self) -> Observations | list[Observations]:
        dataframes = self.load_dataframes(self)
        return self.interpreter.interpret(dataframes)
    