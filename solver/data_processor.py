"""
The data processor class will load the data from file or pre-load the data if the dataset file has not been downloaded in the dataset/ directory.
It will then handle the creation of observations from the data O_T. In two paradigms, it will load different sessions of observations O_{t, k}
In order to be expansive and to not perform constant modifications of the base class, I will be seperating the process into a Data Loader, Data Transformer
and Data Interpreter. 

The Data Loader will simply load the data from the specific format. 
The Data Interpreter transform the loaded data and will represent the data as observations. 
"""

from dataclasses import dataclass
from typing import Any, Optional
from abc import abstractmethod

@dataclass
class Observation:
    observations: list[int] # Tx1 observations array, for now, we will simplify to say they are just integer representations of some set.
    dimensions: int # Dimension of the possible observations set eg {0, 1, 2, 3} has dimension = 4
    descriptions: Optional[list[str]] # If we want to interpret results later we can label what we mean by each integer as labels.
    metadata: dict[str, Any]
    testing: bool = False # Whether this observation set is purely for testing or training the model. Default is training, we will later designate random choices for testing and evaluating

class DataProcessor:
    def __init__(self, dataset_dir: str):
        self.dir = dataset_dir

    @abstractmethod
    def process_data(self, *args, **kwargs) -> list[Observation]:
        raise NotImplementedError
    