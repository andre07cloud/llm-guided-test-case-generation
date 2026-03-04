import abc
from abc import ABC



class SycoModel(ABC):
    def __init__(self, model_file:str=None) -> None:
        super().__init__()
        self.model_file = model_file

    

    @abc.abstractmethod
    def predict(self, input_data):
        pass

    