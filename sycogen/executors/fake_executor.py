


from sycogen.executors.abstract_executor import AbstractExecutor
from sycogen.validators.abstract_validator import AbstractValidator
import json
import subprocess
import logging
import re
log = logging.getLogger(__name__)


class FakeExecutor(AbstractExecutor):
    """
    Class for executing the test scenarios in the BeamNG simulator
    """
    def __init__(self, generator, test_validator: AbstractValidator= None, results_path: str = None):
        super().__init__(generator, test_validator, results_path)

    def _execute(self, test) -> float:

        fitness = 0

        return fitness