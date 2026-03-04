from sycogen.problems.abstract_problem import AbstractProblem
import logging #as log
from sycogen.executors.abstract_executor import AbstractExecutor
import time
log = logging.getLogger(__name__)

class BoxSceneProblem(AbstractProblem):
    def __init__(self, executor: AbstractExecutor, n_var: int=2, n_obj=1, n_ieq_constr=1, min_fitness = 1.25):
        super().__init__(executor, n_var, n_obj, n_ieq_constr)
        self.min_fitness = min_fitness


    def _evaluate(self, x, out, *args, **kwargs):
        test = x
        start = time.time()
        fitness = self.executor.execute_test(test)
        log.debug(f"Time to evaluate: {time.time() - start}")
        log.info(f"Fitness output: {fitness}")
        out["F"] = fitness
        out["G"] = self.min_fitness - fitness * (-1)