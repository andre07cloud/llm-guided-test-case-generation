import numpy as np
from sycogen.crossover.abstract_crossover import AbstractCrossover
import copy


class OnePointCrossover(AbstractCrossover):
    def __init__(self, cross_rate: float = 0.9):
        super().__init__(cross_rate)


    def _do_crossover(self, problem, a, b) -> tuple:

        test_a = copy.deepcopy(a)
        test_b = copy.deepcopy(b)

        validator = problem.executor.test_validator
        #n_var = problem.n_var
        n_var  = len(a[0])

        a_0 = test_a[0]
        b_0 = test_b[0]

        n = np.random.randint(1, n_var)
        off_a_0 = a_0[:n] + b_0[n:]#list(np.concatenate([a_0[:n], b_0[n:]]))
        off_b_0 = b_0[:n] + a_0[n:] #list(np.concatenate([b_0[:n], a_0[n:]]))
        off_a = np.array([off_a_0, b[1]], dtype=object)
        off_b = np.array([off_b_0, a[1]], dtype=object)

        is_valid_a, _ = validator.is_valid(off_a)
        is_valid_b,_ = validator.is_valid(off_b)

        if not(is_valid_a):
            off_a = a 
        if not(is_valid_b):
            off_b = b
        
        return off_a, off_b