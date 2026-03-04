from sycogen.mutation.abstract_mutation import AbstractMutation
import numpy as np
import random
import copy

class BoxMutation(AbstractMutation):
    '''
    Some mutation ideas borrowed from:
    https://github.com/ERATOMMSD/frenetic-sbst21/blob/main/src/generators/random_frenet_generator.py
    '''
    def __init__(self, mut_rate: float = 0.4):
        super().__init__(mut_rate)
        

    def _do_mutation(self, x, problem) -> np.ndarray:
        test = copy.deepcopy(x)
        self.generator = problem.executor.generator
        self.validator = problem.executor.test_validator
        self.lumen_range = [self.generator.min_lumen, self.generator.max_lumen]
        self.lumen_range_size = abs(self.generator.max_lumen - self.generator.min_lumen)
        self.x_range = self.generator.x_range
        self.x_range_size = abs(self.x_range[1] - self.x_range[0])
        self.y_range = self.generator.y_range
        self.y_range_size = abs(self.y_range[1] - self.y_range[0])
        self.rotation_range = [90 - self.generator.max_rotation, 90 + self.generator.max_rotation]
        self.rot_size = abs(self.rotation_range[1] - self.rotation_range[0])

        possible_mutations = [
            self._random_modification,
            self._replace_box,
        ]

        mutator = np.random.choice(possible_mutations)

        mutated_x = mutator(test)
        is_valid, _ = self.validator.is_valid(mutated_x)
        if is_valid:
            return mutated_x
        else:
            return x
    
    def _normilize_within_range(self, val, min_val, max_val):
        val = max(min_val, val)
        val = min(val, max_val)
        return val
    


    def _random_modification(self, test):
        

        k = random.randint(1, len(test[0]))
        indexes = random.sample(range(len(test[0])), k)
        modified_test = test.copy()
        for i in indexes:
          
            modified_test[0][i][0][0] += np.random.choice([-self.x_range_size/10, self.x_range_size/10]) 
            modified_test[0][i][0][0] = self._normilize_within_range(modified_test[0][i][0][0],self.x_range[0], self.x_range[1] )
            modified_test[0][i][0][1] += np.random.choice([-self.y_range_size/10, self.y_range_size/10]) 
            modified_test[0][i][0][1] = self._normilize_within_range(modified_test[0][i][0][1],self.y_range[0], self.y_range[1] )
            modified_test[0][i][1][2] += np.random.choice([-self.rot_size/10, self.rot_size/10]) 
            modified_test[0][i][1][2] = self._normilize_within_range(modified_test[0][i][1][2],  self.rotation_range[0],  self.rotation_range[1] )

        modified_test[1] += (np.random.choice([-self.lumen_range_size/10, self.lumen_range_size/10]))
        modified_test[1] = self._normilize_within_range(modified_test[1], self.lumen_range[0], self.lumen_range[1])

        return modified_test
    
    def _replace_box(self, test):
        k = random.randint(0, len(test[0])-1)
        test[0].pop(k)
        z_coord = self.generator.cent_point[2]

        box_coordinates_list = [x[0][:2] for x in test[0]]

        while len(test[0]) < (self.generator.box_num):
            box_position = []
            x = random.uniform(self.x_range[0], self.x_range[1])
            y = random.uniform(self.y_range[0], self.y_range[1])
            to_include = self.generator.box_fits([x, y],box_coordinates_list)
            if to_include:
                box_coordinates_list.append([x,y])
                box_position.append([x, y, z_coord])
                orientation = float(np.random.choice(np.arange(self.rotation_range[0], self.rotation_range[1], 5)))#random.uniform(0, self.max_rotation)
                box_position.append([0, 0, orientation])
                test[0].append(box_position)

        return test

        
