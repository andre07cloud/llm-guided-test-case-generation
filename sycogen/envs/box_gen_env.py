import gymnasium as gym
from abc import ABC, abstractmethod
from gymnasium import spaces
from sycogen.envs.abstract_env import AbstractCustomEnv
from sycogen.generators.box_scene_generator_variable import BoxSceneGenerator
import numpy as np
from tasks.pick_place import SycoPickPlace
import time
class BoxGenEnv(AbstractCustomEnv):
    """
    Abstract base class for a custom Gymnasium environment.
    Subclasses must implement all abstract methods.
    """


    def __init__(self, box_generator: BoxSceneGenerator, task: SycoPickPlace, max_steps: int = 30):
        """
        Initialize the environment.
        """

        #A3C . population based critic
        self.generator = box_generator
        self.box_num = 5 #self.generator.box_num
        self.box_types = 3
        self.all_tests = []
        self._step = 0
        self.task = task
        self.max_steps = max_steps
        super().__init__()


    def _init_observation_space(self) -> spaces.Space:
        """Define and return the observation space."""

        # Observation: here just a placeholder vector (customize as needed)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.box_num * 5 + 4,), dtype=np.float32)
        self.single_observation_space = self.observation_space

    def _init_action_space(self) -> spaces.Space:
        """Define and return the action space."""
        
        # action space: each box has 4 parameters (presence, x, y, rotation)
        # plus one for the light control (x, y, rotation, illumination)
        low = np.array([-1.0, -1.0, -1.0, -1.0, -1.0] * self.box_num + [-1.0, -1.0, -1.0, -1.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 1.0, 1.0] * self.box_num + [1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.single_action_space = self.action_space

    @property
    def l_b(self):
        """
        Lower bound of the action space.
        """
        type_low = 0
        select_low = 0
        x_low = self.generator.x_range[0]
        y_low = self.generator.y_range[0]
        r_low = 0
        light_x_low = -5
        light_y_low = -5
        light_r_low = -45
        lumen_low = self.generator.min_lumen
        low = np.array([type_low, select_low, x_low, y_low, r_low] * self.box_num + [light_x_low, light_y_low, light_r_low, lumen_low], dtype=np.float32)
        low[1] = 0.8 # Ensure at least one box is selected
        return low

    @property
    def u_b(self):
        """
        Upper bound of the action space.
        """
        type_high = self.box_types
        select_high = 1
        x_high = self.generator.x_range[1]
        y_high = self.generator.y_range[1]
        r_high = 180
        light_x_high = 5
        light_y_high = 5
        light_r_high = 45
        lumen_high = self.generator.max_lumen
        return np.array([type_high, select_high, x_high, y_high, r_high] * self.box_num + [light_x_high, light_y_high, light_r_high, lumen_high], dtype=np.float32)

    def reset(self, seed=None, options=None):
        """
        Reset the environment state.
        Should return a tuple: (observation, info)
        """
        self.all_tests = []
        self._step = 0
        observation = self.action_space.sample()
        return observation

    def _denormalize_action(self, action):
        """
        Denormalize the action to the range of box specifications.
        """

        denormalized_array = (action + 1) / 2 * (self.u_b - self.l_b) + self.l_b
        return denormalized_array
    def get_selection_mask(self, boxes):

        types = boxes[0::5]
       # unique_types = set(types)
        presence = boxes[1::5] 
        
        mask = presence > 0.5  # Presence of each box
        # Make selection_mask a 0 or 1 array
        mask = mask.astype(int)
        filtered_types = list(types[mask == 1])
        filtered_types = [int(t) for t in filtered_types]
        unique_types = set(filtered_types)


        type_dict = {i:0 for i in unique_types}
        print(f"Unique types {unique_types}")
        print(f"Types {filtered_types}")

        for t in filtered_types:
            print(f"Type {t}")
            #if mask[t]:
            type_dict[t] += 1
        print(f"Type dict {type_dict}")
        num_per_type = self.box_num
        selection_mask = np.zeros(self.generator.box_num, dtype=int)
        for i in range(self.box_types):
            if i in unique_types:
                to_set = type_dict[i]
                current_index = i*num_per_type
                ind_to_set = np.array(range(current_index, current_index + to_set))
                print(f"Setting indices {ind_to_set} to 1 for type {i}")
                selection_mask[ind_to_set] = 1



        return selection_mask

    def action2specification(self, action):
        """
        Convert action to box specifications.
        """
        action = self._denormalize_action(action)
        if len(action) != self.box_num * 5 + 4:
            raise ValueError(f"Action length {len(action)} does not match expected length {self.box_num * 5 + 4}")
        boxes = action[:self.box_num * 5]
        light = action[self.box_num * 5:]
        for i in range(0, len(boxes), 5):
            boxes[i] = int(round(boxes[i]))

        #select_mask = boxes[0::4] > 0.5  # Presence of each box
        select_mask = self.get_selection_mask(boxes)
        local_mask = boxes[1::5] > 0.5  # Presence of each box

        #make select_mask a 0 or 1 array
        select_mask = select_mask.astype(int)
        self.generator.selection_mask = select_mask
        print(f"Selection mask in env {select_mask}")
        print(f"Local mask {local_mask}")
        z_coord = self.generator.cent_point[2]
        box_positions = []
        for b in range(self.box_num):
            box_position = []
            if local_mask[b]:
                print(f"Box {b} selected")
                print(f"Test {boxes[b*5:b*5+5]}")
                x = boxes[b * 5 + 2]
                y = boxes[b * 5 + 3]
                orientation = boxes[b * 5 + 4]
                box_position.append([x, y, z_coord])
                box_position.append([0, 0, orientation])
                box_positions.append(box_position)
        test = [box_positions, light]
        return test, select_mask
    
    def _check_test_validity(self, test_boxes):
        """
        Check if the test is valid.
        """
        #if len(test_boxes) > 1:
        #taking x, y and rotation

        box_coordinates_list = [[box[0][0], box[0][1], box[1][2]] for box in test_boxes] #[test_boxes[0][0][0], test_boxes[0][0][1], test_boxes[0][1][2]]]
        #if len(test_boxes) > 1:
        valid = self.generator.is_valid(box_coordinates_list)
        # for box in test_boxes:
        #     current_box = [box[0][0], box[0][1], box[1][2]]
        #     box_fits = self.generator.box_fits(current_box, box_coordinates_list)
        #     if box_fits:
        #         print(f"Box {current_box} fits with existing boxes")
        #         box_coordinates_list.append(current_box)
        #     else:
        #         print(f"Box {current_box} does not fit with existing boxes")
        #         return False
        #         #box_coordinates_list.append([box[0][0], box[0][1], box[1][2]])

        return valid
    
    def get_distance_reward(self):
        pass

    def step(self, action) -> tuple:
        """
        Apply an action and return:
        observation, reward, terminated, truncated, info
        """
        test, select_mask = self.action2specification(action)

        
        valid_test = self._check_test_validity(test[0])
        
        done = self._step >= self.max_steps
        observation = action
        reward = -1
        if not valid_test:
            #print(f"Invalid test configuration: {test[0]}")
            return observation, reward, done, False, {"error": "Invalid test configuration"}
        
        self.task.modify_dynamic_objects(test[0], select_mask)
       # print(f"TEST LIGHT {test[1][3]}")
        self.task.modify_lights(light_intensity=float(test[1][3]), light_position=[test[1][0], test[1][1], 5], light_orientation=[0, test[1][2],0 ])

        time.sleep(0.1)
        true_boxes = self.task.get_ground_truth_detections()
        self.generator.visualize_test(save_name=self._step)
        if len(true_boxes) == 0:
            reward = 0
        else:
            reward = 1/min(true_boxes)
        self._step += 1
       
        info = {"true_boxes": true_boxes, "select_mask": select_mask}
        self.all_tests.append(action)
        reward += self.get_distance_reward()

        return observation, reward, done, False, info



    def render(self):
        """Render the environment (optional)."""
        pass

    def close(self):
        """Clean up resources."""
        pass
