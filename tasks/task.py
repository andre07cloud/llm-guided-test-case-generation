import yaml
import abc

from typing import Dict, Union

from omni.isaac.core.tasks import BaseTask


class SycoTask(BaseTask, abc.ABC):
    """ Interface class for task management, both Sim and Gym tasks are expected
    to be handled by this interface.
    """

    def __init__(self, name: str = 'test', config_path: Union[str, None] = None,
                 task_params: Union[Dict, None] = None):
        """ Initialize the SycoTask class. This includes a call to Isaac's Base Task class as well as
        loading configurations.
        """

        # Store task name and params
        self._name: str = name
        self._robot = None
        self._step = 0

        # Read the config file
        self._config = None
        if config_path is not None:
            with open(config_path, 'r') as file:
                self._config = yaml.safe_load(file)

        # Read assets path
        self._assets_path = self._config['assets_path']

        # Store dynamic object properties
        self._task_params = task_params
        self._done = False

        # Super class init
        super().__init__(name=self._name)

    def set_up_scene(self, scene):
        """ Set up all the static and dynamic objects of the scene. Domain randomization could be a part of this function.

        scene (Scene): The scene object for simulation.
        """
        super().set_up_scene(scene)

    @abc.abstractmethod
    def reset(self):
        """ Reset the environment. This should prepare the environment to carry on additional training as if the simulation
        is re-running from scratch.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def get_observations(self):
        """ Get the observation vector. This can be a tensor in case of Gym Envs and RL, or just a simple dictionary.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def is_done(self):
        """ Mark if the objective is achieved or not.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def calculate_metrics(self):
        """ Metrics can be reward functions, something to indicate task is complete. For pick and place for instance, it could be
        that all boxes are placed.
        """
        raise NotImplementedError