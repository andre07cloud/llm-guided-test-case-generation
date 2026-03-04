import gymnasium as gym
from abc import ABC, abstractmethod
from gymnasium import spaces

class AbstractCustomEnv(gym.Env, ABC):
    """
    Abstract base class for a custom Gymnasium environment.
    Subclasses must implement all abstract methods.
    """

    def __init__(self):
        super().__init__()
        self._init_observation_space()
        self._init_action_space()

    @abstractmethod
    def _init_observation_space(self) -> spaces.Space:
        """Define and return the observation space."""
        pass

    @abstractmethod
    def _init_action_space(self) -> spaces.Space:
        """Define and return the action space."""
        pass

    @abstractmethod
    def reset(self, seed=None, options=None):
        """
        Reset the environment state.
        Should return a tuple: (observation, info)
        """
        pass

    @abstractmethod
    def step(self, action):
        """
        Apply an action and return:
        observation, reward, terminated, truncated, info
        """
        pass

    @abstractmethod
    def render(self):
        """Render the environment (optional)."""
        pass

    @abstractmethod
    def close(self):
        """Clean up resources."""
        pass
