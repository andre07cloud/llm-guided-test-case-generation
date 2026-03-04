import os
import yaml
import math
import torch

import numpy as np
import omni.isaac.core.utils.rotations as rotation_utils

from typing import Union
from gymnasium import spaces

from omni.isaac.core.prims.xform_prim import XFormPrim
from omni.isaac.core.materials.omni_pbr import OmniPBR
from omni.isaac.core.utils.viewports import set_camera_view
from omni.isaac.core.utils.stage import add_reference_to_stage

from robots.manipulator import SycoManipulator
from tasks.pick_place import SycoTask


class SycoRLTask(SycoTask):
    """ The class provides a wrapper for RL environments.

    NOTE: So far the cloner is not used with this class.
    NOTE: The class adopts OpenAI Gym's interface to connect to StableBaselines3 RL library.
    """
    def __init__(self, name, offset=None, config_file_name: Union[str, None] = 'rl_arm_config.yaml') -> None:

        # trigger __init__ of parent class
        SycoTask.__init__(self, name=name,
                          config_path=os.path.join(os.path.dirname(__file__), config_file_name))

        # Read assets path
        self._assets_path = self._config['assets_path']

        # Task-specific parameters
        self._kinova_position = [-0.04, 0.257, 0.639]
        self._kinova_orientation = [0.707, 0, 0, 0.707]
        self._kinova_usd = "/isaac-sim/standalone_examples/api/omni.isaac.gym/kinova_robot.usd"

        # TODO: Set torque limitations based on real robot in config file
        self._max_joint_torques = [400, 350, 300, 300, 300, 300]

        # values used for defining RL buffers
        # end effector position (3) + end effector orientation (3) + joints position (6) + joints velocity (6)
        self._num_observations = 3 + 3 + 6 + 6

        # joint efforts (6)
        self._num_actions = 6

        # processing device
        self._device = "cuda:0"
        self.num_envs = 1 # Fix to 1 for now

        # a few class buffers to store RL-related states
        self.obs = torch.zeros((self.num_envs, self._num_observations))
        self.resets = torch.zeros((self.num_envs, 1))
        self.progress = 0

        # set the action and observation space for RL
        # to be multiplied by the max torque
        self.action_space = spaces.Box(
            np.ones(self._num_actions, dtype=np.float32) * -1.0, np.ones(self._num_actions, dtype=np.float32) * 1.0
        )

        self.observation_space = spaces.Box(
            np.ones(self._num_observations, dtype=np.float32) * -np.Inf,
            np.ones(self._num_observations, dtype=np.float32) * np.Inf,
        )


    def set_up_scene(self, scene) -> None:
        """
        This function sets up a scene in a Python program.

        Args:
          scene (Scene): A particular simulation scene.
        """

        super().set_up_scene(scene)

        # add a ground plane
        scene.add_ground_plane(size=100, z_position=0)

        # create the scene
        scene_config = self._config['scene']
        obj = self._add_object(os.path.join(self._assets_path, scene_config['usd_path']),
                               scene_config['name'], scene_config['scale'], scene_config['position'],
                               scene_config['orientation'], label=scene_config['name'], material=None)
        self._task_objects[obj.name] = obj

        # read static objects config
        static_objects_config = self._config['static_objects']

        # add static objects and robot from usd
        for object_config in static_objects_config:
            obj = self._add_object(os.path.join(self._assets_path, object_config['usd_path']),
                               object_config['name'], object_config['scale'], object_config['position'],
                               object_config['orientation'], label=object_config['name'], material=None)

            self._task_objects[obj.name] = obj

        # TODO: Using ArticulationView wrapper for our kinova enables parallelization in future
        self._kinova = SycoManipulator(manipulator="kinova_link6")

        # add kinova ArticulationView to the Scene
        scene.add(self._kinova)

        # set default camera viewport position and target
        self.set_initial_camera_params()
        self._move_task_objects_to_their_frame()

    def set_initial_camera_params(self, camera_position=[10, 10, 3], camera_target=[0, 0, 0]):
        set_camera_view(eye=camera_position, target=camera_target, camera_prim_path="/OmniverseKit_Persp")

    def post_reset(self):

        # randomize all envs
        self.reset()

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self._device)
        num_resets = len(env_ids)

        # TODO: For now everything is set to zero
        # randomize DOF positions and velocities
        pos = torch.zeros((num_resets, self._kinova.num_dof), device=self._device)
        vel = torch.zeros((num_resets, self._kinova.num_dof), device=self._device)

        # apply resets
        self._kinova.set_joint_positions(pos)
        self._kinova.set_joint_velocities(vel)

        # bookkeeping
        self.resets[env_ids] = 0

    def pre_physics_step(self, actions) -> None:
        reset_env_ids = self.resets.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self.reset(reset_env_ids)

        actions = torch.tensor(actions, device=self._device)

        efforts = actions * 500 - 250

        self._kinova.set_joint_efforts(efforts) # TODO: Switch to apply_action method instead

        self.progress += 1

    def get_observations(self):
        # Joint positions and velocities
        joint_pos = self._kinova.get_joint_positions()
        joint_vel = self._kinova.get_joint_velocities()

        ef_pos, ef_rot = self._kinova.end_effector.get_world_pose()
        ef_rot = torch.tensor(rotation_utils.quat_to_euler_angles(ef_rot))

        self.obs = torch.cat((joint_pos, joint_vel, ef_pos, ef_rot), dim=0)

        return self.obs

    def calculate_metrics(self) -> None:

        joint_pos = self.obs[:6]
        joint_vel = self.obs[6:12]

        ef_pos = self.obs[12:15]
        ef_rot = self.obs[15:]

        # TODO: hardcoded goal
        goal_pos = torch.tensor([0.26, 0.8, 0.4])
        goal_rot = torch.tensor([np.pi, 0, 0])

        # reward on only end-effector position and orientation
        reward = 1 - torch.norm(goal_pos - ef_pos) - 0.1 * torch.norm(goal_rot - ef_rot)
        reward = torch.tensor([0]) if reward.item() < 0 else reward

        return reward.item()

    def is_done(self) -> None:
        # reset the robot if it's way too far from the target
        # TODO: For now we don't mark as done!

        if self.progress > 1000:
            self.progress = 0
            return True
        return False

    def _add_object(self, usd_path, name, scale, position, orientation, label="", material=None):
        """Add an object to the scene, whether static or dynamic.

        Args:
            usd_path (str): Path to the usd file of the object.
            name (str): Name of the object. Must be unique.
            scale (np.array): Scale of the object.
            position (np.array): Position of the object in world frame.
            orientation (np.array): Orientation of the object in Quaternions.
            label (str, optional): Object label. Defaults to "".
            material (OmniPBR, optional): Type of material. Defaults to None.
        """

        prim_path = os.path.join('/World/', name)
        add_reference_to_stage(prim_path=prim_path, usd_path=usd_path)
        xform_prim = XFormPrim(prim_path, scale=np.array(scale))

        # Add color to objects
        if material is not None:
            color = np.random.choice([0, 0.5, 1, 1.5, 2], size=3)
            material = OmniPBR("/Looks/Material_"+ label, name="material_" + label, color=color)
            xform_prim.apply_visual_material(material)

        # Set mesh transform
        xform_prim.set_world_pose(position=np.array(position), orientation=np.array(orientation))

        return xform_prim