import os
import yaml
import numpy as np

from random import uniform
from typing import List, Dict, Union

from omni.isaac.core.prims import RigidPrim
from omni.isaac.core.scenes.scene import Scene
from omni.isaac.core.prims.xform_prim import XFormPrim
from omni.isaac.core.materials.omni_pbr import OmniPBR
from omni.isaac.core.materials import VisualMaterial

from omni.isaac.core.utils import bounds
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.utils.prims import is_prim_path_valid, delete_prim
from omni.isaac.core.utils.semantics import add_update_semantics, remove_all_semantics
from omni.isaac.core.utils.rotations import gf_quat_to_np_array, euler_angles_to_quat
from omni.isaac.core.utils.prims import get_prim_at_path, set_prim_property
import omni.usd
from pxr import UsdGeom
import omni
from pxr import UsdShade, Sdf, Gf
from robots.manipulator import SycoManipulator
from tasks.task import SycoTask


class SycoPickPlace(SycoTask):
    """Pick and place task costumed for special use cases.

    TODO: Need a class to handle object properties in an organized manner.
    TODO: Need a parent class to handle task params, yaml files, and also provide some interface for RL and normal tasks.

    Key elements of each pick place task are:
        1. Robot: Should be defined within robots.manipulator package.
        2. Scene: Can be defined within a task or independently based on requirements.
        3. Objects: Initial and target position of objects.
        4. Operation (optional): Special manipulation or trajectory optimization feature before placement.
    """

    def __init__(self, name: str = "pick-place-task", task_params: Dict[str, List[np.ndarray]] = None,
                 config_file_name: Union[str, None] = 'pick_place_config.yaml') -> None:
        """Initialize a pick and place task.

        Args:
            name (str): Task name used to distinguish between multiple tasks.
            task_params (Dict[str, List[np.ndarray]]): Essentially multiple poses indicating exact
                pick and place locations:

                # TODO: can task param be a class?

                task_params = {
                    dynamic_object_type: {
                        object_id: int,
                        pick_position: np.ndarray,
                        pick_orientation: np.ndarray,
                        place_position: np.ndarray,
                        place_orientation: np.ndarray
                    }
                }

                If None, default values will be employed for a demo.
        """
        SycoTask.__init__(self, name=name,
                          config_path=os.path.join(os.path.dirname(__file__), config_file_name))
        

        self.task_objects = {}  # Dictionary to hold task objects
        self.all_dynamic_obj_pos_rot = []


    def set_up_scene(self, scene: Scene):
        """ Set up static and dynamic scene objects.
        """

        self._set_up_static_scene(scene=scene)
        points = self._set_up_dynamic_scene(scene=scene)
        print("Dynamic objects are set up")
        return points

    def _set_up_static_scene(self, scene: Scene):
        """ Set up static objects in the scene.

        Only the robot and static objects need to be added using this function.
        Args:
            scene (Scene): The simulation scene object if available. Defaults to None.
        """

        # Add a ground plane
        scene.add_ground_plane(size=100, z_position=0)

        # Create the scene
        scene_config = self._config['scene']
        obj = self._add_object(os.path.join(self._assets_path, scene_config['usd_path']),
                               scene_config['name'], scene_config['scale'], scene_config['position'],
                               scene_config['orientation'], label=scene_config['name'], material=None)
        self._task_objects[obj.name] = obj

        # Read static objects config
        static_objects_config = self._config['static_objects']

        # Add static objects and robot from usd
        for object_config in static_objects_config:
            obj = self._add_object(os.path.join(self._assets_path, object_config['usd_path']),
                               object_config['name'], object_config['scale'], object_config['position'],
                               object_config['orientation'], label=object_config['name'], material=None)

            self._task_objects[obj.name] = obj

        # Create the robot handler
        self._robot = self.set_robot(scene)
        self._move_task_objects_to_their_frame()

    def _set_up_dynamic_scene(self, scene: Scene, random_placement: bool = True):
        """ Set up dynamic objects in the scene.

        TODO: We need to move random placement higher up and treat this as part
        of domain randomization. The current functions will just place dynamic
        objects and should not be bothered by randomization.

        Args:
            scene (Scene): The simulation scene.
        """

        cent_point = self._config['zone']['center_point']
        deviation_x = self._config['zone']['side_size_x']
        deviation_y = self._config['zone']['side_size_y']
        height = self._config['zone']['height']

        bb_cache = bounds.create_bbox_cache()
        bound_box_dict = {}

        dynamic_prim_paths = []
        dynamic_objects = self._config['dynamic_objects']

        for obj in dynamic_objects:
            usd_path = obj['usd_path']
            obj_count = obj['quantity']
            scale = obj['scale']
            colors = obj['colors']
            usd_file_path = os.path.join(self._assets_path, f"{usd_path}.usd")
            label = os.path.splitext(os.path.basename(usd_path))[0]

            for dynamic_object_id in range(obj_count):
                name = f'{label}_{dynamic_object_id}'
                prim_path = "/World/" + name
                print(f"Adding dynamic object {prim_path}")

                dynamic_prim_paths.append(prim_path)

                if random_placement:
                    collision = True
                    while collision:
                        self._add_objects_rnd(usd_file_path, name, scale, cent_point[0], cent_point[1], cent_point[2],
                                              deviation_x, deviation_y, height, label)
                        bound_box, bb_cache = SycoPickPlace.get_bound_box(prim_path, bb_cache) # TODO: Move this function out of the task
                        bound_box_dict[name] = bound_box

                        collision = SycoPickPlace.collision_present(bound_box_dict, name)
                        #if collision:
                        #    delete_prim(prim_path)
                        collision = False
                else:
                    pass

        prims_list = [RigidPrim(i) for i in dynamic_prim_paths]
        points_list = np.array([p.get_world_pose()[0] for p in prims_list])

        self._move_task_objects_to_their_frame()
        return points_list

    def set_robot(self, scene: Scene, manipulator: SycoManipulator = None,
                  default_state: np.ndarray = np.array([-1.57, 0, 0, 0, 0, 0])):

        # Default manipulator is kinova-link6
        if manipulator is None:
            manipulator = SycoManipulator(manipulator="kinova_link6", gripper="ur10")

        manipulator.set_joints_default_state()
        scene.add(manipulator)

        return manipulator

    def get_robot(self) -> SycoManipulator:
        """This function returns the SycoManipulator object representing a robot.

        Returns:
          An instance of the class `SycoManipulator` is being returned.
        """
        return self._robot

    def set_params():
        # TODO: Set task params here
        return

    @property
    def params(self) -> dict:
        """Returns the task parameters stored in the `__task_params` attribute.

        Returns:
          Dict: `__task_params` attribute
        """
        return self.__task_params

    def get_observations(self) -> dict:
        """ Get observations of the current task.

        # TODO: Check if the list of observations are complete.

        Returns:
            dict: [description]
        """
        return

    def calculate_metrics(self) -> dict:
        """[summary]"""
        # TODO: Implement
        raise NotImplementedError

    def is_done(self) -> bool:
        """[summary]"""

        return self._done

    def reset(self) -> bool:
        """[summary]"""
        # TODO: Implement
        raise NotImplementedError

    def _add_object(self, usd_path, name, scale, position, orientation, label="", material=None):
        """Add an object to the scene, whether static or dynamic.

        Args:
            usd_path (_type_): _description_
            name (_type_): _description_
            scale (_type_): _description_
            position (_type_): _description_
            orientation (_type_): _description_
            label (str, optional): _description_. Defaults to "".
            material (_type_, optional): _description_. Defaults to None.
        """

        prim = add_reference_to_stage(prim_path="/World/" + name, usd_path=usd_path)
        xform_prim = XFormPrim("/World/" + name, scale=np.array(scale))

        if "box" in name:
            #print(f"Adding box {name}")
            add_update_semantics(xform_prim.prim, semantic_label="box")
        if len(orientation) == 4:
            orientation = np.array(orientation, dtype=np.float32)
        else:
            print(f"OBJECT ROTAION: {orientation}")
            orientation = euler_angles_to_quat(np.array(orientation), degrees=True)
        # Add color to objects
        if material is not None:
            material = OmniPBR("/Looks/Material_" + label, name="material_" + label, color=np.array(material))
            xform_prim.apply_visual_material(material)

        # Set mesh transform
        xform_prim.set_world_pose(position=np.array(position), orientation=np.array(orientation))
        #if "camera" in name:
        #    set_prim_property("/World/" + name, property_name="physxRigidBody:disableGravity", property_value=True)
        remove_all_semantics(xform_prim.prim)
        return xform_prim
    def _modify_object(self, name, position, orientation, scale=None):
        """Modify an object in the scene.

        Args:
            name (_type_): _description_
            position (_type_): _description_
            orientation (_type_): _description_
        """
        prim_path = "/World/" + name

        
        if scale == "None":
            xform_prim = XFormPrim("/World/" + name) 
        else:
            xform_prim = XFormPrim("/World/" + name, scale=np.array(scale))

        if len(orientation) == 4:
            orientation = np.array(orientation, dtype=np.float32)
        else:
             orientation = euler_angles_to_quat(np.array(orientation), degrees=True)


        #print(f"Modifying object {prim_path} with position {position} and orientation {orientation}")
        
        xform_prim.set_world_pose(position=np.array(position), orientation=np.array(orientation))
        try:
            set_prim_property(prim_path, property_name="physxRigidBody:disableGravity", property_value=True)
        except Exception as e:
            print(f"Error setting prim property: {e}")
        #xform_prim.set_mass(5) # Only RigidPrim has set_mass method

    def _add_objects_rnd(self, usd_path, name, scale, x, y, z, deviation_x, deviation_y, height, label):

        prim_path = "/World/" + name
        prim = add_reference_to_stage(prim_path=prim_path, usd_path=usd_path)
        #xform_prim = RigidPrim(prim_path, scale=np.array(scale)) # TODO: Why not stay with XFormPrim?
        if scale == "None":
            xform_prim = XFormPrim("/World/" + name) 
        else:
            xform_prim = XFormPrim("/World/" + name, scale=np.array(scale)) #RigidPrim(prim.GetPath()) 
        #color = np.random.choice([0, 0.5, 1, 1.5, 2], size=3)
        #material = OmniPBR("/Looks/Material_"+ label, name="material_" + label, color=color)
        #xform_prim.apply_visual_material(material)
        add_update_semantics(xform_prim.prim, semantic_label=label)

        x_ran = uniform(x - deviation_x, x + deviation_x)
        y_ran = uniform(y - deviation_y, y + deviation_y)
        z_ran = uniform(z, z + height)
        position = [x_ran, y_ran, z_ran]

        

        xform_prim.set_world_pose(position=np.array(position), orientation=np.array([0.707,0.707, 0, 0])) #, orientation=np.array([0.707, 0, 0, 0.707])
        self.all_dynamic_obj_pos_rot.append([np.array(position), np.array([0.707, 0.707, 0, 0])])  # , np.array([0.707, 0, 0, 0.707])
       # xform_prim.set_mass(5)
       # xform_prim.SetAttribute("physxRigidBody:disableGravity")
        try:
            set_prim_property(prim_path, property_name="physxRigidBody:disableGravity", property_value=True)
        except Exception as e:
            print(f"Error setting prim property: {e}")

        # adding material that works
        # mtl_url = "assets/materials/Cardboard.mdl"

        # self._stage = omni.usd.get_context().get_stage()


        # success, result = omni.kit.commands.execute(
        # "CreateMdlMaterialPrimCommand",
        # mtl_url=mtl_url,
        # mtl_name="Cardboard",
        # mtl_path="/World/Looks/Cardboard"
        # )
        # cardboard_material = UsdShade.Material(self._stage.GetPrimAtPath("/World/Looks/Cardboard"))


        # box_mesh = UsdGeom.Mesh.Get(self._stage, prim_path)
        # UsdShade.MaterialBindingAPI(box_mesh).Bind(
        #     cardboard_material, 
        #     UsdShade.Tokens.strongerThanDescendants # weakerThanDescendants
        # )

  
        

        return prim # TODO: why not passing XFormPrim?

    def _remove_object(self, name):
        """_summary_

        TODO: create a remove object for dynamic objects.
        Raises:
            NotImplementedError: _description_
        """
        raise NotImplementedError

    # TODO: These methods can be moved to an abstract class
    @staticmethod
    def get_bound_box(prim_path, bbox_cache):
        bound_box = bounds.compute_aabb(bbox_cache, prim_path)  # Bounding box for input prims format [min x, min y, min z, max x, max y, max z]
        return bound_box, bbox_cache

    @staticmethod
    def collision_present(bound_box_dict, name):
        collision = False

        for box in bound_box_dict:
            if not (box == name):
                obj1 = bound_box_dict[box]
                obj2 = bound_box_dict[name]

                if (obj1[0] <= obj2[3] and obj1[3] >= obj2[0] and
                    obj1[1] <= obj2[4] and obj1[4] >= obj2[1] and
                    obj1[2] <= obj2[5] and obj1[5] >= obj2[2]):
                    collision = True
                else:
                    collision = False

                if collision:
                    break

        return collision
    
    