import os
import yaml
import numpy as np

from random import uniform
from typing import List, Dict, Union
import cv2
from datetime import datetime
from omni.isaac.core.prims import RigidPrim
from omni.isaac.core.scenes.scene import Scene
from omni.isaac.core.prims.xform_prim import XFormPrim
from omni.isaac.core.materials.omni_pbr import OmniPBR
from sensors.camera import SycoCamera

from omni.isaac.core.utils import bounds
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.utils.prims import is_prim_path_valid, delete_prim
from omni.isaac.sensor import Camera
from common.pick_place_utils import SycoPose
from robots.manipulator import SycoManipulator
from tasks.pick_place import SycoPickPlace
from models.sycomodel import SycoModel
from controllers.operation import SycoOperation, SycoOperationType
import omni.isaac.core.utils.rotations as rotation_utils
import omni.isaac.core.utils.numpy.rotations as rot_utils
import time

class SycoVisionPickPlace(SycoPickPlace):
    """Pick and place task costumed for special use cases.

    TODO: Need a class to handle object properties in an organized manner.
    TODO: Need a parent class to handle task params, yaml files, and also provide some interface for RL and normal tasks.

    Key elements of each pick place task are:
        1. Robot: Should be defined within robots.manipulator package.
        2. Scene: Can be defined within a task or independently based on requirements.
        3. Objects: Initial and target position of objects.
        4. Operation (optional): Special manipulation or trajectory optimization feature before placement.
    """

    def __init__(self, name: str = "visin-pick-place-task", task_params: Dict[str, List[np.ndarray]] = None,
                 config_file_name: Union[str, None] = 'pick_place_config.yaml',  model:SycoModel=None) -> None:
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
        super().__init__(self, task_params = task_params,
                          config_file_name=config_file_name)

        self.camera_data = {}
        self._model = model
        self._current_box = -1
        self.dataset_path = self._config['dataset_path'] 




    def set_up_scene(self, scene: Scene):
        """ Set up static and dynamic scene objects.
        """

        self._set_up_static_scene(scene=scene)
        print(f"Static scene set up")
        
        obj_size_dict = self._set_up_dynamic_scene(scene=scene)
        print(f"Dynamic scene set up")
        self._place_positions = self._define_palace_positions()
        self._set_up_camera()
        print(f"Place positions {self._place_positions}")
        self.task_objects = obj_size_dict
        
        return obj_size_dict    
    
    def _get_camera_data(self):
        self.camera_data["rgb"] = self._camera.get_rgb()
        self.camera_data["instance_segmentation"] = self._camera.get_current_frame()['instance_segmentation']['data']
        print(f"Unique values in instance segmentation: {np.unique(self.camera_data['instance_segmentation'])}")
        #print(f"Camera data {self._camera.get_current_frame().keys()}")
        self.camera_data["pointcloud"] = self._camera.get_current_frame()['pointcloud']['data']
        #time.sleep(0.5)

        return self.camera_data
    
    def _save_rgb(self, image, name="", save_path=""):
        image = np.array(image, dtype=np.float32)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        now = datetime.now()
        dt_string = now.strftime("%d-%m-%Y-%H-%M-%S")
        save_path = os.path.join(save_path, f"{dt_string}_{name}.png")
        cv2.imwrite(save_path, image)
        print(f"Image saved at {save_path}")
        return save_path
    
    
    def _save_pointcloud(self, pointcloud, name="", save_path=""):
        pointcloud = np.array(pointcloud, dtype=np.float32)

        now = datetime.now()
        dt_string = now.strftime("%d-%m-%Y-%H-%M-%S")
        save_path = os.path.join(save_path, f"{dt_string}_{name}.npy")
        np.save(save_path, pointcloud)
        return save_path
    
    def _save_instance_segmentation(self, image, name="", save_path=""):
        image = np.array(image, dtype=np.float32)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        # image[image == 1] = 300
        # image[image == 498] = 1
        # image[image == 499] = 30
        # image[image == 500] = 60
        #turn to 0 all values that are less than 320
        #image[image < 320] = 0
        image[image <= 2] = 0
        image[image > 2] = 255
        now = datetime.now()
        dt_string = now.strftime("%d-%m-%Y-%H-%M-%S")

        save_path = os.path.join(save_path, f"{dt_string}_{name}.png")
        cv2.imwrite(save_path, image)
        return save_path
    
    def _save_camera_data(self):

        save_path = self._config['camera']['save_path']
        now = datetime.now()
        dt_string = now.strftime("%d-%m-%Y")
        save_path = os.path.join(save_path, dt_string)
        save_locations = {}
    
        if not(os.path.exists(save_path)):
            os.makedirs(save_path)
        print(f"Camera data {len(self.camera_data)}")

        for data in self.camera_data.keys():
            if data == "rgb":
                save_location = self._save_rgb(self.camera_data[data], name=data, save_path=save_path)
                save_locations[data] = save_location
            elif data == "instance_segmentation":
                save_location = self._save_instance_segmentation(self.camera_data[data], name=data, save_path=save_path)
                save_locations[data] = save_location
            # elif data == "pointcloud":
            #     save_location = self._save_pointcloud(self.camera_data[data], name=data, save_path=save_path)
            #     save_locations[data] = save_location
            else:
                print(f"Unknown data type {data} in camera data")

        return save_locations
    

    
    def get_detected_pose(self):
        self._get_camera_data()
        image_poses = self._model.predict(self.camera_data)
        if image_poses:
            world_poses = self._camera.image_to_world_transfom(image_poses, self.distances)
            return world_poses[0][0]
        
        self._done = True

        return None
    
    def _set_up_camera(self):
        camera_config = self._config['camera']
        
        cam_pos = camera_config["position"]
        resolution = camera_config["resolution"]
        # self._camera = SycoCamera(
        #     prim_path=f"/World/SycoCam",
        #     position=cam_pos,
        #     frequency=10,
        #     resolution=(resolution[0], resolution[1]),
        #     orientation=rot_utils.euler_angles_to_quats(np.array([180, 90, 0]), degrees=True)
        # )
        self._camera = SycoCamera(
            prim_path=f"/World/realsense_camera/RSD455/Camera_OmniVision_OV9782_Color",
            resolution=(resolution[0], resolution[1]),
            frequency=10
        )
        self._camera.initialize_camera()
        

    def _set_up_dynamic_scene(self, scene: Scene, random_placement: bool = True):
        """ Set up dynamic objects in the scene.

        TODO: We need to move random placement higher up and treat this as part
        of domain randomization. The current functions will just place dynamic
        objects and should not be bothered by randomization.

        Args:
            scene (Scene): The simulation scene.
        """

        cent_point = self._config['zone']['init_center_point']
        deviation_x = self._config['zone']['init_side_size_x']
        deviation_y = self._config['zone']['init_side_size_y']
        height = self._config['zone']['height']

        bb_cache = bounds.create_bbox_cache()
        bound_box_dict = {}
        object_size_dict = {}
        init_index = 0
        shift = 3

        dynamic_prim_paths = []
        dynamic_objects = self._config['dynamic_objects']

        for obj in dynamic_objects:
            usd_path = obj['usd_path']
            print(f"USD path {usd_path}")
            obj_count = obj['quantity']
            scale = obj['scale']
            colors = obj['colors']
            usd_file_path = os.path.join(self._assets_path, f"{usd_path}.usd")
            label = os.path.splitext(os.path.basename(usd_path))[0]

            for dynamic_object_id in range(obj_count):
                name = f'{label}_{dynamic_object_id}'
                prim_path = "/World/" + name
                print(f"Prim path {prim_path}")

                dynamic_prim_paths.append(prim_path)

                if random_placement:
                    collision = True
                    while collision:
                        self._add_objects_rnd(usd_file_path, name, scale, cent_point[0], cent_point[1], cent_point[2],
                                              deviation_x, deviation_y, height, label)
                        bound_box, bb_cache = SycoPickPlace.get_bound_box(prim_path, bb_cache) # TODO: Move this function out of the task
                        bound_box_dict[name] = bound_box
                        object_size_dict[name] = [abs(bound_box[init_index] - bound_box[init_index+shift]),
                                                   abs(bound_box[init_index+1] - bound_box[init_index+1+shift]),
                                                    abs(bound_box[init_index+2] - bound_box[init_index+2+shift])]

                        collision = SycoPickPlace.collision_present(bound_box_dict, name)
                        #if collision:
                        #    delete_prim(prim_path)
                        collision = False
                    #print(f"Dynamic object {name} placed at {cent_point[0]}, {cent_point[1]}, {cent_point[2]}")
                else:
                    pass

        print(f"Object size dict {object_size_dict}")

        prims_list = [RigidPrim(i) for i in dynamic_prim_paths]
        points_list = np.array([p.get_world_pose()[0] for p in prims_list])
        cam_height = self._config['camera']["position"][2]
        self.distances = [cam_height - p[2] for p in points_list]
        self.object_size_dict = object_size_dict

        #self._move_task_objects_to_their_frame()
        return object_size_dict
    

    def _define_palace_positions(self):
        """Define the place positions for the objects.
        """
        pick_objects = self._config['dynamic_objects']
        obj_num = 0
        max_width = 0 # TODO: automate the collection of object sizes
        max_height = 0
        for obj in pick_objects:
            obj_num += obj['quantity']
            height = obj['height']
            width = obj['width']
            if height > max_height:
                max_height = height
            if width > max_width:
                max_width = width

        init_place_pos = self._config['zone']['init_place_pos']


        num_per_row = 2#int(palet_width/box_width)
        init_x, init_y, _ = init_place_pos
        position_list = [init_place_pos]
        offset = 0.05
        max_width += offset
        max_height += offset

        for i in range(1, obj_num):
            prev_x, prev_y, _ = position_list[-1]
            next_y = prev_y - max_width

            # Check if the row is full, and if so, start a new row
            if i % num_per_row == 0:
                next_y = init_y
                init_x += max_height
            position_list.append([init_x, next_y, init_place_pos[2]])

        return position_list
    

    def get_next_place_position(self):
        self._current_box += 1
        if self._current_box < len(self._place_positions):
            return self._place_positions[self._current_box]
        else:
            return None
        
    def get_next_pick_position(self):
        return self.get_detected_pose()


    def get_operation_sequence(self):
        """Get the operation sequence for the pick and place task.
        """
        pick_location = self.get_next_pick_position()
        place_location = self.get_next_place_position()
        home_position = [-0.15735, 0.60311, 1.7627]
        offset = 0.23
        offset_approach = 0.5
        pause_short = 50
        pause_long = 80
        pause_gripper = 10
        
        if pick_location is None:
            pick_location = home_position
        if place_location is None:
            place_location = home_position

        print(f"Pick location {pick_location}")


        common_orientation = rotation_utils.euler_angles_to_quat(np.array([180, 0, 0]), degrees=True)
        home_orientation = rotation_utils.euler_angles_to_quat(np.array([-90, 0, 0]), degrees=True)

        def create_pose(pos, orientation=common_orientation):
            return SycoPose(position=np.array(pos), orientation=orientation)

        # Define all poses
        pick_pose = create_pose([pick_location[0], pick_location[1], pick_location[2] + offset])
        pick_approach_pose = create_pose([pick_location[0], pick_location[1], pick_location[2] + offset_approach])
        int_pose = create_pose([-0.05, 1.02, 1.10])
        place_pose = create_pose([place_location[0], place_location[1], place_location[2] + offset])
        place_approach_pose = create_pose([place_location[0], place_location[1], place_location[2] + offset_approach])
        home_pose = create_pose(home_position, home_orientation)

        gripper = self.get_robot().gripper

        sample_operations: List[SycoOperation] = []
        #sample_operations.append(SycoOperation(type=SycoOperationType.REACH, pose=pick_approach_pose))
        #sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_short))
        sample_operations.append(SycoOperation(type=SycoOperationType.REACH, pose=pick_pose))
        sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_short))

        sample_operations.append(SycoOperation(type=SycoOperationType.GRASP, gripper=gripper))
        sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_short))
        sample_operations.append(SycoOperation(type=SycoOperationType.REACH, pose=pick_approach_pose))

        sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_short))
        sample_operations.append(SycoOperation(type=SycoOperationType.REACH, pose=int_pose))
        sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_short))
        sample_operations.append(SycoOperation(type=SycoOperationType.REACH, pose=place_approach_pose))
        sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_short))

        sample_operations.append(SycoOperation(type=SycoOperationType.REACH, pose=place_pose))
        sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_gripper))
        sample_operations.append(SycoOperation(type=SycoOperationType.RELEASE, gripper=gripper))

        #sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_gripper))
        #sample_operations.append(SycoOperation(type=SycoOperationType.REACH, pose=place_approach_pose))
        #sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_short))
        
        sample_operations.append(SycoOperation(type=SycoOperationType.REACH, pose=int_pose))
        sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_short))
        sample_operations.append(SycoOperation(type=SycoOperationType.REACH, pose=home_pose))
        sample_operations.append(SycoOperation(type=SycoOperationType.PAUSE, pause_timestamps=pause_short))
        return sample_operations

    

    

    