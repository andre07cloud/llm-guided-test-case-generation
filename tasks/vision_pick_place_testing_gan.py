import os
import yaml
import numpy as np
import time
from random import uniform
from typing import List, Dict, Union

from omni.isaac.core.prims import RigidPrim
from omni.isaac.core.scenes.scene import Scene
from omni.isaac.core.prims.xform_prim import XFormPrim
from omni.isaac.core.materials.omni_pbr import OmniPBR
from sensors.camera import SycoCamera
import cv2
from omni.isaac.core.utils import bounds
from omni.isaac.core.utils.stage import add_reference_to_stage
from omni.isaac.core.utils.prims import is_prim_path_valid, delete_prim
from omni.isaac.sensor import Camera
from omni.isaac.core.utils.prims import get_prim_at_path, set_prim_property
import json
from common.pick_place_utils import SycoPose
from robots.manipulator import SycoManipulator
from tasks.pick_place import SycoPickPlace
from tasks.vision_pick_place import SycoVisionPickPlace
from models.sycomodel import SycoModel
from controllers.operation import SycoOperation, SycoOperationType
import omni.isaac.core.utils.rotations as rotation_utils
import omni.isaac.core.utils.numpy.rotations as rot_utils
from omni.isaac.core.utils.rotations import gf_quat_to_np_array, euler_angles_to_quat
from skimage import measure
from shapely.geometry import Polygon
from PIL import Image
from scipy.spatial.transform import Rotation as R
from common.gan_utils import SingleImageInferencer
class SycoVisionPickPlaceTesting(SycoVisionPickPlace):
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
                 config_file_name: Union[str, None] = 'pick_place_config.yaml',  model:SycoModel=None, max_steps:int=1000) -> None:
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
        super().__init__(name=name, task_params=task_params, config_file_name=config_file_name, model=model)
        self.pause_generation = False
        self.max_steps = max_steps
        self.all_tests = {}
        self.stat_path = self._config['stat_path'] 
        if not os.path.exists(self.stat_path):
            os.makedirs(self.stat_path)


    def _mask_to_yolo_polygons(self, mask, class_index=0):

        contours = measure.find_contours(mask, 0.5, fully_connected="low") #0.5
        camera_config = self._config['camera']
        resolution = camera_config["resolution"]

        # YOLO format: class_index x1 y1 x2 y2 ... xn yn
        yolo_polygons = []
        for contour in contours:
            #simplified_contour = measure.approximate_polygon(contour, tolerance=60)
            polygon = Polygon(contour)
            rect = polygon.minimum_rotated_rectangle
            simplified_contour = list(rect.exterior.coords[:-1])

            if len(simplified_contour) > 2:
                polygon = []
                for point in simplified_contour:
                    y, x  = point
                    #y = y/resolution[1]
                    #x = x/resolution[0]
                    polygon.append(x)
                    polygon.append(y)
                yolo_polygons.append(polygon)

        return yolo_polygons
    


    def _mask_to_yolo_label(self, mask, class_index=0):

        contours = measure.find_contours(mask, 0.5, fully_connected="low") #0.5
        camera_config = self._config['camera']
        resolution = camera_config["resolution"]

        # YOLO format: class_index x1 y1 x2 y2 ... xn yn
        yolo_polygons = [class_index]
        for contour in contours:
            #simplified_contour = measure.approximate_polygon(contour, tolerance=60)
            polygon = Polygon(contour)
            rect = polygon.minimum_rotated_rectangle
            simplified_contour = list(rect.exterior.coords[:-1])

            if len(simplified_contour) > 2:
                polygon = []
                for point in simplified_contour:
                    y, x  = point
                    y = y/resolution[1]
                    x = x/resolution[0]
                    #polygon.append(x)
                    #polygon.append(y)
                    yolo_polygons.append(x)
                    yolo_polygons.append(y)


        return yolo_polygons


    def _get_true_bounding_boxes(self, image, threshold_values=None, save_as_label=False):

        img_array = np.array(image)

        all_polygons = []

        if len(img_array.shape) > 2:  # Check if image is not grayscale
            img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)


        for threshold_value in threshold_values:
            mask = img_array == threshold_value
            mask = mask.astype(np.uint8) * 255
            #print(f"Mask shape {mask.shape}")
            if save_as_label:
                yolo_polygons = self._mask_to_yolo_label(mask, class_index=threshold_value-2)
                if len(yolo_polygons) == 0:
                    continue
                all_polygons.append(yolo_polygons)
            else:
                yolo_polygons = self._mask_to_yolo_polygons(mask)
            #print(f"Yolo polygons {yolo_polygons}")
                if yolo_polygons:
                    polygon = np.array(yolo_polygons[0]).reshape(-1, 2)
                    all_polygons.append(polygon)

        return all_polygons



    def get_all_detections(self):
        self._get_camera_data()
        image_poses = self._model.predict(self.camera_data)
        if image_poses:
            
            return image_poses
        
        self._done = True

        return None
    
    def get_raw_detections(self, camera_data=None):
        detected_polygons = self._model._get_predicted_boxes(camera_data)
        if detected_polygons:
            return detected_polygons
        
        self._done = False

        return []
    def get_raw_classes(self, camera_data=None):
        detected_classes = self._model._get_predicted_classes(camera_data)
        if detected_classes is not None:
            return detected_classes
        
        self._done = False

        return []
    
    def _remove_camera_data(self, image_locations):
        for image_location in image_locations:
            os.remove(image_locations[image_location])

    def plot_detections(self, rgb_image, true_polygons, detected_polygons, save_path, min_iou=1, transfer=False):
        #input_array = Image.fromarray(rgb_image)

        if not transfer:
            image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        else:
            image = rgb_image
        # Draw ground truth polygons (green)
        #image = rgb_image

        for poly in true_polygons:
            pts = poly.reshape((-1, 1, 2)).astype(np.int32)
            cv2.polylines(image, [pts], isClosed=True, color=(255, 0, 0), thickness=2)
            #cv2.fillPoly(image, [pts], color=(0, 128, 0))  # optional fill

        # Draw detected polygons (red)
        for poly in detected_polygons:
            pts = poly.reshape((-1, 1, 2)).astype(np.int32)
            cv2.polylines(image, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
            #cv2.fillPoly(image, [pts], color=(0, 0, 128))  # optional fill

        # Show or save result
        save_path = f"{save_path}_detected_{min_iou}.png"
        cv2.imwrite(save_path, image)

    def compute_iou(self, poly1, poly2):
        """Compute IoU between two shapely polygons"""
        poly1 = Polygon(poly1)
        poly2 = Polygon(poly2)
        if not poly1.is_valid or not poly2.is_valid:
            return 0.0
        inter = poly1.intersection(poly2).area
        union = poly1.union(poly2).area
        if union == 0:
            return 0.0
        return inter / union
    
    def get_ious(self, detected_polygons, ground_truth_polygons, match_classes=False):
        """Match detected polygons to ground truth polygons by maximum IoU"""
        iou_matrix = np.zeros((len(detected_polygons), len(ground_truth_polygons)))

        # Fill IoU matrix
        for i, det in enumerate(detected_polygons):
            for j, gt in enumerate(ground_truth_polygons):

                iou_matrix[i, j] = self.compute_iou(det, gt)

        matched_pairs = []
        used_gt = set()
        matched_classes = []

        # Greedily match detections to ground truth
        for i in range(len(detected_polygons)):
            j = np.argmax(iou_matrix[i])  # Best match for detection i
            if iou_matrix[i, j] > 0 and j not in used_gt:
                matched_pairs.append(iou_matrix[i, j]) #matched_pairs.append((i, j, iou_matrix[i, j]))
                matched_classes.append((i, j))
                used_gt.add(j)

        if match_classes:
            return matched_pairs, matched_classes  # List of (det_index, gt_index, iou)
        else:

            return matched_pairs  # List of (det_index, gt_index, iou)



    def read_save_camera_data(self):
        self._get_camera_data()
        #self._save_camera_data()


    def save_label(self, rgb_image, label_polygons, segmentation_mask,  save_path):
        """Save the label file in YOLO format."""
        print(f"Saving label at path {save_path}")
        if not os.path.exists(save_path):
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if not os.path.exists(os.path.join(save_path, 'labels')):
            os.makedirs(os.path.join(save_path, 'labels'), exist_ok=True)
        if not os.path.exists(os.path.join(save_path, 'images')):
            os.makedirs(os.path.join(save_path, 'images'), exist_ok=True)
        
        image_path = os.path.join(save_path, 'images')
        label_path = os.path.join(save_path, 'labels')
        seg_path = os.path.join(save_path, 'mask')
        if not os.path.exists(seg_path):
            os.makedirs(seg_path, exist_ok=True)

        img_id = self._step
        image = np.array(rgb_image, dtype=np.float32)
        image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)


        seg = np.array(segmentation_mask, dtype=np.float32)
        seg = cv2.cvtColor(seg, cv2.COLOR_RGB2BGR)
        #seg[seg < 320] = 0

        seg[seg < 2] = 0
        seg[seg >= 2] += 250


        seg_save_path = os.path.join(seg_path, f"{img_id}.png")
        cv2.imwrite(seg_save_path, seg)

        save_path = os.path.join(image_path, f"{img_id}.png")
        cv2.imwrite(save_path, image)
        print(f"Image saved at {save_path}")
        label_file_path = os.path.join(label_path, f"{img_id}.txt")
        with open(label_file_path, 'w') as file:
            for item in label_polygons:
                line = ' '.join(map(str, item))
                file.write(line + '\n')
        print(f"Label saved at {label_file_path}")

    def transfer(self, rgb, segmentation_mask):


        image = np.array(rgb, dtype=np.float32)
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


        seg = np.array(segmentation_mask, dtype=np.float32)
        seg = cv2.cvtColor(seg, cv2.COLOR_RGB2BGR)

        seg[seg < 2] = 0 #320
        seg[seg >= 2] += 250 #320

        original = image #cv2.imread("images_sim2real/21-08-2025-01-22-33_rgb.png")
        target = cv2.imread("no_boxes.jpg")
        mask = seg #cv2.imread("images_sim2real/21-08-2025-01-22-33_instance_segmentation.png", cv2.IMREAD_GRAYSCALE)

        # Ensure all images have the same size
        h, w = 720, 1280
        original = cv2.resize(original, (w, h))
        target = cv2.resize(target, (w, h))
        mask = cv2.resize(mask, (w, h))

        # Create a binary mask (white = keep, black = ignore)
        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # Expand mask to 3 channels
        mask_3ch = cv2.cvtColor(binary_mask, cv2.COLOR_RGB2BGR)

        # Copy white regions from original into target
        result = np.where(mask_3ch == 255, original, target)

        #cv2.imwrite("blended.png", result)

        return result

    def cut_transfer(self, image):
        pil_img = Image.fromarray(image)
        inferencer = SingleImageInferencer()
        translated = inferencer(pil_img)              # returns HxWx3 array

        # Ensure data type/layout matches OpenCV expectations
        translated = np.asarray(translated, dtype=np.uint8)
        translated = np.ascontiguousarray(translated)
        return translated


    def get_ground_truth_detections(self, test=None, selection_mask:List[int]=None, dataset=False, uc2=False):

        selection_mask = [int(i) for i in selection_mask]
        self._get_camera_data()

        rgb_image = self.camera_data["rgb"]
        instance_segmentation = self.camera_data["instance_segmentation"]
        uniqu_seg_vals = np.unique(instance_segmentation)
        rgb_image = self.cut_transfer(rgb_image)
        #uniqu_seg_vals = uniqu_seg_vals[uniqu_seg_vals >= 2 and uniqu_seg_vals < 7]  ## >320 Exclude background (0)

        if not(uc2):
            uniqu_seg_vals = uniqu_seg_vals[(uniqu_seg_vals >= 2) & (uniqu_seg_vals < 7)]
        else:
            uniqu_seg_vals = uniqu_seg_vals[(uniqu_seg_vals >= 2) & (uniqu_seg_vals < 5)]


        print(f"Unique segmentation values {uniqu_seg_vals}")

        #transferred_image = self.transfer(rgb_image, instance_segmentation)


        if dataset:
            label_polygons = self._get_true_bounding_boxes(instance_segmentation, threshold_values=uniqu_seg_vals, save_as_label=True)
            self.save_label(rgb_image, label_polygons, instance_segmentation, self.stat_path)
            self._step += 1 # create the dataset
            if self._step >= self.max_steps:
                self._done = True
            return [], []
        else:

            bounding_polygons = self._get_true_bounding_boxes(instance_segmentation, threshold_values=uniqu_seg_vals)
            detected_polygons = self.get_raw_detections(rgb_image)
            detected_classes = self.get_raw_classes(rgb_image).tolist()
            true_classes = (uniqu_seg_vals -2).tolist()  # Assuming class indices start from 0 and segmentation values from 2
            print(f"True classes {true_classes}")
            print(f"Detected classes {detected_classes}")
            #class_mispredicted = detected_classes.tolist() != (uniqu_seg_vals -2).tolist()  # Assuming class indices start from 0 and segmentation values from 2
            class_mispredicted = False
            #detected_polygons_transferred = self.get_raw_detections(transferred_image)


            all_iou, matched_classes = self.get_ious(detected_polygons, bounding_polygons, match_classes=True)
            while len(all_iou) < len(bounding_polygons):
                all_iou.append(0.0)

            # all_iou_transferred = self.get_ious(detected_polygons_transferred, bounding_polygons)
            # while len(all_iou_transferred) < len(bounding_polygons):
            #     all_iou_transferred.append(0.0)

            print(f"All IoU {all_iou}") 
            if len(all_iou) > 0:
                min_iou = round(min(all_iou), 3)
                for match in matched_classes:
                    det_idx, gt_idx = match
                    if detected_classes[det_idx] != true_classes[gt_idx]:
                        print(f"Class mispredicted for detection {det_idx} true class {true_classes[gt_idx]} detected class {detected_classes[det_idx]}")
                        class_mispredicted = True
                        break
                #min_iou_transferred = round(min(all_iou_transferred), 3)
            else:
                min_iou = 1
                self._step += 1

                return all_iou, detected_classes

            if test == None:            
                label_polygons = self._get_true_bounding_boxes(instance_segmentation, threshold_values=uniqu_seg_vals, save_as_label=True)

                self.save_label(rgb_image, label_polygons,instance_segmentation, self.dataset_path) # create the dataset
                if len(detected_polygons) > 0:
                    image_locations = self._save_camera_data()
                    self.plot_detections(rgb_image, bounding_polygons, detected_polygons, os.path.splitext(image_locations["rgb"])[0], min_iou=min_iou)
            else:
                # outcome = "PASS" if min_iou >= 0.9 and min_iou_transferred >= 0.9 else "FAIL"
                # if min_iou < 0.9 and min_iou_transferred >= 0.9:
                #     outcome = "FAIL_SIM"
                # elif min_iou >= 0.9 and min_iou_transferred < 0.9:
                outcome = "PASS" #if (min_iou >= 0.9 and not class_mispredicted) else "FAIL"
                #print(f"Outcome {outcome}")

                detect_save = f"{self.stat_path}/{self._step}"
                if (min_iou < 0.95 or class_mispredicted): #or min_iou_transferred < 0.9
                    outcome = "FAIL"
                    label_polygons = self._get_true_bounding_boxes(instance_segmentation, threshold_values=uniqu_seg_vals, save_as_label=True)

                    self.save_label(rgb_image, label_polygons, instance_segmentation, self.stat_path) # create the dataset
                    self.plot_detections(rgb_image, bounding_polygons, detected_polygons, detect_save, min_iou=min_iou)
                    #detect_save = f"{self.stat_path}/{self._step}"
                    #self.plot_detections(rgb_image, bounding_polygons, detected_polygons, detect_save, min_iou=min_iou)
                    #self.plot_detections(transferred_image, bounding_polygons, detected_polygons_transferred, f"{detect_save}_transferred", min_iou=min_iou_transferred, transfer=True)

                
                print(f"OUTCOME {outcome}")
                print(f"Saving detections at step {self._step}")
                
                self.all_tests[self._step] = {"test":test, "fitness_1":min_iou, "class_mispredicted":class_mispredicted, "outcome":outcome, "selection_mask": selection_mask} #"fitness_2":min_iou_transferred,
                if self._step % 1000 == 0:
                    with open(f"{self.stat_path}/all_stats.json", "w") as f:
                        json.dump(self.all_tests, f, indent=4)
                #time.sleep(0.1)

                self._step += 1
            if self._step >= self.max_steps:
                self._done = True
                with open(f"{self.stat_path}/all_stats.json", "w") as f:
                    json.dump(self.all_tests, f, indent=4)
            return all_iou, detected_classes
    


    def modify_lights(self, light_intensity: float = None, light_position: List[float] = None, light_orientation: List[float] = None) -> None:
        """Modify lights in the scene based on task parameters."""
        # for use case 1
        #set_prim_property("/World/warehouse/warehouse_with_forklifts/Warehouse_Empty_small_realtime/RectLight","inputs:intensity", light_intensity)
        lights_set_1 = ["/World/room/RectLight", "/World/room/RectLight_01", "/World/room/RectLight_04", "/World/room/RectLight_05"] 
        lights_set_2 = ["/World/room/RectLight_02", "/World/room/RectLight_03"]

        for light in lights_set_1:
            set_prim_property(light,"inputs:intensity", light_intensity[0])
        for light in lights_set_2:
            set_prim_property(light,"inputs:intensity", light_intensity[1])
        # if light_position is not None:
        #     light_position = [float(light_position[0]), float(light_position[1]), float(light_position[2])]
        #     #set_prim_property("/World/warehouse/warehouse_with_forklifts/Warehouse_Empty_small_realtime/RectLight","inputs:position", light_position)
        #     orientation = euler_angles_to_quat(np.array(light_orientation), degrees=True)

        #     xform_prim = XFormPrim("/World/warehouse/warehouse_with_forklifts/Warehouse_Empty_small_realtime/RectLight")
            
        #     xform_prim.set_world_pose(position=np.array(light_position), orientation=np.array(orientation))

    def modify_dynamic_objects(self, test:List[np.ndarray], selection_mask:List[int]=None) -> bool:
        """Modify dynamic objects in the scene.

        Args:
            scene (Scene): The simulation scene.
        """
        positions = [np.array(position[0]) for position in test]
        orientations_deg = [np.array(orientation[1]) for orientation in test]
        orientations = []
        for orient in orientations_deg:
            r = R.from_euler('xyz', orient, degrees=True)  # 'xyz' means rotations are applied in order
            x, y, z, w = r.as_quat()
            quat_wxyz = (w, x, y, z)   
            orientations.append(np.array(quat_wxyz))
        #orientations = [rotation_utils.euler_angles_to_quat(orientation, degrees=True) for orientation in orientations]
        dynamic_prim_paths = []
        dynamic_objects = self.task_objects# self._config['dynamic_objects']
        bb_cache = bounds.create_bbox_cache()
        bound_box_dict = {}
        valid = True

        dynamic_object_id = 0
        included_object_id = 0

        for obj in dynamic_objects:
            name = obj
            prim_path = "/World/" + name
            pos, rot = self.all_dynamic_obj_pos_rot[dynamic_object_id] 
            self._modify_object(name, pos, rot, scale="None")

            if selection_mask[dynamic_object_id] == 1:

                # print(f"Dynamic object prim path {prim_path}")
                # print(f"Dynamic object id {dynamic_object_id}")
                # print(f"Selection mask {selection_mask[dynamic_object_id]}")
                # print(f"Included object id {included_object_id}")

                dynamic_prim_paths.append(prim_path)
                self._modify_object(name, positions[included_object_id], orientations[included_object_id], scale="None")
                bound_box, bb_cache = SycoPickPlace.get_bound_box(prim_path, bb_cache) # TODO: Move this function out of the task
                bound_box_dict[name] = bound_box
                included_object_id += 1
                

                collision = SycoPickPlace.collision_present(bound_box_dict, name)
                if collision:
                    valid = False
                    print(f"Collisiton detected")
                    #return valid
            dynamic_object_id += 1
            dynamic_object_id = min(dynamic_object_id, len(dynamic_objects)-1)  # Ensure we don't go out of bounds
        #print(f"Bounding box dict {bound_box_dict}")

        prims_list = [RigidPrim(i) for i in dynamic_prim_paths]
        points_list = np.array([p.get_world_pose()[0] for p in prims_list])
        cam_height = self._config['camera']["position"][2]
        self.distances = [cam_height - p[2] for p in points_list]

        return valid

    

    