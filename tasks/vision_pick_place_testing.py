import os
import yaml
import numpy as np
import time
from random import uniform
from typing import List, Dict, Union
import random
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
from omni.isaac.core.utils.stage import get_current_stage
from PIL import Image
import random
from scipy.spatial.transform import Rotation as R
from shapely.geometry import Polygon



def get_polygons_from_mask(instance_map, class_id_mapping):
    """
    Converts the segmentation map (pixels) to normalized YOLO polygons.
    Args:
        instance_map (numpy array): 2D image returned by Isaac Sim containing instance IDs.
        class_id_mapping (dict): Dictionary {isaac_instance_id: yolo_class_id}
    Returns:
        List[str]: Formatted lines for the YOLO .txt file
    """
    height, width = instance_map.shape
    yolo_lines = []
    
    # Find all unique IDs in the image (except background 0)
    unique_ids = np.unique(instance_map)
    
    for uid in unique_ids:
        if uid == 0: continue # Ignore background
        
        # If this ID corresponds to an object of interest
        if uid in class_id_mapping:
            yolo_class = class_id_mapping[uid]
            
            # Create a binary mask for this specific object
            mask = np.uint8(instance_map == uid) * 255
            
            # Trouver les contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                # Simplify the polygon to avoid too many points (optional but recommended)
                epsilon = 0.002 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                if len(approx) < 3: continue # Not a valid polygon

                # Normalize coordinates (0-1)
                points_flat = []
                for point in approx:
                    x, y = point[0]
                    points_flat.append(f"{x/width:.6f}")
                    points_flat.append(f"{y/height:.6f}")
                
                # Format YOLO Segmentation: <class_id> <x1> <y1> <x2> <y2> ...
                line = f"{yolo_class} " + " ".join(points_flat)
                yolo_lines.append(line)
                
    return yolo_lines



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
        self.model = model
        self.pause_generation = False
        self.max_steps = max_steps
        self.all_tests = {}
        self.stat_path = self._config['stat_path']
        self.center_point = self._config['zone']['center_point'] 
        self.side_size_x = self._config['zone']['side_size_x']
        self.side_size_y = self._config['zone']['side_size_y']
        self.height = self._config['zone']['height']
        if not os.path.exists(self.stat_path):
            os.makedirs(self.stat_path)


    def _mask_to_yolo_polygons(self, mask, class_index=0):

        contours = measure.find_contours(mask, 0.5, fully_connected="low") #0.5
        #print("&&&&&&&&&&&&&& CONTOURS &&&&&&&&&&&&")
        #print(contours)
        camera_config = self._config['camera']
        resolution = camera_config["resolution"]

        # YOLO format: class_index x1 y1 x2 y2 ... xn yn
        yolo_polygons = []
        for contour in contours:
            #simplified_contour = measure.approximate_polygon(contour, tolerance=60)
            #polygon = Polygon(contour)
            #rect = polygon.minimum_rotated_rectangle
            simplified_contour = measure.approximate_polygon(contour, tolerance=0.1)  #list(rect.exterior.coords[:-1])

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
        #print("&&&&&&&&&&&&&& CONTOURS &&&&&&&&&&&&")
        #print(contours)
        camera_config = self._config['camera']
        resolution = camera_config["resolution"]

        # YOLO format: class_index x1 y1 x2 y2 ... xn yn
        yolo_polygons = [class_index]
        yolo_lines_data = []
        for contour in contours:
            simplified_contour = measure.approximate_polygon(contour, tolerance=0.1)
            #polygon = Polygon(contour)
            #rect = polygon.minimum_rotated_rectangle
            #simplified_contour = list(rect.exterior.coords[:-1])

            if len(simplified_contour) < 3:
                continue
            polygon_data = [class_index]

            #if len(simplified_contour) > 2:
            polygon = []
            for point in simplified_contour:
                y, x  = point
                y_norm = y/resolution[1]
                x_norm = x/resolution[0]

                #Clamp values to be safe [0, 1]
                x_norm = max(0.0, min(1.0, x_norm))
                y_norm = max(0.0, min(1.0, y_norm))
                polygon_data.append(round(x_norm, 6))
                polygon_data.append(round(y_norm, 6))
                #polygon.append(x)
                #polygon.append(y)
                #yolo_polygons.append(x)
                #yolo_polygons.append(y)
            yolo_lines_data.append(polygon_data)


        return polygon_data #yolo_polygons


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
                # yolo_polygons = self._mask_to_yolo_label(mask, class_index=threshold_value-2)
                yolo_polygons = self._mask_to_yolo_label(mask, class_index=0)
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
    
    def _get_true_polygons(self, instance_segmentation, threshold_values):
        
        height, width = instance_segmentation.shape
        total_image_area = height * width
        polygons = []
        classes = []

        for val in threshold_values:
            # Binary mask for object 'val'
            mask = np.uint8(instance_segmentation == val) * 255
            
            # Trouver les contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                # Simplification to avoid having 1000 points
                area = cv2.contourArea(contour)
                if area < (total_image_area * 0.001):
                    continue # Ignore very small objects
                
                epsilon = 0.002 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                if len(approx) < 3: continue # Not a valid polygon

                # Normalization (0.0 to 1.0)
                norm_poly = []
                for point in approx:
                    x, y = point[0]
                    # Clamp to ensure we stay within [0, 1]
                    x_norm = max(0.0, min(1.0, x / width))
                    y_norm = max(0.0, min(1.0, y / height))
                    norm_poly.append([x_norm, y_norm])
                
                polygons.append(norm_poly)
                
                # Mapping ID -> Class (Simplified logic, to be adapted)
                # Here everything defaults to class 0 if no mapping is provided
                classes.append(0) 

        return polygons, classes
    
    def save_label(self, rgb_image, polygons, classes, path):
 
        
        # Save Image
        img_path = os.path.join(path, "images")
        os.makedirs(img_path, exist_ok=True)
        # Convert RGB -> BGR for OpenCV
        cv2.imwrite(f"{img_path}/{self._step}.png", cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR))
        
        # Save Label (.txt)
        lbl_path = os.path.join(path, "labels")
        os.makedirs(lbl_path, exist_ok=True)
        
        with open(f"{lbl_path}/{self._step}.txt", "w") as f:
            for poly, cls in zip(polygons, classes):
                # Flatten the list of points
                coords = " ".join([f"{p[0]:.6f} {p[1]:.6f}" for p in poly])
                f.write(f"{cls} {coords}\n")

    
    def get_ious_polygons(self, det_polys, gt_polys, det_classes, gt_classes):
        
        
        ious = []
        matches = []
        
        used_gt = set()
        
        for i, det_p in enumerate(det_polys):
            # Convert list of points to Shapely Polygon object
            # det_p is expected to be [[x,y], [x,y]...] or [x, y, x, y...]
            # Ensure the format is [(x,y), (x,y)]
            try:
                # If flat format [x,y,x,y], convert to tuples
                if isinstance(det_p[0], (float, int)): 
                    det_p = np.array(det_p).reshape(-1, 2)
                poly_det = Polygon(det_p)
                if not poly_det.is_valid: poly_det = poly_det.buffer(0)
            except: continue

            best_iou = 0
            best_gt_idx = -1
            
            for j, gt_p in enumerate(gt_polys):
                if j in used_gt: continue
                
                try:
                    poly_gt = Polygon(gt_p)
                    if not poly_gt.is_valid: poly_gt = poly_gt.buffer(0)
                    
                    # IoU calculation
                    inter = poly_det.intersection(poly_gt).area
                    union = poly_det.union(poly_gt).area
                    
                    if union > 0:
                        iou = inter / union
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = j
                except: continue
            
            if best_gt_idx != -1:
                ious.append(best_iou)
                matches.append((i, best_gt_idx))
                used_gt.add(best_gt_idx)
            else:
                ious.append(0.0) # False positive
                
        return ious, matches
    
    def plot_detections(self, rgb_image, gt_polys, det_polys, filename, min_iou=0.0, transfer=False):
        """Draws ground truths and predictions and saves the image."""
        # OpenCV uses BGR, so we convert the RGB image coming from Isaac Sim
        if not transfer:
            img = cv2.cvtColor(rgb_image.copy(), cv2.COLOR_RGB2BGR)
        else:
            img = rgb_image.copy()

        h, w, _ = img.shape

        # 1. Draw Ground Truth (Green)
        for poly in gt_polys:
            # Convert list of normalized floats to integer pixels
            pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in poly], dtype=np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        # 2. Draw Predictions (Blue if IoU ok, Red otherwise)
        for poly in det_polys:
            # Flatten in case it is a list of lists or tuples
            pts_list = np.array(poly).flatten()
            pts = []
            for k in range(0, len(pts_list), 2):
                x = pts_list[k]
                y = pts_list[k+1]
                # If the model returns normalized coords (<=1.0), scale them up
                if x <= 1.0 and y <= 1.0:
                    x = x * w
                    y = y * h
                pts.append([int(x), int(y)])

            if len(pts) >= 3:
                pts = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                # Blue (255, 0, 0 in BGR) if OK, Red (0, 0, 255) if Fail
                color = (255, 0, 0) if min_iou >= 0.2 else (0, 0, 255)
                cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

        # 3. Save
        save_path = f"{filename}.png"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, img)
    
    # def plot_detections(self, image, gt_polys, det_polys, filename, min_iou=0):
        
    #     img = image.copy()
    #     h, w, _ = img.shape
        
    #     # Dessiner Ground Truth (Vert)
    #     for poly in gt_polys:
    #         # Denormalize
    #         pts = np.array([[int(p[0]*w), int(p[1]*h)] for p in poly], np.int32)
    #         pts = pts.reshape((-1, 1, 2))
    #         cv2.polylines(img, [pts], True, (0, 255, 0), 2)
            
    #     # Draw Predictions (Red or Blue depending on IoU)
    #     for poly in det_polys:
    #         # Gestion du format plat ou liste de listes
    #         pts_list = np.array(poly).flatten()
    #         pts = []
    #         for k in range(0, len(pts_list), 2):
    #             pts.append([int(pts_list[k]*w), int(pts_list[k+1]*h)])
            
    #         pts = np.array(pts, np.int32).reshape((-1, 1, 2))
    #         color = (0, 0, 255) # Red by default
    #         if min_iou > 0.9: color = (255, 0, 0) # Blue if good
            
    #         cv2.polylines(img, [pts], True, color, 2)
            
    #     # Save
    #     save_path = f"{filename}.png"
    #     cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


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

    # def plot_detections(self, rgb_image, true_polygons, detected_polygons, save_path, min_iou=1, transfer=False):
    #     #input_array = Image.fromarray(rgb_image)

    #     if not transfer:
    #         image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    #     else:
    #         image = rgb_image
    #     # Draw ground truth polygons (green)
    #     #image = rgb_image

    #     for poly in true_polygons:
    #         pts = poly.reshape((-1, 1, 2)).astype(np.int32)
    #         cv2.polylines(image, [pts], isClosed=True, color=(255, 0, 0), thickness=2)
    #         #cv2.fillPoly(image, [pts], color=(0, 128, 0))  # optional fill

    #     # Draw detected polygons (red)
    #     for poly in detected_polygons:
    #         pts = poly.reshape((-1, 1, 2)).astype(np.int32)
    #         cv2.polylines(image, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
    #         #cv2.fillPoly(image, [pts], color=(0, 0, 128))  # optional fill

    #     # Show or save result
    #     save_path = f"{save_path}_detected_{min_iou}.png"
    #     cv2.imwrite(save_path, image)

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

    #Method changed by adding index to get the image name related to frame index
    def read_save_camera_data(self, frame_index: int):
        self._get_camera_data()
        save_location = self._save_camera_data(frame_index=frame_index)
        return save_location

    def colorize_segmentation(self, segmentation_image):
        """
        Converts a segmentation image (IDs) to a color image (VISUALIZATION).
        Each unique ID receives a unique color.
        """
        # 1. Identify all unique IDs in the image
        unique_ids = np.unique(segmentation_image)
        
        # 2. Create an empty color image (Height, Width, 3 BGR channels)
        h, w = segmentation_image.shape
        colored_image = np.zeros((h, w, 3), dtype=np.uint8)
        
        # 3. Generate random colors for each ID
        # Trick: We use a seed based on the ID so that an object's color
        # remains the same across frames (if the ID does not change).
        for uid in unique_ids:
            if uid == 0: continue # Background stays black (0,0,0)

            # Deterministic color generation from the ID
            np.random.seed(uid)
            color = np.random.randint(0, 255, size=3).tolist()
            
            # Fill the corresponding pixels
            colored_image[segmentation_image == uid] = color
            
        return colored_image

    def get_ground_truth_detections(self, today, test=None, selection_mask:List[int]=None, frame_index = None,  dataset=False):
        self._get_camera_data()

        rgb_image = self.camera_data["rgb"]
        instance_segmentation = self.camera_data["instance_segmentation"]
        
        instance_seg_raw = self.camera_data["instance_segmentation"]

        # --- ADDITION TO SAVE THE COLORIZED IMAGE ---

        # 1. Create the colorized image
        seg_colored = self.colorize_segmentation(instance_seg_raw)
        
        # 2. Define the save path
        # We create a specific folder to avoid mixing with the RGB images
        seg_save_path = os.path.join(self.stat_path, "colorized_segmentation_masks", f"{frame_index}.png")
        
        # Make sure the directory exists
        os.makedirs(os.path.dirname(seg_save_path), exist_ok=True)
        
        # 3. Save with OpenCV
        cv2.imwrite(seg_save_path, seg_colored)
        
        print(f"Colorized mask saved: {seg_save_path}")
        
        # --- 1. Isaac Sim ID Filtering ---
        # Isaac Sim returns unique IDs for each object.
        # The background (0) and static elements must be filtered out if needed.
        uniqu_seg_vals = np.unique(instance_segmentation)
       
        #uniqu_seg_vals = uniqu_seg_vals[uniqu_seg_vals > 319] # Uncomment For UC1
        uniqu_seg_vals = uniqu_seg_vals[uniqu_seg_vals > 498]  # Uncomment For UC2
        print(f"Unique segmentation values (filtered): {uniqu_seg_vals}")

        true_classes = []
        # Temporary example based on your code (TO BE IMPROVED):
        # true_classes = [(val - 320) for val in uniqu_seg_vals] # To be replaced by your actual mapping

        # --- 2. Polygon Extraction (Ground Truth) ---
        # We move from "bounding boxes" to "polygons"
        # gt_polygons is a list of lists: [[x1, y1, x2, y2...], [...]] normalized
        gt_polygons, gt_classes = self._get_true_polygons(instance_segmentation, uniqu_seg_vals)

        if dataset:
            # Dataset Creation Mode
            self.save_label(rgb_image, gt_polygons, gt_classes, self.stat_path)
            self._step += 1 
            if self._step >= self.max_steps:
                self._done = True
            return [], []
        else:
            # Test / Inference Mode

            # Retrieve predictions from the YOLOv11 model (which now returns polygons)
            detected_polygons = self.model.get_raw_detections(rgb_image) # Make sure VisionModelRGB is updated
            detected_classes = self.model.get_raw_classes(rgb_image).tolist()

            print(f"True classes {gt_classes}")
            print(f"Detected classes {detected_classes}")

            # --- 3. IoU Calculation (Polygon vs Polygon) ---
            # We use a function adapted for complex shapes
            all_iou, matched_classes = self.get_ious_polygons(detected_polygons, gt_polygons, detected_classes, gt_classes)
            
            # Fill missing IoUs (False Negatives) with 0.0
            while len(all_iou) < len(gt_polygons):
                all_iou.append(0.0)

            print(f"All IoU (Segmentation) {all_iou}") 
            
            class_mispredicted = False
            if len(all_iou) > 0:
                min_iou = round(min(all_iou), 3)
                # Check for mispredicted classes on matches
                for match in matched_classes:
                    det_idx, gt_idx = match
                    if detected_classes[det_idx] != gt_classes[gt_idx]:
                        class_mispredicted = True
            else:
                min_iou = 0.0 if len(gt_polygons) > 0 else 1.0

            # --- 4. Save and Plot ---
            if test is None:
                # Debug / manual mode
                self.save_label(rgb_image, gt_polygons, gt_classes, self.dataset_path)
                if len(detected_polygons) > 0:
                    self.plot_detections(rgb_image, gt_polygons, detected_polygons, "debug_plot", min_iou=min_iou)
            else:
                # Automatic Mode (Test Suite)
                outcome = "PASS"

                # Success criterion: IoU > 0.9 (strict for segmentation) and correct class
                if min_iou < 0.9 or class_mispredicted:
                    outcome = "FAIL"
                    # Save failures for future retraining
                    self.save_label(rgb_image, gt_polygons, gt_classes, self.stat_path)
                
                detect_save = f"{self.stat_path}/{self._step}"
                print(f"OUTCOME {outcome}")
                
                # Draw polygons for visual verification
                self.plot_detections(rgb_image, gt_polygons, detected_polygons, detect_save, min_iou=min_iou)
                
                self.all_tests[self._step] = {
                    "test": test, 
                    "fitness_1": min_iou, 
                    "class_mispredicted": class_mispredicted, 
                    "outcome": outcome, 
                    "selection_mask": selection_mask
                }
                
                # JSON Save
                with open(f"{self.stat_path}/all_stats.json", "w") as f:
                    import json
                    json.dump(self.all_tests, f, indent=4)
                
                time.sleep(0.1)
                self._step += 1
            
            if self._step >= self.max_steps:
                self._done = True
            
            return all_iou, detected_classes


    # def save_label(self, rgb_image, label_polygons, segmentation_mask, colored_mask, save_path):
    #     """Save the label file in YOLO format."""
    #     print(f"Saving label at path {save_path}")
    #     if not os.path.exists(save_path):
    #         os.makedirs(os.path.dirname(save_path), exist_ok=True)
    #     if not os.path.exists(os.path.join(save_path, 'labels')):
    #         os.makedirs(os.path.join(save_path, 'labels'), exist_ok=True)
    #     if not os.path.exists(os.path.join(save_path, 'images')):
    #         os.makedirs(os.path.join(save_path, 'images'), exist_ok=True)
        
    #     image_path = os.path.join(save_path, 'images')
    #     label_path = os.path.join(save_path, 'labels')
    #     mask_vis_path = os.path.join(save_path, 'masks_viz') # Colored masks
    #     seg_path = os.path.join(save_path, 'mask')
    #     if not os.path.exists(seg_path):
    #         os.makedirs(seg_path, exist_ok=True)
        
    #     if not os.path.exists(mask_vis_path):
    #         os.makedirs(mask_vis_path, exist_ok=True)

    #     img_id = self._step
    #     image = np.array(rgb_image, dtype=np.float32)
    #     image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    #     # 2. Save Colored Mask (if available)
    #     if colored_mask is not None:
    #         # Isaac returns RGB, convert to BGR for OpenCV
    #         c_mask = np.array(colored_mask, dtype=np.float32)
    #         c_mask = cv2.cvtColor(c_mask, cv2.COLOR_RGB2BGR)
    #         cv2.imwrite(os.path.join(mask_vis_path, f"{img_id}.png"), c_mask)


    #     seg = np.array(segmentation_mask, dtype=np.float32)
        
    #     # Simple visualization: 0 for background, 255 for objects
    #     seg_vis = seg.copy()
    #     seg_vis[seg_vis < 2] = 0
    #     seg_vis[seg_vis >= 2] = 255
    #     cv2.imwrite(os.path.join(seg_path, f"{img_id}.png"), seg_vis)
    #     #seg[seg < 320] = 0
    #     seg = cv2.cvtColor(seg, cv2.COLOR_RGB2BGR)
    #     # seg[seg < 2] = 0
    #     # seg[seg >= 2] += 250


    #     # seg_save_path = os.path.join(seg_path, f"{img_id}.png")
    #     # cv2.imwrite(seg_save_path, seg)

    #     save_path = os.path.join(image_path, f"{img_id}.png")
    #     cv2.imwrite(save_path, image)
    #     print(f"Image saved at {save_path}")
    #     label_file_path = os.path.join(label_path, f"{img_id}.txt")
    #     with open(label_file_path, 'w') as file:
    #         for item in label_polygons:
    #             line = ' '.join(map(str, item))
    #             file.write(line + '\n')
    #     print(f"Data saved successfully for ID {img_id}")
    #     print(f"Label saved at {label_file_path}")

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



    # def get_ground_truth_detections(self, today, test=None, selection_mask:List[int]=None, dataset=False):
    #     self._get_camera_data()

    #     rgb_image = self.camera_data["rgb"]
    #     instance_segmentation = self.camera_data["instance_segmentation"]
    #     # Retrieve colored mask if available (added in vision_pick_place.py)
    #     print("*********************** Getting colorized instance segmentation mask *****************")
    #     colored_mask = self.camera_data.get("colorize_instance_segmentation", None)
    #     print("-------------------------------------------------------------------------------------")
    #     #print(f"Camera data ************* {self.camera_data}")
    #     print("-------------------------------------------------------------------------------------")
    #     # print(f"segmentation values {uniqu_seg_vals}")
    #     uniqu_seg_vals = np.unique(instance_segmentation)
    #     print(f"******************* FIRST Unique segmentation values {uniqu_seg_vals}")
    #     #uniqu_seg_vals = uniqu_seg_vals[uniqu_seg_vals >= 2 and uniqu_seg_vals < 7]  ## >320 Exclude background (0)
    #     #uniqu_seg_vals = uniqu_seg_vals[(uniqu_seg_vals >= 2) & (uniqu_seg_vals < len(test[0])+1)]  ## >320 Exclude background (0)
    #     uniqu_seg_vals = uniqu_seg_vals[uniqu_seg_vals > 0] #Filter Background
    #     print(f"******************* SECOND Unique segmentation values {uniqu_seg_vals}")

    #     #transferred_image = self.transfer(rgb_image, instance_segmentation)


    #     if dataset:
    #         label_polygons = self._get_true_bounding_boxes(instance_segmentation, threshold_values=uniqu_seg_vals, save_as_label=True)
    #         self.save_label(rgb_image, label_polygons, instance_segmentation, colored_mask, self.stat_path)
    #         self._step += 1 # create the dataset
    #         if self._step >= self.max_steps:
    #             self._done = True
    #         return [], []
    #     else:

    #         bounding_polygons = self._get_true_bounding_boxes(instance_segmentation, threshold_values=uniqu_seg_vals)
    #         detected_polygons = self.get_raw_detections(rgb_image)
    #         detected_classes = self.get_raw_classes(rgb_image).tolist()
    #         true_classes = (uniqu_seg_vals -2).tolist()  # Assuming class indices start from 0 and segmentation values from 2
            
    #         print(f"True classes {true_classes}")
    #         print(f"Detected classes {detected_classes}")
    #         #class_mispredicted = detected_classes.tolist() != (uniqu_seg_vals -2).tolist()  # Assuming class indices start from 0 and segmentation values from 2
    #         class_mispredicted = False
    #         #detected_polygons_transferred = self.get_raw_detections(transferred_image)


    #         all_iou, matched_classes = self.get_ious(detected_polygons, bounding_polygons, match_classes=True)
    #         while len(all_iou) < len(bounding_polygons):
    #             all_iou.append(0.0)

    #         # all_iou_transferred = self.get_ious(detected_polygons_transferred, bounding_polygons)
    #         # while len(all_iou_transferred) < len(bounding_polygons):
    #         #     all_iou_transferred.append(0.0)

    #         print(f"All IoU {all_iou}") 
    #         if len(all_iou) > 0:
    #             min_iou = round(min(all_iou), 3)
    #             for match in matched_classes:
    #                 det_idx, gt_idx = match
    #                 # if detected_classes[det_idx] != true_classes[gt_idx]:
    #                 #     print(f"Class mispredicted for detection {det_idx} true class {true_classes[gt_idx]} detected class {detected_classes[det_idx]}")
    #                 #     class_mispredicted = True
    #                 #     break
    #                 if det_idx < len(detected_classes) and gt_idx < len(true_classes):
    #                      if detected_classes[det_idx] != 0: # Assuming 0 is wood
    #                         pass
    #             #min_iou_transferred = round(min(all_iou_transferred), 3)
    #         else:
    #             min_iou = 1
    #             self._step += 1

    #             return all_iou, detected_classes

    #         if test == None:            
    #             label_polygons = self._get_true_bounding_boxes(instance_segmentation, threshold_values=uniqu_seg_vals, save_as_label=True)

    #             self.save_label(rgb_image, label_polygons,instance_segmentation, colored_mask, self.dataset_path) # create the dataset
    #             if len(detected_polygons) > 0:
    #                 image_locations = self._save_camera_data()
    #                 self.plot_detections(rgb_image, bounding_polygons, detected_polygons, os.path.splitext(image_locations["rgb"])[0], min_iou=min_iou)
    #         else:
    #             # outcome = "PASS" if min_iou >= 0.9 and min_iou_transferred >= 0.9 else "FAIL"
    #             # if min_iou < 0.9 and min_iou_transferred >= 0.9:
    #             #     outcome = "FAIL_SIM"
    #             # elif min_iou >= 0.9 and min_iou_transferred < 0.9:
    #             outcome = "PASS" #if (min_iou >= 0.9 and not class_mispredicted) else "FAIL"
    #             #print(f"Outcome {outcome}")

    #             detect_save = f"{self.stat_path}/{self._step}"
    #             if (min_iou < 0.9 or class_mispredicted): #or min_iou_transferred < 0.9
    #                 outcome = "FAIL"
    #                 label_polygons = self._get_true_bounding_boxes(instance_segmentation, threshold_values=uniqu_seg_vals, save_as_label=True)

    #                 self.save_label(rgb_image, label_polygons, instance_segmentation, colored_mask, self.stat_path) # create the dataset
    #                 #detect_save = f"{self.stat_path}/{self._step}"
    #                 #self.plot_detections(rgb_image, bounding_polygons, detected_polygons, detect_save, min_iou=min_iou)
    #                 #self.plot_detections(transferred_image, bounding_polygons, detected_polygons_transferred, f"{detect_save}_transferred", min_iou=min_iou_transferred, transfer=True)

                
    #             print(f"OUTCOME {outcome}")
    #             print(f"Saving detections at step {self._step}")
    #             self.plot_detections(rgb_image, bounding_polygons, detected_polygons, detect_save, min_iou=min_iou)
    #             self.all_tests[self._step] = {"test":test, "fitness_1":min_iou, "class_mispredicted":class_mispredicted, "outcome":outcome, "selection_mask": selection_mask} #"fitness_2":min_iou_transferred,
    #             with open(f"{self.stat_path}/all_stats.json", "w") as f:
    #                 json.dump(self.all_tests, f, indent=4)
    #             time.sleep(0.1)

    #             self._step += 1
    #         if self._step >= self.max_steps:
    #             self._done = True
    #         return all_iou, detected_classes
    

    def get_scene_objects(self):

       
        stage = get_current_stage()

        for prim in stage.Traverse():
            
            prim_path = prim.GetPath().pathString
            if prim_path.endswith("Light_04"):
                print(f"Found light {prim_path}")
                light_prim = prim
                break
    
    def random_light_intensity(self, min_intensity=100, max_intensity=800):
        return random.uniform(min_intensity, max_intensity)

    def modify_lights(self, object_dict, index, light_intensity: float = None, light_position: List[float] = None, light_orientation: List[float] = None) -> None:
        """Modify lights in the scene based on task parameters."""

        light_path = self._config['illumination']['light_path']
        # # for use case 1
        # #set_prim_property("/World/warehouse/warehouse_with_forklifts/Warehouse_Empty_small_realtime/RectLight","inputs:intensity", light_intensity)
        #lights_set_1 = [f"{light_path}/RectLight", f"{light_path}/RectLight_01",  f"{light_path}/RectLight_04", f"{light_path}/RectLight_05", f"{light_path}/RectLight_02", f"{light_path}/RectLight_03"] 
        lights_set_2 = [f"{light_path}/CylinderLight", f"{light_path}/DiskLight", f"{light_path}/DistantLight", f"{light_path}/DomeLight",  f"{light_path}/SphereLight"]
        #lights_set_2 = []

        all_intsities = []
        for light in lights_set_2:
            intensity = self.random_light_intensity(min_intensity=100, max_intensity=light_intensity)
            set_prim_property(light, "inputs:intensity", intensity)
            all_intsities.append(intensity)

        scene_light_level = sum(all_intsities)/len(all_intsities)
        object_dict[f"{index}"]['lighting'] = scene_light_level


    #Generate radom position of objects within a defined zone
    def generate_random_positions(self, bounding_box):

        xb_min, yb_min, zb_min, xb_max, yb_max, zb_max = bounding_box
        wood_length_x = abs(xb_max - xb_min)
        wood_length_y = abs(yb_max - yb_min)
        center_point= self.center_point
        side_size_x= self.side_size_x
        side_size_y= self.side_size_y
        height= self.height
        # Uncomment For uc2 ******************************
        x_min = center_point[0] - side_size_x/2 
        x_max = center_point[0] + side_size_x/2 
        y_min = center_point[1] - side_size_y/2 
        y_max = center_point[1] + side_size_y/2       #+ side_size_y/2 #- wood_length_y/2 #for uc1
        z = center_point[2]                           # palette's area  #Remove height / 2 for uce case 2
        # Uncomment For uc1 ******************************
        # x_min = center_point[0] - side_size_x + wood_length_x/2
        # x_max = center_point[0] + side_size_x - wood_length_x/2
        # y_min = center_point[1] - side_size_y + wood_length_y/2     #for uc1
        # y_max = center_point[1] + side_size_y - wood_length_y/2     #+ side_size_y/2 #- wood_length_y/2 #for uc1
        # z = center_point[2] + height/2                             # palette's area  #Remove height / 2 for uce case 2
        #***************************************

        x = random.uniform(x_min, x_max)
        y = random.uniform(y_min, y_max)
        
        return np.array([x, y, z])
    #Modify position and orientation of objects based on LLM/Sampler coordinates, with option to keep non-selected objects at default position or hide them
    def modify_dynamic_objects(self, object_dict, frame_index, test: List[np.ndarray], selection_mask: List[int] = None) -> bool:
        """Places objects EXACTLY according to the LLM/Sampler coordinates without randomness."""
        
        positions = [np.array(position[0]) for position in test]
        orientations_deg = [np.array(orientation[1]) for orientation in test]
        
        # Euler -> Quaternion conversion (Preserves the Z axis only, generated by the LLM)
        orientations = []
        for orient in orientations_deg:
            # orient is [90, 0, rotation_Z_from_LLM].
            # We use 'xyz' to preserve the roll (e.g. 90) which prevents the box from sinking into the ground
            z_angle = orient[2]
            r = R.from_euler('z', z_angle, degrees=True)
            x, y, z, w = r.as_quat()
            orientations.append(np.array([w, x, y, z]))

        #Get z from yaml config
        fixed_z = self._config['zone']['center_point'][2]  # Assuming this is a single value for all objects
        dynamic_prim_paths = []
        dynamic_objects = self.task_objects
        bb_cache = bounds.create_bbox_cache()
        bound_box_dict = {}
        valid = True
        
        frame = {"poses": []}
        dynamic_object_id = 0
        included_object_id = 0

        for obj in dynamic_objects:
            name = obj
            prim_path = "/World/" + name

            if selection_mask[dynamic_object_id] == 1:
                # 1. We use STRICTLY the coordinates imposed by the Sampler
                pos = positions[included_object_id]
                pos[2] = fixed_z  # Override Z with fixed value from config
                rot = orientations[included_object_id]

                # 2. Apply in the scene
                self._modify_object(name, pos, rot, scale="None")
                dynamic_prim_paths.append(prim_path)

                # 3. Shapely collision check
                bound_box, bb_cache = SycoPickPlace.get_bound_box(prim_path, bb_cache)
                bound_box_dict[name] = bound_box

                collision = SycoPickPlace.collision_present(bound_box_dict, name)
                if collision:
                    valid = False
                    print(f"Collision detected for object {name}")

                frame["poses"].append({
                    'prim_path': prim_path,
                    'name': name,
                    'position': pos.tolist(),
                    'orientation': rot.tolist(),
                    'bound_box': bound_box.tolist() if isinstance(bound_box, np.ndarray) else bound_box
                })
                
                included_object_id += 1
            else:
                # If the object is not selected, hide it far below the table
                self._modify_object(name, [0.0, 0.0, -10.0], [1.0, 0.0, 0.0, 0.0], scale="None")

            dynamic_object_id += 1

        object_dict[f"{frame_index}"] = frame
        
        if dynamic_prim_paths:
            prims_list = [RigidPrim(i) for i in dynamic_prim_paths]
            points_list = np.array([p.get_world_pose()[0] for p in prims_list])
            cam_height = self._config['camera']["position"][2]
            self.distances = [cam_height - p[2] for p in points_list]

        return valid, self.stat_path


    # def modify_dynamic_objects(self, object_dict, frame_index, test: List[np.ndarray], selection_mask: List[int] = None):
    #     """Modify dynamic objects in the scene to strictly match LLM/Sampler coordinates."""
        
    #     # 1. Extract positions and orientations from "test" parameters
    #     positions = [np.array(position[0]) for position in test]
    #     orientations_deg = [np.array(orientation[1]) for orientation in test]
        
    #     # Euler (degrees) to Quaternion conversion (w, x, y, z for Omniverse)
    #     orientations = []
    #     for orient in orientations_deg:
    #         r = R.from_euler('xyz', orient, degrees=True)
    #         x, y, z, w = r.as_quat()
    #         quat_wxyz = (w, x, y, z)   
    #         orientations.append(np.array(quat_wxyz))

    #     dynamic_prim_paths = []
    #     dynamic_objects = self.task_objects
    #     bb_cache = bounds.create_bbox_cache()
    #     bound_box_dict = {}
    #     valid = True
        
    #     frame = {"poses": []}
    #     dynamic_object_id = 0
    #     included_object_id = 0

    #     for obj in dynamic_objects:
    #         name = obj
    #         prim_path = "/World/" + name

    #         if selection_mask[dynamic_object_id] == 1:
    #             # The object is selected: we apply the EXACT coordinates from the LLM
    #             pos = positions[included_object_id]
    #             rot = orientations[included_object_id]
                
    #             self._modify_object(name, pos, rot, scale="None")
    #             dynamic_prim_paths.append(prim_path)
                
    #             # Collision check with Shapely / Isaac Sim
    #             bound_box, bb_cache = SycoPickPlace.get_bound_box(prim_path, bb_cache)
    #             bound_box_dict[name] = bound_box
                
    #             collision = SycoPickPlace.collision_present(bound_box_dict, name)
    #             if collision:
    #                 valid = False
    #                 print(f"Collision detected for object {name}")

    #             # Record the data (converted to list for JSON)
    #             frame["poses"].append({
    #                 'prim_path': prim_path,
    #                 'name': name,
    #                 'position': pos.tolist(),
    #                 'orientation': rot.tolist(),
    #                 'bound_box': bound_box.tolist() if isinstance(bound_box, np.ndarray) else bound_box
    #             })
                
    #             included_object_id += 1
    #         else:
    #             # The object is not selected: move it to its default position (or hide it)
    #             try:
    #                 default_pos, default_rot = self.all_dynamic_obj_pos_rot[dynamic_object_id]
    #                 self._modify_object(name, default_pos, default_rot, scale="None")
    #             except AttributeError:
    #                 # Safety: if the default position is not defined, hide the object below the scene
    #                 self._modify_object(name, [0.0, 0.0, -10.0], [1.0, 0.0, 0.0, 0.0], scale="None")

    #         dynamic_object_id += 1

    #     # 2. Save in the main dictionary to generate the dataset/statistics
    #     object_dict[f"{frame_index}"] = frame
        
    #     # 3. Calculate relative distances to the camera
    #     if dynamic_prim_paths:
    #         prims_list = [RigidPrim(i) for i in dynamic_prim_paths]
    #         points_list = np.array([p.get_world_pose()[0] for p in prims_list])
    #         cam_height = self._config['camera']["position"][2]
    #         self.distances = [cam_height - p[2] for p in points_list]

    #     # 4. We return the validity boolean AND the stats path as expected by your pipeline
    #     return valid, self.stat_path

    # def modify_dynamic_objects(self,object_dict, frame_index, test:List[np.ndarray], selection_mask:List[int]=None) -> bool:
    #     """Modify dynamic objects in the scene.

    #     Args:
    #         scene (Scene): The simulation scene.
    #     """
    #     positions = [np.array(position[0]) for position in test]
    #     print(f"Positions: {positions}")
    #     orientations_deg = [np.array(orientation[1]) for orientation in test]
    #     orientations = []

    #     for orient in orientations_deg:

    #         z_angle = np.random.uniform(0, 360) # the 3rd component corresponds to rotation around Z
    #         r = R.from_euler('z', z_angle, degrees=True)
            
    #         # Conversion en quaternion (w, x, y, z)
    #         x, y, z, w = r.as_quat()
    #         orientations = [w, x, y, z]
    #         print(f"^^^^^^^^^^^^^^ Loop Orientation quat: {orientations}")

    #     #orientations = [rotation_utils.euler_angles_to_quat(orientation, degrees=True) for orientation in orientations]
    #     dynamic_prim_paths = []
    #     dynamic_objects = self.task_objects #self._config['dynamic_objects']
    #     bb_cache = bounds.create_bbox_cache()
    #     bound_box_dict = {}
    #     valid = True
    #     indexes = "poses"
    #     #frame = object_dict.get(indexes, None)
    #     frame = {}
    #     frame[f"{indexes}"] = []
    #     dynamic_object_id = 0
    #     included_object_id = 0
    #     print(f"################***************** Frame {frame_index} *******************")
    #     i=0
    #     print(f"Dynamic objects to process: {len(dynamic_objects)}")
    #     for name in dynamic_objects:
    #         prim_path = "/World/" + name
    #         bound_box, bb_cache = SycoPickPlace.get_bound_box(prim_path, bb_cache) # TODO: Move this function out of the task
    #         bound_box_dict[name] = bound_box
    #         z_angle = np.random.uniform(0, 360) # the 3rd component corresponds to rotation around Z
    #         r = R.from_euler('z', z_angle, degrees=True)
    #         # Conversion en quaternion (w, x, y, z)
    #         x, y, z, w = r.as_quat()
    #         orientations = [w, x, y, z]
    #         pos = self.generate_random_positions(bound_box)
    #         print(f"Generated random position: {pos}, orientation: {orientations}")
           
    #         if selection_mask[dynamic_object_id] == 1:
    #             print(f"******************* Object {i+1} *******************")

    #         dynamic_prim_paths.append(prim_path)
    #         self._modify_object(name, pos, orientations, scale="None")
    #         frame[f"{indexes}"].append({
    #             'prim_path': prim_path,
    #             'name': name,
    #             #'usd_path': usd_file_path,
    #             #'scale': scale,
    #             #'color': color,
    #             'position': pos,
    #             'orientation': orientations,
    #             'bound_box': bound_box
    #         })
    #         #print(f"*****************{included_object_id} Object name {name} position {positions[included_object_id]} orientation {orientations[included_object_id]}")
    #         included_object_id += 1
    #         for d in frame[f"{indexes}"]:
    #             for k in ['position', 'orientation', 'bound_box']:
    #                 if isinstance(d[k], np.ndarray):
    #                     d[k] = d[k].tolist()
        
    #         collision = SycoPickPlace.collision_present(bound_box_dict, name)
    #         if collision:
    #             valid = False
    #             print(f"Collisiton detected")
    #         print(f"&&&&&&&&&&&&&&&& {frame[f'{indexes}']}")           #return valid
    #         i+=1
    #         #print(f"*******************dynamic_object_id {dynamic_object_id} *******************")
    #         dynamic_object_id += 1
    #         dynamic_object_id = min(dynamic_object_id, len(dynamic_objects)-1)  # Ensure we don't go out of bounds
    #     #print(f"Bounding box dict {bound_box_dict}")
    #     object_dict[f"{frame_index}"] = frame
        
    #     prims_list = [RigidPrim(i) for i in dynamic_prim_paths]
    #     points_list = np.array([p.get_world_pose()[0] for p in prims_list])
    #     cam_height = self._config['camera']["position"][2]
    #     self.distances = [cam_height - p[2] for p in points_list]

    #     return valid, self.stat_path

    