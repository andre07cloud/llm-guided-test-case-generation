from models.sycomodel import SycoModel
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

# class VisionModelRGB(SycoModel):
#     def __init__(self, model_file: str = None) -> None:
#         super().__init__(model_file)
#         self._load_model()  


#     def _load_model(self):
#         #self.model = YOLO('yolov8n-obb.yaml')
#         self.model = YOLO(self.model_file)

#     def _do_inference(self, image):
#         #print(f"Image {image}")

#         image = Image.fromarray(image)
#         results = self.model(image, imgsz=960)
#         result = results[0]
#         obb = result.obb.xywhr.cpu().numpy()
#         self.obb = obb

#         final_boxes = []
#         angles = []
#         boxes = []
#         #if not(self.stop_inference):
#         for box in obb:
#             box_coordinates = box
#             x_cent, y_cent, w, h, rotation = box_coordinates
#             # print(f"Rotation in rad {rotation}")
#             #if rotation < 0:
#             if rotation > np.pi/2:
#                 rotation = rotation - np.pi
#             angle  = round(np.rad2deg(rotation), 3)#round((45*rotation)/0.785, 3) 
#             print(f"Detected rotations {angle}")
#             boxes.append([x_cent, y_cent, w, h, angle])
#             angles.append(angle)
#             final_boxes.append([x_cent, y_cent, angle])
#                 #self.stop_inference = True # stopping inference for failure collection
       
#         return final_boxes
    

#     def _get_predicted_boxes(self, image):
#         image = Image.fromarray(image)
#         results = self.model(image)
#         result = results[0]
#         obb = result.obb.xywhr.cpu().numpy()
#         self.obb = obb

#         all_polygons = []

#         for box in obb:
#             box_coordinates = box
#             x_cent, y_cent, w, h, rotation = box_coordinates
#             # print(f"Rotation in rad {rotation}")
#             #if rotation < 0:
#             if rotation > np.pi/2:
#                 rotation = rotation - np.pi
#             angle  = round(np.rad2deg(rotation), 3)#round((45*rotation)/0.785, 3) 
#             rect = ((x_cent, y_cent), (w, h), angle)
            
#             polygon = cv2.boxPoints(rect) 
#             all_polygons.append(polygon)
        

       
#         return all_polygons
    
#     def _get_predicted_classes(self, image):
#         image = Image.fromarray(image)
#         results = self.model(image)
#         result = results[0]
#         classes = result.obb.cls.cpu().numpy()
#         classes = classes.astype(int)
#         return classes
    
class VisionModelRGB(SycoModel):
    def __init__(self, model_file: str = None) -> None:
        super().__init__(model_file)
        # Si aucun fichier n'est fourni, on charge par défaut YOLOv11 segmentation
        if self.model_file is None:
            self.model_file =  'yolo11n-seg.pt' #model_file  # Remplacez par le chemin par défaut souhaité 
        self._load_model()  

    def _load_model(self):
        # Chargement du modèle. Assurez-vous d'avoir un fichier .pt de type SEGMENTATION
        self.model = YOLO(self.model_file)

    def _do_inference(self, image):
        image = Image.fromarray(image)
        # Inference standard
        results = self.model(image, imgsz=960)
        result = results[0]
        
        final_polygons = []
        
        # Vérification si des masques ont été détectés
        if result.masks is not None:
            # result.masks.xy renvoie une liste de tableaux numpy. 
            # Chaque tableau contient les points (x,y) du contour du polygone.
            masks_contours = result.masks.xy
            
            for contour in masks_contours:
                # contour est un array de forme (N, 2) contenant les points x,y du polygone
                # On le convertit en liste pour faciliter la manipulation ou l'enregistrement
                polygon_points = contour.tolist()
                
                # Pour visualiser ou traiter, on peut garder le format liste
                final_polygons.append(polygon_points)
                
                # DEBUG: Afficher le nombre de points du polygone détecté
                # print(f"Detected polygon with {len(polygon_points)} points")

        return final_polygons
    

    def _get_predicted_boxes(self, image):
        """
        Adapté pour retourner les polygones de segmentation au lieu des OBB.
        """
        image = Image.fromarray(image)
        results = self.model(image)
        result = results[0]

        all_polygons = []

        if result.masks is not None:
            # Extraction des contours exacts (Instance Segmentation)
            # Contrairement à l'OBB qui force un rectangle, ici on a la forme réelle.
            masks_contours = result.masks.xy
            
            for contour in masks_contours:
                # contour est un array numpy [[x1, y1], [x2, y2], ...]
                # C'est exactement ce qu'il faut pour créer un label de segmentation (fichier .txt YOLO)
                
                # Note: Si vous avez besoin d'un format spécifique (ex: aplati), 
                # vous pouvez le transformer ici. Pour l'instant, on retourne les points (N, 2).
                all_polygons.append(contour)
       
        return all_polygons
    
    def _get_predicted_classes(self, image):
        image = Image.fromarray(image)
        results = self.model(image)
        result = results[0]
        
        # Récupération des classes
        if result.boxes is not None:
            classes = result.boxes.cls.cpu().numpy()
            classes = classes.astype(int)
        else:
            classes = np.array([])
            
        return classes



    def predict(self, input_data:dict) -> list:
        image = input_data['rgb']

        image_plane_positions = self._do_inference(image)

        return image_plane_positions
        