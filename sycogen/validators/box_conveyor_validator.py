from abc import ABC, abstractmethod
from sycogen.validators.abstract_validator import AbstractValidator
from shapely.geometry import Polygon
import typing
import logging
import time
log = logging.getLogger(__name__)
class BoxConveyorValidator(AbstractValidator):
    def __init__(self, cent_point:typing.List[float], x_size_max:float, y_size_max:float,  box_width:float, box_height:float, generator):
        self.cent_point = cent_point
        self.max_y = y_size_max
        self.max_x = x_size_max
        self.box_width  = box_width
        self.box_height = box_height
        self.generator = generator


    def is_valid(self, test) -> (bool, str):
        #log.info(f"test {test}")
        box_list = [box[0] for box in test[0]]
        
        rand = int(time.time()*1000000)
        valid, info  = self.box_fits(box_list)
        #PYTHif not(valid):
            #log.info(f"invalid")
            #log.info(f"{box_list}")
            
            #self.generator.visualize_test(test, save_dir="./invalid", save_path=str(rand)+".png")

        return valid, info
    

    def get_rectangle(self, cent_point, side_x, side_y):
        min_x = cent_point[0] - side_x
        max_x = cent_point[0] + side_x
        min_y = cent_point[1] - side_y
        max_y = cent_point[1] + side_y

        # Create a Polygon object representing the rectangle
        rectangle = [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]]
        return rectangle


        
    def box_fits(self, box_list):
        
        outer_polygon = Polygon(self.get_rectangle(self.cent_point, self.max_x, self.max_y))
        
        innner_polygons = [Polygon(self.get_rectangle(coord, self.box_width/2, self.box_height/2)) for coord in box_list ]


        n = len(innner_polygons)

        for i in range(n):
            for j in range(i + 1, n):
                poly1 = Polygon(innner_polygons[i])
                poly2 = Polygon(innner_polygons[j])

                # Check if polygons intersect
                if poly1.intersects(poly2):
                    
                    return False, f"Polygons {i+1} and {j+1} intersect."


        for inner_polygon in innner_polygons:
            if not(inner_polygon.within(outer_polygon)):
                return False, "Polygon out of the defined bounds"
            

        return True, "Valid test"
