import abc
import typing
import numpy as np
import typing
import random
from shapely.geometry import Polygon
from shapely.affinity import rotate
from sycogen.generators.abstract_generator import AbstractGenerator

# from ambiegen.generators.abstract_generator import AbstractGenerator
import yaml
import cv2
import os
import logging  # as log
from numpy import dot
from numpy.linalg import norm
import matplotlib.pyplot as plt
from descartes import PolygonPatch  #

log = logging.getLogger(__name__)


class BoxSceneGenerator(AbstractGenerator):
    """Abstract class for all generators."""

    def __init__(
        self,
        object_param_dict: dict = None,
        min_lumen: float = 1000,
        max_lumen: float = 15000,
        max_rotation: float = 180,
        base_yaml_path: str = "",
        name: str = "",
    ):
        """Initialize the generator.
        UC1 min lumen 1000, max lumen 2 500
        UC2 3D scanning min lumen 1000 max lumen 15 000

        Args:
            config (dict): Dictionary containing the configuration parameters.
        """
        super().__init__()
        self.base_yaml_path = base_yaml_path
        with open(base_yaml_path, "r") as file:
            config = yaml.safe_load(file)
        self.cent_point = config["zone"]["center_point"]
        self.x_max = config["zone"]["side_size_x"]
        self.y_max = config["zone"]["side_size_y"]

        self.box_num = len(object_param_dict)
        self.box_x_sizes = [
            object_param_dict[object_param][0] for object_param in object_param_dict
        ]
        self.box_y_sizes = [
            object_param_dict[object_param][1] for object_param in object_param_dict
        ]
        print(f"Box sizes {self.box_x_sizes}, {self.box_y_sizes}")
        self.x_range = [
            self.cent_point[0] - self.x_max + 0.04,
            self.cent_point[0] + self.x_max - 0.04,
        ]
        self.y_range = [
            self.cent_point[1] - self.y_max + 0.05,
            self.cent_point[1] + self.y_max - 0.05,
        ]  # + box_width/2  - box_width/2
        self.min_lumen = min_lumen
        self.max_lumen = max_lumen
        self.max_rotation = max_rotation
        self.genotype = []


        self.name = name
        # self.selection_mask = [0]*self.box_num
        self.num_per_type = 1  # number of candidates per type, used in mask generation
        self.box_type_num = len(config["dynamic_objects"])
        print(f"Box type number {self.box_type_num}")
        self.l_b, self.u_b = self.get_bounds()
        self.test_found = 0
        self.num_cardboxes = 3

    @property
    def size(self):
        return 1 #len(self.l_b)

    @property
    def lower_bound(self):
        return [0]*len(self.l_b)

    @property
    def upper_bound(self):
        return [1]*len(self.u_b)

    def get_bounds(self):
        z_coord = self.cent_point[2]
        l_b = []
        u_b = []
        l_b_position = [
            self.x_range[0],
            self.y_range[0],
        ]
        u_b_position = [
            self.x_range[1],
            self.y_range[1],
        ]
        l_b_rotation = [0]
        u_p_rotation = [self.max_rotation]
        for i in range(self.box_num):
            box_l = [l_b_position, l_b_rotation]
            l_b.append(box_l)
            box_u = [u_b_position, u_p_rotation]
            u_b.append(box_u)
        l_b = [l_b, self.min_lumen, self.min_lumen, [0]*self.box_type_num]
        u_b = [u_b, self.max_lumen, self.max_lumen, [1]*self.box_type_num]


        l_b = self.flatten_test_case(l_b)
        u_b = self.flatten_test_case(u_b)
        #print(f"Lower bound size {len(l_b)}")

        return l_b, u_b

    def flatten_test_case(self, test):
        result = []
        for item in test:
            if isinstance(item, list):
                result.extend(self.flatten_test_case(item))
            else:
                result.append(item)
        return np.array(result)

    def generate_mask(self, action, num_candidates_per_type=4):
        mask = []
        
        for count in action:
            # Include `count` ones and the rest as zeros up to num_candidates_per_type
            ones = [1] * min(count, num_candidates_per_type)
            zeros = [0] * (num_candidates_per_type - len(ones))
            mask.extend(ones + zeros)
        if not any(mask[:self.num_cardboxes]):
            random_index = random.randint(0, self.num_cardboxes - 1)
            mask[random_index] = 1
        return mask

    def generate_random_test(self, genotype=True):
        box_positions = []
        # lumunosity = float(np.random.choice(np.arange(self.min_lumen, self.max_lumen, 100)))#random.uniform(self.min_lumen, self.max_lumen)

        lumunosity1 = float(
            np.random.choice(np.arange(self.min_lumen, self.max_lumen, 500))
        )
        lumunosity2 = float(
            np.random.choice(np.arange(self.min_lumen, self.max_lumen, 500))
        )

        z_coord = self.cent_point[2]

        box_coordinates_list = []
        iterations = 0
        # box_orientations_list = []
        b = 0
        # selected_objects = [3, 1, 1, 1, 1]
        selected_objects = np.random.randint(
            [0] * self.box_type_num,
            [self.num_per_type + 1] * self.box_type_num,
            size=self.box_type_num,
        ).tolist()
        self.selection_mask = self.generate_mask(
            selected_objects, num_candidates_per_type=self.num_per_type
        )
        # self.selection_mask = [0, 0, 1, 1, 1]
        # self.selection_mask[0] = 1 # always include the first box
        box_num = sum(selected_objects)
        # print(f"Selection mask {self.selection_mask}")
        # print(f"Box number {self.box_num}")
        accepted_boxes = 0
        included_positions = []

        while len(box_coordinates_list) < (self.box_num):
            box_position = []
            x = random.uniform(self.x_range[0], self.x_range[1])
            y = random.uniform(self.y_range[0], self.y_range[1])
            orientation = float(np.random.choice(np.arange(0, self.max_rotation, 5)))
            to_include = False
            if self.selection_mask[b] == 0:
                # to_include = True
                box_coordinates_list.append([x, y, orientation])
                # print(f"Box {b} at position {x}, {y}, {orientation} fits: {to_include}")
                box_position.append([x, y])
                box_position.append([orientation])
                box_positions.append(box_position)
                b += 1
            else:
                to_include = self.box_fits([x, y, orientation], box_coordinates_list)

            if to_include:
                box_coordinates_list.append([x, y, orientation])
                box_position.append([x, y])
                box_position.append([orientation])
                box_positions.append(box_position)
                included_positions.append([x, y, orientation, b])

                # print(f"Box {b} at position {x}, {y}, {orientation} fits: {to_include}")
                b += 1

            iterations += 1  # to ensure we don't get stuck
            if iterations > 300:
                box_positions = []
                box_coordinates_list = []
                included_positions = []
                iterations = 0
                b = 0
                selected_objects = np.random.randint(
                    [0] * self.box_type_num,
                    [self.num_per_type + 1] * self.box_type_num,
                    size=self.box_type_num,
                ).tolist()
                self.selection_mask = self.generate_mask(
                    selected_objects, num_candidates_per_type=self.num_per_type
                )
                print(f"Resetting box coordinates, iterations {iterations}")

        test = [included_positions, [lumunosity1, lumunosity2]]
        #test.extend(self.selection_mask)
        print(f"Current test {test}")
        self.genotype = test
        self.test_found += 1

        return self.genotype

    def normalize(self, test, l_b, u_b):
        result = (test - l_b) / (u_b - l_b)
        return result

    def denormalize(self, normalized, l_b, u_b):
        """Map normalized test values back to the original bounds."""
        return normalized * (u_b - l_b) + l_b
    
    def normalize_test(self, test):
        test_boxes = test[0]
        test_lum = test[1]
        norm_boxes_list = []
        for i in range(len(test_boxes)):
            box = self.normalize(np.array(test_boxes[i]), np.array([self.x_range[0], self.y_range[0], 0, 0]), np.array([self.x_range[1], self.y_range[1], self.max_rotation, self.box_type_num]))
            norm_boxes_list.append(list(box))
        norm_lum = self.normalize(np.array(test_lum), np.array([self.min_lumen, self.min_lumen]), np.array([self.max_lumen, self.max_lumen]))
        norm_test = [norm_boxes_list, [norm_lum[0], norm_lum[1]]]
        #print(f"Normalized test {norm_test}")
        return norm_test
        



    def deflatten_test(self, flat_test):
        """Convert a flattened (optionally denormalized) vector back into
        [box_positions, lumunosity1, lumunosity2]."""
        #print(f"Flat test size {len(flat_test)}")
        #print(f"Flat test {flat_test}")
        to_validate = []
        z_coord = self.cent_point[2]
        test_mask = np.zeros(self.box_type_num)
        boxes = flat_test[0]
        #print(f"Boxes in deflatten: {boxes}")

        idx = 0
        box_positions = []
        for t in range(len(boxes)):
            x, y = boxes[t][:2]
            orientation = boxes[t][2]
            box_type = boxes[t][3]
            #print(f"Box type: {box_type}")
            test_mask[int(box_type)] = 1

            box_positions.append([[x, y, z_coord], [90, 0, orientation]])

            to_validate.append([x, y, orientation, box_type])

        lumunosity1 = flat_test[1][0]
        lumunosity2 = flat_test[1][1]
        return [box_positions, lumunosity1, lumunosity2, list(test_mask), to_validate]

    def cmp_func(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute the distance between two flattened test cases."""
        x_norm = self.flatten_test_case(self.normalize_test(x[0]))
        y_norm = self.flatten_test_case(self.normalize_test(y[0]))
        if len(x_norm) > len(y_norm):
            y_norm = np.pad(y_norm, (0, len(x_norm) - len(y_norm)), 'constant', constant_values=0)
        elif len(y_norm) > len(x_norm):
            x_norm = np.pad(x_norm, (0, len(y_norm) - len(x_norm)), 'constant', constant_values=0)
        # print(x_flat)
        # rint(y_flat)
        dist = np.linalg.norm(x_norm - y_norm)
        #print(f"Dist {dist}")

        return dist

    def get_genotype(self):
        return self.genotype

    def get_phenotype(self):
        self.phenotype = self.genotype2phenotype(self.genotype)
        return self.phenotype

    def genotype2phenotype(self, genotype):
        #print(f"Genotype input: {genotype}")
        test = self.deflatten_test(genotype)
        # print(f"Decoded luminosity {test[1]}, {test[2]}")
        #print(f"Decoded positions {test[4]}")
        #print(f"Decoded mask {test[3]}")
        return test

    def get_rectangle(self, cent_point, side_x, side_y):
        min_x = cent_point[0] - side_x
        max_x = cent_point[0] + side_x
        min_y = cent_point[1] - side_y
        max_y = cent_point[1] + side_y

        # Create a Polygon object representing the rectangle
        rectangle = [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y]]
        return rectangle

    def is_valid(self, test):
        box_list = test[4]
        outer_polygon = Polygon(
            self.get_rectangle(self.cent_point, self.x_max, self.y_max)
        )

        innner_polygons = [
            rotate(
                Polygon(
                    self.get_rectangle(
                        coord[:2], self.box_x_sizes[int(coord[3])] / 2, self.box_y_sizes[int(coord[3])] / 2
                    )
                ),
                angle=coord[2],
                origin="centroid",
                use_radians=False,
            )
            for i, coord in enumerate(box_list)
        ]

        self.outer_polygon = outer_polygon
        self.innner_polygons = innner_polygons.copy()

        # self.visualize_test(save_name="test2")
        buffer_distance = 0.01  # Adjust this to set how wide the buffer zone should be

        for i in range(len(innner_polygons)):
            buffered_inner = innner_polygons[i].buffer(buffer_distance)
            is_inside = innner_polygons[i].within(outer_polygon)
            if not (is_inside):
                #print(f"Box {innner_polygons[i]} is outside the outer polygon")
                return False, "Box {innner_polygons[i]} is outside the outer polygon"
            for j in range(i + 1, len(innner_polygons)):
                if innner_polygons[j].intersects(buffered_inner):
                    #print(f"Box {box_list[i]} intersects with box {box_list[j]}")
                    return False, f"Box {box_list[i]} intersects with box {box_list[j]}"

        return True, "Valid"

    def box_fits(self, current_box, box_list):
        outer_polygon = Polygon(
            self.get_rectangle(self.cent_point, self.x_max, self.y_max)
        )

        # innner_polygons = [rotate(Polygon(self.get_rectangle(coord[:2], self.box_x_sizes[i]/2, self.box_y_sizes[i]/2)),angle=coord[2] + 90, origin='centroid', use_radians=False ) for i, coord in enumerate(box_list) if self.selection_mask[i] == 1]
        # current_polygon = rotate(Polygon(self.get_rectangle(current_box, self.box_x_sizes[len(box_list)]/2, self.box_y_sizes[len(box_list)]/2)), angle=current_box[2] + 90, origin='centroid', use_radians=False)

        # remove 90 for 3d scanning use case
        innner_polygons = [
            rotate(
                Polygon(
                    self.get_rectangle(
                        coord[:2], self.box_x_sizes[i] / 2, self.box_y_sizes[i] / 2
                    )
                ),
                angle=coord[2],
                origin="centroid",
                use_radians=False,
            )
            for i, coord in enumerate(box_list)
            if self.selection_mask[i] == 1
        ]
        current_polygon = rotate(
            Polygon(
                self.get_rectangle(
                    current_box,
                    self.box_x_sizes[len(box_list)] / 2,
                    self.box_y_sizes[len(box_list)] / 2,
                )
            ),
            angle=current_box[2],
            origin="centroid",
            use_radians=False,
        )

        self.outer_polygon = outer_polygon
        self.innner_polygons = innner_polygons.copy()

        self.innner_polygons.append(current_polygon)

        # self.visualize_test(save_name="test2")
        # buffer_distance = 0.05  # Adjust this to set how wide the buffer zone should be
        buffer_distance = 0.01

        for inner_polygon in innner_polygons:
            #    if current_polygon.intersects(inner_polygon):
            #        return False
            buffered_inner = inner_polygon.buffer(buffer_distance)
            if current_polygon.intersects(buffered_inner):
                #print(f"Box {current_box} intersects with existing boxes")
                return False

        is_inside = current_polygon.within(outer_polygon)
        if not (is_inside):
            #print(f"Box {current_box} is outside the outer polygon")
            return False

        return True

    def visualize_test(
        self, save_dir: str = "generated_tests", save_name: str = "test2.png"
    ):
        fig, ax = plt.subplots(figsize=(6, 6))

        # Original polygon (blue)
        x, y = self.outer_polygon.exterior.xy
        ax.fill(x, y, alpha=0.5, fc="blue", ec="black", label="Original Polygon")

        for rotated_poly in self.innner_polygons:
            # Rotated polygon (green)
            x, y = rotated_poly.exterior.xy
            ax.fill(
                x, y, alpha=0.5, fc="green", ec="black", label="Rotated Polygon (CCW)"
            )

        ax.set_aspect("equal")
        # ax.legend()
        plt.grid(True)

        if not (os.path.exists(save_dir)):
            os.makedirs(save_dir, exist_ok=True)
        final_path = os.path.join(save_dir, f"{save_name}.png")
        log.info(f"Saving image at path {final_path}")
        fig.savefig(final_path, bbox_inches="tight", dpi=300)
        plt.close()
