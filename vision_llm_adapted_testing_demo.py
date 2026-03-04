import numpy as np
from typing import List

# Simulation app start needs to superceed other omni imports
from common.simulation_utils import parse_commandline_args, launch_simulation_world
args = parse_commandline_args()
simulation_app, env = launch_simulation_world(args.headless)

from tasks.pick_place import SycoPickPlace
from tasks.vision_pick_place import SycoVisionPickPlace
from tasks.vision_pick_place_testing import SycoVisionPickPlaceTesting
from controllers.rmpflow import SycoRMPFlowController
from controllers.operation import SycoOperation, SycoOperationType
from common.pick_place_utils import SycoPose
from models.vision_model_rgb import VisionModelRGB
from sensors.camera import SycoCamera
#from llm_adapted_strategy_ .llm_tester import LLMTester   # remplace BoxSceneGenerator + boucle random
from llm_adapted_strategy.llm_tester import LLMTester
import omni.isaac.core.utils.rotations as rotation_utils
import traceback
import time
import json
from datetime import datetime

# Env setup
dt = 1/40
env.set_simulation_dt(physics_dt=dt, rendering_dt=dt)

model = VisionModelRGB(model_file="yolo11n-seg.pt")
print(f"Model loaded")

# Define task parameters
#task = SycoVisionPickPlaceTesting(config_file_name="vision_box_testing_config.yaml", model=model, max_steps=10)
task = SycoVisionPickPlaceTesting(config_file_name="vision_polishing_testing_config.yaml", model=model, max_steps=10)

obj_size_dict = task.set_up_scene(env.scene)

# LLMTester remplace BoxSceneGenerator + generate_random_test()
# Pour changer de LLM : modifier llm.provider dans llm_tester_config.yaml ("qwen" | "gemini")
tester = LLMTester(
    config_file="llm_adapted_strategy/llm_tester_config.yaml",
    object_param_dict=obj_size_dict,
    #base_yaml_path="tasks/vision_box_testing_config.yaml", 
    base_yaml_path="tasks/vision_polishing_testing_config.yaml", 
    resume=False,
)
tester.initialize()

save_frame_period = 20
object_dict = {}
index = 0
stat_path = None
env.reset()
today = datetime.now().strftime("%Y%m%d_%H%M%S_")

# Main simulation and control loop
while simulation_app.is_running():
    # Render the world
    env.step(render=True)
    if env.is_playing():

        if env.current_time_step_index == 0:
            env.reset()
            print(f"Doing reset")

        if env.current_time_step_index < 100:
            continue

        if task.is_done():
            break

        if env.current_time_step_index % save_frame_period == 0:
            task.get_scene_objects()

            # Remplace generator.generate_random_test()
            # Gère automatiquement : subspace courant → agrégation → appel LLM → subspace suivant
            scene = tester.get_next_scene()

            print(f"@@@@@@@@@@@@@@@@@@@@@Scene generated: {scene}")

            if scene is None:
                print("LLMTester: pipeline complete.")
                break

            if not scene.is_valid or not scene.phenotype:
                tester.report_invalid(scene)
                continue

            if len(scene.phenotype) > 0:
                task.pause_generation = True
                time.sleep(0.1)
                try:
                    print("######################################################################")
                    print("************ Generating new test scene ****************")

                    _, stat_path = task.modify_dynamic_objects(object_dict, index, scene.phenotype, scene.mask)
                    task.modify_lights(object_dict, index, light_intensity=scene.lum1)
                    time.sleep(0.1)

                    # dataset=False : mode test (calcul IoU + classes détectées)
                    all_iou, detected_classes = task.get_ground_truth_detections(
                        today, scene.phenotype, scene.mask, index, dataset=False
                    )

                    # Reporter le résultat au LLMTester pour agrégation
                    true_classes = [0] * max(len(all_iou), len(detected_classes))
                    outcome = "pass" if (all_iou and min(all_iou) >= 0.9) else "fail"
                    tester.report_result(scene, all_iou, detected_classes, true_classes, outcome)

                    print(f"[{index}] outcome={outcome}  min_iou={min(all_iou):.3f if all_iou else 'N/A'}  subspace={scene.subspace_id}")

                except Exception as e:
                    print(f"Exception occured during test generation: {e}")
                    traceback.print_exc()
                    tester.report_invalid(scene)
                    continue

                object_dict[f"{index}"]['image'] = f"images/{index}.png"
                object_dict[f"{index}"]['label'] = f"labels/{index}.txt"
                index += 1

            with open(f'{stat_path}.json', 'w') as f:
                json.dump(object_dict, f, indent=2)

tester.print_final_report()
simulation_app.close()
