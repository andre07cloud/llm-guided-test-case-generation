


from sycogen.executors.abstract_executor import AbstractExecutor
from sycogen.validators.abstract_validator import AbstractValidator
import json
import subprocess
import logging
import re
import os
import signal
log = logging.getLogger(__name__)


class BoxSceneExecutor(AbstractExecutor):
    """
    Class for executing the test scenarios in the BeamNG simulator
    """
    def __init__(self, generator, test_validator: AbstractValidator= None, results_path: str = None, execution_script:str = None):
        super().__init__(generator, test_validator, results_path)

        if not(execution_script is None):
            self.execution_script = execution_script
        else:
            self.execution_script = "vision_based_rotation_controller_2.0.py"
        self.n_sim_evals = 0

    def _execute(self, test) -> float:


        print(f"Executing test in IsaacSim")
        log.info(f"Simulation {self.n_sim_evals}")
        config = json.dumps(test)
        fitness = 0
        try:
           # completed_process = subprocess.check_output(["/isaac-sim/python.sh", self.execution_script, "--config", config], 
           #  timeout=400) #   ,     run    stdout=subprocess.PIPE     stderr=subprocess.PIPE, text=True,   
            #print(f"Current config {config}")
            p = subprocess.Popen(["/isaac-sim/python.sh", self.execution_script, "--config", config], text=True, start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE )#   
            stdout, stderr = p.communicate(timeout=400)
            #p.wait(timeout=400) 
            #completed_process = subprocess.run(["/isaac-sim/python.sh", self.execution_script, "--config", config]
            #     ) #   ,     run    stdout=subprocess.PIPE                     
            #completed_process.wait()
            fitness_value = 0
            last_line = ""

            #output_lines = completed_process.splitlines()
            output_lines = stdout.splitlines()
            #print("Output lines", output_lines[-12:])
            if output_lines:
                
                for l, line in enumerate(output_lines[-12:]):
                    #print(f"{l} {line}")
                    if line.find("{") != -1 and line.find("}") != -1:
                        last_line = line
                if last_line:
                    #print(f"Target line {last_line}")
                    #print(f"Target line {last_line}")
                    start_index = last_line.find("{")
                    end_index = last_line.find("}")
                    result_dict = last_line[start_index:end_index + 1]

                    result_dict = result_dict.replace("'", '"')
                    result_dict = result_dict.replace("\\", "")

                    result_dict = json.loads(result_dict)
    
                    print(f"Test execution data {result_dict}")
                    log.info(f"Test execution data {result_dict}")
                    #print(result_dict["pick_distance"]*1000 )
                    fitness_value = result_dict["pick_distance"]*100 + result_dict["max_rot_deviation"]
                    if result_dict["test_outcome"] == "FAIL":
                        fitness_value += 5
                else:
                    result_dict = {"test_outcome": "CRASH"}
                    log.info(f"{result_dict}")
                    log.info(f"Debugging info {output_lines[-12:]}")
                    
                log.info(f"Test scenario fitness is {fitness_value}")
                
                
                #print(f"Test scenario fitness is {fitness_value}")
                fitness = -fitness_value#-1/fitness_value
                self.test_dict[self.exec_counter].update(result_dict)

                self.n_sim_evals += 1
            else:
                log.info("No output from the script.")
        
        except subprocess.TimeoutExpired:
            log.info(f"Timeout exception")
            self.test_dict[self.exec_counter]["info"] = "Timeout Error"
            self.test_dict[self.exec_counter]["test_outcome"] = "TIMEOUT"
            #os.killpg(os.getpgid(completed_process.pid), signal.SIGTERM)
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
        except Exception as e:
            #print(f"Exception {e}")
            self.test_dict[self.exec_counter]["info"] = "Error"
            self.test_dict[self.exec_counter]["test_outcome"] = "CRASH"
            log.info(f"Exception happened")

        return fitness