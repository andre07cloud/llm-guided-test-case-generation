"""
llm_tester/llm_tester.py
=========================
Main orchestrator of the LLM Subspace Testing pipeline.

CHANGING LLM: just one line in llm_tester_config.yaml
  llm:
    provider: "qwen"     ← change here: "qwen" | "gemini" | ...

The pipeline (sampler, aggregator, registry) does NOT know which LLM is used.
It always calls the same BaseStrategist interface.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Optional

import yaml

from llm_tester.aggregator import MetricsAggregator
from llm_tester.base_strategist import BaseStrategist
from llm_tester.models import (
    LevelAMap,
    SceneDescriptor,
    SceneResult,
    Subspace,
    SubspaceResult,
)
from llm_tester.registry import SemanticMemory, SubspaceRegistry
from llm_tester.sampler import SubspaceSampler

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# Factory: instantiates the correct strategist according to config
# ═══════════════════════════════════════════════════════════════

def build_strategist(config: Dict) -> BaseStrategist:
    """
    Returns the strategist configured according to config["llm"]["provider"].

    ADDING A NEW LLM:
      1. Create llm_tester/myllm_strategist.py inheriting from BaseStrategist
      2. Implement _configure_client() and _call_llm()
      3. Add an entry in PROVIDERS below
      4. Set provider: "myllm" in llm_tester_config.yaml
    """
    PROVIDERS = {
        "qwen":   _build_qwen,
        "gemini": _build_gemini,
    }

    provider = config.get("llm", {}).get("provider", "qwen").lower()
    builder  = PROVIDERS.get(provider)

    if builder is None:
        raise ValueError(
            f"Unknown LLM provider: '{provider}'. "
            f"Available: {list(PROVIDERS.keys())}."
        )

    log.info(f"LLM provider: '{provider}'")
    return builder(config)


def _build_qwen(config: Dict) -> BaseStrategist:
    from .qwen_strategist import QwenStrategist
    return QwenStrategist(config)


def _build_gemini(config: Dict) -> BaseStrategist:
    from .gemini_strategist import GeminiStrategist
    return GeminiStrategist(config)


# ═══════════════════════════════════════════════════════════════
# LLMTester
# ═══════════════════════════════════════════════════════════════

class LLMTester:
    """
    Main orchestrator. Does not depend on any specific LLM.
    Changing LLM = change llm.provider in the YAML. That's it.
    """

    MAX_PATCH_ATTEMPTS = 3

    def __init__(
        self,
        config_file: str,
        object_param_dict: Dict,
        base_yaml_path: str,
        resume: bool = False,
    ):
        with open(config_file, "r") as f:
            self.config = yaml.safe_load(f)

        self.object_param_dict = object_param_dict
        self.base_yaml_path    = base_yaml_path
        self.resume            = resume

        self._strategist : Optional[BaseStrategist]    = None
        self._sampler    : Optional[SubspaceSampler]   = None
        self._aggregator : Optional[MetricsAggregator] = None
        self._registry   : Optional[SubspaceRegistry]  = None
        self._memory     : Optional[SemanticMemory]    = None

        self._current_subspace    : Optional[Subspace]    = None
        self._current_scenes      : List[SceneDescriptor] = []
        self._current_scene_index : int                   = 0
        self._current_results     : List[SceneResult]     = []
        self._level_a_map         : Optional[LevelAMap]   = None

        self._subspace_count    : int = 0
        self._total_scene_count : int = 0

    def initialize(self):
        log.info("=" * 55)
        log.info(f"LLMTester (provider={self.config.get('llm',{}).get('provider','?')})")
        log.info("=" * 55)

        cfg = self.config

        #Read zone automatically from the config and pass to the generator
        with open(self.base_yaml_path, 'r') as f:
            vision_cfg = yaml.safe_load(f)

        zone = vision_cfg.get("zone", {})
        center = zone.get("center_point", [0, 0, 0])
        side_x = zone.get("side_size_x", 1.0)
        side_y = zone.get("side_size_y", 1.0)

        max_box_dim = 0.2 # default value
        if self.object_param_dict:
            # object_param_dict contains the sizes [size_x, size_y, size_z]
            max_box_dim = max([max(dims[0], dims[1]) for dims in self.object_param_dict.values()])
        print("****************************************************************************************")
        print("****************************************************************************************")
        print(f"Max box dimension from object_param_dict: {max_box_dim}")
        # The margin is half of this largest dimension
        margin = max_box_dim

        #Min/Max boud for the box generator are deduced from the zone parameters
        x_min = round(center[0] - (side_x / 2) + margin, 3)
        x_max = round(center[0] + (side_x / 2) - margin, 3)
        y_min = round(center[1] - (side_y / 2) + margin, 3)
        y_max = round(center[1] + (side_y / 2) - margin, 3)

        #Update intern configuration for the box generator
        if "scene" not in cfg:cfg["scene"] = {}
        cfg["scene"]["x_range"] = [x_min, x_max]
        cfg["scene"]["y_range"] = [y_min, y_max]
        cfg["scene"]["z_coord"] = center[2] # Z set dynamically!
        #Inject directly insde LLM Vocabulary
        for constraint in cfg["constraints"]["available"]:
            if constraint["name"] == "box_x_position":
                constraint["low"]  = x_min
                constraint["high"] = x_max
            elif constraint["name"] == "box_y_position":
                constraint["low"]  = y_min
                constraint["high"] = y_max
        
        log.info(f"Generation zone: center={center}, side_x={side_x}, side_y={side_y}")
        log.info(f"Box generator bounds: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}]")

        from sycogen.generators.box_scene_generator_variable import BoxSceneGenerator
        box_generator = BoxSceneGenerator(
            object_param_dict=self.object_param_dict,
            base_yaml_path=self.base_yaml_path,
            name="box_scene_generator_llm",
        )

        self._sampler    = SubspaceSampler(cfg, box_generator)
        self._strategist = build_strategist(cfg)        # ← factory here
        self._aggregator = MetricsAggregator(cfg)

        out_cfg = cfg["output"]
        self._registry = SubspaceRegistry(
            registry_path=out_cfg["subspace_registry_path"],
            similarity_threshold=cfg["testing"]["similarity_threshold"],
        )
        self._memory      = SemanticMemory(out_cfg["level_a_map_path"])
        self._level_a_map = self._memory.load()
        os.makedirs(out_cfg["results_dir"], exist_ok=True)

        if not self.resume:
            self._level_a_map = self._memory._initial_map()
            self._memory.save(self._level_a_map)

        self._start_next_subspace()
        log.info("LLMTester ready.")

    def get_next_scene(self) -> Optional[SceneDescriptor]:
        if self._current_scene_index < len(self._current_scenes):
            scene = self._current_scenes[self._current_scene_index]
            self._current_scene_index += 1
            self._total_scene_count   += 1
            return scene

        if self._current_subspace is not None and self._current_results:
            self._finalize_current_subspace()

        if self.is_terminated():
            return None

        self._start_next_subspace()

        if self._current_scenes:
            scene = self._current_scenes[0]
            self._current_scene_index = 1
            self._total_scene_count  += 1
            return scene

        return None

    def report_result(
        self,
        scene: SceneDescriptor,
        all_iou: List[float],
        detected_classes: List[int],
        true_classes: List[int],
        outcome: str,
    ) -> None:
        result = self._aggregator.compute_scene_result(
            scene_id=scene.scene_id,
            all_iou=all_iou,
            detected_classes=detected_classes,
            true_classes=true_classes,
            outcome=outcome,
        )
        self._current_results.append(result)

    def report_invalid(self, scene: SceneDescriptor) -> None:
        self._current_results.append(SceneResult(
            scene_id=scene.scene_id,
            valid=False,
            outcome="error",
            error_msg=scene.validity_reason,
        ))

    def is_terminated(self) -> bool:
        return self._subspace_count >= self.config["testing"]["max_subspaces"]

    def _start_next_subspace(self):
        n_samples = self.config["testing"]["samples_per_subspace"]
        recent    = self._registry.get_recent_results(n=5)

        subspace, updated_map = self._strategist.propose_next(
            level_a_map=self._level_a_map,
            recent_results=recent,
            num_executed=self._registry.count(),
        )
        self._level_a_map = updated_map
        self._memory.save(self._level_a_map)

        subspace = self._deduplicate(subspace)

        log.info(
            f"\n{'─'*55}\n"
            f"SUBSPACE #{self._subspace_count+1}: {subspace.id}\n"
            f"Hypothesis: {subspace.hypothesis}\n"
            + "\n".join(f"  {c.name}: [{c.low}, {c.high}]" for c in subspace.constraints)
            + f"\n{'─'*55}"
        )

        scenes = self._sampler.sample_scenes(subspace, n_samples)
        self._current_subspace    = subspace
        self._current_scenes      = scenes
        self._current_scene_index = 0
        self._current_results     = []
        self._subspace_count     += 1

    def _finalize_current_subspace(self):
        if not self._current_subspace:
            return
        result = self._aggregator.aggregate(self._current_subspace, self._current_results)
        self._registry.register(result)
        self._save_subspace_result(result)
        log.info(f"\n{result.summary_text}")
        self._level_a_map.frontier = self._registry.compute_frontier(
            ["min_iou", "miss_rate", "class_error_rate"]
        )
        self._memory.save(self._level_a_map)

    def _deduplicate(self, subspace: Subspace) -> Subspace:
        for attempt in range(self.MAX_PATCH_ATTEMPTS):
            too_similar, similar_id = self._registry.is_too_similar(subspace)
            if not too_similar:
                return subspace
            log.info(f"Patch {attempt+1}: {subspace.id} ~ {similar_id}")
            subspace = self._strategist.patch_subspace(subspace, similar_id)
        return subspace

    def _save_subspace_result(self, result: SubspaceResult):
        path = os.path.join(
            self.config["output"]["results_dir"],
            f"subspace_{self._subspace_count:04d}_{result.subspace.id}.json",
        )
        try:
            with open(path, "w") as f:
                json.dump(result.to_dict(), f, indent=2)
        except Exception as e:
            log.warning(f"Save error: {e}")

    def print_final_report(self):
        from collections import Counter
        all_results = self._registry.get_all_results()
        log.info("\n" + "=" * 55)
        log.info(f"FINAL REPORT | provider={self.config.get('llm',{}).get('provider','?')} "
                 f"| subspaces={self._subspace_count} | scenes={self._total_scene_count}")
        sig_counts = Counter(
            sig.value for r in all_results for sig in r.error_signatures
        )
        for sig, count in sig_counts.most_common():
            log.info(f"  {sig}: {count} subspaces")
        log.info(yaml.dump(self._level_a_map.to_dict(), allow_unicode=True))
        log.info("=" * 55)
