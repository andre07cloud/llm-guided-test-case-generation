"""
llm_tester/llm_tester.py
=========================
ROLE: The main LLMTester class that REPLACES GATester.

CORRESPONDENCE WITH YOUR EXISTING CODE:
  GATester (old)                 → LLMTester (new)
  ────────────────────────────────────────────────
  ga_tester.initialize()         → llm_tester.initialize()
  ga_tester.ask_next()[0]        → Replaced by the complete pipeline
  ga_tester.verify_next(test)    → llm_tester.verify_scene(scene)
  ga_tester.tell_next(...)       → llm_tester.report_result(...)
  GATester.method.termination    → llm_tester.is_terminated()

INTERNAL ARCHITECTURE:
  LLMTester orchestrates 5 components:
    1. GeminiStrategist  → LLM (strategic brain)
    2. SubspaceSampler   → Generator of concrete scenes
    3. MetricsAggregator → Statistics computation
    4. SubspaceRegistry  → Anti-repetition + persistence
    5. SemanticMemory    → Level A Map (compact memory)

ITERATION CYCLE:
  ┌─────────────────────────────────────────────────────────────┐
  │ 1. LLM proposes a subspace + updates Level A Map            │
  │ 2. Anti-repetition check → patch if necessary               │
  │ 3. Sampler generates N concrete SceneDescriptors            │
  │ 4. For each scene: Isaac Sim injection + evaluation         │
  │ 5. Metrics aggregation → SubspaceResult                     │
  │ 6. Save registry + Level A Map                              │
  └─────────────────────────────────────────────────────────────┘

USAGE IN THE MAIN LOOP (vision_pick_place_testing_demo_llm.py):
  llm_tester = LLMTester(config_file, obj_size_dict, base_yaml_path)
  llm_tester.initialize()

  while simulation_app.is_running():
      env.step(render=True)
      ...

      # Get the next scene to test
      scene = llm_tester.get_next_scene()

      if scene is None:
          break  # All scenes from the current subspace are exhausted

      if scene.is_valid:
          # Inject into Isaac Sim
          task.modify_dynamic_objects(scene.phenotype, scene.mask)
          task.modify_lights([scene.lum1, scene.lum2])

          # Evaluate
          all_iou, detected_classes = task.get_ground_truth_detections(...)

          # Report the result
          llm_tester.report_result(scene, all_iou, detected_classes, true_classes, outcome)
      else:
          llm_tester.report_invalid(scene)

      if llm_tester.is_terminated():
          break
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Dict, List, Optional

import yaml

from llm_tester.aggregator import MetricsAggregator
from llm_tester.gemini_strategist import GeminiStrategist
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


class LLMTester:
    """
    Replaces GATester in your existing pipeline.

    KEY DIFFERENCES WITH GATester:
    ─────────────────────────────────
    GATester uses a genetic algorithm (pymoo) which:
      - Maintains a population of N individuals
      - Evolves via crossover and mutation
      - Does not understand the meaning of parameters

    LLMTester uses Gemini which:
      - Reasons in natural language about failure causes
      - Formulates testable scientific hypotheses
      - Updates its strategy based on results
      - Maintains a compact semantic memory

    COMPATIBILITY:
    The verify_scene() and report_result() methods correspond
    to verify_next() and tell_next() from GATester to facilitate
    the migration of existing code.
    """

    MAX_PATCH_ATTEMPTS = 3

    def __init__(
        self,
        config_file: str,
        object_param_dict: Dict,
        base_yaml_path: str,
        resume: bool = False,
    ):
        """
        Args:
            config_file       : path to llm_tester_config.yaml
            object_param_dict : dict of box sizes (like in GATester)
            base_yaml_path    : path to the task's Isaac Sim config
            resume            : True = resume a previous run
        """
        with open(config_file, "r") as f:
            self.config = yaml.safe_load(f)

        self.object_param_dict = object_param_dict
        self.base_yaml_path    = base_yaml_path
        self.resume            = resume

        # Components initialized in initialize()
        self._strategist  = None
        self._sampler     = None
        self._aggregator  = None
        self._registry    = None
        self._memory      = None

        # Main loop state
        self._current_subspace: Optional[Subspace] = None
        self._current_scenes: List[SceneDescriptor] = []
        self._current_scene_index: int = 0
        self._current_results: List[SceneResult] = []
        self._level_a_map: Optional[LevelAMap] = None

        self._subspace_count: int = 0
        self._total_scene_count: int = 0

        # Global stats for the final report
        self._all_results: Dict = {}

    # ─────────────────────────────────────────────────────────────
    # Initialization (corresponds to GATester.initialize())
    # ─────────────────────────────────────────────────────────────

    def initialize(self):
        """
        Initializes all components of the LLM pipeline.

        INITIALIZATION ORDER:
        1. BoxSceneGenerator (your existing generator) 
        2. SubspaceSampler (wraps BoxSceneGenerator)
        3. GeminiStrategist (the LLM)
        4. MetricsAggregator
        5. SubspaceRegistry (anti-repetition)
        6. SemanticMemory (Level A Map)
        7. Load initial state (or resume)
        """
        log.info("=" * 55)
        log.info("Initializing LLMTester (Gemini)")
        log.info("=" * 55)

        cfg = self.config

        # ── 1. BoxSceneGenerator (your existing generator) ─────
        from sycogen.generators.box_scene_generator_variable import BoxSceneGenerator
        box_generator = BoxSceneGenerator(
            object_param_dict=self.object_param_dict,
            base_yaml_path=self.base_yaml_path,
            name="box_scene_generator_llm",
        )
        log.info("BoxSceneGenerator initialized.")

        # ── 2. SubspaceSampler ────────────────────────────────────
        self._sampler = SubspaceSampler(cfg, box_generator)
        log.info("SubspaceSampler initialized.")

        # ── 3. GeminiStrategist ───────────────────────────────────
        self._strategist = GeminiStrategist(cfg)
        log.info("GeminiStrategist initialized.")

        # ── 4. MetricsAggregator ──────────────────────────────────
        self._aggregator = MetricsAggregator(cfg)
        log.info("MetricsAggregator initialized.")

        # ── 5. SubspaceRegistry ───────────────────────────────────
        out_cfg = cfg["output"]
        self._registry = SubspaceRegistry(
            registry_path=out_cfg["subspace_registry_path"],
            similarity_threshold=cfg["testing"]["similarity_threshold"],
        )
        log.info(
            f"SubspaceRegistry loaded: {self._registry.count()} existing subspaces."
        )

        # ── 6. SemanticMemory (Level A Map) ───────────────────────
        self._memory = SemanticMemory(out_cfg["level_a_map_path"])
        self._level_a_map = self._memory.load()
        log.info(
            f"Level A Map loaded: iteration={self._level_a_map.iteration}"
        )

        # ── 7. Output directories creation ─────────────────
        os.makedirs(out_cfg["results_dir"], exist_ok=True)
        log.info(f"Output directory: {out_cfg['results_dir']}")

        # ── 8. If not resuming: clear previous state ──────
        if not self.resume:
            self._level_a_map = self._memory._initial_map()
            self._memory.save(self._level_a_map)
            log.info("New run: Level A Map reset.")

        # Start the first subspace
        self._start_next_subspace()

        log.info("LLMTester ready.")

    # ─────────────────────────────────────────────────────────────
    # Main Interface (replaces ask_next / verify_next / tell_next)
    # ─────────────────────────────────────────────────────────────

    def get_next_scene(self) -> Optional[SceneDescriptor]:
        """
        Returns the next scene to test.

        LOGIC:
        - If scenes are available in the current subspace → return them
        - If all scenes of the subspace are exhausted → aggregate, move to the next
        - If the max number of subspaces is reached → return None (terminated)

        Returns:
            SceneDescriptor ready for Isaac Sim, or None if terminated.
        """
        # Check if we still have scenes in the current subspace
        if self._current_scene_index < len(self._current_scenes):
            scene = self._current_scenes[self._current_scene_index]
            self._current_scene_index += 1
            self._total_scene_count += 1
            return scene

        # All scenes from the current subspace are exhausted
        # → Aggregate results and move to the next subspace
        if self._current_subspace is not None and self._current_results:
            self._finalize_current_subspace()

        # Check termination condition
        if self.is_terminated():
            log.info("Termination condition reached.")
            return None

        # Start the next subspace
        self._start_next_subspace()

        # Return the first scene of the new subspace
        if self._current_scenes:
            scene = self._current_scenes[0]
            self._current_scene_index = 1
            self._total_scene_count += 1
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
        """
        Reports the result of an Isaac Sim execution.

        Corresponds to ga_tester.tell_next() but takes semantic
        metrics rather than an abstract GA fitness.

        Args:
            scene            : the SceneDescriptor that was executed
            all_iou          : list of IoUs returned by get_ground_truth_detections
            detected_classes : classes predicted by the model
            true_classes     : ground truth classes (from segmentation)
            outcome          : "pass" | "fail" | "error"
        """
        result = self._aggregator.compute_scene_result(
            scene_id=scene.scene_id,
            all_iou=all_iou,
            detected_classes=detected_classes,
            true_classes=true_classes,
            outcome=outcome,
        )
        self._current_results.append(result)

        log.debug(
            f"Scene {scene.scene_id}: outcome={outcome} "
            f"min_iou={result.min_iou:.3f} miss={result.miss_rate:.2f}"
        )

    def report_invalid(self, scene: SceneDescriptor) -> None:
        """
        Reports an invalid scene (collision, out-of-bounds, error).
        Corresponds to ga_tester.tell_next(test, [0], "error").
        """
        result = SceneResult(
            scene_id=scene.scene_id,
            valid=False,
            outcome="error",
            error_msg=scene.validity_reason,
        )
        self._current_results.append(result)

    def verify_scene(self, scene: SceneDescriptor) -> bool:
        """
        Checks if a scene is valid (corresponds to verify_next() in GA).
        Physical validation is already done in the sampler.

        Returns:
            True if the scene can be injected into Isaac Sim
        """
        return scene.is_valid

    def is_terminated(self) -> bool:
        """
        Termination condition of the pipeline.
        Corresponds to ga_tester.method.termination.has_terminated().

        Terminated if:
          - The maximum number of subspaces is reached
          - Or if Isaac Sim tasks signaled is_done()
        """
        max_subspaces = self.config["testing"]["max_subspaces"]
        return self._subspace_count >= max_subspaces

    # ─────────────────────────────────────────────────────────────
    # Subspace Management
    # ─────────────────────────────────────────────────────────────

    def _start_next_subspace(self):
        """
        STEPS 1 AND 2 OF THE METHODOLOGY:
        Launches the next LLM exploration cycle.

        1. Calls GeminiStrategist.propose_next() → new subspace
        2. Checks anti-repetition → patch if too similar
        3. Generates N concrete scenes via SubspaceSampler
        4. Resets the index and current results
        """
        n_samples = self.config["testing"]["samples_per_subspace"]

        # ── STEP 1: LLM proposes a subspace ────────────────────
        recent = self._registry.get_recent_results(n=5)
        subspace, updated_map = self._strategist.propose_next(
            level_a_map=self._level_a_map,
            recent_results=recent,
            num_executed=self._registry.count(),
        )
        self._level_a_map = updated_map
        self._memory.save(self._level_a_map)

        # ── STEP 2: Anti-repetition ─────────────────────────────
        subspace = self._deduplicate(subspace)

        log.info(
            f"\n{'─'*50}\n"
            f"SUBSPACE #{self._subspace_count + 1}: {subspace.id}\n"
            f"Hypothesis : {subspace.hypothesis}\n"
            f"Constraints ({len(subspace.constraints)}) :\n"
            + "\n".join(
                f"  {c.name}: [{c.low}, {c.high}]"
                for c in subspace.constraints
            )
            + f"\n{'─'*50}"
        )

        # ── STEP 3: Scene Generation ─────────────────────
        log.info(f"Generating {n_samples} scenes...")
        scenes = self._sampler.sample_scenes(subspace, n_samples)

        # Update current state
        self._current_subspace    = subspace
        self._current_scenes      = scenes
        self._current_scene_index = 0
        self._current_results     = []
        self._subspace_count     += 1

        valid_count = sum(1 for s in scenes if s.is_valid)
        log.info(f"{valid_count}/{n_samples} valid scenes ready for Isaac Sim.")

    def _finalize_current_subspace(self):
        """
        STEPS 4 AND 5 OF THE METHODOLOGY:
        Aggregates results of the finished subspace and updates memory.

        4. Aggregation → statistical SubspaceResult
        5. Registry update and save
        """
        if not self._current_subspace:
            return

        log.info(
            f"Finalizing subspace {self._current_subspace.id}: "
            f"{len(self._current_results)} results collected."
        )

        # ── STEP 4: Aggregation ──────────────────────────────────
        result = self._aggregator.aggregate(
            self._current_subspace,
            self._current_results,
        )

        # ── STEP 5: Registration and save ────────────────
        self._registry.register(result)

        # Save the detailed result as JSON
        self._save_subspace_result(result)

        # Log the summary
        log.info(f"\n{result.summary_text}")
        log.info(
            f"Subspace {self._current_subspace.id} completed: "
            f"fail_rate={result.fail_rate:.0%} "
            f"sigs={[s.value for s in result.error_signatures]}"
        )

        # Update the frontier in the Level A Map
        frontier = self._registry.compute_frontier(
            ["min_iou", "miss_rate", "class_error_rate"]
        )
        self._level_a_map.frontier = frontier
        self._memory.save(self._level_a_map)

    def _deduplicate(self, subspace: Subspace) -> Subspace:
        """
        Anti-repetition: requests a patch up to MAX_PATCH_ATTEMPTS times.
        If the subspace remains too similar after all patches,
        we use it anyway (better than blocking the pipeline).
        """
        for attempt in range(self.MAX_PATCH_ATTEMPTS):
            too_similar, similar_id = self._registry.is_too_similar(subspace)
            if not too_similar:
                if attempt > 0:
                    log.info(
                        f"Subspace {subspace.id} made unique "
                        f"after {attempt} patch(es)."
                    )
                return subspace
            log.info(
                f"Subspace {subspace.id} too similar to {similar_id} "
                f"(attempt {attempt + 1}/{self.MAX_PATCH_ATTEMPTS}). "
                f"Requesting patch from Gemini..."
            )
            subspace = self._strategist.patch_subspace(subspace, similar_id)

        log.warning(
            f"Subspace still similar after {self.MAX_PATCH_ATTEMPTS} patches. "
            f"Using it anyway."
        )
        return subspace

    def _save_subspace_result(self, result: SubspaceResult):
        """Saves the detailed result of a subspace in JSON."""
        results_dir = self.config["output"]["results_dir"]
        n = self._subspace_count
        path = os.path.join(
            results_dir,
            f"subspace_{n:04d}_{result.subspace.id}.json",
        )
        try:
            with open(path, "w") as f:
                json.dump(result.to_dict(), f, indent=2)
        except Exception as e:
            log.warning(f"Error saving result: {e}")

    # ─────────────────────────────────────────────────────────────
    # Final Report
    # ─────────────────────────────────────────────────────────────

    def print_final_report(self):
        """
        Prints a summary report at the end of the run.
        Includes the worst subspaces per metric and error signatures.
        """
        all_results = self._registry.get_all_results()
        log.info("\n" + "=" * 55)
        log.info("FINAL REPORT — LLM Subspace Testing")
        log.info("=" * 55)
        log.info(f"Subspaces tested : {self._subspace_count}")
        log.info(f"Total scenes     : {self._total_scene_count}")

        from collections import Counter
        sig_counts = Counter()
        for r in all_results:
            for sig in r.error_signatures:
                sig_counts[sig.value] += 1

        log.info("\n── Error Signatures ──")
        for sig, count in sig_counts.most_common():
            log.info(f"  {sig}: {count} subspaces affected")

        log.info("\n── Worst subspaces per metric ──")
        for metric in ["min_iou", "miss_rate", "class_error_rate"]:
            worst = None
            worst_val = None
            for r in all_results:
                stats = r.metric_stats.get(metric, {})
                val = stats.get("mean")
                if val is None:
                    continue
                if metric == "min_iou":
                    is_worse = worst_val is None or val < worst_val
                else:
                    is_worse = worst_val is None or val > worst_val
                if is_worse:
                    worst_val = val
                    worst = r
            if worst:
                log.info(
                    f"  {metric}: val={worst_val:.3f} "
                    f"in subspace {worst.subspace.id} "
                    f"({worst.subspace.hypothesis[:50]})"
                )

        log.info("\n── Final Level A Map ──")
        log.info(yaml.dump(self._level_a_map.to_dict(), allow_unicode=True))
        log.info("=" * 55)