"""
llm_tester/registry.py
======================
ROLE: Two persistence components of the pipeline.

1. SubspaceRegistry
   ─────────────────
   Maintains the list of ALL executed subspaces along with their results.
   Provides the ANTI-REPETITION mechanism (Step 2 of the methodology).

   ANTI-REPETITION:
   Before executing a new subspace, we compare it to all previously
   executed subspaces via Subspace.similarity().
   If similarity >= threshold → the subspace is "too similar".
   We then ask the LLM to "patch" it (modify it slightly).

   This "patch rather than recreate" strategy is more efficient than
   asking for a completely new subspace, as the LLM retains the reasoning
   of the original subspace.

2. SemanticMemory
   ──────────────
   Manages the persistence of the Level A Map (compact semantic memory).
   Reads/writes the YAML file at each iteration.

   SCALABILITY:
   The Level A Map is the ONLY global state transmitted to the LLM at each
   iteration. This guarantees that the context length remains constant
   regardless of the run's duration (10 or 500 iterations).
"""

from __future__ import annotations

import json
import logging
import os
from typing import List, Optional, Tuple

import yaml

from llm_tester.models import LevelAMap, LLMStrategy, Subspace, SubspaceResult

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# SubspaceRegistry — anti-repetition registry
# ═══════════════════════════════════════════════════════════════

class SubspaceRegistry:
    """
    Persistent registry of all executed subspaces.

    MAIN ROLE: Check if a new subspace proposed by the LLM is too similar
    to an already executed subspace, in order to avoid wasting Isaac Sim
    simulations on previously explored regions.

    PERSISTENCE: Saved as JSON upon every registration.
    Allows resuming an interrupted run (--resume).
    """

    def __init__(self, registry_path: str, similarity_threshold: float = 0.75):
        """
        Args:
            registry_path        : path to the persistence JSON file
            similarity_threshold : similarity threshold [0,1] beyond which
                                   a subspace is considered "too similar"
        """
        self.registry_path = registry_path
        self.similarity_threshold = similarity_threshold
        self._results: List[SubspaceResult] = []
        self._load()

    # ─────────────────────────────────────────────────────────────
    # Public Interface
    # ─────────────────────────────────────────────────────────────

    def register(self, result: SubspaceResult) -> None:
        """Adds a completed SubspaceResult and persists the registry."""
        self._results.append(result)
        self._save()
        log.debug(
            f"Subspace {result.subspace.id} registered. "
            f"Total: {len(self._results)} subspaces."
        )

    def is_too_similar(self, candidate: Subspace) -> Tuple[bool, Optional[str]]:
        """
        Checks if `candidate` is too similar to an already executed subspace.

        ALGORITHM: Compares the candidate to ALL registered subspaces.
        As soon as a similarity >= threshold is found, returns (True, similar_id).

        Returns:
            (True, similar_id)  if too similar
            (False, None)       if sufficiently new
        """
        for result in self._results:
            sim = candidate.similarity(result.subspace)
            if sim >= self.similarity_threshold:
                log.debug(
                    f"Candidate too similar to {result.subspace.id} "
                    f"(similarity={sim:.2f} >= {self.similarity_threshold})"
                )
                return True, result.subspace.id
        return False, None

    def get_recent_results(self, n: int = 5) -> List[SubspaceResult]:
        """Returns the last n SubspaceResults for the LLM context."""
        return self._results[-n:]

    def get_all_results(self) -> List[SubspaceResult]:
        return list(self._results)

    def count(self) -> int:
        return len(self._results)

    def compute_frontier(self, metrics: List[str]) -> dict:
        """
        For each metric, identifies the subspace with the worst performance
        (= the most interesting one for testing).

        min_iou METRIC: the worst = the lowest (higher_is_worse=False)
        miss/class_error METRICS: the worst = the highest

        Returns a dict {metric_name: subspace_id} for the Level A Map.
        """
        frontier = {}
        for metric in metrics:
            # Determine whether we are looking for the min or max
            worst_id = None
            worst_val = None

            for r in self._results:
                stats = r.metric_stats.get(metric, {})
                val = stats.get("mean")
                if val is None:
                    continue

                # For min_iou: worst = lowest
                # For miss_rate, etc.: worst = highest
                if metric == "min_iou":
                    is_worse = (worst_val is None or val < worst_val)
                else:
                    is_worse = (worst_val is None or val > worst_val)

                if is_worse:
                    worst_val = val
                    worst_id = r.subspace.id

            if worst_id:
                frontier[metric] = worst_id

        return frontier

    # ─────────────────────────────────────────────────────────────
    # JSON Persistence
    # ─────────────────────────────────────────────────────────────

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.registry_path), exist_ok=True)
        data = [r.to_dict() for r in self._results]
        with open(self.registry_path, "w") as f:
            json.dump(data, f, indent=2)

    def _load(self) -> None:
        if not os.path.exists(self.registry_path):
            return
        try:
            with open(self.registry_path, "r") as f:
                data = json.load(f)
            for d in data:
                from llm_tester.models import ErrorSignature
                subspace = Subspace.from_dict(d["subspace"])
                result = SubspaceResult(subspace=subspace)
                result.sample_count = d.get("sample_count", 0)
                result.valid_count  = d.get("valid_count", 0)
                result.fail_count   = d.get("fail_count", 0)
                result.metric_stats = d.get("metric_stats", {})
                result.error_signatures = [
                    ErrorSignature(s)
                    for s in d.get("error_signatures", [])
                    if s in ErrorSignature._value2member_map_
                ]
                result.summary_text = d.get("summary_text", "")
                self._results.append(result)
            log.info(f"Registry loaded: {len(self._results)} existing subspaces.")
        except Exception as e:
            log.warning(f"Error loading registry: {e}")


# ═══════════════════════════════════════════════════════════════
# SemanticMemory — Level A Map persistence
# ═══════════════════════════════════════════════════════════════

class SemanticMemory:
    """
    Manages reading/writing the Level A Map (compact semantic memory).

    The Level A Map is the core of the system's scalability:
    instead of sending the entire history to the LLM, we maintain a
    structured summary of what has been learned. This summary is updated
    by the LLM itself at each iteration.

    LIFECYCLE:
        map = memory.load()          # Start of iteration
        # ... LLM proposes and updates ...
        memory.save(updated_map)     # End of iteration
    """

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def load(self) -> LevelAMap:
        """Loads the Level A Map from disk, or creates an initial state."""
        if not os.path.exists(self.path):
            log.info("No existing Level A Map. Creating initial state.")
            return self._initial_map()
        try:
            with open(self.path, "r") as f:
                data = yaml.safe_load(f)
            if not data:
                return self._initial_map()
            level_a = LevelAMap.from_dict(data)
            log.info(f"Level A Map loaded (iteration={level_a.iteration}).")
            return level_a
        except Exception as e:
            log.warning(f"Error loading Level A Map: {e}. Using initial state.")
            return self._initial_map()

    def save(self, level_a: LevelAMap) -> None:
        """Persists the Level A Map to disk after each LLM update."""
        try:
            with open(self.path, "w", encoding="utf-8") as f:
                yaml.dump(
                    level_a.to_dict(),
                    f,
                    default_flow_style=False,
                    allow_unicode=True,
                    sort_keys=False,
                )
            log.debug(f"Level A Map saved (iteration={level_a.iteration}).")
        except Exception as e:
            log.error(f"Error saving Level A Map: {e}")

    def _initial_map(self) -> LevelAMap:
        """
        Initial state of the Level A Map prior to any exploration.
        The initial coverage_gaps correspond to the major regions
        of the parametric space for your robotic scene.
        """
        return LevelAMap(
            iteration=0,
            frontier={},
            fault_regions=[],
            invalidity_drivers=[
                "Boxes too close (shapely collision)",
                "Boxes outside the defined boundary",
            ],
            coverage_gaps=[
                "Very low lighting (lumen < 2000) on both groups",
                "Highly asymmetrical lighting (ratio > 5)",
                "Extreme rotations (yaw close to 90°)",
                "Dense clustering of boxes (cluster_density > 0.8)",
                "Multiple box types simultaneously with varied orientations",
                "Boundary placement zones (x or y close to limits)",
            ],
            next_action=LLMStrategy.EXPLORE,
            next_action_rationale=(
                "First iteration: broad exploration to map the "
                "failure space of the detection model."
            ),
            notes=(
                "System initialized. The RGB vision model detects boxes "
                "in an Isaac Sim robotic scene. Key metrics are minimum IoU, "
                "missed detection rate, and classification errors by box type."
            ),
        )