"""
llm_tester/models.py
====================
ROLE: Defines all data structures shared between modules.
      It is the "common language" of the pipeline.

CONTENT:
  - ConstraintRange   : a semantic constraint [low, high]
  - Subspace          : a subspace = list of constraints + LLM hypothesis
  - SceneDescriptor   : concrete parameters of a scene to be tested
  - SceneResult       : raw metrics from an Isaac Sim execution
  - SubspaceResult    : statistical aggregate of N executions for a subspace
  - LevelAMap         : compact semantic memory of the LLM (YAML)
  - ErrorSignature    : enum of categorical error signatures

DESIGN:
  These classes are pure data structures (dataclasses).
  They do not perform any complex calculations — just storage + serialization.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ═══════════════════════════════════════════════════════════════
# Enumerations
# ═══════════════════════════════════════════════════════════════

class ErrorSignature(str, Enum):
    """
    Categorical error signatures transmitted to the LLM.
    The LLM reasons on these labels, not on raw numbers.
    """
    LOW_IOU      = "LOW_IOU"       # IoU < success threshold
    MISS         = "MISS"          # Undetected objects
    CLASS_ERR    = "CLASS_ERR"     # Misclassification of the box type
    NO_DETECTION = "NO_DETECTION"  # No detection at all


class LLMStrategy(str, Enum):
    """
    LLM strategic recommendation for the next iteration.
    EXPLORE = test unknown regions of the parameter space.
    EXPLOIT = dig around the failure regions already found.
    """
    EXPLORE = "explore"
    EXPLOIT = "exploit"


# ═══════════════════════════════════════════════════════════════
# Constraints and Subspaces
# ═══════════════════════════════════════════════════════════════

@dataclass
class ConstraintRange:
    """
    A single semantic constraint: the `name` parameter must be
    within the [low, high] interval.

    Example:
        ConstraintRange("light_intensity_1", 1000, 3000,
                        "Low lighting group 1")

    The overlap_ratio() method allows comparing two constraints
    for the anti-repetition mechanism.
    """
    name: str
    low: float
    high: float
    description: str = ""

    # ── Serialization ──────────────────────────────────────────
    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "low": round(self.low, 4),
            "high": round(self.high, 4),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "ConstraintRange":
        return cls(
            name=d["name"],
            low=float(d["low"]),
            high=float(d["high"]),
            description=d.get("description", ""),
        )

    # ── Similarity logic (for anti-repetition) ──────────
    def overlap_ratio(self, other: "ConstraintRange") -> float:
        """
        Computes the Jaccard overlap ratio between two intervals
        of the same name. Used to measure if two subspaces are too
        similar and avoid re-testing the same region.

        Returns 0.0 if names differ or if there is no overlap.
        Returns 1.0 if intervals are identical.
        """
        if self.name != other.name:
            return 0.0
        lo = max(self.low, other.low)
        hi = min(self.high, other.high)
        if lo >= hi:
            return 0.0
        intersection = hi - lo
        union = max(self.high, other.high) - min(self.low, other.low)
        return intersection / union if union > 0 else 1.0

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


@dataclass
class Subspace:
    """
    A subspace of the scene space, defined by 4 to 8 semantic
    constraints. It is the working unit of the LLM.

    The LLM proposes a subspace + a hypothesis explaining why
    this region should cause perception model failures.

    The `parent_id` field indicates if this subspace is a "patch" of a
    previous subspace (minimal modification mechanism).
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    constraints: List[ConstraintRange] = field(default_factory=list)
    hypothesis: str = ""          # LLM hypothesis
    parent_id: Optional[str] = None  # If patch of a previous subspace

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "constraints": [c.to_dict() for c in self.constraints],
            "hypothesis": self.hypothesis,
            "parent_id": self.parent_id,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "Subspace":
        return cls(
            id=d.get("id", str(uuid.uuid4())[:8]),
            constraints=[ConstraintRange.from_dict(c) for c in d.get("constraints", [])],
            hypothesis=d.get("hypothesis", ""),
            parent_id=d.get("parent_id"),
        )

    def similarity(self, other: "Subspace") -> float:
        """
        Similarity score [0,1] between two subspaces.
        Combines:
          - the fraction of shared constraints (coverage)
          - the average overlap of common intervals

        Used by SubspaceRegistry for anti-repetition.
        """
        names_self = {c.name: c for c in self.constraints}
        names_other = {c.name: c for c in other.constraints}
        shared = set(names_self) & set(names_other)
        all_names = set(names_self) | set(names_other)
        if not all_names:
            return 0.0
        coverage = len(shared) / len(all_names)
        if not shared:
            return 0.0
        overlap_avg = sum(
            names_self[n].overlap_ratio(names_other[n]) for n in shared
        ) / len(shared)
        # Composite score: 50% coverage + 50% average overlap
        return 0.5 * coverage + 0.5 * overlap_avg


# ═══════════════════════════════════════════════════════════════
# Concrete scenes (generated by SubspaceSampler)
# ═══════════════════════════════════════════════════════════════

@dataclass
class SceneDescriptor:
    """
    Concrete description of a scene to inject into Isaac Sim.

    Generated by SubspaceSampler from a Subspace.
    Contains exactly what SycoVisionPickPlaceTesting needs:
      - phenotype  : list of box poses [[pos, orient], ...]
      - lum1/lum2  : intensities of the two light groups
      - mask       : selection of active boxes

    This format is directly compatible with:
        task.modify_dynamic_objects(phenotype, mask)
        task.modify_lights([lum1, lum2])
        task.get_ground_truth_detections(test=phenotype, selection_mask=mask)
    """
    scene_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    subspace_id: str = ""

    # Format compatible with BoxSceneGenerator.genotype2phenotype()
    phenotype: List[Any] = field(default_factory=list)
    lum1: float = 5000.0
    lum2: float = 5000.0
    mask: List[int] = field(default_factory=list)

    # Raw parameters for the constraints registry
    raw_params: Dict[str, float] = field(default_factory=dict)

    is_valid: bool = True
    validity_reason: str = ""


# ═══════════════════════════════════════════════════════════════
# Isaac Sim execution results
# ═══════════════════════════════════════════════════════════════

@dataclass
class SceneResult:
    """
    Raw metrics from a scene execution in Isaac Sim.
    Computed by SycoVisionPickPlaceTesting.get_ground_truth_detections().

    min_iou          : minimum IoU across all active boxes
    miss_rate        : fraction of undetected boxes
    class_error_rate : fraction of misclassified boxes
    detection_count_error : |num_detections - num_gt|
    outcome          : "pass" | "fail" | "error"
    """
    scene_id: str = ""
    min_iou: float = 1.0
    miss_rate: float = 0.0
    class_error_rate: float = 0.0
    detection_count_error: float = 0.0
    outcome: str = "pass"
    valid: bool = True
    error_msg: str = ""

    def to_dict(self) -> Dict:
        return self.__dict__.copy()


# ═══════════════════════════════════════════════════════════════
# Aggregated result of a subspace
# ═══════════════════════════════════════════════════════════════

@dataclass
class SubspaceResult:
    """
    Statistical aggregation of the results of N scenes for a subspace.
    This is WHAT IS TRANSMITTED TO THE LLM — never the raw data.

    metric_stats : dict[metric_name -> {mean, std, p95, min, max}]
    error_signatures : list of active ErrorSignatures
    summary_text : natural language summary for the LLM

    SCALABILITY PRINCIPLE:
    Instead of sending 15 lines of results to the LLM, we send
    a single summarized line (short_summary). This keeps the LLM context
    stable regardless of the run duration.
    """
    subspace: Subspace = field(default_factory=Subspace)
    timestamp: float = field(default_factory=time.time)

    sample_count: int = 0
    valid_count: int = 0
    fail_count: int = 0

    metric_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    error_signatures: List[ErrorSignature] = field(default_factory=list)
    summary_text: str = ""

    @property
    def valid_rate(self) -> float:
        if self.sample_count == 0:
            return 0.0
        return self.valid_count / self.sample_count

    @property
    def fail_rate(self) -> float:
        if self.valid_count == 0:
            return 0.0
        return self.fail_count / self.valid_count

    def to_dict(self) -> Dict:
        return {
            "subspace": self.subspace.to_dict(),
            "timestamp": self.timestamp,
            "sample_count": self.sample_count,
            "valid_count": self.valid_count,
            "fail_count": self.fail_count,
            "valid_rate": round(self.valid_rate, 3),
            "fail_rate": round(self.fail_rate, 3),
            "metric_stats": self.metric_stats,
            "error_signatures": [s.value for s in self.error_signatures],
            "summary_text": self.summary_text,
        }

    def short_summary(self) -> str:
        """
        Compact one-line summary — transmitted to the LLM in the context.
        Example:
          [a3b2c1] valid=80% fail=35% sigs=[LOW_IOU,MISS]
          min_iou(mean=0.72,p95=0.45) miss_rate(mean=0.28,p95=0.60)
        """
        sigs = ", ".join(s.value for s in self.error_signatures) or "none"
        stats_parts = []
        for k, v in self.metric_stats.items():
            stats_parts.append(
                f"{k}(mean={v.get('mean', 0):.2f},p95={v.get('p95', 0):.2f})"
            )
        stats_str = " | ".join(stats_parts)
        return (
            f"[{self.subspace.id}] valid={self.valid_rate:.0%} "
            f"fail={self.fail_rate:.0%} sigs=[{sigs}] {stats_str} "
            f"| hyp: {self.subspace.hypothesis[:60]}"
        )


# ═══════════════════════════════════════════════════════════════
# Level A Map — compact semantic memory
# ═══════════════════════════════════════════════════════════════

@dataclass
class LevelAMap:
    """
    The compact semantic memory of the system.

    CENTRAL ROLE:
    Instead of transmitting the entire history at each LLM call
    (which would blow up the context window), we maintain a
    STRUCTURED SUMMARY of what has been learned.

    The LLM:
      1. Receives this compact summary + the last N results
      2. Updates this summary with its new observations
      3. Proposes the next subspace

    Fields:
      iteration      : iteration counter
      frontier       : best subspace_id per metric
      fault_regions  : hypotheses on failure regions
      invalidity_drivers : physical scene invalidity causes
      coverage_gaps  : untested regions
      next_action    : EXPLORE or EXPLOIT
      notes          : free observations from the LLM
    """
    iteration: int = 0
    frontier: Dict[str, str] = field(default_factory=dict)
    fault_regions: List[Dict[str, str]] = field(default_factory=list)
    invalidity_drivers: List[str] = field(default_factory=list)
    coverage_gaps: List[str] = field(default_factory=list)
    next_action: LLMStrategy = LLMStrategy.EXPLORE
    next_action_rationale: str = ""
    notes: str = ""

    def to_dict(self) -> Dict:
        return {
            "iteration": self.iteration,
            "frontier": self.frontier,
            "fault_regions": self.fault_regions,
            "invalidity_drivers": self.invalidity_drivers,
            "coverage_gaps": self.coverage_gaps,
            "next_action": self.next_action.value,
            "next_action_rationale": self.next_action_rationale,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "LevelAMap":
        return cls(
            iteration=d.get("iteration", 0),
            frontier=d.get("frontier", {}),
            fault_regions=d.get("fault_regions", []),
            invalidity_drivers=d.get("invalidity_drivers", []),
            coverage_gaps=d.get("coverage_gaps", []),
            next_action=LLMStrategy(d.get("next_action", "explore")),
            next_action_rationale=d.get("next_action_rationale", ""),
            notes=d.get("notes", ""),
        )