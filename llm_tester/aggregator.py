"""
llm_tester/aggregator.py
========================
ROLE: Aggregates raw results from N Isaac Sim executions into a 
      compact statistical SubspaceResult, transmissible to the LLM.

PRINCIPLE (Step 4 of the methodology):
  The LLM NEVER receives scene-by-scene results.
  We compute subspace-level statistics:
    - mean, std, min, max, p95 of each metric
    - categorical error signatures (LOW_IOU, MISS, etc.)
    - short textual summary (short_summary)

ADAPTATION TO YOUR EVALUATOR:
  Your evaluator returns two key pieces of information:
    all_iou : list[float]  — IoU per active box
    detected_classes : list[int]  — predicted classes

  From these data, we compute:
    min_iou          = min(all_iou)
    miss_rate        = fraction of boxes with IoU = 0
    class_error_rate = fraction of incorrect classes
    detection_count_error = |len(detections) - len(ground_truth)|

ERROR SIGNATURES:
  They are defined in the config (error_signatures).
  When a signature is active, it is added to the list
  transmitted to the LLM, which can interpret it directly.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np

from llm_tester.models import (
    ErrorSignature,
    SceneResult,
    Subspace,
    SubspaceResult,
)

log = logging.getLogger(__name__)


class MetricsAggregator:
    """
    Transforms a list of SceneResults into a SubspaceResult.

    INTERFACE:
        result = aggregator.aggregate(subspace, scene_results)
    """

    # Metrics computed for each scene
    METRIC_FIELDS = ["min_iou", "miss_rate", "class_error_rate", "detection_count_error"]

    def __init__(self, config: Dict):
        self.config = config
        self.metrics_cfg = config["metrics"]
        self.sig_cfg = self.metrics_cfg["error_signatures"]

    # ─────────────────────────────────────────────────────────────
    # Public Interface
    # ─────────────────────────────────────────────────────────────

    def compute_scene_result(
        self,
        scene_id: str,
        all_iou: List[float],
        detected_classes: List[int],
        true_classes: List[int],
        outcome: str,
    ) -> SceneResult:
        """
        STEP 4a: Converts raw Isaac Sim outputs into a SceneResult.

        Called after each scene execution in the main loop.

        Args:
            scene_id         : scene identifier
            all_iou          : list of IoUs (one per matched GT box)
            detected_classes : classes predicted by the model
            true_classes     : ground truth classes (from segmentation)
            outcome          : "pass" | "fail" | "error"

        Returns:
            SceneResult with all computed metrics
        """
        result = SceneResult(scene_id=scene_id, outcome=outcome)

        if not all_iou:
            # No detection at all
            result.min_iou = 0.0
            result.miss_rate = 1.0
            result.class_error_rate = 0.0
            result.detection_count_error = float(len(true_classes))
            result.valid = True
            return result

        # ── Minimum IoU ──────────────────────────────────────────
        result.min_iou = float(min(all_iou))

        # ── Miss rate ─────────────────────────────────────────
        # A box is "missed" if its IoU = 0.0 (no match)
        misses = sum(1 for iou in all_iou if iou == 0.0)
        gt_count = len(all_iou)
        result.miss_rate = misses / gt_count if gt_count > 0 else 0.0

        # ── Classification error ─────────────────────────────
        # Compares detected classes to GT classes
        class_errors = 0
        min_len = min(len(detected_classes), len(true_classes))
        if min_len > 0:
            for i in range(min_len):
                if detected_classes[i] != true_classes[i]:
                    class_errors += 1
            result.class_error_rate = class_errors / min_len
        else:
            result.class_error_rate = 0.0

        # ── Count error ───────────────────────────────────
        result.detection_count_error = abs(
            len(detected_classes) - len(true_classes)
        )

        result.valid = True
        return result

    def aggregate(
        self,
        subspace: Subspace,
        scene_results: List[SceneResult],
    ) -> SubspaceResult:
        """
        STEP 4b: Aggregates N SceneResults into a compact SubspaceResult.

        Computes statistics per metric, identifies active error signatures,
        and generates the textual summary for the LLM.

        Args:
            subspace       : the tested subspace
            scene_results  : list of raw results for each scene

        Returns:
            SubspaceResult ready to be transmitted to the LLM and stored
            in the registry
        """
        result = SubspaceResult(subspace=subspace)
        result.sample_count = len(scene_results)

        # Separate valid and invalid scenes
        valid_results = [r for r in scene_results if r.valid]
        result.valid_count = len(valid_results)
        result.fail_count  = sum(1 for r in valid_results if r.outcome == "fail")

        if not valid_results:
            result.summary_text = (
                f"Subspace {subspace.id}: no valid scene executed "
                f"({result.sample_count} invalid). "
                f"Hypothesis: {subspace.hypothesis}"
            )
            log.warning(f"Subspace {subspace.id}: 0 valid scenes.")
            return result

        # ── Metric statistics computation ─────────────────
        for field_name in self.METRIC_FIELDS:
            values = [getattr(r, field_name) for r in valid_results]
            arr = np.array(values, dtype=float)
            result.metric_stats[field_name] = {
                "mean":   float(np.mean(arr)),
                "std":    float(np.std(arr)),
                "min":    float(np.min(arr)),
                "max":    float(np.max(arr)),
                "p95":    float(np.percentile(arr, 95)),
                "p5":     float(np.percentile(arr, 5)),
                "median": float(np.median(arr)),
            }

        # ── Error signatures detection ────────────────────
        sigs = []
        for sig_name, sig_def in self.sig_cfg.items():
            metric    = sig_def["metric"]
            threshold = sig_def["threshold"]
            direction = sig_def.get("direction", "above")
            stats = result.metric_stats.get(metric, {})
            if not stats:
                continue
            value = stats.get("mean", 0.0)
            triggered = (
                (direction == "above" and value > threshold)
                or (direction == "below" and value < threshold)
            )
            if triggered:
                try:
                    sigs.append(ErrorSignature(sig_name))
                except ValueError:
                    pass

        result.error_signatures = sigs

        # ── Textual summary construction ───────────────────────
        result.summary_text = self._build_summary(result)

        log.info(
            f"Subspace {subspace.id}: valid={result.valid_rate:.0%} "
            f"fail={result.fail_rate:.0%} sigs={[s.value for s in sigs]}"
        )
        return result

    # ─────────────────────────────────────────────────────────────
    # Detailed Textual Summary
    # ─────────────────────────────────────────────────────────────

    def _build_summary(self, result: SubspaceResult) -> str:
        """
        Generates a summary readable by a human AND the LLM.
        Includes:
          - The LLM's hypothesis for this subspace
          - Statistics per metric
          - Subspace constraints
          - Active error signatures
        """
        lines = [
            f"── Subspace {result.subspace.id} ──",
            f"   Hypothesis: {result.subspace.hypothesis}",
            f"   Validity  : {result.valid_count}/{result.sample_count} "
            f"({result.valid_rate:.0%}) valid | "
            f"{result.fail_count} failures ({result.fail_rate:.0%})",
        ]

        for metric, stats in result.metric_stats.items():
            lines.append(
                f"   {metric:30s}: mean={stats['mean']:.3f} "
                f"p95={stats['p95']:.3f} std={stats['std']:.3f}"
            )

        sigs = [s.value for s in result.error_signatures]
        lines.append(f"   Error signatures: {sigs if sigs else 'none'}")

        constraints_str = " | ".join(
            f"{c.name}=[{c.low:.1f},{c.high:.1f}]"
            for c in result.subspace.constraints
        )
        lines.append(f"   Constraints: {constraints_str}")

        if result.subspace.parent_id:
            lines.append(f"   (Patch of: {result.subspace.parent_id})")

        return "\n".join(lines)