"""
llm_tester/sampler.py
=====================
ROLE: Generates concrete scenes (SceneDescriptor) from a Subspace.

FUNDAMENTAL PRINCIPLE:
  The LLM NEVER touches numerical values.
  It proposes semantic constraints (e.g.: light_intensity_1 ∈ [1000, 3000]).
  This module performs the translation: constraints → concrete scene parameters.

ADAPTATION TO YOUR EXISTING CODE:
  The SubspaceSampler wraps your existing BoxSceneGenerator.
  It uses its methods:
    - generate_random_test()   → to sample box positions
    - genotype2phenotype()     → to convert to Isaac Sim format
    - is_valid()               → to verify physical validity (collisions)

  The sampler OVERRIDES the brightness and rotation parameters with
  values drawn from the subspace proposed by the LLM.

PARAMETERS CONTROLLED BY THE LLM (via subspace constraints):
  - light_intensity_1/2  → luminous intensity of the two groups
  - light_ratio          → lighting asymmetry
  - box_rotation         → rotation angle range
  - box_x/y_position     → placement region within the zone
  - num_boxes_active     → number of boxes to activate
  - box_cluster_density  → clustering density
  - rotation_diversity   → angular diversity between boxes

INVARIANT PARAMETERS (managed by BoxSceneGenerator):
  - Box sizes (fixed per type)
  - Collision verification (shapely)
  - Genotype → phenotype conversion (Isaac Sim format)
"""

from __future__ import annotations

import logging
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from llm_tester.models import ConstraintRange, SceneDescriptor, Subspace

log = logging.getLogger(__name__)


def _get(cm: Dict[str, ConstraintRange], name: str) -> Optional[ConstraintRange]:
    """Shortcut: returns the `name` constraint or None if absent."""
    return cm.get(name)


def _sample_range(c: Optional[ConstraintRange], lo_default: float, hi_default: float) -> float:
    """
    Uniformly samples from the intersection of the constraint
    and the global bounds. If the constraint is None, uses the bounds.
    """
    lo = lo_default if c is None else max(lo_default, c.low)
    hi = hi_default if c is None else min(hi_default, c.high)
    if lo > hi:
        lo, hi = lo_default, hi_default  # Fallback if infeasible
    return random.uniform(lo, hi)


class SubspaceSampler:
    """
    Generates concrete SceneDescriptors from an LLM Subspace.

    MAIN INTERFACE:
        scenes = sampler.sample_scenes(subspace, n=15)

    Each returned scene is directly injected into Isaac Sim via:
        task.modify_dynamic_objects(scene.phenotype, scene.mask)
        task.modify_lights([scene.lum1, scene.lum2])
        task.get_ground_truth_detections(
            test=scene.phenotype,
            selection_mask=scene.mask
        )
    """

    def __init__(self, config: Dict, box_generator):
        """
        Args:
            config       : loaded YAML configuration
            box_generator: BoxSceneGenerator instance (your existing generator)
        """
        self.config = config
        self.generator = box_generator
        self.scene_cfg = config["scene"]
        self.validity_retries = config["testing"].get("max_patch_attempts", 3)

        # Global scene space bounds (from config)
        self.lum1_range = self.scene_cfg["lumen_range_1"]
        self.lum2_range = self.scene_cfg["lumen_range_2"]
        self.rot_range  = self.scene_cfg["rotation_range"]
        self.x_range    = self.scene_cfg.get("x_range", [-0.6, 0.6])
        self.y_range    = self.scene_cfg.get("y_range", [-0.4, 0.4])

    # ─────────────────────────────────────────────────────────────
    # Interface publique
    # ─────────────────────────────────────────────────────────────

    def sample_scenes(self, subspace: Subspace, n: int) -> List[SceneDescriptor]:
        """
        Generates up to n valid SceneDescriptors from the subspace.

        STEPS PER SCENE:
          1. Extract subspace constraints into a dict
          2. Sample lum1, lum2 within the constrained ranges
          3. Ask BoxSceneGenerator to place the boxes
          4. Override rotation according to the `box_rotation` constraint
          5. Validate (collisions, out-of-zone) via generator.is_valid()
          6. Return the SceneDescriptor ready for Isaac Sim
        """
        # Fast constraint index by name
        cm: Dict[str, ConstraintRange] = {c.name: c for c in subspace.constraints}

        scenes: List[SceneDescriptor] = []
        for i in range(n):
            scene = self._sample_one(subspace.id, cm, i)
            scenes.append(scene)

        valid_count = sum(1 for s in scenes if s.is_valid)
        log.info(
            f"Subspace {subspace.id}: {valid_count}/{n} valid scenes generated."
        )
        return scenes

    # ─────────────────────────────────────────────────────────────
    # Single scene generation
    # ─────────────────────────────────────────────────────────────

    def _sample_one(
        self,
        subspace_id: str,
        cm: Dict[str, ConstraintRange],
        index: int,
    ) -> SceneDescriptor:
        """
        Generates a concrete scene respecting the subspace constraints.

        PROCESS:
        1. Lights: sampled within the constrained intervals
        2. Boxes: BoxSceneGenerator places the boxes in the zone,
                  then rotations are adjusted according to the LLM constraint
        3. Validation: collision + out-of-zone via generator.is_valid()

        If invalid after N attempts → is_valid=False (scene counted
        but excluded from evaluation).
        """
        scene = SceneDescriptor(subspace_id=subspace_id)

        # ── Step 1: Lights ──────────────────────────────────────
        lum1_c = _get(cm, "light_intensity_1")
        lum2_c = _get(cm, "light_intensity_2")
        lum1 = _sample_range(lum1_c, self.lum1_range[0], self.lum1_range[1])
        lum2 = _sample_range(lum2_c, self.lum2_range[0], self.lum2_range[1])

        # Light_1/light_2 ratio constraint
        ratio_c = _get(cm, "light_ratio")
        if ratio_c is not None:
            # Adjust lum2 to respect the ratio
            target_ratio = _sample_range(ratio_c, 0.1, 10.0)
            lum2 = min(max(lum1 / target_ratio, self.lum2_range[0]), self.lum2_range[1])

        scene.lum1 = round(lum1, 0)
        scene.lum2 = round(lum2, 0)

        # ── Step 2: Boxes via BoxSceneGenerator ─────────────────
        # We delegate position generation to your generator
        # which handles mask selection and collision logic
        for attempt in range(self.validity_retries + 1):
            try:
                # generate_random_test() returns a genotype:
                # [ [[x, y, z], orient], lum1, lum2, mask, ... ]
                raw_genotype = self.generator.generate_random_test()

                # Extract generated positions/orientations
                # genotype = [included_positions, [lum1, lum2]]
                # included_positions = [[x, y, orientation, box_type], ...]
                included_positions = raw_genotype[0]

                # ── Step 3: Override rotations ──────────────────
                # The LLM can constrain the rotation and position range
                pos_x_c = _get(cm, "box_x_position")
                pos_y_c = _get(cm, "box_y_position")
                rot_c = _get(cm, "box_rotation")
                diversity_c = _get(cm, "rotation_diversity")

                        # modified_positions = self._apply_rotation_constraints(
                        #     included_positions, rot_c, diversity_c
                        # )
                modified_positions = self._apply_spatial_constraints(
                    included_positions, pos_x_c, pos_y_c, rot_c, diversity_c
                )

                # ── Step 4: Reconstruct the genotype ─────────────
                # Format attendu par BoxSceneGenerator.genotype2phenotype:
                # [ included_positions, lum1 ]
                modified_genotype = [modified_positions, scene.lum1]

                # ── Step 5: Genotype → phenotype conversion ───────
                # phenotype_config = config dict
                phenotype_config = self.generator.genotype2phenotype(modified_genotype)

                # Construire le phenotype attendu : [box_positions, lum1, lum2, mask, to_validate]
                # phenotype = [
                #     [[box['position'], box['orientation']] for box in phenotype_config["test_objects"]],
                #     scene.lum1,
                #     scene.lum2,
                #     self.generator.selection_mask,
                #     phenotype_config
                # ]
                box_coords = [[box['position'][0], box['position'][1], box['orientation'][2]] for box in phenotype_config["test_objects"]]
                
                # ── Step 6: Physical validation ───────────────────
                #valid, reason = self.generator.is_valid(phenotype)
                is_ok = self.generator.is_valid(box_coords)
                if is_ok:
                    # Fill the SceneDescriptor
                #     scene.phenotype  = phenotype[0]   # Liste de poses [[pos, orient], ...]
                #     scene.lum1       = phenotype[1]
                #     scene.lum2       = phenotype[2]
                #     scene.mask       = phenotype[3]   # Selection mask
                #     scene.is_valid   = True
                #     scene.raw_params = self._extract_raw_params(
                #         phenotype, scene.lum1, scene.lum2
                #     )
                #     break
                # else:
                #     if attempt == self.validity_retries:
                #         scene.is_valid = False
                #         scene.validity_reason = reason
                #         log.debug(f"Scene {scene.scene_id} invalid after {attempt+1} attempts: {reason}")
                    scene.phenotype  = [[box['position'], box['orientation']] for box in phenotype_config["test_objects"]]
                    scene.lum1       = round(lum1, 0)
                    scene.lum2       = round(lum2, 0)
                    scene.mask       = self.generator.selection_mask
                    scene.is_valid   = True
                    scene.raw_params = self._extract_raw_params(
                        [scene.phenotype, scene.lum1, scene.lum2],
                        scene.lum1,
                        scene.lum2
                    )
                    break
                
            except Exception as e:
                log.warning(f"Scene generation error attempt {attempt}: {e}")
                if attempt == self.validity_retries:
                    scene.is_valid = False
                    scene.validity_reason = str(e)
                    log.debug(f"Scene {scene.scene_id} invalid after {attempt+1} attempts")
        return scene

    # ─────────────────────────────────────────────────────────────
    # Ajustement des rotations selon contraintes LLM
    # ─────────────────────────────────────────────────────────────

    def _apply_spatial_constraints(
        self,
        positions: List,
        pos_x_c: Optional[ConstraintRange],
        pos_y_c: Optional[ConstraintRange],
        rot_c: Optional[ConstraintRange],
        diversity_c: Optional[ConstraintRange],
    ) -> List:
        """
        Modifies the X, Y and Rotation (Z axis) of boxes to comply with the LLM.
        """
        modified = []
        base_angle = None

        for box in positions:
            pos, orient = box
            x, y, z = pos
            roll, pitch, old_rot = orient  # Maintains roll and pitch intact (usually 90, 0)

            # 1. Position Constraints (X, Y)
            if pos_x_c is not None:
                x = _sample_range(pos_x_c, self.x_range[0], self.x_range[1])
            if pos_y_c is not None:
                y = _sample_range(pos_y_c, self.y_range[0], self.y_range[1])

            # 2. Rotation Constraints (exclusively on the Z axis)
            new_rot = _sample_range(rot_c, self.rot_range[0], self.rot_range[1])

            if diversity_c is not None:
                diversity = _sample_range(diversity_c, 0.0, 1.0)
                if base_angle is None:
                    base_angle = new_rot
                else:
                    spread = diversity * 90.0
                    new_rot = base_angle + random.uniform(-spread, spread)
                    new_rot = new_rot % 180.0

            # Recombine with the original Isaac Sim roll and pitch
            new_orient = [roll, pitch, new_rot]
            modified.append([[x, y, z], new_orient])

        return modified

    def _apply_rotation_constraints(
        self,
        positions: List,
        rot_c: Optional[ConstraintRange],
        diversity_c: Optional[ConstraintRange],
    ) -> List:
        """
        Modifies box rotations to comply with:
          - rot_c: angle range [low, high] in degrees
          - diversity_c: angular diversity between boxes [0,1]

        FORMAT positions: [[ [x, y, z], [90, 0, orientation] ], ...]
        """
        if rot_c is None and diversity_c is None:
            return positions  # No constraint → keep as is

        modified = []
        base_angle = None

        for box in positions:
            pos, orient = box
            x, y, z = pos
            roll, pitch, old_rot = orient

            # Angle within the constrained range
            new_rot = _sample_range(rot_c, self.rot_range[0], self.rot_range[1])

            # If diversity constraint: vary around a base angle
            if diversity_c is not None:
                diversity = _sample_range(diversity_c, 0.0, 1.0)
                if base_angle is None:
                    base_angle = new_rot
                else:
                    # diversity=0 → same angle, diversity=1 → ±90° variation
                    spread = diversity * 90.0
                    new_rot = base_angle + random.uniform(-spread, spread)
                    # Wrap back to [0, 180]
                    new_rot = new_rot % 180.0

            new_orient = [roll, pitch, new_rot]
            modified.append([pos, new_orient])

        return modified

    # ─────────────────────────────────────────────────────────────
    # Raw parameter metrics extraction
    # ─────────────────────────────────────────────────────────────

    def _extract_raw_params(
        self, phenotype: List, lum1: float, lum2: float
    ) -> Dict[str, float]:
        """
        Extracts descriptive metrics from the generated scene.
        These metrics are stored in the registry for analysis.

        Are NOT transmitted to the LLM (too numerous),
        but available for post-processing and plots.
        """
        params: Dict[str, float] = {
            "lum1": lum1,
            "lum2": lum2,
            "light_ratio": lum1 / max(lum2, 1.0),
        }

        # Box positions and rotations (phenotype[0])
        box_poses = phenotype[0]  # [[pos_xyz, orient_xyz], ...]
        if box_poses:
            xs = [p[0][0] for p in box_poses]
            ys = [p[0][1] for p in box_poses]
            rots = [p[1][2] for p in box_poses]  # orient[2] = rotation Z
            params["num_boxes"] = len(box_poses)
            params["mean_x"] = float(np.mean(xs))
            params["mean_y"] = float(np.mean(ys))
            params["mean_rotation"] = float(np.mean(rots))
            params["rotation_std"] = float(np.std(rots))

            # Cluster density: inverse of the mean inter-box distance
            if len(box_poses) > 1:
                dists = []
                for i in range(len(xs)):
                    for j in range(i + 1, len(xs)):
                        d = np.sqrt((xs[i] - xs[j])**2 + (ys[i] - ys[j])**2)
                        dists.append(d)
                params["mean_inter_box_dist"] = float(np.mean(dists))

        return params
