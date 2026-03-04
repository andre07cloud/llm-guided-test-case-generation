"""
llm_tester/gemini_strategist.py
================================
ROLE: The pipeline "brain" — uses the Gemini (Google) API to:

  1. Propose the next subspace to test (Step 1)
  2. Update the Level A Map after each iteration (Step 5)
  3. Patch a too-similar subspace (Step 2)

FUNDAMENTAL PRINCIPLE:
  The LLM DOES NOT PERFORM NUMERICAL CALCULATIONS.
  It reasons in natural language about SEMANTIC CONSTRAINTS.
  All numerical calculation is in sampler.py and aggregator.py.

GEMINI INTERFACE:
  Uses google-generativeai (pip install google-generativeai).
  API key via GEMINI_API_KEY environment variable.
  Default model: gemini-2.0-flash (fast, free with Gemini Pro).

LLM ↔ PIPELINE EXCHANGE FORMAT:
  Input  : structured YAML context (Level A Map + recent summaries)
  Output : structured YAML (updated_level_a_map + next_subspace)

  We use YAML because:
    - Easily parseable in Python
    - The LLM generates it reliably
    - Human-readable for debugging

ERROR HANDLING:
  If the LLM returns invalid YAML → automatic fallback to
  a valid random subspace (pipeline never crashes).

PROMPTS:
  Prompts are built with specific business context:
  object detection in an Isaac Sim robotic scene.
  They include the available constraint vocabulary.
"""

from __future__ import annotations

import logging
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple

import yaml

from llm_tester.models import (
    ConstraintRange,
    LevelAMap,
    LLMStrategy,
    Subspace,
    SubspaceResult,
)

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# Prompt templates
# ═══════════════════════════════════════════════════════════════

SYSTEM_CONTEXT = """You are an expert in automated testing of computer vision systems for robotics.

SYSTEM CONTEXT:
You are helping test a cardboard box detection model in a 3D simulated scene with NVIDIA Isaac Sim.
The camera is fixed at height. The VisionModelRGB model detects and classifies different types of boxes.
The boxes are placed on a flat surface under the camera.

YOUR ROLE:
You are a SCIENTIFIC STRATEGIST. You propose regions of the parameter space to explore
to find configurations where the vision model fails (low IoU, missed detections,
misclassifications).

ABSOLUTE RULES:
1. You NEVER perform complex numerical calculations
2. You propose interpretable SEMANTIC CONSTRAINTS (intervals [low, high])
3. You reason about the PHYSICAL CAUSES of visual failures
4. You formulate CLEAR and TESTABLE HYPOTHESES
5. Your responses are ONLY valid YAML, with no text before or after
"""

PROPOSE_PROMPT = """
=== CURRENT SYSTEM STATE ===

Current iteration: {iteration}
Executed subspaces: {num_executed}

--- Level A Map (Semantic Memory) ---
{level_a_map_yaml}

--- Results of the last {n_recent} subspaces ---
{recent_summaries}

=== AVAILABLE CONSTRAINT VOCABULARY ===
{constraint_vocab}

=== YOUR TASK ===

Based on the above results, propose the NEXT subspace to test.

Think about the possible physical causes of visual failures:
- Asymmetric lighting creates shadows that disrupt detection
- Extreme rotations change the apparent shape of the boxes
- Clustered boxes create mutual occlusion
- Positions at zone boundaries may be partially outside the field of view

Reply ONLY with this YAML block (no text before/after, no ```yaml``` tags):

updated_level_a_map:
  iteration: {next_iteration}
  frontier:
    min_iou: "<subspace_id_or_null>"
    miss_rate: "<subspace_id_or_null>"
    class_error_rate: "<subspace_id_or_null>"
  fault_regions:
    - region: "<readable_name>"
      hypothesis: "<why_this_region_causes_failures>"
      evidence: "<confirming_subspace_ids>"
  invalidity_drivers:
    - "<physical_invalidity_cause>"
  coverage_gaps:
    - "<region_not_yet_tested>"
  next_action: "explore"
  next_action_rationale: "<why_explore_or_exploit>"
  notes: "<free_observations>"

next_subspace:
  hypothesis: "<short_and_clear_hypothesis>"
  parent_id: null
  constraints:
    - name: "<constraint_name>"
      low: <numeric_value>
      high: <numeric_value>
"""

PATCH_PROMPT = """
The proposed subspace is TOO SIMILAR to the already executed subspace: {similar_id}

Subspace to modify:
{candidate_yaml}

Modify 2 to 3 constraints to make it sufficiently different.
Keep the same general intent but shift the value ranges.

Reply ONLY with this YAML (no text, no ```):

patched_subspace:
  hypothesis: "<updated_hypothesis>"
  parent_id: "{candidate_id}"
  constraints:
    - name: "<name>"
      low: <value>
      high: <value>
"""


# ═══════════════════════════════════════════════════════════════
# Gemini client
# ═══════════════════════════════════════════════════════════════

class GeminiClient:
    """
    Wrapper around the Google Gemini API.

    AUTHENTICATION:
        export GEMINI_API_KEY="your_api_key"

    AVAILABLE MODELS:
        gemini-2.0-flash    : fast, included in Gemini Pro
        gemini-1.5-pro      : more powerful, better reasoning
        gemini-1.5-flash    : speed/quality balance

    ERROR HANDLING:
        Automatic retry up to 3 times on API error.
        Exponential delay between attempts.
    """

    def __init__(self, config: Dict):
        self.model_name   = config["llm"]["model"]
        self.max_tokens   = config["llm"]["max_output_tokens"]
        self.temperature  = config["llm"]["temperature"]
        self._client      = None
        self._model       = None
        self._initialize()

    def _initialize(self):
        """Initializes the Gemini client with the API key."""
        try:
            import google.generativeai as genai

            api_key = os.environ.get("GEMINI_API_KEY", "")
            if not api_key:
                raise ValueError(
                    "GEMINI_API_KEY not defined. "
                    "Run: export GEMINI_API_KEY='your_key'"
                )

            genai.configure(api_key=api_key)

            # Generation configuration
            generation_config = genai.types.GenerationConfig(
                max_output_tokens=self.max_tokens,
                temperature=self.temperature,
            )

            self._model = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config=generation_config,
                system_instruction=SYSTEM_CONTEXT,
            )
            log.info(f"Gemini client initialized (model: {self.model_name})")

        except ImportError:
            raise ImportError(
                "google-generativeai not installed. "
                "Run: pip install google-generativeai"
            )

    def complete(self, prompt: str, max_retries: int = 3) -> str:
        """
        Sends a prompt to Gemini and returns the text response.

        RETRY:
        On API error (rate limit, timeout), retries up to
        max_retries times with exponential delay.
        """
        for attempt in range(max_retries):
            try:
                response = self._model.generate_content(prompt)
                return response.text
            except Exception as e:
                wait = 2 ** attempt
                log.warning(
                    f"Gemini error (attempt {attempt+1}/{max_retries}): {e}. "
                    f"Waiting {wait}s..."
                )
                if attempt < max_retries - 1:
                    time.sleep(wait)
                else:
                    raise


# ═══════════════════════════════════════════════════════════════
# YAML extraction and parsing
# ═══════════════════════════════════════════════════════════════

def _extract_yaml(text: str) -> Optional[Dict]:
    """
    Extracts and parses the first YAML block from an LLM response.

    Handles the following cases:
      - YAML between ``` yaml ``` (fences)
      - Raw YAML without delimiters
      - Spurious text before/after the YAML

    Returns None if parsing fails (the pipeline will continue
    with a fallback subspace).
    """
    # Attempt 1: fenced block
    match = re.search(
        r"```(?:ya?ml)?\s*(.*?)```",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    yaml_str = match.group(1).strip() if match else text.strip()

    try:
        result = yaml.safe_load(yaml_str)
        if isinstance(result, dict):
            return result
        return None
    except yaml.YAMLError as e:
        # Attempt 2: cut at the first non-YAML line
        lines = yaml_str.split("\n")
        clean_lines = []
        for line in lines:
            # Stop if spurious text is encountered after the YAML
            if line and not line[0].isspace() and ":" not in line and not line.startswith("-") and not line.startswith("#"):
                if clean_lines:
                    break
            clean_lines.append(line)
        try:
            result = yaml.safe_load("\n".join(clean_lines))
            if isinstance(result, dict):
                return result
        except Exception:
            pass
        log.warning(f"YAML parsing failed: {e}\nText: {text[:300]}")
        return None


# ═══════════════════════════════════════════════════════════════
# Main strategist
# ═══════════════════════════════════════════════════════════════

class GeminiStrategist:
    """
    Orchestrates Gemini calls for:
      1. Proposing the next subspace + updating the Level A Map
      2. Patching a too-similar subspace

    MAIN INTERFACE:
        subspace, updated_map = strategist.propose_next(
            level_a_map, recent_results, num_executed
        )
        patched = strategist.patch_subspace(candidate, similar_id)

    FALLBACK HANDLING:
        If Gemini fails or returns invalid YAML, we use
        a valid random subspace to never block the pipeline.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.constraint_cfg = config["constraints"]["available"]
        self.client = GeminiClient(config)
        log.info("GeminiStrategist initialized.")

    # ─────────────────────────────────────────────────────────────
    # Main interface: propose the next subspace
    # ─────────────────────────────────────────────────────────────

    def propose_next(
        self,
        level_a_map: LevelAMap,
        recent_results: List[SubspaceResult],
        num_executed: int,
    ) -> Tuple[Subspace, LevelAMap]:
        """
        METHODOLOGY STEP 1:
        Calls Gemini with the current context and returns
        (next_subspace, updated_level_a_map).

        Args:
            level_a_map    : current semantic memory
            recent_results : latest SubspaceResults (max 5)
            num_executed   : total number of executed subspaces

        Returns:
            (Subspace, LevelAMap): the next subspace + updated memory
        """
        prompt = self._build_propose_prompt(
            level_a_map, recent_results, num_executed
        )

        log.info(
            f"Gemini call for iteration {level_a_map.iteration} "
            f"({num_executed} executed subspaces)..."
        )
        t0 = time.time()

        try:
            raw_response = self.client.complete(prompt)
            elapsed = time.time() - t0
            log.info(f"Gemini responded in {elapsed:.1f}s")
            log.debug(f"Raw Gemini response:\n{raw_response[:500]}")

            parsed = _extract_yaml(raw_response)
            if parsed is None:
                log.warning("Invalid YAML received from Gemini. Random fallback subspace.")
                return self._fallback_subspace(), level_a_map

            # Level A Map update
            new_map = self._parse_level_a_map(
                parsed.get("updated_level_a_map", {}), level_a_map
            )

            # Subspace parsing
            subspace = self._parse_subspace(parsed.get("next_subspace", {}))
            if subspace is None:
                log.warning("Subspace not parseable. Fallback.")
                return self._fallback_subspace(), new_map

            log.info(
                f"Subspace {subspace.id} proposed: {subspace.hypothesis[:80]}"
            )
            return subspace, new_map

        except Exception as e:
            log.error(f"Error during Gemini call: {e}")
            return self._fallback_subspace(), level_a_map

    # ─────────────────────────────────────────────────────────────
    # Patch a too-similar subspace (Step 2)
    # ─────────────────────────────────────────────────────────────

    def patch_subspace(
        self,
        candidate: Subspace,
        similar_id: str,
    ) -> Subspace:
        """
        METHODOLOGY STEP 2:
        Asks the LLM to slightly modify the candidate subspace
        to make it sufficiently different from subspace `similar_id`.

        "PATCH RATHER THAN RECREATE" STRATEGY:
        We keep the intent of the original subspace but shift
        some constraints. More efficient than regenerating from scratch.

        Returns:
            Modified subspace (or randomly perturbed subspace if failed)
        """
        candidate_yaml = yaml.dump(candidate.to_dict(), allow_unicode=True)
        prompt = PATCH_PROMPT.format(
            similar_id=similar_id,
            candidate_yaml=candidate_yaml,
            candidate_id=candidate.id,
        )

        log.info(
            f"Patch request to Gemini "
            f"(candidate {candidate.id} too similar to {similar_id})..."
        )

        try:
            raw_response = self.client.complete(prompt)
            parsed = _extract_yaml(raw_response)

            if parsed is None:
                return self._perturb_subspace(candidate)

            patched = self._parse_subspace(parsed.get("patched_subspace", {}))
            if patched is None:
                return self._perturb_subspace(candidate)

            patched.parent_id = candidate.id
            log.info(f"Subspace patched: {patched.id}")
            return patched

        except Exception as e:
            log.error(f"Gemini patch error: {e}. Automatic perturbation.")
            return self._perturb_subspace(candidate)

    # ─────────────────────────────────────────────────────────────
    # Prompt construction
    # ─────────────────────────────────────────────────────────────

    def _build_propose_prompt(
        self,
        level_a_map: LevelAMap,
        recent_results: List[SubspaceResult],
        num_executed: int,
    ) -> str:
        """Builds the subspace proposal prompt."""
        level_a_yaml = yaml.dump(
            level_a_map.to_dict(),
            allow_unicode=True,
            default_flow_style=False,
        )

        # Compact summaries of recent results
        if recent_results:
            recent_summaries = "\n".join(r.short_summary() for r in recent_results)
        else:
            recent_summaries = "(no results yet — first iteration)"

        # Formatted constraint vocabulary
        vocab_lines = []
        for c in self.constraint_cfg:
            vocab_lines.append(
                f"  - {c['name']}: [{c['min']}, {c['max']}]  # {c['description']}"
            )
        vocab_str = "\n".join(vocab_lines)

        return PROPOSE_PROMPT.format(
            iteration=level_a_map.iteration,
            num_executed=num_executed,
            level_a_map_yaml=level_a_yaml,
            recent_summaries=recent_summaries,
            constraint_vocab=vocab_str,
            n_recent=len(recent_results),
            next_iteration=level_a_map.iteration + 1,
        )

    # ─────────────────────────────────────────────────────────────
    # Parsing YAML responses
    # ─────────────────────────────────────────────────────────────

    def _parse_level_a_map(self, data: Dict, current: LevelAMap) -> LevelAMap:
        """
        Parses the Level A Map update returned by Gemini.
        On parsing error, keeps the current version.
        """
        if not isinstance(data, dict):
            return current
        try:
            return LevelAMap.from_dict({
                "iteration": data.get("iteration", current.iteration + 1),
                "frontier": data.get("frontier", current.frontier),
                "fault_regions": data.get("fault_regions", current.fault_regions),
                "invalidity_drivers": data.get("invalidity_drivers", current.invalidity_drivers),
                "coverage_gaps": data.get("coverage_gaps", current.coverage_gaps),
                "next_action": data.get("next_action", current.next_action.value),
                "next_action_rationale": data.get("next_action_rationale", ""),
                "notes": data.get("notes", current.notes),
            })
        except Exception as e:
            log.warning(f"Level A Map parsing error: {e}")
            return current

    def _parse_subspace(self, data: Dict) -> Optional[Subspace]:
        """
        Parses the subspace returned by Gemini.

        VALIDATION:
          - Checks that the constraint name is in the vocabulary
          - Repairs inverted intervals (low > high)
          - Ignores constraints with non-numeric values

        Returns None if parsing fails completely.
        """
        if not isinstance(data, dict):
            return None
        try:
            constraints_raw = data.get("constraints", [])
            if not constraints_raw or not isinstance(constraints_raw, list):
                return None

            constraints = []
            valid_names = {c["name"] for c in self.constraint_cfg}
            vocab_map = {c["name"]: c for c in self.constraint_cfg}

            for c in constraints_raw:
                if not isinstance(c, dict):
                    continue
                name = c.get("name", "")
                if name not in valid_names:
                    log.debug(f"Unknown constraint ignored: '{name}'")
                    continue
                try:
                    low  = float(c["low"])
                    high = float(c["high"])
                except (KeyError, TypeError, ValueError):
                    log.debug(f"Constraint {name}: non-numeric values ignored")
                    continue

                # Repair inverted intervals
                if low > high:
                    low, high = high, low

                # Clamping within global vocabulary bounds
                vocab = vocab_map[name]
                low  = max(low,  vocab["min"])
                high = min(high, vocab["max"])
                if low > high:
                    high = low + (vocab["max"] - vocab["min"]) * 0.1

                constraints.append(ConstraintRange(
                    name=name,
                    low=round(low, 2),
                    high=round(high, 2),
                    description=vocab.get("description", ""),
                ))

            if not constraints:
                log.warning("No valid constraint parsed from Gemini.")
                return None

            return Subspace(
                constraints=constraints,
                hypothesis=str(data.get("hypothesis", "Hypothesis not provided"))[:200],
                parent_id=data.get("parent_id"),
            )
        except Exception as e:
            log.warning(f"Subspace parsing error: {e}")
            return None

    # ─────────────────────────────────────────────────────────────
    # Fallbacks (safety net)
    # ─────────────────────────────────────────────────────────────

    def _fallback_subspace(self) -> Subspace:
        """
        Generates a valid random subspace when Gemini fails.
        Guarantees the pipeline never stops on an LLM error.
        """
        vocab = self.constraint_cfg
        n = random.randint(4, min(6, len(vocab)))
        chosen = random.sample(vocab, n)
        constraints = []
        for c in chosen:
            span = c["max"] - c["min"]
            lo = random.uniform(c["min"], c["min"] + span * 0.7)
            hi = random.uniform(lo + span * 0.05, min(lo + span * 0.4, c["max"]))
            constraints.append(ConstraintRange(
                name=c["name"],
                low=round(lo, 2),
                high=round(hi, 2),
                description=c.get("description", ""),
            ))
        return Subspace(
            constraints=constraints,
            hypothesis="[FALLBACK] Random subspace due to LLM error.",
        )

    def _perturb_subspace(self, subspace: Subspace) -> Subspace:
        """
        Deterministic perturbation of a subspace: shifts the intervals
        by ±15-25% of their range. Used when the LLM patch fails.
        """
        new_constraints = []
        for c in subspace.constraints:
            span = c.high - c.low
            shift = random.uniform(-0.2, 0.2) * span
            # Find global bounds in the vocabulary
            vocab = next(
                (v for v in self.constraint_cfg if v["name"] == c.name), None
            )
            lo = c.low + shift
            hi = c.high + shift
            if vocab:
                lo = max(lo, vocab["min"])
                hi = min(hi, vocab["max"])
            new_constraints.append(ConstraintRange(
                name=c.name,
                low=round(lo, 3),
                high=round(hi, 3),
                description=c.description,
            ))
        return Subspace(
            constraints=new_constraints,
            hypothesis=subspace.hypothesis + " [auto-perturbed]",
            parent_id=subspace.id,
        )