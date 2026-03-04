"""
llm_tester/base_strategist.py
==============================
ROLE: Defines the strict CONTRACT between the pipeline and any LLM.

PRINCIPLE (applied advice from a colleague):
  1. The pipeline does not know which LLM it uses — it always calls
     the same abstract interface.
  2. Each LLM adapter receives exactly the same normalized input
     (LLMInput) and must return exactly the same normalized output
     (LLMOutput).
  3. The structured prompt (what the LLM receives) and the output schema
     (what it must produce) are defined ONCE in this file,
     independently of the LLM.
  4. Each LLM adapter (Qwen, Gemini, OpenAI, Mistral...) just:
       - configures its client
       - calls its API
       - parses the response according to the common schema
       - returns a standardized LLMOutput

ADDING A NEW LLM:
  1. Create a file `xxx_strategist.py`
  2. Inherit from BaseStrategist
  3. Implement _configure_client() and _call_llm(prompt_str) → str
  4. That's it. Parsing, fallback, validation → already in BaseStrategist.

EXPECTED LLM OUTPUT SCHEMA (YAML):
  The LLM must produce exactly this format, regardless of its implementation.
  This schema is defined in OUTPUT_SCHEMA_DESCRIPTION below and injected
  into each prompt so the LLM knows exactly what to produce.

  updated_level_a_map:
    iteration: <int>
    frontier:
      min_iou: "<subspace_id or null>"
      miss_rate: "<subspace_id or null>"
      class_error_rate: "<subspace_id or null>"
    fault_regions:
      - region: "<name>"
        hypothesis: "<text>"
        evidence: "<ids>"
    invalidity_drivers:
      - "<text>"
    coverage_gaps:
      - "<text>"
    next_action: "explore" | "exploit"
    next_action_rationale: "<text>"
    notes: "<text>"

  next_subspace:
    hypothesis: "<short text>"
    parent_id: null | "<id>"
    constraints:
      - name: "<vocabulary_name>"
        low: <float>
        high: <float>
"""

from __future__ import annotations

import logging
import random
import re
from abc import ABC, abstractmethod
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
# Normalized input / output structures for LLM
# ═══════════════════════════════════════════════════════════════

# These two dataclasses define the data contract.
# They are independent of any LLM.

from dataclasses import dataclass, field


@dataclass
class LLMInput:
    """
    Everything a strategist receives to produce the next subspace.
    Built ONCE in BaseStrategist, passed to each adapter.
    """
    iteration: int
    num_executed: int
    level_a_map_yaml: str          # Level A Map serialized as YAML
    recent_summaries: str          # Short summaries of the last N subspaces
    constraint_vocab: str          # Vocabulary of available constraints
    next_iteration: int


@dataclass
class LLMOutput:
    """
    What each LLM adapter must return — normalized format.
    If the LLM failed, is_fallback=True and the subspace is randomly generated.
    """
    subspace: Subspace
    updated_level_a_map: LevelAMap
    is_fallback: bool = False
    raw_response: str = ""         # Raw LLM response (for debugging)


# ═══════════════════════════════════════════════════════════════
# Common prompt (independent of the LLM)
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
5. Your responses are ONLY valid YAML, with no text before or after, no ``` tags
"""

# Prompt template — built in build_propose_prompt(), injected into each LLM call.
# The expected output format is stated EXPLICITLY in the prompt.
PROPOSE_PROMPT_TEMPLATE = """\
=== CURRENT SYSTEM STATE ===

Current iteration: {iteration}
Executed subspaces: {num_executed}

--- Level A Map (Semantic Memory) ---
{level_a_map_yaml}

--- Results of the last {n_recent} subspaces ---
{recent_summaries}

=== AVAILABLE CONSTRAINT VOCABULARY ===
{constraint_vocab}

=== PHYSICAL FAILURE CAUSES TO EXPLORE ===
- Asymmetric lighting → hard shadows masking contours
- Extreme rotations (yaw ≈ 90°) → apparent shape very different from training
- Clustered boxes → mutual partial occlusion
- Positions at zone boundary → object partially out of frame
- Low global luminosity → insufficient contrast

=== MANDATORY OUTPUT FORMAT ===
You must respond ONLY with this exact YAML block.
No text before, no text after, no ``` tags.
All keys are mandatory.

updated_level_a_map:
  iteration: {next_iteration}
  frontier:
    min_iou: "<subspace_id or null>"
    miss_rate: "<subspace_id or null>"
    class_error_rate: "<subspace_id or null>"
  fault_regions:
    - region: "<short_name>"
      hypothesis: "<why_this_region_causes_failures>"
      evidence: "<subspace_ids_that_confirm_or_empty>"
  invalidity_drivers:
    - "<physical_invalidity_cause>"
  coverage_gaps:
    - "<region_not_yet_tested>"
  next_action: "explore"
  next_action_rationale: "<one_sentence>"
  notes: "<free_observations>"

next_subspace:
  hypothesis: "<short_testable_hypothesis_max_200_chars>"
  parent_id: null
  constraints:
    - name: "<exact_vocabulary_name>"
      low: <numeric_value>
      high: <numeric_value>
"""

PATCH_PROMPT_TEMPLATE = """\
The proposed subspace is TOO SIMILAR to the already executed subspace: {similar_id}

Subspace to modify:
{candidate_yaml}

Modify 2 to 3 constraints to make it sufficiently different.
Keep the same general intent but shift the value ranges by at least 20%.

MANDATORY OUTPUT FORMAT — pure YAML, no surrounding text:

patched_subspace:
  hypothesis: "<updated_hypothesis>"
  parent_id: "{candidate_id}"
  constraints:
    - name: "<exact_name>"
      low: <valeur>
      high: <valeur>
"""


# ═══════════════════════════════════════════════════════════════
# Parser YAML commun
# ═══════════════════════════════════════════════════════════════

def parse_yaml_response(text: str) -> Optional[Dict]:
    """
    Parses an LLM response as YAML.
    Handles Markdown fences (```yaml ... ```) and spurious text.
    Utility function shared by all adapters.
    """
    text = text.strip()

    # Remove Markdown fences if present
    match = re.search(r"```(?:ya?ml)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    yaml_str = match.group(1).strip() if match else text

    # Tentative directe
    try:
        result = yaml.safe_load(yaml_str)
        if isinstance(result, dict):
            return result
    except yaml.YAMLError:
        pass

    # Attempt by cutting spurious lines after the YAML content
    lines = yaml_str.split("\n")
    clean = []
    for line in lines:
        stripped = line.strip()
        if stripped and not line[0].isspace() and ":" not in line \
                and not stripped.startswith("-") and not stripped.startswith("#"):
            if clean:
                break
        clean.append(line)
    try:
        result = yaml.safe_load("\n".join(clean))
        if isinstance(result, dict):
            return result
    except Exception:
        pass

    log.warning(f"Unable to parse YAML. Start of response: {text[:400]}")
    return None


# ═══════════════════════════════════════════════════════════════
# Base class — to be inherited by each LLM adapter
# ═══════════════════════════════════════════════════════════════

class BaseStrategist(ABC):
    """
    Abstract class that all LLM adapters must inherit.

    METHODS TO IMPLEMENT (in each adapter):
      _configure_client() → configure the HTTP/SDK client for your LLM
      _call_llm(system, user) → str  :  call the API and return the raw text

    PROVIDED METHODS (do not override):
      propose_next(...)   → builds the prompt, calls the LLM, parses, validates
      patch_subspace(...) → same logic for patching
      (all parsers, validators, fallbacks are here)

    EXAMPLE IMPLEMENTATION:
      class MyLLMStrategist(BaseStrategist):
          def _configure_client(self):
              self.client = MySDK(api_key=os.environ["MY_KEY"])

          def _call_llm(self, system: str, user: str) -> str:
              return self.client.chat(system=system, user=user)
    """

    def __init__(self, config: Dict):
        self.config         = config
        self.constraint_cfg = config["constraints"]["available"]
        self._configure_client()
        log.info(f"{self.__class__.__name__} initialized.")

    # ─────────────────────────────────────────────────────────────
    # TO IMPLEMENT in each adapter
    # ─────────────────────────────────────────────────────────────

    @abstractmethod
    def _configure_client(self) -> None:
        """
        Initializes the LLM API client.
        Called once in __init__.
        Example: self.client = openai.OpenAI(api_key=...)
        """
        ...

    @abstractmethod
    def _call_llm(self, system: str, user: str) -> str:
        """
        Sends the prompt to the LLM and returns the raw text response.
        Must include its own retry logic.

        Args:
            system : system instruction
            user   : user prompt

        Returns:
            Raw response text (before parsing)

        Raises:
            Exception if all retries have failed
        """
        ...

    # ─────────────────────────────────────────────────────────────
    # Interface publique (IDENTIQUE pour tous les adapters)
    # ─────────────────────────────────────────────────────────────

    def propose_next(
        self,
        level_a_map: LevelAMap,
        recent_results: List[SubspaceResult],
        num_executed: int,
    ) -> Tuple[Subspace, LevelAMap]:
        """
        Proposes the next subspace to test.

        FLOW:
          1. Build LLMInput (normalized data)
          2. Build the text prompt from LLMInput
          3. Call _call_llm() (adapter method)
          4. Parse YAML → validate → return LLMOutput
          5. Fallback if failure at any step

        Returns:
            (Subspace, LevelAMap) — never None, never raises an exception
        """
        llm_input = self._build_llm_input(level_a_map, recent_results, num_executed)
        prompt    = self._render_propose_prompt(llm_input)

        log.info(
            f"[{self.__class__.__name__}] LLM call iteration "
            f"{level_a_map.iteration} ({num_executed} executed subspaces)..."
        )

        try:
            raw = self._call_llm(SYSTEM_CONTEXT, prompt)
            log.debug(f"Raw LLM response (500 chars): {raw[:500]}")

            output = self._parse_propose_response(raw, level_a_map)
            if output.is_fallback:
                log.warning(
                    f"[{self.__class__.__name__}] Fallback activated "
                    f"(parsing failed or invalid subspace)."
                )
            else:
                log.info(
                    f"[{self.__class__.__name__}] Subspace {output.subspace.id}: "
                    f"{output.subspace.hypothesis[:80]}"
                )
            return output.subspace, output.updated_level_a_map

        except Exception as e:
            log.error(f"[{self.__class__.__name__}] LLM error: {e}")
            return self._fallback_subspace(), level_a_map

    def patch_subspace(
        self,
        candidate: Subspace,
        similar_id: str,
    ) -> Subspace:
        """
        Asks the LLM to slightly modify the candidate subspace.

        Returns:
            Modified Subspace — never None, never raises an exception
        """
        candidate_yaml = yaml.dump(candidate.to_dict(), allow_unicode=True)
        prompt = PATCH_PROMPT_TEMPLATE.format(
            similar_id=similar_id,
            candidate_yaml=candidate_yaml,
            candidate_id=candidate.id,
        )

        log.info(
            f"[{self.__class__.__name__}] Patch: "
            f"{candidate.id} too similar to {similar_id}."
        )

        try:
            raw    = self._call_llm(SYSTEM_CONTEXT, prompt)
            parsed = parse_yaml_response(raw)

            if parsed is None:
                return self._perturb_subspace(candidate)

            patched = self._parse_subspace(parsed.get("patched_subspace", {}))
            if patched is None:
                return self._perturb_subspace(candidate)

            patched.parent_id = candidate.id
            log.info(f"Subspace patched: {patched.id}")
            return patched

        except Exception as e:
            log.error(f"[{self.__class__.__name__}] LLM patch error: {e}. Auto-perturbation.")
            return self._perturb_subspace(candidate)

    # ─────────────────────────────────────────────────────────────
    # Prompt construction (common to all adapters)
    # ─────────────────────────────────────────────────────────────

    def _build_llm_input(
        self,
        level_a_map: LevelAMap,
        recent_results: List[SubspaceResult],
        num_executed: int,
    ) -> LLMInput:
        """Builds the normalized LLMInput from the current pipeline state."""
        level_a_yaml = yaml.dump(
            level_a_map.to_dict(),
            allow_unicode=True,
            default_flow_style=False,
        )
        recent_summaries = (
            "\n".join(r.short_summary() for r in recent_results)
            if recent_results
            else "(no results yet — first iteration)"
        )
        vocab_lines = [
            f"  - {c['name']}: [{c['min']}, {c['max']}]  # {c['description']}"
            for c in self.constraint_cfg
        ]
        return LLMInput(
            iteration=level_a_map.iteration,
            num_executed=num_executed,
            level_a_map_yaml=level_a_yaml,
            recent_summaries=recent_summaries,
            constraint_vocab="\n".join(vocab_lines),
            next_iteration=level_a_map.iteration + 1,
        )

    def _render_propose_prompt(self, llm_input: LLMInput) -> str:
        """Renders the text prompt from the normalized LLMInput."""
        return PROPOSE_PROMPT_TEMPLATE.format(
            iteration=llm_input.iteration,
            num_executed=llm_input.num_executed,
            level_a_map_yaml=llm_input.level_a_map_yaml,
            recent_summaries=llm_input.recent_summaries,
            constraint_vocab=llm_input.constraint_vocab,
            n_recent=llm_input.recent_summaries.count("\n") + 1
            if llm_input.recent_summaries != "(no results yet — first iteration)"
            else 0,
            next_iteration=llm_input.next_iteration,
        )

    # ─────────────────────────────────────────────────────────────
    # Parsing and validation (common to all adapters)
    # ─────────────────────────────────────────────────────────────

    def _parse_propose_response(
        self, raw: str, current_map: LevelAMap
    ) -> LLMOutput:
        """
        Parses the raw LLM response into a normalized LLMOutput.
        Returns is_fallback=True if parsing fails at any step.
        """
        parsed = parse_yaml_response(raw)
        if parsed is None:
            fb = self._fallback_subspace()
            return LLMOutput(subspace=fb, updated_level_a_map=current_map,
                             is_fallback=True, raw_response=raw)

        new_map  = self._parse_level_a_map(parsed.get("updated_level_a_map", {}), current_map)
        subspace = self._parse_subspace(parsed.get("next_subspace", {}))

        if subspace is None:
            fb = self._fallback_subspace()
            return LLMOutput(subspace=fb, updated_level_a_map=new_map,
                             is_fallback=True, raw_response=raw)

        return LLMOutput(subspace=subspace, updated_level_a_map=new_map,
                         is_fallback=False, raw_response=raw)

    def _parse_level_a_map(self, data: Dict, current: LevelAMap) -> LevelAMap:
        """Parses the Level A Map update. Keeps the current one if parsing fails."""
        if not isinstance(data, dict):
            return current
        try:
            return LevelAMap.from_dict({
                "iteration":             data.get("iteration", current.iteration + 1),
                "frontier":              data.get("frontier", current.frontier),
                "fault_regions":         data.get("fault_regions", current.fault_regions),
                "invalidity_drivers":    data.get("invalidity_drivers", current.invalidity_drivers),
                "coverage_gaps":         data.get("coverage_gaps", current.coverage_gaps),
                "next_action":           data.get("next_action", current.next_action.value),
                "next_action_rationale": data.get("next_action_rationale", ""),
                "notes":                 data.get("notes", current.notes),
            })
        except Exception as e:
            log.warning(f"Level A Map parsing error: {e}")
            return current

    def _parse_subspace(self, data: Dict) -> Optional[Subspace]:
        """
        Parses and validates a subspace from a YAML dict.
        Validation:
          - Constraint names within the known vocabulary
          - Numeric values and consistent intervals [low <= high]
          - Clamping within the global vocabulary bounds
        Returns None if no valid constraint could be parsed.
        """
        if not isinstance(data, dict):
            return None
        try:
            constraints_raw = data.get("constraints", [])
            if not constraints_raw or not isinstance(constraints_raw, list):
                return None

            valid_names = {c["name"] for c in self.constraint_cfg}
            vocab_map   = {c["name"]: c for c in self.constraint_cfg}
            constraints = []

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

                if low > high:
                    low, high = high, low

                vocab = vocab_map[name]
                low   = max(low,  vocab["min"])
                high  = min(high, vocab["max"])
                if low > high:
                    high = low + (vocab["max"] - vocab["min"]) * 0.1

                constraints.append(ConstraintRange(
                    name=name,
                    low=round(low, 2),
                    high=round(high, 2),
                    description=vocab.get("description", ""),
                ))

            if not constraints:
                log.warning("No valid constraint parsed.")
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
    # Fallbacks (safety net — common to all adapters)
    # ─────────────────────────────────────────────────────────────

    def _fallback_subspace(self) -> Subspace:
        """
        Valid random subspace when the LLM fails.
        Guarantees the pipeline NEVER stops on an LLM error.
        """
        vocab  = self.constraint_cfg
        n      = random.randint(4, min(6, len(vocab)))
        chosen = random.sample(vocab, n)
        constraints = []
        for c in chosen:
            span = c["max"] - c["min"]
            lo   = random.uniform(c["min"], c["min"] + span * 0.7)
            hi   = random.uniform(lo + span * 0.05, min(lo + span * 0.4, c["max"]))
            constraints.append(ConstraintRange(
                name=c["name"],
                low=round(lo, 2),
                high=round(hi, 2),
                description=c.get("description", ""),
            ))
        return Subspace(
            constraints=constraints,
            hypothesis=f"[FALLBACK] Random subspace due to {self.__class__.__name__} error.",
        )

    def _perturb_subspace(self, subspace: Subspace) -> Subspace:
        """
        Deterministic ±15-25% perturbation of a subspace.
        Used when the LLM patch fails.
        """
        new_constraints = []
        for c in subspace.constraints:
            span  = c.high - c.low
            shift = random.uniform(-0.2, 0.2) * span
            vocab = next((v for v in self.constraint_cfg if v["name"] == c.name), None)
            lo    = c.low  + shift
            hi    = c.high + shift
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
