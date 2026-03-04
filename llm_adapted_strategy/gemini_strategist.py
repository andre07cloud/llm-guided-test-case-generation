"""
llm_tester/gemini_strategist.py
================================
Gemini adapter — inherits from BaseStrategist.

SOLE RESPONSIBILITIES OF THIS FILE:
  1. Configure the Google SDK client (_configure_client)
  2. Call the Gemini API and return the raw text (_call_llm)

Everything else (prompt, parsing, validation, fallback) is in BaseStrategist.

INSTALLATION : pip install google-generativeai

CONFIGURATION:
  export GEMINI_API_KEY="your_key"
  Or llm: section of the config file with api_key_env: "GEMINI_API_KEY"

AVAILABLE MODELS:
  gemini-2.0-flash   (fast, default)
  gemini-1.5-pro     (better reasoning)
  gemini-1.5-flash   (balanced)
"""
from __future__ import annotations

import logging
import os
import time
from typing import Dict

from llm_tester.base_strategist import BaseStrategist

############### New SDK Google Gemini Strategist ###############

import os
import time
import logging

log = logging.getLogger(__name__)

class GeminiStrategist(BaseStrategist):
    """
    Gemini adapter for the LLM Subspace Testing pipeline.

    Usage in llm_tester.py:
        from llm_tester.gemini_strategist import GeminiStrategist
        self._strategist = GeminiStrategist(config)
    """

    def _configure_client(self) -> None:
        """Configures the Google Gemini SDK client.

        Performs an early check of ``typing_extensions`` to
        avoid transitive imports (pydantic, google-genai)
        from failing with an unclear message. If the ``Sentinel`` class is
        absent, the user receives an explicit instruction.
        """

        # -- pre-validation of typing_extensions --
        # try:
        #     from typing_extensions import Sentinel  # type: ignore
        # except Exception as e:  # pragma: no cover - environment
        #     raise ImportError(
        #         "The installed version of typing_extensions is too old "
        #         "(no `Sentinel`). Update it via ``pip install -U typing_extensions``. "
        #         "The google-generativeai SDK depends on it."
        #     ) from e

        # import the Gemini SDK keeping the error logic
        #try:
        from google import genai
        from google.genai import types
        self._genai = genai
        self._types = types
        # except ImportError as e:
        #     msg = str(e)
            # if "typing_extensions" in msg and "Sentinel" in msg:
            #     raise ImportError(
            #         "Unable to import `Sentinel` from typing_extensions. "
            #         "Update this package (`pip install -U typing_extensions`)."
            #     ) from e
            # raise ImportError(
            #     "google-generativeai not installed. "
            #     "Run: pip install google-generativeai"
            # ) from e

        llm_cfg      = self.config.get("llm", {})
        api_key_env  = llm_cfg.get("api_key_env", "GEMINI_API_KEY")
        api_key      = os.environ.get(api_key_env, "")
        if not api_key:
            raise ValueError(
                f"Gemini API key missing. "
                f"Run: export {api_key_env}='your_key'"
            )

        # We default to replacing the 2.0-flash model (obsolete) with a supported version
        self._model_name  = llm_cfg.get("model", "gemini-2.5-flash")
        self._temperature = float(llm_cfg.get("temperature", 0.7))
        self._max_tokens  = int(llm_cfg.get("max_output_tokens", 4096))

        # Client initialization and model configuration
        genai.configure(api_key=api_key)
        gen_config = genai.types.GenerationConfig(
            max_output_tokens=self._max_tokens,
            temperature=self._temperature,
        )
        self._model = genai.GenerativeModel(
            model_name=self._model_name,
            generation_config=gen_config,
        )
        log.info(f"GeminiStrategist → model={self._model_name}")

    def _call_llm(self, system: str, user: str, max_retries: int = 3) -> str:
        """
        Calls the Gemini API with the new SDK.
        The system and user are passed in a structured manner.
        """
        for attempt in range(max_retries):
            try:
                # The new SDK allows configuring system_instruction properly
                # without having to do manual concatenation.
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=user,
                    config=self._types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=self._temperature,
                        max_output_tokens=self._max_tokens,
                    )
                )

                # Make sure to properly retrieve the response text
                if response.text:
                    return response.text.strip()
                else:
                    raise ValueError("The API response is empty.")

            except Exception as e:
                wait = 2 ** attempt
                log.warning(
                    f"Gemini attempt {attempt+1}/{max_retries}: {e}. "
                    f"Waiting {wait}s."
                )
                if attempt < max_retries - 1:
                    time.sleep(wait)
                else:
                    log.error(f"Final LLM error after {max_retries} attempts: {e}")
                    raise



##################################################################






# class GeminiStrategist(BaseStrategist):
#     """
#     Gemini adapter for the LLM Subspace Testing pipeline.

#     Usage in llm_tester.py:
#         from llm_tester.gemini_strategist import GeminiStrategist
#         self._strategist = GeminiStrategist(config)
#     """

#     def _configure_client(self) -> None:
#         """Configures the Google Gemini SDK client.

#         This method first checks that the main dependency is available
#         and that the versions of auxiliary packages (notably ``typing_extensions``)
#         are sufficiently recent. A failed import due to an internal ``ImportError``
#         is analyzed in order to provide a more appropriate error message.
#         """
#         # proactive check of the typing_extensions version before importing
#         # the Google SDK. Without this, the Isaac Sim prebundle can expose an
#         # obsolete version that does not define ``Sentinel`` and causes a
#         # cryptic ImportError.
#         # try:
#         #     from typing_extensions import Sentinel  # type: ignore
#         # except Exception as e:  # pylint: disable=broad-except
#         #     raise ImportError(
#         #         "The version of typing_extensions provided in the environment is "
#         #         "too old (no `Sentinel`). Update via: ``pip install -U typing_extensions``. "
#         #         "This is necessary for google-generativeai to work."
#         #     ) from e

#         try:
#             import google.generativeai as genai
#             self._genai = genai
#         except ImportError as e:
#             # The import may fail because the module is absent OR
#             # because one of its internal dependencies raised an ImportError
#             msg = str(e)
#             if "typing_extensions" in msg and "Sentinel" in msg:
#                 # redirect to the recommended update
#                 raise ImportError(
#                     "Unable to import `Sentinel` from typing_extensions. "
#                     "Update this package (`pip install -U typing_extensions`) "
#                     "then reinstall google-generativeai if necessary."
#                 ) from e
#             # otherwise, consider that the package itself is missing
#             raise ImportError(
#                 "google-generativeai not installed. "
#                 "Run: pip install google-generativeai"
#             ) from e

#         llm_cfg      = self.config.get("llm", {})
#         api_key_env  = llm_cfg.get("api_key_env", "GEMINI_API_KEY")
#         api_key      = os.environ.get(api_key_env, "")
#         if not api_key:
#             raise ValueError(
#                 f"Gemini API key missing. "
#                 f"Run: export {api_key_env}='your_key'"
#             )

#         self._model_name  = llm_cfg.get("model", "gemini-2.5-flash")
#         self._temperature = float(llm_cfg.get("temperature", 0.7))
#         self._max_tokens  = int(llm_cfg.get("max_output_tokens", 4096))

#         genai.configure(api_key=api_key)
#         gen_config = genai.types.GenerationConfig(
#             max_output_tokens=self._max_tokens,
#             temperature=self._temperature,
#         )
#         # The system_instruction is managed via the model parameter in Gemini
#         self._model = genai.GenerativeModel(
#             model_name=self._model_name,
#             generation_config=gen_config,
#         )
#         log.info(f"GeminiStrategist → model={self._model_name}")

#     def _call_llm(self, system: str, user: str, max_retries: int = 3) -> str:
#         """
#         Calls the Gemini API.
#         Note: Gemini merges system + user into a single prompt
#         (the system_instruction is passed at model construction,
#         here we prepend the system context to the user prompt
#         to ensure it is properly taken into account).
#         """
#         # Merge system + user because Gemini API v1 handles them differently
#         full_prompt = f"{system}\n\n{user}"

#         for attempt in range(max_retries):
#             try:
#                 response = self._model.generate_content(full_prompt)
#                 return response.text.strip()
#             except Exception as e:
#                 wait = 2 ** attempt
#                 log.warning(
#                     f"Gemini attempt {attempt+1}/{max_retries}: {e}. "
#                     f"Waiting {wait}s."
#                 )
#                 if attempt < max_retries - 1:
#                     time.sleep(wait)
#                 else:
#                     raise
