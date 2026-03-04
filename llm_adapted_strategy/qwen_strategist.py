"""
llm_tester/qwen_strategist.py
==============================
Qwen adapter — inherits from BaseStrategist.

SOLE RESPONSIBILITIES OF THIS FILE:
  1. Configure the Qwen HTTP client (_configure_client)
  2. Call the Qwen API and return the raw text (_call_llm)

Everything else (prompt, parsing, validation, fallback) is in BaseStrategist.

SUPPORTED BACKENDS (OpenAI-compatible):
  Local vLLM  : vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000
  Ollama      : ollama run qwen2.5:7b-instruct
  DashScope   : https://dashscope.aliyuncs.com/compatible-mode/v1

CONFIGURATION (by priority order):
  1. Environment variables: QWEN_ENDPOINT, QWEN_MODEL, QWEN_API_KEY
  2. llm section: from the llm_tester_config.yaml file
  3. Default values (local server, no auth)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict

import requests

from llm_tester.base_strategist import BaseStrategist

log = logging.getLogger(__name__)


class QwenStrategist(BaseStrategist):
    """Qwen adapter for the LLM Subspace Testing pipeline."""

    def _configure_client(self) -> None:
        llm_cfg = self.config.get("llm", {})
        
        # Retrieve the endpoint
        raw_endpoint = (
            os.environ.get("QWEN_ENDPOINT")
            or llm_cfg.get("endpoint", "http://localhost:8000/v1")
        ).rstrip("/")
        
        # Safety: If using Ollama and the user forgot the /v1, append it automatically
        if "11434" in raw_endpoint and not raw_endpoint.endswith("/v1") and not raw_endpoint.endswith("/api"):
            raw_endpoint += "/v1"
            
        self._endpoint = raw_endpoint
        
        self._model = (
            os.environ.get("QWEN_MODEL")
            or llm_cfg.get("model", "qwen2.5:7b-instruct") # Safe default value for Ollama
        )
        api_key_env      = llm_cfg.get("api_key_env", "QWEN_API_KEY")
        self._api_key    = os.environ.get(api_key_env, "EMPTY")
        self._timeout    = float(os.environ.get("QWEN_TIMEOUT", str(llm_cfg.get("timeout", 120))))
        self._temperature = float(
            os.environ.get("QWEN_TEMP", str(llm_cfg.get("temperature", 0.7)))
        )
        self._max_tokens = int(llm_cfg.get("max_output_tokens", 4096))
        
        log.info(f"QwenStrategist → endpoint={self._endpoint} model={self._model}")

    def _call_llm(self, system: str, user: str, max_retries: int = 3) -> str:
        """Calls the Qwen API (OpenAI Chat Completions protocol)."""
        
        print("****************** PRINT BEFORE CALLING QWEN ******************")
        print(f"QwenStrategist → endpoint: {self._endpoint}")
        print(f"QwenStrategist → system:\n{system}\n\nuser:\n{user}\n")
        
        url = f"{self._endpoint}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = {
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
        }

        for attempt in range(max_retries):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self._timeout)
                
                # --- CRUCIAL ADDITION FOR DEBUGGING ---
                if resp.status_code != 200:
                    log.error(f"API Error ({resp.status_code}) from {url} : {resp.text}")
                
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
                
            except Exception as e:
                wait = 2 ** attempt
                log.warning(f"Qwen attempt {attempt+1}/{max_retries}: {e}. Waiting {wait}s.")
                if attempt < max_retries - 1:
                    time.sleep(wait)
                else:
                    log.error(f"Final LLM call failure. Check that the server is running and the model '{self._model}' is downloaded.")
                    raise



# from __future__ import annotations

# import logging
# import os
# import time
# from typing import Dict

# import requests

# from llm_tester.base_strategist import BaseStrategist

# log = logging.getLogger(__name__)


# class QwenStrategist(BaseStrategist):
#     """
#     Adapter Qwen pour le pipeline LLM Subspace Testing.

#     Usage dans llm_tester.py :
#         from llm_tester.qwen_strategist import QwenStrategist
#         self._strategist = QwenStrategist(config)
#     """

#     def _configure_client(self) -> None:
#         """
#         Configure les paramètres de connexion à l'API Qwen.
#         Aucune initialisation SDK nécessaire — on utilise requests directement.
#         """
#         llm_cfg = self.config.get("llm", {})
#         self._endpoint = (
#             os.environ.get("QWEN_ENDPOINT")
#             or llm_cfg.get("endpoint", "http://localhost:8000/v1")
#         ).rstrip("/")
#         self._model = (
#             os.environ.get("QWEN_MODEL")
#             or llm_cfg.get("model", "Qwen/Qwen2.5-7B-Instruct")
#         )
#         api_key_env      = llm_cfg.get("api_key_env", "QWEN_API_KEY")
#         self._api_key    = os.environ.get(api_key_env, "EMPTY")
#         self._timeout    = float(os.environ.get("QWEN_TIMEOUT", str(llm_cfg.get("timeout", 60))))
#         self._temperature = float(
#             os.environ.get("QWEN_TEMP", str(llm_cfg.get("temperature", 0.7)))
#         )
#         self._max_tokens = int(llm_cfg.get("max_output_tokens", 4096))
#         log.info(f"QwenStrategist → endpoint={self._endpoint} model={self._model}")

#     def _call_llm(self, system: str, user: str, max_retries: int = 3) -> str:
#         """
#         Appelle l'API Qwen (protocole OpenAI Chat Completions).
#         Retry exponentiel (1s, 2s, 4s) sur timeout ou erreur HTTP.
#         """
#         print("****************** PRINT BEFORE CALLING QWEN ******************")
#         print(f"QwenStrategist → endpoint: {self._endpoint}")
#         print(f"QwenStrategist → system:\n{system}\n\nuser:\n{user}\n")
#         url     = f"{self._endpoint}/chat/completions"
#         headers = {
#             "Content-Type": "application/json",
#             "Authorization": f"Bearer {self._api_key}",
#         }
#         payload = {
#             "model": self._model,
#             "temperature": self._temperature,
#             "max_tokens": self._max_tokens,
#             "messages": [
#                 {"role": "system", "content": system},
#                 {"role": "user",   "content": user},
#             ],
#         }

#         for attempt in range(max_retries):
#             try:
#                 resp = requests.post(url, headers=headers, json=payload, timeout=self._timeout)
#                 resp.raise_for_status()
#                 return resp.json()["choices"][0]["message"]["content"].strip()
#             except Exception as e:
#                 wait = 2 ** attempt
#                 log.warning(f"Qwen tentative {attempt+1}/{max_retries}: {e}. Attente {wait}s.")
#                 if attempt < max_retries - 1:
#                     time.sleep(wait)
#                 else:
#                     raise
