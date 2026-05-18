"""
Thin wrapper that loads the LLM Gateway V3 client from the local directory.
All LLM calls in the agent go through this module — never via provider SDKs directly.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load .env so LLM_GATEWAY_V3_URL and provider keys are set before client init.
load_dotenv(Path(__file__).parent / ".env")

_CLIENT_PATH = Path(__file__).parent / "llm_gatewayV3" / "client.py"

# Load client.py from its absolute path so neither the linter nor the runtime
# needs llm_gatewayV3/ on sys.path (avoids namespace-package ambiguity).
_spec = importlib.util.spec_from_file_location("llm_gateway_client", _CLIENT_PATH)
_mod = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
sys.modules["llm_gateway_client"] = _mod
_spec.loader.exec_module(_mod)  # type: ignore[union-attr]

LLM = _mod.LLM

__all__ = ["LLM"]
