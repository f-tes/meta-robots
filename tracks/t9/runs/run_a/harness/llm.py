"""
llm.py — LLM-related SDPs for Track9Harness.

Fixes inaccurate telemetry in on_llm_call: actually validates JSON "Index"
parsing (matching DP7/DP8) rather than checking `response not in ("-1", "", None)`.
"""

from typing import Optional

from ascent.v2.config import get_v2_config
from .dps import _extract_index_and_reason


class LLMMixin:

    def get_llm_config(self) -> Optional[dict]:
        """SDP-E: Return Qwen2.5-VL-7B vLLM config when V2_USE_VLM_FOR_LLM=1."""
        cfg = get_v2_config()
        if cfg.use_vlm_for_llm:
            return {
                "base_url": cfg.vlm_base_url,
                "model": cfg.vlm_model,
                "timeout": cfg.vlm_timeout_s,
            }
        return None

    def augment_intrafloor_prompt(self, base_prompt: str, memory_ctx: dict) -> str:
        """SDP-D: Inject memory into intrafloor prompt. Baseline: pass through."""
        return base_prompt

    def augment_interfloor_prompt(self, base_prompt: str, memory_ctx: dict) -> str:
        """SDP-L: Inject memory into interfloor prompt. Baseline: pass through."""
        return base_prompt

    def on_llm_call(
        self, prompt: str, response: str, call_type: str, env: int
    ) -> None:
        """T9 telemetry hook: accurately log whether JSON Index parsed cleanly."""
        idx, reason = _extract_index_and_reason(response)
        parsed_ok = idx is not None and reason != "parse_failed"
        self._write_telemetry({
            "t": "llm",
            "ep": self._ep_counter,
            "env": env,
            "type": call_type,
            "prompt": (prompt or "")[:500],
            "response": (response or "")[:500],
            "parsed_index": idx,
            "parsed_ok": parsed_ok,
        })
