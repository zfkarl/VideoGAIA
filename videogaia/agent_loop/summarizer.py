from __future__ import annotations

import json
import logging
from typing import Any

from .llm_client import OpenAICompatibleClient


SUMMARY_SYSTEM = "You are a compact tool-observation summarizer for a VideoGAIA ReAct agent. Summarize evidence only; do not recommend next actions."
LOGGER = logging.getLogger(__name__)


async def summarize_observation(
    llm: OpenAICompatibleClient,
    *,
    tool_name: str,
    tool_params: dict[str, Any],
    raw_observation: Any,
    question: str,
    max_chars: int = 12000,
) -> str:
    raw = json.dumps(raw_observation, ensure_ascii=False, default=str)
    if len(raw) > max_chars:
        raw = raw[:max_chars] + f"...[truncated {len(raw) - max_chars} chars]"
    success = raw_observation.get("success") if isinstance(raw_observation, dict) else None
    LOGGER.info("Observation summarizer start: tool=%s success=%s raw_chars=%s", tool_name, success, len(raw))
    prompt = f"""Summarize this tool result as evidence for answering the VideoGAIA question.

Original VideoGAIA question:
{question}

Tool:
{tool_name}

Tool parameters:
{json.dumps(tool_params, ensure_ascii=False)}

Raw tool result:
{raw}

Return only concise context useful for answering the question:
- key facts / visual clues / URLs
- uncertainty or failures
- relevant source/title/url details when present
Do not include irrelevant raw payload.
Do not include suggestions, instructions, plans, "next step", or "should search/read" language."""
    summary = await llm.text(prompt, system=SUMMARY_SYSTEM, temperature=0.0, max_tokens=800)
    LOGGER.info("Observation summarizer finish: tool=%s summary_chars=%s preview=%s", tool_name, len(summary), _shorten(summary, 300))
    return summary


def _shorten(text: str, max_chars: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."
