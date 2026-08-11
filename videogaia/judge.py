from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import asdict, dataclass
from typing import Any

from .openai_compat import OpenAICompatClient


LOGGER = logging.getLogger(__name__)

JUDGE_SYSTEM = "You are a strict but fair VideoGAIA answer judge."

JUDGE_PROMPT = """Evaluate whether the predicted answer correctly answers the VideoGAIA question.

Question:
{question}

Ground-truth answer and accepted aliases:
{gold}

Predicted answer:
{pred}

Rules:
- Use semantic equivalence, not exact string matching.
- Mark correct when the prediction identifies the same underlying entity, place, event, direction, code, quantity, date, or fact as the ground truth.
- Accept aliases, abbreviations, translations, official names vs common names, and formatting differences.
- Extra explanation is acceptable if it contains the correct answer and does not contradict it.
- For numeric answers, require the same value except normal rounding, unit conversion, or formatting differences.
- If the prediction is empty, only hedged, irrelevant, or contradicts the ground truth, mark incorrect.

Return only one character:
1 if the predicted answer is correct.
0 if the predicted answer is incorrect.

Do not output JSON, explanations, markdown, or any other text."""


@dataclass
class JudgeDecision:
    correct: bool
    score: float
    raw: str
    attempts: int
    reason: str = ""
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


async def judge_with_retries(
    client: OpenAICompatClient,
    *,
    judge_model: str,
    question: str,
    gold: str,
    pred: str,
    max_attempts: int = 30,
    retry_backoff_sec: float = 2.0,
    max_tokens: int = 64,
) -> JudgeDecision:
    if not pred.strip():
        return JudgeDecision(correct=False, score=0.0, raw="", attempts=0, reason="empty_prediction")

    prompt = JUDGE_PROMPT.format(question=question, gold=gold, pred=pred)
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        try:
            raw = await client.text(
                prompt,
                system=JUDGE_SYSTEM,
                model=judge_model,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            parsed = parse_binary_judge_raw(raw)
            if parsed is None:
                raise ValueError(f"invalid judge response: {raw!r}")
            return JudgeDecision(correct=bool(parsed), score=float(parsed), raw=raw, attempts=attempt)
        except Exception as exc:  # noqa: BLE001 - provider overload and empty outputs vary by endpoint
            last_error = str(exc)
            LOGGER.warning(
                "Judge attempt failed: model=%s attempt=%s/%s error=%s",
                judge_model,
                attempt,
                max_attempts,
                _shorten(last_error, 500),
            )
            if attempt < max_attempts:
                await asyncio.sleep(min(60.0, retry_backoff_sec * attempt))

    return JudgeDecision(
        correct=False,
        score=0.0,
        raw="",
        attempts=max_attempts,
        reason="judge_failed_after_retries",
        error=last_error,
    )


async def judge_with_fallback(
    primary_client: OpenAICompatClient,
    fallback_client: OpenAICompatClient,
    *,
    primary_model: str,
    fallback_model: str,
    question: str,
    gold: str,
    pred: str,
    primary_max_attempts: int = 30,
    fallback_max_attempts: int = 30,
    retry_backoff_sec: float = 2.0,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    primary = await judge_with_retries(
        primary_client,
        judge_model=primary_model,
        question=question,
        gold=gold,
        pred=pred,
        max_attempts=primary_max_attempts,
        retry_backoff_sec=retry_backoff_sec,
        max_tokens=max_tokens,
    )
    primary_data = primary.to_dict()
    if primary.reason != "judge_failed_after_retries":
        return {
            **primary_data,
            "judge_model": primary_model,
            "fallback_used": False,
            "primary": primary_data,
            "fallback": None,
        }

    fallback = await judge_with_retries(
        fallback_client,
        judge_model=fallback_model,
        question=question,
        gold=gold,
        pred=pred,
        max_attempts=fallback_max_attempts,
        retry_backoff_sec=retry_backoff_sec,
        max_tokens=max_tokens,
    )
    fallback_data = fallback.to_dict()
    if fallback.reason == "judge_failed_after_retries":
        fallback_data["reason"] = "judge_failed_after_fallback"
    return {
        **fallback_data,
        "judge_model": fallback_model,
        "fallback_used": True,
        "primary": primary_data,
        "fallback": fallback_data,
    }


def parse_binary_judge_raw(text: str) -> int | None:
    text = (text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:text|json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    if text in {"0", "1"}:
        return int(text)
    match = re.search(r"\b([01])\b", text)
    if match:
        return int(match.group(1))
    return None


def _shorten(text: str, max_chars: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."
