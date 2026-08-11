from __future__ import annotations

import asyncio
import logging
from typing import Any

from openai import AsyncOpenAI


LOGGER = logging.getLogger(__name__)
MAX_CHAT_ATTEMPTS = 10


class EmptyResponseError(RuntimeError):
    pass


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: int = 600,
        enable_thinking: bool | None = None,
        max_attempts: int = MAX_CHAT_ATTEMPTS,
        sdk_max_retries: int = 2,
    ):
        if not api_key:
            raise ValueError("Missing API key")
        if not base_url:
            raise ValueError("Missing base_url")
        self.model = model
        self.timeout = timeout
        self.enable_thinking = enable_thinking
        self.max_attempts = max(1, max_attempts)
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max(0, sdk_max_retries),
        )
        self._use_max_completion_tokens: set[str] = set()
        self._use_default_temperature: set[str] = set()
        self._use_temperature_one: set[str] = set()

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        allow_empty: bool = False,
    ) -> str:
        model_name = model or self.model
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
        }
        if self.enable_thinking is not None:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}
        use_default_temperature = model_name in self._use_default_temperature or _prefers_default_temperature(model_name)
        use_max_completion_tokens = model_name in self._use_max_completion_tokens or _prefers_max_completion_tokens(model_name)
        if not use_default_temperature:
            kwargs["temperature"] = 1.0 if model_name in self._use_temperature_one or _prefers_temperature_one(model_name) else temperature
        if max_tokens is not None:
            if use_max_completion_tokens:
                kwargs["max_completion_tokens"] = max_tokens
            else:
                kwargs["max_tokens"] = max_tokens
        last_exc: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                LOGGER.info(
                    "LLM request: model=%s attempt=%s messages=%s max_tokens=%s temperature=%s",
                    model_name,
                    attempt + 1,
                    len(messages),
                    kwargs.get("max_tokens") or kwargs.get("max_completion_tokens"),
                    kwargs.get("temperature", "<default>"),
                )
                resp = await asyncio.wait_for(
                    self.client.chat.completions.create(**kwargs),
                    timeout=self.timeout,
                )
                text = (resp.choices[0].message.content or "").strip()
                if not text:
                    if allow_empty:
                        LOGGER.warning("LLM response empty: model=%s allow_empty=True", model_name)
                        return ""
                    raise EmptyResponseError("LLM returned empty response")
                LOGGER.info("LLM response: model=%s chars=%s preview=%s", model_name, len(text), _shorten(text))
                return text
            except Exception as exc:
                last_exc = exc
                if _needs_max_completion_tokens(exc) and "max_tokens" in kwargs:
                    LOGGER.warning("LLM parameter fallback: model=%s max_tokens -> max_completion_tokens (%s)", model_name, _shorten(str(exc), 300))
                    self._use_max_completion_tokens.add(model_name)
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                    continue
                if _needs_default_temperature(exc) and "temperature" in kwargs:
                    LOGGER.warning("LLM parameter fallback: model=%s dropping temperature (%s)", model_name, _shorten(str(exc), 300))
                    self._use_default_temperature.add(model_name)
                    kwargs.pop("temperature", None)
                    continue
                if _needs_temperature_one(exc) and "temperature" in kwargs:
                    LOGGER.warning("LLM parameter fallback: model=%s temperature -> 1.0 (%s)", model_name, _shorten(str(exc), 300))
                    self._use_temperature_one.add(model_name)
                    kwargs["temperature"] = 1.0
                    continue
                if _is_request_too_large(exc):
                    LOGGER.warning("LLM request too large: model=%s (%s)", model_name, _shorten(str(exc), 500))
                    break
                if _is_non_retryable_bad_request(exc):
                    LOGGER.warning("LLM non-retryable request error: model=%s (%s)", model_name, _shorten(str(exc), 500))
                    break
                if attempt < self.max_attempts - 1:
                    LOGGER.warning("LLM call failed, retrying: model=%s attempt=%s error=%s", model_name, attempt + 1, _shorten(str(exc), 500))
                    await asyncio.sleep(2 * (attempt + 1))
        if isinstance(last_exc, EmptyResponseError):
            raise last_exc
        raise RuntimeError(f"LLM call failed: {last_exc}") from last_exc

    async def text(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return await self.chat(messages, **kwargs)

    async def multimodal(self, content: list[dict[str, Any]], *, system: str = "", **kwargs: Any) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        return await self.chat(messages, **kwargs)


def _needs_max_completion_tokens(exc: Exception) -> bool:
    text = str(exc)
    return "Unsupported parameter" in text and "max_tokens" in text and "max_completion_tokens" in text


def _needs_default_temperature(exc: Exception) -> bool:
    text = str(exc)
    return "Unsupported value" in text and "temperature" in text and "Only the default" in text


def _needs_temperature_one(exc: Exception) -> bool:
    text = str(exc).lower()
    return "invalid temperature" in text and "only 1 is allowed" in text


def _prefers_max_completion_tokens(model_name: str) -> bool:
    normalized = model_name.lower()
    return normalized.startswith(("gpt-5", "o1", "o3", "o4"))


def _prefers_default_temperature(model_name: str) -> bool:
    normalized = model_name.lower()
    return normalized.startswith(("gpt-5", "o1", "o3", "o4"))


def _prefers_temperature_one(model_name: str) -> bool:
    normalized = model_name.lower()
    return normalized.startswith("kimi-")


def _is_request_too_large(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "request body length exceed" in text
        or "request too large" in text
        or "payload too large" in text
        or "content length" in text
        or "413" in text
    )


def _is_non_retryable_bad_request(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "model does not exist" in text
        or "invalid_model" in text
        or "unrecognized 'type' field" in text
        or "invalid_argument" in text and "video_url" in text
        or "unsupported" in text and "video_url" in text
        or "assistant" in text and "empty" in text
    )


def _shorten(text: str, max_chars: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."
