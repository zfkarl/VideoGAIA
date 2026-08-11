from __future__ import annotations

import asyncio
import logging
from typing import Any

from openai import AsyncOpenAI


LOGGER = logging.getLogger(__name__)


class EmptyResponseError(RuntimeError):
    pass


class OpenAICompatClient:
    """Small OpenAI-compatible async client used for the judge retry loop."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout: int = 600,
        enable_thinking: bool | None = None,
        sdk_max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ValueError("Missing API key")
        if not base_url:
            raise ValueError("Missing base_url")
        self.model = model
        self.timeout = timeout
        self.enable_thinking = enable_thinking
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max(0, sdk_max_retries),
        )
        self._use_max_completion_tokens: set[str] = set()
        self._use_default_temperature: set[str] = set()
        self._use_temperature_one: set[str] = set()

    async def chat_once(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        allow_empty: bool = False,
    ) -> str:
        model_name = model or self.model
        kwargs: dict[str, Any] = {"model": model_name, "messages": messages}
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

        while True:
            try:
                resp = await asyncio.wait_for(self.client.chat.completions.create(**kwargs), timeout=self.timeout)
                text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
                if not text and not allow_empty:
                    raise EmptyResponseError("LLM returned empty response")
                return text
            except Exception as exc:
                if _needs_max_completion_tokens(exc) and "max_tokens" in kwargs:
                    LOGGER.warning("Judge parameter fallback: model=%s max_tokens -> max_completion_tokens", model_name)
                    self._use_max_completion_tokens.add(model_name)
                    kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
                    continue
                if _needs_default_temperature(exc) and "temperature" in kwargs:
                    LOGGER.warning("Judge parameter fallback: model=%s dropping temperature", model_name)
                    self._use_default_temperature.add(model_name)
                    kwargs.pop("temperature", None)
                    continue
                if _needs_temperature_one(exc) and "temperature" in kwargs:
                    LOGGER.warning("Judge parameter fallback: model=%s temperature -> 1.0", model_name)
                    self._use_temperature_one.add(model_name)
                    kwargs["temperature"] = 1.0
                    continue
                raise

    async def text(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return await self.chat_once(messages, **kwargs)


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
