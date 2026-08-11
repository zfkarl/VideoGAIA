from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import AgentConfig
from .llm_client import OpenAICompatibleClient
from .media import image_to_content_part, prepare_image_for_llm, sample_video_frames, uniform_sample


LOGGER = logging.getLogger(__name__)


class Tool(Protocol):
    name: str
    description: str
    parameters: dict[str, Any]

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        ...


def tool_schema(tool: Tool) -> str:
    return f"### {tool.name}\nDescription: {tool.description}\nParameters: {json.dumps(tool.parameters, ensure_ascii=False, indent=2)}"


@dataclass
class WebSearchTool:
    config: AgentConfig
    name: str = "WebSearchAction"
    description: str = "Search the web using Serper and return top snippets with URLs."
    parameters: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.parameters = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "default": 5},
                "gl": {"type": "string", "default": "us"},
                "hl": {"type": "string", "default": "en"},
            },
            "required": ["query"],
            "additionalProperties": False,
        }

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        query = str(kwargs.get("query", "")).strip()
        k = int(kwargs.get("k", 5))
        if not query:
            return _error("query is required")
        if not self.config.serper_api_key:
            return _error("SERPER_API_KEY is missing")

        def _request() -> dict[str, Any]:
            req = urllib.request.Request(
                self.config.serper_search_url,
                data=json.dumps({"q": query, "num": k, "gl": kwargs.get("gl", "us"), "hl": kwargs.get("hl", "en")}).encode("utf-8"),
                headers={"X-API-KEY": self.config.serper_api_key, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            LOGGER.info("Tool start: %s query=%s k=%s", self.name, _shorten(query, 200), k)
            data = await asyncio.to_thread(_request)
            results = []
            if isinstance(data.get("answerBox"), dict):
                ans = data["answerBox"]
                if ans.get("answer") or ans.get("snippet"):
                    results.append({"title": ans.get("title", "answerBox"), "url": ans.get("link", ""), "snippet": ans.get("answer") or ans.get("snippet")})
            for item in data.get("organic", [])[:k]:
                results.append({"title": item.get("title", ""), "url": item.get("link", ""), "snippet": item.get("snippet", "")})
            observation = {"success": True, "output": results, "error": None, "metrics": {"count": len(results)}}
            LOGGER.info("Tool finish: %s success=True count=%s", self.name, len(results))
            return observation
        except Exception as exc:
            LOGGER.warning("Tool finish: %s success=False error=%s", self.name, _shorten(str(exc), 500))
            return _error(str(exc))


@dataclass
class ExtractUrlTool:
    config: AgentConfig
    name: str = "ExtractUrlContentAction"
    description: str = "Fetch and extract readable web page content using Jina Reader."
    parameters: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.parameters = {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "browse_query": {"type": "string"},
            },
            "required": ["url", "browse_query"],
            "additionalProperties": False,
        }

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        url = str(kwargs.get("url", "")).strip()
        browse_query = str(kwargs.get("browse_query", "")).strip()
        if not url:
            return _error("url is required")
        if not self.config.jina_api_key:
            return _error("JINA_API_KEY is missing")

        def _request() -> str:
            reader_url = self.config.jina_reader_url.rstrip("/") + "/" + _quote_reader_target_url(url)
            req = urllib.request.Request(
                reader_url,
                headers={
                    "Authorization": f"Bearer {self.config.jina_api_key}",
                    "Accept": "text/plain",
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125 Safari/537.36",
                },
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode("utf-8", errors="replace")

        try:
            LOGGER.info("Tool start: %s url=%s browse_query=%s", self.name, url, _shorten(browse_query, 200))
            text = await asyncio.to_thread(_request)
            observation = {
                "success": True,
                "output": {"url": url, "browse_query": browse_query, "content": text[:30000]},
                "error": None,
                "metrics": {"chars": len(text)},
            }
            LOGGER.info("Tool finish: %s success=True chars=%s", self.name, len(text))
            return observation
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            LOGGER.warning("Tool finish: %s success=False http=%s body=%s", self.name, exc.code, _shorten(body, 500))
            return _error(f"HTTP {exc.code}: {body}")
        except Exception as exc:
            LOGGER.warning("Tool finish: %s success=False error=%s", self.name, _shorten(str(exc), 500))
            return _error(str(exc))


@dataclass
class VideoAnalysisTool:
    llm: OpenAICompatibleClient
    config: AgentConfig
    work_dir: str
    name: str = "VideoAnalysisAction"
    description: str = "Analyze a specific video segment visually only by sampling frames from the provided mp4 at runtime. Audio is intentionally unsupported. Use start_time/end_time in seconds to inspect a finer segment when the coarse initial frames are insufficient."
    parameters: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.parameters = {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "video_path": {"type": "string"},
                "max_frames": {"type": "integer", "default": self.config.max_frames},
                "start_time": {"type": "number", "default": 0},
                "end_time": {"type": "number"},
            },
            "required": ["query", "video_path"],
            "additionalProperties": False,
        }

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        query = str(kwargs.get("query", "")).strip()
        video_path = str(kwargs.get("video_path", "")).strip()
        max_frames = min(_int_or_default(kwargs.get("max_frames"), self.config.max_frames), self.config.max_frames)
        max_frames = max(max_frames, 1)
        start_time = _float_or_default(kwargs.get("start_time"), 0.0)
        end_time = _optional_float(kwargs.get("end_time"))
        if not query or not video_path:
            return _error("query and video_path are required")

        LOGGER.info(
            "Tool start: %s video=%s query=%s max_frames=%s start_time=%.3f end_time=%s mode=sample_mp4_frames",
            self.name,
            video_path,
            _shorten(query, 200),
            max_frames,
            start_time,
            "video_end" if end_time is None else f"{end_time:.3f}",
        )

        frame_dir = Path(self.work_dir) / "sampled_frames" / _window_dir_name(Path(video_path).stem, start_time, end_time)
        if Path(video_path).exists():
            sample = sample_video_frames(video_path, frame_dir, max_frames=max_frames, start_time=start_time, end_time=end_time)
        else:
            sample = sample_video_frames(video_path, frame_dir, max_frames=0)
        if not sample.paths:
            error = f"no frames sampled from mp4 for requested window start_time={start_time}, end_time={end_time}"
            LOGGER.warning("Tool finish: %s success=False error=%s", self.name, error)
            return _error(error)
        timestamp_by_path = dict(zip(sample.paths, sample.timestamps))
        retry_errors: list[str] = []
        for frame_count in _frame_retry_counts(len(sample.paths)):
            attempt_frames = uniform_sample(sample.paths, frame_count)
            attempt_timestamps = [timestamp_by_path[path] for path in attempt_frames if path in timestamp_by_path]
            prepared_frame_dir = Path(self.work_dir) / "llm_frames" / _window_dir_name(Path(video_path).stem, sample.start_time, sample.end_time)
            prepared_frames = [
                prepare_image_for_llm(
                    path,
                    prepared_frame_dir,
                    max_side=self.config.frame_max_side,
                    jpeg_quality=self.config.frame_jpeg_quality,
                )
                for path in attempt_frames
            ]
            total_bytes = sum(Path(path).stat().st_size for path in prepared_frames if Path(path).exists())
            try:
                LOGGER.info(
                    "VideoAnalysis frame attempt: requested_frames=%s prepared_frames=%s total_mb=%.2f max_side=%s quality=%s window=%.3f-%.3f timestamps=%s",
                    frame_count,
                    len(prepared_frames),
                    total_bytes / 1024 / 1024,
                    self.config.frame_max_side,
                    self.config.frame_jpeg_quality,
                    sample.start_time,
                    sample.end_time,
                    [round(ts, 3) for ts in attempt_timestamps],
                )
                content: list[dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": (
                            f"The following {len(attempt_frames)} frames are sampled in temporal order "
                            f"from {sample.start_time:.2f}s to {sample.end_time:.2f}s of a {sample.duration:.2f}s video. "
                            f"Frame timestamps in seconds: {[round(ts, 2) for ts in attempt_timestamps]}.\n"
                            f"{query}\nAnalyze visual content only. Do not infer from audio."
                        ),
                    }
                ]
                content.extend(image_to_content_part(path) for path in prepared_frames)
                output = await self.llm.multimodal(content, temperature=0.0, max_tokens=1800)
                LOGGER.info("Tool finish: %s success=True mode=sampled_frames frames=%s output=%s", self.name, len(prepared_frames), _shorten(output, 500))
                return {
                    "success": True,
                    "output": output,
                    "error": None,
                    "metrics": {
                        "mode": "sampled_frames",
                        "frames": len(attempt_frames),
                        "attempt_timestamps": [round(ts, 3) for ts in attempt_timestamps],
                        "prepared_frame_bytes": total_bytes,
                        "frame_max_side": self.config.frame_max_side,
                        "frame_jpeg_quality": self.config.frame_jpeg_quality,
                        "available_frames": len(sample.paths),
                        "sample": sample.to_metrics(),
                        "retry_errors": retry_errors,
                    },
                }
            except Exception as exc:
                retry_errors.append(f"{len(attempt_frames)} frames: {exc}")
                if not _is_request_too_large(exc):
                    LOGGER.warning("VideoAnalysis frame attempt failed without size retry: %s", _shorten(str(exc), 500))
                    break
                LOGGER.warning("VideoAnalysis frame attempt too large, retrying fewer frames: frames=%s error=%s", len(attempt_frames), _shorten(str(exc), 500))
        error = "; ".join(retry_errors) if retry_errors else "no frames sampled from mp4"
        LOGGER.warning("Tool finish: %s success=False error=%s", self.name, _shorten(error, 500))
        return _error(error)


def _error(message: str) -> dict[str, Any]:
    return {"success": False, "output": None, "error": message, "metrics": {}}


def _quote_reader_target_url(url: str) -> str:
    return urllib.parse.quote(url, safe=":/?&=#%.-_~")


def _frame_retry_counts(num_frames: int) -> list[int]:
    candidates = [num_frames, 12, 8, 4, 2, 1]
    out: list[int] = []
    for value in candidates:
        value = min(value, num_frames)
        if value > 0 and value not in out:
            out.append(value)
    return out


def _is_request_too_large(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "request body length exceed" in text
        or "request too large" in text
        or "payload too large" in text
        or "content length" in text
        or "413" in text
    )


def _shorten(text: str, max_chars: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _float_or_default(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int_or_default(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _window_dir_name(stem: str, start_time: float, end_time: float | None) -> str:
    start = f"{max(start_time, 0.0):.2f}".replace(".", "p")
    end = "end" if end_time is None else f"{max(end_time, 0.0):.2f}".replace(".", "p")
    return f"{stem}_{start}_{end}"
