from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentConfig:
    """Runtime configuration shared by the agent and its tools."""

    base_url: str
    api_key: str
    model: str
    serper_api_key: str
    serper_search_url: str = "https://google.serper.dev/search"
    jina_api_key: str = ""
    jina_reader_url: str = "https://r.jinaai.cn"
    max_frames: int = 20
    max_steps: int = 40
    request_timeout: int = 600
    frame_max_side: int = 1280
    frame_jpeg_quality: int = 85
    enable_thinking: bool | None = None
