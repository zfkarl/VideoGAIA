from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VideoGAIASample:
    index: int
    question: str
    answer: str
    video_path: str
