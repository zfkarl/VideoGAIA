from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agent_loop.data import VideoGAIASample as AgentSample
from .io_utils import read_jsonl, safe_slug


@dataclass(frozen=True)
class VideoGAIASample:
    line_index: int
    sample_id: str
    question: str
    answer: str
    video_path: str
    category: str
    difficulty: str
    raw: dict[str, Any]

    @property
    def key(self) -> str:
        return f"{self.line_index:06d}:{self.sample_id}"

    @property
    def artifact_stem(self) -> str:
        return safe_slug(f"{self.line_index:06d}_{self.sample_id}")

    def to_agent_sample(self) -> AgentSample:
        return AgentSample(
            index=self.line_index,
            question=self.question,
            answer=self.answer,
            video_path=self.video_path,
        )


def load_samples(
    jsonl_path: str | Path,
    *,
    limit: int | None = None,
    sample_ids: set[str] | None = None,
) -> list[VideoGAIASample]:
    """Load VideoGAIA records and resolve video paths relative to the JSONL."""

    input_path = Path(jsonl_path).expanduser().resolve()
    rows = read_jsonl(input_path)
    samples: list[VideoGAIASample] = []
    for line_index, row in enumerate(rows):
        sample_id = str(row.get("sample_id") or "").strip()
        if sample_ids is not None and sample_id not in sample_ids:
            continue
        question = str(row.get("question_en") or "").strip()
        answer = str(row.get("answer") or "").strip()
        video = row.get("video") if isinstance(row.get("video"), dict) else {}
        raw_video_path = str(video.get("local_path") or "").strip()
        video_path = Path(raw_video_path).expanduser()
        if raw_video_path and not video_path.is_absolute():
            video_path = input_path.parent / video_path
        samples.append(
            VideoGAIASample(
                line_index=line_index,
                sample_id=sample_id,
                question=question,
                answer=answer,
                video_path=str(video_path.resolve()) if raw_video_path else "",
                category=str(row.get("category") or "Unknown").strip() or "Unknown",
                difficulty=str(row.get("difficulty") or "Unknown").strip() or "Unknown",
                raw=row,
            )
        )
        if limit is not None and len(samples) >= limit:
            break
    return samples


def validate_samples(samples: list[VideoGAIASample]) -> dict[str, Any]:
    ids = [sample.sample_id for sample in samples]
    return {
        "num_samples": len(samples),
        "unique_sample_ids": len(set(ids)),
        "duplicate_sample_ids": sorted(
            sample_id for sample_id, count in Counter(ids).items() if sample_id and count > 1
        ),
        "missing_sample_id": sum(not sample.sample_id for sample in samples),
        "missing_question_en": sum(not sample.question for sample in samples),
        "missing_answer": sum(not sample.answer for sample in samples),
        "missing_video_path": sum(not sample.video_path for sample in samples),
        "missing_video": sum(
            bool(sample.video_path) and not Path(sample.video_path).is_file()
            for sample in samples
        ),
        "categories": dict(Counter(sample.category for sample in samples)),
        "difficulties": dict(Counter(sample.difficulty for sample in samples)),
    }
