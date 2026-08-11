from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepRecord:
    step: int
    action: dict[str, Any]
    memory: str
    observation_summary: str
    raw_response: str
    tool_success: bool | None = None
    tool_error: str = ""
    tool_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentTrace:
    sample_index: int
    question: str
    prediction: str = ""
    steps: list[StepRecord] = field(default_factory=list)
    conversation: list[dict[str, Any]] = field(default_factory=list)
    initial_video: dict[str, Any] = field(default_factory=dict)
    status: str = "running"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_index": self.sample_index,
            "question": self.question,
            "prediction": self.prediction,
            "status": self.status,
            "error": self.error,
            "initial_video": self.initial_video,
            "conversation": self.conversation,
            "steps": [
                {
                    "step": s.step,
                    "action": s.action,
                    "memory": s.memory,
                    "observation_summary": s.observation_summary,
                    "raw_response": s.raw_response,
                    "tool_success": s.tool_success,
                    "tool_error": s.tool_error,
                    "tool_metrics": s.tool_metrics,
                }
                for s in self.steps
            ],
        }
