from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .agent_loop.agent import ReActVideoAgent
from .agent_loop.config import AgentConfig
from .agent_loop.llm_client import OpenAICompatibleClient
from .agent_loop.tools import ExtractUrlTool, VideoAnalysisTool, WebSearchTool
from .data import VideoGAIASample
from .io_utils import append_jsonl, safe_slug, write_json
from .judge import judge_with_fallback
from .openai_compat import OpenAICompatClient


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalSettings:
    input_jsonl: str
    output_dir: str
    models: list[str]
    judge_primary_model: str = "gpt-5.5"
    judge_fallback_model: str = "deepseek-v4-pro"
    concurrency_per_model: int = 5
    model_max_attempts: int = 30
    judge_primary_max_attempts: int = 30
    judge_fallback_max_attempts: int = 30
    judge_retry_backoff_sec: float = 2.0
    request_timeout: int = 600
    max_frames: int = 20
    max_steps: int = 40
    frame_max_side: int = 1280
    frame_jpeg_quality: int = 85
    enable_thinking: bool | None = None
    keep_generated_frames: bool = False
    skip_preflight: bool = False
    base_url: str = ""
    api_key: str = ""
    judge_base_url: str = ""
    judge_api_key: str = ""
    fallback_judge_base_url: str = ""
    fallback_judge_api_key: str = ""
    serper_api_key: str = ""
    serper_search_url: str = "https://google.serper.dev/search"
    jina_api_key: str = ""
    jina_reader_url: str = "https://r.jinaai.cn"


class VideoGAIAEvaluator:
    """Evaluate one or more models with the VideoGAIA ReAct agent loop."""

    def __init__(self, settings: EvalSettings, samples: list[VideoGAIASample]) -> None:
        self.settings = settings
        self.samples = samples
        self.output_dir = Path(settings.output_dir)
        self.artifacts_dir = self.output_dir / "artifacts"
        self.results_path = self.output_dir / "results.jsonl"
        self.summary_path = self.output_dir / "summary.json"
        self.summary_md_path = self.output_dir / "summary.md"
        self.preflight_path = self.output_dir / "preflight.json"
        self._write_lock = asyncio.Lock()
        self.model_clients: dict[str, OpenAICompatibleClient] = {}
        self.primary_judge_client: OpenAICompatClient | None = None
        self.fallback_judge_client: OpenAICompatClient | None = None
        self.model_states: dict[str, dict[str, Any]] = {}

    async def run(self) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._validate_runtime_config()
        results = load_results(self.results_path)
        self._make_clients()

        LOGGER.info(
            "Starting VideoGAIA evaluation: samples=%s models=%s concurrency_per_model=%s "
            "model_max_attempts=%s judges=%s->%s",
            len(self.samples),
            self.settings.models,
            self.settings.concurrency_per_model,
            self.settings.model_max_attempts,
            self.settings.judge_primary_model,
            self.settings.judge_fallback_model,
        )
        if self.settings.skip_preflight:
            self.model_states = {
                model: {"status": "ready", "preflight_skipped": True, "checked_at": now_iso()}
                for model in self.settings.models
            }
        else:
            self.model_states = await self._preflight_models()
        write_json(self.preflight_path, self.model_states)
        self._write_summaries(results)

        active_models = [
            model
            for model in self.settings.models
            if self.model_states.get(model, {}).get("status") == "ready"
        ]
        blocked_models = [model for model in self.settings.models if model not in active_models]
        if blocked_models:
            LOGGER.error("Models blocked by preflight: %s", blocked_models)
        if not active_models:
            raise RuntimeError("No evaluation model passed preflight.")

        async def run_model(model: str) -> None:
            semaphore = asyncio.Semaphore(max(1, self.settings.concurrency_per_model))

            async def run_one_with_limit(sample: VideoGAIASample) -> None:
                key = (model, sample.key)
                if key in results:
                    return
                async with semaphore:
                    result = await self._run_one(sample, model)
                    async with self._write_lock:
                        append_jsonl(self.results_path, result)
                        results[key] = result
                        self._write_summaries(results)

            tasks = [
                asyncio.create_task(run_one_with_limit(sample))
                for sample in self.samples
                if (model, sample.key) not in results
            ]
            LOGGER.info(
                "Model schedule: model=%s completed=%s pending=%s concurrency=%s",
                model,
                len(self.samples) - len(tasks),
                len(tasks),
                self.settings.concurrency_per_model,
            )
            try:
                for task in asyncio.as_completed(tasks):
                    await task
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

        model_tasks = [asyncio.create_task(run_model(model)) for model in active_models]
        try:
            await asyncio.gather(*model_tasks)
        except BaseException:
            LOGGER.warning("Evaluation interrupted; cancelling unfinished model tasks")
            for task in model_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*model_tasks, return_exceptions=True)
            raise

        summary = self._write_summaries(results)
        LOGGER.info("VideoGAIA evaluation finished: %s", json.dumps(summary, ensure_ascii=False))
        return summary

    def rebuild_outputs(self) -> dict[str, Any]:
        return self._write_summaries(load_results(self.results_path))

    async def _preflight_models(self) -> dict[str, dict[str, Any]]:
        async def check(model: str) -> tuple[str, dict[str, Any]]:
            started = time.time()
            try:
                response = await self.model_clients[model].text(
                    "Reply with exactly OK.",
                    max_tokens=256,
                    temperature=0.0,
                )
                return model, {
                    "status": "ready",
                    "response": response[:100],
                    "checked_at": now_iso(),
                    "duration_sec": round(time.time() - started, 3),
                }
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Model preflight failed: model=%s", model)
                return model, {
                    "status": "blocked",
                    "error": f"{type(exc).__name__}: {exc}",
                    "checked_at": now_iso(),
                    "duration_sec": round(time.time() - started, 3),
                }

        pairs = await asyncio.gather(*(check(model) for model in self.settings.models))
        return dict(pairs)

    async def _run_one(self, sample: VideoGAIASample, model: str) -> dict[str, Any]:
        started = time.time()
        started_at = now_iso()
        sample_dir = self.artifacts_dir / safe_slug(model) / sample.artifact_stem
        sample_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info(
            "Sample start: model=%s key=%s question=%s",
            model,
            sample.key,
            _shorten(sample.question, 300),
        )

        llm = self.model_clients[model]
        config = self._make_agent_config(model)
        tools = [
            WebSearchTool(config),
            ExtractUrlTool(config),
            VideoAnalysisTool(llm, config, str(sample_dir)),
        ]
        agent = ReActVideoAgent(llm=llm, config=config, tools=tools)
        trace = None
        prediction = ""
        inference_error = ""
        try:
            trace = await agent.run_sample(sample.to_agent_sample(), work_dir=str(sample_dir))
            prediction = str(trace.prediction or "").strip()
            if trace.status in {"error", "empty_response"}:
                inference_error = str(trace.error or trace.status)
        except Exception as exc:  # noqa: BLE001
            inference_error = f"agent_failed: {type(exc).__name__}: {exc}"
            LOGGER.exception("Agent inference failed: model=%s key=%s", model, sample.key)
        trace_data = trace.to_dict() if trace is not None else None

        inference = {
            "sample_key": sample.key,
            "line_index": sample.line_index,
            "sample_id": sample.sample_id,
            "model": model,
            "mode": "react",
            "question": sample.question,
            "ground_truth": sample.answer,
            "prediction": prediction,
            "trace": trace_data,
            "sample": {
                "video_path": sample.video_path,
                "category": sample.category,
                "difficulty": sample.difficulty,
            },
            "inference_error": inference_error,
            "started_at": started_at,
        }
        inference_path = sample_dir / "inference.json"
        write_json(inference_path, inference)

        if inference_error:
            judge: dict[str, Any] = {
                "correct": False,
                "score": 0.0,
                "raw": "",
                "attempts": 0,
                "reason": inference_error,
                "error": "",
                "judge_model": None,
                "fallback_used": False,
                "primary": None,
                "fallback": None,
            }
        else:
            assert self.primary_judge_client is not None
            assert self.fallback_judge_client is not None
            judge = await judge_with_fallback(
                self.primary_judge_client,
                self.fallback_judge_client,
                primary_model=self.settings.judge_primary_model,
                fallback_model=self.settings.judge_fallback_model,
                question=sample.question,
                gold=sample.answer,
                pred=prediction,
                primary_max_attempts=self.settings.judge_primary_max_attempts,
                fallback_max_attempts=self.settings.judge_fallback_max_attempts,
                retry_backoff_sec=self.settings.judge_retry_backoff_sec,
                max_tokens=1024,
            )

        result = {
            "type": "benchmark_result",
            "sample_key": sample.key,
            "line_index": sample.line_index,
            "sample_id": sample.sample_id,
            "model": model,
            "mode": "react",
            "question": sample.question,
            "ground_truth": sample.answer,
            "prediction": prediction,
            "category": sample.category,
            "difficulty": sample.difficulty,
            "correct": bool(judge.get("correct", False)),
            "score": float(judge.get("score", 0.0)),
            "judge": judge,
            "trace_status": trace_data.get("status") if trace_data else "error",
            "num_steps": len(trace_data.get("steps") or []) if trace_data else 0,
            "inference_error": inference_error,
            "artifact_dir": str(sample_dir),
            "inference_json": str(inference_path),
            "result_json": str(sample_dir / "result.json"),
            "started_at": started_at,
            "finished_at": now_iso(),
            "duration_sec": round(time.time() - started, 3),
        }
        write_json(sample_dir / "result.json", result)
        if not self.settings.keep_generated_frames:
            cleanup_generated_media(sample_dir)
        LOGGER.info(
            "Sample finish: model=%s key=%s correct=%s judge=%s fallback=%s prediction=%s",
            model,
            sample.key,
            result["correct"],
            judge.get("judge_model"),
            judge.get("fallback_used"),
            _shorten(prediction, 300),
        )
        return result

    def _make_clients(self) -> None:
        self.model_clients = {
            model: OpenAICompatibleClient(
                api_key=self.settings.api_key,
                base_url=self.settings.base_url,
                model=model,
                timeout=self.settings.request_timeout,
                enable_thinking=self.settings.enable_thinking,
                max_attempts=self.settings.model_max_attempts,
                sdk_max_retries=0,
            )
            for model in self.settings.models
        }
        self.primary_judge_client = OpenAICompatClient(
            api_key=self.settings.judge_api_key,
            base_url=self.settings.judge_base_url,
            model=self.settings.judge_primary_model,
            timeout=self.settings.request_timeout,
            sdk_max_retries=0,
        )
        self.fallback_judge_client = OpenAICompatClient(
            api_key=self.settings.fallback_judge_api_key,
            base_url=self.settings.fallback_judge_base_url,
            model=self.settings.judge_fallback_model,
            timeout=self.settings.request_timeout,
            sdk_max_retries=0,
        )

    def _make_agent_config(self, model: str) -> AgentConfig:
        return AgentConfig(
            base_url=self.settings.base_url,
            api_key=self.settings.api_key,
            model=model,
            serper_api_key=self.settings.serper_api_key,
            serper_search_url=self.settings.serper_search_url,
            jina_api_key=self.settings.jina_api_key,
            jina_reader_url=self.settings.jina_reader_url,
            max_frames=self.settings.max_frames,
            max_steps=self.settings.max_steps,
            request_timeout=self.settings.request_timeout,
            frame_max_side=self.settings.frame_max_side,
            frame_jpeg_quality=self.settings.frame_jpeg_quality,
            enable_thinking=self.settings.enable_thinking,
        )

    def _write_summaries(
        self,
        results: dict[tuple[str, str], dict[str, Any]],
    ) -> dict[str, Any]:
        summary = summarize_results(
            self.samples,
            self.settings.models,
            results,
            model_states=self.model_states,
            settings=self.settings,
        )
        write_json(self.summary_path, summary)
        tmp = self.summary_md_path.with_name(f".{self.summary_md_path.name}.tmp")
        tmp.write_text(render_summary_markdown(summary), encoding="utf-8")
        tmp.replace(self.summary_md_path)
        return summary

    def _validate_runtime_config(self) -> None:
        missing = [
            name
            for name in (
                "base_url",
                "api_key",
                "judge_base_url",
                "judge_api_key",
                "fallback_judge_base_url",
                "fallback_judge_api_key",
                "serper_api_key",
                "jina_api_key",
            )
            if not getattr(self.settings, name)
        ]
        if missing:
            raise ValueError(f"Missing runtime configuration: {', '.join(missing)}")
        if not self.settings.models:
            raise ValueError("At least one evaluation model is required.")
        if self.settings.concurrency_per_model < 1:
            raise ValueError("concurrency_per_model must be at least 1")


def settings_from_environment(**kwargs: Any) -> EvalSettings:
    base_url = _first_env("VIDEOGAIA_API_BASE_URL", "OPENAI_BASE_URL")
    api_key = _first_env("VIDEOGAIA_API_KEY", "OPENAI_API_KEY")
    judge_base_url = _first_env(
        "VIDEOGAIA_JUDGE_API_BASE_URL",
        "JUDGE_OPENAI_BASE_URL",
    ) or base_url
    judge_api_key = _first_env(
        "VIDEOGAIA_JUDGE_API_KEY",
        "JUDGE_OPENAI_API_KEY",
    ) or api_key
    fallback_base_url = _first_env("VIDEOGAIA_FALLBACK_JUDGE_API_BASE_URL") or judge_base_url
    fallback_api_key = _first_env("VIDEOGAIA_FALLBACK_JUDGE_API_KEY") or judge_api_key
    return EvalSettings(
        **kwargs,
        base_url=base_url,
        api_key=api_key,
        judge_base_url=judge_base_url,
        judge_api_key=judge_api_key,
        fallback_judge_base_url=fallback_base_url,
        fallback_judge_api_key=fallback_api_key,
        serper_api_key=os.getenv("SERPER_API_KEY", ""),
        serper_search_url=os.getenv("SERPER_SEARCH_URL", "https://google.serper.dev/search"),
        jina_api_key=os.getenv("JINA_API_KEY", ""),
        jina_reader_url=os.getenv("JINA_READER_URL", "https://r.jinaai.cn"),
    )


def load_results(path: str | Path) -> dict[tuple[str, str], dict[str, Any]]:
    results: dict[tuple[str, str], dict[str, Any]] = {}
    result_path = Path(path)
    if not result_path.exists():
        return results
    with result_path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                LOGGER.warning("Ignoring malformed result line: path=%s line=%s", result_path, line_no)
                continue
            model = str(row.get("model") or "")
            sample_key = str(row.get("sample_key") or "")
            if model and sample_key:
                results[(model, sample_key)] = row
    return results


def summarize_results(
    samples: list[VideoGAIASample],
    models: list[str],
    results: dict[tuple[str, str], dict[str, Any]],
    *,
    model_states: dict[str, dict[str, Any]] | None = None,
    settings: EvalSettings | None = None,
) -> dict[str, Any]:
    categories = sorted({sample.category for sample in samples})
    difficulties = sorted({sample.difficulty for sample in samples})
    model_states = model_states or {}
    model_summaries: dict[str, Any] = {}

    for model in models:
        rows = [
            results[(model, sample.key)]
            for sample in samples
            if (model, sample.key) in results
        ]
        overall = _accuracy_bucket(rows, len(samples))
        by_category = {
            category: _accuracy_bucket(
                [row for row in rows if str(row.get("category")) == category],
                sum(sample.category == category for sample in samples),
            )
            for category in categories
        }
        by_difficulty = {
            difficulty: _accuracy_bucket(
                [row for row in rows if str(row.get("difficulty")) == difficulty],
                sum(sample.difficulty == difficulty for sample in samples),
            )
            for difficulty in difficulties
        }
        state = model_states.get(model, {})
        if state.get("status") == "blocked":
            status = "blocked"
        elif overall["completed"] == len(samples):
            status = "finished"
        elif overall["completed"]:
            status = "running"
        else:
            status = "pending"
        model_summaries[model] = {
            "status": status,
            "preflight": state,
            "overall": overall,
            "by_category": by_category,
            "by_difficulty": by_difficulty,
            "trace_status": dict(Counter(str(row.get("trace_status") or "unknown") for row in rows)),
            "num_inference_errors": sum(bool(row.get("inference_error")) for row in rows),
            "num_judge_fallbacks": sum(bool((row.get("judge") or {}).get("fallback_used")) for row in rows),
            "num_judge_failures": sum(
                str((row.get("judge") or {}).get("reason") or "") == "judge_failed_after_fallback"
                for row in rows
            ),
            "avg_steps": (
                sum(int(row.get("num_steps") or 0) for row in rows) / len(rows)
                if rows
                else 0.0
            ),
            "avg_duration_sec": (
                sum(float(row.get("duration_sec") or 0.0) for row in rows) / len(rows)
                if rows
                else 0.0
            ),
        }

    return {
        "input_jsonl": settings.input_jsonl if settings else "",
        "output_dir": settings.output_dir if settings else "",
        "mode": "react",
        "num_samples": len(samples),
        "models": model_summaries,
        "concurrency_per_model": settings.concurrency_per_model if settings else None,
        "judge_primary_model": settings.judge_primary_model if settings else None,
        "judge_fallback_model": settings.judge_fallback_model if settings else None,
        "question_field": "question_en",
        "finished": bool(model_summaries) and all(
            item["status"] == "finished" for item in model_summaries.values()
        ),
        "updated_at": now_iso(),
    }


def render_summary_markdown(summary: dict[str, Any]) -> str:
    models = list((summary.get("models") or {}).keys())
    lines = [
        "# VideoGAIA Evaluation",
        "",
        f"- Samples: {summary.get('num_samples', 0)}",
        "- Mode: `react`",
        "- Question field: `question_en`",
        f"- Concurrency per model: {summary.get('concurrency_per_model', 0)}",
        f"- Judge: `{summary.get('judge_primary_model')}` with fallback to `{summary.get('judge_fallback_model')}`",
        "",
        "## Overall Accuracy",
        "",
        "| Model | Status | Correct / Completed / Total | Accuracy | Judge fallbacks | Inference errors |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for model in models:
        item = summary["models"][model]
        overall = item["overall"]
        lines.append(
            f"| {model} | {item['status']} | {overall['correct']} / {overall['completed']} / {overall['total']} "
            f"| {overall['accuracy_percent']:.2f}% | {item['num_judge_fallbacks']} | {item['num_inference_errors']} |"
        )

    for heading, key in (("Category Accuracy", "by_category"), ("Difficulty Accuracy", "by_difficulty")):
        dimensions = sorted(
            {
                dimension
                for model in models
                for dimension in summary["models"][model].get(key, {})
            }
        )
        lines.extend(["", f"## {heading}", ""])
        lines.append("| Group | " + " | ".join(models) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in models) + " |")
        for dimension in dimensions:
            cells = []
            for model in models:
                bucket = summary["models"][model][key][dimension]
                cells.append(
                    f"{bucket['correct']}/{bucket['completed']} ({bucket['accuracy_percent']:.2f}%)"
                )
            lines.append(f"| {dimension} | " + " | ".join(cells) + " |")
    lines.extend(["", f"Updated: {summary.get('updated_at', '')}", ""])
    return "\n".join(lines)


def cleanup_generated_media(sample_dir: str | Path) -> None:
    for dirname in (
        "initial_sampled_frames",
        "initial_llm_frames",
        "sampled_frames",
        "llm_frames",
    ):
        path = Path(sample_dir) / dirname
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)


def _accuracy_bucket(rows: list[dict[str, Any]], total: int) -> dict[str, Any]:
    completed = len(rows)
    correct = sum(bool(row.get("correct")) for row in rows)
    return {
        "total": total,
        "completed": completed,
        "pending": max(0, total - completed),
        "correct": correct,
        "incorrect": completed - correct,
        "accuracy": correct / completed if completed else 0.0,
        "accuracy_percent": 100.0 * correct / completed if completed else 0.0,
    }


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _first_env(*names: str) -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value
    return ""


def _shorten(text: str, max_chars: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."
