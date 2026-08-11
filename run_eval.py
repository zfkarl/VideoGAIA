#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from videogaia.data import load_samples, validate_samples  # noqa: E402
from videogaia.evaluator import (  # noqa: E402
    VideoGAIAEvaluator,
    settings_from_environment,
)
from videogaia.io_utils import load_env, redact_secrets, write_json  # noqa: E402


DEFAULT_INPUT = PROJECT_DIR.parent / "videogaia_data" / "videogaia_271.jsonl"
DEFAULT_ENV_FILE = PROJECT_DIR / ".env"


async def main_async() -> int:
    args = parse_args()
    load_env(args.env_file)
    samples = load_samples(
        args.input_jsonl,
        limit=args.limit,
        sample_ids=parse_sample_ids(args.sample_ids),
    )
    validation = validate_samples(samples)
    if args.validate_input_only:
        print(json.dumps(validation, ensure_ascii=False, indent=2))
        return 0
    ensure_valid_input(samples, validation)

    models = parse_models(args.models)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else PROJECT_DIR / "outputs" / f"videogaia_271_{timestamp}"
    )
    log_path = Path(args.log_file) if args.log_file else output_dir / "run.log"
    configure_logging(log_path)

    settings = settings_from_environment(
        input_jsonl=str(Path(args.input_jsonl).expanduser().resolve()),
        output_dir=str(output_dir.expanduser().resolve()),
        models=models,
        judge_primary_model=args.judge_primary_model,
        judge_fallback_model=args.judge_fallback_model,
        concurrency_per_model=args.concurrency_per_model,
        model_max_attempts=args.model_max_attempts,
        judge_primary_max_attempts=args.judge_primary_max_attempts,
        judge_fallback_max_attempts=args.judge_fallback_max_attempts,
        judge_retry_backoff_sec=args.judge_retry_backoff_sec,
        request_timeout=args.timeout,
        max_frames=args.max_frames,
        max_steps=args.max_steps,
        frame_max_side=args.frame_max_side,
        frame_jpeg_quality=args.frame_jpeg_quality,
        enable_thinking=optional_bool(args.enable_thinking),
        keep_generated_frames=args.keep_generated_frames,
        skip_preflight=args.skip_preflight,
    )
    write_run_config(output_dir, args, settings, validation, log_path)
    logging.info("Process id: %s", os.getpid())
    logging.info("Output directory: %s", output_dir)
    logging.info("Models: %s", models)
    logging.info("Selected samples: %s", len(samples))
    logging.info("Question source: question_en")

    evaluator = VideoGAIAEvaluator(settings, samples)
    current_task = asyncio.current_task()
    installed_signals = install_signal_cancellation_handlers(current_task)
    try:
        summary = await evaluator.run()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except asyncio.CancelledError:
        logging.warning("Evaluation interrupted; rebuilding partial summary")
        print(json.dumps(evaluator.rebuild_outputs(), ensure_ascii=False, indent=2))
        return 130
    finally:
        uninstall_signal_handlers(installed_signals)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate OpenAI-compatible multimodal models on VideoGAIA with the ReAct agent loop."
    )
    parser.add_argument("--input-jsonl", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    parser.add_argument(
        "--models",
        default=os.getenv("VIDEOGAIA_MODELS", ""),
        help="Comma-separated model IDs exposed by the configured model endpoint.",
    )
    parser.add_argument("--judge-primary-model", default="gpt-5.5")
    parser.add_argument("--judge-fallback-model", default="deepseek-v4-pro")
    parser.add_argument("--concurrency-per-model", type=int, default=5)
    parser.add_argument("--model-max-attempts", type=int, default=30)
    parser.add_argument("--judge-primary-max-attempts", type=int, default=30)
    parser.add_argument("--judge-fallback-max-attempts", type=int, default=30)
    parser.add_argument("--judge-retry-backoff-sec", type=float, default=2.0)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-frames", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--frame-max-side", type=int, default=1280)
    parser.add_argument("--frame-jpeg-quality", type=int, default=85)
    parser.add_argument("--enable-thinking", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-ids", default=None)
    parser.add_argument("--keep-generated-frames", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--validate-input-only", action="store_true")
    parser.add_argument("--log-file", default=None)
    return parser.parse_args()


def parse_models(value: str) -> list[str]:
    models = [item.strip() for item in value.split(",") if item.strip()]
    if not models:
        raise ValueError("--models must contain at least one model ID")
    if len(models) != len(set(models)):
        raise ValueError("--models contains duplicate model IDs")
    return models


def parse_sample_ids(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def optional_bool(value: str | None) -> bool | None:
    if value is None or value == "":
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def ensure_valid_input(samples: list, validation: dict) -> None:
    if not samples:
        raise RuntimeError("No VideoGAIA samples selected.")
    invalid = any(
        validation.get(key)
        for key in (
            "duplicate_sample_ids",
            "missing_sample_id",
            "missing_question_en",
            "missing_answer",
            "missing_video_path",
            "missing_video",
        )
    )
    if invalid:
        raise RuntimeError(f"Invalid VideoGAIA input: {json.dumps(validation, ensure_ascii=False)}")


def write_run_config(
    output_dir: Path,
    args: argparse.Namespace,
    settings: object,
    validation: dict,
    log_path: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "args": vars(args).copy(),
        "settings": redact_secrets(dict(settings.__dict__)),
        "validation": validation,
        "log_file": str(log_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(output_dir / "run_config.json", config)


def configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    for noisy_logger in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def install_signal_cancellation_handlers(task: asyncio.Task | None) -> list[signal.Signals]:
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []

    def cancel(signum: signal.Signals) -> None:
        logging.warning("Received %s; cancelling evaluation", signum.name)
        if task and not task.done():
            task.cancel()

    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, cancel, signum)
        except (NotImplementedError, RuntimeError):
            continue
        installed.append(signum)
    return installed


def uninstall_signal_handlers(signals: list[signal.Signals]) -> None:
    loop = asyncio.get_running_loop()
    for signum in signals:
        try:
            loop.remove_signal_handler(signum)
        except (NotImplementedError, RuntimeError):
            pass


def main() -> int:
    try:
        return asyncio.run(main_async())
    except Exception:
        logging.exception("VideoGAIA evaluation failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
