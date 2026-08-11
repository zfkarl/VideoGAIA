from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .data import VideoGAIASample
from .llm_client import EmptyResponseError, OpenAICompatibleClient
from .media import image_to_content_part, prepare_image_for_llm, sample_video_frames
from .summarizer import summarize_observation
from .tools import Tool, tool_schema
from .trace import AgentTrace, StepRecord


LEGACY_FINAL_ANSWER_ACTION = "ExtraclFinalAnswer"
LOGGER = logging.getLogger(__name__)


REACT_SYSTEM = """You are a VideoGAIA ReAct agent.
You solve video deep-research questions by interleaving reasoning with tools.
You have exactly these tool actions: VideoAnalysisAction, WebSearchAction, and ExtractUrlContentAction.

==== Core Rules ====
1. The initial user message includes coarse frames sampled uniformly from the whole video. First reason from those attached frames.
2. Use VideoAnalysisAction only when the coarse frames are insufficient, a specific time segment needs closer inspection, or you need more frames from a segment.
3. VideoAnalysisAction is visual-only. Do not ask for audio, transcription, speech, music, or sound. Never include analyze_audio.
4. Use WebSearchAction for open-web search. Use ExtractUrlContentAction only after search finds a promising URL.
5. After each tool call you will see only a summarized observation wrapped in <observation></observation>.
6. Final answer should be concise and directly answer the VideoGAIA question.
7. Do not invent tools. The "action" value inside <action> must be exactly one available tool name.
8. Use exactly one tool action per assistant turn. After an observation, decide the next single action or final answer.

==== Output Format ====
Every assistant turn MUST use tags. No markdown and no code fences.

For a tool call, output exactly:
<think>Brief reasoning for the next step.</think>
<action>{"action":"<EXACT_TOOL_NAME>","params":{"<tool-specific parameter>":"<value>"},"memory":"brief notes"}</action>

For the final answer, output exactly:
<think>Brief reasoning that the evidence is sufficient.</think>
<answer>concise final answer</answer>

The <action> content MUST be valid JSON. Do not put multiple actions in one <action> tag.
Do not output <answer> in the same turn as <action>.
Do not use "command", "tool", "tool_name", or "function_call" fields.

==== Tool Parameter Formats ====
VideoAnalysisAction params:
{
  "query": "<specific visual question to answer from the video>",
  "video_path": "<local mp4 path>",
  "max_frames": 20,
  "start_time": 0,
  "end_time": 12.5
}

WebSearchAction params:
{
  "query": "<web search query>",
  "k": 5,
  "gl": "us",
  "hl": "en"
}

ExtractUrlContentAction params:
{
  "url": "<URL from WebSearchAction>",
  "browse_query": "<what information you need from this page>"
}

==== Tool Call Examples ====
Example 1 - inspect a segment more closely when the attached coarse frames are not enough:
<think>The coarse frames show the relevant event around the middle of the video, but I need a closer look at that segment.</think>
<action>{"action":"VideoAnalysisAction","params":{"query":"Inspect this segment carefully and identify the visible event, objects, people, text, and temporal clues needed to answer the question. Ignore audio.","video_path":"/path/to/video.mp4","start_time":24,"end_time":38,"max_frames":20},"memory":"Zoom in on the uncertain middle segment using visual frames only."}</action>

Example 2 - search the web when the video contains a named entity or external fact:
<think>The visual evidence gives a named entity, but I need external verification.</think>
<action>{"action":"WebSearchAction","params":{"query":"official name of the building with sign Example Hall","k":5,"gl":"us","hl":"en"},"memory":"Need external verification for the visible sign/entity."}</action>

Example 3 - read a promising search result:
<think>A search result looks relevant, so I should extract the needed page content.</think>
<action>{"action":"ExtractUrlContentAction","params":{"url":"https://example.com/article","browse_query":"Find the specific fact needed to answer the VideoGAIA question."},"memory":"Search found a relevant page; extract the detail."}</action>

Example 4 - provide final answer after enough evidence:
<think>The observations are sufficient to answer the question concisely.</think>
<answer>the Golden Gate Bridge</answer>

Example 5 - provide the best available answer when steps are nearly exhausted:
<think>The step budget is low and the evidence does not identify the requested detail confidently.</think>
<answer>unknown</answer>
"""


class ReActVideoAgent:
    def __init__(self, *, llm: OpenAICompatibleClient, config: AgentConfig, tools: list[Tool]):
        self.llm = llm
        self.config = config
        self.tools = {tool.name: tool for tool in tools}

    async def run_sample(self, sample: VideoGAIASample, *, work_dir: str) -> AgentTrace:
        trace = AgentTrace(sample_index=sample.index, question=sample.question)
        initial_content, initial_video, image_url_paths = await asyncio.to_thread(self._build_initial_user_content, sample, work_dir)
        trace.initial_video = initial_video
        messages = [
            {"role": "system", "content": REACT_SYSTEM},
            {"role": "user", "content": initial_content},
        ]
        trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
        LOGGER.info(
            "[sample=%s] Agent start: question=%s video=%s work_dir=%s initial_video=%s",
            sample.index,
            _shorten(sample.question, 300),
            sample.video_path,
            work_dir,
            _safe_json(initial_video),
        )
        LOGGER.info("[sample=%s] Initial user prompt:\n%s", sample.index, _content_preview(messages[-1]["content"], image_url_paths=image_url_paths))

        for step in range(1, self.config.max_steps + 1):
            try:
                LOGGER.info("[sample=%s step=%s] Agent LLM call start", sample.index, step)
                LOGGER.info("[sample=%s step=%s] Conversation sent to agent LLM:\n%s", sample.index, step, _conversation_preview(messages, image_url_paths=image_url_paths))
                raw_response = await self.llm.chat(messages, temperature=0.0, max_tokens=1600)
                messages.append({"role": "assistant", "content": raw_response})
                LOGGER.info("[sample=%s step=%s] Agent raw response:\n%s", sample.index, step, raw_response)
                parsed = parse_agent_response(raw_response)
            except Exception as exc:
                if isinstance(exc, EmptyResponseError):
                    trace.status = "empty_response"
                    trace.prediction = ""
                    trace.steps.append(
                        StepRecord(
                            step,
                            {"action": "empty_answer", "params": {"answer": ""}},
                            "",
                            "The main model returned empty responses after all retry attempts. Using empty prediction for judge.",
                            "",
                        )
                    )
                    trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
                    LOGGER.warning(
                        "[sample=%s step=%s] Agent returned empty responses after retries; using empty prediction for judge",
                        sample.index,
                        step,
                    )
                    return trace
                trace.status = "error"
                trace.error = f"agent_step_failed: {exc}"
                trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
                LOGGER.exception("[sample=%s step=%s] Agent step failed", sample.index, step)
                return trace

            think = str(parsed.get("think", ""))
            if parsed.get("type") == "answer":
                answer = str(parsed.get("answer", "")).strip()
                trace.prediction = answer
                trace.status = "finished"
                trace.steps.append(StepRecord(step, {"action": "answer", "params": {"answer": answer}}, think, "", raw_response))
                trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
                LOGGER.info("[sample=%s step=%s] Agent final answer: %s", sample.index, step, answer)
                return trace

            if parsed.get("type") != "action":
                obs_summary = str(parsed.get("error", "Could not parse assistant response."))
                trace.steps.append(StepRecord(step, {"action": "parse_error", "params": {}}, think, obs_summary, raw_response))
                messages.append({"role": "user", "content": self._build_observation_message(obs_summary, step)})
                trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
                LOGGER.info("[sample=%s step=%s] Conversation after parse-error observation:\n%s", sample.index, step, _conversation_preview(messages, image_url_paths=image_url_paths))
                LOGGER.warning("[sample=%s step=%s] Agent parse error: %s", sample.index, step, obs_summary)
                continue

            action = parsed["action"]
            action_name = action.get("action", "")
            params = action.get("params", {}) if isinstance(action.get("params"), dict) else {}
            memory = str(parsed.get("memory") or action.get("memory") or think)
            LOGGER.info(
                "[sample=%s step=%s] Agent action parsed: action=%s params=%s memory=%s",
                sample.index,
                step,
                action_name,
                _safe_json(params),
                _shorten(memory, 500),
            )

            if action_name == LEGACY_FINAL_ANSWER_ACTION:
                trace.prediction = str(params.get("answer") or params.get("result") or "")
                trace.status = "finished"
                trace.steps.append(StepRecord(step, action, memory, str(params.get("summary", "")), raw_response))
                trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
                LOGGER.info("[sample=%s step=%s] Agent legacy final answer: %s", sample.index, step, trace.prediction)
                return trace

            tool = self.tools.get(action_name)
            if tool is None:
                obs_summary = f"Unknown action: {action_name}. Available tools: {list(self.tools)}."
                trace.steps.append(StepRecord(step, action, memory, obs_summary, raw_response))
                messages.append({"role": "user", "content": self._build_observation_message(obs_summary, step)})
                trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
                LOGGER.info("[sample=%s step=%s] Conversation after unknown-tool observation:\n%s", sample.index, step, _conversation_preview(messages, image_url_paths=image_url_paths))
                LOGGER.warning("[sample=%s step=%s] Unknown tool action: %s", sample.index, step, action_name)
                continue

            params = self._patch_tool_params(action_name, params, sample)
            LOGGER.info("[sample=%s step=%s] Tool call start: %s params=%s", sample.index, step, action_name, _safe_json(params))
            try:
                raw_observation = await tool(**params)
            except Exception as exc:
                LOGGER.exception("[sample=%s step=%s] Tool call raised: %s", sample.index, step, action_name)
                raw_observation = {"success": False, "output": None, "error": f"{type(exc).__name__}: {exc}", "metrics": {}}
            tool_success = bool(raw_observation.get("success"))
            tool_error = str(raw_observation.get("error") or "")
            tool_metrics = raw_observation.get("metrics") if isinstance(raw_observation.get("metrics"), dict) else {}
            LOGGER.info(
                "[sample=%s step=%s] Tool call result: action=%s status=%s success=%s metrics=%s error=%s",
                sample.index,
                step,
                action_name,
                "SUCCESS" if tool_success else "FAILED",
                tool_success,
                _safe_json(tool_metrics),
                _shorten(tool_error, 500),
            )
            try:
                obs_summary = await summarize_observation(
                    self.llm,
                    tool_name=action_name,
                    tool_params=params,
                    raw_observation=raw_observation,
                    question=sample.question,
                )
            except Exception as exc:
                obs_summary = f"Tool {action_name} returned success={raw_observation.get('success')} but summarization failed: {exc}"
                LOGGER.warning("[sample=%s step=%s] Observation summarization failed: %s", sample.index, step, _shorten(str(exc), 500))
            LOGGER.info("[sample=%s step=%s] Observation summary:\n%s", sample.index, step, obs_summary)
            trace.steps.append(
                StepRecord(
                    step,
                    {"action": action_name, "params": params},
                    memory,
                    obs_summary,
                    raw_response,
                    tool_success=tool_success,
                    tool_error=tool_error,
                    tool_metrics=tool_metrics,
                )
            )
            messages.append({"role": "user", "content": self._build_observation_message(obs_summary, step)})
            trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
            LOGGER.info("[sample=%s step=%s] Conversation after observation:\n%s", sample.index, step, _conversation_preview(messages, image_url_paths=image_url_paths))

        trace.status = "max_steps"
        trace.prediction = await self._force_final_answer(sample, trace, messages, image_url_paths=image_url_paths)
        LOGGER.warning("[sample=%s] Agent reached max_steps; forced prediction=%s", sample.index, trace.prediction)
        return trace

    def _build_initial_user_content(self, sample: VideoGAIASample, work_dir: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
        sample_work_dir = Path(work_dir)
        frame_dir = sample_work_dir / "initial_sampled_frames" / Path(sample.video_path).stem
        sample_result = sample_video_frames(sample.video_path, frame_dir, max_frames=self.config.max_frames)
        prepared_frame_dir = sample_work_dir / "initial_llm_frames" / Path(sample.video_path).stem
        prepared_frames = [
            prepare_image_for_llm(
                path,
                prepared_frame_dir,
                max_side=self.config.frame_max_side,
                jpeg_quality=self.config.frame_jpeg_quality,
            )
            for path in sample_result.paths
        ]
        total_bytes = sum(Path(path).stat().st_size for path in prepared_frames if Path(path).exists())
        metrics = {
            "mode": "initial_coarse_frames",
            "sample": sample_result.to_metrics(),
            "frame_dir": _relative_path(frame_dir, sample_work_dir),
            "prepared_frame_dir": _relative_path(prepared_frame_dir, sample_work_dir),
            "sampled_frame_paths": [_relative_path(path, sample_work_dir) for path in sample_result.paths],
            "prepared_frame_paths": [_relative_path(path, sample_work_dir) for path in prepared_frames],
            "prepared_frames": len(prepared_frames),
            "prepared_frame_bytes": total_bytes,
            "frame_max_side": self.config.frame_max_side,
            "frame_jpeg_quality": self.config.frame_jpeg_quality,
        }
        LOGGER.info("[sample=%s] Initial video frames prepared: %s", sample.index, _safe_json(metrics))
        text = self._build_initial_user_text(sample, metrics)
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        image_url_paths: dict[str, str] = {}
        for path in prepared_frames:
            part = image_to_content_part(path)
            url = _image_part_url(part)
            if url:
                image_url_paths[url] = _relative_path(path, sample_work_dir)
            content.append(part)
        return content, metrics, image_url_paths

    def _build_initial_user_text(self, sample: VideoGAIASample, initial_video: dict[str, Any]) -> str:
        tools_text = "\n\n".join(tool_schema(t) for t in self.tools.values())
        sample_metrics = initial_video.get("sample") if isinstance(initial_video.get("sample"), dict) else {}
        timestamps = sample_metrics.get("sampled_timestamps", [])
        frame_count = sample_metrics.get("frames", 0)
        duration = sample_metrics.get("duration", 0.0)
        return f"""<task>
Answer the VideoGAIA question using the provided video and tools.
</task>

<question>
{sample.question}
</question>

<media>
video_path: {sample.video_path}
initial_video_frames: {frame_count} coarse frames sampled uniformly from the whole video and attached after this text
initial_frame_timestamps_sec: {timestamps}
video_duration_sec: {duration}
default_max_frames: {self.config.max_frames}
</media>

<video_context>
Use the attached coarse frames for first-pass understanding of the whole video.
If these frames are too sparse or a specific segment needs closer inspection, call VideoAnalysisAction with start_time, end_time, and max_frames to sample that segment more finely.
VideoAnalysisAction is separate from these initial frames and will resample directly from the mp4.
</video_context>

<available_tools>
{tools_text}
</available_tools>

<progress>
step: 0/{self.config.max_steps}
remaining_steps: {self.config.max_steps}
</progress>

Start the ReAct loop now. Use <think> plus exactly one <action>, or <answer> if the answer is already certain."""

    def _build_observation_message(self, observation: str, completed_step: int) -> str:
        remaining = max(self.config.max_steps - completed_step, 0)
        return f"""<observation>
{observation}
</observation>

<progress>
completed_step: {completed_step}/{self.config.max_steps}
remaining_steps: {remaining}
</progress>

Continue the conversation. Use <think> plus exactly one <action>, or provide the final answer in <answer>."""

    def _patch_tool_params(self, action_name: str, params: dict[str, Any], sample: VideoGAIASample) -> dict[str, Any]:
        patched = dict(params)
        if action_name == "VideoAnalysisAction":
            patched.setdefault("video_path", sample.video_path)
            patched.setdefault("max_frames", self.config.max_frames)
            patched.pop("analyze_audio", None)
            patched.pop("keyframe_dir", None)
        return patched

    async def _force_final_answer(
        self,
        sample: VideoGAIASample,
        trace: AgentTrace,
        messages: list[dict[str, Any]],
        *,
        image_url_paths: dict[str, str],
    ) -> str:
        prompt = f"""<observation>
The ReAct loop reached the step limit. No more tool calls are allowed.
</observation>

Question:
{sample.question}

Return the best concise final answer using:
<think>brief reasoning</think>
<answer>concise final answer</answer>"""
        try:
            messages.append({"role": "user", "content": prompt})
            LOGGER.info("[sample=%s forced] Final-answer prompt:\n%s", sample.index, prompt)
            raw_response = await self.llm.chat(messages, temperature=0.0, max_tokens=400)
            messages.append({"role": "assistant", "content": raw_response})
            LOGGER.info("[sample=%s forced] Final-answer raw response:\n%s", sample.index, raw_response)
            parsed = parse_agent_response(raw_response)
            trace.steps.append(
                StepRecord(
                    self.config.max_steps + 1,
                    {"action": "forced_answer", "params": {}},
                    str(parsed.get("think", "")),
                    "",
                    raw_response,
                )
            )
            trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
            if parsed.get("type") == "answer":
                return str(parsed.get("answer", "")).strip()
            if parsed.get("type") == "action" and parsed["action"].get("action") == LEGACY_FINAL_ANSWER_ACTION:
                return str(parsed["action"].get("params", {}).get("answer", "")).strip()
            LOGGER.warning("[sample=%s forced] Final-answer response did not contain a parseable answer; using empty prediction", sample.index)
            return ""
        except Exception:
            trace.conversation = _sanitize_messages_for_trace(messages, image_url_paths=image_url_paths)
            LOGGER.exception("[sample=%s forced] Forced final answer failed", sample.index)
            return ""


def parse_agent_response(text: str) -> dict[str, Any]:
    think = extract_tag(text, "think") or ""
    if re.search(r"</?observation>", text, flags=re.IGNORECASE):
        return {
            "type": "invalid",
            "think": think.strip(),
            "error": "Assistant responses must not contain <observation>; observations are provided only by the runner after real tool calls.",
        }
    if len(re.findall(r"<action>", text, flags=re.IGNORECASE)) > 1:
        return {"type": "invalid", "think": think.strip(), "error": "Assistant response must contain at most one <action> tag."}
    if len(re.findall(r"<answer>", text, flags=re.IGNORECASE)) > 1:
        return {"type": "invalid", "think": think.strip(), "error": "Assistant response must contain at most one <answer> tag."}

    answer = extract_tag(text, "answer")
    action_text = extract_tag(text, "action")
    if answer is not None and action_text is not None:
        return {
            "type": "invalid",
            "think": think.strip(),
            "error": "Assistant response must contain either one <action> or one <answer>, not both.",
        }
    if answer is not None:
        return {"type": "answer", "answer": answer.strip(), "think": think.strip()}

    if action_text is None:
        data = parse_json_object(text)
    else:
        data = parse_json_object(action_text)

    if not isinstance(data, dict):
        return {
            "type": "invalid",
            "think": think.strip(),
            "error": "Assistant response must contain either <action>{valid JSON}</action> or <answer>...</answer>.",
        }
    if "action" not in data:
        return {"type": "invalid", "think": think.strip(), "error": "Action JSON is missing the 'action' field."}

    params = data.get("params", {})
    if not isinstance(params, dict):
        return {"type": "invalid", "think": think.strip(), "error": "Action JSON 'params' field must be an object."}

    data["params"] = params
    data.setdefault("memory", think.strip())
    return {"type": "action", "action": data, "think": think.strip(), "memory": str(data.get("memory", ""))}


def parse_action(text: str) -> dict[str, Any]:
    parsed = parse_agent_response(text)
    if parsed.get("type") == "answer":
        return {"action": LEGACY_FINAL_ANSWER_ACTION, "params": {"answer": parsed.get("answer", "")}, "memory": parsed.get("think", "")}
    if parsed.get("type") == "action":
        return parsed["action"]
    return {"action": LEGACY_FINAL_ANSWER_ACTION, "params": {"answer": ""}, "memory": str(parsed.get("error", "failed to parse action"))}


def extract_tag(text: str, tag: str) -> str | None:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, flags=re.IGNORECASE | re.DOTALL)
    return match.group(1) if match else None


def parse_json_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def strip_response_tags(text: str) -> str:
    answer = extract_tag(text, "answer")
    if answer is not None:
        return answer.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"</?(?:action|answer|observation)>", "", text, flags=re.IGNORECASE)
    return text.strip()


def _safe_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        return str(value)


def _sanitize_messages_for_trace(messages: list[dict[str, Any]], *, image_url_paths: dict[str, str] | None = None) -> list[dict[str, Any]]:
    return [
        {"role": message.get("role", ""), "content": _sanitize_content(message.get("content"), image_url_paths=image_url_paths)}
        for message in messages
    ]


def _sanitize_content(content: Any, *, image_url_paths: dict[str, str] | None = None) -> Any:
    if not isinstance(content, list):
        return content
    sanitized: list[dict[str, Any]] = []
    image_count = 0
    for part in content:
        if not isinstance(part, dict):
            sanitized.append({"type": "unknown", "value": str(part)})
            continue
        if part.get("type") == "image_url":
            image_count += 1
            url = _image_part_url(part)
            image_path = (image_url_paths or {}).get(url)
            if image_path:
                sanitized.append({"type": "image_path", "path": image_path})
            else:
                sanitized.append({"type": "image_url", "image_url": {"url": f"<image data url #{image_count} not stored in trace>"}})
        else:
            sanitized.append(part)
    return sanitized


def _content_preview(content: Any, *, image_url_paths: dict[str, str] | None = None) -> str:
    return json.dumps(_content_log_value(content, image_url_paths=image_url_paths), ensure_ascii=False, indent=2)


def _conversation_preview(messages: list[dict[str, Any]], *, image_url_paths: dict[str, str] | None = None) -> str:
    preview = []
    for idx, message in enumerate(messages):
        preview.append(
            {
                "turn": idx,
                "role": message.get("role", ""),
                "content": _content_log_value(message.get("content"), image_url_paths=image_url_paths),
            }
        )
    return json.dumps(preview, ensure_ascii=False, indent=2)


def _content_log_value(content: Any, *, image_url_paths: dict[str, str] | None = None) -> Any:
    if not isinstance(content, list):
        return content
    text_parts = [part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
    image_paths: list[str] = []
    unknown_images = 0
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            url = _image_part_url(part)
            image_path = (image_url_paths or {}).get(url)
            if image_path:
                image_paths.append(image_path)
            else:
                unknown_images += 1
    preview = {
        "text": "\n\n".join(text_parts),
        "image_paths": image_paths,
    }
    if unknown_images:
        preview["unknown_image_parts"] = unknown_images
    return preview


def _image_part_url(part: dict[str, Any]) -> str:
    image_url = part.get("image_url")
    if isinstance(image_url, dict):
        return str(image_url.get("url", ""))
    return ""


def _relative_path(path: str | Path, base_dir: str | Path) -> str:
    p = Path(path)
    try:
        return str(p.relative_to(Path(base_dir)))
    except ValueError:
        return str(p)


def _shorten(text: str, max_chars: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."
