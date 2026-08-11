from __future__ import annotations

import base64
import hashlib
import mimetypes
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
from typing import Any


@dataclass
class FrameSampleResult:
    paths: list[str]
    timestamps: list[float]
    start_time: float
    end_time: float
    duration: float
    fps: float
    total_frames: int
    decoder_backend: str = "opencv"

    def to_metrics(self) -> dict[str, Any]:
        return {
            "frames": len(self.paths),
            "sampled_timestamps": [round(ts, 3) for ts in self.timestamps],
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "duration": round(self.duration, 3),
            "fps": round(self.fps, 3),
            "total_frames": self.total_frames,
            "decoder_backend": self.decoder_backend,
        }


def file_to_data_url(path: str | Path, default_mime: str = "application/octet-stream") -> str:
    p = Path(path)
    mime = mimetypes.guess_type(str(p))[0] or default_mime
    data = base64.b64encode(p.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{data}"


def image_to_content_part(path_or_url: str) -> dict[str, Any]:
    if path_or_url.startswith(("http://", "https://", "data:image/")):
        url = path_or_url
    else:
        url = file_to_data_url(path_or_url, default_mime="image/jpeg")
    return {"type": "image_url", "image_url": {"url": url}}


def prepare_image_for_llm(
    path: str | Path,
    out_dir: str | Path,
    *,
    max_side: int = 1280,
    jpeg_quality: int = 85,
) -> str:
    src = Path(path)
    if max_side <= 0 or not src.exists():
        return str(src)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:10]
    dst = out / f"{src.stem}_{digest}_{max_side}_q{jpeg_quality}.jpg"
    if dst.exists():
        return str(dst)

    try:
        import cv2  # type: ignore

        image = cv2.imread(str(src))
        if image is None:
            return str(src)
        height, width = image.shape[:2]
        longest = max(height, width)
        if longest > max_side:
            scale = max_side / longest
            image = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), image, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        return str(dst)
    except Exception:
        return str(src)


def sample_video_frames(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    max_frames: int,
    start_time: float = 0.0,
    end_time: float | None = None,
) -> FrameSampleResult:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if _prefers_pyav_decoder(video_path):
        return _sample_video_frames_pyav(video_path, out, max_frames=max_frames, start_time=start_time, end_time=end_time)
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 1.0)
        if total <= 0 or fps <= 0 or max_frames <= 0:
            cap.release()
            return FrameSampleResult([], [], 0.0, 0.0, 0.0, fps, total)

        duration = total / fps
        window_start = max(float(start_time), 0.0)
        window_start = min(window_start, max(duration, 0.0))
        window_end = duration if end_time is None else max(float(end_time), 0.0)
        window_end = min(window_end, duration)
        if window_end <= window_start:
            cap.release()
            return FrameSampleResult([], [], window_start, window_end, duration, fps, total)

        start_idx = min(max(int(floor(window_start * fps)), 0), total - 1)
        end_idx = min(max(int(ceil(window_end * fps)) - 1, start_idx), total - 1)
        span = max(end_idx - start_idx, 0)
        count = min(max_frames, span + 1)
        indices = [start_idx + int(i * span / max(count - 1, 1)) for i in range(count)]
        paths = []
        timestamps = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            ts = idx / fps
            frame_path = out / f"{ts:.2f}.jpg"
            cv2.imwrite(str(frame_path), frame)
            paths.append(str(frame_path))
            timestamps.append(ts)
        cap.release()
        if len(paths) >= count:
            return FrameSampleResult(paths, timestamps, window_start, window_end, duration, fps, total, "opencv")
        for path in paths:
            try:
                Path(path).unlink()
            except OSError:
                pass
        return _sample_video_frames_pyav(
            video_path,
            out,
            max_frames=max_frames,
            start_time=start_time,
            end_time=end_time,
            fallback_duration=duration,
            fallback_fps=fps,
            fallback_total_frames=total,
        )
    except Exception:
        return _sample_video_frames_pyav(video_path, out, max_frames=max_frames, start_time=start_time, end_time=end_time)


def _prefers_pyav_decoder(video_path: str | Path) -> bool:
    try:
        import av  # type: ignore

        container = av.open(str(video_path))
        try:
            stream = container.streams.video[0]
            codec_name = getattr(getattr(stream, "codec_context", None), "name", "")
            return str(codec_name).lower() in {"av1", "libdav1d"}
        finally:
            container.close()
    except Exception:
        return False


def _sample_video_frames_pyav(
    video_path: str | Path,
    out: Path,
    *,
    max_frames: int,
    start_time: float = 0.0,
    end_time: float | None = None,
    fallback_duration: float = 0.0,
    fallback_fps: float = 0.0,
    fallback_total_frames: int = 0,
) -> FrameSampleResult:
    if max_frames <= 0:
        return FrameSampleResult([], [], 0.0, 0.0, fallback_duration, fallback_fps, fallback_total_frames, "pyav")

    try:
        import av  # type: ignore
        import cv2  # type: ignore
    except Exception:
        return FrameSampleResult([], [], 0.0, 0.0, fallback_duration, fallback_fps, fallback_total_frames, "pyav_unavailable")

    try:
        container = av.open(str(video_path))
    except Exception:
        return FrameSampleResult([], [], 0.0, 0.0, fallback_duration, fallback_fps, fallback_total_frames, "pyav_open_failed")

    try:
        stream = container.streams.video[0]
        fps = _pyav_fps(stream) or fallback_fps or 1.0
        duration = _pyav_duration(container, stream) or fallback_duration
        total = int(getattr(stream, "frames", 0) or fallback_total_frames or (duration * fps if duration and fps else 0))

        if duration <= 0:
            container.close()
            return FrameSampleResult([], [], 0.0, 0.0, duration, fps, total, "pyav_no_duration")

        window_start = max(float(start_time), 0.0)
        window_start = min(window_start, max(duration, 0.0))
        window_end = duration if end_time is None else max(float(end_time), 0.0)
        window_end = min(window_end, duration)
        if window_end <= window_start:
            container.close()
            return FrameSampleResult([], [], window_start, window_end, duration, fps, total, "pyav")

        count = min(max_frames, max(int((window_end - window_start) * fps), 1))
        targets = [window_start + (window_end - window_start) * i / max(count - 1, 1) for i in range(count)]
        paths: list[str] = []
        timestamps: list[float] = []

        for target in targets:
            frame = _decode_nearest_pyav_frame(container, stream, target)
            if frame is None:
                continue
            ts = float(frame.pts * frame.time_base) if frame.pts is not None and frame.time_base is not None else target
            image = frame.to_ndarray(format="rgb24")
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            frame_path = out / f"{ts:.2f}.jpg"
            cv2.imwrite(str(frame_path), image)
            paths.append(str(frame_path))
            timestamps.append(ts)

        container.close()
        return FrameSampleResult(paths, timestamps, window_start, window_end, duration, fps, total, "pyav")
    except Exception:
        try:
            container.close()
        except Exception:
            pass
        return FrameSampleResult([], [], 0.0, 0.0, fallback_duration, fallback_fps, fallback_total_frames, "pyav_failed")


def _pyav_fps(stream: Any) -> float:
    for attr in ("average_rate", "base_rate", "guessed_rate"):
        value = getattr(stream, attr, None)
        if value:
            try:
                return float(value)
            except Exception:
                pass
    return 0.0


def _pyav_duration(container: Any, stream: Any) -> float:
    try:
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
            if duration > 0:
                return duration
    except Exception:
        pass
    try:
        if container.duration:
            return float(container.duration / 1_000_000)
    except Exception:
        pass
    return 0.0


def _decode_nearest_pyav_frame(container: Any, stream: Any, target_sec: float) -> Any | None:
    try:
        offset = int(target_sec / float(stream.time_base))
        container.seek(offset, stream=stream, any_frame=False, backward=True)
    except Exception:
        try:
            container.seek(int(target_sec * 1_000_000), any_frame=False, backward=True)
        except Exception:
            return None

    best = None
    best_delta = float("inf")
    for frame in container.decode(stream):
        if frame.pts is None or frame.time_base is None:
            return frame
        ts = float(frame.pts * frame.time_base)
        delta = abs(ts - target_sec)
        if delta < best_delta:
            best = frame
            best_delta = delta
        if ts >= target_sec:
            return best or frame
        if ts > target_sec + 5.0 and best is not None:
            return best
    return best


def uniform_sample(items: list[str], max_items: int) -> list[str]:
    if max_items <= 0 or len(items) <= max_items:
        return items
    if max_items == 1:
        return [items[0]]
    return [items[round(i * (len(items) - 1) / (max_items - 1))] for i in range(max_items)]
