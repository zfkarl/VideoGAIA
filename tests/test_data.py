import json
from pathlib import Path

from videogaia.data import load_samples, validate_samples


def test_load_samples_resolves_video_relative_to_jsonl(tmp_path: Path) -> None:
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    video_path = video_dir / "sample.mp4"
    video_path.write_bytes(b"video")
    row = {
        "sample_id": "sample-1",
        "video": {"local_path": "videos/sample.mp4", "duration_sec": 1.0},
        "question_en": "What is shown?",
        "answer": "A test",
        "category": "Culture",
        "difficulty": "L1",
    }
    jsonl = tmp_path / "videogaia_271.jsonl"
    jsonl.write_text(json.dumps(row) + "\n", encoding="utf-8")

    samples = load_samples(jsonl)

    assert samples[0].video_path == str(video_path.resolve())
    assert samples[0].question == "What is shown?"
    assert validate_samples(samples)["missing_video"] == 0


def test_validation_reports_duplicate_ids(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    row = {
        "sample_id": "duplicate",
        "video": {"local_path": "video.mp4"},
        "question_en": "Question",
        "answer": "Answer",
        "category": "History",
        "difficulty": "L2",
    }
    jsonl = tmp_path / "data.jsonl"
    jsonl.write_text("\n".join(json.dumps(row) for _ in range(2)) + "\n", encoding="utf-8")

    validation = validate_samples(load_samples(jsonl))

    assert validation["duplicate_sample_ids"] == ["duplicate"]
