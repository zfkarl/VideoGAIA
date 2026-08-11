from videogaia.data import VideoGAIASample
from videogaia.evaluator import summarize_results


def test_summary_reports_category_and_difficulty_accuracy() -> None:
    samples = [
        VideoGAIASample(0, "a", "q1", "a1", "/tmp/a.mp4", "Culture", "L1", {}),
        VideoGAIASample(1, "b", "q2", "a2", "/tmp/b.mp4", "History", "L2", {}),
    ]
    results = {
        ("model", samples[0].key): {
            "correct": True,
            "category": "Culture",
            "difficulty": "L1",
            "num_steps": 2,
        },
        ("model", samples[1].key): {
            "correct": False,
            "category": "History",
            "difficulty": "L2",
            "num_steps": 3,
        },
    }

    summary = summarize_results(samples, ["model"], results)

    model = summary["models"]["model"]
    assert model["status"] == "finished"
    assert model["overall"]["accuracy_percent"] == 50.0
    assert model["by_category"]["Culture"]["accuracy_percent"] == 100.0
    assert model["by_difficulty"]["L2"]["accuracy_percent"] == 0.0
