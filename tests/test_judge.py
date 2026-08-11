from videogaia.judge import parse_binary_judge_raw


def test_parse_binary_judge_response() -> None:
    assert parse_binary_judge_raw("1") == 1
    assert parse_binary_judge_raw("```text\n0\n```") == 0
    assert parse_binary_judge_raw("Result: 1") == 1
    assert parse_binary_judge_raw("") is None
    assert parse_binary_judge_raw("correct") is None
