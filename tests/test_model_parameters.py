from videogaia.agent_loop.llm_client import (
    _prefers_default_temperature,
    _prefers_max_completion_tokens,
    _prefers_temperature_one,
)


def test_provider_parameter_preferences() -> None:
    assert _prefers_max_completion_tokens("gpt-5.5")
    assert _prefers_default_temperature("gpt-5.5")
    assert _prefers_temperature_one("kimi-k3")
    assert not _prefers_max_completion_tokens("claude-opus")
