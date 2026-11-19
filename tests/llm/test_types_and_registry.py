"""The neutral types' validation, and the registry that picks a connector."""

import pytest

from agentic_rag.config import LLM_PROVIDERS, ModelSettings
from agentic_rag.llm.anthropic_model import AnthropicModel
from agentic_rag.llm.openai_compat_model import OpenAICompatibleModel
from agentic_rag.llm.registry import PROVIDERS, get_model
from agentic_rag.llm.types import Message


def test_a_tool_message_needs_the_id_of_the_call_it_answers():
    with pytest.raises(ValueError, match="tool_call_id"):
        Message(role="tool", text="result")
    assert Message(role="tool", tool_call_id="c1", text="result").is_error is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"role": "system", "text": "x"},
        {"role": "user", "text": "x", "tool_call_id": "c1"},
        {"role": "user", "text": "x", "is_error": True},
        {"role": "user", "text": "x", "provider_state": ["block"]},
        {"role": "assistant", "text": "x", "tool_call_id": "c1"},
    ],
)
def test_a_message_with_fields_of_another_role_is_refused(kwargs):
    with pytest.raises(ValueError):
        Message(**kwargs)


def test_provider_state_does_not_take_part_in_equality():
    assert Message(role="assistant", text="a", provider_state=[1]) == Message(role="assistant", text="a")


def test_registry_builds_the_claude_connector_for_anthropic():
    llm = get_model(ModelSettings(model="claude-sonnet-5-5"))
    assert isinstance(llm, AnthropicModel)


def test_registry_builds_the_chat_completions_connector_for_openai_compatible():
    settings = ModelSettings(model="qwen3:8b", provider="openai_compatible", base_url="http://x/v1")
    assert isinstance(get_model(settings), OpenAICompatibleModel)


def test_an_unknown_provider_error_names_the_allowed_ones():
    with pytest.raises(ValueError, match=r"unknown model provider 'carrier-pigeon'.*allowed: anthropic"):
        get_model(ModelSettings(model="m", provider="carrier-pigeon"))


def test_the_providers_the_setup_file_accepts_are_the_registrys():
    assert tuple(PROVIDERS) == LLM_PROVIDERS
    assert PROVIDERS["anthropic"].default_key_env == "ANTHROPIC_API_KEY"
    assert PROVIDERS["openai_compatible"].default_key_env == "OPENAI_API_KEY"
