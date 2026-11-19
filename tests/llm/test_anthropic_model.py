"""The Claude connector: translation of the neutral messages both ways, request options,
caching, stop-reason mapping, errors and the one client builder. The SDK client is a fake."""

import re
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from agentic_rag.config import ModelSettings
from agentic_rag.llm import anthropic_model
from agentic_rag.llm.anthropic_model import AnthropicModel, get_client
from agentic_rag.llm.base import ModelError, ModelUnavailableError, TransientModelError
from agentic_rag.llm.types import Message, ToolCall, ToolSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUEST = httpx.Request("POST", "https://example.invalid/v1/messages")
TOOL = ToolSpec("search", "Search.", {"type": "object", "properties": {}, "required": []})


class FakeClient:
    """`client.messages.create(**kw)` returns or raises the queued items and records the calls."""

    def __init__(self, *items):
        self.queue = list(items)
        self.calls: list[dict] = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def response(content, stop_reason="end_turn", model="claude-reported", usage=None):
    usage = usage or SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_read_input_tokens=2, cache_creation_input_tokens=1
    )
    return SimpleNamespace(content=content, stop_reason=stop_reason, usage=usage, model=model)


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_block(id, name, input):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def model(*items, name="claude-sonnet-5-5", key_env=None):
    client = FakeClient(*items)
    return AnthropicModel(ModelSettings(model=name, key_env=key_env), client=client), client


def complete(llm, messages=None, **kw):
    kw.setdefault("system", "")
    kw.setdefault("max_tokens", 100)
    return llm.complete(messages=messages or [Message(role="user", text="hi")], **kw)


# --- request options -----------------------------------------------------------------------


def test_sonnet_gets_thinking_between_tools_and_no_temperature():
    llm, client = model(response([text_block("x")]))
    complete(llm, temperature=0.2)
    call = client.calls[0]
    assert call["model"] == "claude-sonnet-5-5" and call["max_tokens"] == 100
    assert call["thinking"] == {"type": "between_tools"} and "temperature" not in call


def test_haiku_gets_thinking_disabled_and_no_temperature():
    llm, client = model(response([text_block("x")]), name="claude-haiku-5-5")
    complete(llm, temperature=0)
    assert client.calls[0]["thinking"] == {"type": "disabled"} and "temperature" not in client.calls[0]


def test_an_unlisted_model_gets_the_callers_temperature_and_none_when_none():
    llm, client = model(response([text_block("x")]), response([text_block("x")]), name="some-other-model")
    complete(llm, temperature=0.3)
    complete(llm, temperature=None)
    assert client.calls[0]["temperature"] == 0.3 and "temperature" not in client.calls[1]


# --- system prompt and caching ------------------------------------------------------------


def test_system_prompt_with_tools_carries_one_cache_breakpoint():
    llm, client = model(response([text_block("x")]))
    complete(llm, system="Be brief.", tools=[TOOL])
    assert client.calls[0]["system"] == [
        {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}
    ]


def test_system_prompt_without_tools_is_plain_text_and_an_empty_one_is_left_out():
    llm, client = model(response([text_block("x")]), response([text_block("x")]))
    complete(llm, system="Rewrite.")
    complete(llm, system="")
    assert client.calls[0]["system"] == "Rewrite."
    assert "system" not in client.calls[1]


# --- tools ---------------------------------------------------------------------------------


def test_tools_are_sent_as_claude_tool_definitions_and_not_forced_off_by_default():
    llm, client = model(response([text_block("x")]))
    complete(llm, tools=[TOOL])
    call = client.calls[0]
    assert call["tools"] == [{"name": "search", "description": "Search.", "input_schema": TOOL.parameters}]
    assert "tool_choice" not in call


def test_tools_disabled_lists_the_tools_with_tool_choice_none():
    llm, client = model(response([text_block("x")]))
    complete(llm, tools=[TOOL], tools_enabled=False)
    call = client.calls[0]
    assert call["tools"] and call["tool_choice"] == {"type": "none"}


def test_no_tools_sends_no_tool_fields_even_when_disabled():
    llm, client = model(response([text_block("x")]))
    complete(llm, tools_enabled=False)
    assert "tools" not in client.calls[0] and "tool_choice" not in client.calls[0]


# --- messages out --------------------------------------------------------------------------


def test_a_lone_user_message_is_sent_as_a_string():
    llm, client = model(response([text_block("x")]))
    complete(llm, [Message(role="user", text="Hello")])
    assert client.calls[0]["messages"] == [{"role": "user", "content": "Hello"}]


def test_a_plain_assistant_message_is_sent_as_text():
    llm, client = model(response([text_block("x")]))
    history = [Message(role="user", text="a"), Message(role="assistant", text="b"), Message(role="user", text="c")]
    complete(llm, history)
    assert [m["content"] for m in client.calls[0]["messages"]] == ["a", "b", "c"]


def test_an_assistant_message_with_provider_state_goes_back_unchanged():
    thinking = SimpleNamespace(type="thinking", thinking="hmm", signature="sig")
    blocks = [thinking, tool_block("t1", "search", {})]
    first, client = model(response(blocks, stop_reason="tool_use"))
    reply = complete(first, tools=[TOOL])
    assert reply.message.provider_state is blocks
    llm, client = model(response([text_block("done")]))
    complete(llm, [Message(role="user", text="q"), reply.message, Message(role="tool", tool_call_id="t1", text="r")])
    assert client.calls[0]["messages"][1] == {"role": "assistant", "content": blocks}
    assert client.calls[0]["messages"][1]["content"] is blocks


def test_an_assistant_message_from_elsewhere_is_rebuilt_from_its_text_and_calls():
    call = ToolCall(id="c1", name="search", arguments={"a": 1})
    llm, client = model(response([text_block("x")]))
    history = [
        Message(role="user", text="q"),
        Message(role="assistant", text="Looking.", tool_calls=(call,)),
        Message(role="tool", tool_call_id="c1", text="r"),
    ]
    complete(llm, history)
    assistant = client.calls[0]["messages"][1]
    assert assistant == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Looking."},
            {"type": "tool_use", "id": "c1", "name": "search", "input": {"a": 1}},
        ],
    }


def test_tool_results_become_one_user_message_with_is_error_only_on_failures():
    calls = (ToolCall("c1", "a", {}), ToolCall("c2", "b", {}), ToolCall("c3", "c", {}))
    llm, client = model(response([text_block("x")]))
    history = [
        Message(role="user", text="q"),
        Message(role="assistant", tool_calls=calls),
        Message(role="tool", tool_call_id="c1", text="bad", is_error=True),
        Message(role="tool", tool_call_id="c2", text="ok"),
        Message(role="tool", tool_call_id="c3", text="ok too"),
    ]
    complete(llm, history)
    sent = client.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert sent[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "c1", "content": "bad", "is_error": True},
        {"type": "tool_result", "tool_use_id": "c2", "content": "ok"},
        {"type": "tool_result", "tool_use_id": "c3", "content": "ok too"},
    ]


def test_a_user_message_after_tool_results_joins_them_as_a_text_block_after_them():
    llm, client = model(response([text_block("x")]))
    history = [
        Message(role="user", text="q"),
        Message(role="assistant", tool_calls=(ToolCall("c1", "a", {}),)),
        Message(role="tool", tool_call_id="c1", text="ok"),
        Message(role="user", text="Answer now."),
    ]
    complete(llm, history)
    sent = client.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    assert [b["type"] for b in sent[2]["content"]] == ["tool_result", "text"]
    assert sent[2]["content"][1] == {"type": "text", "text": "Answer now."}


def test_roles_alternate_after_a_nudge_and_a_search():
    call = ToolCall("c1", "search", {})
    history = [
        Message(role="user", text="q"),
        Message(role="assistant", text="Shorter [1]."),
        Message(role="user", text="Search first."),
        Message(role="assistant", tool_calls=(call,)),
        Message(role="tool", tool_call_id="c1", text="r"),
    ]
    llm, client = model(response([text_block("x")]))
    complete(llm, history)
    roles = [m["role"] for m in client.calls[0]["messages"]]
    assert roles == ["user", "assistant", "user", "assistant", "user"]


def test_an_empty_message_list_is_refused_before_any_call():
    llm, client = model()
    with pytest.raises(ValueError, match="at least one message"):
        llm.complete(system="", messages=[], max_tokens=10)
    assert client.calls == []


# --- reply in ------------------------------------------------------------------------------


def test_reply_joins_text_around_thinking_and_collects_tool_calls():
    blocks = [
        SimpleNamespace(type="thinking", thinking="hmm"),
        text_block("Let me "),
        tool_block("t1", "search", {"document_ids": ["a"]}),
        text_block("look."),
        tool_block("t2", "catalog_describe", {}),
    ]
    llm, _ = model(response(blocks, stop_reason="tool_use"))
    reply = complete(llm)
    assert reply.text == "Let me look." and reply.stop == "tool_calls" and reply.stop_detail == "tool_use"
    assert reply.tool_calls == (
        ToolCall("t1", "search", {"document_ids": ["a"]}), ToolCall("t2", "catalog_describe", {}),
    )
    assert reply.message.role == "assistant" and reply.message.tool_calls == reply.tool_calls
    assert reply.message.text == "Let me look." and reply.message.provider_state is blocks


def test_reply_usage_and_model_reported():
    llm, _ = model(response([text_block("x")]))
    reply = complete(llm)
    assert reply.usage == {
        "input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 2, "cache_creation_input_tokens": 1,
    }
    assert reply.model_reported == "claude-reported"


def test_missing_usage_fields_count_as_zero_and_a_missing_model_is_none():
    llm, _ = model(response([text_block("x")], usage=SimpleNamespace(input_tokens=3, output_tokens=None), model=None))
    reply = complete(llm)
    assert reply.usage == {
        "input_tokens": 3, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
    }
    assert reply.model_reported is None


@pytest.mark.parametrize(
    ("reason", "stop"),
    [
        ("end_turn", "end"),
        ("stop_sequence", "end"),
        ("tool_use", "tool_calls"),
        ("max_tokens", "max_tokens"),
        ("refusal", "refused"),
        ("pause_turn", "other"),
        (None, "other"),
    ],
)
def test_stop_reasons_map_to_the_neutral_words_and_keep_the_providers_own(reason, stop):
    llm, _ = model(response([text_block("x")], stop_reason=reason))
    reply = complete(llm)
    assert reply.stop == stop and reply.stop_detail == str(reason)


def test_tool_input_that_is_not_an_object_becomes_raw_arguments_not_a_crash():
    llm, _ = model(response([tool_block("t1", "search", "not an object")], stop_reason="tool_use"))
    (call,) = complete(llm).tool_calls
    assert call.arguments == {} and call.raw_arguments == '"not an object"'


# --- errors ---------------------------------------------------------------------------------


def test_transient_failures_become_transient_model_errors():
    server_error = anthropic.InternalServerError("overloaded", response=httpx.Response(529, request=REQUEST), body=None)
    rate_limit = anthropic.RateLimitError("slow down", response=httpx.Response(429, request=REQUEST), body=None)
    llm, _ = model(anthropic.APIConnectionError(request=REQUEST), server_error, rate_limit)
    for _ in range(3):
        with pytest.raises(TransientModelError):
            complete(llm)


def _status_error(cls, code):
    return cls("boom", response=httpx.Response(code, request=REQUEST), body=None)


@pytest.mark.parametrize("cls,code", [(anthropic.AuthenticationError, 401), (anthropic.PermissionDeniedError, 403)])
def test_a_refused_key_stops_with_one_line_naming_the_key_variable(cls, code):
    llm, _ = model(_status_error(cls, code), key_env="MY_CLAUDE_KEY")
    with pytest.raises(ModelUnavailableError, match=r"MY_CLAUDE_KEY") as exc:
        complete(llm)
    assert "\n" not in str(exc.value)


def test_an_unknown_model_stops_with_one_line_naming_the_model():
    llm, _ = model(_status_error(anthropic.NotFoundError, 404), name="claude-nope")
    with pytest.raises(ModelUnavailableError, match=r"'claude-nope'.*\(404\)") as exc:
        complete(llm)
    assert "\n" not in str(exc.value)


def test_a_request_option_the_sdk_does_not_accept_is_a_configuration_error():
    error = TypeError("Messages.create() got an unexpected keyword argument 'reasoning_effort'")
    client = FakeClient(error)
    settings = ModelSettings(model="claude-sonnet-5-5", key_env=None, request={"reasoning_effort": "none"})
    with pytest.raises(ModelUnavailableError) as exc:
        complete(AnthropicModel(settings, client=client))
    text = str(exc.value)
    assert "'reasoning_effort'" in text and "[<role>.request]" in text and "\n" not in text


def test_a_type_error_that_is_not_from_a_request_option_is_raised_as_it_is():
    llm, _ = model(TypeError("Messages.create() got an unexpected keyword argument 'temperature'"))
    with pytest.raises(TypeError):
        complete(llm)


def test_a_client_error_is_raised_as_it_is():
    bad = anthropic.BadRequestError("bad", response=httpx.Response(400, request=REQUEST), body=None)
    llm, _ = model(bad)
    with pytest.raises(anthropic.BadRequestError):
        complete(llm)


def test_the_model_errors_share_one_base_the_scripts_catch():
    assert issubclass(ModelUnavailableError, ModelError) and issubclass(TransientModelError, ModelError)


# --- the one client builder -----------------------------------------------------------------


@pytest.fixture(autouse=True)
def fresh_cache():
    anthropic_model._build_client.cache_clear()
    yield
    anthropic_model._build_client.cache_clear()


def test_missing_key_is_a_clear_error_naming_the_configured_variable_and_is_not_cached(monkeypatch):
    with pytest.raises(ModelUnavailableError, match="ANTHROPIC_API_KEY is not set"):
        get_client("ANTHROPIC_API_KEY")
    with pytest.raises(ModelUnavailableError, match="MY_CLAUDE_KEY is not set"):
        get_client("MY_CLAUDE_KEY")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    assert get_client("ANTHROPIC_API_KEY") is not None


def test_the_connector_reports_a_missing_key_at_the_first_call():
    llm = AnthropicModel(ModelSettings(model="m", key_env="MY_CLAUDE_KEY"))
    with pytest.raises(ModelUnavailableError, match="MY_CLAUDE_KEY"):
        complete(llm)


def test_client_is_built_once_per_key_and_address(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    assert get_client("ANTHROPIC_API_KEY") is get_client("ANTHROPIC_API_KEY")
    assert get_client("ANTHROPIC_API_KEY", "http://localhost:4000") is not get_client("ANTHROPIC_API_KEY")


def test_an_empty_key_name_means_no_key_is_needed():
    assert get_client("", "http://localhost:4000") is not None


# Class names are spelled from pieces so this file itself does not match its own scan.
_BUILDERS = "|".join(prefix + name for prefix, name in [("", "Anthropic"), ("Async", "Anthropic"), ("", "Client")])
_CONSTRUCTION = re.compile(rf"\b(?:{_BUILDERS})\s*\(|from anthropic import[^\n]*\b(?:{_BUILDERS})\b")


def test_no_other_file_builds_an_anthropic_client():
    offenders = []
    for folder in ("src", "scripts", "tests"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            if path.name in ("anthropic_model.py", "test_anthropic_model.py"):
                continue
            if _CONSTRUCTION.search(path.read_text(encoding="utf-8")):
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []


def test_request_options_from_the_setup_file_are_merged_over_the_models_json_ones():
    client = FakeClient(response([text_block("x")]))
    settings = ModelSettings(model="claude-sonnet-5-5", request={"thinking": {"type": "disabled"}, "top_k": 5})
    complete(AnthropicModel(settings, client=client))
    call = client.calls[0]
    assert call["thinking"] == {"type": "disabled"} and call["top_k"] == 5
