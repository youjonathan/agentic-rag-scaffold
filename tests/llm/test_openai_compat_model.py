"""The chat-completions connector: translation of the neutral messages both ways, reasoning
text, malformed tool arguments, finish-reason quirks, tools-off calls, request options, errors and
the no-key mode. The SDK client is a fake; nothing touches the network."""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from agentic_rag.config import ModelSettings
from agentic_rag.llm import openai_compat_model
from agentic_rag.llm.base import ModelUnavailableError, TransientModelError
from agentic_rag.llm.openai_compat_model import OpenAICompatibleModel, get_client, split_thinking
from agentic_rag.llm.types import Message, ToolCall, ToolSpec

REQUEST = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
TOOL = ToolSpec("search", "Search.", {"type": "object", "properties": {"q": {"type": "string"}}})
URL = "http://localhost:11434/v1"


class FakeClient:
    """`client.chat.completions.create(**kw)` returns or raises the queued items."""

    def __init__(self, *items):
        self.queue = list(items)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kw):
        self.calls.append(kw)
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def raw_call(id, name, arguments):
    return SimpleNamespace(id=id, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def reply(content="", tool_calls=None, finish="stop", usage="default", model="m-reported", **extra):
    if usage == "default":
        usage = SimpleNamespace(prompt_tokens=11, completion_tokens=7)
    message = SimpleNamespace(content=content, tool_calls=tool_calls, **extra)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage, model=model
    )


def status_error(cls, code):
    return cls("boom", response=httpx.Response(code, request=REQUEST), body=None)


def model(*items, base_url=URL, key_env=""):
    client = FakeClient(*items)
    settings = ModelSettings(model="qwen3:8b", provider="openai_compatible", base_url=base_url, key_env=key_env)
    return OpenAICompatibleModel(settings, client=client), client


def complete(llm, messages=None, **kw):
    kw.setdefault("system", "")
    kw.setdefault("max_tokens", 100)
    return llm.complete(messages=messages or [Message(role="user", text="hi")], **kw)


# --- request ----------------------------------------------------------------------------


def test_system_prompt_is_the_first_message_and_an_empty_one_is_left_out():
    llm, client = model(reply("x"), reply("x"))
    complete(llm, system="Be brief.")
    complete(llm)
    assert client.calls[0]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
    ]
    assert client.calls[1]["messages"] == [{"role": "user", "content": "hi"}]


def test_model_max_tokens_and_temperature_are_sent_and_no_temperature_when_none():
    llm, client = model(reply("x"), reply("x"))
    complete(llm, temperature=0.2, max_tokens=50)
    complete(llm, temperature=None)
    first, second = client.calls
    assert first["model"] == "qwen3:8b" and first["max_tokens"] == 50 and first["temperature"] == 0.2
    assert "temperature" not in second and "max_completion_tokens" not in first


def test_history_with_tool_calls_and_results_translates_in_order():
    history = [
        Message(role="user", text="q"),
        Message(role="assistant", text="", tool_calls=(ToolCall("c1", "search", {"q": "a"}), ToolCall("c2", "search", {"q": "b"}))),
        Message(role="tool", tool_call_id="c1", text="result a"),
        Message(role="tool", tool_call_id="c2", text="boom", is_error=True),
        Message(role="assistant", text="done"),
    ]
    llm, client = model(reply("x"))
    complete(llm, history, tools=[TOOL])
    sent = client.calls[0]["messages"]
    assert sent[1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"q": "a"}'}},
            {"id": "c2", "type": "function", "function": {"name": "search", "arguments": '{"q": "b"}'}},
        ],
    }
    assert sent[2] == {"role": "tool", "tool_call_id": "c1", "content": "result a"}
    assert sent[3] == {"role": "tool", "tool_call_id": "c2", "content": "Error: boom"}
    assert sent[4] == {"role": "assistant", "content": "done"}


def test_tools_become_function_specs_and_tool_choice_is_left_unset_when_enabled():
    llm, client = model(reply("x"))
    complete(llm, tools=[TOOL])
    call = client.calls[0]
    assert call["tools"] == [
        {"type": "function", "function": {"name": "search", "description": "Search.", "parameters": TOOL.parameters}}
    ]
    assert "tool_choice" not in call


def test_no_tools_sends_neither_tools_nor_tool_choice():
    llm, client = model(reply("x"))
    complete(llm, tools_enabled=False)
    assert "tools" not in client.calls[0] and "tool_choice" not in client.calls[0]


def test_an_empty_request_is_refused():
    llm, _ = model()
    with pytest.raises(ValueError, match="at least one message"):
        llm.complete(system="", messages=[], max_tokens=10)


# --- tools_enabled=False ----------------------------------------------------------------


def test_tools_disabled_sends_no_tools_and_no_tool_choice_even_when_history_has_tool_calls():
    # Ollama ignores tool_choice "none", so the call declares no tools at all. The earlier
    # tool calls and results stay in the history.
    history = [
        Message(role="user", text="q"),
        Message(role="assistant", tool_calls=(ToolCall("c1", "search", {"q": "a"}),)),
        Message(role="tool", tool_call_id="c1", text="result"),
        Message(role="user", text="answer now"),
    ]
    llm, client = model(reply("final"))
    result = complete(llm, history, tools=[TOOL], tools_enabled=False)
    call = client.calls[0]
    assert result.text == "final"
    assert "tools" not in call and "tool_choice" not in call
    assert [m["role"] for m in call["messages"]] == ["user", "assistant", "tool", "user"]
    assert call["messages"][1]["tool_calls"][0]["id"] == "c1"


def test_a_bad_request_with_tools_enabled_is_not_retried():
    llm, client = model(status_error(openai.BadRequestError, 400))
    with pytest.raises(openai.BadRequestError):
        complete(llm, tools=[TOOL])
    assert len(client.calls) == 1


# --- reply ------------------------------------------------------------------------------


def test_text_reply_maps_stop_usage_and_reported_model():
    llm, _ = model(reply("hello"))
    result = complete(llm)
    assert (result.text, result.stop, result.stop_detail, result.model_reported) == ("hello", "end", "stop", "m-reported")
    assert result.usage == {"input_tokens": 11, "output_tokens": 7}
    assert result.message == Message(role="assistant", text="hello")


def test_missing_usage_is_tolerated():
    llm, _ = model(reply("hello", usage=None))
    assert complete(llm).usage == {}


def test_tool_calls_are_parsed_with_their_ids():
    llm, _ = model(reply("", [raw_call("abc", "search", '{"q": "rmf"}')], finish="tool_calls"))
    result = complete(llm, tools=[TOOL])
    assert result.stop == "tool_calls"
    assert result.tool_calls == (ToolCall("abc", "search", {"q": "rmf"}),)
    assert result.message.tool_calls == result.tool_calls


def test_malformed_arguments_give_empty_arguments_and_the_raw_text():
    llm, _ = model(reply("", [raw_call("a", "search", '{"q": "unclosed')], finish="tool_calls"))
    call = complete(llm, tools=[TOOL]).tool_calls[0]
    assert call.arguments == {} and call.raw_arguments == '{"q": "unclosed'


def test_arguments_that_are_valid_json_but_not_an_object_count_as_malformed():
    llm, _ = model(reply("", [raw_call("a", "search", "[1, 2]")], finish="tool_calls"))
    call = complete(llm, tools=[TOOL]).tool_calls[0]
    assert call.arguments == {} and call.raw_arguments == "[1, 2]"


def test_empty_arguments_mean_a_call_with_none_and_an_object_is_accepted():
    llm, _ = model(
        reply("", [raw_call("a", "search", ""), raw_call("b", "search", {"q": "x"})], finish="tool_calls")
    )
    first, second = complete(llm, tools=[TOOL]).tool_calls
    assert first.arguments == {} and first.raw_arguments is None
    assert second.arguments == {"q": "x"}


def test_a_missing_id_is_generated_and_distinct_per_call():
    llm, _ = model(reply("", [raw_call(None, "search", "{}"), raw_call("", "search", "{}")], finish="tool_calls"))
    first, second = complete(llm, tools=[TOOL]).tool_calls
    assert first.id and second.id and first.id != second.id


def test_the_generated_id_pairs_with_a_tool_message_on_the_next_request():
    llm, client = model(reply("", [raw_call(None, "search", "{}")], finish="tool_calls"), reply("done"))
    first = complete(llm, tools=[TOOL])
    call = first.tool_calls[0]
    complete(llm, [Message(role="user", text="q"), first.message, Message(role="tool", tool_call_id=call.id, text="r")], tools=[TOOL])
    sent = client.calls[1]["messages"]
    assert sent[1]["tool_calls"][0]["id"] == call.id and sent[2]["tool_call_id"] == call.id


@pytest.mark.parametrize(
    ("finish", "calls", "stop"),
    [
        ("stop", False, "end"),
        ("tool_calls", True, "tool_calls"),
        ("length", False, "max_tokens"),
        ("content_filter", False, "refused"),
        ("something_new", False, "other"),
        (None, False, "other"),
        ("stop", True, "tool_calls"),  # a local server's quirk: calls present, reason "stop"
        ("something_new", True, "tool_calls"),
        ("length", True, "max_tokens"),  # the calls may be cut off
    ],
)
def test_finish_reason_mapping(finish, calls, stop):
    llm, _ = model(reply("", [raw_call("a", "search", "{}")] if calls else None, finish=finish))
    result = complete(llm, tools=[TOOL])
    assert result.stop == stop and result.stop_detail == str(finish)


def test_a_reply_with_no_choices_is_other():
    llm, _ = model(SimpleNamespace(choices=[], usage=None, model=None))
    result = complete(llm)
    assert result.stop == "other" and result.text == "" and result.tool_calls == ()


# --- reasoning --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "answer", "thinking"),
    [
        ("plain", "plain", ""),
        ("<think>hmm\nlet me see</think>\n\nParis.", "Paris.", "hmm\nlet me see"),
        ("<think>a</think>One<think>b</think> Two", "One Two", "a\nb"),
        ("Start <think>cut off by the limit", "Start", "cut off by the limit"),
        ("hidden reasoning</think>\nAnswer", "Answer", "hidden reasoning"),
        (None, "", ""),
    ],
)
def test_split_thinking(content, answer, thinking):
    assert split_thinking(content) == (answer, thinking)


def test_think_tags_never_reach_the_answer_text_and_are_kept_in_provider_state():
    llm, _ = model(reply("<think>secret plan</think>The answer."))
    result = complete(llm)
    assert result.text == "The answer." and "think" not in result.message.text
    assert result.message.provider_state == {"thinking": "secret plan"}


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_a_separate_reasoning_field_is_kept_out_of_the_text(field):
    llm, _ = model(reply("The answer.", **{field: "step by step"}))
    result = complete(llm)
    assert result.text == "The answer." and result.message.provider_state == {"thinking": "step by step"}


def test_thinking_is_never_sent_back():
    llm, client = model(reply("<think>t</think>A"), reply("B"))
    first = complete(llm)
    complete(llm, [Message(role="user", text="q"), first.message, Message(role="user", text="more")])
    assert client.calls[1]["messages"][1] == {"role": "assistant", "content": "A"}


def test_only_thinking_before_tool_calls_leaves_empty_text():
    llm, _ = model(reply("<think>use the tool</think>", [raw_call("a", "search", "{}")], finish="tool_calls"))
    result = complete(llm, tools=[TOOL])
    assert result.text == "" and result.tool_calls[0].id == "a"


# --- errors -----------------------------------------------------------------------------


def test_a_404_names_the_model_and_a_local_server_gets_the_pull_hint():
    llm, _ = model(status_error(openai.NotFoundError, 404))
    with pytest.raises(ModelUnavailableError, match=r"'qwen3:8b'.*ollama pull qwen3:8b"):
        complete(llm)


def test_a_404_from_the_providers_own_address_asks_to_check_the_model_name():
    llm, _ = model(status_error(openai.NotFoundError, 404), base_url=None, key_env="OPENAI_API_KEY")
    with pytest.raises(ModelUnavailableError) as exc:
        complete(llm)
    assert "'qwen3:8b'" in str(exc.value) and "ollama" not in str(exc.value)
    assert "model name in the setup file" in str(exc.value)


@pytest.mark.parametrize("address", ["http://localhost:11434", "http://localhost:11434/api", "http://host:8000/"])
def test_a_404_from_an_address_without_a_version_path_also_suggests_checking_the_address(address):
    llm, _ = model(status_error(openai.NotFoundError, 404), base_url=address)
    with pytest.raises(ModelUnavailableError) as exc:
        complete(llm)
    assert "\n" not in str(exc.value)
    assert "Check the address" in str(exc.value) and "http://localhost:11434/v1" in str(exc.value)
    assert "ollama pull qwen3:8b" in str(exc.value)


@pytest.mark.parametrize(
    "address", ["http://localhost:11434/v1", "http://localhost:11434/v1/", "https://generativelanguage.googleapis.com/v1beta/openai/", "https://api.groq.com/openai/v1"]
)
def test_a_404_from_an_address_with_a_version_path_keeps_to_the_model_hint(address):
    llm, _ = model(status_error(openai.NotFoundError, 404), base_url=address)
    with pytest.raises(ModelUnavailableError) as exc:
        complete(llm)
    assert "Check the address" not in str(exc.value) and "ollama pull" in str(exc.value)


def test_request_options_go_in_extra_body_as_given_and_none_means_no_extra_body():
    client = FakeClient(reply("x"), reply("y"))
    settings = ModelSettings(
        model="qwen3:8b", provider="openai_compatible", base_url=URL, key_env="",
        request={"reasoning_effort": "none", "think": False},
    )
    complete(OpenAICompatibleModel(settings, client=client))
    assert client.calls[0]["extra_body"] == {"reasoning_effort": "none", "think": False}
    plain, plain_client = model(reply("z"))
    complete(plain)
    assert "extra_body" not in plain_client.calls[0]


def test_connection_refused_names_the_server_address():
    llm, _ = model(openai.APIConnectionError(request=REQUEST))
    with pytest.raises(ModelUnavailableError, match=r"http://localhost:11434/v1.*ollama serve"):
        complete(llm)


def test_connection_error_to_the_providers_own_address_is_transient():
    llm, _ = model(openai.APIConnectionError(request=REQUEST), base_url=None, key_env="OPENAI_API_KEY")
    with pytest.raises(TransientModelError):
        complete(llm)


def test_unauthorized_names_the_key_variable():
    llm, _ = model(status_error(openai.AuthenticationError, 401), key_env="GROQ_API_KEY")
    with pytest.raises(ModelUnavailableError, match="GROQ_API_KEY"):
        complete(llm)


@pytest.mark.parametrize(
    "exc",
    [
        status_error(openai.RateLimitError, 429),
        status_error(openai.InternalServerError, 500),
        status_error(openai.InternalServerError, 503),
        openai.APITimeoutError(request=REQUEST),
    ],
)
def test_rate_limit_server_errors_and_timeouts_are_transient(exc):
    llm, _ = model(exc)
    with pytest.raises(TransientModelError):
        complete(llm)


def test_another_client_error_is_raised_as_it_is():
    llm, _ = model(status_error(openai.UnprocessableEntityError, 422))
    with pytest.raises(openai.UnprocessableEntityError):
        complete(llm)


# --- key handling -----------------------------------------------------------------------


def test_no_key_mode_passes_a_placeholder_and_reads_no_variable(monkeypatch):
    seen = []
    monkeypatch.setattr(openai_compat_model, "api_key", lambda name: seen.append(name))
    monkeypatch.setattr(openai_compat_model, "_build_client", lambda key, base_url: (key, base_url))
    assert get_client("", URL) == ("no-key-needed", URL)
    assert seen == []


def test_a_real_client_builds_without_a_key_variable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    openai_compat_model._build_client.cache_clear()
    client = get_client("", URL)
    assert isinstance(client, openai.OpenAI) and str(client.base_url).startswith(URL)
    openai_compat_model._build_client.cache_clear()


def test_a_missing_key_names_the_variable_and_the_no_key_setting(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelUnavailableError, match='OPENAI_API_KEY is not set.*key_env = ""'):
        get_client("OPENAI_API_KEY")


def test_the_default_key_variable_is_openai_api_key_and_empty_means_none():
    default = ModelSettings(model="m", provider="openai_compatible")
    assert default.key_name == "OPENAI_API_KEY"
    assert ModelSettings(model="m", provider="openai_compatible", key_env="").key_name == ""


def test_the_key_is_read_from_the_named_variable(monkeypatch):
    openai_compat_model._build_client.cache_clear()
    monkeypatch.setattr(openai_compat_model, "api_key", lambda name: {"GROQ_API_KEY": "k-groq"}.get(name))
    client = get_client("GROQ_API_KEY", "https://api.groq.com/openai/v1")
    assert client.api_key == "k-groq"
    openai_compat_model._build_client.cache_clear()


def test_json_dumps_of_arguments_round_trips():
    llm, client = model(reply("x"))
    args = {"q": "naïve", "n": [1, 2]}
    complete(llm, [Message(role="user", text="q"), Message(role="assistant", tool_calls=(ToolCall("c", "search", args),)), Message(role="tool", tool_call_id="c", text="r")], tools=[TOOL])
    assert json.loads(client.calls[0]["messages"][1]["tool_calls"][0]["function"]["arguments"]) == args
