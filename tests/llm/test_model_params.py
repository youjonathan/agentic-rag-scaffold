import types

import pytest

from agentic_rag.llm.model_params import _load, joined_text, request_kwargs


def test_sonnet_5_5_sends_between_tools_and_no_temperature():
    assert request_kwargs("claude-sonnet-5-5", 0.2) == {"thinking": {"type": "between_tools"}}


def test_haiku_5_5_disables_thinking_and_sends_no_sampling():
    for temperature in (0, 0.2):
        assert request_kwargs("claude-haiku-5-5", temperature) == {"thinking": {"type": "disabled"}}


def test_unknown_model_gets_the_caller_temperature():
    assert request_kwargs("some-other-model", 0.3) == {"temperature": 0.3}


def test_table_validation_names_the_entry(tmp_path):
    bad = tmp_path / "models.json"
    bad.write_text('[{"id": "m", "request": {"temperature": 0.5}}]')
    with pytest.raises(ValueError, match=r"models.json\[0\].*temperature"):
        _load(bad)
    bad.write_text('[{"id": "m", "request": {}}, {"id": "m", "request": {}}]')
    with pytest.raises(ValueError, match="duplicate"):
        _load(bad)
    bad.write_text('[{"id": "m", "request": {"temperature": "caller"}}]')
    assert _load(bad)["m"]["request"] == {"temperature": "caller"}


def test_joined_text_skips_thinking_and_tool_blocks():
    content = [
        types.SimpleNamespace(type="thinking", thinking="hmm"),
        types.SimpleNamespace(type="text", text="Hello "),
        types.SimpleNamespace(type="tool_use", id="t", name="n", input={}),
        types.SimpleNamespace(type="text", text="world"),
    ]
    assert joined_text(content) == "Hello world"
