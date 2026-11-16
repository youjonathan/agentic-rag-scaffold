"""Per-model request options for Claude, kept in data (`models.json`) rather than code.
Only `anthropic_model.py` imports this module.

Different Claude models accept different request options, and the rules change with each
release (a model may reject `temperature`, or reject one value of `thinking`). Putting them
in a table means a new model is a one-line data edit, and a request never hits a 400 for
a rule the code forgot. Each entry in `models.json`:

- `id`: the model id.
- `request`: keyword arguments sent verbatim with every `messages.create` call for that
  model. `"temperature": "caller"` would send the caller's temperature; leaving the key out
  sends none.
- `note`: why, for the reader (not used by code).

A model not in the table gets `{"temperature": temperature}`, so an arbitrary model named in
the setup file keeps working.

Facts behind the two entries (Anthropic model documentation):
- Sonnet 5.5: `thinking: {"type": "disabled"}` is a 400; the lowest setting is
  `{"type": "between_tools"}`. Forced tool use (`tool_choice` any/tool) is also a 400, which
  is why the answer loop never forces a tool.
- Haiku 5.5: omit `temperature`, `top_p` and `top_k`; adaptive thinking is on by default.
"""

import json
from pathlib import Path

_CALLER_TEMPERATURE = "caller"


def _load(path: Path) -> dict[str, dict]:
    """Read the table. A malformed file raises here, at import, not in the middle of a turn."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"{path.name}: top level must be a list")
    table: dict[str, dict] = {}
    for i, entry in enumerate(entries):
        where = f"{path.name}[{i}]"
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"]:
            raise ValueError(f"{where}: needs a non-empty string 'id'")
        if not isinstance(entry.get("request"), dict):
            raise ValueError(f"{where}: 'request' must be an object")
        if entry["request"].get("temperature", _CALLER_TEMPERATURE) != _CALLER_TEMPERATURE:
            raise ValueError(f"{where}: request.temperature must be 'caller' or absent")
        if entry["id"] in table:
            raise ValueError(f"{where}: duplicate id {entry['id']!r}")
        table[entry["id"]] = entry
    return table


_MODELS = _load(Path(__file__).with_name("models.json"))


def request_kwargs(model: str, temperature: float | None) -> dict:
    """The sampling and thinking keyword arguments `model` accepts; splat into `messages.create`.
    A `temperature` of None is never sent."""
    entry = _MODELS.get(model)
    if entry is None:
        return {} if temperature is None else {"temperature": temperature}
    kwargs = {k: v for k, v in entry["request"].items() if k != "temperature"}
    if entry["request"].get("temperature") == _CALLER_TEMPERATURE and temperature is not None:
        kwargs["temperature"] = temperature
    return kwargs


def joined_text(content) -> str:
    """The text of a response's content blocks, joined. Blocks without string `text`
    (thinking, tool use) are skipped, wherever they sit between the text blocks."""
    return "".join(block.text for block in content if isinstance(getattr(block, "text", None), str))
