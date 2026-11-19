"""Which connector speaks to which provider: one line per provider.

A connector is a class in its own file that takes the model's `ModelSettings` and implements
`ChatModel` (`base.py`). The module is imported only when that provider is used, so a setup
that never calls Claude never loads its SDK.
"""

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

from agentic_rag.llm.base import ChatModel

if TYPE_CHECKING:
    from agentic_rag.config import ModelSettings


@dataclass(frozen=True)
class Provider:
    default_key_env: str  # the environment variable holding the key unless the setup file says otherwise
    module: str
    connector: str  # class name inside `module`


PROVIDERS: dict[str, Provider] = {
    "anthropic": Provider("ANTHROPIC_API_KEY", "agentic_rag.llm.anthropic_model", "AnthropicModel"),
    "openai_compatible": Provider(
        "OPENAI_API_KEY", "agentic_rag.llm.openai_compat_model", "OpenAICompatibleModel"
    ),
}


def get_model(settings: "ModelSettings") -> ChatModel:
    """The connector for `settings.provider`, built for `settings.model`."""
    provider = PROVIDERS.get(settings.provider)
    if provider is None:
        raise ValueError(
            f"unknown model provider {settings.provider!r}; allowed: {', '.join(PROVIDERS)}"
        )
    return getattr(import_module(provider.module), provider.connector)(settings)
