"""The only place the Anthropic client is built (ruff rule TID251 bans it everywhere else).

One place means one set of timeouts, retries and key handling, and one thing for a test to
replace. The production system this design comes from had the same rule, so that every call
(answers, question rewriting, evaluation judges) could be counted and changed in one file.
"""

import functools
from typing import TYPE_CHECKING

from src.config import api_key

if TYPE_CHECKING:
    from anthropic import Anthropic


@functools.cache
def get_client() -> "Anthropic":
    """The Anthropic SDK client, built on first use and cached. The key comes from
    ANTHROPIC_API_KEY through `src.config.api_key`; a missing key is an error here, at the
    first use, not a confusing authentication failure later. (A raised error is not cached,
    so setting the key and calling again works.) The SDK's own timeout and retry defaults
    apply: transient 429 and 5xx errors are retried by the SDK itself."""
    key = api_key("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Put it in .env (see .env.example); answers and "
            "question rewriting need it."
        )
    import anthropic

    return anthropic.Anthropic(api_key=key)
