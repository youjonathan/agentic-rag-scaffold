"""Two small rules the model-facing code and the document list both follow, kept in one place
so they cannot drift apart. This module imports nothing from the repo, so anything can import it."""

import re

_WHITESPACE_RUN = re.compile(r"\s+")


def not_given(value: object) -> bool:
    """None, an empty or blank string and an empty list, tuple or object all mean "this
    argument was not given": weaker models send `[]` or `""` for a field they do not use, and
    treating that as a real (empty) filter would search nothing."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return isinstance(value, list | tuple | dict) and not value


def normalize_heading(heading: str) -> str:
    """A heading as compared: case and runs of whitespace ignored, nothing looser. Every
    section match (`read_section`, the `section` filter) goes through this one function."""
    return _WHITESPACE_RUN.sub(" ", heading).strip().casefold()
