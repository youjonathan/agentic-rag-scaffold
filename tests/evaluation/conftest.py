"""Fixtures for the evaluation tests."""

import json

import pytest
from evalfakes import ENTRIES


@pytest.fixture
def entries():
    """A fresh copy of the hand-made entries, so a test may edit them."""
    return json.loads(json.dumps(ENTRIES))
