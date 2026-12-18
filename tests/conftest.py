import sys
from pathlib import Path

import pytest

from tenet_harness.testing import FakeModel, FakeProvider  # noqa: F401

# Helper servers and modules shared by tests (``import mcp_notes_server``).
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))


@pytest.fixture
def provider():
    return FakeProvider()
