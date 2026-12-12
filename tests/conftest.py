import pytest

from tenet_harness.testing import FakeModel, FakeProvider  # noqa: F401


@pytest.fixture
def provider():
    return FakeProvider()
