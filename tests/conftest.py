from tenet_harness.testing import FakeModel, FakeProvider  # noqa: F401

import pytest


@pytest.fixture
def provider():
    return FakeProvider()


@pytest.fixture(autouse=True)
def every_emitted_event_matches_its_typed_model(monkeypatch):
    """Validate every event any test stores against the typed event models."""
    from tenet_harness import parse_event
    from tenet_harness.storage import Store
    from tenet_harness.testing import InMemoryStore

    for store_class in (Store, InMemoryStore):
        original = store_class.event

        def checked(self, *args, _original=original, **kwargs):
            event = _original(self, *args, **kwargs)
            parse_event(event)
            return event

        monkeypatch.setattr(store_class, "event", checked)
