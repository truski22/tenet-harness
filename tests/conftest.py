import os
import sys
import uuid
from pathlib import Path

import pytest

from tenet_harness.testing import FakeModel, FakeProvider  # noqa: F401

# Helper servers and modules shared by tests (``import mcp_notes_server``).
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))


@pytest.fixture
def provider():
    return FakeProvider()


@pytest.fixture(scope="session")
def postgres_url():
    """A PostgreSQL server for store tests: ``TENET_TEST_POSTGRES_URL`` (set by scripts/check.sh and CI).

    Without it the Postgres tests are skipped, unless ``TENET_REQUIRE_POSTGRES=1`` (CI and check.sh), where a
    missing server is an error rather than a silent skip.
    """
    url = os.environ.get("TENET_TEST_POSTGRES_URL")
    if not url:
        if os.environ.get("TENET_REQUIRE_POSTGRES") == "1":
            pytest.fail("TENET_REQUIRE_POSTGRES=1 but TENET_TEST_POSTGRES_URL is not set.")
        pytest.skip("No PostgreSQL server: run scripts/check.sh or set TENET_TEST_POSTGRES_URL.")
    return url


@pytest.fixture
def postgres_schema(postgres_url):
    """A fresh schema per test, dropped afterwards, so tests never see each other's rows."""
    import psycopg
    from psycopg import sql

    name = f"t_{uuid.uuid4().hex[:16]}"
    yield name
    with psycopg.connect(postgres_url, autocommit=True) as db:
        db.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))
