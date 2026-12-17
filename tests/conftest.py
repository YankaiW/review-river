"""Shared pytest fixtures."""

import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, LiteralString, cast

import psycopg
import pytest
from pgvector.psycopg import register_vector_async
from psycopg import sql


@pytest.fixture(autouse=True)
def isolated_settings_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the developer's environment and ``.env`` out of every test.

    Runs each test from an empty temporary directory, so the relative
    ``.env`` path in ``Settings`` finds nothing, and removes any
    ``REVIEW_RIVER_*`` variables set in the shell.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Changes the working directory and environment for one test only.
    tmp_path : Path
        Empty directory unique to the test.
    """
    monkeypatch.chdir(tmp_path)
    for name in os.environ:
        if name.startswith("REVIEW_RIVER_"):
            monkeypatch.delenv(name)


# Read at import time: ``isolated_settings_env`` removes REVIEW_RIVER_* variables
# before each test runs.
DATABASE_URL = os.environ.get(
    "REVIEW_RIVER_DATABASE_URL",
    "postgresql://review_river:review_river@localhost:5432/review_river",
)
SCHEMA_SQL = Path(__file__).resolve().parent.parent / "db" / "schema.sql"


@pytest.fixture
async def db() -> AsyncIterator[psycopg.AsyncConnection[tuple[Any, ...]]]:
    """Connect to Postgres with an empty ``reviews`` table in a throwaway schema.

    Each test gets its own schema (``test_<random>``) first on the
    ``search_path``, with ``db/schema.sql`` applied in it, so code under test
    uses plain ``reviews`` and never touches the real table in ``public``.
    The schema is dropped afterwards. Needs a running database
    (``make db-up``); mark tests that use it with ``@pytest.mark.db``.

    Yields
    ------
    psycopg.AsyncConnection
        Open connection with the pgvector types registered.
    """
    schema = sql.Identifier(f"test_{uuid.uuid4().hex[:8]}")
    conn = await psycopg.AsyncConnection.connect(DATABASE_URL)
    try:
        # The extension goes in public before search_path changes, so
        # dropping the test schema never drops it.
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        await conn.execute(sql.SQL("SET search_path TO {}, public").format(schema))
        # psycopg only accepts literal SQL; the schema file is ours, so cast it.
        await conn.execute(cast(LiteralString, SCHEMA_SQL.read_text()))
        await conn.commit()
        await register_vector_async(conn)
        yield conn
    finally:
        await conn.rollback()
        await conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(schema))
        await conn.commit()
        await conn.close()
