"""Unit tests for ``scripts/index_reviews.py``."""

import json
from pathlib import Path
from typing import Any

import psycopg
import pytest
from pgvector import Vector

from review_river.embedder import FakeEmbedder
from scripts.index_reviews import index_reviews, read_reviews


class TestReadReviews:
    """Loading the fetcher's JSONL for indexing."""

    def test_drops_blank_texts(self, tmp_path: Path) -> None:
        """Empty or whitespace-only reviews are skipped; the rest keep file order."""
        path = tmp_path / "1.jsonl"
        rows = [
            {"review_id": "1", "text": "Crashes on startup"},
            {"review_id": "2", "text": "   "},
            {"review_id": "3", "text": ""},
            {"review_id": "4", "text": "Too expensive"},
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

        assert [r["review_id"] for r in read_reviews(path)] == ["1", "4"]


def record(review_id: str, text: str) -> dict[str, Any]:
    """One review as the fetcher writes it, with fixed metadata."""
    return {
        "review_id": review_id,
        "app_id": 553850,
        "created_at": 1796817600,
        "voted_up": False,
        "votes_up": 0,
        "playtime_at_review": 60,
        "text": text,
    }


RECORDS = [
    record("1", "game crashes on startup"),
    record("2", "crashes on startup again"),
    record("3", "too expensive"),
]


@pytest.mark.db
class TestIndexReviews:
    """Embedding and upserting into Postgres, then ranking by cosine distance."""

    async def test_indexes_then_ranks_by_cosine(
        self, db: psycopg.AsyncConnection[tuple[Any, ...]]
    ) -> None:
        """All rows land, across batches, and ``<=>`` orders them by meaning."""
        embedder = FakeEmbedder()

        written = await index_reviews(db, RECORDS, embedder, batch_size=2)

        (q,) = embedder.embed(["game crashes"])
        cur = await db.execute(
            "SELECT review_id FROM reviews ORDER BY embedding <=> %s", (Vector(q),)
        )
        assert written == 3
        assert [row[0] for row in await cur.fetchall()] == ["1", "2", "3"]

    async def test_rerun_writes_nothing(self, db: psycopg.AsyncConnection[tuple[Any, ...]]) -> None:
        """A second run over the same reviews inserts nothing."""
        embedder = FakeEmbedder()

        await index_reviews(db, RECORDS, embedder, batch_size=2)
        written = await index_reviews(db, RECORDS, embedder, batch_size=2)

        cur = await db.execute("SELECT COUNT(*) FROM reviews")
        assert written == 0
        assert await cur.fetchone() == (3,)
