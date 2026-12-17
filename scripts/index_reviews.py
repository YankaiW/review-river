"""Embed fetched Steam reviews and store them in Postgres for search."""

import argparse
import asyncio
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector_async

from review_river.config import Settings
from review_river.embedder import Embedder, FastEmbedEmbedder

Conn = psycopg.AsyncConnection[tuple[Any, ...]]


INSERT_QUERY = """
    INSERT INTO reviews
        (review_id, app_id, created_at, voted_up, votes_up, playtime_at_review, text, embedding)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (review_id) DO NOTHING
    """


def read_reviews(path: Path) -> list[dict[str, Any]]:
    """Load a fetcher JSONL file, dropping reviews with blank text.

    Parameters
    ----------
    path : Path
        JSONL file written by ``fetch_steam_reviews.py``, one review per line.

    Returns
    -------
    list[dict[str, Any]]
        Reviews in file order, without those whose text is empty or whitespace.
    """
    reviews = [json.loads(line) for line in path.read_text().splitlines()]

    return [r for r in reviews if r["text"].strip()]


async def existing_ids(conn: Conn, ids: Sequence[str]) -> set[str]:
    """Return the ids among ``ids`` that are already in ``reviews``.

    Parameters
    ----------
    conn : Conn
        Open connection; ``reviews`` resolves through its ``search_path``.
    ids : Sequence[str]
        Review ids to look up, sent as one array parameter.

    Returns
    -------
    set[str]
        The subset of ``ids`` present in the table.
    """
    query = "SELECT review_id FROM reviews WHERE review_id = ANY(%s)"
    cur = await conn.execute(query, (ids,))
    return {row[0] for row in await cur.fetchall()}


async def upsert(
    conn: Conn, records: Sequence[dict[str, Any]], vectors: Sequence[list[float]]
) -> int:
    """Insert reviews with their embeddings, skipping ids that already exist.

    Does not commit; the caller decides the transaction boundary.

    Parameters
    ----------
    conn : Conn
        Open connection with pgvector types registered.
    records : Sequence[dict[str, Any]]
        Reviews as read from the fetcher JSONL; ``created_at`` is unix seconds.
    vectors : Sequence[list[float]]
        One embedding per record, in the same order.

    Returns
    -------
    int
        Rows actually inserted; conflicts are not counted.
    """
    params: list[tuple[Any, ...]] = []
    for record, vector in zip(records, vectors, strict=True):
        params.append(
            (
                record["review_id"],
                record["app_id"],
                datetime.fromtimestamp(record["created_at"], UTC),
                record["voted_up"],
                record["votes_up"],
                record["playtime_at_review"],
                record["text"],
                Vector(vector),
            )
        )

    async with conn.cursor() as cur:
        await cur.executemany(INSERT_QUERY, params)
        return cur.rowcount


async def index_reviews(
    conn: Conn, records: Sequence[dict[str, Any]], embedder: Embedder, batch_size: int = 256
) -> int:
    """Embed and store reviews not yet in the table, committing per batch.

    Ids already stored are filtered out before embedding, so a rerun embeds
    nothing it has done before and a crash loses at most one batch.

    Parameters
    ----------
    conn : Conn
        Open connection with pgvector types registered.
    records : Sequence[dict[str, Any]]
        Reviews as returned by ``read_reviews``.
    embedder : Embedder
        Turns review texts into vectors of the table's dimension.
    batch_size : int, default 256
        Reviews embedded, inserted and committed together.

    Returns
    -------
    int
        Rows inserted across all batches.
    """
    seen = await existing_ids(conn, [r["review_id"] for r in records])
    new = [r for r in records if r["review_id"] not in seen]

    written = 0
    for batch in batched(new, batch_size):
        vectors = embedder.embed([r["text"] for r in batch])
        written += await upsert(conn, batch, vectors)
        await conn.commit()

    return written


async def run(paths: Sequence[Path], batch_size: int) -> None:
    """Index each JSONL file into Postgres and print rows written and rows/s.

    Parameters
    ----------
    paths : Sequence[Path]
        Fetcher JSONL files, indexed in order over one connection.
    batch_size : int
        Reviews embedded, inserted and committed together.
    """
    settings = Settings()
    embedder = FastEmbedEmbedder()
    async with await psycopg.AsyncConnection.connect(settings.database_url) as conn:
        await register_vector_async(conn)

        for path in paths:
            records = read_reviews(path)
            t0 = time.perf_counter()
            n = await index_reviews(conn, records, embedder, batch_size)
            dt = time.perf_counter() - t0
            print(f"{path.name}: {n} new of {len(records)} in {dt:.1f}s ({n / dt:.0f} rows/s)")


def main() -> None:
    """Parse the command line and run the indexer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", type=Path, nargs="+", help="fetcher JSONL files, e.g. data/raw/*.jsonl"
    )
    parser.add_argument(
        "--batch-size", type=int, default=256, help="reviews embedded and committed together"
    )
    args = parser.parse_args()
    asyncio.run(run(args.paths, args.batch_size))


if __name__ == "__main__":
    main()
