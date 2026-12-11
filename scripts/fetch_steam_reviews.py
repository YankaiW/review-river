"""Fetch Steam reviews for one app into data/raw/<appid>.jsonl."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

Record = dict[str, Any]


def parse_page(body: dict[str, Any], app_id: int) -> tuple[list[Record], str]:
    """Turn one GetAppReviews response into stored records and the next cursor.

    Parameters
    ----------
    body : dict[str, Any]
        Raw response, wrapped in ``{"response": {...}}``.
    app_id : int
        Steam app id; the reviews themselves don't carry it.

    Returns
    -------
    records : list[Record]
        One record per review, trimmed to the stored fields.
    cursor : str
        Cursor for the next page, unchanged.
    """
    response = body["response"]
    records: list[Record] = []
    for review in response["reviews"]:
        records.append(
            {
                "review_id": review["recommendationid"],
                "app_id": app_id,
                "created_at": review["timestamp_created"],
                "voted_up": review["voted_up"],
                "votes_up": review["votes_up"],
                "playtime_at_review": review["author"]["playtime_at_review"],
                "text": review["review"],
            }
        )

    return records, response["cursor"]


def fetch(
    get_page: Callable[[str], dict[str, Any]],
    app_id: int,
    since: int,
    out_path: Path,
) -> int:
    """Page through an app's reviews, newest first, and append new ones to a JSONL file.

    Parameters
    ----------
    get_page : Callable[[str], dict[str, Any]]
        Returns one GetAppReviews response body for a cursor. The first call
        gets ``"*"``. HTTP, rate limiting and retries live here, not in
        ``fetch``.
    app_id : int
        Steam app id, stored on every record.
    since : int
        Unix timestamp (UTC). Reviews created before it are not written, and
        paging stops at the first one, because pages are sorted newest first.
    out_path : Path
        JSONL file to append to. Ids already in it are skipped, so a rerun
        resumes instead of duplicating.

    Returns
    -------
    int
        Number of records written by this call.

    Notes
    -----
    Paging stops when any of these happens:

    - the page has no reviews;
    - the returned cursor equals the one just requested;
    - a review is older than ``since``.
    """
    # load the seen ids from out_path
    seen_ids: set[str] = set()
    if out_path.exists():
        seen_ids = {json.loads(line)["review_id"] for line in out_path.read_text().splitlines()}

    cursor = "*"
    written = 0

    # open file once
    with open(out_path, "a") as f:
        while True:
            response = get_page(cursor)
            records, next_cursor = parse_page(body=response, app_id=app_id)
            # stop when there is no review inside
            if not records:
                break

            for record in records:
                # stop when the review begins to be older than the `since`
                if record["created_at"] < since:
                    return written
                if record["review_id"] not in seen_ids:
                    seen_ids.add(record["review_id"])
                    f.write(json.dumps(record) + "\n")

                    written += 1
            # stop when the next cursor is equal to the current one
            if next_cursor == cursor:
                break
            cursor = next_cursor

    return written
