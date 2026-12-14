"""Fetch Steam reviews for one app into data/raw/<appid>.jsonl."""

import argparse
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2

Record = dict[str, Any]


URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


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


def make_get_page(
    client: httpx2.Client,
    app_id: int,
    *,
    sleep: Callable[[float], None] = time.sleep,
    min_interval: float = 1.0,
    max_retries: int = 4,
) -> Callable[[str], dict[str, Any]]:
    """Build the ``get_page`` that ``fetch`` calls, backed by the GetAppReviews API.

    Parameters
    ----------
    client : httpx2.Client
        HTTP client; tests pass one with a ``MockTransport``.
    app_id : int
        Steam app id to request reviews for.
    sleep : Callable[[float], None], optional
        Waits the given number of seconds. Tests pass a recorder so they run
        instantly. Default ``time.sleep``.
    min_interval : float, optional
        Seconds to wait before every request except the first. Default 1.0.
    max_retries : int, optional
        Retries after a 429 or 5xx response, with waits of 1, 2, 4, ... seconds.
        Default 4.

    Returns
    -------
    Callable[[str], dict[str, Any]]
        Takes a cursor (``"*"`` for the first page) and returns the response body.

    Notes
    -----
    English reviews only, newest first (``filter`` 1), 100 per page, all
    purchase types. The payload goes in a single ``input_json`` query
    parameter; passing it through ``params=`` lets httpx2 encode the cursor's
    ``+``, ``/`` and ``=``. Any other non-2xx response raises
    ``httpx2.HTTPStatusError`` at once, and so does the last failed retry.
    """
    first_call = True

    def get_page(cursor: str) -> dict[str, Any]:
        nonlocal first_call
        if not first_call:
            sleep(min_interval)
        first_call = False
        payload: dict[str, Any] = {
            "appid": app_id,
            "filter": 1,
            "languages": ["english"],
            "num_per_page": 100,
            "purchase_type": 1,
            "cursor": cursor,
        }
        for attempt in range(max_retries + 1):
            response = client.get(URL, params={"input_json": json.dumps(payload)})
            status = response.status_code
            if status in RETRY_STATUSES and attempt < max_retries:
                sleep(2**attempt)
                continue
            response.raise_for_status()
            return response.json()
        raise AssertionError("unreachable")

    return get_page


def since_timestamp(date: str) -> int:
    """Convert a ``YYYY-MM-DD`` date to the unix timestamp of 00:00 UTC that day.

    Parameters
    ----------
    date : str
        ISO date, e.g. ``"2026-11-10"``.

    Returns
    -------
    int
        Seconds since the epoch, independent of the machine's timezone.
    """
    return int(datetime.fromisoformat(date).replace(tzinfo=UTC).timestamp())


def main() -> None:
    """Fetch one app's reviews since a date into a JSONL file and print the count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("appid", type=int, help="Steam app id, e.g. 553850 (Helldivers 2)")
    parser.add_argument(
        "--since",
        required=True,
        metavar="YYYY-MM-DD",
        help="fetch reviews created on or after this date (00:00 UTC)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="JSONL file to append to (default: data/raw/<appid>.jsonl)",
    )
    args = parser.parse_args()
    out = args.out or Path("data/raw") / f"{args.appid}.jsonl"

    out.parent.mkdir(parents=True, exist_ok=True)

    with httpx2.Client(timeout=30) as client:
        written = fetch(
            make_get_page(client, args.appid), args.appid, since_timestamp(args.since), out
        )
        print(f"{written} new reviews -> {out}")


if __name__ == "__main__":
    main()
