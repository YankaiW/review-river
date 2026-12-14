"""Unit tests for ``scripts/fetch_steam_reviews.py``, run on synthetic fixtures."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest

from scripts.fetch_steam_reviews import fetch, make_get_page, parse_page, since_timestamp

FIXTURES = Path(__file__).parent / "fixtures" / "steam"


def load(name: str) -> dict[str, Any]:
    """Read one fixture page from ``tests/fixtures/steam``."""
    return json.loads((FIXTURES / name).read_text())


def fake_get_page(pages: dict[str, str]) -> Callable[[str], dict[str, Any]]:
    """Serve fixture pages by cursor, like the API but without the network."""

    def get_page(cursor: str) -> dict[str, Any]:
        return load(pages[cursor])

    return get_page


def mock_client(responses: list[httpx2.Response], requests: list[httpx2.Request]) -> httpx2.Client:
    """Client that records each request and replies with the next queued response."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return responses.pop(0)

    return httpx2.Client(transport=httpx2.MockTransport(handler))


def read_ids(path: Path) -> list[str]:
    """Review ids in a JSONL file, in file order."""
    return [json.loads(line)["review_id"] for line in path.read_text().splitlines()]


class TestParsePage:
    """Mapping of one GetAppReviews response to stored records."""

    def test_returns_trimmed_records_and_cursor(self) -> None:
        """One page maps to the seven stored fields and its cursor is passed through as is."""
        records, cursor = parse_page(load("page_1.json"), app_id=553850)

        assert cursor == "AoJw+abc/def=="
        assert [r["review_id"] for r in records] == ["1000000003", "1000000002"]
        assert records[0] == {
            "review_id": "1000000003",
            "app_id": 553850,
            "created_at": 1796817600,
            "voted_up": False,
            "votes_up": 2,
            "playtime_at_review": 610,
            "text": "Crashes to desktop every time I open the shop.",
        }


class TestFetch:
    """Paging, dedupe and stop conditions of ``fetch``."""

    def test_skips_a_review_repeated_across_pages(self, tmp_path: Path) -> None:
        """A review on two pages is written once."""
        get_page = fake_get_page(
            {
                "*": "page_1.json",
                "AoJw+abc/def==": "page_2.json",
                "AoJw+ghi/jkl==": "page_empty.json",
            }
        )
        out = tmp_path / "553850.jsonl"

        written = fetch(get_page, app_id=553850, since=0, out_path=out)

        assert written == 3
        assert read_ids(out) == ["1000000003", "1000000002", "1000000001"]

    def test_stops_at_first_review_older_than_since(self, tmp_path: Path) -> None:
        """Reviews before ``since`` are not written and no further page is requested."""
        get_page = fake_get_page(
            {
                "*": "page_1.json",
                "AoJw+abc/def==": "page_2.json",
                "AoJw+ghi/jkl==": "page_3_older.json",
            }
        )
        out = tmp_path / "553850.jsonl"

        written = fetch(get_page, app_id=553850, since=1795996800, out_path=out)

        assert written == 3
        assert read_ids(out) == ["1000000003", "1000000002", "1000000001"]

    def test_rerun_writes_nothing_new(self, tmp_path: Path) -> None:
        """A second run over the same pages writes nothing new and leaves the file unchanged."""
        get_page = fake_get_page(
            {
                "*": "page_1.json",
                "AoJw+abc/def==": "page_2.json",
                "AoJw+ghi/jkl==": "page_3_older.json",
            }
        )
        out = tmp_path / "553850.jsonl"

        written_1 = fetch(get_page, app_id=553850, since=1795996800, out_path=out)
        written_2 = fetch(get_page, app_id=553850, since=1795996800, out_path=out)

        assert written_1 == 3
        assert written_2 == 0
        assert read_ids(out) == ["1000000003", "1000000002", "1000000001"]


class TestGetPage:
    """Request shape, rate limiting and retries of the HTTP ``get_page``."""

    def test_sends_input_json_and_returns_body(self) -> None:
        """The cursor arrives unchanged inside ``input_json`` and the body is returned."""
        body = load("page_1.json")
        requests: list[httpx2.Request] = []
        client = mock_client([httpx2.Response(200, json=body)], requests)
        get_page = make_get_page(client, app_id=553850, sleep=lambda _: None)

        assert get_page("AoJw+abc/def==") == body
        assert len(requests) == 1
        assert json.loads(requests[0].url.params["input_json"]) == {
            "appid": 553850,
            "filter": 1,
            "languages": ["english"],
            "num_per_page": 100,
            "purchase_type": 1,
            "cursor": "AoJw+abc/def==",
        }

    def test_retries_after_429(self) -> None:
        """A 429 is retried after a 1s wait and the next response's body is returned."""
        body = load("page_1.json")
        requests: list[httpx2.Request] = []
        sleeps: list[float] = []
        client = mock_client([httpx2.Response(429), httpx2.Response(200, json=body)], requests)
        get_page = make_get_page(client, app_id=553850, sleep=sleeps.append)

        assert get_page("*") == body
        assert len(requests) == 2
        assert sleeps == [1]

    def test_does_not_retry_a_400(self) -> None:
        """A client error raises at once, with no retry and no wait."""
        requests: list[httpx2.Request] = []
        sleeps: list[float] = []
        client = mock_client([httpx2.Response(400)], requests)
        get_page = make_get_page(client, app_id=553850, sleep=sleeps.append)

        with pytest.raises(httpx2.HTTPStatusError):
            get_page("*")
        assert len(requests) == 1
        assert sleeps == []

    def test_gives_up_after_max_retries(self) -> None:
        """A 503 on every try raises after ``max_retries`` waits of 1, 2, 4, 8s."""
        requests: list[httpx2.Request] = []
        sleeps: list[float] = []
        client = mock_client([httpx2.Response(503)] * 5, requests)
        get_page = make_get_page(client, app_id=553850, sleep=sleeps.append)

        with pytest.raises(httpx2.HTTPStatusError):
            get_page("*")
        assert len(requests) == 5
        assert sleeps == [1, 2, 4, 8]

    def test_waits_min_interval_between_calls(self) -> None:
        """Every call after the first waits ``min_interval`` before its request."""
        body = load("page_1.json")
        requests: list[httpx2.Request] = []
        sleeps: list[float] = []
        client = mock_client(
            [httpx2.Response(200, json=body), httpx2.Response(200, json=body)], requests
        )
        get_page = make_get_page(client, app_id=553850, sleep=sleeps.append)

        get_page("*")
        get_page("AoJw+abc/def==")

        assert len(requests) == 2
        assert sleeps == [1.0]


class TestSinceTimestamp:
    """Conversion of the ``--since`` date to a unix timestamp."""

    def test_is_utc_midnight(self) -> None:
        """A date means 00:00 UTC that day, whatever the machine's timezone."""
        assert since_timestamp("2026-11-10") == 1794268800
