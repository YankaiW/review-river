"""Unit tests for ``scripts/fetch_steam_reviews.py``, run on synthetic fixtures."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.fetch_steam_reviews import fetch, parse_page

FIXTURES = Path(__file__).parent / "fixtures" / "steam"


def load(name: str) -> dict[str, Any]:
    """Read one fixture page from ``tests/fixtures/steam``."""
    return json.loads((FIXTURES / name).read_text())


def fake_get_page(pages: dict[str, str]) -> Callable[[str], dict[str, Any]]:
    """Serve fixture pages by cursor, like the API but without the network."""

    def get_page(cursor: str) -> dict[str, Any]:
        return load(pages[cursor])

    return get_page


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
