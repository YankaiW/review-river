"""Unit tests for ``scripts/fetch_steam_reviews.py``, run on synthetic fixtures."""

import json
from pathlib import Path
from typing import Any

from scripts.fetch_steam_reviews import parse_page

FIXTURES = Path(__file__).parent / "fixtures" / "steam"


def load(name: str) -> dict[str, Any]:
    """Read one fixture page from ``tests/fixtures/steam``."""
    return json.loads((FIXTURES / name).read_text())


def test_parse_page_returns_trimmed_records_and_cursor() -> None:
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
