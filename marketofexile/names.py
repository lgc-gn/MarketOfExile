"""Item ID -> display name lookup.

Table built from the RePoE fork PoE2 export (marketofexile/data/item_names.csv). Look items up
by full ID; unknown IDs fall back to the raw ID's last path segment so nothing is dropped.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

NAMES_CSV = Path(__file__).parent / "data" / "item_names.csv"


@lru_cache(maxsize=1)
def name_table(path: Path = NAMES_CSV) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as f:
        return {row["item_id"]: row["display_name"] for row in csv.DictReader(f) if row["display_name"]}


def display_name(item_id: str) -> str:
    name = name_table().get(item_id)
    if name:
        return name
    return item_id.rsplit("/", 1)[-1] if item_id else item_id
