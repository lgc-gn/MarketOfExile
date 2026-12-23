"""Shared paths and constants. Override paths with the MOE_DATA_DIR env var."""
from __future__ import annotations

import os
import re
from pathlib import Path

API_URL = "https://web.poecdn.com/api/currency-exchange/poe2/{change_id}"

# First id of PoE2 early access (Dec 6 2024 20:00 UTC). The plan notes this hour is empty.
FIRST_CHANGE_ID = 1733515200

USER_AGENT = os.environ.get(
    "MOE_USER_AGENT",
    "MarketOfExile/0.1 (personal PoE2 price research; hourly, ~1 req/s)",
)

DATA_DIR = Path(os.environ.get("MOE_DATA_DIR", "data"))
RAW_DIR = DATA_DIR / "raw"          # gzipped JSON, one file per hour
PAIRS_DIR = DATA_DIR / "pairs"      # Parquet, one file per UTC day
STATE_FILE = DATA_DIR / "fetch_state.json"

# Official GGG leagues, checked against the raw archive on Dec 19 2026. Community-run
# private leagues that are public on the exchange always end in "(PL<number>)", e.g.
# "Timmys Hardcore League (PL66560)"; those are dropped by default.
OFFICIAL_LEAGUES = [
    # permanent
    "Standard",                     # from full release, Dec 12 2026
    "Early Access", "HC Early Access",
    # challenge leagues, softcore + hardcore
    "Dawn of the Hunt", "HC Dawn of the Hunt",                # Apr 2025
    "Rise of the Abyssal", "HC Rise of the Abyssal",          # Aug 2025
    "Fate of the Vaal", "HC Fate of the Vaal",                # Dec 2025
    "Runes of Aldur", "HC Runes of Aldur",                    # May 2026
    "Forbidden Rites", "HC Forbidden Rites",                  # Sep 2026
    "Conquerors of Wraeclast", "HC Conquerors of Wraeclast",  # Dec 2026
]

PRIVATE_LEAGUE_RE = re.compile(r"\(PL\d+\)\s*$")


def is_private_league(name: str | None) -> bool:
    return bool(name) and PRIVATE_LEAGUE_RE.search(name) is not None


def is_official_league(name: str | None) -> bool:
    """Official = not a "(PL<n>)" private league. Also true for a new GGG league not yet in
    OFFICIAL_LEAGUES, so a new league is kept without a code change (add it to the list anyway)."""
    return bool(name) and not is_private_league(name)


# Leagues kept by the parser by default: None means every official league (is_official_league).
# Set a list of names here to narrow it, or pass --league on the command line.
DEFAULT_LEAGUES: list[str] | None = None
