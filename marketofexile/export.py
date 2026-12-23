"""Export solved prices to static JSON for the web page (local now, GitHub Pages later).

    python -m marketofexile.export                     # data/prices.parquet -> site/data/*.json
    python -m marketofexile.export --hours 336         # keep 14 days of hourly history
    python -m marketofexile.export --out some/dir

Writes one small index plus one file per league:

    site/data/index.json          generated_at, reference currency, list of leagues
    site/data/<league-slug>.json  hours[] and one entry per item: latest price, changes, volume,
                                  and an hourly price series aligned to hours[] (null = no trades)

If data/forecasts.parquet exists (`forecast predict`), items with a forecast from the league's
latest hour get fc_1h / fc_3h / fc_6h (predicted % change). Older forecasts are left out.

All prices are in Exalted Orbs; the page converts to Divine/Chaos with the same-hour
Divine and Chaos prices included in the file. Run `prices solve` first.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .items import CHAOS, DIVINE, EXALTED
from .names import NAMES_CSV, display_name

log = logging.getLogger("moe.export")

SITE_DIR = Path(__file__).resolve().parent.parent / "site"
DEFAULT_HOURS = 168  # GUESS: one week of hourly history per item keeps each league file small

# GUESS: an item-hour counts as "thin" when priced from a single pair or under 50 Ex traded
# in the last 24h. The page hides thin items by default (a toggle shows them).
THIN_MIN_PAIRS = 2
THIN_MIN_VOLUME_24H = 50.0


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "league"


@lru_cache(maxsize=1)
def item_classes(path: Path = NAMES_CSV) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as f:
        return {row["item_id"]: row.get("item_class") or "" for row in csv.DictReader(f)}


def _sig(x: float | None, digits: int = 5) -> float | None:
    """Round to `digits` significant figures; NaN/None -> None (JSON null)."""
    if x is None or not np.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return float(f"{x:.{digits}g}")


def _pct_change(series: pd.Series, last_hour: pd.Timestamp, hours_back: int) -> float | None:
    """Percent change from the price `hours_back` hours ago to the latest price.

    Uses the latest observation at or before each point (up to 2 hours stale), so a quiet hour
    doesn't erase the change. None when either end is missing.
    """
    s = series.dropna()
    if s.empty:
        return None
    end = s[s.index <= last_hour]
    start = s[s.index <= last_hour - pd.Timedelta(hours=hours_back)]
    if end.empty or start.empty:
        return None
    if last_hour - end.index[-1] > pd.Timedelta(hours=2):
        return None
    if (last_hour - pd.Timedelta(hours=hours_back)) - start.index[-1] > pd.Timedelta(hours=2):
        return None
    return _sig((end.iloc[-1] / start.iloc[-1] - 1.0) * 100.0, 4)


def _forecasts_for(forecasts: pd.DataFrame | None, league: str, last_hour: pd.Timestamp) -> tuple[dict, dict | None]:
    """{item: {"fc_1h": pct, ...}} for forecasts made at the league's latest hour, plus meta."""
    if forecasts is None or forecasts.empty:
        return {}, None
    f = forecasts[forecasts["league"] == league]
    if f.empty:
        return {}, None
    origin = pd.to_datetime(f["origin"], utc=True)
    fresh = f[origin == last_hour]
    if fresh.empty:
        log.warning("%s: forecasts are from %s, prices from %s; run `forecast predict` again",
                    league, origin.max(), last_hour)
        return {}, None
    by_item: dict[str, dict] = {}
    for r in fresh.itertuples():
        by_item.setdefault(r.item, {})[f"fc_{int(r.horizon)}h"] = _sig(float(r.pred_pct), 3)
    meta = {"origin": last_hour.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "horizons": sorted(int(h) for h in fresh["horizon"].unique()),
            "model": f"GRU, average of {int(fresh['n_models'].iloc[0])} model(s)" if "n_models" in fresh else "GRU"}
    return by_item, meta


def build_league(prices: pd.DataFrame, league: str, hours: int, forecasts: pd.DataFrame | None = None) -> dict:
    df = prices[prices["league"] == league]
    last_hour = df["hour"].max()
    # Start at the first hour we have, so a short history isn't padded with empty hours.
    first_hour = max(last_hour - pd.Timedelta(hours=hours - 1), df["hour"].min())
    grid = pd.date_range(first_hour, last_hour, freq="h")
    df = df[df["hour"] >= first_hour]

    price_wide = df.pivot_table(index="hour", columns="item", values="price", aggfunc="last").reindex(grid)
    vol_wide = df.pivot_table(index="hour", columns="item", values="volume_value", aggfunc="last").reindex(grid)
    pairs_wide = df.pivot_table(index="hour", columns="item", values="n_pairs", aggfunc="last").reindex(grid)

    day_ago = last_hour - pd.Timedelta(hours=23)
    classes = item_classes()
    fc_items, fc_meta = _forecasts_for(forecasts, league, last_hour)

    items = []
    for item in price_wide.columns:
        s = price_wide[item]
        seen = s.dropna()
        if seen.empty:
            continue
        last_seen = seen.index[-1]
        vol24 = float(vol_wide.loc[vol_wide.index >= day_ago, item].fillna(0).sum())
        n_pairs = int(pairs_wide.at[last_seen, item])
        items.append({
            "id": item,
            "name": display_name(item),
            "class": classes.get(item, ""),
            "price": _sig(seen.iloc[-1]),
            "last_seen": last_seen.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "chg_1h": _pct_change(s, last_hour, 1),
            "chg_24h": _pct_change(s, last_hour, 24),
            "chg_7d": _pct_change(s, last_hour, 168) if hours >= 168 else None,
            "n_pairs": n_pairs,
            "volume_1h": _sig(vol_wide.at[last_hour, item]) if last_seen == last_hour else 0.0,
            "volume_24h": _sig(vol24),
            "thin": bool(n_pairs < THIN_MIN_PAIRS or vol24 < THIN_MIN_VOLUME_24H),
            "history": [_sig(v) for v in s.to_numpy()],
            **fc_items.get(item, {}),
        })
    items.sort(key=lambda r: -(r["volume_24h"] or 0))

    def ref_series(item_id: str) -> list[float | None]:
        if item_id in price_wide:
            return [_sig(v) for v in price_wide[item_id].to_numpy()]
        return [None] * len(grid)

    return {
        "league": league,
        "reference": EXALTED,
        "last_hour": last_hour.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hours": [h.strftime("%Y-%m-%dT%H:%M:%SZ") for h in grid],
        # Same-hour Divine and Chaos prices in Exalted, for unit conversion on the page.
        "divine": ref_series(DIVINE),
        "chaos": ref_series(CHAOS),
        "thresholds": {"thin_min_pairs": THIN_MIN_PAIRS, "thin_min_volume_24h": THIN_MIN_VOLUME_24H},
        "forecast": fc_meta,
        "items": items,
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def export(prices: pd.DataFrame, out_dir: Path, hours: int = DEFAULT_HOURS,
           leagues: list[str] | None = None, forecasts: pd.DataFrame | None = None) -> dict:
    prices = prices.copy()
    prices["hour"] = pd.to_datetime(prices["hour"], utc=True)
    if leagues:
        prices = prices[prices["league"].isin(leagues)]
    entries = []
    for league in sorted(prices["league"].unique()):
        data = build_league(prices, league, hours, forecasts)
        slug = slugify(league)
        write_json(out_dir / f"{slug}.json", data)
        entries.append({"name": league, "slug": slug, "file": f"{slug}.json",
                        "last_hour": data["last_hour"], "n_items": len(data["items"])})
        log.info("%s: %d items, last hour %s -> %s.json", league, len(data["items"]), data["last_hour"], slug)
    # Most active league first, so the page opens on it.
    order = prices.groupby("league")["volume_value"].sum().to_dict()
    entries.sort(key=lambda e: -order.get(e["name"], 0))
    index = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference": {"id": EXALTED, "name": display_name(EXALTED)},
        "leagues": entries,
    }
    write_json(out_dir / "index.json", index)
    return index


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prices", type=Path, default=None, help="default: <data-dir>/prices.parquet")
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("--out", type=Path, default=SITE_DIR / "data")
    ap.add_argument("--hours", type=int, default=DEFAULT_HOURS, help="hours of history per item")
    ap.add_argument("--league", action="append")
    ap.add_argument("--forecasts", type=Path, help="default: <data-dir>/forecasts.parquet if it exists")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path = args.prices or args.data_dir / "prices.parquet"
    if not path.exists():
        log.error("%s not found; run `python -m marketofexile.prices solve` first", path)
        return 1
    fc_path = args.forecasts or args.data_dir / "forecasts.parquet"
    forecasts = pd.read_parquet(fc_path) if fc_path.exists() else None
    if forecasts is None:
        log.info("no %s; exporting without forecasts (run `forecast predict`)", fc_path)
    export(pd.read_parquet(path), args.out, hours=args.hours, leagues=args.league, forecasts=forecasts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
