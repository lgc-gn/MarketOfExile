"""Flatten raw hourly responses into Parquet, one row per hour x league x pair.

    python -m marketofexile.parse                       # update data/pairs/*.parquet (official leagues)
    python -m marketofexile.parse --league "Conquerors of Wraeclast"   # only these leagues
    python -m marketofexile.parse --all-leagues         # keep every league, private ones too
    python -m marketofexile.parse --top-n 40            # also write data/pairs_top40.parquet
    python -m marketofexile.parse --report              # list leagues, first/last hour, pair counts

Daily files are rebuilt only when a raw file for that day is newer than the Parquet file,
so reruns after each hourly fetch are cheap.
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from . import config
from .names import display_name
from .storage import iter_raw_files, read_raw

log = logging.getLogger("moe.parse")

SCHEMA = pa.schema([
    ("hour", pa.timestamp("s", tz="UTC")),
    ("change_id", pa.int64()),
    ("league", pa.string()),
    ("market_id", pa.string()),
    ("item_a", pa.string()),
    ("item_b", pa.string()),
    ("name_a", pa.string()),   # display name, or the ID's last segment if unknown
    ("name_b", pa.string()),
    ("volume_a", pa.float64()),
    ("volume_b", pa.float64()),
    ("lowest_stock_a", pa.float64()),
    ("lowest_stock_b", pa.float64()),
    ("highest_stock_a", pa.float64()),
    ("highest_stock_b", pa.float64()),
    ("lowest_ratio_a", pa.float64()),
    ("lowest_ratio_b", pa.float64()),
    ("highest_ratio_a", pa.float64()),
    ("highest_ratio_b", pa.float64()),
    # Volume-weighted hourly rate: units of item_b per one item_a. The price signal.
    ("rate_b_per_a", pa.float64()),
])

DICT_FIELDS = ["volume_traded", "lowest_stock", "highest_stock", "lowest_ratio", "highest_ratio"]
COL_PREFIX = {
    "volume_traded": "volume",
    "lowest_stock": "lowest_stock",
    "highest_stock": "highest_stock",
    "lowest_ratio": "lowest_ratio",
    "highest_ratio": "highest_ratio",
}


def _num(v) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _pair_items(market: dict) -> tuple[str, str] | None:
    """The two item ids of a market, in market_id order.

    Verified on live data: market_id is "<itemA>|<itemB>" and the dicts use those keys. If the ids
    don't match the dict keys, fall back to the keys of volume_traded in their given order.
    """
    mid = market.get("market_id") or ""
    parts = mid.split("|")
    vol = market.get("volume_traded") or {}
    if len(parts) == 2 and (not vol or all(p in vol for p in parts)):
        return parts[0], parts[1]
    keys = list(vol.keys())
    if len(keys) == 2:
        return keys[0], keys[1]
    return None


LeagueFilter = "set[str] | Callable[[str | None], bool] | None"  # annotation only


def _league_keep(leagues) -> Callable[[str | None], bool]:
    """leagues: None = keep all, a set of names, or a predicate such as config.is_official_league."""
    if leagues is None:
        return lambda lg: True
    if callable(leagues):
        return leagues
    names = set(leagues)
    return lambda lg: lg in names


def flatten_hour(change_id: int, data: dict, leagues: LeagueFilter) -> list[dict]:
    hour = datetime.fromtimestamp(change_id, tz=timezone.utc)
    keep = _league_keep(leagues)
    rows = []
    for m in data.get("markets") or []:
        league = m.get("league")
        if not keep(league):
            continue
        items = _pair_items(m)
        if items is None:
            log.debug("%d: skipping market with unexpected shape: %r", change_id, m.get("market_id"))
            continue
        a, b = items
        row = {
            "hour": hour,
            "change_id": change_id,
            "league": league,
            "market_id": m.get("market_id"),
            "item_a": a,
            "item_b": b,
            "name_a": display_name(a),
            "name_b": display_name(b),
        }
        for field in DICT_FIELDS:
            d = m.get(field) or {}
            prefix = COL_PREFIX[field]
            row[f"{prefix}_a"] = _num(d.get(a))
            row[f"{prefix}_b"] = _num(d.get(b))
        va, vb = row["volume_a"], row["volume_b"]
        row["rate_b_per_a"] = vb / va if va and vb else None
        rows.append(row)
    return rows


def rows_to_table(rows: list[dict]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def _day_key(change_id: int) -> str:
    return datetime.fromtimestamp(change_id, tz=timezone.utc).strftime("%Y-%m-%d")


def update_daily(raw_dir: Path, pairs_dir: Path, leagues: LeagueFilter, force: bool = False) -> int:
    """Rebuild data/pairs/<day>.parquet for every day whose raw files changed. Returns days written."""
    by_day: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for cid, p in iter_raw_files(raw_dir):
        by_day[_day_key(cid)].append((cid, p))

    pairs_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for day, files in sorted(by_day.items()):
        out = pairs_dir / f"{day}.parquet"
        if not force and out.exists():
            newest = max(p.stat().st_mtime for _, p in files)
            if newest <= out.stat().st_mtime:
                continue
        rows: list[dict] = []
        for cid, p in files:
            try:
                rows.extend(flatten_hour(cid, read_raw(p), leagues))
            except Exception as e:  # a corrupt file shouldn't block the rest of the day
                log.error("failed to parse %s: %s", p, e)
        tmp = out.with_suffix(".parquet.tmp")
        pq.write_table(rows_to_table(rows), tmp, compression="zstd")
        tmp.replace(out)
        written += 1
        log.info("%s: %d hours, %d rows", day, len(files), len(rows))
    return written


def load_pairs(pairs_dir: Path) -> pa.Table:
    return ds.dataset(str(pairs_dir), format="parquet", schema=SCHEMA).to_table()


def top_items(table: pa.Table, n: int) -> list[str]:
    """Top n items by activity: number of hour x pair rows each item appears in.

    GUESS: raw volumes aren't comparable across items (4M Exalted vs 16k Divine), so we
    rank by how often an item trades instead. Revisit once prices exist (rank by value).
    """
    counts = pc.value_counts(pa.concat_arrays([
        table["item_a"].combine_chunks(), table["item_b"].combine_chunks()
    ]))
    ranked = sorted(
        ((c["values"].as_py(), c["counts"].as_py()) for c in counts),
        key=lambda x: -x[1],
    )
    return [item for item, _ in ranked[:n]]


def filter_top(table: pa.Table, items: Iterable[str]) -> pa.Table:
    keep = pa.array(list(items))
    mask = pc.and_(pc.is_in(table["item_a"], keep), pc.is_in(table["item_b"], keep))
    return table.filter(mask)


def league_report(raw_dir: Path) -> list[tuple[str, int, int, int]]:
    """(league, first change_id, last change_id, total pair rows), from the raw archive."""
    stats: dict[str, list[int]] = {}
    for cid, p in iter_raw_files(raw_dir):
        try:
            data = read_raw(p)
        except Exception as e:
            log.error("failed to read %s: %s", p, e)
            continue
        for m in data.get("markets") or []:
            lg = m.get("league")
            s = stats.setdefault(lg, [cid, cid, 0])
            s[0] = min(s[0], cid)
            s[1] = max(s[1], cid)
            s[2] += 1
    return sorted(((k, *v) for k, v in stats.items()), key=lambda r: -r[3])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("--league", action="append", help="league to keep (repeatable); default: every official league")
    ap.add_argument("--all-leagues", action="store_true", help="keep private (PL) leagues too; with --report, list them")
    ap.add_argument("--top-n", type=int, help="also write pairs_top<N>.parquet with only the top N items")
    ap.add_argument("--force", action="store_true", help="rebuild every daily file")
    ap.add_argument("--report", action="store_true", help="print leagues seen in the raw archive and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    raw_dir = args.data_dir / "raw"
    pairs_dir = args.data_dir / "pairs"

    if args.report:
        fmt = lambda t: datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        rows = league_report(raw_dir)
        if not args.all_leagues:
            hidden = [r for r in rows if not config.is_official_league(r[0])]
            rows = [r for r in rows if config.is_official_league(r[0])]
        print(f"{'league':40} {'first hour (UTC)':17} {'last hour (UTC)':17} {'pair rows':>10}")
        for lg, first, last, n in rows:
            print(f"{str(lg):40} {fmt(first):17} {fmt(last):17} {n:>10}")
        if not args.all_leagues and hidden:
            print(f"({len(hidden)} private leagues hidden, {sum(r[3] for r in hidden)} pair rows; "
                  "--all-leagues to list them)")
        return 0

    if args.all_leagues:
        leagues = None
    elif args.league:
        leagues = set(args.league)
    elif config.DEFAULT_LEAGUES:
        leagues = set(config.DEFAULT_LEAGUES)
    else:
        leagues = config.is_official_league
    n = update_daily(raw_dir, pairs_dir, leagues, force=args.force)
    log.info("wrote %d daily file(s)", n)

    if args.top_n:
        table = load_pairs(pairs_dir)
        items = top_items(table, args.top_n)
        out = args.data_dir / f"pairs_top{args.top_n}.parquet"
        filtered = filter_top(table, items)
        pq.write_table(filtered, out, compression="zstd")
        (args.data_dir / f"top{args.top_n}_items.txt").write_text(
            "".join(f"{display_name(i)}\t{i}\n" for i in items), encoding="utf-8")
        log.info("top %d items -> %s (%d rows)", args.top_n, out, filtered.num_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
