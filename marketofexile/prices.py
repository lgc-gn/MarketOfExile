"""Solve hourly prices from parsed pairs, and score the no-change baseline.

    python -m marketofexile.prices solve                     # data/pairs/*.parquet -> data/prices.parquet
    python -m marketofexile.prices solve --pairs data/pairs_top40.parquet
    python -m marketofexile.prices solve --residuals         # also data/pair_residuals.parquet
    python -m marketofexile.prices baseline                  # metrics table for the no-change forecast
    python -m marketofexile.prices baseline --horizons 1 3 6 --league "Conquerors of Wraeclast"

Prices are in Exalted (log_price = 0 for Exalted). Run `parse` first.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from . import baseline, config, solver
from .items import DEFAULT_REFERENCE

log = logging.getLogger("moe.prices")

PAIR_COLS = ["hour", "league", "item_a", "item_b", "volume_a", "volume_b"]


def load_pairs(path: Path) -> pd.DataFrame:
    """A single Parquet file or a directory of daily files."""
    return pd.read_parquet(path, columns=PAIR_COLS)


def cmd_solve(args) -> int:
    pairs_path = args.pairs or args.data_dir / "pairs"
    pairs = load_pairs(pairs_path)
    if args.league:
        pairs = pairs[pairs["league"].isin(args.league)]
    log.info("%d pair rows, %d hours from %s", len(pairs), pairs["hour"].nunique(), pairs_path)
    t = time.time()
    prices, resid = solver.solve_prices(pairs, reference=args.reference, return_pairs=True)
    log.info("solved %d hour x league groups in %.1fs", prices.groupby(["hour", "league"]).ngroups, time.time() - t)
    out = args.out or args.data_dir / "prices.parquet"
    prices.to_parquet(out, index=False)
    log.info("%d price rows -> %s", len(prices), out)
    if args.residuals:
        rout = args.data_dir / "pair_residuals.parquet"
        resid.to_parquet(rout, index=False)
        log.info("%d pair residual rows -> %s", len(resid), rout)
    return 0


def cmd_baseline(args) -> int:
    prices = pd.read_parquet(args.prices or args.data_dir / "prices.parquet")
    if args.league:
        prices = prices[prices["league"].isin(args.league)]
    if args.min_pairs:
        prices = prices[prices["n_pairs"] >= args.min_pairs]
    targets = baseline.make_targets(prices, horizons=tuple(args.horizons), max_staleness=args.max_staleness)
    table = baseline.report(targets, baseline.no_change(targets))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("solve", help="parsed pairs -> hourly prices")
    s.add_argument("--pairs", type=Path, help="Parquet file or directory (default: <data-dir>/pairs)")
    s.add_argument("--out", type=Path)
    s.add_argument("--league", action="append")
    s.add_argument("--reference", default=DEFAULT_REFERENCE)
    s.add_argument("--residuals", action="store_true", help="also write per-pair residuals (disagreement flags)")
    s.set_defaults(func=cmd_solve)

    b = sub.add_parser("baseline", help="score the no-change forecast")
    b.add_argument("--prices", type=Path)
    b.add_argument("--league", action="append")
    b.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6])
    b.add_argument("--max-staleness", type=int, default=2)
    b.add_argument("--min-pairs", type=int, default=0, help="drop item-hours priced from fewer pairs")
    b.set_defaults(func=cmd_baseline)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
