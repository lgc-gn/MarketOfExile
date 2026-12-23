"""Sliding-window dataset for forecasting (pipeline step 4).

One row per (league, item, origin hour, horizon). The rows are exactly the ones
`baseline.make_targets` produces, so every model is scored on the same rows as
the no-change baseline. Features only use information available at the origin
hour (prices up to and including that hour); the target is the observed
log-price change `horizon` hours later.

Feature groups (all per item, per league, on an hourly grid):
  - price history: returns over 1/3/6/12/24 h, distance from 6/24/72 h moving
    averages, realized volatility of 1 h returns over 6/24 h
  - liquidity: traded value and pair count at the origin and summed over 6/24 h,
    hours since the last trade, solver residual spread
  - stock depth (only if pairs are given): summed listed stock across the
    item's markets, as a rough depth signal (GGG doesn't define stock)
  - market: median 1 h and 24 h return across the item universe that hour,
    which picks up moves of the reference currency (Exalted) itself
  - calendar: hour of day, day of week, hours since league start

`hourly_features` returns the same features for every hour of the grid (not
just rows with a target); the GRU in `gru.py` reads windows of it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baseline import hour_seconds, make_targets
from .items import DEFAULT_REFERENCE

H = 3600
RET_LAGS = (1, 3, 6, 12, 24)
MA_WINDOWS = (6, 24, 72)
VOL_WINDOWS = (6, 24)

KEY_COLS = ["league", "item", "origin"]
TARGET_COL = "actual_change"


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Model inputs: everything that isn't a key, the target or a bookkeeping column."""
    skip = set(KEY_COLS) | {TARGET_COL, "target_log_price", "liquid_rank"}
    return [c for c in df.columns if c not in skip]


def item_universe(prices: pd.DataFrame, top_n: int | None, reference: str = DEFAULT_REFERENCE) -> pd.DataFrame:
    """Rank items per league by total traded value (Exalted). Returns league, item, liquid_rank (1 = most traded).

    The reference item is pinned at log price 0, so it has nothing to forecast and is left out.
    GUESS: ranking over the whole period, not just the training part. That only
    picks which items get scored (same for every model), never feeds a prediction.
    """
    v = (prices[prices["item"] != reference]
         .groupby(["league", "item"], sort=False)["volume_value"].sum()
         .reset_index())
    v["liquid_rank"] = v.groupby("league")["volume_value"].rank(ascending=False, method="first").astype(int)
    if top_n:
        v = v[v["liquid_rank"] <= top_n]
    return v[["league", "item", "liquid_rank"]]


def stock_by_item(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per hour, league, item: log1p of summed listed stock over all of the item's markets.

    GUESS: stock = midpoint of lowest_stock and highest_stock on the item's side of each pair.
    """
    sides = []
    for s in ("a", "b"):
        cols = [f"lowest_stock_{s}", f"highest_stock_{s}"]
        if not set(cols) <= set(pairs.columns):
            return pd.DataFrame(columns=["hour", "league", "item", "log_stock"])
        sides.append(pd.DataFrame({
            "hour": hour_seconds(pairs["hour"]),
            "league": pairs["league"],
            "item": pairs[f"item_{s}"],
            "stock": pairs[cols].astype(float).mean(axis=1),
        }))
    st = pd.concat(sides).groupby(["hour", "league", "item"], sort=False)["stock"].sum().reset_index()
    st["log_stock"] = np.log1p(st.pop("stock").clip(lower=0))
    return st


def _item_features(g: pd.DataFrame, league_start: int) -> pd.DataFrame:
    """Hourly-grid features for one league x item. g: rows of prices with int `hour`."""
    g = g.sort_values("hour").drop_duplicates("hour", keep="last").set_index("hour")
    grid = np.arange(g.index.min(), g.index.max() + H, H)
    f = g.reindex(grid)
    observed = f["log_price"].notna()
    lp = f["log_price"].ffill()  # last traded price; history features use it
    last_obs = pd.Series(np.where(observed, grid, np.nan), index=grid).ffill()

    out = pd.DataFrame(index=pd.Index(grid, name="origin"))
    out["origin_log_price"] = lp
    out["staleness"] = (grid - last_obs.to_numpy()) // H
    for k in RET_LAGS:
        out[f"ret_{k}"] = lp - lp.shift(k)
    for k in MA_WINDOWS:
        out[f"dev_ma_{k}"] = lp - lp.rolling(k, min_periods=max(2, k // 2)).mean()
    r1 = lp.diff()
    for k in VOL_WINDOWS:
        out[f"vol_{k}"] = r1.rolling(k, min_periods=max(2, k // 2)).std()

    value = f["volume_value"].fillna(0.0)
    out["log_value"] = np.log1p(value)
    out["log_value_6"] = np.log1p(value.rolling(6, min_periods=1).sum())
    out["log_value_24"] = np.log1p(value.rolling(24, min_periods=1).sum())
    out["n_pairs"] = f["n_pairs"].fillna(0)
    out["n_pairs_24"] = f["n_pairs"].fillna(0).rolling(24, min_periods=1).mean()
    out["resid_std"] = f["resid_std"]
    if "log_stock" in f:
        out["log_stock"] = f["log_stock"]
        out["log_stock_24"] = f["log_stock"].rolling(24, min_periods=1).mean()

    t = pd.to_datetime(grid, unit="s", utc=True)
    out["hour_of_day"] = t.hour
    out["day_of_week"] = t.dayofweek
    out["hours_since_start"] = (grid - league_start) // H
    return out


def hourly_features(
    prices: pd.DataFrame,
    pairs: pd.DataFrame | None = None,
    top_n: int | None = 50,
    reference: str = DEFAULT_REFERENCE,
    league_start: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-hour feature grid for the item universe: every hour from an item's first to last
    trade, not only hours with a target. Returns (feats, universe, prices limited to the universe).

    The GRU reads windows of this grid; `build_dataset` keeps only the rows with a target.
    """
    prices = prices.assign(hour=hour_seconds(prices["hour"]))
    uni = item_universe(prices, top_n, reference)
    starts = prices.groupby("league")["hour"].min().to_dict()
    if league_start:
        starts.update(league_start)
    prices = prices.merge(uni, on=["league", "item"])
    if pairs is not None and len(pairs):
        prices = prices.merge(stock_by_item(pairs), on=["hour", "league", "item"], how="left")

    feats = pd.concat(
        [_item_features(g, starts[lg]).assign(league=lg, item=it).reset_index()
         for (lg, it), g in prices.groupby(["league", "item"], sort=False)],
        ignore_index=True,
    )
    # Market-wide moves: median across the universe that hour (includes the item itself; fine for 20+ items).
    for k in (1, 24):
        feats[f"mkt_ret_{k}"] = feats.groupby(["league", "origin"])[f"ret_{k}"].transform("median")
    return feats, uni, prices


def build_dataset(
    prices: pd.DataFrame,
    pairs: pd.DataFrame | None = None,
    horizons: tuple[int, ...] = (1, 3, 6),
    max_staleness: int = 2,
    top_n: int | None = 50,
    reference: str = DEFAULT_REFERENCE,
    league_start: dict[str, int] | None = None,
) -> pd.DataFrame:
    """prices (from `prices solve`) [+ pairs for stock depth] -> one row per target with features.

    top_n: build only for the N most traded items per league (GUESS: 50). The
    full backfill has ~700 items, most of them thin; this keeps memory small.
    Score on a tighter subset with `liquid_rank` (e.g. <= 20).
    league_start: first hour (Unix s) per league. GUESS default: the league's first
    hour in `prices`, which is right once the backfill covers the league's launch.
    """
    feats, uni, prices = hourly_features(prices, pairs, top_n, reference, league_start)
    targets = make_targets(prices, horizons=horizons, max_staleness=max_staleness)
    targets = targets.drop(columns=["origin_log_price", "staleness"])  # recomputed in feats, same values
    df = targets.merge(feats, on=KEY_COLS, how="left").merge(uni, on=["league", "item"])
    return df.sort_values(["origin", "league", "item", "horizon"], ignore_index=True)


def is_softcore_challenge(league: str) -> bool:
    """Softcore leagues worth training on: not hardcore, not Standard (a few days old, thin)."""
    return not league.startswith("HC ") and league != "Standard"


def league_start_val(league, origin, horizon, val_hours: int = 168):
    """Validation set that looks like the test: the first `val_hours` of the training league
    that started last (e.g. Forbidden Rites when testing Conquerors of Wraeclast).

    Returns (fit mask, val mask, validation league). Fit drops every row, in any league, whose
    origin-to-target span touches the validation window, so Early Access running alongside
    doesn't hand the model that week's market moves. Rows after the window stay in fit.
    """
    league = np.asarray(league)
    origin = np.asarray(origin)
    starts = pd.Series(origin).groupby(league).min()
    vl, vs = starts.idxmax(), int(starts.max())
    ve = vs + val_hours * H
    val = (league == vl) & (origin < ve)
    fit = ~((origin + np.asarray(horizon) * H >= vs) & (origin < ve))
    return fit, val, vl


def time_split(
    df: pd.DataFrame,
    test_frac: float = 0.25,
    test_league: str | None = None,
    earlier_softcore: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test split that never lets a training target overlap the test period.

    test_league: train on every other league, test on this one (the plan's
    "train on earlier leagues, test on the current one"; needs the full backfill).
    earlier_softcore (with test_league): train only on softcore leagues (no HC, no
    Standard), and only on rows whose target hour is before the test league's first
    hour. Early Access runs alongside every league, so without the time cut it would
    hand the model market-wide moves from the test period.
    Otherwise chronological: the last `test_frac` of hours is the test set, and
    training rows whose target hour (origin + horizon) falls in it are dropped.
    """
    if test_league is not None:
        test = df[df["league"] == test_league]
        train = df[df["league"] != test_league]
        if earlier_softcore:
            if test.empty:
                return train.iloc[:0], test
            start = test["origin"].min()
            train = train[train["league"].map(is_softcore_challenge)
                          & (train["origin"] + train["horizon"] * H < start)]
        return train, test
    hours = np.sort(df["origin"].unique())
    cutoff = hours[int(len(hours) * (1 - test_frac))]
    train = df[df["origin"] + df["horizon"] * H < cutoff]
    test = df[df["origin"] >= cutoff]
    return train, test
