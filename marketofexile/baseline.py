"""No-change forecast baseline (pipeline step 5, first model) and shared metrics.

Forecast: log_price(t + h) = log_price(t), i.e. predicted change = 0.
Every later model is scored with `evaluate` on the same (origin, horizon)
rows that `make_targets` produces, so the comparison is like for like.

Missing hours: a currency only has a price in hours where it traded.
  - The origin price may be carried forward up to `max_staleness` hours
    (GUESS: 2), since a model running live would also only have the last
    traded price.
  - The target must be an actually observed price at exactly t + h; we never
    score against a filled-in value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FLAT_EPS = 0.005  # GUESS: moves under ~0.5% count as "flat" for direction metrics


def hour_seconds(hours: pd.Series) -> pd.Series:
    """Hours as Unix seconds, whether the column holds ints or (tz-aware) timestamps."""
    if pd.api.types.is_datetime64_any_dtype(hours):
        h = hours.dt.tz_convert("UTC") if hours.dt.tz is not None else hours.dt.tz_localize("UTC")
        return (h - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
    return hours.astype("int64")


def make_targets(
    prices: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 6),
    max_staleness: int = 2,
) -> pd.DataFrame:
    """Build one row per (league, item, origin hour, horizon) with an observed target.

    Columns: league, item, origin (Unix seconds), horizon, origin_log_price,
             staleness, target_log_price, actual_change.
    """
    prices = prices.assign(hour=hour_seconds(prices["hour"]))
    out = []
    for (league, item), g in prices.groupby(["league", "item"], sort=False):
        s = g.set_index("hour")["log_price"].sort_index()
        s = s[~s.index.duplicated(keep="last")]
        if len(s) < 2:
            continue
        grid = np.arange(s.index.min(), s.index.max() + 3600, 3600)
        full = s.reindex(grid)
        observed = full.notna().to_numpy()
        last_obs = pd.Series(np.where(observed, grid, np.nan), index=grid).ffill()
        filled = full.ffill(limit=max_staleness) if max_staleness > 0 else full
        staleness = ((grid - last_obs.to_numpy()) // 3600)
        for h in horizons:
            if h >= len(grid):
                continue
            origin_lp = filled.to_numpy()[:-h]
            target_lp = full.to_numpy()[h:]
            ok = ~np.isnan(origin_lp) & ~np.isnan(target_lp)
            if not ok.any():
                continue
            out.append(pd.DataFrame({
                "league": league,
                "item": item,
                "origin": grid[:-h][ok],
                "horizon": h,
                "origin_log_price": origin_lp[ok],
                "staleness": staleness[:-h][ok].astype(int),
                "target_log_price": target_lp[ok],
            }))
    if not out:
        return pd.DataFrame(columns=["league", "item", "origin", "horizon", "origin_log_price",
                                     "staleness", "target_log_price", "actual_change"])
    df = pd.concat(out, ignore_index=True)
    df["actual_change"] = df["target_log_price"] - df["origin_log_price"]
    return df


def no_change(targets: pd.DataFrame) -> pd.Series:
    """The baseline's predicted log-price change: always zero."""
    return pd.Series(0.0, index=targets.index, name="pred_change")


def evaluate(pred_change: pd.Series, actual_change: pd.Series, eps: float = FLAT_EPS) -> dict:
    """Metrics shared by every model. Errors are in log units (0.01 ~ 1%).

    dir_acc:      share of rows with a non-flat actual move where the model
                  called the right direction. A flat prediction counts as
                  wrong, so no-change scores 0 here by construction.
    dir_acc_called: same, but only over rows where the model made a call
                  (non-flat prediction). NaN for no-change.
    coverage:     share of non-flat rows where the model made a call.
    """
    p = np.asarray(pred_change, float)
    a = np.asarray(actual_change, float)
    err = p - a
    moved = np.abs(a) >= eps
    called = np.abs(p) >= eps
    right = np.sign(p) == np.sign(a)
    n_moved = int(moved.sum())
    n_called = int((moved & called).sum())
    return {
        "n": int(len(a)),
        "mae": float(np.mean(np.abs(err))) if len(a) else np.nan,
        "rmse": float(np.sqrt(np.mean(err**2))) if len(a) else np.nan,
        "median_ae": float(np.median(np.abs(err))) if len(a) else np.nan,
        "share_flat": float(1 - moved.mean()) if len(a) else np.nan,
        "dir_acc": float((moved & called & right).sum() / n_moved) if n_moved else np.nan,
        "dir_acc_called": float((moved & called & right).sum() / n_called) if n_called else np.nan,
        "coverage": float(n_called / n_moved) if n_moved else np.nan,
    }


def report(targets: pd.DataFrame, pred_change: pd.Series, by: tuple[str, ...] = ("league", "horizon")) -> pd.DataFrame:
    """Metrics table grouped by `by`."""
    df = targets.assign(pred_change=np.asarray(pred_change, float))
    rows = []
    for key, g in df.groupby(list(by), sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **evaluate(g["pred_change"], g["actual_change"])})
    return pd.DataFrame(rows)
