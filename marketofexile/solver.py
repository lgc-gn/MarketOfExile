"""Hourly price solver (pipeline step 3).

Input: the parser's pair frame (one row per hour x league x pair, columns
hour, league, item_a, item_b, volume_a, volume_b; other columns are ignored).
Output: one log price per item per hour per league, in reference units.

Each traded pair gives one noisy observation of a price ratio. If A and B are
the two items, `volume_a` units of A changed hands for `volume_b` units of B,
so the volume-weighted rate is

    price(A) / price(B) = volume_b / volume_a
    =>  x_A - x_B = log(volume_b / volume_a)        with x = log price

Stacking every pair gives an overdetermined linear system. We solve it by
weighted least squares with one reference currency pinned at x = 0, so all
prices come out in units of the reference (Exalted by default).

Weighting (GUESSES, worth revisiting once real history is available):
  1. Pass 0 uses weight log1p(min(volume_a, volume_b)) because prices are not
     known yet and raw unit counts are not comparable across items.
  2. Later passes weight each pair by (traded value in reference units) **
     weight_power, taking the smaller side so junk pairs don't inflate their
     own value. Default power 1.0. Checked on 52 real hours (Dec 16-18 2026,
     Conquerors of Wraeclast): with sqrt weights the hundreds of thin pairs
     against Exalted outvoted the big Divine/Exalted market and put Divine at
     ~190 Ex vs ~247 direct; power 1.0 gives ~231 (median gap 6%). The rest
     of the gap is real: the market is not arbitrage-free (Divine -> Chaos ->
     Exalted ran ~12% above direct in the last hour).
  3. Huber reweighting on residuals (k = 1.345 robust sigmas) damps junk pairs
     such as misclick trades, which the plan saw in the ratio fields.

Only the connected component containing the reference currency can be priced;
other items are dropped for that hour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .items import DEFAULT_REFERENCE

# Output of solve_prices. `hour` is carried through from the pair frame unchanged.
PRICE_COLUMNS = ["hour", "league", "item", "log_price", "price", "n_pairs", "volume_value", "resid_std"]

HUBER_K = 1.345  # GUESS: textbook value, 95% efficiency under Gaussian noise
MIN_SCALE = 0.01  # GUESS: floor on the robust residual scale (~1%), so a near-perfect fit
                  # does not switch off outlier damping or flag tiny gaps as outliers


@dataclass
class HourSolution:
    prices: pd.DataFrame  # one row per item, PRICE_COLUMNS
    pairs: pd.DataFrame   # input pairs + fitted_log_rate, observed_log_rate, residual, weight


def _component(items_a: np.ndarray, items_b: np.ndarray, n: int, root: int) -> np.ndarray:
    """Boolean mask of nodes connected to `root` (union-find)."""
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in zip(items_a, items_b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    r = find(root)
    return np.array([find(i) == r for i in range(n)])


def _traded_value(va, vb, xa, xb):
    """Value moved by a pair, in reference units: the smaller of the two sides.

    For a pair that agrees with the solved prices both sides are equal. For a
    junk pair (e.g. a 1:1 Divine/Exalted misclick) the overpaid side looks
    huge, so taking the min stops junk from earning a big weight.
    """
    return np.minimum(va * np.exp(xa), vb * np.exp(xb))


def _wls(ia: np.ndarray, ib: np.ndarray, y: np.ndarray, w: np.ndarray, n: int, ref: int) -> np.ndarray:
    """Solve min sum w (x[ia] - x[ib] - y)^2 with x[ref] = 0.

    The normal equations of this problem are a weighted graph Laplacian, so we
    build the n x n system directly instead of the (pairs x items) design
    matrix. Pinning the reference removes the one-dimensional null space.
    """
    L = np.zeros((n, n))
    np.add.at(L, (ia, ia), w)
    np.add.at(L, (ib, ib), w)
    np.add.at(L, (ia, ib), -w)
    np.add.at(L, (ib, ia), -w)
    rhs = np.bincount(ia, weights=w * y, minlength=n) - np.bincount(ib, weights=w * y, minlength=n)
    keep = np.arange(n) != ref
    x = np.zeros(n)
    x[keep] = np.linalg.solve(L[np.ix_(keep, keep)], rhs[keep])
    return x


def solve_hour(
    pairs: pd.DataFrame,
    reference: str = DEFAULT_REFERENCE,
    n_iter: int = 5,
    robust: bool = True,
    weight_power: float = 1.0,
) -> HourSolution | None:
    """Solve one hour of one league. Returns None if the reference did not trade."""
    df = pairs[(pairs["volume_a"] > 0) & (pairs["volume_b"] > 0) & (pairs["item_a"] != pairs["item_b"])]
    if df.empty:
        return None
    hour = df["hour"].iloc[0]
    league = df["league"].iloc[0]

    items, codes = np.unique(np.concatenate([df["item_a"].values, df["item_b"].values]), return_inverse=True)
    if reference not in items:
        return None
    m = len(df)
    ia, ib = codes[:m], codes[m:]
    ref = int(np.searchsorted(items, reference))

    keep_nodes = _component(ia, ib, len(items), ref)
    keep = keep_nodes[ia] & keep_nodes[ib]
    df = df[keep].reset_index(drop=True)
    items = items[keep_nodes]
    remap = np.cumsum(keep_nodes) - 1
    ia, ib = remap[ia[keep]], remap[ib[keep]]
    ref = int(remap[ref])
    n = len(items)
    if n < 2:
        return None

    va = df["volume_a"].to_numpy(float)
    vb = df["volume_b"].to_numpy(float)
    y = np.log(vb) - np.log(va)

    base_w = np.log1p(np.minimum(va, vb))
    x = _wls(ia, ib, y, base_w, n, ref)
    robust_w = np.ones(len(y))
    for _ in range(n_iter):
        value = _traded_value(va, vb, x[ia], x[ib])
        base_w = value ** weight_power
        if robust:
            r = x[ia] - x[ib] - y
            scale = max(1.4826 * np.median(np.abs(r - np.median(r))), MIN_SCALE)
            u = np.abs(r) / scale
            robust_w = HUBER_K / np.maximum(u, HUBER_K)
        x_new = _wls(ia, ib, y, base_w * robust_w, n, ref)
        if np.max(np.abs(x_new - x)) < 1e-8:
            x = x_new
            break
        x = x_new

    w = base_w * robust_w
    fitted = x[ia] - x[ib]
    resid = y - fitted
    value = _traded_value(va, vb, x[ia], x[ib])

    n_pairs = np.bincount(ia, minlength=n) + np.bincount(ib, minlength=n)
    vol_value = np.bincount(ia, weights=value, minlength=n) + np.bincount(ib, weights=value, minlength=n)
    wr2 = np.bincount(ia, weights=w * resid**2, minlength=n) + np.bincount(ib, weights=w * resid**2, minlength=n)
    wsum = np.bincount(ia, weights=w, minlength=n) + np.bincount(ib, weights=w, minlength=n)
    resid_std = np.sqrt(np.divide(wr2, wsum, out=np.zeros(n), where=wsum > 0))

    prices = pd.DataFrame({
        "hour": hour,
        "league": league,
        "item": items,
        "log_price": x,
        "price": np.exp(x),
        "n_pairs": n_pairs,
        "volume_value": vol_value,
        "resid_std": resid_std,
    })[PRICE_COLUMNS]

    out_pairs = df.copy()
    out_pairs["observed_log_rate"] = y
    out_pairs["fitted_log_rate"] = fitted
    out_pairs["residual"] = resid
    out_pairs["weight"] = w
    out_pairs["traded_value"] = value
    return HourSolution(prices=prices, pairs=out_pairs)


def solve_prices(
    pairs: pd.DataFrame,
    reference: str = DEFAULT_REFERENCE,
    return_pairs: bool = False,
    **kwargs,
):
    """Solve every (hour, league) in a pair frame.

    Returns a long price frame (PRICE_COLUMNS), and optionally the pair
    residuals, which feed the "disagreeing pairs" feature.
    """
    price_parts, pair_parts = [], []
    for _, g in pairs.groupby(["hour", "league"], sort=True):
        sol = solve_hour(g, reference=reference, **kwargs)
        if sol is None:
            continue
        price_parts.append(sol.prices)
        if return_pairs:
            pair_parts.append(sol.pairs)
    prices = pd.concat(price_parts, ignore_index=True) if price_parts else pd.DataFrame(columns=PRICE_COLUMNS)
    if return_pairs:
        return prices, (pd.concat(pair_parts, ignore_index=True) if pair_parts else pd.DataFrame())
    return prices


def rebase(prices: pd.DataFrame, item: str) -> pd.DataFrame:
    """Re-express prices in units of `item` (e.g. Divine) for each hour/league."""
    ref = prices.loc[prices["item"] == item, ["hour", "league", "log_price"]].rename(columns={"log_price": "_ref"})
    out = prices.merge(ref, on=["hour", "league"], how="inner")
    out["log_price"] = out["log_price"] - out.pop("_ref")
    out["price"] = np.exp(out["log_price"])
    return out


def disagreeing_pairs(pair_residuals: pd.DataFrame, min_gap: float = 0.03, min_value: float = 0.0) -> pd.DataFrame:
    """Pairs whose direct rate differs from the solved cross rate by more than `min_gap` (log units, ~3%).

    GUESS: 3% default threshold; the plan saw a ~4% Divine route gap.
    """
    df = pair_residuals[(pair_residuals["residual"].abs() >= min_gap) & (pair_residuals["traded_value"] >= min_value)]
    df = df.assign(gap_pct=np.expm1(df["residual"]) * 100)
    return df.sort_values("traded_value", ascending=False)
