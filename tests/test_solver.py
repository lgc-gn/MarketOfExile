import numpy as np
import pandas as pd
import pytest

from marketofexile import solver
from marketofexile.items import CHAOS, DIVINE, EXALTED

ITEMS = [EXALTED, DIVINE, CHAOS, "Metadata/Items/Currency/Other1", "Metadata/Items/Currency/Other2"]
TRUE_LOG = dict(zip(ITEMS, np.log([1.0, 245.0, 0.08, 3.0, 12.0])))


def make_pairs(noise=0.0, seed=0, hour=1797537600, league="L", edges=None):
    rng = np.random.default_rng(seed)
    edges = edges or [(a, b) for i, a in enumerate(ITEMS) for b in ITEMS[i + 1:]]
    rows = []
    for a, b in edges:
        # roughly comparable traded value per pair, as in a real market
        va = float(rng.uniform(1000, 20000)) / np.exp(TRUE_LOG[a])
        rate = np.exp(TRUE_LOG[a] - TRUE_LOG[b] + rng.normal(0, noise))  # B per A
        rows.append((hour, league, a, b, va, va * rate))
    return pd.DataFrame(rows, columns=["hour", "league", "item_a", "item_b", "volume_a", "volume_b"])


def prices_of(sol):
    return dict(zip(sol.prices["item"], sol.prices["log_price"]))


def test_exact_recovery():
    sol = solver.solve_hour(make_pairs())
    got = prices_of(sol)
    for it in ITEMS:
        assert got[it] == pytest.approx(TRUE_LOG[it], abs=1e-9)
    assert got[EXALTED] == 0.0
    assert np.abs(sol.pairs["residual"]).max() < 1e-9


def test_noisy_recovery_close():
    sol = solver.solve_hour(make_pairs(noise=0.02, seed=1))
    got = prices_of(sol)
    assert got[DIVINE] == pytest.approx(TRUE_LOG[DIVINE], abs=0.03)


def test_robust_to_junk_pair():
    df = make_pairs(noise=0.01, seed=2)
    # One Divine pair trades at a third of the real rate (junk / misclick-heavy hour)
    junk = df[(df.item_a == DIVINE) & (df.item_b == CHAOS)].index
    df.loc[junk, "volume_b"] /= 3
    robust = prices_of(solver.solve_hour(df))
    plain = prices_of(solver.solve_hour(df, robust=False))
    assert np.exp(robust[DIVINE]) == pytest.approx(245, rel=0.03)
    assert abs(robust[DIVINE] - TRUE_LOG[DIVINE]) < abs(plain[DIVINE] - TRUE_LOG[DIVINE])


def test_disconnected_items_dropped_and_missing_reference():
    df = make_pairs(edges=[(EXALTED, DIVINE), (CHAOS, "Metadata/Items/Currency/Other1")])
    sol = solver.solve_hour(df)
    assert set(sol.prices["item"]) == {EXALTED, DIVINE}
    df2 = make_pairs(edges=[(CHAOS, DIVINE)])
    assert solver.solve_hour(df2) is None


def test_route_through_other_currencies():
    # No direct Divine<->Exalted pair: price must come through Chaos
    df = make_pairs(edges=[(DIVINE, CHAOS), (CHAOS, EXALTED)])
    got = prices_of(solver.solve_hour(df))
    assert got[DIVINE] == pytest.approx(TRUE_LOG[DIVINE], abs=1e-9)


def test_solve_prices_groups_and_rebase():
    df = pd.concat([make_pairs(hour=0, league="A"), make_pairs(hour=3600, league="A"), make_pairs(hour=0, league="B")])
    prices = solver.solve_prices(df)
    assert len(prices) == 3 * len(ITEMS)
    div = solver.rebase(prices, DIVINE)
    row = div[(div.item == EXALTED)].iloc[0]
    assert row.price == pytest.approx(1 / 245)


def test_disagreeing_pairs_flags_gap():
    df = make_pairs()
    i = df[(df.item_a == DIVINE) & (df.item_b == CHAOS)].index
    df.loc[i, "volume_b"] *= 1.5  # one pair quotes Divine 50% higher in Chaos
    prices, resid = solver.solve_prices(df, return_pairs=True)
    flagged = solver.disagreeing_pairs(resid, min_gap=0.1)
    assert ((flagged.item_a == DIVINE) & (flagged.item_b == CHAOS)).any()
