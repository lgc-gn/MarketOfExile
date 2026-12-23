import numpy as np
import pandas as pd
import pytest

from marketofexile import baseline

H = 3600


def series(item, hours, logs, league="L"):
    return pd.DataFrame({"hour": np.array(hours) * H, "league": league, "item": item, "log_price": logs})


def test_targets_and_no_change_error():
    p = series("x", [0, 1, 2, 3], [0.0, 0.1, 0.0, 0.2])
    t = baseline.make_targets(p, horizons=(1,))
    assert list(t["actual_change"].round(6)) == [0.1, -0.1, 0.2]
    m = baseline.evaluate(baseline.no_change(t), t["actual_change"])
    assert m["mae"] == pytest.approx(0.4 / 3)
    assert m["dir_acc"] == 0.0
    assert np.isnan(m["dir_acc_called"])


def test_gaps_staleness_and_unobserved_targets():
    # hours 0,1 observed; 2,3 missing; 4 observed
    p = series("x", [0, 1, 4], [0.0, 0.1, 0.3])
    t = baseline.make_targets(p, horizons=(1, 3), max_staleness=2)
    # h=1: only 0->1 (targets at 2,3 missing; 3->4 origin is 2h stale: allowed)
    h1 = t[t.horizon == 1]
    assert set(h1["origin"] // H) == {0, 3}
    assert h1.loc[h1.origin == 3 * H, "staleness"].item() == 2
    h3 = t[t.horizon == 3]
    assert set(h3["origin"] // H) == {1}
    t0 = baseline.make_targets(p, horizons=(1,), max_staleness=0)
    assert set(t0["origin"] // H) == {0}


def test_perfect_model_scores():
    p = series("x", range(10), np.linspace(0, 0.9, 10))
    t = baseline.make_targets(p, horizons=(1,))
    m = baseline.evaluate(t["actual_change"], t["actual_change"])
    assert m["mae"] == 0 and m["dir_acc"] == 1.0 and m["coverage"] == 1.0


def test_report_groups():
    p = pd.concat([series("x", range(5), np.zeros(5), "A"), series("y", range(5), np.arange(5) * 0.01, "B")])
    t = baseline.make_targets(p, horizons=(1, 2))
    r = baseline.report(t, baseline.no_change(t))
    assert len(r) == 4
    assert r.loc[(r.league == "A"), "mae"].eq(0).all()


def test_accepts_parser_timestamps():
    p = series("x", [0, 1, 2], [0.0, 0.1, 0.2])
    p["hour"] = pd.to_datetime(p["hour"], unit="s", utc=True)
    t = baseline.make_targets(p, horizons=(1,))
    assert list(t["origin"]) == [0, 3600]
