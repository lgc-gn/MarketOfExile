import json

import pandas as pd

from marketofexile import export
from marketofexile.items import CHAOS, DIVINE, EXALTED

OTHER = "Metadata/Items/Currency/SomethingThin"


def _prices():
    hours = pd.date_range("2026-12-17 00:00", periods=30, freq="h", tz="UTC")
    rows = []
    for k, h in enumerate(hours):
        rows.append((h, "L", EXALTED, 1.0, 100, 1e6))
        rows.append((h, "L", DIVINE, 200.0 + k, 40, 5e5))
        rows.append((h, "L", CHAOS, 10.0, 30, 1e5))
        if k % 3 == 0:  # trades only every third hour, one market
            rows.append((h, "L", OTHER, 0.5, 1, 2.0))
    df = pd.DataFrame(rows, columns=["hour", "league", "item", "price", "n_pairs", "volume_value"])
    df["log_price"] = df["price"].map(lambda v: __import__("math").log(v))
    df["resid_std"] = 0.01
    return df


def test_export_writes_index_and_league(tmp_path):
    index = export.export(_prices(), tmp_path, hours=24)
    assert [l["slug"] for l in index["leagues"]] == ["l"]
    data = json.loads((tmp_path / "l.json").read_text())
    assert len(data["hours"]) == 24
    assert data["last_hour"] == "2026-12-18T05:00:00Z"
    items = {i["id"]: i for i in data["items"]}
    div = items[DIVINE]
    assert div["price"] == 229.0
    assert len(div["history"]) == 24
    assert abs(div["chg_1h"] - (229 / 228 - 1) * 100) < 0.01
    assert data["divine"][-1] == 229.0 and data["chaos"][-1] == 10.0
    thin = items[OTHER]
    assert thin["thin"] is True
    assert None in thin["history"]
    assert data["items"][0]["id"] == EXALTED  # sorted by 24h volume


def test_slugify():
    assert export.slugify("HC Conquerors of Wraeclast") == "hc-conquerors-of-wraeclast"


def test_export_includes_fresh_forecasts_only(tmp_path):
    prices = _prices()
    last = prices["hour"].max()
    fc = pd.DataFrame({"league": "L", "item": DIVINE, "origin": [last] * 3, "horizon": [1, 3, 6],
                       "pred_change": [0.01, 0.02, -0.03], "pred_pct": [1.005, 2.02, -2.96], "n_models": 3})
    old = fc.assign(item=CHAOS, origin=last - pd.Timedelta(hours=5))
    export.export(prices, tmp_path, hours=24, forecasts=pd.concat([fc, old]))
    data = json.loads((tmp_path / "l.json").read_text())
    items = {i["id"]: i for i in data["items"]}
    assert items[DIVINE]["fc_1h"] == 1.0 and items[DIVINE]["fc_6h"] == -2.96
    assert "fc_1h" not in items[CHAOS]
    assert data["forecast"]["horizons"] == [1, 3, 6]
    export.export(prices, tmp_path, hours=24)
    assert json.loads((tmp_path / "l.json").read_text())["forecast"] is None
