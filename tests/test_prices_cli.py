"""End to end: raw files -> parse -> solve -> baseline, all through the CLIs."""
import numpy as np
import pandas as pd

from marketofexile import parse, prices
from marketofexile.items import CHAOS, DIVINE, EXALTED
from marketofexile.storage import write_raw
import json

H0 = 1797537600
LEAGUE = "Conquerors of Wraeclast"


def market(a, b, va, vb):
    return {"league": LEAGUE, "market_id": f"{a}|{b}", "volume_traded": {a: va, b: vb}}


def test_raw_to_prices_and_baseline(tmp_path, capsys):
    for i in range(6):
        div = 245 * (1 + 0.01 * i)  # Divine rises 1% per hour
        body = {"next_change_id": H0 + (i + 1) * 3600, "markets": [
            market(DIVINE, EXALTED, 1000, 1000 * div),
            market(DIVINE, CHAOS, 100, 100 * div / 0.08),
            market(CHAOS, EXALTED, 50000, 50000 * 0.08),
        ]}
        write_raw(tmp_path / "raw", H0 + i * 3600, json.dumps(body).encode())
    assert parse.main(["--data-dir", str(tmp_path)]) == 0
    assert prices.main(["--data-dir", str(tmp_path), "solve", "--residuals"]) == 0

    p = pd.read_parquet(tmp_path / "prices.parquet")
    d = p[p["item"] == DIVINE].sort_values("hour")
    assert np.allclose(d["price"], 245 * (1 + 0.01 * np.arange(6)))
    assert (tmp_path / "pair_residuals.parquet").exists()

    assert prices.main(["--data-dir", str(tmp_path), "baseline", "--horizons", "1"]) == 0
    out = capsys.readouterr().out
    assert LEAGUE in out and "mae" in out
