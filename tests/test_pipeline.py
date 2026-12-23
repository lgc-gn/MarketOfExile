"""Offline tests. The fake responses follow the shape described in the plan; they are
not real API captures (GUESS until checked against a live response)."""
import io
import json
import urllib.error

import pyarrow.parquet as pq
import pytest

from marketofexile import fetch, parse
from marketofexile.storage import raw_path, read_raw

DIV = "Metadata/Items/Currency/CurrencyModValues"
EX = "Metadata/Items/Currency/CurrencyAddModToRare"
CHAOS = "Metadata/Items/Currency/CurrencyRerollRare"
H0 = 1797537600  # 2026-12-17 20:00 UTC
HOUR = 3600


def market(league, a, b, va, vb):
    return {
        "league": league,
        "market_id": f"{a}|{b}",
        "market_pair": f"{a}|{b}",
        "volume_traded": {a: va, b: vb},
        "lowest_stock": {a: 1, b: 100},
        "highest_stock": {a: 50, b: 9000},
        "lowest_ratio": {a: 1, b: 200},
        "highest_ratio": {a: 1, b: 1},
    }


def make_server(last_published):
    """Fake API: hours up to last_published exist; after that, the id is echoed back."""
    calls = []

    def getter(url):
        cid = int(url.rsplit("/", 1)[1])
        calls.append(cid)
        if cid > last_published:
            # Real API: 404 with the first unpublished id in the body.
            body = json.dumps({"next_change_id": last_published + HOUR, "markets": []}).encode()
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(body))
        markets = [
            market("Conquerors of Wraeclast", DIV, EX, 100, 24500),
            market("Conquerors of Wraeclast", CHAOS, EX, 1000, 3000),
            market("Some Private League (PL123)", DIV, CHAOS, 5, 40),
        ]
        return json.dumps({"next_change_id": cid + HOUR, "markets": markets}).encode()

    return getter, calls


def test_fetch_resumes_and_stops_when_caught_up(tmp_path):
    getter, calls = make_server(H0 + 2 * HOUR)
    n = fetch.run(start=H0, data_dir=tmp_path, getter=getter, sleep=lambda s: None, min_interval=0)
    assert n == 3
    for cid in (H0, H0 + HOUR, H0 + 2 * HOUR):
        assert raw_path(tmp_path / "raw", cid).exists()
    assert not raw_path(tmp_path / "raw", H0 + 3 * HOUR).exists()
    state = json.loads((tmp_path / "fetch_state.json").read_text())
    assert state["next_change_id"] == H0 + 3 * HOUR

    # Next run picks up from the pointer and fetches the newly published hour only.
    getter2, calls2 = make_server(H0 + 3 * HOUR)
    n = fetch.run(data_dir=tmp_path, getter=getter2, sleep=lambda s: None, min_interval=0)
    assert n == 1 and calls2[0] == H0 + 3 * HOUR


def test_fetch_max_hours(tmp_path):
    getter, _ = make_server(H0 + 100 * HOUR)
    assert fetch.run(start=H0, max_hours=2, data_dir=tmp_path, getter=getter,
                     sleep=lambda s: None, min_interval=0) == 2


def test_fetch_retries_then_fails_without_moving_pointer(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)

    def bad(url):
        raise urllib.error.HTTPError(url, 503, "busy", {}, None)

    with pytest.raises(fetch.FetchError):
        fetch.run(start=H0, data_dir=tmp_path, getter=bad, sleep=lambda s: None, min_interval=0)
    assert not (tmp_path / "fetch_state.json").exists()


def test_raw_is_stored_verbatim(tmp_path):
    getter, _ = make_server(H0)
    fetch.run(start=H0, data_dir=tmp_path, getter=getter, sleep=lambda s: None, min_interval=0)
    assert read_raw(raw_path(tmp_path / "raw", H0)) == json.loads(getter(f"x/{H0}"))


def test_parse_daily_and_top_n(tmp_path):
    getter, _ = make_server(H0 + 5 * HOUR)  # crosses midnight UTC
    fetch.run(start=H0, data_dir=tmp_path, getter=getter, sleep=lambda s: None, min_interval=0)
    assert parse.main(["--data-dir", str(tmp_path), "--top-n", "2"]) == 0

    days = sorted(p.name for p in (tmp_path / "pairs").glob("*.parquet"))
    assert days == ["2026-12-17.parquet", "2026-12-18.parquet"]

    t = parse.load_pairs(tmp_path / "pairs")
    assert t.num_rows == 6 * 2  # private league filtered out
    assert set(t["league"].to_pylist()) == {"Conquerors of Wraeclast"}
    row = [r for r in t.to_pylist() if r["item_a"] == DIV][0]
    assert row["item_b"] == EX
    assert row["rate_b_per_a"] == pytest.approx(245.0)
    assert (row["name_a"], row["name_b"]) == ("Divine Orb", "Exalted Orb")

    top = pq.read_table(tmp_path / "pairs_top2.parquet")
    assert set(top["item_a"].to_pylist()) | set(top["item_b"].to_pylist()) <= {EX, DIV, CHAOS}
    assert top.num_rows == 6  # only the pair made of the 2 most active items

    # Second run with no new raw files rewrites nothing.
    assert parse.update_daily(tmp_path / "raw", tmp_path / "pairs", {"Conquerors of Wraeclast"}) == 0


def test_report(tmp_path, capsys):
    getter, _ = make_server(H0)
    fetch.run(start=H0, data_dir=tmp_path, getter=getter, sleep=lambda s: None, min_interval=0)
    parse.main(["--data-dir", str(tmp_path), "--report"])
    out = capsys.readouterr().out
    assert "Conquerors of Wraeclast" in out and "PL123" not in out
    assert "1 private leagues hidden" in out
    parse.main(["--data-dir", str(tmp_path), "--report", "--all-leagues"])
    assert "PL123" in capsys.readouterr().out


def test_official_league_filter():
    from marketofexile import config
    for name in config.OFFICIAL_LEAGUES + ["HC Some Future League"]:
        assert config.is_official_league(name), name
    for name in ["Timmys Hardcore League (PL66560)", "暗潮赛季 (PL68494)", "HC Merenkoff VIP (PL74882)", None, ""]:
        assert not config.is_official_league(name), name

    data = {"markets": [
        market("HC Runes of Aldur", DIV, EX, 10, 2000),
        market("Early Access", DIV, EX, 10, 2000),
        market("Timmys Hardcore League (PL66560)", DIV, EX, 1, 200),
    ]}
    rows = parse.flatten_hour(H0, data, config.is_official_league)
    assert [r["league"] for r in rows] == ["HC Runes of Aldur", "Early Access"]
    assert len(parse.flatten_hour(H0, data, None)) == 3
    assert [r["league"] for r in parse.flatten_hour(H0, data, {"Early Access"})] == ["Early Access"]


def test_retry_log_includes_error(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)

    def bad(url):
        raise urllib.error.URLError("boom")

    with pytest.raises(fetch.FetchError, match="boom"):
        fetch.fetch_hour(H0, getter=bad)
    assert "boom" in caplog.text


def test_ssl_error_fails_fast(monkeypatch):
    import ssl
    calls = []

    def bad(url):
        calls.append(url)
        raise urllib.error.URLError(ssl.SSLCertVerificationError("unable to get local issuer certificate"))

    with pytest.raises(fetch.FetchError, match="certifi"):
        fetch.fetch_hour(H0, getter=bad)
    assert len(calls) == 1


def test_display_name_fallback():
    from marketofexile.names import display_name
    assert display_name(CHAOS) == "Chaos Orb"
    assert display_name("Metadata/Items/Currency/NotARealThing") == "NotARealThing"
