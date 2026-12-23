import numpy as np
import pandas as pd
import pytest

from marketofexile import baseline, dataset, forecast
from marketofexile.items import EXALTED

H = 3600


def fake_prices(n_items=6, hours=200, league="L", seed=0, start=1_733_500_800):
    """Mean-reverting log prices around a random level, with noise and some missing hours."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_items):
        level = rng.normal(0, 2)
        x = 0.0
        for t in range(hours):
            x = 0.7 * x + rng.normal(0, 0.05)
            if rng.random() < 0.05:
                continue  # no trades this hour
            rows.append({"hour": start + t * H, "league": league, "item": f"item{i}",
                         "log_price": level + x, "volume_value": 1000.0 * (n_items - i),
                         "n_pairs": 3, "resid_std": 0.02})
    # the reference currency is pinned at 0 and must be left out
    rows += [{"hour": start + t * H, "league": league, "item": EXALTED, "log_price": 0.0,
              "volume_value": 1e9, "n_pairs": 50, "resid_std": 0.0} for t in range(hours)]
    p = pd.DataFrame(rows)
    p["price"] = np.exp(p["log_price"])
    p["hour"] = pd.to_datetime(p["hour"], unit="s", utc=True)
    return p


def test_rows_match_no_change_targets():
    p = fake_prices()
    df = dataset.build_dataset(p, horizons=(1, 3), top_n=None)
    t = baseline.make_targets(p[p["item"] != EXALTED], horizons=(1, 3))
    key = ["league", "item", "origin", "horizon"]
    assert len(df) == len(t)
    m = df.merge(t, on=key, suffixes=("", "_t"))
    assert len(m) == len(t)
    assert np.allclose(m["actual_change"], m["actual_change_t"])
    assert np.allclose(m["origin_log_price"], m["origin_log_price_t"])
    assert EXALTED not in set(df["item"])


def test_features_do_not_see_the_future():
    p = fake_prices(seed=1)
    df = dataset.build_dataset(p, horizons=(1,), top_n=None)
    cut = pd.Timestamp(p["hour"].min()) + pd.Timedelta(hours=120)
    p2 = p.copy()
    future = p2["hour"] > cut
    p2.loc[future, "log_price"] += 5.0  # wreck the future
    p2.loc[future, "volume_value"] *= 100
    df2 = dataset.build_dataset(p2, horizons=(1,), top_n=None)
    cut_s = int(cut.timestamp())
    feats = dataset.feature_columns(df)
    a = df[df["origin"] <= cut_s].set_index(["item", "origin"])[feats].sort_index()
    b = df2[df2["origin"] <= cut_s].set_index(["item", "origin"])[feats].sort_index()
    pd.testing.assert_frame_equal(a, b)


def test_top_n_universe_and_ranks():
    p = fake_prices(n_items=6)
    df = dataset.build_dataset(p, horizons=(1,), top_n=3)
    assert set(df["item"]) == {"item0", "item1", "item2"}  # highest traded value
    assert df.groupby("item")["liquid_rank"].first().to_dict() == {"item0": 1, "item1": 2, "item2": 3}


def test_stock_features_from_pairs():
    p = fake_prices(n_items=2, hours=30)
    hours = p["hour"].unique()
    pairs = pd.DataFrame({"hour": hours, "league": "L", "item_a": "item0", "item_b": EXALTED,
                          "lowest_stock_a": 10.0, "highest_stock_a": 30.0,
                          "lowest_stock_b": 5.0, "highest_stock_b": 5.0})
    df = dataset.build_dataset(p, pairs, horizons=(1,), top_n=None)
    s = df.loc[df["item"] == "item0", "log_stock"].dropna()
    assert len(s) and np.allclose(s, np.log1p(20.0))


def test_time_split_purges_overlap():
    df = dataset.build_dataset(fake_prices(), horizons=(1, 6), top_n=None)
    train, test = dataset.time_split(df, test_frac=0.25)
    cutoff = test["origin"].min()
    assert (train["origin"] + train["horizon"] * H < cutoff).all()
    two = pd.concat([df, df.assign(league="M")])
    tr, te = dataset.time_split(two, test_league="M")
    assert set(tr["league"]) == {"L"} and set(te["league"]) == {"M"}


def test_ma_models_and_scores_beat_no_change_on_mean_reverting_data():
    df = dataset.build_dataset(fake_prices(n_items=8, hours=400, seed=3), horizons=(1, 3), top_n=None)
    scores, _ = forecast.evaluate_all(df, score_top_n=8, use_lgbm=False)
    nc = scores[scores["model"] == "no_change"]
    assert np.allclose(nc["mae_skill"], 0)
    fit = scores[scores["model"] == "ma6_fit"]
    assert (fit["mae_skill"] > 0).all()  # AR(0.7) noise really does revert


def test_lgbm_runs():
    pytest.importorskip("lightgbm")
    df = dataset.build_dataset(fake_prices(n_items=8, hours=400, seed=4), horizons=(1,), top_n=None)
    scores, imps = forecast.evaluate_all(df, score_top_n=8)
    row = scores[scores["model"] == "lgbm"].iloc[0]
    assert row["n"] > 0 and np.isfinite(row["mae"])
    assert not imps.empty


def test_cli_build_and_score(tmp_path, capsys):
    fake_prices(n_items=5, hours=150).to_parquet(tmp_path / "prices.parquet")
    assert forecast.main(["--data-dir", str(tmp_path), "build", "--horizons", "1", "3"]) == 0
    assert (tmp_path / "dataset.parquet").exists()
    assert forecast.main(["--data-dir", str(tmp_path), "score", "--no-lgbm", "--top-n", "5",
                          "--horizons", "1", "3"]) == 0
    out = capsys.readouterr().out
    assert "no_change" in out and "ma6_fit" in out
    assert (tmp_path / "forecast_scores.csv").exists()


def test_earlier_softcore_split():
    base = fake_prices(n_items=3, hours=100)
    later = fake_prices(n_items=3, hours=60, start=1_733_500_800 + 80 * H)  # starts before base ends
    p = pd.concat([base.assign(league="Old"), base.assign(league="HC Old"),
                   later.assign(league="New"), later.assign(league="Standard")])
    df = dataset.build_dataset(p, horizons=(1, 6), top_n=None)
    tr, te = dataset.time_split(df, test_league="New", earlier_softcore=True)
    assert set(te["league"]) == {"New"}
    assert set(tr["league"]) == {"Old"}  # no hardcore, no Standard
    assert (tr["origin"] + tr["horizon"] * H < te["origin"].min()).all()


def test_hourly_features_cover_dataset_rows():
    p = fake_prices(n_items=4, hours=120)
    feats, _, _ = dataset.hourly_features(p, top_n=None)
    df = dataset.build_dataset(p, horizons=(1, 3), top_n=None)
    m = df.merge(feats, on=dataset.KEY_COLS, suffixes=("", "_f"))
    assert len(m) == len(df)
    assert np.allclose(m["ret_1"].fillna(0), m["ret_1_f"].fillna(0))


def test_gru_runs_and_learns_mean_reversion():
    torch = pytest.importorskip("torch")
    from marketofexile import gru
    torch.set_num_threads(2)
    p = fake_prices(n_items=6, hours=500, seed=5)
    df = dataset.build_dataset(p, horizons=(1, 3), top_n=None)
    feats = gru.hourly_features_for(df, p)
    cfg = gru.GRUConfig(seq_len=12, hidden=16, layers=1, batch_size=256, max_epochs=15, patience=3,
                        device="cpu", lr=3e-3)
    scores, _ = forecast.evaluate_all(df, score_top_n=6, use_lgbm=False, gru_cfg=cfg, feats=feats)
    g = scores[scores["model"] == "gru"]
    assert len(g) == 2 and (g["n"] > 0).all()
    assert (g["mae_skill"] > 0).all()  # AR(0.7) noise is learnable


def test_gru_tensors_do_not_cross_series():
    from marketofexile import gru
    p = fake_prices(n_items=2, hours=40)
    df = dataset.build_dataset(p, horizons=(1,), top_n=None)
    feats = gru.hourly_features_for(df, p)
    t = gru.build_tensors(df, feats, seq_len=8)
    first = t.keys.groupby("item")["origin"].transform("min") == t.keys["origin"]
    # the window before a series' first origin is padding (all NaN), never the previous item
    for pos in t.pos[first.to_numpy()]:
        assert np.isnan(t.seq[pos - 7:pos]).all()


def _three_leagues():
    s0 = 1_733_500_800
    p = pd.concat([fake_prices(n_items=4, hours=600, seed=7).assign(league="Early Access"),
                   fake_prices(n_items=4, hours=300, seed=8, start=s0 + 200 * H).assign(league="A"),
                   fake_prices(n_items=4, hours=250, seed=9, start=s0 + 520 * H).assign(league="B")])
    return dataset.build_dataset(p, horizons=(1, 3), top_n=None)


def test_league_start_val_masks():
    df = _three_leagues()
    train, _ = dataset.time_split(df, test_league="B", earlier_softcore=True)
    fit, val, vl = dataset.league_start_val(train["league"], train["origin"], train["horizon"], val_hours=48)
    vs = train.loc[train["league"] == "A", "origin"].min()
    assert vl == "A" and val.any()
    assert (train[val]["origin"] < vs + 48 * H).all()
    f = train[fit]
    assert not ((f["origin"] + f["horizon"] * H >= vs) & (f["origin"] < vs + 48 * H)).any()


def test_backtest_folds_and_summary():
    df = _three_leagues()
    folds, summary = forecast.backtest(df, test_hours=48, score_top_n=4, use_lgbm=False)
    assert set(folds["test_league"]) == {"A", "B"}
    assert (folds.groupby("test_league")["n"].max() > 0).all()
    nc = summary[summary["model"] == "no_change"]
    assert np.allclose(nc["pooled_skill"], 0) and (nc["folds"] == 2).all()


def test_gru_league_start_val_in_backtest():
    torch = pytest.importorskip("torch")
    from marketofexile import gru
    torch.set_num_threads(2)
    df = _three_leagues()
    s0 = 1_733_500_800
    prices = pd.concat([fake_prices(n_items=4, hours=600, seed=7).assign(league="Early Access"),
                        fake_prices(n_items=4, hours=300, seed=8, start=s0 + 200 * H).assign(league="A"),
                        fake_prices(n_items=4, hours=250, seed=9, start=s0 + 520 * H).assign(league="B")])
    feats = gru.hourly_features_for(df, prices)
    cfg = gru.GRUConfig(seq_len=8, hidden=8, layers=1, max_epochs=2, device="cpu", batch_size=256)
    folds, summary = forecast.backtest(df, leagues=["B"], test_hours=48, score_top_n=4, use_lgbm=False,
                                       gru_cfg=cfg, feats=feats)
    assert "gru" in set(folds["model"])


def test_blend_is_average_of_lgbm_and_gru():
    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    from marketofexile import gru
    p = fake_prices(n_items=6, hours=400, seed=11)
    df = dataset.build_dataset(p, horizons=(1,), top_n=None)
    feats = gru.hourly_features_for(df, p)
    train, test = dataset.time_split(df)
    cfg = gru.GRUConfig(seq_len=8, hidden=8, layers=1, max_epochs=2, device="cpu", batch_size=256)
    preds, _ = forecast.run_models(train, test, gru_cfg=cfg, feats=feats)
    assert np.allclose(preds["blend"], 0.5 * preds["lgbm"].reindex(test.index) + 0.5 * preds["gru"].reindex(test.index))


def test_gru_save_load_and_predict_latest(tmp_path):
    torch = pytest.importorskip("torch")
    from marketofexile import gru
    p = fake_prices(n_items=5, hours=300, seed=12)
    df = dataset.build_dataset(p, horizons=(1, 3, 6), top_n=None)
    feats = gru.hourly_features_for(df, p)
    train, test = dataset.time_split(df)
    cfg = gru.GRUConfig(seq_len=8, hidden=8, layers=1, max_epochs=2, device="cpu", batch_size=256,
                        seeds=[0, 1], save_path=tmp_path / "gru" / "gru.pt")
    gru.fit_predict(train, test, feats, cfg)
    paths = sorted((tmp_path / "gru").glob("gru*.pt"))
    assert len(paths) == 2
    fc = gru.predict_latest(p, gru.load_models(paths, "cpu"))
    last = int(pd.Timestamp(p["hour"].max()).timestamp())
    traded_last = set(p.loc[(p["hour"] == p["hour"].max()) & (p["item"] != EXALTED), "item"])
    assert set(fc["item"]) == traded_last and (fc["origin"] == last).all()
    assert sorted(fc["horizon"].unique()) == [1, 3, 6] and fc["pred_change"].notna().all()
    assert (fc["n_models"] == 2).all()
