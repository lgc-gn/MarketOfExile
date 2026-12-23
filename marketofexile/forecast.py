"""Forecast baselines scored against no-change (pipeline step 5, before PyTorch).

    python -m marketofexile.forecast build                    # data/prices.parquet (+ data/pairs) -> data/dataset.parquet
    python -m marketofexile.forecast score                    # all models, top 20 items, last 25% of hours as test
    python -m marketofexile.forecast score --top-n 10 --test-frac 0.3 --league "Early Access"
    python -m marketofexile.forecast score --test-league "Conquerors of Wraeclast"   # train on earlier leagues
    python -m marketofexile.forecast score --no-lgbm          # skip LightGBM (not installed / quick run)
    python -m marketofexile.forecast score --gru --test-league "Conquerors of Wraeclast" --earlier-softcore
    python -m marketofexile.forecast backtest --gru                # first week of every challenge league
    python -m marketofexile.forecast predict                       # data/gru/gru*.pt -> data/forecasts.parquet

Models (all predict the log-price change from origin to origin + horizon):
  no_change    0
  ma{k}        revert all the way to the k-hour moving average: -(price - MA_k)
  ma{k}_fit    beta_h * (-(price - MA_k)), beta fitted on the training rows per horizon
  lgbm         LightGBM per horizon on every feature in the dataset
  gru          PyTorch GRU over each item's last 48 hours plus league-age context (gru.py, --gru)
  blend        average of lgbm and gru (only when both run)

Scores (per horizon, on the liquid items of the test set): the shared metrics from
`baseline.evaluate`, plus `mae_skill` = 1 - MAE / MAE(no_change); above 0 beats no-change.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import baseline, config, dataset

log = logging.getLogger("moe.forecast")

MA_MODELS = (6, 24)

# GUESS: first-pass LightGBM settings, not tuned. L1 objective because MAE is the
# headline metric and thin-market outliers (several x price jumps) would dominate L2.
LGBM_PARAMS = dict(
    objective="l1",
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    bagging_fraction=0.8,
    bagging_freq=1,
    feature_fraction=0.8,
    lambda_l2=1.0,
    verbose=-1,
)
MAX_ROUNDS = 2000
EARLY_STOP_FRAC = 0.2   # GUESS: last 20% of training hours used for early stopping
EARLY_STOP_ROUNDS = 100
BLEND_W = 0.5           # weight on LightGBM in the "blend" model (rest on the GRU)


def ma_revert(df: pd.DataFrame, k: int) -> pd.Series:
    """Predict a full return to the k-hour moving average. NaN history -> 0 (no change)."""
    return (-df[f"dev_ma_{k}"]).fillna(0.0)


def fit_ma_beta(train: pd.DataFrame, k: int) -> dict[int, float]:
    """Least-squares slope (no intercept) of actual change on -(dev from MA_k), per horizon.

    Uses Huber-clipped targets (GUESS: +-0.5 log) so a few junk jumps don't set beta.
    """
    betas = {}
    for h, g in train.groupby("horizon"):
        x = ma_revert(g, k).to_numpy()
        y = g[dataset.TARGET_COL].clip(-0.5, 0.5).to_numpy()
        betas[int(h)] = float(x @ y / (x @ x)) if (x @ x) > 0 else 0.0
    return betas


def fit_predict_lgbm(train: pd.DataFrame, test: pd.DataFrame, features: list[str],
                     league_start_val: bool = False, val_hours: int = 168,
                     val_top_n: int | None = 20) -> tuple[pd.Series, pd.DataFrame]:
    """One LightGBM model per horizon. Returns test predictions and feature importances (gain).

    Early stopping: on the last 20% of training hours, or with league_start_val on the first
    `val_hours` of the latest training league (`dataset.league_start_val`), top `val_top_n` items.
    """
    try:
        import lightgbm as lgb
    except ImportError as e:  # keep the rest of the tool usable without it
        raise SystemExit("LightGBM is not installed: pip install lightgbm  (or pass --no-lgbm)") from e

    pred = pd.Series(np.nan, index=test.index, name="pred_change")
    imps = []
    for h in sorted(test["horizon"].unique()):
        tr = train[train["horizon"] == h]
        te = test[test["horizon"] == h]
        if tr.empty or te.empty:
            continue
        if league_start_val:
            fit_m, val_m, vl = dataset.league_start_val(tr["league"], tr["origin"], h, val_hours)
            if val_top_n is not None:
                val_m &= (tr["liquid_rank"] <= val_top_n).to_numpy()
            fit, val = tr[fit_m], tr[val_m]
            log.info("lgbm h=%d: validation on the first %d h of %s (%d rows)", h, val_hours, vl, len(val))
        else:
            hours = np.sort(tr["origin"].unique())
            stop_at = hours[int(len(hours) * (1 - EARLY_STOP_FRAC))]
            fit = tr[tr["origin"] + h * dataset.H < stop_at]
            val = tr[tr["origin"] >= stop_at]
        dfit = lgb.Dataset(fit[features], fit[dataset.TARGET_COL])
        dval = lgb.Dataset(val[features], val[dataset.TARGET_COL], reference=dfit)
        model = lgb.train(LGBM_PARAMS, dfit, num_boost_round=MAX_ROUNDS, valid_sets=[dval],
                          callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, verbose=False)])
        log.info("lgbm h=%d: %d train rows, best iteration %s", h, len(fit), model.best_iteration)
        pred.loc[te.index] = model.predict(te[features], num_iteration=model.best_iteration)
        imps.append(pd.DataFrame({"horizon": h, "feature": features,
                                  "gain": model.feature_importance("gain")}))
    return pred, (pd.concat(imps, ignore_index=True) if imps else pd.DataFrame())


def run_models(
    train: pd.DataFrame,
    test: pd.DataFrame,
    use_lgbm: bool = True,
    lgbm_train_top_n: int | None = None,
    gru_cfg=None,
    feats: pd.DataFrame | None = None,
    league_start_val: bool = False,
    val_hours: int = 168,
) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """Fit every model on `train`, predict `test`. Returns {model name: predicted change} and lgbm importances.

    gru_cfg (a gru.GRUConfig) + feats (dataset.hourly_features grid) also train the GRU;
    its per-epoch history is left in `run_models.gru_history`.
    """
    preds = {"no_change": baseline.no_change(test)}
    for k in MA_MODELS:
        preds[f"ma{k}"] = ma_revert(test, k)
        betas = fit_ma_beta(train, k)
        log.info("ma%d_fit betas by horizon: %s", k, {h: round(b, 3) for h, b in betas.items()})
        preds[f"ma{k}_fit"] = ma_revert(test, k) * test["horizon"].map(betas).fillna(0.0)
    imps = pd.DataFrame()
    if use_lgbm:
        tr = train if lgbm_train_top_n is None else train[train["liquid_rank"] <= lgbm_train_top_n]
        features = dataset.feature_columns(train)
        preds["lgbm"], imps = fit_predict_lgbm(tr, test, features, league_start_val, val_hours)
    if gru_cfg is not None:
        from . import gru
        if feats is None:
            raise ValueError("the GRU needs the hourly feature grid (feats)")
        from dataclasses import replace
        cfg = replace(gru_cfg, val_mode="league_start" if league_start_val else gru_cfg.val_mode,
                      val_hours=val_hours)
        preds["gru"], run_models.gru_history = gru.fit_predict(train, test, feats, cfg)
    if "lgbm" in preds and "gru" in preds:
        # GUESS: plain 50/50 average. The backtest showed the two win in different places.
        lg, gr = preds["lgbm"].reindex(test.index), preds["gru"].reindex(test.index)
        preds["blend"] = (BLEND_W * lg.fillna(gr) + (1 - BLEND_W) * gr.fillna(lg)).rename("pred_change")
    return preds, imps


def score_table(test: pd.DataFrame, preds: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        r = baseline.report(test, p.reindex(test.index).fillna(0.0), by=("horizon",))
        rows.append(r.assign(model=name))
    t = pd.concat(rows, ignore_index=True)
    nc = t[t["model"] == "no_change"].set_index("horizon")["mae"]
    t["mae_skill"] = 1 - t["mae"] / t["horizon"].map(nc)
    cols = ["horizon", "model", "n", "mae", "mae_skill", "rmse", "median_ae", "dir_acc_called", "coverage"]
    return t[cols].sort_values(["horizon", "model"], key=lambda s: s if s.name != "model" else s.map(_model_order))


def _model_order(name: str) -> int:
    order = ["no_change"] + [f"ma{k}" for k in MA_MODELS] + [f"ma{k}_fit" for k in MA_MODELS] + ["lgbm", "gru", "blend"]
    return order.index(name) if name in order else len(order)


def evaluate_all(
    df: pd.DataFrame,
    score_top_n: int = 20,
    test_frac: float = 0.25,
    test_league: str | None = None,
    use_lgbm: bool = True,
    lgbm_train_top_n: int | None = None,
    earlier_softcore: bool = False,
    gru_cfg=None,
    feats: pd.DataFrame | None = None,
    league_start_val: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split, fit, score on the `score_top_n` most traded items. Returns (scores, lgbm importances)."""
    train, test = dataset.time_split(df, test_frac=test_frac, test_league=test_league,
                                     earlier_softcore=earlier_softcore)
    test = test[test["liquid_rank"] <= score_top_n]
    if train.empty or test.empty:
        raise SystemExit(f"empty split: {len(train)} train rows, {len(test)} test rows")
    log.info("train leagues: %s", ", ".join(sorted(train["league"].unique())))
    log.info("train %d rows (%s to %s), test %d rows on top %d items (%s to %s)",
             len(train), _ts(train["origin"].min()), _ts(train["origin"].max()),
             len(test), score_top_n, _ts(test["origin"].min()), _ts(test["origin"].max()))
    preds, imps = run_models(train, test, use_lgbm=use_lgbm, lgbm_train_top_n=lgbm_train_top_n,
                             gru_cfg=gru_cfg, feats=feats, league_start_val=league_start_val)
    return score_table(test, preds), imps


def backtest_leagues(df: pd.DataFrame) -> list[str]:
    """Softcore challenge leagues in start order (Early Access is the permanent league, not a start)."""
    starts = df.groupby("league")["origin"].min().sort_values()
    return [lg for lg in starts.index if dataset.is_softcore_challenge(lg) and lg != "Early Access"]


def backtest(
    df: pd.DataFrame,
    leagues: list[str] | None = None,
    test_hours: int = 168,
    score_top_n: int = 20,
    use_lgbm: bool = True,
    gru_cfg=None,
    feats: pd.DataFrame | None = None,
    league_start_val: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One fold per league start: test on the first `test_hours` of each softcore challenge
    league, train on softcore rows whose target is before that league's first hour.

    Returns (per-fold scores with a test_league column, summary per horizon x model):
    pooled_skill = 1 - sum(MAE * n) / sum(MAE_no_change * n) over all folds, mean/min skill
    over folds and the number of folds where the model beats no-change.
    """
    leagues = leagues or backtest_leagues(df)
    starts = df.groupby("league")["origin"].min()
    folds = []
    for lg in leagues:
        train, test = dataset.time_split(df, test_league=lg, earlier_softcore=True)
        test = test[(test["origin"] < starts[lg] + test_hours * dataset.H) & (test["liquid_rank"] <= score_top_n)]
        if train.empty or test.empty:
            log.warning("skip %s: %d train rows, %d test rows", lg, len(train), len(test))
            continue
        log.info("=== fold %s: train %s (%d rows, to %s), test %d rows (%s to %s)", lg,
                 ", ".join(sorted(train["league"].unique())), len(train), _ts(train["origin"].max()),
                 len(test), _ts(test["origin"].min()), _ts(test["origin"].max()))
        preds, _ = run_models(train, test, use_lgbm=use_lgbm, gru_cfg=gru_cfg, feats=feats,
                              league_start_val=league_start_val)
        folds.append(score_table(test, preds).assign(test_league=lg))
        hist = getattr(run_models, "gru_history", None)
        if gru_cfg is not None and hist is not None:
            backtest.gru_history = pd.concat([getattr(backtest, "gru_history", None), hist.assign(test_league=lg)])
    if not folds:
        raise SystemExit("no backtest folds")
    f = pd.concat(folds, ignore_index=True)
    nc = f[f["model"] == "no_change"].set_index(["test_league", "horizon"])["mae"]
    f["nc_mae"] = nc.reindex(pd.MultiIndex.from_frame(f[["test_league", "horizon"]])).to_numpy()
    g = f.assign(err=f["mae"] * f["n"], nc_err=f["nc_mae"] * f["n"], beats=f["mae_skill"] > 0)
    s = g.groupby(["horizon", "model"], sort=False).agg(
        folds=("test_league", "nunique"), n=("n", "sum"), err=("err", "sum"), nc_err=("nc_err", "sum"),
        mean_skill=("mae_skill", "mean"), min_skill=("mae_skill", "min"), folds_beating=("beats", "sum"),
        dir_acc_called=("dir_acc_called", "mean")).reset_index()
    s["pooled_mae"] = s["err"] / s["n"]
    s["pooled_skill"] = 1 - s["err"] / s["nc_err"]
    s = s[["horizon", "model", "folds", "n", "pooled_mae", "pooled_skill", "mean_skill", "min_skill",
           "folds_beating", "dir_acc_called"]]
    s = s.sort_values(["horizon", "model"], key=lambda c: c if c.name != "model" else c.map(_model_order))
    return f.drop(columns="nc_mae"), s


def _ts(s: int) -> str:
    return pd.Timestamp(int(s), unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")


def _load_inputs(args) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    prices = pd.read_parquet(args.prices or args.data_dir / "prices.parquet")
    if args.league:
        prices = prices[prices["league"].isin(args.league)]
    pairs = None
    pairs_path = args.pairs or args.data_dir / "pairs"
    if not args.no_stock and Path(pairs_path).exists():
        cols = ["hour", "league", "item_a", "item_b",
                "lowest_stock_a", "lowest_stock_b", "highest_stock_a", "highest_stock_b"]
        pairs = pd.read_parquet(pairs_path, columns=cols)
        if args.league:
            pairs = pairs[pairs["league"].isin(args.league)]
    return prices, pairs


def _build(args) -> pd.DataFrame:
    prices, pairs = _load_inputs(args)
    df = dataset.build_dataset(prices, pairs, horizons=tuple(args.horizons),
                               max_staleness=args.max_staleness, top_n=args.universe)
    log.info("dataset: %d rows, %d items, %d features", len(df),
             df.groupby(["league", "item"]).ngroups, len(dataset.feature_columns(df)))
    return df


def cmd_build(args) -> int:
    df = _build(args)
    out = args.out or args.data_dir / "dataset.parquet"
    df.to_parquet(out, index=False)
    log.info("-> %s", out)
    return 0


def _load_dataset(args) -> pd.DataFrame:
    path = args.dataset or args.data_dir / "dataset.parquet"
    if args.dataset or (path.exists() and not args.rebuild):
        df = pd.read_parquet(path)
        if args.league:
            df = df[df["league"].isin(args.league)]
        log.info("loaded %s (%d rows); pass --rebuild after a new solve", path, len(df))
    else:
        df = _build(args)
    return df[df["horizon"].isin(args.horizons)]


def _gru_inputs(args, df):
    if not args.gru:
        return None, None
    from . import gru
    prices, _ = _load_inputs(argparse.Namespace(**{**vars(args), "no_stock": True}))
    return gru.config_from_args(args), gru.hourly_features_for(df, prices)


def cmd_backtest(args) -> int:
    df = _load_dataset(args)
    gru_cfg, feats = _gru_inputs(args, df)
    folds, summary = backtest(df, leagues=args.test_league, test_hours=args.test_hours, score_top_n=args.top_n,
                              use_lgbm=not args.no_lgbm, gru_cfg=gru_cfg, feats=feats,
                              league_start_val=not args.last_hours_val)
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("MAE skill vs no-change by test league (first %d h of each league):" % args.test_hours)
        piv = folds[folds["model"] != "no_change"].pivot_table(index=["horizon", "model"], columns="test_league",
                                                               values="mae_skill", sort=False)
        print(piv[[c for c in backtest_leagues(df) if c in piv.columns]].to_string(float_format=fmt))
        print("\nAll folds together:")
        print(summary.to_string(index=False, float_format=fmt))
    out = args.out_scores or args.data_dir / "backtest_scores.csv"
    folds.to_csv(out, index=False)
    summary.to_csv(Path(out).with_name(Path(out).stem + "_summary.csv"), index=False)
    hist = getattr(backtest, "gru_history", None)
    if args.gru and hist is not None:
        hist.to_csv(Path(out).with_name(Path(out).stem + "_gru_history.csv"), index=False)
    log.info("fold scores -> %s (+ _summary.csv)", out)
    return 0


def cmd_predict(args) -> int:
    from . import gru
    pattern = str(args.models or args.data_dir / "gru" / "gru*.pt")
    paths = sorted(Path(pattern).parent.glob(Path(pattern).name))
    models = gru.load_models(paths, args.gru_device)
    log.info("loaded %d GRU model(s): %s", len(models), ", ".join(Path(p).name for p in paths))
    prices = pd.read_parquet(args.prices or args.data_dir / "prices.parquet")
    if args.league:
        prices = prices[prices["league"].isin(args.league)]
    elif not args.all_leagues:  # only leagues still running (traded in the last day of the data)
        last = prices.groupby("league")["hour"].max()
        live = last[last >= last.max() - pd.Timedelta(hours=24)].index
        log.info("live leagues: %s", ", ".join(live))
        prices = prices[prices["league"].isin(live)]
    fc = gru.predict_latest(prices, models, top_n=args.universe)
    fc["origin"] = pd.to_datetime(fc["origin"], unit="s", utc=True)
    out = args.out or args.data_dir / "forecasts.parquet"
    fc.to_parquet(out, index=False)
    for lg, g in fc.groupby("league"):
        log.info("%s: %d items forecast from %s", lg, g["item"].nunique(), g["origin"].iloc[0].strftime("%Y-%m-%d %H:%M UTC"))
    log.info("-> %s", out)
    return 0


def cmd_score(args) -> int:
    path = args.dataset or args.data_dir / "dataset.parquet"
    if args.dataset or (path.exists() and not args.rebuild):
        df = pd.read_parquet(path)
        if args.league:
            df = df[df["league"].isin(args.league)]
        log.info("loaded %s (%d rows); pass --rebuild after a new solve", path, len(df))
    else:
        df = _build(args)
    df = df[df["horizon"].isin(args.horizons)]
    gru_cfg = feats = None
    if args.gru:
        from . import gru
        gru_cfg = gru.config_from_args(args)
        prices, _ = _load_inputs(argparse.Namespace(**{**vars(args), "no_stock": True}))
        feats = gru.hourly_features_for(df, prices)
        del prices
    scores, imps = evaluate_all(df, score_top_n=args.top_n, test_frac=args.test_frac,
                                test_league=args.test_league, use_lgbm=not args.no_lgbm,
                                lgbm_train_top_n=args.lgbm_train_top_n,
                                earlier_softcore=args.earlier_softcore, gru_cfg=gru_cfg, feats=feats,
                                league_start_val=args.league_start_val)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        if not imps.empty:
            top = (imps.groupby("feature")["gain"].sum().sort_values(ascending=False)
                   / imps["gain"].sum()).head(10)
            print("\nLightGBM top features (share of gain, all horizons):")
            print(top.to_string(float_format=lambda v: f"{v:.3f}"))
    out = args.out_scores or args.data_dir / "forecast_scores.csv"
    scores.to_csv(out, index=False)
    hist = getattr(run_models, "gru_history", None)
    if args.gru and hist is not None:
        hist.to_csv(Path(out).with_name(Path(out).stem + "_gru_history.csv"), index=False)
    log.info("scores -> %s", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--prices", type=Path, help="default: <data-dir>/prices.parquet")
        p.add_argument("--pairs", type=Path, help="for stock features; default: <data-dir>/pairs")
        p.add_argument("--no-stock", action="store_true", help="skip stock features (don't read pairs)")
        p.add_argument("--league", action="append")
        p.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6])
        p.add_argument("--max-staleness", type=int, default=2)
        p.add_argument("--universe", type=int, default=50, help="build rows for the N most traded items per league")

    b = sub.add_parser("build", help="prices -> sliding-window dataset")
    common(b)
    b.add_argument("--out", type=Path)
    b.set_defaults(func=cmd_build)

    s = sub.add_parser("score", help="fit baselines and compare with no-change")
    common(s)
    s.add_argument("--dataset", type=Path, help="default: <data-dir>/dataset.parquet, built in memory if missing")
    s.add_argument("--rebuild", action="store_true", help="ignore a saved dataset and rebuild from prices")
    s.add_argument("--top-n", type=int, default=20, help="score on the N most traded items per league")
    s.add_argument("--test-frac", type=float, default=0.25, help="last share of hours used as the test set")
    s.add_argument("--test-league", help="test on this league, train on the others (overrides --test-frac)")
    s.add_argument("--lgbm-train-top-n", type=int, help="train LightGBM only on the N most traded items")
    s.add_argument("--earlier-softcore", action="store_true",
                   help="with --test-league: train only on softcore leagues, rows before the test league starts")
    s.add_argument("--league-start-val", action="store_true",
                   help="early-stop LightGBM and the GRU on the first week of the latest training league")
    s.add_argument("--no-lgbm", action="store_true")
    s.add_argument("--out-scores", type=Path, help="default: <data-dir>/forecast_scores.csv")
    s.add_argument("--gru", action="store_true", help="also train and score the PyTorch GRU (needs torch)")
    from . import gru as _gru  # only argparse options; torch is imported when the GRU trains
    _gru.add_args(s)
    s.set_defaults(func=cmd_score)

    bt = sub.add_parser("backtest", help="score on the first week of every softcore challenge league")
    common(bt)
    bt.add_argument("--dataset", type=Path, help="default: <data-dir>/dataset.parquet, built in memory if missing")
    bt.add_argument("--rebuild", action="store_true", help="ignore a saved dataset and rebuild from prices")
    bt.add_argument("--top-n", type=int, default=20, help="score on the N most traded items per league")
    bt.add_argument("--test-hours", type=int, default=168, help="score the first N hours of each league")
    bt.add_argument("--test-league", action="append", help="only these folds (default: every challenge league)")
    bt.add_argument("--last-hours-val", action="store_true",
                    help="early-stop on the last 20%% of training hours instead of the latest league's first week")
    bt.add_argument("--no-lgbm", action="store_true")
    bt.add_argument("--out-scores", type=Path, help="default: <data-dir>/backtest_scores.csv")
    bt.add_argument("--gru", action="store_true", help="also train and score the PyTorch GRU (needs torch)")
    _gru.add_args(bt)
    bt.set_defaults(func=cmd_backtest)

    pr = sub.add_parser("predict", help="latest 1/3/6 h forecast per item from saved GRU models")
    pr.add_argument("--prices", type=Path, help="default: <data-dir>/prices.parquet")
    pr.add_argument("--models", type=Path, help="checkpoint path or glob; default: <data-dir>/gru/gru*.pt")
    pr.add_argument("--league", action="append")
    pr.add_argument("--all-leagues", action="store_true", help="also forecast leagues that have ended")
    pr.add_argument("--universe", type=int, default=50, help="forecast the N most traded items per league")
    pr.add_argument("--gru-device", help="cuda / cpu (default: cuda if available)")
    pr.add_argument("--out", type=Path, help="default: <data-dir>/forecasts.parquet")
    pr.set_defaults(func=cmd_predict)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
