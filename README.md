# MarketOfExile

Path of Exile 2 currency exchange tracker.

## Setup

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Fetch

```
python -m marketofexile.fetch                  # resume from data/fetch_state.json until caught up
python -m marketofexile.fetch --max-hours 48   # stop after 48 new hours
python -m marketofexile.fetch --start 1797537600
```

- Endpoint: `https://web.poecdn.com/api/currency-exchange/poe2/<change_id>`; each response's
  `next_change_id` is the next hour. An hour that isn't published yet returns HTTP 404.
- One gzipped raw file per hour: `data/raw/YYYY/MM/DD/<change_id>.json.gz` (bytes as received).
- Throttled to 1 request/s (`--interval`)
- The resume pointer only moves after that hour's file is on disk, so Ctrl+C or a crash
  loses nothing. A recent hour is ~3.3 MB of JSON but ~185 KB gzipped. A full backfill from
  Dec 2024 is about 17,800 hours: roughly 5 to 6 hours at 1 req/s and under 3.5 GB on disk.

## Parse

```
python -m marketofexile.parse --report         # official leagues seen, first/last hour, pair counts
python -m marketofexile.parse                  # update data/pairs/<day>.parquet
python -m marketofexile.parse --top-n 40       # also data/pairs_top40.parquet + top40_items.txt
python -m marketofexile.parse --all-leagues    # keep community private leagues too
```

By default only official GGG leagues are kept. Leagues that players run publicly are dropped;
`config.OFFICIAL_LEAGUES` lists the official ones seen so far. Use `--league NAME` (repeatable)
to keep only some leagues. Changing the filter needs `--force` to rebuild existing days.

Default leagues are in `marketofexile/config.py`.

One row per hour x league x pair: `hour, change_id, league, market_id, item_a, item_b, name_a, name_b`,
`volume_a/b`, `lowest_stock_a/b`, `highest_stock_a/b`, `lowest_ratio_a/b`, `highest_ratio_a/b`,
and `rate_b_per_a = volume_b / volume_a` 

Display names come from `marketofexile/data/item_names.csv`; unknown IDs
fall back to the last part of the ID.

## Price Solving

```
python -m marketofexile.prices solve                  # data/pairs -> data/prices.parquet
python -m marketofexile.prices solve --pairs data/pairs_top40.parquet --residuals
python -m marketofexile.prices baseline               # no-change metrics by league x horizon
```

- `solver.py`: per hour and league, weighted least squares on log rates from `volume_traded`
  (`log p_a - log p_b = log(volume_b / volume_a)`), Exalted pinned at 1. Weights are
  traded value in Exalted (smaller side), with Huber reweighting to damp junk pairs.
  Items not connected to Exalted that hour are dropped. Output per item-hour: `log_price`,
  `price`, `n_pairs`, `volume_value`, `resid_std`. `rebase(prices, DIVINE)` shows prices in
  Divine; `disagreeing_pairs(residuals)` lists pairs whose direct rate is off the solved cross rate.
- `baseline.py`: `make_targets` builds (item, origin hour, horizon) rows with an observed target
  (origin price may be up to 2 hours stale; targets are never filled in). `no_change` predicts 0;
  `evaluate`/`report` are the shared metrics every later model uses (MAE/RMSE in log units,
  directional accuracy, coverage). No-change scores 0 directional accuracy by construction.
- `scripts/synthetic_check.py`: 700 items x 3,900 pairs x 48 hours of fake data; ~65 ms per hour.

Values marked `GUESS` in the code (weights, Huber constant, 1% noise floor, 0.5% "flat" band,
3% disagreement threshold, item IDs) are first-pass choices to revisit on real data.

## Tests

```
python -m pytest -q
```

## Web page (local)

```
python -m marketofexile.parse
python -m marketofexile.prices solve
python -m marketofexile.serve            # exports JSON, serves site/ at http://localhost:8000 and opens it
python -m marketofexile.serve --no-export --port 8080 --no-browser
python -m marketofexile.export           # only write site/data/*.json
```

- `export.py` turns `data/prices.parquet` into `site/data/index.json` plus one `<league-slug>.json`
  per league: latest price (Exalted), 1h/24h change, 24h traded value, pair count, a `thin` flag,
  and an hourly price series (last 168 hours by default, `null` = no trades that hour). The same-hour
  Divine and Chaos prices are included so the page converts units itself.
- `site/` is plain HTML/CSS/JS with no build step or dependencies, `serve.py` is only a local static server (no caching, so reload shows a new export).
- Page: league picker, unit (auto Div/Ex, Exalted, Divine, Chaos), category and search filters,
  sortable table with 7-day sparklines, tiles for Divine/Chaos rates, and a click-to-open hourly
  chart with hover readout. Thin items are hidden by default.
- GUESS: "thin" = priced from 1 market or under 50 Ex traded in 24h (`THIN_*` in `export.py`).

## Forecast dataset and baselines

```
python -m marketofexile.forecast build              # data/prices.parquet (+ data/pairs for stock) -> data/dataset.parquet
python -m marketofexile.forecast score              # fit, then compare every model with no-change
python -m marketofexile.forecast score --rebuild --top-n 10 --test-frac 0.3
python -m marketofexile.forecast score --test-league "Conquerors of Wraeclast"   # train on earlier leagues
python -m marketofexile.forecast score --no-lgbm    # moving averages only
```

- `dataset.py`: one row per (league, item, origin hour, horizon), the same rows `baseline.make_targets`
  scores no-change on. Features use only data up to the origin hour: returns over 1-24 h, distance from
  6/24/72 h moving averages, volatility, traded value and pair counts, hours since last trade, solver
  residual spread, summed listed stock (from `data/pairs`), the median return across items that hour,
  hour of day, weekday and hours since league start. Built for the 50 most traded items per league
  (`--universe`)
- `time_split`: the last 25% of hours is the test set by default, and training rows whose target lands
  in it are dropped. `--test-league` trains on every other league instead (needs the full backfill).
- Models in `forecast.py`: `no_change`; `ma6`/`ma24` (price returns all the way to its 6/24 h average);
  `ma6_fit`/`ma24_fit` (the same, scaled by a slope fitted on training rows); `lgbm` (one LightGBM model
  per horizon, L1 objective, early stopping on the last 20% of training hours).
- Scoring is on the 20 most traded items per league (`--top-n`); `mae_skill` = 1 - MAE / MAE(no-change),
  so above 0 beats no-change. Scores are also written to `data/forecast_scores.csv`.
- GUESS values: universe of 50, top 20 for scoring, LightGBM settings, stock = midpoint of
  lowest/highest stock, league start = first hour of the league in `prices.parquet`.

## Forecast: PyTorch GRU

Install PyTorch with CUDA into the venv

```
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Train and score it next to every other model:

```
python -m marketofexile.forecast build              # after a new solve
python -m marketofexile.forecast score --gru --test-league "Conquerors of Wraeclast" --earlier-softcore --gru-save data\gru.pt
python -m marketofexile.forecast score --gru --gru-seeds 3 --test-league "Conquerors of Wraeclast" --earlier-softcore --out-scores data\forecast_scores_gru3.csv
python -m marketofexile.forecast score --gru --no-lgbm --gru-epochs 2 --gru-steps 200   # quick check that it runs
```

- `--earlier-softcore` (with `--test-league`): train only on softcore leagues (no HC, no Standard)
  and only on rows whose target is before the test league's first hour. Early Access runs alongside
  every league, so without the cut it would leak market moves from the test week. Use it for LightGBM too.
- `gru.py`: per (league, item, origin hour) the model reads the last 48 hours of the hourly feature
  grid (`dataset.hourly_features`: 1 h return, traded or not, traded value, pairs, residual spread,
  distance from 6/24 h averages, volatility, market median return, staleness) through a 2-layer GRU,
  then adds origin context (league age as log hours, days capped at 60 and a first-week flag; hour of
  day and weekday as sin/cos; 24 h returns; 72 h average distance; 24 h value; liquidity rank).
  One output per horizon, masked L1 loss, AdamW, early stopping on the last 20% of training hours,
  judged on the 20 most traded items per league only (`--gru-val-top-n`, 0 = all 50).
  Inputs are standardized with training rows only and clipped at +-5.
- The whole grid lives on the GPU and windows are gathered by index, so there is no DataLoader.
  `--gru-seeds N` trains N seeds and averages them. Per-epoch losses go to
  `<scores>_gru_history.csv`; `--gru-save` writes weights plus normalization stats.
- Options: `--gru-seq-len`, `--gru-hidden`, `--gru-layers`, `--gru-epochs`, `--gru-batch`, `--gru-lr`,
  `--gru-dropout`, `--gru-steps` (steps per epoch), `--gru-device cpu`, `--gru-train-top-n`.
- GUESS values: window 48 h, hidden 64, 2 layers, dropout 0.1, batch 1024, lr 1e-3, patience 4,
  no item embedding (the held-out league's items differ from earlier leagues).

## Forecast backtest: every league start

One test week is ~3,200 rows per horizon, so a 1-2 point skill gap between models is noise.
`backtest` scores the first week of every softcore challenge league (Dawn of the Hunt through the
current one), each time training only on softcore rows whose target is before that league started.

```
python -m marketofexile.forecast backtest                       # no-change, MA models, LightGBM
python -m marketofexile.forecast backtest --gru                 # + GRU (one training per league)
python -m marketofexile.forecast backtest --gru --gru-seeds 3 --out-scores data\backtest_gru3.csv
python -m marketofexile.forecast backtest --test-league "Runes of Aldur" --test-hours 336
```

- Prints MAE skill per model x horizon x test league, then all folds together: `pooled_skill`
  (1 - total MAE / total no-change MAE over every fold), mean and worst fold skill, and in how many
  folds the model beats no-change. Writes `data/backtest_scores.csv` (per fold) and `_summary.csv`.
- Early stopping for LightGBM and the GRU looks like the test too: the first week of the training
  league that started last (top 20 items), with every row touching that week left out of fitting.
  `--last-hours-val` switches back to the last 20% of training hours. `score --league-start-val`
  uses the same validation for a single test league.
- With LightGBM and `--gru` both on, a `blend` model (50/50 average of the two, `BLEND_W` in
  `forecast.py`) is scored as well.

## Forecasts on the price page

```
python -m marketofexile.forecast score --gru --no-lgbm --gru-seeds 3 --test-league "Conquerors of Wraeclast" --earlier-softcore --league-start-val --gru-save data\gru\gru.pt
python -m marketofexile.forecast predict      # data\gru\gru*.pt -> data\forecasts.parquet
python -m marketofexile.serve                 # export picks up data\forecasts.parquet
```

- The first command trains the 3 GRU models exactly like the backtest's newest fold (softcore leagues,
  everything before the current league started) and saves `data\gru\gru_seed0..2.pt`. Retrain when a
  new league starts. After each hourly fetch, parse and solve, only `predict` and the export need to run.
- `predict` forecasts the 50 most traded items per running league (traded in the last day of the data)
  that traded in the league's latest hour. `--all-leagues` includes ended leagues, `--models` picks
  other checkpoints. Output: league, item, origin, horizon, `pred_change` (log), `pred_pct`, `n_models`.
- `export` adds `fc_1h` / `fc_3h` / `fc_6h` (%) to items when the forecast is from the league's latest
  hour, and skips stale forecasts with a warning. The page shows "Next 1h / 3h / 6h" columns (sortable)
  and a dashed forecast after the last hour on the chart. Leagues without forecasts hide the columns.
