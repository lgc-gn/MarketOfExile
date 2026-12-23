"""GRU price forecaster (PyTorch), scored with the same rows and metrics as the baselines.

    python -m marketofexile.forecast score --gru --test-league "Conquerors of Wraeclast" --earlier-softcore
    python -m marketofexile.forecast score --gru --no-lgbm --gru-seeds 3 --gru-save data/gru.pt

What it sees, per (league, item, origin hour):
  - a window of the last `seq_len` hours (GUESS: 48) of the item's hourly grid from
    `dataset.hourly_features`: 1 h return, traded/not traded, traded value, pair count,
    solver residual spread, distance from the 6/24 h moving averages, 24 h volatility,
    the market-wide median 1 h return and staleness
  - context at the origin: league age (log hours, days capped at 60, first-week flag),
    hour of day and weekday (sin/cos), 24 h return, market 24 h return, distance from the
    72 h average, 24 h traded value, staleness and the item's liquidity rank
One model predicts every horizon at once (one output per horizon, L1 loss on the
horizons that have an observed target). Early stopping on the last 20% of training
hours, like LightGBM, but judged only on the 20 most traded items per league (the scored
ones; the thin items' noise stopped training after one epoch). No item embedding: the held-out league has items the earlier
leagues barely traded, and the model should work from price behavior, not identity.

Everything is built once into a few tensors that live on the GPU (a few hundred MB for
the 50-item universe), and windows are gathered by index, so an epoch is a few seconds
to tens of seconds on an RTX 2070 Super. It also runs on CPU, just slowly.
"""
from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, dataset

log = logging.getLogger("moe.gru")

SEQ_FEATURES = ["ret_1", "observed", "log_value", "n_pairs", "resid_std", "dev_ma_6",
                "dev_ma_24", "vol_24", "mkt_ret_1", "staleness"]
CTX_FEATURES = ["age_log", "age_days", "first_week", "hod_sin", "hod_cos", "dow_sin", "dow_cos",
                "ret_24", "mkt_ret_24", "dev_ma_72", "log_value_24", "staleness", "rank_log"]
CLIP = 5.0  # standardized inputs are clipped to +-5 (thin-market jumps are several x price)


@dataclass
class GRUConfig:
    # GUESS: first-pass settings, not tuned.
    seq_len: int = 48
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.1
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 30
    patience: int = 4               # epochs without a better validation MAE
    steps_per_epoch: int | None = None  # None = one pass over the training rows
    early_stop_frac: float = 0.2
    val_mode: str = "last_hours"   # or "league_start": first val_hours of the latest training league
    val_hours: int = 168
    val_top_n: int | None = 20      # early-stop on the items that get scored (None = all)
    seeds: list[int] = field(default_factory=lambda: [0])
    device: str | None = None       # None = cuda if available
    train_top_n: int | None = None  # train only on the N most traded items per league
    save_path: Path | None = None


def _require_torch():
    try:
        import torch
    except ImportError as e:
        raise SystemExit("PyTorch is not installed; see README (Forecast: GRU) for the CUDA install command") from e
    return torch


# ---------------------------------------------------------------- data

@dataclass
class Tensors:
    """Numpy arrays for every sample (one per league, item, origin) plus the padded hourly grid."""
    seq: np.ndarray        # [n_grid_rows, n_seq] standardized later
    pos: np.ndarray        # [n_samples] row of the sample's origin hour in `seq`
    ctx: np.ndarray        # [n_samples, n_ctx]
    y: np.ndarray          # [n_samples, n_horizons], NaN = no observed target
    keys: pd.DataFrame     # league, item, origin per sample
    horizons: list[int]


def _derive(feats: pd.DataFrame, ranks: pd.DataFrame) -> pd.DataFrame:
    f = feats.merge(ranks, on=["league", "item"], how="left")
    f["observed"] = (f["staleness"] == 0).astype(float)
    age = f["hours_since_start"].clip(lower=0).astype(float)
    f["age_log"] = np.log1p(age)
    f["age_days"] = (age / 24).clip(upper=60)
    f["first_week"] = (age < 168).astype(float)
    f["hod_sin"] = np.sin(2 * math.pi * f["hour_of_day"] / 24)
    f["hod_cos"] = np.cos(2 * math.pi * f["hour_of_day"] / 24)
    f["dow_sin"] = np.sin(2 * math.pi * f["day_of_week"] / 7)
    f["dow_cos"] = np.cos(2 * math.pi * f["day_of_week"] / 7)
    f["rank_log"] = np.log(f["liquid_rank"].fillna(50).astype(float))
    return f


def build_tensors(df: pd.DataFrame, feats: pd.DataFrame, seq_len: int) -> Tensors:
    """df: dataset rows (league, item, origin, horizon, actual_change, liquid_rank).
    feats: `dataset.hourly_features` grid for (at least) the same league x items."""
    horizons = sorted(int(h) for h in df["horizon"].unique())
    ranks = df.groupby(["league", "item"], sort=False)["liquid_rank"].first().reset_index()
    f = _derive(feats.merge(ranks[["league", "item"]], on=["league", "item"]), ranks)
    f = f.sort_values(["league", "item", "origin"], ignore_index=True)

    # Pad seq_len - 1 empty rows before each series so a window never reaches the previous one.
    pad = seq_len - 1
    series_id = f.groupby(["league", "item"], sort=False).ngroup().to_numpy()
    f["row"] = np.arange(len(f)) + pad * (series_id + 1)
    n_rows = len(f) + pad * (series_id.max() + 1 if len(f) else 0)
    seq = np.zeros((n_rows, len(SEQ_FEATURES)), np.float32)
    seq[:] = np.nan
    seq[f["row"].to_numpy()] = f[SEQ_FEATURES].to_numpy(np.float32)

    y = (df.pivot_table(index=dataset.KEY_COLS, columns="horizon", values=dataset.TARGET_COL, aggfunc="first")
           .reindex(columns=horizons).reset_index())
    s = y[dataset.KEY_COLS].merge(f[dataset.KEY_COLS + ["row"] + CTX_FEATURES], on=dataset.KEY_COLS, how="left")
    if s["row"].isna().any():
        raise ValueError(f"{int(s['row'].isna().sum())} dataset rows have no hourly features")
    return Tensors(seq=seq, pos=s["row"].to_numpy(np.int64), ctx=s[CTX_FEATURES].to_numpy(np.float32),
                   y=y[horizons].to_numpy(np.float32), keys=y[dataset.KEY_COLS], horizons=horizons)


def _standardize(a: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    z = (a - mean) / std
    return np.nan_to_num(np.clip(z, -CLIP, CLIP), nan=0.0).astype(np.float32)


def _norm_stats(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(a, axis=0)
    std = np.nanstd(a, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    return np.nan_to_num(mean).astype(np.float32), std.astype(np.float32)


# ---------------------------------------------------------------- model

def make_model(n_seq: int, n_ctx: int, n_out: int, cfg: GRUConfig):
    torch = _require_torch()
    nn = torch.nn

    class GRUForecaster(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(n_seq, cfg.hidden)
            self.gru = nn.GRU(cfg.hidden, cfg.hidden, cfg.layers, batch_first=True,
                              dropout=cfg.dropout if cfg.layers > 1 else 0.0)
            self.head = nn.Sequential(
                nn.Linear(cfg.hidden + n_ctx, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(cfg.hidden, n_out),
            )
            # Typical moves are a few % (0.0x log), so start the outputs near zero = no change.
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, x, c):
            h, _ = self.gru(torch.nn.functional.gelu(self.inp(x)))
            return self.head(torch.cat([h[:, -1], c], dim=1)) * 0.1

    return GRUForecaster()


class _Gather:
    """Builds [B, seq_len, n_seq] windows on the device from row indices."""

    def __init__(self, torch, seq, seq_len, device):
        self.torch = torch
        self.seq = torch.as_tensor(seq, device=device)
        self.offsets = torch.arange(-seq_len + 1, 1, device=device)

    def __call__(self, pos):
        return self.seq[pos[:, None] + self.offsets]


def _masked_l1(torch, pred, y):
    mask = ~torch.isnan(y)
    return (pred - torch.nan_to_num(y)).abs().mul(mask).sum() / mask.sum().clamp(min=1)


def _predict(torch, model, gather, pos, ctx, batch_size):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(pos), batch_size * 4):
            p = pos[i:i + batch_size * 4]
            out.append(model(gather(p), ctx[i:i + batch_size * 4]).float())
    return torch.cat(out) if out else torch.empty(0, device=pos.device)


def train_one(t_seq, tr, va, cfg: GRUConfig, seed: int, n_out: int):
    """tr/va: dicts of numpy pos, ctx, y. Returns (model, gather, device, best val MAE, history)."""
    torch = _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    gather = _Gather(torch, t_seq, cfg.seq_len, device)
    T = {k: {n: torch.as_tensor(v, device=device) for n, v in d.items()} for k, d in (("tr", tr), ("va", va))}

    model = make_model(t_seq.shape[1], tr["ctx"].shape[1], n_out, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    n = len(tr["pos"])
    steps = cfg.steps_per_epoch or math.ceil(n / cfg.batch_size)
    best, best_state, bad, hist = float("inf"), None, 0, []
    g = torch.Generator(device="cpu").manual_seed(seed)
    for epoch in range(cfg.max_epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n, generator=g).to(device)
        total = torch.zeros((), device=device)
        for s in range(steps):
            idx = perm[(s * cfg.batch_size) % n:][:cfg.batch_size]
            loss = _masked_l1(torch, model(gather(T["tr"]["pos"][idx]), T["tr"]["ctx"][idx]), T["tr"]["y"][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach()  # no per-step GPU sync
        total = float(total)
        val = float(_masked_l1(torch, _predict(torch, model, gather, T["va"]["pos"], T["va"]["ctx"], cfg.batch_size),
                               T["va"]["y"])) if len(va["pos"]) else total / steps
        sched.step(val)
        hist.append({"seed": seed, "epoch": epoch, "train_l1": total / steps, "val_l1": val})
        log.info("seed %d epoch %2d: train L1 %.5f  val L1 %.5f  lr %.1e  (%.1fs)", seed, epoch,
                 total / steps, val, opt.param_groups[0]["lr"], time.time() - t0)
        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, gather, device, best, hist


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: pd.DataFrame,
                cfg: GRUConfig | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Train on `train` rows (early stopping on its last hours), predict `test` rows.

    Returns predicted change aligned to test.index and the per-epoch training history.
    Seeds in cfg.seeds are trained separately and their predictions averaged.
    """
    torch = _require_torch()
    cfg = cfg or GRUConfig()
    if cfg.train_top_n is not None:
        train = train[train["liquid_rank"] <= cfg.train_top_n]
    hmax = int(max(train["horizon"].max(), test["horizon"].max()))
    hours = np.sort(train["origin"].unique())
    stop_at = hours[int(len(hours) * (1 - cfg.early_stop_frac))]

    both = pd.concat([train.assign(_part="train"), test.assign(_part="test")], ignore_index=True)
    t = build_tensors(both, feats, cfg.seq_len)
    part = t.keys.merge(both.groupby(dataset.KEY_COLS)["_part"].first().reset_index(), on=dataset.KEY_COLS)["_part"]
    is_test = (part == "test").to_numpy()
    origin = t.keys["origin"].to_numpy()
    if cfg.val_mode == "league_start":
        tr = ~is_test  # the latest-starting league must come from training rows, not the test league
        fit_m, val_m, vl = dataset.league_start_val(t.keys["league"].to_numpy()[tr], origin[tr], hmax, cfg.val_hours)
        is_fit, is_val = np.zeros_like(tr), np.zeros_like(tr)
        is_fit[tr], is_val[tr] = fit_m, val_m
        log.info("gru: validation on the first %d h of %s", cfg.val_hours, vl)
    else:
        is_fit = ~is_test & (origin + hmax * dataset.H < stop_at)
        is_val = ~is_test & (origin >= stop_at)
    if cfg.val_top_n is not None:
        rank = t.keys.merge(both.groupby(["league", "item"])["liquid_rank"].first().reset_index(),
                            on=["league", "item"], how="left")["liquid_rank"].to_numpy()
        is_val &= rank <= cfg.val_top_n
    log.info("gru: %d fit, %d validation, %d test samples (league, item, origin), horizons %s, device %s",
             is_fit.sum(), is_val.sum(), is_test.sum(), t.horizons,
             cfg.device or ("cuda: " + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"))

    # Standardize with training rows only (grid rows inside the training windows).
    fit_rows = np.unique((t.pos[is_fit, None] + np.arange(-cfg.seq_len + 1, 1)).ravel())
    s_mean, s_std = _norm_stats(t.seq[fit_rows])
    c_mean, c_std = _norm_stats(t.ctx[is_fit])
    seq = _standardize(t.seq, s_mean, s_std)
    seq[np.isnan(t.seq).all(axis=1)] = 0.0  # padding rows
    ctx = _standardize(t.ctx, c_mean, c_std)

    def part_of(m):
        return {"pos": t.pos[m], "ctx": ctx[m], "y": t.y[m]}

    preds, hist = [], []
    for seed in cfg.seeds:
        model, gather, device, best, h = train_one(seq, part_of(is_fit), part_of(is_val), cfg, seed, len(t.horizons))
        log.info("seed %d: best validation L1 %.5f", seed, best)
        hist += h
        te = part_of(is_test)
        p = _predict(torch, model, gather, torch.as_tensor(te["pos"], device=device),
                     torch.as_tensor(te["ctx"], device=device), cfg.batch_size)
        preds.append(p.cpu().numpy())
        if cfg.save_path is not None:
            path = Path(cfg.save_path)
            path = path.with_name(f"{path.stem}_seed{seed}{path.suffix}") if len(cfg.seeds) > 1 else path
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": {**asdict(cfg), "save_path": str(cfg.save_path)},
                        "horizons": t.horizons, "seq_features": SEQ_FEATURES, "ctx_features": CTX_FEATURES,
                        "seq_mean": s_mean, "seq_std": s_std, "ctx_mean": c_mean, "ctx_std": c_std}, path)
            log.info("model -> %s", path)

    p = np.mean(preds, axis=0)
    wide = pd.DataFrame(p, columns=t.horizons).assign(**{c: t.keys.loc[is_test, c].to_numpy()
                                                          for c in dataset.KEY_COLS})
    long = wide.melt(id_vars=dataset.KEY_COLS, var_name="horizon", value_name="pred_change")
    long["horizon"] = long["horizon"].astype(test["horizon"].dtype)
    out = test[dataset.KEY_COLS + ["horizon"]].reset_index().merge(long, on=dataset.KEY_COLS + ["horizon"], how="left")
    return pd.Series(out["pred_change"].to_numpy(), index=out["index"].to_numpy(), name="pred_change"), pd.DataFrame(hist)


def hourly_features_for(df: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """The hourly grid for the (league, item) pairs in `df`, with league start from all of `prices`."""
    from .baseline import hour_seconds
    starts = prices.assign(hour=hour_seconds(prices["hour"])).groupby("league")["hour"].min().to_dict()
    keep = df[["league", "item"]].drop_duplicates()
    p = prices.merge(keep, on=["league", "item"])
    feats, _, _ = dataset.hourly_features(p, None, top_n=None, league_start=starts)
    return feats


def add_args(p: argparse.ArgumentParser) -> None:
    d = GRUConfig()
    p.add_argument("--gru-seq-len", type=int, default=d.seq_len)
    p.add_argument("--gru-hidden", type=int, default=d.hidden)
    p.add_argument("--gru-layers", type=int, default=d.layers)
    p.add_argument("--gru-epochs", type=int, default=d.max_epochs)
    p.add_argument("--gru-batch", type=int, default=d.batch_size)
    p.add_argument("--gru-lr", type=float, default=d.lr)
    p.add_argument("--gru-dropout", type=float, default=d.dropout)
    p.add_argument("--gru-val-top-n", type=int, default=d.val_top_n,
                   help="early-stop on the N most traded items per league (0 = all)")
    p.add_argument("--gru-steps", type=int, help="steps per epoch (default: one pass over training rows)")
    p.add_argument("--gru-seeds", type=int, default=1, help="train this many seeds and average them")
    p.add_argument("--gru-device", help="cuda / cpu (default: cuda if available)")
    p.add_argument("--gru-train-top-n", type=int)
    p.add_argument("--gru-save", type=Path, help="save the trained model here (.pt)")


def config_from_args(args) -> GRUConfig:
    return GRUConfig(seq_len=args.gru_seq_len, hidden=args.gru_hidden, layers=args.gru_layers,
                     max_epochs=args.gru_epochs, batch_size=args.gru_batch, lr=args.gru_lr,
                     dropout=args.gru_dropout, val_top_n=args.gru_val_top_n or None,
                     steps_per_epoch=args.gru_steps, seeds=list(range(args.gru_seeds)),
                     device=args.gru_device, train_top_n=args.gru_train_top_n, save_path=args.gru_save)


# ---------------------------------------------------------------- live forecasts

def load_models(paths: list[Path], device: str | None = None) -> list[tuple[object, dict]]:
    """Saved checkpoints (`--gru-save`) -> [(model in eval mode, checkpoint dict)]."""
    torch = _require_torch()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = []
    for p in paths:
        ck = torch.load(p, map_location=dev, weights_only=False)
        c = ck["config"]
        cfg = GRUConfig(seq_len=c["seq_len"], hidden=c["hidden"], layers=c["layers"], dropout=c["dropout"])
        if ck["seq_features"] != SEQ_FEATURES or ck["ctx_features"] != CTX_FEATURES:
            raise SystemExit(f"{p} was trained with other features; retrain it")
        m = make_model(len(SEQ_FEATURES), len(CTX_FEATURES), len(ck["horizons"]), cfg).to(dev)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        out.append((m, {**ck, "cfg": cfg, "path": str(p), "device": dev}))
    if not out:
        raise SystemExit("no GRU models found; train with: forecast score --gru --gru-save data/gru/gru.pt")
    return out


def latest_windows(prices: pd.DataFrame, seq_len: int, top_n: int = 50) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """For each league's latest hour: the items (of the top_n universe) that traded in that hour,
    their last `seq_len` hours of SEQ_FEATURES (NaN-padded in front) and CTX_FEATURES.

    Items that didn't trade in the latest hour get no forecast (their origin would be stale).
    """
    from .baseline import hour_seconds
    p = prices.assign(hour=hour_seconds(prices["hour"]))
    starts = p.groupby("league")["hour"].min().to_dict()
    feats, uni, _ = dataset.hourly_features(p, None, top_n=top_n, league_start=starts)
    f = _derive(feats, uni).sort_values(["league", "item", "origin"], ignore_index=True)
    latest = p.groupby("league")["hour"].max()
    keys, seqs, ctxs = [], [], []
    for (lg, it), g in f.groupby(["league", "item"], sort=False):
        last = g.iloc[-1]
        if last["origin"] != latest[lg] or last["staleness"] != 0:
            continue
        w = g[SEQ_FEATURES].to_numpy(np.float32)[-seq_len:]
        if len(w) < seq_len:
            w = np.vstack([np.full((seq_len - len(w), w.shape[1]), np.nan, np.float32), w])
        keys.append((lg, it, int(last["origin"])))
        seqs.append(w)
        ctxs.append(last[CTX_FEATURES].to_numpy(np.float32))
    k = pd.DataFrame(keys, columns=dataset.KEY_COLS)
    if not keys:
        return k, np.zeros((0, seq_len, len(SEQ_FEATURES)), np.float32), np.zeros((0, len(CTX_FEATURES)), np.float32)
    return k, np.stack(seqs), np.stack(ctxs).astype(np.float32)


def predict_latest(prices: pd.DataFrame, models: list[tuple[object, dict]], top_n: int = 50) -> pd.DataFrame:
    """Average forecast of every model for each league's latest hour.

    Returns league, item, origin (Unix s), horizon, pred_change (log), pred_pct, n_models.
    """
    torch = _require_torch()
    seq_len = models[0][1]["cfg"].seq_len
    horizons = models[0][1]["horizons"]
    if any(ck["cfg"].seq_len != seq_len or ck["horizons"] != horizons for _, ck in models):
        raise SystemExit("all GRU models must share window length and horizons")
    keys, seq, ctx = latest_windows(prices, seq_len, top_n)
    if keys.empty:
        return pd.DataFrame(columns=dataset.KEY_COLS + ["horizon", "pred_change", "pred_pct", "n_models"])
    preds = []
    with torch.no_grad():
        for m, ck in models:
            dev = ck["device"]
            pad = np.isnan(seq).all(axis=2)
            x = _standardize(seq, ck["seq_mean"], ck["seq_std"])
            x[pad] = 0.0
            c = _standardize(ctx, ck["ctx_mean"], ck["ctx_std"])
            preds.append(m(torch.as_tensor(x, device=dev), torch.as_tensor(c, device=dev)).float().cpu().numpy())
    p = np.mean(preds, axis=0)
    out = pd.DataFrame(p, columns=horizons).join(keys).melt(id_vars=dataset.KEY_COLS, var_name="horizon",
                                                            value_name="pred_change")
    out["horizon"] = out["horizon"].astype(int)
    out["pred_pct"] = np.expm1(out["pred_change"]) * 100
    out["n_models"] = len(models)
    return out.sort_values(["league", "item", "horizon"], ignore_index=True)
