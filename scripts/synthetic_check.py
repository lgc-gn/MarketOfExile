"""End-to-end check on synthetic data: random-walk prices -> pairs -> solver -> no-change baseline.

    python scripts/synthetic_check.py
"""
import sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marketofexile import baseline, solver  # noqa: E402
from marketofexile.items import EXALTED  # noqa: E402

rng = np.random.default_rng(0)
n_items, n_pairs, n_hours = 700, 3900, 48
items = np.array([EXALTED] + [f"Item{i}" for i in range(n_items - 1)])
logp = np.r_[0.0, rng.normal(0, 3, n_items - 1)]

frames, truth = [], []
for h in range(n_hours):
    logp[1:] += rng.normal(0, 0.02, n_items - 1)  # 2%/hour random walk
    a = rng.integers(0, n_items, n_pairs)
    b = np.where(np.arange(n_pairs) < 600, 0, rng.integers(0, n_items, n_pairs))
    k = a != b
    a, b = a[k], b[k]
    va = rng.lognormal(7, 2, len(a)) / np.exp(logp[a])
    vb = va * np.exp(logp[a] - logp[b] + rng.normal(0, 0.03, len(a)))
    frames.append(pd.DataFrame(dict(hour=h * 3600, league="L", item_a=items[a], item_b=items[b], volume_a=va, volume_b=vb)))
    truth.append(pd.DataFrame(dict(hour=h * 3600, item=items, true_log=logp.copy())))
pairs = pd.concat(frames, ignore_index=True)

t = time.time()
prices = solver.solve_prices(pairs)
dt = time.time() - t
err = prices.merge(pd.concat(truth), on=["hour", "item"])
err = (err.log_price - err.true_log).abs()
print(f"solver: {n_hours} hours x ~{n_pairs} pairs in {dt:.1f}s ({dt / n_hours * 1000:.0f} ms/hour); "
      f"median abs log error {err.median():.4f}, p95 {err.quantile(0.95):.4f}")

targets = baseline.make_targets(prices, horizons=(1, 3, 6))
print(baseline.report(targets, baseline.no_change(targets)).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
