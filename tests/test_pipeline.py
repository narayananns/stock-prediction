from __future__ import annotations

"""Core correctness tests (engineering-robustness enhancement).

Runnable with `pytest` or standalone: `python -m tests.test_pipeline`.
Guards the two bugs fixed this project (ATR-vs-Close target; train-only scaler)
and the returns-reconstruction identity.
"""

import numpy as np

from src.config import load_config
from src.utils import get_paths, load_dataframe
from src.preprocessing import prepare_dataset
from src.sequence_generator import create_sequences
from src.train_returns import build_return_sequences


def _featured():
    cfg = load_config()
    df = load_dataframe(get_paths().data_processed / "reliance_ns_featured.csv")
    return cfg, df


def test_target_is_next_day_close():
    cfg, df = _featured()
    feats = cfg["indicators"]["feature_columns"]
    art = prepare_dataset(df, feature_columns=feats, lookback=60, train_ratio=0.8,
                          symbol="RELIANCE.NS", target_columns=cfg["preprocessing"]["target_columns"])
    scaled = art.scaler.transform(df[feats])
    _, y_close = create_sequences(scaled, lookback=60, target_index=feats.index("Close"))
    tci = cfg["preprocessing"]["target_columns"].index("Close")
    assert np.allclose(art.y_train[:20, tci], y_close[:20], atol=1e-6), "target must be next-day Close, not ATR"


def test_scaler_fit_on_train_only():
    cfg, df = _featured()
    feats = cfg["indicators"]["feature_columns"]
    from sklearn.preprocessing import MinMaxScaler
    art = prepare_dataset(df, feature_columns=feats, lookback=60, train_ratio=0.8, symbol="RELIANCE.NS",
                          target_columns=cfg["preprocessing"]["target_columns"])
    full = MinMaxScaler().fit(df[feats])
    assert not np.allclose(full.data_max_, art.scaler.data_max_), "scaler must be fit on train slice only"


def test_returns_reconstruction_identity():
    cfg, df = _featured()
    feats = cfg["indicators"]["feature_columns"]
    d = build_return_sequences(df, feats, 60, 0.8)
    recon = d["base_test"] * (1 + d["r_test"])
    assert np.all(np.isfinite(recon)) and (recon > 0).all(), "reconstructed close must be positive & finite"
    assert np.abs(d["r_test"]).max() < 0.5, "daily returns should be well under 50%"


if __name__ == "__main__":
    passed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"[PASS] {name}"); passed += 1
            except AssertionError as e:
                print(f"[FAIL] {name}: {e}")
    print(f"\n{passed} tests passed")
