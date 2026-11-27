from __future__ import annotations

"""Central configuration loader (spec §29).

Loads ``configs/config.yaml`` as the single source of truth for the whole
project and provides a helper to apply the reproducibility seed. Keeping all
tunables in one YAML file is what makes the experiments reproducible.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from .utils import get_project_root, seed_everything, setup_logging

logger = setup_logging(__name__)

DEFAULT_CONFIG_PATH = get_project_root() / "configs" / "config.yaml"


@lru_cache(maxsize=4)
def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and cache the YAML configuration as a plain dict."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    logger.info("Loaded configuration from %s", path)
    return config


def get_seed(config: dict[str, Any] | None = None) -> int:
    config = config or load_config()
    return int(config.get("reproducibility", {}).get("seed", 42))


def apply_seed(config: dict[str, Any] | None = None) -> int:
    """Apply the configured seed to random / numpy / tensorflow and return it."""
    seed = get_seed(config)
    seed_everything(seed)
    logger.info("Applied global reproducibility seed: %s", seed)
    return seed


def resolve_path(key: str, config: dict[str, Any] | None = None) -> Path:
    """Resolve a project-relative path defined under ``paths`` in the config."""
    config = config or load_config()
    rel = config.get("paths", {}).get(key)
    if rel is None:
        raise KeyError(f"No path configured for key: {key}")
    return get_project_root() / rel


if __name__ == "__main__":  # quick manual verification
    cfg = load_config()
    print("Project:", cfg["project"]["name"])
    print("Stocks:", ", ".join(cfg["data"]["stocks"]))
    print("Date range:", cfg["data"]["start_date"], "->", cfg["data"]["end_date"])
    print("Lookback:", cfg["preprocessing"]["lookback"], "| Split:", cfg["preprocessing"]["train_ratio"])
    print("Features:", len(cfg["indicators"]["feature_columns"]))
    print("Applied seed:", apply_seed(cfg))
