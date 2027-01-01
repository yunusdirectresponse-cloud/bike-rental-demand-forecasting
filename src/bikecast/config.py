"""Paths, thresholds, windows and the seed. One place, no numbers hidden in modules."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# sha256 of the UCI Bike Sharing hour.csv this project was designed against.
DEFAULT_RAW_SHA256 = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"


def default_project_root() -> Path:
    env = os.environ.get("BIKECAST_ROOT")
    if env:
        return Path(env).resolve()
    # src/bikecast/config.py -> project root
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    project_root: Path = field(default_factory=default_project_root)
    data_root: Path | None = None  # where data/raw/hour.csv lives; defaults to project_root
    raw_csv_sha256: str = DEFAULT_RAW_SHA256

    # Replay split: train on 2011, replay 2012 hour by hour.
    train_start: str = "2011-01-01 00:00"
    train_end: str = "2011-12-31 23:00"
    replay_start: str = "2012-01-01 00:00"
    replay_end: str = "2012-12-31 23:00"

    # Feature builder.
    lags: tuple[int, ...] = (1, 2, 24, 168)
    rolling_windows: tuple[int, ...] = (24, 168)

    # Error monitor (the only retrain trigger).
    error_window_hours: int = 24
    error_min_observed: int = 12
    error_factor: float = 1.5
    retrain_cooldown_hours: int = 48

    # Drift monitor (alert only, never acts): rolling 24 h mean of each weather
    # input against the distribution of daily means over the trailing reference days.
    drift_z_threshold: float = 3.0
    drift_window_hours: int = 24
    drift_reference_days: int = 28
    drift_min_reference_days: int = 7
    drift_min_observed: int = 12
    drift_alert_cooldown_hours: int = 24

    # Promotion gate.
    promotion_margin: float = 0.95
    gate_window_hours: int = 168
    gate_min_observed: int = 24
    validation_weeks: int = 4

    # LightGBM parameters.
    objective: str = "regression_l1"
    num_leaves: int = 31
    learning_rate: float = 0.05
    n_estimators: int = 300
    min_child_samples: int = 20
    num_threads: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        object.__setattr__(self, "project_root", Path(self.project_root))
        if self.data_root is not None:
            object.__setattr__(self, "data_root", Path(self.data_root))

    @property
    def raw_csv_path(self) -> Path:
        base = self.project_root if self.data_root is None else self.data_root
        return base / "data" / "raw" / "hour.csv"

    @property
    def registry_dir(self) -> Path:
        return self.project_root / "registry"

    @property
    def models_dir(self) -> Path:
        return self.registry_dir / "models"

    @property
    def registry_path(self) -> Path:
        return self.registry_dir / "registry.json"

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    def ensure_dirs(self) -> None:
        for d in (self.registry_dir, self.models_dir, self.logs_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
