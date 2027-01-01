from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bikecast import ingest, schema  # noqa: E402
from bikecast.config import Config  # noqa: E402

DATA_ROOT = Path(__file__).resolve().parents[1]  # where data/raw/hour.csv lives


def make_raw_frame(
    hours: int = 72,
    start: str = "2011-03-01 00:00",
    drop_hours: tuple[int, ...] = (),
) -> pd.DataFrame:
    """A small frame with every raw column, shaped like hour.csv."""
    ts = pd.date_range(start, periods=hours, freq="h")
    keep = [i for i in range(hours) if i not in set(drop_hours)]
    ts = ts[keep]

    casual = [((i * 7) % 19) + 1 for i in keep]
    registered = [40 + ((i * 11) % 60) for i in keep]
    n = len(keep)
    return pd.DataFrame(
        {
            "instant": list(range(1, n + 1)),
            "dteday": ts.strftime("%Y-%m-%d"),
            "season": [1] * n,
            "yr": [ts[i].year - 2011 for i in range(n)],
            "mnth": [t.month for t in ts],
            "hr": [t.hour for t in ts],
            "holiday": [0] * n,
            "weekday": [t.weekday() for t in ts],
            "workingday": [1] * n,
            "weathersit": [1] * n,
            "temp": [0.4] * n,
            "atemp": [0.45] * n,
            "hum": [0.6] * n,
            "windspeed": [0.15] * n,
            "casual": casual,
            "registered": registered,
            "cnt": [c + r for c, r in zip(casual, registered)],
        }
    )


def write_project_csv(root: Path, df: pd.DataFrame) -> Config:
    """Write a raw frame into a throwaway project and return its Config."""
    path = root / "data" / "raw" / "hour.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return Config(project_root=root, raw_csv_sha256=sha)


@pytest.fixture(scope="session")
def cfg() -> Config:
    return Config()


@pytest.fixture(scope="session")
def real(cfg: Config) -> pd.DataFrame:
    return ingest.read_hourly(cfg)


@pytest.fixture()
def synthetic(tmp_path: Path) -> Config:
    return write_project_csv(tmp_path, make_raw_frame())


def make_observed_frame(
    hours: int = 48,
    start: str = "2012-01-01 00:00",
    drop: tuple[int, ...] = (),
    base: float = 100.0,
) -> pd.DataFrame:
    """A clean observed frame: hourly ts, inputs filled with constants, cnt = base + i."""
    ts = pd.date_range(start, periods=hours, freq="h")
    keep = [i for i in range(hours) if i not in set(drop)]
    cnt = [base + i for i in keep]
    frame = pd.DataFrame({"ts": ts[keep], "cnt": pd.Series(cnt, dtype="float64")})
    defaults = {
        "season": 1.0,
        "yr": 1.0,
        "mnth": 1.0,
        "hr": 0.0,
        "holiday": 0.0,
        "weekday": 0.0,
        "workingday": 0.0,
        "weathersit": 1.0,
        "temp": 0.4,
        "atemp": 0.45,
        "hum": 0.6,
        "windspeed": 0.15,
    }
    for col, val in defaults.items():
        frame[col] = val
    frame["hr"] = frame["ts"].dt.hour.astype(float)
    return frame


@pytest.fixture(scope="session")
def feature_table(real, cfg):
    from bikecast import features

    return features.build_feature_table(real, cfg)


@pytest.fixture(scope="session")
def tiny_booster():
    """A real but tiny LightGBM booster, trained on synthetic numbers."""
    import lightgbm as lgb
    import numpy as np

    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 4))
    y = X[:, 0] * 2.0 + rng.normal(scale=0.1, size=120)
    params = {
        "objective": "regression_l1",
        "num_leaves": 3,
        "min_data_in_leaf": 5,
        "verbose": -1,
        "num_threads": 1,
        "seed": 1,
        "deterministic": True,
    }
    return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=4)


def make_synthetic_feature_table(
    n: int = 3600,
    start: str = "2011-01-01 00:00",
    switch: int = 1200,
    cfg: Config | None = None,
) -> pd.DataFrame:
    """A fast feature table with a level shift at row `switch`.

    Rows before the switch have cnt around 100, rows after around 400 plus a
    morning/evening peak; the lag and rolling columns are derived properly from cnt.
    """
    from bikecast import features as feat

    cfg = cfg or Config()
    ts = pd.date_range(start, periods=n, freq="h")
    hr = ts.hour.to_numpy()
    regime = np.arange(n) >= switch
    base = np.where(regime, 400.0, 100.0)
    peak = 20.0 * np.isin(hr, [8, 17]) * np.where(regime, 2.5, 1.0)
    cnt = base + peak + hr * 0.5
    s = pd.Series(cnt)

    table = pd.DataFrame({"ts": ts, "cnt": s})
    defaults = {
        "season": 1.0, "yr": 1.0, "mnth": 1.0, "holiday": 0.0, "weekday": 0.0,
        "workingday": 1.0, "weathersit": 1.0, "temp": 0.4, "atemp": 0.45,
        "hum": 0.6, "windspeed": 0.15,
    }
    for col, val in defaults.items():
        table[col] = val
    table["hr"] = hr.astype(float)

    for k in cfg.lags:
        table[f"lag_{k}"] = s.shift(k)
    prev = s.shift(1)
    for w in cfg.rolling_windows:
        table[f"roll_{w}_mean"] = prev.rolling(w, min_periods=1).mean()
        table[f"roll_{w}_max"] = prev.rolling(w, min_periods=1).max()
        table[f"roll_{w}_min"] = prev.rolling(w, min_periods=1).min()

    cols = ["ts", *feat.feature_columns(cfg), "cnt"]
    return table[cols]
