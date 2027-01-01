"""JSONL logs: predictions, alerts, registry events."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import Config


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class JsonlLog:
    """One JSON object per line, appended and flushed immediately."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rec = {"at": utc_now(), **record} if "at" not in record else dict(record)
        line = json.dumps(rec, ensure_ascii=False, default=str)
        if "\n" in line or "\r" in line:
            raise ValueError("record serialised onto more than one line")
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    def read_all(self) -> list[dict]:
        if not self.path.exists():
            return []
        records = []
        for n, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{self.path.name} line {n} is not valid JSON: {exc}") from exc
        return records

    def __len__(self) -> int:
        return len(self.read_all())


def predictions_log(cfg: Config) -> JsonlLog:
    return JsonlLog(cfg.logs_dir / "predictions.jsonl")


def alerts_log(cfg: Config) -> JsonlLog:
    return JsonlLog(cfg.logs_dir / "alerts.jsonl")


def events_log(cfg: Config) -> JsonlLog:
    return JsonlLog(cfg.logs_dir / "registry_events.jsonl")
