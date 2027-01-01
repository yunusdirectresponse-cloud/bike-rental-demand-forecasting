"""The model registry (registry/registry.json) and safe loading of model artifacts.

The JSON file holds the active version, the rollback stack and one entry per version.
Artifacts are LightGBM text boosters under registry/models/; load_booster only accepts
files there whose sha256 matches the registry entry, and never loads pickle.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from . import logging_setup
from .config import Config

SCHEMA_VERSION = 1
_MODEL_FILE = re.compile(r"^v(\d+)\.txt$")


class RegistryError(RuntimeError):
    """The registry state is invalid or the operation is not allowed."""


class ModelLoadError(RegistryError):
    """The model artifact failed a safety check."""


def _empty_state() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "active": None,
        "rollback_stack": [],
        "previous": None,
        "models": {},
    }


def _version_number(version: str) -> int:
    match = re.fullmatch(r"v(\d+)", str(version))
    if not match:
        raise RegistryError(f"bad version name: {version!r}")
    return int(match.group(1))


def _iso(value) -> str:
    return pd.Timestamp(value).isoformat()


class Registry:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.path = Path(cfg.registry_path)
        self._state = self._read()

    # -- reading and writing -----------------------------------------------------------
    def _read(self) -> dict:
        if not self.path.exists():
            return _empty_state()
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RegistryError(f"{self.path.name} is not valid JSON: {exc}") from exc
        self._validate(state)
        return state

    @staticmethod
    def _validate(state: dict) -> None:
        for key in ("schema_version", "active", "rollback_stack", "models"):
            if key not in state:
                raise RegistryError(f"registry is missing key {key!r}")
        if state["schema_version"] != SCHEMA_VERSION:
            raise RegistryError(f"unsupported registry schema_version {state['schema_version']}")
        models = state["models"]
        if not isinstance(models, dict):
            raise RegistryError("'models' must be an object")
        active = state["active"]
        if active is not None and active not in models:
            raise RegistryError(f"active version {active!r} is not in models")
        stack = state["rollback_stack"]
        if not isinstance(stack, list) or any(v not in models for v in stack):
            raise RegistryError("rollback_stack holds an unknown version")
        for version, entry in models.items():
            _version_number(version)
            for key in ("file", "sha256", "status"):
                if key not in entry:
                    raise RegistryError(f"model {version} is missing {key!r}")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._state, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def state(self) -> dict:
        return copy.deepcopy(self._state)

    @property
    def active_version(self) -> str | None:
        return self._state["active"]

    def versions(self) -> list[str]:
        return sorted(self._state["models"], key=_version_number)

    def entry(self, version: str) -> dict:
        if version not in self._state["models"]:
            raise RegistryError(f"unknown version {version!r}")
        return self._state["models"][version]

    def next_version(self) -> str:
        numbers = [_version_number(v) for v in self._state["models"]]
        return f"v{max(numbers, default=0) + 1}"

    # -- artifacts ---------------------------------------------------------------------
    def resolve_model_path(self, rel: str) -> Path:
        """Accept only registry/models/v<N>.txt, resolved inside the models directory."""
        if not isinstance(rel, str) or not rel:
            raise ModelLoadError("model file reference is empty")
        p = Path(rel)
        if p.is_absolute():
            raise ModelLoadError(f"absolute model path refused: {rel}")
        if ".." in p.parts:
            raise ModelLoadError(f"path traversal refused: {rel}")
        if len(p.parts) != 2 or p.parts[0] != "models":
            raise ModelLoadError(f"model file must sit at models/<name>: {rel}")
        if not _MODEL_FILE.match(p.name):
            raise ModelLoadError(f"model file name must be v<N>.txt: {rel}")

        models_dir = self.cfg.models_dir.resolve()
        candidate = (self.cfg.registry_dir / rel).resolve()
        if candidate.parent != models_dir:
            raise ModelLoadError(f"model file resolves outside models directory: {rel}")
        if not candidate.is_file():
            raise ModelLoadError(f"model file missing: {rel}")
        return candidate

    def store_booster(self, booster, version: str) -> dict:
        """Write a LightGBM text booster to registry/models/v<N>.txt and hash it."""
        text = booster.model_to_string()
        if not isinstance(text, str) or not text.strip():
            raise RegistryError("booster produced no model text")
        self.cfg.models_dir.mkdir(parents=True, exist_ok=True)
        path = self.cfg.models_dir / f"{version}.txt"
        path.write_text(text, encoding="utf-8")
        data = path.read_bytes()
        return {
            "file": f"models/{version}.txt",
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }

    def load_booster(self, version: str | None = None):
        """Load the active (or named) version as a LightGBM text booster."""
        version = self.active_version if version is None else version
        if version is None:
            raise RegistryError("registry has no active version")
        entry = self.entry(version)
        path = self.resolve_model_path(entry["file"])

        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != entry["sha256"]:
            raise ModelLoadError(
                f"sha256 mismatch for {version}: registry says {entry['sha256'][:12]}…, file is {actual[:12]}…"
            )
        if data.startswith(b"\x80"):
            raise ModelLoadError(f"{version} looks like a pickle, not a LightGBM text booster")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ModelLoadError(f"{version} is not a text booster: {exc}") from exc

        import lightgbm as lgb

        try:
            return lgb.Booster(model_file=str(path))
        except Exception as exc:  # LightGBMError and friends
            raise ModelLoadError(f"{version} is not a loadable LightGBM model: {exc}") from exc

    # -- state changes -----------------------------------------------------------------
    def promote(
        self,
        booster,
        *,
        trained_until,
        mae_ref: float,
        params: dict | None = None,
        gate: dict | None = None,
        trained_at=None,
        reason: str | None = None,
    ) -> str:
        version = self.next_version()
        artifact = self.store_booster(booster, version)
        entry: dict[str, Any] = {
            "file": artifact["file"],
            "sha256": artifact["sha256"],
            "status": "active",
            "trained_at": _iso(trained_at if trained_at is not None else datetime.now(timezone.utc)),
            "trained_until": _iso(trained_until),
            "mae_ref": float(mae_ref),
            "gate": gate or {},
            "params": params or {},
        }
        if reason:
            entry["reason"] = reason

        previous_active = self._state["active"]
        if previous_active is not None:
            self._state["models"][previous_active]["status"] = "retired"
            self._state["rollback_stack"].append(previous_active)
        self._state["models"][version] = entry
        self._state["active"] = version
        self._state["previous"] = None
        self.save()

        logging_setup.events_log(self.cfg).append(
            {
                "event": "promotion",
                "version": version,
                "previous_active": previous_active,
                "mae_ref": float(mae_ref),
                "trained_until": entry["trained_until"],
                "gate": gate or {},
                "reason": reason,
            }
        )
        return version

    def log_rejection(
        self,
        *,
        candidate_mae: float | None,
        active_mae: float | None,
        window_hours: int,
        reason: str,
        trained_until=None,
        extra: dict | None = None,
    ) -> None:
        """A candidate lost the gate: record it, change nothing else."""
        record: dict[str, Any] = {
            "event": "rejection",
            "candidate_mae": candidate_mae,
            "active_mae": active_mae,
            "window_hours": int(window_hours),
            "reason": reason,
            "active": self.active_version,
        }
        if trained_until is not None:
            record["trained_until"] = _iso(trained_until)
        if extra:
            record.update(extra)
        logging_setup.events_log(self.cfg).append(record)

    def rollback(self, to: str | None = None) -> str:
        current = self._state["active"]
        if current is None:
            raise RegistryError("registry has no active version to roll back from")
        if to is None:
            if not self._state["rollback_stack"]:
                raise RegistryError("rollback stack is empty; pass --to <version>")
            target = self._state["rollback_stack"][-1]
            self._state["rollback_stack"].pop()
        else:
            if to not in self._state["models"]:
                raise RegistryError(f"unknown version {to!r}")
            if to == current:
                raise RegistryError(f"{to} is already active")
            if to in self._state["rollback_stack"]:
                self._state["rollback_stack"].remove(to)
            target = to

        self._state["models"][current]["status"] = "retired"
        self._state["models"][target]["status"] = "active"
        self._state["active"] = target
        self._state["previous"] = current
        self.save()

        logging_setup.events_log(self.cfg).append(
            {"event": "rollback", "from": current, "to": target}
        )
        return target


def status_lines(cfg: Config) -> list[str]:
    """Human-readable registry status for the `status` command."""
    registry = Registry(cfg)
    state = registry.state
    lines = [
        f"registry: {registry.path}",
        f"active: {state['active'] or 'none'}",
        f"rollback_stack: {state['rollback_stack']}",
        f"previous: {state['previous'] or 'none'}",
    ]
    if state["models"]:
        lines.append("models:")
        for version in registry.versions():
            e = state["models"][version]
            mae = e.get("mae_ref")
            mae_txt = f"{mae:.2f}" if isinstance(mae, (int, float)) else "n/a"
            lines.append(
                f"  {version}  {e['status']:<8} mae_ref={mae_txt}  "
                f"trained_until={e.get('trained_until', 'n/a')}  sha256={str(e['sha256'])[:12]}"
            )
    else:
        lines.append("models: none yet")

    events = logging_setup.events_log(cfg).read_all()
    counts: dict[str, int] = {}
    for rec in events:
        counts[rec.get("event", "?")] = counts.get(rec.get("event", "?"), 0) + 1
    lines.append(
        "events: promotions={promotion} rejections={rejection} rollbacks={rollback}".format(
            promotion=counts.get("promotion", 0),
            rejection=counts.get("rejection", 0),
            rollback=counts.get("rollback", 0),
        )
    )
    lines.append(f"drift alerts logged: {len(logging_setup.alerts_log(cfg))}")
    return lines
