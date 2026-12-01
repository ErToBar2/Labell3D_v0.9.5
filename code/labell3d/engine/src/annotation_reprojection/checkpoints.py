from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .hashing import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)

# Module parameters. Explicit configuration overrides take precedence.
CHECKPOINTS_DEFAULT_DURABLE = True



class CheckpointError(RuntimeError):
    pass


@dataclass(frozen=True)
class CheckpointIdentity:
    checkpoint_id: str
    payload_sha256: str
    path: Path


class CheckpointStore:
    def __init__(self, root: Path, *, run_identity: str, durable: bool = CHECKPOINTS_DEFAULT_DURABLE):
        self.root = root
        self.run_identity = run_identity
        self.durable = bool(durable)
        self.root.mkdir(parents=True, exist_ok=True)

    def write_unit(self, stage: str, unit_id: str, payload: dict[str, Any]) -> CheckpointIdentity:
        unit_root = self.root / stage
        path = unit_root / f"{unit_id}.json"
        document = {
            "schema_version": "approach3_atomic_checkpoint_v1",
            "run_identity": self.run_identity,
            "stage": stage,
            "unit_id": unit_id,
            "payload": payload,
        }
        serialized = canonical_json_bytes(document)
        expected_hash = sha256_bytes(serialized)
        if path.exists():
            if sha256_file(path) != expected_hash:
                raise CheckpointError(f"completed checkpoint differs and will not be overwritten: {path}")
        else:
            atomic_write_bytes(path, serialized, durable=self.durable)
        return CheckpointIdentity(unit_id, expected_hash, path)

    def read_unit(self, stage: str, unit_id: str) -> dict[str, Any] | None:
        path = self.root / stage / f"{unit_id}.json"
        if not path.exists():
            return None
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("run_identity") != self.run_identity:
            raise CheckpointError(f"checkpoint identity mismatch: {path}")
        return document["payload"]

    def freeze_stage(self, stage: str) -> Path:
        unit_root = self.root / stage
        units = sorted(unit_root.glob("*.json"), key=lambda path: path.name)
        manifest = {
            "schema_version": "approach3_checkpoint_stage_manifest_v1",
            "run_identity": self.run_identity,
            "stage": stage,
            "saved_utc": datetime.now(timezone.utc).isoformat(),
            "units": [{"name": path.name, "sha256": sha256_file(path)} for path in units],
        }
        path = self.root / f"{stage}.manifest.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            comparison = dict(manifest); comparison.pop("saved_utc")
            existing_comparison = dict(existing); existing_comparison.pop("saved_utc", None)
            if existing_comparison != comparison:
                raise CheckpointError(f"frozen stage changed: {stage}")
            return path
        atomic_write_json(path, manifest)
        return path
