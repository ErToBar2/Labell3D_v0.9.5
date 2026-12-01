from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .hashing import canonical_json_bytes, canonical_json_sha256, sha256_bytes


class CheckpointDatabaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class DatabaseCheckpointIdentity:
    unit_id: str
    payload_sha256: str
    database_path: Path


class SqliteCheckpointStore:
    """Durable, deterministic checkpoint store with one ordered writer."""

    SCHEMA_VERSION = "annotation_reprojection_checkpoint_store_v1"

    def __init__(self, run_root: Path, *, run_identity: str) -> None:
        self.run_root = run_root.resolve(strict=False)
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.path = self.run_root / "annotation_reprojection.checkpoints.sqlite3"
        self.run_identity = str(run_identity)
        self._lock = threading.RLock()
        self.connection = sqlite3.connect(self.path, timeout=60.0, check_same_thread=False)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA busy_timeout=60000")
        self._initialize()

    def _initialize(self) -> None:
        with self.connection:
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS units (
                    stage TEXT NOT NULL,
                    unit_id TEXT NOT NULL,
                    document_json BLOB NOT NULL,
                    document_sha256 TEXT NOT NULL,
                    source_sha256 TEXT,
                    committed_utc TEXT NOT NULL,
                    PRIMARY KEY(stage, unit_id)
                );
                CREATE TABLE IF NOT EXISTS stage_manifests (
                    stage TEXT PRIMARY KEY,
                    document_json BLOB NOT NULL,
                    document_sha256 TEXT NOT NULL
                );
                """
            )
            existing = self.connection.execute(
                "SELECT value FROM metadata WHERE key='run_identity'"
            ).fetchone()
            if existing is not None and existing[0] != self.run_identity:
                raise CheckpointDatabaseError(
                    f"checkpoint database identity mismatch: {self.path}"
                )
            for key, value in (
                ("schema_version", self.SCHEMA_VERSION),
                ("run_identity", self.run_identity),
            ):
                self.connection.execute(
                    "INSERT OR IGNORE INTO metadata(key,value) VALUES (?,?)", (key, value)
                )

    def write_unit(
        self,
        stage: str,
        unit_id: str,
        payload: dict[str, Any],
        *,
        source_sha256: str | None = None,
    ) -> DatabaseCheckpointIdentity:
        document = {
            "schema_version": "annotation_reprojection_atomic_checkpoint_v1",
            "run_identity": self.run_identity,
            "stage": str(stage),
            "unit_id": str(unit_id),
            "payload": payload,
        }
        encoded = canonical_json_bytes(document)
        digest = sha256_bytes(encoded)
        with self._lock, self.connection:
            existing = self.connection.execute(
                "SELECT document_sha256 FROM units WHERE stage=? AND unit_id=?",
                (stage, unit_id),
            ).fetchone()
            if existing is not None:
                if existing[0] != digest:
                    raise CheckpointDatabaseError(
                        f"completed checkpoint differs and will not be overwritten: {stage}/{unit_id}"
                    )
            else:
                self.connection.execute(
                    """
                    INSERT INTO units(stage,unit_id,document_json,document_sha256,source_sha256,committed_utc)
                    VALUES (?,?,?,?,?,?)
                    """,
                    (
                        stage,
                        unit_id,
                        encoded,
                        digest,
                        source_sha256,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
        return DatabaseCheckpointIdentity(unit_id, digest, self.path)

    def read_unit(self, stage: str, unit_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT document_json,document_sha256 FROM units WHERE stage=? AND unit_id=?",
                (stage, unit_id),
            ).fetchone()
        if row is None:
            return None
        encoded = bytes(row[0])
        if sha256_bytes(encoded) != row[1]:
            raise CheckpointDatabaseError(f"checkpoint payload hash mismatch: {stage}/{unit_id}")
        document = json.loads(encoded)
        if document.get("run_identity") != self.run_identity:
            raise CheckpointDatabaseError(f"checkpoint identity mismatch: {stage}/{unit_id}")
        return document["payload"]

    def iter_units(self, stage: str) -> Iterator[tuple[str, dict[str, Any]]]:
        with self._lock:
            rows = self.connection.execute(
                "SELECT unit_id,document_json,document_sha256 FROM units WHERE stage=? ORDER BY unit_id",
                (stage,),
            ).fetchall()
        for unit_id, encoded, digest in rows:
            value = bytes(encoded)
            if sha256_bytes(value) != digest:
                raise CheckpointDatabaseError(f"checkpoint payload hash mismatch: {stage}/{unit_id}")
            yield str(unit_id), json.loads(value)["payload"]

    def stage_count(self, stage: str) -> int:
        with self._lock:
            return int(
                self.connection.execute(
                    "SELECT COUNT(*) FROM units WHERE stage=?", (stage,)
                ).fetchone()[0]
            )

    def freeze_stage(self, stage: str) -> dict[str, Any]:
        with self._lock:
            existing = self.connection.execute(
                "SELECT document_json FROM stage_manifests WHERE stage=?", (stage,)
            ).fetchone()
            if existing is not None:
                return json.loads(bytes(existing[0]))
            rows = self.connection.execute(
                "SELECT unit_id,document_sha256,source_sha256 FROM units WHERE stage=? ORDER BY unit_id",
                (stage,),
            ).fetchall()
            manifest = {
                "schema_version": "annotation_reprojection_checkpoint_stage_manifest_v1",
                "run_identity": self.run_identity,
                "stage": stage,
                "saved_utc": datetime.now(timezone.utc).isoformat(),
                "units": [
                    {
                        "unit_id": unit_id,
                        "sha256": digest,
                        **({"source_sha256": source} if source else {}),
                    }
                    for unit_id, digest, source in rows
                ],
            }
            encoded = canonical_json_bytes(manifest)
            digest = sha256_bytes(encoded)
            with self.connection:
                self.connection.execute(
                    "INSERT INTO stage_manifests(stage,document_json,document_sha256) VALUES (?,?,?)",
                    (stage, encoded, digest),
                )
            return manifest

    def manifest_sha256(self, stage: str) -> str | None:
        with self._lock:
            row = self.connection.execute(
                "SELECT document_sha256 FROM stage_manifests WHERE stage=?", (stage,)
            ).fetchone()
        return None if row is None else str(row[0])

    def close(self) -> None:
        with self._lock:
            self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.connection.close()

    def __enter__(self) -> "SqliteCheckpointStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
