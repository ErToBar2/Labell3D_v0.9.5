from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .checkpoint_db import SqliteCheckpointStore
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file


class LegacyCheckpointError(RuntimeError):
    pass


@dataclass(frozen=True)
class LegacyStage:
    stage: str
    manifest_path: Path
    run_identity: str
    units: tuple[tuple[str, Path, str], ...]


class LegacyApproach3CheckpointAdapter:
    """Read-only validator/importer for immutable Approach 3 JSON checkpoints."""

    def __init__(self, source_run_root: Path, *, hash_workers: int = 2) -> None:
        self.source_run_root = source_run_root.resolve(strict=True)
        self.checkpoint_root = self.source_run_root / "checkpoints"
        if not self.checkpoint_root.is_dir():
            raise LegacyCheckpointError(
                f"legacy checkpoint directory is missing: {self.checkpoint_root}"
            )
        self.hash_workers = max(1, min(4, int(hash_workers)))

    def stage_names(self) -> tuple[str, ...]:
        return tuple(
            path.name[: -len(".manifest.json")]
            for path in sorted(self.checkpoint_root.glob("*.manifest.json"))
        )

    def validate_stage(self, stage: str) -> LegacyStage:
        manifest_path = self.checkpoint_root / f"{stage}.manifest.json"
        if not manifest_path.is_file():
            raise LegacyCheckpointError(f"legacy stage manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not str(manifest.get("schema_version", "")).startswith("approach3_"):
            raise LegacyCheckpointError(f"unsupported legacy stage schema: {manifest_path}")
        unit_root = self.checkpoint_root / stage
        declared: list[tuple[str, Path, str]] = []
        for item in manifest.get("units", []):
            name = str(item["name"])
            path = unit_root / name
            if not path.is_file():
                raise LegacyCheckpointError(f"legacy checkpoint is missing: {path}")
            declared.append((Path(name).stem, path, str(item["sha256"])))
        with ThreadPoolExecutor(max_workers=self.hash_workers) as pool:
            actual = list(pool.map(lambda value: sha256_file(value[1]), declared))
        for (unit_id, path, expected), digest in zip(declared, actual, strict=True):
            if digest != expected:
                raise LegacyCheckpointError(f"legacy checkpoint hash mismatch: {path}")
        return LegacyStage(
            stage=stage,
            manifest_path=manifest_path,
            run_identity=str(manifest["run_identity"]),
            units=tuple(declared),
        )

    def adopt(
        self,
        target_run_root: Path,
        *,
        stages: Iterable[str] | None = None,
    ) -> Path:
        selected = tuple(stages or self.stage_names())
        if not selected:
            raise LegacyCheckpointError("no legacy checkpoint stages were selected")
        validated = [self.validate_stage(stage) for stage in selected]
        source_identity = canonical_json_sha256(
            {
                "schema_version": "annotation_reprojection_legacy_adoption_identity_v1",
                "source_run_root": str(self.source_run_root),
                "stages": [
                    {
                        "stage": item.stage,
                        "manifest_sha256": sha256_file(item.manifest_path),
                    }
                    for item in validated
                ],
            }
        )
        target_run_root = target_run_root.resolve(strict=False)
        with SqliteCheckpointStore(target_run_root, run_identity=source_identity) as store:
            adopted_counts: dict[str, int] = {}
            for item in validated:
                for unit_id, path, digest in item.units:
                    document = json.loads(path.read_text(encoding="utf-8"))
                    if document.get("run_identity") != item.run_identity:
                        raise LegacyCheckpointError(f"legacy unit identity mismatch: {path}")
                    store.write_unit(
                        item.stage,
                        unit_id,
                        document["payload"],
                        source_sha256=digest,
                    )
                store.freeze_stage(item.stage)
                adopted_counts[item.stage] = len(item.units)
            database_path = store.path
        adoption = {
            "schema_version": "annotation_reprojection_approach3_adoption_v1",
            "run_identity": source_identity,
            "source_run_root": str(self.source_run_root),
            "source_is_read_only": True,
            "database": database_path.name,
            "stages": adopted_counts,
            "source_manifests": {
                item.stage: {
                    "path": str(item.manifest_path),
                    "sha256": sha256_file(item.manifest_path),
                }
                for item in validated
            },
        }
        output = target_run_root / "approach3_adoption.json"
        atomic_write_json(output, adoption)
        return output


Approach3CheckpointAdapter = LegacyApproach3CheckpointAdapter
