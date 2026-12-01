from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import uuid
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "approach3_reviewer_session_v1"


class ReviewStoreError(RuntimeError):
    pass


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(_canonical(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _base_identity(run_root: Path, mesh_sha256: str) -> str:
    manifest = run_root / "run_manifest.json"
    digest = hashlib.sha256()
    digest.update(mesh_sha256.encode("ascii"))
    digest.update(str(run_root.name).encode("utf-8"))
    if manifest.is_file():
        digest.update(manifest.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ReviewEvent:
    sequence: int
    event_id: str
    event_type: str
    created_utc: str
    payload: dict[str, Any]


class ReviewStore:
    """Append-only reviewer state over an immutable projection run.

    The event files are authoritative. ``review_manifest.json`` is an atomic,
    materialized index intended for fast startup and external inspection.
    """

    def __init__(self, root: Path, document: dict[str, Any]) -> None:
        self.root = root
        self.document = document
        self._mutex = threading.RLock()
        self._ensure_optional_state()

    def _ensure_optional_state(self) -> None:
        """Add fields introduced after the original session schema in memory.

        The reviewer session format is intentionally additive so an existing
        append-only review can be opened without rewriting its history.
        """
        self.document.setdefault("damage_statuses", {})
        self.document.setdefault("damage_status_metadata", {})
        self.document.setdefault("review_aliases", {})
        self.document.setdefault("merges", {})
        self.document.setdefault("superseded_damages", {})
        self.document.setdefault("saves", {})
        self.document.setdefault("save_sequence", 0)
        self.document.setdefault("projection_overrides", {})
        self.document.setdefault("reprojection_policy", {})
        self.document.setdefault("observation_restrictions", {})

    @classmethod
    def open_or_create(
        cls, root: Path, *, run_root: Path, mesh_sha256: str
    ) -> "ReviewStore":
        root = root.resolve()
        manifest = root / "review_manifest.json"
        identity = _base_identity(run_root, mesh_sha256)
        if manifest.is_file():
            try:
                document = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ReviewStoreError(f"cannot read review session: {exc}") from exc
            if document.get("schema_version") != SCHEMA_VERSION:
                raise ReviewStoreError("unsupported review-session schema")
            if document.get("base_identity") != identity:
                raise ReviewStoreError(
                    "review session belongs to a different run or mesh"
                )
            return cls(root, document)
        root.mkdir(parents=True, exist_ok=True)
        for name in ("events", "added_sources", "checkpoints", "logs", "versions"):
            (root / name).mkdir(exist_ok=True)
        document = {
            "schema_version": SCHEMA_VERSION,
            "session_id": uuid.uuid4().hex,
            "base_identity": identity,
            "base_run_name": run_root.name,
            "mesh_sha256": mesh_sha256,
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "revision": 0,
            "added_damages": {},
            "suppressed_observations": {},
            "rejected": {"damages": {}, "observations": {}},
            "jobs": {},
            "damage_statuses": {},
            "damage_status_metadata": {},
            "review_aliases": {},
            "merges": {},
            "superseded_damages": {},
            "saves": {},
            "save_sequence": 0,
            "projection_overrides": {},
            "reprojection_policy": {},
            "observation_restrictions": {},
        }
        _atomic_json(manifest, document)
        return cls(root, document)

    @property
    def revision(self) -> int:
        return int(self.document.get("revision", 0))

    def flush_manifest(self) -> None:
        """Atomically materialize current state without creating a review event."""
        with self._mutex:
            _atomic_json(self.root / "review_manifest.json", self.document)

    def _append(self, event_type: str, payload: dict[str, Any]) -> ReviewEvent:
        with self._mutex:
            sequence = self.revision + 1
            event = ReviewEvent(
                sequence=sequence,
                event_id=uuid.uuid4().hex,
                event_type=event_type,
                created_utc=_utc_now(),
                payload=payload,
            )
            event_document = {
                "schema_version": "approach3_reviewer_event_v1",
                "sequence": event.sequence,
                "event_id": event.event_id,
                "event_type": event.event_type,
                "created_utc": event.created_utc,
                "payload": event.payload,
            }
            event_path = self.root / "events" / f"{sequence:08d}_{event.event_id}.json"
            _atomic_json(event_path, event_document)
            self._apply(event)
            self.document["revision"] = sequence
            self.document["updated_utc"] = event.created_utc
            _atomic_json(self.root / "review_manifest.json", self.document)
            return event

    def _apply(self, event: ReviewEvent) -> None:
        payload = event.payload
        if event.event_type == "damage_created":
            self.document["added_damages"][payload["region_id"]] = dict(payload)
        elif event.event_type == "damage_projection_updated":
            record = self.document["added_damages"].get(payload["region_id"])
            if record is None:
                record = self.document["projection_overrides"].setdefault(
                    payload["region_id"], {"region_id": payload["region_id"]}
                )
            record.update(payload)
        elif event.event_type == "observation_suppressed":
            key = f"{payload['region_id']}::{payload['camera_id']}"
            self.document["suppressed_observations"][key] = dict(payload)
            self.document["rejected"]["observations"][key] = dict(payload)
        elif event.event_type == "observation_restored":
            key = f"{payload['region_id']}::{payload['camera_id']}"
            self.document["suppressed_observations"].pop(key, None)
            self.document["rejected"]["observations"].pop(key, None)
        elif event.event_type == "damage_rejected":
            region_id = payload["region_id"]
            self.document["rejected"]["damages"][region_id] = dict(payload)
        elif event.event_type == "damage_restored":
            region_id = payload["region_id"]
            self.document["rejected"]["damages"].pop(region_id, None)
            previous = payload.get("previous_status_override")
            if previous in {"accepted", "needs_review", "low_quality_source", "unreviewed"}:
                self.document["damage_statuses"][region_id] = previous
            elif self.document["damage_statuses"].get(region_id) == "rejected":
                self.document["damage_statuses"].pop(region_id, None)
        elif event.event_type == "damage_status_set":
            self.document["damage_statuses"][payload["region_id"]] = payload["status"]
            self.document["damage_status_metadata"][payload["region_id"]] = dict(payload)
        elif event.event_type == "damage_status_override_cleared":
            self.document["damage_statuses"].pop(payload["region_id"], None)
            self.document["damage_status_metadata"].pop(payload["region_id"], None)
        elif event.event_type == "damages_merged":
            canonical_id = payload["canonical_id"]
            for region_id in payload["member_ids"]:
                self.document["review_aliases"][region_id] = canonical_id
            self.document["review_aliases"][canonical_id] = canonical_id
            self.document["merges"][payload["merge_id"]] = dict(payload)
            for region_id in payload.get("supersede_member_ids", []):
                self.document["superseded_damages"][region_id] = {
                    "region_id": region_id,
                    "superseded_by_region_id": canonical_id,
                    "merge_id": payload["merge_id"],
                    "reason": "reviewer_confirmed_duplicate_or_subordinate_surface",
                    "reason_text": (
                        f"Superseded by reviewer-confirmed merged parent {canonical_id}; "
                        "the original observation and surface provenance remain recoverable."
                    ),
                    "relation": copy.deepcopy(payload.get("relation", {})),
                    "reversible": True,
                    "superseded_utc": payload.get("merged_utc"),
                }
            # A newly combined logical object requires its own review decision,
            # even when one of its children had already been accepted.
            self.document["damage_statuses"][canonical_id] = "unreviewed"
            self.document["damage_status_metadata"][canonical_id] = {
                "region_id": canonical_id,
                "status": "unreviewed",
                "reason": "damages_merged_requires_review",
                "reviewed_utc": payload.get("merged_utc"),
            }
        elif event.event_type == "review_state_patch_applied":
            self._apply_state_patch_reference(payload["patch"])
        elif event.event_type == "reprojection_policy_set":
            self.document["reprojection_policy"] = copy.deepcopy(payload["policy"])
        elif event.event_type == "observation_restriction_decided":
            self.document["observation_restrictions"][payload["proposal_id"]] = copy.deepcopy(
                payload
            )
        elif event.event_type == "review_saved":
            key = f"{int(payload['save_sequence']):04d}"
            self.document["saves"][key] = dict(payload)
            self.document["save_sequence"] = int(payload["save_sequence"])
        elif event.event_type in {"job_started", "job_updated", "job_finished"}:
            self.document["jobs"][payload["job_id"]] = dict(payload)
        else:
            raise ReviewStoreError(f"unknown reviewer event: {event.event_type}")

    _PATCH_ROOTS = frozenset({
        "added_damages", "projection_overrides", "suppressed_observations",
        "rejected", "damage_statuses", "damage_status_metadata",
        "review_aliases", "merges", "superseded_damages", "reprojection_policy",
        "observation_restrictions",
    })

    @staticmethod
    def _path_key(path: Iterable[str]) -> tuple[str, ...]:
        values = tuple(str(value) for value in path)
        if not values or values[0] not in ReviewStore._PATCH_ROOTS:
            raise ReviewStoreError("review patch references a non-review state root")
        if any(not value or value in {".", ".."} for value in values):
            raise ReviewStoreError("review patch contains an invalid path")
        return values

    def _value_at(self, path: tuple[str, ...]) -> tuple[bool, Any]:
        value: Any = self.document
        for key in path:
            if not isinstance(value, dict) or key not in value:
                return False, None
            value = value[key]
        return True, value

    def snapshot_paths(self, paths: Iterable[Iterable[str]]) -> dict[str, Any]:
        """Write a content-addressed immutable patch and return its small reference."""
        entries = []
        for raw_path in paths:
            path = self._path_key(raw_path)
            present, value = self._value_at(path)
            entries.append({
                "path": list(path), "present": present,
                "value": copy.deepcopy(value) if present else None,
            })
        return self.snapshot_entries(entries)

    def snapshot_entries(self, entries: Iterable[dict[str, Any]]) -> dict[str, Any]:
        normalized = []
        for entry in entries:
            path = self._path_key(entry.get("path", ()))
            present = bool(entry.get("present"))
            normalized.append({
                "path": list(path), "present": present,
                "value": copy.deepcopy(entry.get("value")) if present else None,
            })
        document = {
            "schema_version": "approach3_review_state_patch_v1",
            "entries": normalized,
        }
        encoded = _canonical(document)
        digest = hashlib.sha256(encoded).hexdigest()
        relative = Path("checkpoints") / "history" / f"{digest}.json"
        destination = self.root / relative
        if not destination.is_file():
            _atomic_json(destination, document)
        return {"path": relative.as_posix(), "sha256": digest}

    def _read_state_patch(self, reference: dict[str, Any]) -> dict[str, Any]:
        relative = Path(str(reference.get("path", "")))
        if relative.is_absolute() or ".." in relative.parts:
            raise ReviewStoreError("review patch reference escapes the session")
        path = (self.root / relative).resolve()
        if self.root.resolve() not in path.parents:
            raise ReviewStoreError("review patch reference escapes the session")
        try:
            encoded = path.read_bytes()
            document = json.loads(encoded)
        except (OSError, json.JSONDecodeError) as exc:
            raise ReviewStoreError(f"cannot read review state patch: {exc}") from exc
        if hashlib.sha256(encoded).hexdigest() != str(reference.get("sha256", "")):
            raise ReviewStoreError("review state patch hash mismatch")
        if document.get("schema_version") != "approach3_review_state_patch_v1":
            raise ReviewStoreError("unsupported review state patch")
        return document

    def _apply_state_patch_reference(self, reference: dict[str, Any]) -> None:
        document = self._read_state_patch(reference)
        for entry in document.get("entries", []):
            path = self._path_key(entry.get("path", ()))
            parent: Any = self.document
            for key in path[:-1]:
                child = parent.get(key)
                if not isinstance(child, dict):
                    child = {}
                    parent[key] = child
                parent = child
            if bool(entry.get("present")):
                parent[path[-1]] = copy.deepcopy(entry.get("value"))
            else:
                parent.pop(path[-1], None)

    def apply_state_patch(
        self, reference: dict[str, Any], *, action_id: str, direction: str,
    ) -> None:
        if direction not in {"undo", "redo"}:
            raise ReviewStoreError("review patch direction must be undo or redo")
        # Validate before committing an event so a corrupt patch cannot advance
        # the append-only review sequence.
        self._read_state_patch(reference)
        self._append("review_state_patch_applied", {
            "action_id": str(action_id), "direction": direction,
            "patch": dict(reference), "applied_utc": _utc_now(),
        })

    def set_reprojection_policy(self, policy: dict[str, Any]) -> None:
        self._append("reprojection_policy_set", {
            "policy": copy.deepcopy(policy), "set_utc": _utc_now(),
        })

    def decide_observation_restriction(
        self,
        proposal: dict[str, Any],
        *,
        decision: str,
        logical_region_id: str,
        note: str = "",
    ) -> None:
        if decision not in {"apply", "keep_physical"}:
            raise ReviewStoreError("restriction decision must be apply or keep_physical")
        if proposal.get("schema_version") != "approach3_spatial_restriction_proposal_v1":
            raise ReviewStoreError("unsupported spatial-restriction proposal")
        proposal_id = str(proposal.get("proposal_id", ""))
        if not proposal_id.startswith("a3sq_"):
            raise ReviewStoreError("invalid spatial-restriction proposal ID")
        physical = proposal.get("physical_mask_rle")
        proposed = proposal.get("proposed_mask_rle")
        if not isinstance(physical, dict) or not isinstance(proposed, dict):
            raise ReviewStoreError("restriction proposal has no exact masks")
        if hashlib.sha256(_canonical(physical)).hexdigest() != proposal.get(
            "physical_mask_sha256"
        ):
            raise ReviewStoreError("restriction physical-mask hash mismatch")
        if hashlib.sha256(_canonical(proposed)).hexdigest() != proposal.get(
            "proposed_mask_sha256"
        ):
            raise ReviewStoreError("restriction proposed-mask hash mismatch")
        try:
            import numpy as np
            from .spatial_restrictions import SpatialRestrictionError, decode_mask_roi

            physical_mask, px, py, psize = decode_mask_roi(physical)
            proposed_mask, ax, ay, asize = decode_mask_roi(proposed)
            removed_mask, rx, ry, rsize = decode_mask_roi(
                proposal.get("removed_area_rle", {})
            )
        except (SpatialRestrictionError, ValueError, TypeError, KeyError) as exc:
            raise ReviewStoreError(f"restriction mask cannot be verified: {exc}") from exc
        if (
            (px, py, psize, physical_mask.shape)
            != (ax, ay, asize, proposed_mask.shape)
            or (px, py, psize, physical_mask.shape)
            != (rx, ry, rsize, removed_mask.shape)
        ):
            raise ReviewStoreError("restriction masks do not share one exact image ROI")
        if (
            not proposed_mask.any()
            or np.any(proposed_mask & ~physical_mask)
            or np.array_equal(proposed_mask, physical_mask)
            or not np.array_equal(removed_mask, physical_mask & ~proposed_mask)
        ):
            raise ReviewStoreError("restriction is not an exact strict subset of physical evidence")
        components = proposal.get("proposed_components", [])
        if decision == "apply" and not components:
            raise ReviewStoreError("restriction proposal has no applicable components")
        self._append("observation_restriction_decided", {
            "proposal_id": proposal_id,
            "logical_region_id": str(logical_region_id),
            "region_id": str(proposal["region_id"]),
            "camera_id": str(proposal["camera_id"]),
            "component_id": proposal.get("component_id"),
            "observation_kind": str(proposal["observation_kind"]),
            "decision": decision,
            "reason": "reviewer_spatial_restriction_decision",
            "note": str(note),
            "proposal_sha256": hashlib.sha256(_canonical(proposal)).hexdigest(),
            "physical_mask_sha256": str(proposal["physical_mask_sha256"]),
            "proposed_mask_sha256": str(proposal["proposed_mask_sha256"]),
            "physical_mask_rle": copy.deepcopy(physical),
            "annotation_mask_rle": copy.deepcopy(proposed),
            "removed_area_rle": copy.deepcopy(proposal.get("removed_area_rle")),
            "normalized_components": copy.deepcopy(components),
            "physical_components": copy.deepcopy(
                proposal.get("physical_components", [])
            ),
            "source_projection_compatible": bool(
                proposal.get("source_projection_compatible", False)
            ),
            "proposal_outcome": str(proposal.get("outcome", "unknown")),
            "proposal_reason_codes": list(proposal.get("reason_codes", ())),
            "removed_fraction": float(proposal.get("removed_fraction", 0.0)),
            "decided_utc": _utc_now(),
        })

    def restriction_decision(self, proposal_id: str) -> dict[str, Any] | None:
        value = self.document.get("observation_restrictions", {}).get(proposal_id)
        return copy.deepcopy(value) if isinstance(value, dict) else None

    def restriction_decisions(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            copy.deepcopy(value)
            for _key, value in sorted(
                self.document.get("observation_restrictions", {}).items()
            )
        )

    def create_damage(
        self,
        *,
        camera_id: str,
        normalized_vertices: Iterable[Iterable[float]],
        image_sha256: str,
        class_id: int = 0,
    ) -> str:
        vertices = [[float(x), float(y)] for x, y in normalized_vertices]
        seed = _canonical({
            "session": self.document["session_id"],
            "revision": self.revision + 1,
            "camera_id": camera_id,
            "vertices": vertices,
        })
        region_id = f"a3u_{hashlib.sha256(seed).hexdigest()[:32]}"
        self._append("damage_created", {
            "region_id": region_id,
            "class_id": int(class_id),
            "source_camera_id": camera_id,
            "normalized_vertices": vertices,
            "image_sha256": image_sha256,
            "status": "draft_pending_source_projection",
            "coverage_state": "none",
            "created_utc": _utc_now(),
        })
        _atomic_json(
            self.root / "added_sources" / f"{region_id}.json",
            self.document["added_damages"][region_id],
        )
        return region_id

    def update_projection(self, region_id: str, **values: Any) -> None:
        self._append("damage_projection_updated", {"region_id": region_id, **values})

    def suppress_observation(
        self, region_id: str, camera_id: str, *, reason: str, note: str = ""
    ) -> None:
        self._append("observation_suppressed", {
            "region_id": region_id,
            "camera_id": camera_id,
            "reason": reason,
            "note": note,
            "rejected_utc": _utc_now(),
        })

    def restore_observation(self, region_id: str, camera_id: str) -> None:
        self._append("observation_restored", {
            "region_id": region_id,
            "camera_id": camera_id,
            "restored_utc": _utc_now(),
        })

    def reject_damage(self, region_id: str, *, reason: str, note: str = "") -> None:
        self._append("damage_rejected", {
            "region_id": region_id,
            "reason": reason,
            "note": note,
            "rejected_utc": _utc_now(),
            "added_damage_snapshot": self.document["added_damages"].get(region_id),
            "previous_status_override": self.status_override(region_id),
        })

    def restore_damage(self, region_id: str) -> None:
        record = self.document["rejected"]["damages"].get(region_id, {})
        self._append("damage_restored", {
            "region_id": region_id,
            "previous_status_override": record.get("previous_status_override"),
            "restored_utc": _utc_now(),
        })

    def set_damage_status(
        self, region_id: str, status: str, *, reason: str = "reviewer_assignment",
        note: str = "",
    ) -> None:
        if status not in {"accepted", "needs_review", "low_quality_source", "unreviewed"}:
            raise ReviewStoreError(f"unsupported active review status: {status}")
        self._append("damage_status_set", {
            "region_id": region_id, "status": status, "reason": reason,
            "note": note, "reviewed_utc": _utc_now(),
        })

    def clear_damage_status(self, region_id: str) -> None:
        self._append("damage_status_override_cleared", {
            "region_id": region_id, "cleared_utc": _utc_now(),
        })

    def merge_damages(
        self,
        *,
        canonical_id: str,
        member_ids: Iterable[str],
        relation: dict[str, Any],
        supersede_member_ids: Iterable[str] = (),
    ) -> None:
        members = sorted(set(map(str, member_ids)))
        if len(members) < 2 or canonical_id not in members:
            raise ReviewStoreError("a merge needs at least two members and its canonical ID")
        superseded = sorted(set(map(str, supersede_member_ids)))
        if canonical_id in superseded or not set(superseded).issubset(members):
            raise ReviewStoreError(
                "superseded merge members must be non-canonical members of the merge"
            )
        merge_id = hashlib.sha256(_canonical({
            "canonical_id": canonical_id, "member_ids": members,
            "revision": self.revision + 1,
        })).hexdigest()[:24]
        self._append("damages_merged", {
            "merge_id": merge_id,
            "canonical_id": canonical_id,
            "member_ids": members,
            "supersede_member_ids": superseded,
            "relation": dict(relation),
            "merged_utc": _utc_now(),
        })

    def superseded_damages(self) -> dict[str, dict[str, Any]]:
        return {
            str(key): copy.deepcopy(value)
            for key, value in self.document.get("superseded_damages", {}).items()
        }

    def review_status(self, region_id: str) -> str:
        if region_id in self.rejected_damage_ids():
            return "rejected"
        return str(self.document["damage_statuses"].get(region_id, "unreviewed"))

    def status_override(self, region_id: str) -> str | None:
        value = self.document["damage_statuses"].get(region_id)
        return (
            str(value) if value in {
                "accepted", "needs_review", "low_quality_source", "unreviewed"
            } else None
        )

    def status_override_details(self, region_id: str) -> dict[str, Any] | None:
        if self.status_override(region_id) is None:
            return None
        value = self.document.get("damage_status_metadata", {}).get(region_id)
        if isinstance(value, dict):
            return dict(value)
        # Existing sessions remain readable without rewriting their history.
        return {
            "region_id": region_id,
            "status": self.status_override(region_id),
            "reason": "legacy_reviewer_assignment",
            "reviewed_utc": None,
        }

    def review_aliases(self) -> dict[str, str]:
        return {
            str(key): str(value)
            for key, value in self.document.get("review_aliases", {}).items()
        }

    def save_version(self, checkpoint: dict[str, Any]) -> Path:
        """Create an immutable, versioned checkpoint of the current review state."""
        with self._mutex:
            save_sequence = int(self.document.get("save_sequence", 0)) + 1
            filename = f"review_v{save_sequence:04d}.json"
            event = self._append("review_saved", {
                "save_sequence": save_sequence,
                "filename": filename,
                "saved_utc": _utc_now(),
                "summary": dict(checkpoint.get("summary", {})),
            })
            payload = {
                "schema_version": "approach3_review_checkpoint_v1",
                "session_id": self.document["session_id"],
                "base_identity": self.document["base_identity"],
                "base_run_name": self.document["base_run_name"],
                "mesh_sha256": self.document["mesh_sha256"],
                "revision": event.sequence,
                "save_sequence": save_sequence,
                "saved_utc": event.created_utc,
                "review_state": {
                    "added_damages": self.document["added_damages"],
                    "suppressed_observations": self.document["suppressed_observations"],
                    "rejected": self.document["rejected"],
                    "damage_statuses": self.document["damage_statuses"],
                    "damage_status_metadata": self.document["damage_status_metadata"],
                    "review_aliases": self.document["review_aliases"],
                    "merges": self.document["merges"],
                    "superseded_damages": self.document["superseded_damages"],
                    "jobs": self.document["jobs"],
                    "projection_overrides": self.document["projection_overrides"],
                    "reprojection_policy": self.document["reprojection_policy"],
                    "observation_restrictions": self.document["observation_restrictions"],
                },
                **checkpoint,
            }
            version_path = self.root / "versions" / filename
            _atomic_json(version_path, payload)
            digest = hashlib.sha256(version_path.read_bytes()).hexdigest()
            _atomic_json(self.root / "saved_review_latest.json", {
                "schema_version": "approach3_review_checkpoint_pointer_v1",
                "filename": f"versions/{filename}",
                "sha256": digest,
                "revision": event.sequence,
                "save_sequence": save_sequence,
            })
            return version_path

    def start_job(self, *, scope: str, region_ids: Iterable[str]) -> str:
        job_id = uuid.uuid4().hex
        self._append("job_started", {
            "job_id": job_id, "scope": scope, "region_ids": list(region_ids),
            "status": "running", "started_utc": _utc_now(),
        })
        return job_id

    def update_job(self, job_id: str, **values: Any) -> None:
        previous = dict(self.document["jobs"].get(job_id, {}))
        self._append("job_updated", {**previous, **values, "job_id": job_id})

    def finish_job(self, job_id: str, *, status: str) -> None:
        previous = dict(self.document["jobs"].get(job_id, {}))
        self._append("job_finished", {
            **previous, "job_id": job_id, "status": status, "finished_utc": _utc_now(),
        })

    def rejected_damage_ids(self) -> frozenset[str]:
        return frozenset(self.document["rejected"]["damages"])

    def observation_suppressed(self, region_id: str, camera_id: str) -> bool:
        return f"{region_id}::{camera_id}" in self.document["suppressed_observations"]

    def added_records(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            dict(value) for _, value in sorted(self.document["added_damages"].items())
        )

    def projection_record(self, region_id: str) -> dict[str, Any] | None:
        value = self.document["added_damages"].get(region_id)
        if value is None:
            value = self.document["projection_overrides"].get(region_id)
        return copy.deepcopy(value) if isinstance(value, dict) else None

    def projection_records(self) -> tuple[dict[str, Any], ...]:
        combined = {
            **self.document.get("projection_overrides", {}),
            **self.document.get("added_damages", {}),
        }
        return tuple(copy.deepcopy(value) for _, value in sorted(combined.items()))

    def export_reviewed_manifest(
        self, destination: Path, *, context: dict[str, Any] | None = None
    ) -> Path:
        payload = {
            "schema_version": "approach3_reviewed_overlay_v1",
            "base_identity": self.document["base_identity"],
            "session_id": self.document["session_id"],
            "revision": self.revision,
            "added_damages": self.document["added_damages"],
            "suppressed_observations": self.document["suppressed_observations"],
            "rejected": self.document["rejected"],
            "damage_statuses": self.document["damage_statuses"],
            "damage_status_metadata": self.document["damage_status_metadata"],
            "review_aliases": self.document["review_aliases"],
            "merges": self.document["merges"],
            "superseded_damages": self.document["superseded_damages"],
            "projection_overrides": self.document["projection_overrides"],
            "reprojection_policy": self.document["reprojection_policy"],
            "observation_restrictions": self.document["observation_restrictions"],
            "saves": self.document["saves"],
        }
        if context:
            payload.update(context)
        _atomic_json(destination, payload)
        return destination
