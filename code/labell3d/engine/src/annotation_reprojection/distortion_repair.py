from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from .config import LoadedConfiguration, repository_root
from .fast_pipeline import CandidateReusePlan, FastApproach3Pipeline
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .implicit_union import exact_implicit_overlap_aliases
from .models import Camera
from .progress import ProgressReporter
from .robust_surface import filter_source_record
from .target_tiles import combined_world_bounds, plan_camera_tiles


class DistortionRepairError(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise DistortionRepairError(f"required repair input is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise DistortionRepairError(f"repair input is not an object: {path}")
    return value


def _stage_snapshot(run_root: Path, stage: str) -> dict[str, Any]:
    manifest_path = run_root / "checkpoints" / f"{stage}.manifest.json"
    manifest = _read_json(manifest_path)
    units: list[dict[str, Any]] = []
    for item in manifest.get("units", []):
        path = run_root / "checkpoints" / stage / str(item["name"])
        digest = sha256_file(path)
        if digest != item["sha256"]:
            raise DistortionRepairError(f"parent checkpoint differs from manifest: {path}")
        units.append({"name": item["name"], "sha256": digest})
    return {
        "stage": stage,
        "manifest_sha256": sha256_file(manifest_path),
        "unit_count": len(units),
        "units": units,
    }


def _parent_snapshot(parent_root: Path) -> dict[str, Any]:
    return {
        "schema_version": "approach3_distortion_repair_parent_snapshot_v1",
        "parent_run": parent_root.name,
        "input_manifest_sha256": sha256_file(parent_root / "input_manifest.json"),
        "exact_overlap_groups_sha256": sha256_file(
            parent_root / "exact_surface_overlap_groups.json"
        ),
        "stages": {
            stage: _stage_snapshot(parent_root, stage)
            for stage in ("implicit_surface_evidence", "candidate_store")
        },
    }


def _source_records(run_root: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    root = run_root / "checkpoints" / "implicit_surface_evidence"
    for path in sorted(root.glob("*.json")):
        payload = _read_json(path).get("payload", {})
        for record in payload.get("labels", []):
            region_id = str(record["label"]["region_id"])
            if region_id in result:
                raise DistortionRepairError(f"duplicate source region in {run_root}: {region_id}")
            result[region_id] = record
    return result


def _aliases(run_root: Path) -> dict[str, str]:
    document = _read_json(run_root / "exact_surface_overlap_groups.json")
    aliases = {str(key): str(value) for key, value in document.get("aliases", {}).items()}
    if not aliases:
        raise DistortionRepairError(f"exact-overlap aliases are empty: {run_root}")
    return aliases


def _field_hash(value: Any) -> str:
    return canonical_json_sha256(value)


def _comparison(record: dict[str, Any]) -> dict[str, str]:
    return {
        "accepted_faces": _field_hash(sorted(map(int, record.get("accepted_face_ids", [])))),
        "source_mask": _field_hash(record.get("accepted_mask_rle")),
        "world_bounds": _field_hash(record.get("world_bounds", [[], []])),
        "appearance_samples": _field_hash(record.get("surface_appearance_samples", [])),
        "status": str(record.get("status", "unknown")),
    }


def _affected_regions(
    parent_records: dict[str, dict[str, Any]],
    corrected_records: dict[str, dict[str, Any]],
    parent_aliases: dict[str, str],
    corrected_aliases: dict[str, str],
) -> tuple[set[str], dict[str, list[str]], dict[str, dict[str, str]]]:
    all_ids = sorted(set(parent_records) | set(corrected_records))
    changed: set[str] = set()
    reasons: dict[str, list[str]] = defaultdict(list)
    comparisons: dict[str, dict[str, str]] = {}
    for region_id in all_ids:
        old, new = parent_records.get(region_id), corrected_records.get(region_id)
        if old is None or new is None:
            changed.add(region_id)
            reasons[region_id].append("source_region_added_or_removed")
            continue
        old_values, new_values = _comparison(old), _comparison(new)
        comparisons[region_id] = {
            f"parent_{key}_sha256": value for key, value in old_values.items() if key != "status"
        } | {
            f"corrected_{key}_sha256": value for key, value in new_values.items() if key != "status"
        }
        for key in ("accepted_faces", "source_mask", "world_bounds", "appearance_samples", "status"):
            if old_values[key] != new_values[key]:
                changed.add(region_id)
                reasons[region_id].append(f"changed_{key}")
        if parent_aliases.get(region_id, region_id) != corrected_aliases.get(region_id, region_id):
            changed.add(region_id)
            reasons[region_id].append("changed_exact_overlap_alias")

    # A changed observation affects every member and canonical ID of its old
    # and corrected exact-overlap groups. Iterate to closure deterministically.
    expanded = set(changed)
    while True:
        previous = len(expanded)
        parent_targets = {parent_aliases.get(value, value) for value in expanded}
        corrected_targets = {corrected_aliases.get(value, value) for value in expanded}
        expanded.update(parent_targets | corrected_targets)
        expanded.update(
            raw for raw, target in parent_aliases.items() if target in parent_targets
        )
        expanded.update(
            raw for raw, target in corrected_aliases.items() if target in corrected_targets
        )
        if len(expanded) == previous:
            break
    for region_id in expanded - changed:
        reasons[region_id].append("exact_overlap_dependency_closure")
    return expanded, {key: sorted(value) for key, value in reasons.items()}, comparisons


def build_candidate_reuse_plan(
    *,
    configuration: LoadedConfiguration,
    cameras: tuple[Camera, ...],
    parent_root: Path,
    corrected_run_root: Path,
    corrected_records: list[dict[str, Any]],
    corrected_aliases: dict[str, str],
) -> tuple[CandidateReusePlan, dict[str, Any]]:
    parent_records = _source_records(parent_root)
    corrected_map = {
        str(record["label"]["region_id"]): record for record in corrected_records
    }
    parent_aliases = _aliases(parent_root)
    affected_raw, reasons, comparisons = _affected_regions(
        parent_records, corrected_map, parent_aliases, corrected_aliases
    )
    affected_candidate_ids = set(affected_raw)
    affected_candidate_ids.update(parent_aliases.get(value, value) for value in affected_raw)
    affected_candidate_ids.update(corrected_aliases.get(value, value) for value in affected_raw)

    accepted_corrected = [
        record for record in corrected_records
        if record.get("status") == "accepted" and record.get("accepted_face_ids")
    ]
    corrected_bounds = combined_world_bounds(accepted_corrected, corrected_aliases)
    affected_bounds = {
        region_id: bounds for region_id, bounds in corrected_bounds.items()
        if region_id in affected_candidate_ids
    }
    parent_candidate_root = parent_root / "checkpoints" / "candidate_store"
    rendering = configuration.pipeline["rendering"]
    fast = configuration.pipeline["fast_engine"]
    reusable: set[str] = set()
    rerender: set[str] = set()
    reasons_by_camera: dict[str, list[str]] = {}
    for camera in cameras:
        reason_codes: list[str] = []
        parent_path = parent_candidate_root / f"{camera.camera_id}.json"
        if not parent_path.is_file():
            reason_codes.append("missing_parent_candidate")
        else:
            payload = _read_json(parent_path).get("payload", {})
            if payload.get("schema_version") != "approach3_candidate_store_v2":
                reason_codes.append("incompatible_parent_candidate")
            if any(
                candidate.get("region_id") in affected_candidate_ids
                for candidate in payload.get("candidates", [])
            ):
                reason_codes.append("parent_contains_affected_region")
        plans = plan_camera_tiles(
            camera,
            affected_bounds,
            tile_size=max(int(value) for value in fast["target_tile_sizes"]),
            padding_px=int(fast["target_tile_padding_px"]),
            near_m=float(rendering["near_plane_m"]),
            far_m=float(rendering["far_plane_m"]),
            distortion_safety=float(fast["distortion_culling_safety"]),
        )
        if plans:
            reason_codes.append("corrected_affected_region_may_project")
        if reason_codes:
            rerender.add(camera.camera_id)
            reasons_by_camera[camera.camera_id] = sorted(set(reason_codes))
        else:
            reusable.add(camera.camera_id)
    if reusable & rerender or len(reusable | rerender) != len(cameras):
        raise DistortionRepairError("candidate reuse plan does not partition the camera registry")
    plan = CandidateReusePlan(
        parent_candidate_root=parent_candidate_root,
        reusable_camera_ids=frozenset(reusable),
        rerender_camera_ids=frozenset(rerender),
        affected_region_ids=frozenset(affected_candidate_ids),
    )
    document = {
        "schema_version": "approach3_distortion_repair_plan_v1",
        "parent_run": parent_root.name,
        "corrected_fast_run": corrected_run_root.name,
        "source_region_count": len(corrected_map),
        "changed_source_region_count": len(affected_raw),
        "affected_candidate_region_count": len(affected_candidate_ids),
        "affected_region_ids": sorted(affected_candidate_ids),
        "affected_region_reasons": reasons,
        "source_comparison_hashes": comparisons,
        "reused_camera_count": len(reusable),
        "rerendered_camera_count": len(rerender),
        "reused_camera_ids": sorted(reusable),
        "rerendered_camera_ids": sorted(rerender),
        "rerender_reason_codes": reasons_by_camera,
    }
    return plan, document


def _write_immutable(path: Path, value: dict[str, Any]) -> None:
    if path.is_file() and _read_json(path) != value:
        raise DistortionRepairError(f"repair checkpoint differs and will not be overwritten: {path}")
    if not path.is_file():
        atomic_write_json(path, value)


def _derive_render_evidence(
    *,
    configuration: LoadedConfiguration,
    cameras: tuple[Camera, ...],
    labels: tuple[Any, ...],
    mesh: Any,
    raw_records: list[dict[str, Any]],
    run_root: Path,
    run_identity: str,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Select trustworthy clusters before any repaired target is rendered."""

    settings_path = repository_root() / "configs" / "robustness.yaml"
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or not isinstance(settings.get("source_clusters"), dict):
        raise DistortionRepairError(f"invalid robust source-cluster configuration: {settings_path}")
    filtered = [
        filter_source_record(record, mesh, settings["source_clusters"]).record
        for record in raw_records
    ]
    label_map = {label.region_id: label for label in labels}
    camera_map = {camera.camera_id.casefold(): camera for camera in cameras}
    aliases = exact_implicit_overlap_aliases(
        filtered,
        label_map,
        camera_map,
        mesh,
        tolerance_px=float(
            configuration.pipeline["source_surface"]["maximum_roundtrip_error_px"]
        ),
        maximum_depth=int(
            configuration.pipeline["source_surface"][
                "maximum_distortion_subdivision_depth"
            ]
        ),
        edge_precision=int(
            configuration.pipeline["source_surface"][
                "shared_edge_parameter_precision"
            ]
        ),
    )
    groups = {
        canonical: sorted(raw for raw, target in aliases.items() if target == canonical)
        for canonical in sorted(set(aliases.values()))
    }
    alias_document = {
        "schema_version": "approach3_exact_implicit_overlap_groups_v2",
        "rule": "positive_triangle_local_intersection_area_only",
        "aliases": aliases,
        "groups": groups,
    }
    alias_path = run_root / "exact_surface_overlap_groups.json"
    source_manifest = run_root / "checkpoints" / "implicit_surface_evidence.manifest.json"
    alias_cache_path = run_root / "exact_surface_overlap_groups.cache.json"
    alias_cache = {
        "schema_version": "approach3_exact_overlap_cache_identity_v1",
        "run_identity": run_identity,
        "source_stage_manifest_sha256": sha256_file(source_manifest),
        "alias_document_sha256": canonical_json_sha256(alias_document),
    }
    audit = {
        "schema_version": "approach3_distortion_repair_render_evidence_v1",
        "source_cluster_config_sha256": canonical_json_sha256(settings["source_clusters"]),
        "region_count": len(filtered),
        "accepted_region_count": sum(
            bool(record.get("accepted_face_ids"))
            and record.get("filtered_status") == "accepted_selected_cluster"
            for record in filtered
        ),
        "ambiguous_region_count": sum(
            record.get("filtered_status") == "ambiguous_source_surface"
            for record in filtered
        ),
        "aliases_sha256": canonical_json_sha256(aliases),
        "regions": [
            {
                "region_id": record["label"]["region_id"],
                "filtered_status": record.get("filtered_status"),
                "filtered_reason_codes": record.get("filtered_reason_codes", []),
                "accepted_face_count": len(record.get("accepted_face_ids", [])),
                "accepted_faces_sha256": canonical_json_sha256(
                    sorted(map(int, record.get("accepted_face_ids", [])))
                ),
            }
            for record in sorted(filtered, key=lambda item: item["label"]["region_id"])
        ],
    }
    audit_path = run_root / "distortion_repair_render_evidence.json"
    if audit_path.is_file():
        _write_immutable(alias_path, alias_document)
        _write_immutable(alias_cache_path, alias_cache)
        _write_immutable(audit_path, audit)
    else:
        existing_candidates = next(
            (run_root / "checkpoints" / "candidate_store").glob("*.json"), None
        )
        if existing_candidates is not None:
            raise DistortionRepairError(
                "filtered repair aliases were not frozen before target rendering; "
                "use a fresh distortion-safe run name"
            )
        # project_sources creates raw exact-overlap aliases. This repair-owned
        # run replaces them exactly once, before any target unit exists, with
        # aliases derived from the selected source clusters.
        atomic_write_json(alias_path, alias_document)
        atomic_write_json(alias_cache_path, alias_cache)
        _write_immutable(audit_path, audit)
    return filtered, aliases


def _candidate_signature(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "capture_status": candidate.get("capture_status"),
        "components": [
            {
                "component_id": int(component.get("component_id", index)),
                "decision_status": component.get("decision", {}).get("status"),
                "reason_codes": sorted(
                    map(str, component.get("decision", {}).get("reason_codes", []))
                ),
                "mask_sha256": canonical_json_sha256(component.get("mask_rle")),
            }
            for index, component in enumerate(candidate.get("components", []))
        ],
    }


def _candidate_change_diagnostics(
    *, parent_root: Path, corrected_root: Path, plan: CandidateReusePlan
) -> dict[str, Any]:
    camera_changes: list[dict[str, Any]] = []
    removed_total = newly_total = changed_total = 0
    for camera_id in sorted(plan.rerender_camera_ids):
        old = _read_json(
            parent_root / "checkpoints" / "candidate_store" / f"{camera_id}.json"
        ).get("payload", {})
        new = _read_json(
            corrected_root / "checkpoints" / "candidate_store" / f"{camera_id}.json"
        ).get("payload", {})
        old_map = {str(item["region_id"]): item for item in old.get("candidates", [])}
        new_map = {str(item["region_id"]): item for item in new.get("candidates", [])}
        removed = sorted(set(old_map) - set(new_map))
        newly_discovered = sorted(set(new_map) - set(old_map))
        changed = sorted(
            region_id for region_id in set(old_map) & set(new_map)
            if _candidate_signature(old_map[region_id])
            != _candidate_signature(new_map[region_id])
        )
        removed_total += len(removed)
        newly_total += len(newly_discovered)
        changed_total += len(changed)
        if removed or newly_discovered or changed:
            camera_changes.append({
                "camera_id": camera_id,
                "removed_candidate_region_ids": removed,
                "newly_discovered_candidate_region_ids": newly_discovered,
                "changed_mask_or_decision_region_ids": changed,
            })
    for camera_id in sorted(plan.reusable_camera_ids):
        old = _read_json(
            parent_root / "checkpoints" / "candidate_store" / f"{camera_id}.json"
        ).get("payload", {})
        new = _read_json(
            corrected_root / "checkpoints" / "candidate_store" / f"{camera_id}.json"
        ).get("payload", {})
        if canonical_json_sha256(old) != canonical_json_sha256(new):
            raise DistortionRepairError(
                f"reused candidate payload changed unexpectedly: {camera_id}"
            )
    return {
        "schema_version": "approach3_distortion_repair_candidate_changes_v1",
        "parent_run": parent_root.name,
        "corrected_run": corrected_root.name,
        "reused_camera_count": len(plan.reusable_camera_ids),
        "rerendered_camera_count": len(plan.rerender_camera_ids),
        "removed_candidate_count": removed_total,
        "newly_discovered_candidate_count": newly_total,
        "changed_mask_or_decision_count": changed_total,
        "changed_camera_count": len(camera_changes),
        "camera_changes": camera_changes,
    }


class DistortionRepairPipeline:
    def __init__(
        self,
        configuration: LoadedConfiguration,
        *,
        parent_fast_run: str,
        fast_run_name: str,
    ) -> None:
        if parent_fast_run == fast_run_name:
            raise DistortionRepairError("repair requires a new fast run name")
        self.configuration = configuration
        self.parent_root = configuration.paths.run_root / parent_fast_run
        self.fast = FastApproach3Pipeline(configuration, run_name=fast_run_name)
        self.progress = ProgressReporter(self.fast.run_root / "pipeline_state.json")

    def run(self) -> Path:
        with self.fast.lock:
            try:
                parent_before = _parent_snapshot(self.parent_root)
                _write_immutable(
                    self.fast.run_root / "parent_integrity_snapshot.json", parent_before
                )
                cameras, labels, manifest = self.fast.prepare_inputs()
                parent_input = _read_json(self.parent_root / "input_manifest.json")
                if parent_input.get("input_identity") != manifest.get("input_identity"):
                    raise DistortionRepairError(
                        "raw input identity differs from the legacy parent; repair refused"
                    )
                mesh, meshlets = self.fast.build_mesh()
                run_identity = self.fast._run_identity(manifest, mesh)
                raw_records, _raw_aliases = self.fast.project_sources(
                    cameras, labels, mesh, meshlets, run_identity
                )
                records, aliases = _derive_render_evidence(
                    configuration=self.configuration,
                    cameras=cameras,
                    labels=labels,
                    mesh=mesh,
                    raw_records=raw_records,
                    run_root=self.fast.run_root,
                    run_identity=run_identity,
                )
                plan, plan_document = build_candidate_reuse_plan(
                    configuration=self.configuration,
                    cameras=cameras,
                    parent_root=self.parent_root,
                    corrected_run_root=self.fast.run_root,
                    corrected_records=records,
                    corrected_aliases=aliases,
                )
                _write_immutable(
                    self.fast.run_root / "distortion_repair_plan.json", plan_document
                )
                self.fast.render_targets(
                    cameras, mesh, meshlets, records, aliases, run_identity,
                    reuse_plan=plan,
                )
                candidate_changes = _candidate_change_diagnostics(
                    parent_root=self.parent_root,
                    corrected_root=self.fast.run_root,
                    plan=plan,
                )
                _write_immutable(
                    self.fast.run_root / "distortion_repair_candidate_changes.json",
                    candidate_changes,
                )
                parent_after = _parent_snapshot(self.parent_root)
                if parent_after != parent_before:
                    raise DistortionRepairError(
                        "legacy parent changed during repair; outputs are not trusted"
                    )
                summary = {
                    "schema_version": "approach3_distortion_repair_summary_v1",
                    "status": "complete",
                    "parent_run": self.parent_root.name,
                    "fast_run": self.fast.run_name,
                    "parent_snapshot_sha256": canonical_json_sha256(parent_before),
                    "repair_plan_sha256": canonical_json_sha256(plan_document),
                    "candidate_changes_sha256": canonical_json_sha256(candidate_changes),
                    "affected_region_count": len(plan.affected_region_ids),
                    "reused_camera_count": len(plan.reusable_camera_ids),
                    "rerendered_camera_count": len(plan.rerender_camera_ids),
                    "removed_candidate_count": candidate_changes["removed_candidate_count"],
                    "newly_discovered_candidate_count": candidate_changes[
                        "newly_discovered_candidate_count"
                    ],
                    "changed_mask_or_decision_count": candidate_changes[
                        "changed_mask_or_decision_count"
                    ],
                    "projection_domain_contract": "physical_sensor_branch_with_injective_guard",
                }
                output = self.fast.run_root / "distortion_repair_summary.json"
                _write_immutable(output, summary)
                self.progress.update(
                    stage="distortion_repair_complete", completed=1, total=1,
                    current_id=self.fast.run_name, status="complete",
                )
                return output
            except Exception as error:
                self.progress.update(
                    stage="distortion_repair_failed", completed=0, total=1,
                    current_id=type(error).__name__, status="failed", error=str(error),
                )
                raise
