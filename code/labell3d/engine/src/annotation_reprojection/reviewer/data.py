from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from PIL import Image

from ..hashing import sha256_file

class ViewerDataError(RuntimeError):
    pass


def _profile_path(config_file: Path, value: Any, *, strict: bool) -> Path:
    candidate = Path(str(value)).expanduser()
    if not candidate.is_absolute():
        candidate = config_file.parent / candidate
    return candidate.resolve(strict=strict)


VISIBILITY_FILTER_KINDS = (
    "source_annotation",
    "projected_source",
    "verified_projection",
    "needs_review_projection",
)


def label_visibility_kind(record: dict[str, Any]) -> str | None:
    """Map one written dataset row to its reviewer visibility semantic."""

    basis = str(record.get("visibility_basis", "unknown"))
    if basis == "human_authored_source_annotation":
        return "source_annotation"
    if basis == "projected_source":
        return "projected_source"
    decision = str(record.get("decision", {}).get("status", "unknown"))
    if decision == "accepted":
        return "verified_projection"
    if decision == "ambiguous":
        return "needs_review_projection"
    if basis == "unknown" and isinstance(record.get("decision"), dict):
        # Older robust exports omitted the explicit status after already
        # selecting the row for their main label file.
        return "verified_projection"
    return None


def _viewer_config_for_paths(paths_file: Path) -> Path:
    if paths_file.name == "paths.local.yaml":
        return paths_file.with_name("viewer.local.yaml")
    suffix = ".paths.local.yaml"
    if paths_file.name.endswith(suffix):
        return paths_file.with_name(paths_file.name[:-len(suffix)] + ".viewer.local.yaml")
    return paths_file.with_name(paths_file.stem + ".viewer.local.yaml")


def discover_viewer_project_files(
    repository_root: Path,
    run_manifest: Path,
    *,
    fallback_paths_file: Path | None = None,
    fallback_viewer_file: Path | None = None,
) -> tuple[Path, Path | None]:
    """Find the machine-local project profile owning a selected robust run."""

    repository_root = repository_root.resolve(strict=True)
    manifest = run_manifest.resolve(strict=True)
    selected_project_run_root = manifest.parent.parent
    candidates: list[Path] = []
    if fallback_paths_file is not None:
        candidates.append(fallback_paths_file)
    configs = repository_root / "configs"
    candidates.extend(sorted(configs.glob("*paths.local.yaml")))
    matches: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            continue
        if resolved in seen or ".example." in resolved.name:
            continue
        seen.add(resolved)
        try:
            document = yaml.safe_load(resolved.read_text(encoding="utf-8"))
            configured = _profile_path(resolved, document["run_root"], strict=True)
        except (OSError, KeyError, TypeError, yaml.YAMLError):
            continue
        if configured == selected_project_run_root:
            matches.append(resolved)
    if len(matches) != 1:
        raise ViewerDataError(
            "could not identify exactly one local project profile for the selected run "
            f"({selected_project_run_root}); matching profiles: {[str(item) for item in matches]}"
        )
    paths_file = matches[0]
    if (
        fallback_paths_file is not None
        and paths_file == fallback_paths_file.resolve()
        and fallback_viewer_file is not None
    ):
        viewer_file = fallback_viewer_file
    else:
        viewer_file = _viewer_config_for_paths(paths_file)
    return paths_file, viewer_file


def resolve_viewer_run_root(
    configured_run_root: Path,
    *,
    run_name: str = "development_projection_review_robust",
    run_manifest: Path | None = None,
) -> Path:
    """Resolve a viewer run from its explicit, read-only manifest."""

    root = configured_run_root.resolve(strict=True)
    if run_manifest is None:
        return (root / run_name).resolve(strict=True)
    manifest = run_manifest.resolve(strict=True)
    if manifest.name.casefold() != "run_manifest.json":
        raise ViewerDataError(
            "select the pipeline run_manifest.json, not an exported dataset manifest "
            "or an individual checkpoint"
        )
    selected_root = manifest.parent
    if selected_root.parent != root:
        raise ViewerDataError(
            "selected run is outside the configured AnnotationReprojection "
            f"run root: {root}"
        )
    document = _read_json(manifest)
    if document.get("schema_version") != "approach3_robust_run_manifest_v1":
        raise ViewerDataError(
            f"unsupported viewer run manifest schema: {document.get('schema_version')}"
        )
    return selected_root


def _minimum_surface_distance(point: np.ndarray, triangles: np.ndarray) -> float:
    """Return an exact point-to-triangle-set distance for viewer diagnostics."""

    if not len(triangles):
        return float("inf")
    point = np.asarray(point, dtype=np.float64).reshape(1, 3)
    triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    first, second, third = triangles[:, 0], triangles[:, 1], triangles[:, 2]

    def segment_distance(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        delta = end-start
        denominator = np.einsum("ij,ij->i", delta, delta)
        parameter = np.divide(
            np.einsum("ij,ij->i", point-start, delta),
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 1e-20,
        )
        parameter = np.clip(parameter, 0.0, 1.0)
        closest = start+parameter[:, None]*delta
        return np.linalg.norm(closest-point, axis=1)

    edge_distance = np.minimum.reduce((
        segment_distance(first, second),
        segment_distance(second, third),
        segment_distance(third, first),
    ))
    edge0, edge1 = second-first, third-first
    normal = np.cross(edge0, edge1)
    normal2 = np.einsum("ij,ij->i", normal, normal)
    signed = np.einsum("ij,ij->i", point-first, normal)
    projection = point-np.divide(
        signed[:, None]*normal,
        normal2[:, None],
        out=np.zeros_like(normal),
        where=normal2[:, None] > 1e-20,
    )
    relative = projection-first
    dot00 = np.einsum("ij,ij->i", edge0, edge0)
    dot01 = np.einsum("ij,ij->i", edge0, edge1)
    dot11 = np.einsum("ij,ij->i", edge1, edge1)
    dot20 = np.einsum("ij,ij->i", relative, edge0)
    dot21 = np.einsum("ij,ij->i", relative, edge1)
    denominator = dot00*dot11-dot01*dot01
    u = np.divide(dot11*dot20-dot01*dot21, denominator,
                  out=np.full_like(denominator, -1.0), where=np.abs(denominator) > 1e-20)
    v = np.divide(dot00*dot21-dot01*dot20, denominator,
                  out=np.full_like(denominator, -1.0), where=np.abs(denominator) > 1e-20)
    inside = (u >= -1e-9) & (v >= -1e-9) & (u+v <= 1.0+1e-9) & (normal2 > 1e-20)
    plane_distance = np.divide(
        np.abs(signed), np.sqrt(normal2),
        out=np.full_like(normal2, np.inf), where=normal2 > 1e-20,
    )
    return float(np.min(np.where(inside, plane_distance, edge_distance)))


@dataclass(frozen=True)
class ViewerCamera:
    camera_id: str
    image_path: Path | None
    width: int
    height: int
    center_world: np.ndarray
    world_to_camera_rotation: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    skew: float
    k1: float
    k2: float
    k3: float
    k4: float
    t1: float
    t2: float
    calibrated: bool = True

    def scaled(self, width: int, height: int) -> "ViewerCamera":
        sx, sy = width / self.width, height / self.height
        return replace(
            self,
            width=width,
            height=height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            skew=self.skew * sx,
        )


@dataclass(frozen=True)
class PaintRegion:
    region_id: str
    source_camera_id: str
    normalized_polygon: np.ndarray
    accepted_face_ids: np.ndarray
    status: str
    reason_codes: tuple[str, ...]
    source_roundtrip_max_error_px: float | None
    center_local: np.ndarray
    bounds_local: np.ndarray
    diagnostic_face_ids: np.ndarray
    source_metrics: dict[str, Any]
    source_clusters: tuple[dict[str, Any], ...]
    evidence_components: tuple[dict[str, Any], ...]
    source_projection_domain: dict[str, Any] = field(default_factory=dict)
    class_id: int = 0
    surface_appearance_samples: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    surface_area_m2: float | None = None
    source_mask_document: dict[str, Any] | None = None
    contributing_observations: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    surface_cell_triangles_local: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3, 3), dtype=np.float32)
    )
    surface_cell_face_ids: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.uint32)
    )


@dataclass(frozen=True)
class TargetMask:
    region_id: str
    component_id: int
    status: str
    reason_codes: tuple[str, ...]
    mask_document: dict[str, Any]
    geometry_metrics: dict[str, float]
    appearance_metrics: dict[str, float]
    score: float | None
    spatial_correspondence: dict[str, Any]


@dataclass(frozen=True)
class FinalLabel:
    region_id: str
    class_id: int
    row_index: int
    normalized_vertices: np.ndarray
    visibility_basis: str
    visibility_kind: str = "verified_projection"
    decision_status: str = "unknown"
    assignment: str = "unknown"
    component_id: int | None = None


@dataclass(frozen=True)
class FinalLabelSet:
    camera_id: str
    status: str
    labels: tuple[FinalLabel, ...]
    label_file: Path | None


@dataclass(frozen=True)
class MeshData:
    positions: np.ndarray
    faces: np.ndarray
    origin_world: np.ndarray
    mesh_sha256: str
    cache_root: Path
    texcoords: np.ndarray | None = None
    face_texcoords: np.ndarray | None = None
    face_material_ids: np.ndarray | None = None
    material_names: tuple[str, ...] = ()
    source_obj: Path | None = None


@dataclass(frozen=True)
class FileIdentity:
    path: Path
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class SurfaceInspectionMatch:
    region_id: str
    relation: str
    distance_m: float
    exact_face: bool


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ViewerDataError(f"cannot read viewer input {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ViewerDataError(f"viewer input is not a JSON object: {path}")
    return value


def _prediction_display_mesh(
    review_manifest: Path,
    evidence_mesh: MeshData,
) -> tuple[MeshData, tuple[Path, ...]]:
    """Overlay validated display-only UV/material data on immutable geometry.

    Prediction evidence remains tied to the original mesh hash and arrays. A
    small sidecar may point at a separately textured OBJ only after an offline
    preparation step has proved vertex positions and face topology identical.
    The renderer then reuses the evidence positions/faces and reads only the
    display cache's UV/material arrays, so damage face IDs cannot drift.
    """

    sidecar = review_manifest.with_name("prediction_review_display_mesh.json")
    if not sidecar.is_file():
        return evidence_mesh, ()
    document = _read_json(sidecar)
    if document.get("schema_version") != "annotation_reprojection_display_mesh_v1":
        raise ViewerDataError(f"unsupported prediction display-mesh sidecar: {sidecar}")
    if str(document.get("reference_mesh_sha256")) != evidence_mesh.mesh_sha256:
        raise ViewerDataError("display mesh was not aligned against this evidence mesh")
    validation = document.get("alignment_validation", {})
    if (
        validation.get("face_topology_equal") is not True
        or float(validation.get("maximum_local_position_error_m", float("inf"))) > 1e-5
        or float(validation.get("origin_world_error_m", float("inf"))) > 1e-5
    ):
        raise ViewerDataError("display mesh alignment validation is missing or exceeds 0.01 mm")

    display_obj = Path(str(document["display_obj"])).resolve(strict=True)
    cache_manifest_path = Path(str(document["display_cache_manifest"])).resolve(strict=True)
    cache_manifest = _read_json(cache_manifest_path)
    if str(cache_manifest.get("mesh_sha256")) != str(document.get("display_mesh_sha256")):
        raise ViewerDataError("display mesh cache identity does not match its sidecar")
    if (
        int(cache_manifest.get("vertex_count", -1)) != len(evidence_mesh.positions)
        or int(cache_manifest.get("face_count", -1)) != len(evidence_mesh.faces)
    ):
        raise ViewerDataError("display mesh vertex/face counts differ from evidence geometry")

    cache_root = cache_manifest_path.parent
    cache_arrays = cache_manifest.get("arrays", {})
    display_arrays = document.get("display_arrays", {})
    array_paths = (
        (cache_root / str(cache_arrays["texcoords"])).resolve(strict=True),
        Path(str(display_arrays["face_texcoords"])).resolve(strict=True),
        Path(str(display_arrays["face_material_ids"])).resolve(strict=True),
    )
    texcoords = np.load(array_paths[0], mmap_mode="r")
    face_texcoords = np.load(array_paths[1], mmap_mode="r")
    face_material_ids = np.load(array_paths[2], mmap_mode="r")
    material_names = tuple(str(value) for value in cache_manifest.get("material_names", []))
    if (
        texcoords.ndim != 2 or texcoords.shape[1:] != (2,) or not len(texcoords)
        or face_texcoords.shape != (len(evidence_mesh.faces), 3)
        or face_material_ids.shape != (len(evidence_mesh.faces),)
        or not material_names
        or int(np.max(face_texcoords)) >= len(texcoords)
        or int(np.max(face_material_ids)) >= len(material_names)
    ):
        raise ViewerDataError("display mesh UV/material arrays are incompatible")
    return (
        replace(
            evidence_mesh,
            texcoords=texcoords,
            face_texcoords=face_texcoords,
            face_material_ids=face_material_ids,
            material_names=material_names,
            source_obj=display_obj,
        ),
        (sidecar, display_obj, cache_manifest_path, *array_paths),
    )


def _class_catalog(repository_root: Path, class_ids: Iterable[int]) -> tuple[dict[str, Any], ...]:
    """Load the independent pipeline catalog and fill any unseen source IDs."""
    path = repository_root / "configs" / "classes.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    configured = {
        int(item["id"]): {
            "id": int(item["id"]),
            "name": str(item.get("name", f"Class {int(item['id'])}")),
            "color_rgb": [int(value) for value in item.get("color_rgb", (128, 128, 128))],
        }
        for item in (document.get("classes", []) if isinstance(document, dict) else [])
    }
    palette = (
        (255, 45, 35), (0, 158, 115), (86, 180, 233), (230, 159, 0),
        (204, 121, 167), (0, 114, 178), (240, 228, 66),
    )
    for class_id in sorted(set(map(int, class_ids))):
        configured.setdefault(class_id, {
            "id": class_id, "name": f"Class {class_id}",
            "color_rgb": list(palette[class_id % len(palette)]),
        })
    return tuple(configured[key] for key in sorted(configured))


def _source_baseline_statuses(
    dataset_root: Path,
    assignments: Iterable[dict[str, Any]],
    *,
    protected_inputs: list[Path],
    provenance_out: dict[str, dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Derive damage status from the one human-authored source assignment only."""
    role_status = {
        "main": "unreviewed",
        "needs_review": "needs_review",
        "needs_review_lqsource": "low_quality_source",
    }
    discovered: dict[str, set[str]] = {}
    provenance: dict[str, list[dict[str, Any]]] = {}
    for assignment in assignments:
        raw = assignment.get("metadata_file")
        if not isinstance(raw, str):
            continue
        relative = Path(raw)
        if relative.is_absolute() or ".." in relative.parts:
            raise ViewerDataError(f"final metadata path escapes dataset root: {raw}")
        path = (dataset_root / relative).resolve(strict=True)
        if not path.is_relative_to(dataset_root.resolve()):
            raise ViewerDataError(f"final metadata path escapes dataset root: {raw}")
        protected_inputs.append(path)
        document = _read_json(path)
        assignment_role = str(assignment.get("assignment", document.get("assignment", "main")))
        status = role_status.get(assignment_role, "unreviewed")
        for row in document.get("label_rows", []):
            active_source = (
                row.get("reviewer_source_role") == "active_source_reference"
                or row.get("visibility_basis") == "human_authored_source_annotation"
            )
            if active_source and row.get("region_id"):
                region_id = str(row["region_id"])
                discovered.setdefault(region_id, set()).add(status)
                provenance_record: dict[str, Any] = {
                    "assignment": assignment_role,
                    "metadata_file": relative.as_posix(),
                }
                if isinstance(row.get("source_learnability"), dict):
                    provenance_record["source_learnability"] = dict(
                        row["source_learnability"]
                    )
                provenance.setdefault(region_id, []).append(provenance_record)
    priority = {"unreviewed": 0, "needs_review": 1, "low_quality_source": 2}
    statuses = {
        region_id: max(values, key=priority.__getitem__)
        for region_id, values in discovered.items()
    }
    if provenance_out is not None:
        provenance_out.update({
            region_id: {
                "baseline_status": statuses[region_id],
                "source_assignments": sorted(
                    {json.dumps(item, sort_keys=True) for item in provenance[region_id]}
                ),
            }
            for region_id in statuses
        })
        for record in provenance_out.values():
            record["source_assignments"] = [
                json.loads(item) for item in record["source_assignments"]
            ]
    return statuses


def _final_visibility_records(
    dataset_root: Path,
    assignments: Iterable[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Build a small read-only index of every label written by the export."""

    records: list[dict[str, Any]] = []
    for assignment in assignments:
        raw = assignment.get("metadata_file")
        if not isinstance(raw, str):
            continue
        relative = Path(raw)
        if relative.is_absolute() or ".." in relative.parts:
            raise ViewerDataError(f"final metadata path escapes dataset root: {raw}")
        path = (dataset_root / relative).resolve(strict=True)
        if not path.is_relative_to(dataset_root.resolve()):
            raise ViewerDataError(f"final metadata path escapes dataset root: {raw}")
        document = _read_json(path)
        camera_id = str(assignment.get("camera_id", document.get("camera_id", "")))
        role = str(assignment.get("assignment", document.get("assignment", "unknown")))
        for row_number, row in enumerate(document.get("label_rows", [])):
            region_id = str(row.get("region_id", ""))
            kind = label_visibility_kind(row)
            if not region_id or kind is None:
                continue
            decision = row.get("decision", {})
            geometry = (
                decision.get("geometry_metrics", {})
                if isinstance(decision, dict) else {}
            )
            if not isinstance(geometry, dict):
                geometry = {}
            if kind == "source_annotation":
                source = row.get("source_learnability", {})
                source_metrics = (
                    source.get("metrics", {}) if isinstance(source, dict) else {}
                )
                if not isinstance(source_metrics, dict):
                    source_metrics = {}
                fast_metrics = {
                    "visible_pixels": source_metrics.get("source_mask_pixels"),
                    "transverse_width_p20_px": source_metrics.get(
                        "transverse_width_p20_px"
                    ),
                }
            else:
                fast_metrics = {
                    "visible_pixels": geometry.get(
                        "logical_visible_pixels", geometry.get("visible_pixels")
                    ),
                    "transverse_width_p20_px": geometry.get(
                        "transverse_width_p20_px"
                    ),
                    "visible_fraction": geometry.get("visible_fraction"),
                    "incidence_p10": geometry.get("incidence_p10"),
                    "clipped_fraction": geometry.get("clipped_fraction"),
                }
            fast_metrics = {
                key: value for key, value in fast_metrics.items()
                if value is not None
            }
            records.append({
                "region_id": region_id,
                "camera_id": camera_id,
                "visibility_kind": kind,
                "assignment": role,
                "decision_status": str(row.get("decision", {}).get("status", "source")),
                "row_index": int(row.get("row_index", row_number)),
                "fast_visibility_metrics": fast_metrics,
            })
    return tuple(records)


def _spatial_restrictions_from_export(
    dataset_root: Path,
    *,
    protected_inputs: list[Path],
) -> tuple[
    tuple[dict[str, Any], ...], tuple[dict[str, Any], ...],
    dict[str, Any], Path | None,
]:
    """Load only cameras named by the compact spatial change index.

    A full Kennedy candidate container has thousands of checkpoints.  The
    change index lets the reviewer adopt mixed/trimmed proposals without
    paying that startup cost or reading unrelated candidates.
    """

    # Spatial-restriction analysis pulls in OpenCV, SciPy, and Numba through
    # the offline quality pipeline.  Most reviewer modes, including semantic
    # prediction inspection, never use it.  Keep those optional dependencies
    # out of the GUI's startup path and load them only for compatible exports.
    from .spatial_restrictions import (
        SpatialRestrictionError,
        build_restriction_proposal,
        depth_blur_restriction_masks,
        normalized_contours,
    )

    container = dataset_root / "metadata" / "container"
    changes_path = container / "spatial_quality_changes.json"
    settings_path = container / "learnability_settings.json"
    candidate_root = container / "checkpoints" / "candidate_learnability"
    source_root = container / "checkpoints" / "source_learnability"
    if not changes_path.is_file() or not settings_path.is_file() or not candidate_root.is_dir():
        return (), (), {}, source_root if source_root.is_dir() else None
    protected_inputs.extend((changes_path.resolve(), settings_path.resolve()))
    changes = _read_json(changes_path).get("changes", [])
    settings = _read_json(settings_path)
    policy_path = Path(__file__).resolve().parents[1] / "configs" / "spatial_restriction_review_v2.yaml"
    review_policy = (
        yaml.safe_load(policy_path.read_text(encoding="utf-8"))
        if policy_path.is_file() else {}
    )
    review_policy = dict((review_policy or {}).get("depth_blur_restriction", {}))
    # The selected V7 container predates the narrowed policy. Keep its
    # immutable numerical/vector settings, but make every live reviewer
    # proposal use the tracked depth/blur eligibility contract.
    settings = dict(settings)
    spatial_settings = dict(settings.get("spatial_quality", {}))
    spatial_settings.update({
        "focus_mode": "depth_supported_blur",
        "minimum_surface_area_m2": review_policy.get("minimum_surface_area_m2", 0.10),
        "minimum_depth_cells": review_policy.get("minimum_depth_cells", 8),
        "minimum_depth_span_ratio": review_policy.get("minimum_depth_span_ratio", 1.08),
        "far_depth_quantile": review_policy.get("far_depth_quantile", 0.65),
    })
    settings["spatial_quality"] = spatial_settings
    wanted: dict[str, set[tuple[str, int | None]]] = {}
    for item in changes:
        if item.get("outcome") not in {"trimmed", "mixed_requires_review"}:
            continue
        wanted.setdefault(str(item["camera_id"]), set()).add(
            (str(item["region_id"]), item.get("component_id"))
        )
    proposals: list[dict[str, Any]] = []
    physical_overrides: list[dict[str, Any]] = []
    for camera_id in sorted(wanted):
        path = candidate_root / f"{camera_id}.json"
        if not path.is_file():
            continue
        protected_inputs.append(path.resolve())
        payload = _payload(_read_json(path))
        for candidate in payload.get("candidates", []):
            region_id = str(candidate.get("region_id", ""))
            for component in candidate.get("components", []):
                component_id = component.get("component_id")
                if (region_id, component_id) not in wanted[camera_id]:
                    continue
                spatial = component.get("spatial_quality", {})
                physical = component.get("physical_mask_rle", component.get("mask_rle"))
                if not isinstance(physical, dict):
                    continue
                physical_overrides.append({
                    "region_id": region_id,
                    "camera_id": camera_id,
                    "component_id": int(component_id) if component_id is not None else None,
                    "physical_mask_rle": physical,
                    "physical_components": [
                        [list(point) for point in contour]
                        for contour in normalized_contours(physical)
                    ],
                    "legacy_spatial_outcome": str(spatial.get("outcome", "unknown")),
                })
                focused = depth_blur_restriction_masks(
                    physical_mask_rle=physical,
                    spatial_quality=spatial,
                    geometry_metrics=dict(component.get("decision", {}).get("geometry_metrics", {})),
                    policy=review_policy,
                )
                if focused is None:
                    continue
                proposed, removed, focus_metrics = focused
                try:
                    proposal = build_restriction_proposal(
                        region_id=region_id,
                        camera_id=camera_id,
                        component_id=(int(component_id) if component_id is not None else None),
                        observation_kind="projected_observation",
                        physical_mask_rle=physical,
                        proposed_mask_rle=proposed,
                        removed_area_rle=removed,
                        outcome="trimmed",
                        reason_codes=("weak_distant_blurred_boundary_trimmed",),
                        removed_fraction=float(focus_metrics["removed_fraction"]),
                        settings=settings,
                    )
                except SpatialRestrictionError:
                    proposal = None
                if proposal is not None:
                    proposal["depth_blur_focus"] = focus_metrics
                    proposals.append(proposal)
    return (
        tuple(sorted(proposals, key=lambda value: value["proposal_id"])),
        tuple(sorted(
            physical_overrides,
            key=lambda value: (
                value["region_id"], value["camera_id"],
                -1 if value["component_id"] is None else value["component_id"],
            ),
        )),
        settings,
        source_root if source_root.is_dir() else None,
    )


def _effective_quality_statuses(
    path: Path,
    *,
    protected_inputs: list[Path],
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Load instance-owned quality; never infer it from a camera split."""
    document = _read_json(path.resolve(strict=True))
    if document.get("schema_version") != "approach3_instance_quality_v1":
        raise ViewerDataError(f"unsupported instance-quality document: {path}")
    mapping = {
        "hq": "unreviewed",
        "needs_review": "needs_review",
        "lqsource": "low_quality_source",
        "rejected": "rejected",
    }
    statuses: dict[str, str] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for item in document.get("instances", []):
        region_id = str(item.get("region_id", ""))
        quality = str(item.get("effective_instance_quality", "needs_review"))
        if not region_id or quality not in mapping:
            raise ViewerDataError(f"invalid effective instance quality in {path}: {item}")
        statuses[region_id] = mapping[quality]
        diagnostics[region_id] = dict(item)
    protected_inputs.append(path.resolve(strict=True))
    return statuses, diagnostics


def _payload(document: dict[str, Any]) -> dict[str, Any]:
    value = document.get("payload", document)
    if not isinstance(value, dict):
        raise ViewerDataError("checkpoint payload is not an object")
    return value


def _image_index(root: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for directory, _, names in os.walk(root):
        base = Path(directory)
        for name in names:
            path = base / name
            if path.suffix.casefold() not in {".jpg", ".jpeg", ".png"}:
                continue
            key = path.stem.casefold()
            if key in result and result[key] != path:
                raise ViewerDataError(f"duplicate image stem in image root: {path.stem}")
            result[key] = path
    return result


def _load_cameras(
    path: Path,
    image_root: Path,
    *,
    images: dict[str, Path] | None = None,
) -> dict[str, ViewerCamera]:
    images = images if images is not None else _image_index(image_root)
    result: dict[str, ViewerCamera] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "#name", "width", "height", "x", "y", "z", "fx", "fy", "cx", "cy",
            "skew", "k1", "k2", "k3", "k4", "t1", "t2",
            *(f"R{i}{j}" for i in range(3) for j in range(3)),
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ViewerDataError(f"camera CSV is missing fields: {sorted(missing)}")
        for row in reader:
            camera_id = Path(row["#name"].strip()).stem
            rotation = np.asarray(
                [[float(row[f"R{i}{j}"]) for j in range(3)] for i in range(3)],
                dtype=np.float64,
            )
            if not np.allclose(rotation @ rotation.T, np.eye(3), atol=2e-5):
                raise ViewerDataError(f"camera rotation is not orthonormal: {camera_id}")
            result[camera_id] = ViewerCamera(
                camera_id=camera_id,
                image_path=images.get(camera_id.casefold()),
                width=int(row["width"]),
                height=int(row["height"]),
                center_world=np.asarray([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64),
                world_to_camera_rotation=rotation,
                fx=float(row["fx"]), fy=float(row["fy"]),
                cx=float(row["cx"]), cy=float(row["cy"]), skew=float(row["skew"]),
                k1=float(row["k1"]), k2=float(row["k2"]),
                k3=float(row["k3"]), k4=float(row["k4"]),
                t1=float(row["t1"]), t2=float(row["t2"]),
            )
    return result


def _candidate_delta_root(run_root: Path) -> tuple[Path, Path | None]:
    """Resolve the delta checkpoint stage recorded by the completed robust run."""

    summary_path = run_root / "summary.json"
    if summary_path.is_file():
        summary = _read_json(summary_path)
        stage = str(summary.get("candidate_delta_stage", ""))
        if not stage.startswith("candidate_delta_v") or not stage[17:].isdigit():
            raise ViewerDataError(f"invalid candidate delta stage in {summary_path}: {stage!r}")
        root = run_root / "checkpoints" / stage
        if not root.is_dir():
            raise ViewerDataError(f"recorded candidate delta stage is unavailable: {root}")
        return root, summary_path
    # Legacy completed runs predate the stage field. Keep them readable, but
    # never guess among multiple modern stages.
    legacy = run_root / "checkpoints" / "candidate_delta_v2"
    if legacy.is_dir():
        return legacy, None
    raise ViewerDataError("run has no completed summary or legacy candidate_delta_v2 stage")


def _add_uncalibrated_source_records(
    *,
    regions: dict[str, PaintRegion],
    cameras: dict[str, ViewerCamera],
    input_manifest: dict[str, Any],
    mapping_gt_root: Path,
    images: dict[str, Path],
) -> tuple[Path, ...]:
    """Expose uncalibrated human labels in 2D without fabricating a 3D pose."""

    specifications = input_manifest.get("uncalibrated_source_labels", [])
    if not specifications:
        return ()
    dimensions: dict[str, tuple[int, int]] = {}
    label_paths: dict[str, Path] = {}
    protected: list[Path] = []
    mapping_root = mapping_gt_root.resolve(strict=True)
    for specification in specifications:
        relative = Path(str(specification["relative_path"]))
        label_path = (mapping_root / relative).resolve(strict=True)
        try:
            label_path.relative_to(mapping_root)
        except ValueError as exc:
            raise ViewerDataError(f"uncalibrated label escapes MappingGT: {relative}") from exc
        digest = hashlib.sha256(label_path.read_bytes()).hexdigest()
        if digest != str(specification["sha256"]):
            raise ViewerDataError(f"uncalibrated source label hash changed: {label_path}")
        camera_id = label_path.stem
        image_path = images.get(camera_id.casefold())
        if image_path is None:
            raise ViewerDataError(f"uncalibrated source image is unavailable: {camera_id}")
        with Image.open(image_path) as opened:
            dimensions[camera_id.casefold()] = opened.size
        if camera_id in cameras:
            raise ViewerDataError(f"uncalibrated source unexpectedly has a camera record: {camera_id}")
        width, height = dimensions[camera_id.casefold()]
        label_paths[camera_id.casefold()] = label_path
        cameras[camera_id] = ViewerCamera(
            camera_id=camera_id,
            image_path=image_path,
            width=width,
            height=height,
            center_world=np.zeros(3, dtype=np.float64),
            world_to_camera_rotation=np.eye(3, dtype=np.float64),
            fx=float(max(width, height)),
            fy=float(max(width, height)),
            cx=width / 2.0,
            cy=height / 2.0,
            skew=0.0,
            k1=0.0,
            k2=0.0,
            k3=0.0,
            k4=0.0,
            t1=0.0,
            t2=0.0,
            calibrated=False,
        )
        protected.extend((label_path, image_path))

    # Mirror the small, stable identity contract locally. The viewer remains
    # standalone and does not import pipeline implementation modules.
    def canonical_sha256(value: Any) -> str:
        encoded = (json.dumps(
            value, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ) + "\n").encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    for camera_key, label_path in sorted(label_paths.items()):
        camera_id = label_path.stem
        width, height = dimensions[camera_key]
        relative = label_path.relative_to(mapping_root).as_posix()
        for line_number, raw_line in enumerate(
            label_path.read_bytes().splitlines(keepends=True), start=1
        ):
            stripped = raw_line.decode("utf-8-sig").strip()
            if not stripped:
                continue
            fields = stripped.split()
            try:
                class_id = int(fields[0])
                coordinates = [float(value) for value in fields[1:]]
            except (IndexError, ValueError) as exc:
                raise ViewerDataError(
                    f"invalid source-only YOLO row: {relative}:{line_number}"
                ) from exc
            if class_id != 0:
                continue
            if len(coordinates) < 6 or len(coordinates) % 2:
                raise ViewerDataError(
                    f"invalid source-only coordinate count: {relative}:{line_number}"
                )
            normalized = list(zip(coordinates[0::2], coordinates[1::2]))
            polygon = np.asarray(normalized, dtype=np.float64)
            if not np.all(np.isfinite(polygon)) or np.any(polygon < 0.0) or np.any(polygon > 1.0):
                raise ViewerDataError(
                    f"invalid source-only polygon coordinates: {relative}:{line_number}"
                )
            signed_area = 0.5 * float(np.sum(
                polygon[:, 0] * np.roll(polygon[:, 1], -1)
                - polygon[:, 1] * np.roll(polygon[:, 0], -1)
            ))
            if abs(signed_area) <= 1e-12:
                raise ViewerDataError(f"empty source-only polygon: {relative}:{line_number}")
            line_hash = hashlib.sha256(raw_line).hexdigest()
            region_id = "a3r_" + canonical_sha256({
                "relative_path": relative,
                "line": line_number,
                "line_sha256": line_hash,
                "class_id": class_id,
            })[:32]
            fingerprint = canonical_sha256({
                "width": width,
                "height": height,
                "vertices": normalized,
                "factor": 1.0,
            })
            if region_id in regions:
                raise ViewerDataError(f"duplicate source-only paint region: {region_id}")
            regions[region_id] = PaintRegion(
                region_id=region_id,
                class_id=class_id,
                source_camera_id=camera_id,
                normalized_polygon=polygon,
                accepted_face_ids=np.empty(0, dtype=np.uint32),
                status="source_only_uncalibrated_camera",
                reason_codes=("missing_calibrated_camera",),
                source_roundtrip_max_error_px=None,
                center_local=np.zeros(3, dtype=np.float64),
                bounds_local=np.zeros((2, 3), dtype=np.float64),
                diagnostic_face_ids=np.empty(0, dtype=np.uint32),
                source_metrics={
                    "calibration_status": "unavailable",
                    "source_relative_path": relative,
                    "source_line_number": line_number,
                    "effective_coordinate_fingerprint": fingerprint,
                },
                source_clusters=(),
                evidence_components=(),
            )
    return tuple(protected)


def _find_mesh_cache(cache_root: Path, mesh_obj: Path) -> MeshData:
    candidates: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(cache_root.glob("mesh_*/manifest.json")):
        manifest = _read_json(path)
        if manifest.get("mesh_path_provenance") == mesh_obj.name:
            candidates.append((path.parent, manifest))
    if len(candidates) != 1:
        raise ViewerDataError(
            f"expected exactly one mesh cache for {mesh_obj.name}, found {len(candidates)}"
        )
    root, manifest = candidates[0]
    arrays = manifest.get("arrays", {})
    positions = np.load(root / arrays["positions"], mmap_mode="r")
    faces = np.load(root / arrays["faces"], mmap_mode="r")
    if positions.ndim != 2 or positions.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ViewerDataError("mesh-cache position/face arrays are invalid")
    return MeshData(
        positions=positions,
        faces=faces,
        origin_world=np.asarray(manifest["origin_world"], dtype=np.float64),
        mesh_sha256=str(manifest["mesh_sha256"]),
        cache_root=root,
        texcoords=(
            np.load(root / arrays["texcoords"], mmap_mode="r")
            if arrays.get("texcoords") else None
        ),
        face_texcoords=(
            np.load(root / arrays["face_texcoords"], mmap_mode="r")
            if arrays.get("face_texcoords") else None
        ),
        face_material_ids=(
            np.load(root / arrays["face_material_ids"], mmap_mode="r")
            if arrays.get("face_material_ids") else None
        ),
        material_names=tuple(str(value) for value in manifest.get("material_names", [])),
        source_obj=mesh_obj,
    )


class ViewerDataset:
    """Read-only index over existing pipeline inputs and checkpoints."""

    def __init__(
        self,
        *,
        repository_root: Path,
        run_root: Path,
        cameras: dict[str, ViewerCamera],
        regions: dict[str, PaintRegion],
        mesh: MeshData,
        delta_root: Path,
        final_dataset_root: Path | None,
        final_assignments: dict[str, dict[str, Any]],
        baseline_statuses: dict[str, str] | None = None,
        baseline_status_provenance: dict[str, dict[str, Any]] | None = None,
        quality_diagnostics: dict[str, dict[str, Any]] | None = None,
        class_catalog: Iterable[dict[str, Any]] = (),
        protected_inputs: Iterable[Path],
        final_visibility_records: Iterable[dict[str, Any]] = (),
        spatial_restrictions: Iterable[dict[str, Any]] = (),
        spatial_physical_overrides: Iterable[dict[str, Any]] = (),
        spatial_settings: dict[str, Any] | None = None,
        source_learnability_root: Path | None = None,
        warnings: Iterable[str] = (),
        projection_integrity: str = "verified_physical_injective_domain",
        review_mode: str = "reprojection",
        review_root: Path | None = None,
        prediction_review_path: Path | None = None,
        analysis_mode: str | None = None,
        region_aliases: dict[str, str] | None = None,
        comparison_instances: dict[str, dict[str, Any]] | None = None,
        mesh_roles: dict[str, Any] | None = None,
    ) -> None:
        self.repository_root = repository_root
        self.run_root = run_root
        self.cameras = cameras
        self.regions = regions
        self.mesh = mesh
        self.delta_root = delta_root
        self.final_dataset_root = final_dataset_root
        self.final_assignments = final_assignments
        self.final_visibility_records = tuple(
            dict(value) for value in final_visibility_records
        )
        self.spatial_restrictions = tuple(
            dict(value) for value in spatial_restrictions
        )
        self.spatial_physical_overrides = tuple(
            dict(value) for value in spatial_physical_overrides
        )
        self.spatial_settings = dict(spatial_settings or {})
        self.source_learnability_root = source_learnability_root
        self._source_spatial_restriction_cache: dict[str, dict[str, Any] | None] = {}
        self.baseline_statuses = dict(baseline_statuses or {})
        self.baseline_status_provenance = {
            str(key): dict(value)
            for key, value in (baseline_status_provenance or {}).items()
        }
        self.quality_diagnostics = {
            str(key): dict(value) for key, value in (quality_diagnostics or {}).items()
        }
        self.class_catalog = tuple(dict(value) for value in class_catalog)
        self.warnings = tuple(warnings)
        self.projection_integrity = projection_integrity
        self.review_mode = str(review_mode)
        self.review_root = review_root
        self.prediction_review_path = prediction_review_path
        self.analysis_mode = str(analysis_mode or "")
        self.region_aliases = {
            str(key): str(value) for key, value in (region_aliases or {}).items()
        }
        self.comparison_instances = {
            str(key): dict(value)
            for key, value in (comparison_instances or {}).items()
            if isinstance(value, dict)
        }
        self.mesh_roles = dict(mesh_roles or {})
        self._delta_cache: dict[str, dict[str, Any]] = {}
        accepted_face_index: dict[int, set[str]] = {}
        diagnostic_face_index: dict[int, set[str]] = {}
        for region in regions.values():
            for face_id in region.accepted_face_ids:
                accepted_face_index.setdefault(int(face_id), set()).add(region.region_id)
            for face_id in region.diagnostic_face_ids:
                diagnostic_face_index.setdefault(int(face_id), set()).add(region.region_id)
        self._accepted_face_index = accepted_face_index
        self._diagnostic_face_index = diagnostic_face_index
        self._protected_identity = tuple(
            FileIdentity(path, path.stat().st_size, path.stat().st_mtime_ns)
            for path in protected_inputs
        )

    @classmethod
    def load_prediction_review(
        cls,
        repository_root: Path,
        review_manifest: Path,
    ) -> "ViewerDataset":
        """Load immutable source-only semantic prediction evidence."""

        from ..prediction_surface import CELL_DTYPE, surface_cell_triangles

        review_manifest = review_manifest.resolve(strict=True)
        document = _read_json(review_manifest)
        if document.get("schema_version") not in {
            "annotation_reprojection_prediction_inspection_review_v1",
            "annotation_reprojection_prediction_inspection_review_v2",
            "annotation_reprojection_surface_comparison_review_v1",
            "annotation_reprojection_surface_comparison_review_v2",
        }:
            raise ViewerDataError("unsupported prediction-inspection review manifest")
        review_mode = str(document.get("review_mode", ""))
        if review_mode not in {"prediction_inspection", "surface_comparison"}:
            raise ViewerDataError("manifest is not a source-only surface review")
        mesh_obj = Path(str(document["mesh_obj"])).resolve(strict=True)
        mesh_root = Path(str(document["mesh_cache_root"])).resolve(strict=True)
        cache_manifest = _read_json(mesh_root / "manifest.json")
        if str(cache_manifest.get("mesh_sha256")) != str(document.get("mesh_sha256")):
            raise ViewerDataError("prediction review mesh-cache identity mismatch")
        arrays = cache_manifest["arrays"]
        mesh = MeshData(
            positions=np.load(mesh_root / arrays["positions"], mmap_mode="r"),
            faces=np.load(mesh_root / arrays["faces"], mmap_mode="r"),
            origin_world=np.asarray(cache_manifest["origin_world"], dtype=np.float64),
            mesh_sha256=str(cache_manifest["mesh_sha256"]),
            cache_root=mesh_root,
            texcoords=np.load(mesh_root / arrays["texcoords"], mmap_mode="r"),
            face_texcoords=np.load(mesh_root / arrays["face_texcoords"], mmap_mode="r"),
            face_material_ids=np.load(mesh_root / arrays["face_material_ids"], mmap_mode="r"),
            material_names=tuple(str(value) for value in cache_manifest.get("material_names", [])),
            source_obj=mesh_obj,
        )
        mesh, display_mesh_inputs = _prediction_display_mesh(review_manifest, mesh)
        if len(mesh.positions) == 0 or len(mesh.faces) == 0:
            raise ViewerDataError("prediction review mesh cache is empty")
        cameras: dict[str, ViewerCamera] = {}
        for value in document.get("camera_registry", []):
            camera_id = str(value["camera_id"])
            intrinsics = value["intrinsics"]
            distortion = value["distortion"]
            cameras[camera_id] = ViewerCamera(
                camera_id=camera_id,
                image_path=(
                    Path(str(value["image_path"])).resolve(strict=True)
                    if value.get("image_path") else None
                ),
                width=int(value["width"]), height=int(value["height"]),
                center_world=np.asarray(value["center_world"], dtype=np.float64),
                world_to_camera_rotation=np.asarray(
                    value["world_to_camera_rotation"], dtype=np.float64
                ),
                fx=float(intrinsics["fx"]), fy=float(intrinsics["fy"]),
                cx=float(intrinsics["cx"]), cy=float(intrinsics["cy"]),
                skew=float(intrinsics["skew"]),
                k1=float(distortion["k1"]), k2=float(distortion["k2"]),
                k3=float(distortion["k3"]), k4=float(distortion["k4"]),
                t1=float(distortion["t1"]), t2=float(distortion["t2"]),
            )
        cells_path = Path(str(document["surface_cells_file"])).resolve(strict=True)
        if sha256_file(cells_path) != str(document["surface_cells_sha256"]):
            raise ViewerDataError("prediction surface-cell file hash mismatch")
        with np.load(cells_path, allow_pickle=False) as archive:
            cells = np.asarray(archive["cells"], dtype=CELL_DTYPE)
            offsets = np.asarray(archive["proposal_offsets"], dtype=np.uint64)

        # surface_cell_triangles only relies on the common MeshCache/MeshData
        # position, face and origin fields.
        regions: dict[str, PaintRegion] = {}
        baseline_statuses: dict[str, str] = {}
        quality: dict[str, dict[str, Any]] = {}
        proposals = document.get("proposals", [])
        is_surface_comparison = (
            str(document.get("analysis_mode", "")) == "surface_comparison"
            or str(document.get("schema_version", "")).startswith(
                "annotation_reprojection_surface_comparison_review_"
            )
        )
        if len(offsets) != len(proposals)+1:
            raise ViewerDataError("prediction proposal offsets do not match proposals")
        for index, value in enumerate(proposals):
            region_id = str(value["region_id"])
            selected_cells = cells[int(offsets[index]):int(offsets[index+1])]
            triangles = surface_cell_triangles(mesh, selected_cells)  # type: ignore[arg-type]
            bounds = np.asarray(value["bounds_local"], dtype=np.float64)
            polygon = np.asarray(value.get("normalized_polygon", []), dtype=np.float64)
            if polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3:
                polygon = np.asarray(((0.0, 0.0), (1e-6, 0.0), (0.0, 1e-6)))
            region = PaintRegion(
                region_id=region_id,
                source_camera_id=str(value["representative_source_camera_id"]),
                normalized_polygon=polygon,
                accepted_face_ids=np.asarray(value.get("accepted_face_ids", []), dtype=np.uint32),
                status=str(value.get("status", "unreviewed")),
                reason_codes=tuple(str(item) for item in value.get("reason_codes", [])),
                source_roundtrip_max_error_px=max((
                    float(item.get("source_roundtrip_max_error_px", 0.0))
                    for item in value.get("contributing_observations", [])
                ), default=0.0),
                center_local=bounds.mean(axis=0), bounds_local=bounds,
                diagnostic_face_ids=np.empty(0, dtype=np.uint32),
                source_metrics={
                    "surface_area_m2": float(value.get("surface_area_m2", 0.0)),
                    "prediction_confidence": value.get("prediction_confidence"),
                    "confidence_kind": value.get(
                        "confidence_kind", "unavailable_binary_semantic"
                    ),
                    **dict(value.get("evidence_support", {})),
                },
                source_clusters=(), evidence_components=(),
                source_projection_domain={
                    "policy": "binary_semantic_frontmost_surface_projection",
                    "origin": "model_prediction",
                },
                class_id=int(value.get("class_id", 0)),
                surface_area_m2=float(value.get("surface_area_m2", 0.0)),
                source_mask_document=dict(value.get("source_mask_rle", {})),
                contributing_observations=tuple(
                    dict(item) for item in value.get("contributing_observations", [])
                ),
                surface_cell_triangles_local=triangles,
                surface_cell_face_ids=np.asarray(
                    selected_cells["face_id"], dtype=np.uint32
                ),
            )
            regions[region_id] = region
            # Comparison categories use accepted/rejected as display semantics,
            # not as reviewer-authored decisions.  ``accepted`` is not a valid
            # baseline status, and ``rejected`` is hidden by the default status
            # filters.  Keep every immutable comparison layer visible and let
            # its class/color carry the TP/FP/FN meaning.
            baseline_statuses[region_id] = (
                "unreviewed" if is_surface_comparison else region.status
            )
            support = value.get("evidence_support", {})
            confidence = value.get("prediction_confidence")
            confidence_text = (
                f"Best contributing connected-region model score is {100.0*float(confidence):.1f}%. "
                "This is a raw model score, not a calibrated correctness probability."
                if confidence is not None else
                "Model confidence is unavailable for this binary semantic output."
            )
            quality[region_id] = {
                "schema_version": "annotation_reprojection_prediction_diagnostic_v1",
                "verdict": region.status,
                "reason_text": [(
                    f"Model prediction projected onto {region.surface_area_m2*10000.0:.2f} cm² "
                    f"of surface from {int(support.get('supporting_camera_count', 0))} camera(s). "
                    + confidence_text
                )],
                "reason_codes": list(region.reason_codes),
                "measurements": {
                    "surface_area_m2": region.surface_area_m2,
                    "supporting_camera_count": int(support.get("supporting_camera_count", 0)),
                    "prediction_confidence": confidence,
                    "confidence_kind": value.get(
                        "confidence_kind", "unavailable_binary_semantic"
                    ),
                },
            }
        if not regions:
            raise ViewerDataError("prediction review contains no projected surface proposals")
        run_root = Path(str(document["run_root"])).resolve(strict=True)
        review_root = review_manifest.parent / "session"
        protected = [
            review_manifest, cells_path, mesh_obj,
            Path(str(document["camera_csv"])).resolve(strict=True),
            Path(str(document["predictions_jsonl"])).resolve(strict=True),
            mesh_root / "manifest.json",
            *display_mesh_inputs,
        ]
        confidence_input = document.get("confidence_input", {})
        if confidence_input.get("predictions_jsonl"):
            protected.append(
                Path(str(confidence_input["predictions_jsonl"])).resolve(strict=True)
            )
        return cls(
            repository_root=repository_root.resolve(strict=True),
            run_root=run_root, cameras=cameras, regions=regions, mesh=mesh,
            delta_root=run_root / "checkpoints" / "prediction_no_target_candidates",
            final_dataset_root=None, final_assignments={},
            baseline_statuses=baseline_statuses,
            quality_diagnostics=quality,
            class_catalog=tuple(document.get("class_catalog", [])),
            protected_inputs=protected,
            warnings=((
                "Surface comparison: yellow is GT-only, blue is prediction-only, and green is exact overlap."
                if is_surface_comparison else
                "Prediction inspection: no 3D-to-2D target reprojection or visibility filtering is active."
            ),),
            projection_integrity="verified_physical_injective_domain",
            review_mode=review_mode,
            review_root=review_root,
            prediction_review_path=review_manifest,
            analysis_mode=str(document.get("analysis_mode", "")),
            region_aliases=dict(document.get("region_aliases", {})),
            comparison_instances=dict(document.get("comparison_instances", {})),
            mesh_roles=dict(document.get("mesh_roles", {})),
        )

    @classmethod
    def load(
        cls,
        repository_root: Path,
        *,
        run_name: str = "development_projection_review_robust",
        run_manifest: Path | None = None,
        paths_file: Path | None = None,
        viewer_file: Path | None = None,
    ) -> "ViewerDataset":
        repository_root = repository_root.resolve(strict=True)
        paths_file = paths_file or repository_root / "configs" / "paths.local.yaml"
        paths = yaml.safe_load(paths_file.read_text(encoding="utf-8"))
        if not isinstance(paths, dict):
            raise ViewerDataError("paths.local.yaml must contain an object")
        required = ("camera_csv", "image_root", "mesh_obj", "run_root", "cache_root")
        missing = [name for name in required if not paths.get(name)]
        if missing:
            raise ViewerDataError(f"local paths are missing: {missing}")
        paths_file = paths_file.resolve(strict=True)
        camera_csv = _profile_path(paths_file, paths["camera_csv"], strict=True)
        image_root = _profile_path(paths_file, paths["image_root"], strict=True)
        mesh_obj = _profile_path(paths_file, paths["mesh_obj"], strict=True)
        configured_run_root = _profile_path(paths_file, paths["run_root"], strict=True)
        cache_root = _profile_path(paths_file, paths["cache_root"], strict=True)
        run_root = resolve_viewer_run_root(
            configured_run_root, run_name=run_name, run_manifest=run_manifest
        )
        filtered_root = run_root / "checkpoints" / "filtered_surface_evidence"
        delta_root, summary_path = _candidate_delta_root(run_root)
        if not filtered_root.is_dir():
            raise ViewerDataError("run lacks filtered surface evidence")

        images = _image_index(image_root)
        cameras = _load_cameras(camera_csv, image_root, images=images)
        mesh = _find_mesh_cache(cache_root, mesh_obj)
        regions: dict[str, PaintRegion] = {}
        protected_inputs: list[Path] = [paths_file, camera_csv, mesh_obj]
        warnings: list[str] = []
        for checkpoint in sorted(filtered_root.glob("*.json")):
            protected_inputs.append(checkpoint)
            for record in _payload(_read_json(checkpoint)).get("labels", []):
                label = record["label"]
                region_id = str(label["region_id"])
                if region_id in regions:
                    raise ViewerDataError(f"duplicate filtered paint region: {region_id}")
                faces = np.asarray(record.get("accepted_face_ids", []), dtype=np.uint32)
                if len(faces) and int(faces.max()) >= len(mesh.faces):
                    raise ViewerDataError(f"paint face ID exceeds mesh for {region_id}")
                polygon = np.asarray(label["normalized_vertices"], dtype=np.float64)
                if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
                    raise ViewerDataError(f"invalid continuous polygon for {region_id}")
                samples = record.get("surface_appearance_samples", [])
                if samples:
                    sample_faces = np.fromiter(
                        (int(item["face_id"]) for item in samples), dtype=np.int64,
                        count=len(samples),
                    )
                    barycentric = np.asarray(
                        [item["barycentric"] for item in samples], dtype=np.float64
                    )
                    triangles = np.asarray(mesh.positions[mesh.faces[sample_faces]], dtype=np.float64)
                    center_local = np.mean(
                        np.einsum("ni,nij->nj", barycentric, triangles), axis=0
                    )
                else:
                    bounds = np.asarray(record.get("world_bounds", []), dtype=np.float64)
                    if bounds.shape == (2, 3):
                        center_local = bounds.mean(axis=0) - mesh.origin_world
                    elif len(faces):
                        center_local = np.asarray(mesh.positions[mesh.faces[faces]], dtype=np.float64).mean(axis=(0, 1))
                    else:
                        center_local = np.zeros(3, dtype=np.float64)
                world_bounds = np.asarray(record.get("world_bounds", []), dtype=np.float64)
                if world_bounds.shape == (2, 3):
                    bounds_local = world_bounds-mesh.origin_world
                elif len(faces):
                    points = np.asarray(mesh.positions[mesh.faces[faces]], dtype=np.float64).reshape(-1, 3)
                    bounds_local = np.vstack((points.min(axis=0), points.max(axis=0)))
                else:
                    bounds_local = np.vstack((center_local, center_local))
                clusters = tuple({
                    key: value for key, value in cluster.items()
                    if key not in {"face_ids"}
                } for cluster in record.get("source_surface_clusters", []))
                components = tuple({
                    key: value for key, value in component.items()
                    if key not in {"mask_rle", "primitive_ids"}
                } for component in record.get("evidence_components", []))
                diagnostic_faces = sorted({
                    int(face_id)
                    for cluster in record.get("source_surface_clusters", [])
                    for face_id in cluster.get("face_ids", [])
                } | {
                    int(face_id)
                    for component in record.get("evidence_components", [])
                    for face_id in component.get("primitive_ids", [])
                })
                regions[region_id] = PaintRegion(
                    region_id=region_id,
                    class_id=int(label.get("class_id", 0)),
                    source_camera_id=str(label["source_camera_id"]),
                    normalized_polygon=polygon,
                    accepted_face_ids=faces,
                    status=str(record.get("filtered_status", record.get("status", "unknown"))),
                    reason_codes=tuple(str(item) for item in record.get("filtered_reason_codes", [])),
                    source_roundtrip_max_error_px=(
                        float(record["source_roundtrip_max_error_px"])
                        if record.get("source_roundtrip_max_error_px") is not None else None
                    ),
                    center_local=center_local,
                    bounds_local=bounds_local,
                    diagnostic_face_ids=np.asarray(diagnostic_faces, dtype=np.uint32),
                    source_metrics={
                        str(key): value for key, value in record.get("source_metrics", {}).items()
                    },
                    source_clusters=clusters,
                    evidence_components=components,
                    source_projection_domain={
                        str(key): value
                        for key, value in record.get("source_projection_domain", {}).items()
                    },
                    surface_appearance_samples=tuple(
                        dict(item) for item in samples if isinstance(item, dict)
                    ),
                )
        run_manifest_path = run_root / "run_manifest.json"
        run_document = _read_json(run_manifest_path)
        parent_run = run_document.get("parent_run")
        if not isinstance(parent_run, str) or not parent_run:
            raise ViewerDataError(f"robust run manifest has no parent run: {run_manifest_path}")
        parent_root = (configured_run_root / parent_run).resolve(strict=True)
        if parent_root.parent != configured_run_root:
            raise ViewerDataError(f"parent run escapes configured run root: {parent_run}")
        input_manifest_path = parent_root / "input_manifest.json"
        input_manifest = _read_json(input_manifest_path)
        uncalibrated = input_manifest.get("uncalibrated_source_labels", [])
        if uncalibrated:
            configured_mapping_root = paths.get("mapping_gt_root")
            if not configured_mapping_root:
                raise ViewerDataError(
                    "paths profile lacks mapping_gt_root required for uncalibrated source labels"
                )
            protected_inputs.extend(_add_uncalibrated_source_records(
                regions=regions,
                cameras=cameras,
                input_manifest=input_manifest,
                mapping_gt_root=_profile_path(
                    paths_file, configured_mapping_root, strict=True
                ),
                images=images,
            ))
        if not regions:
            raise ViewerDataError("filtered paint checkpoint contains no regions")
        legacy_region_ids = sorted(
            region.region_id
            for region in regions.values()
            if region.status != "source_only_uncalibrated_camera"
            and region.source_projection_domain.get("policy")
            != "physical_sensor_branch_with_injective_guard"
        )
        manifest_domain = run_document.get("projection_domain_contract", {})
        manifest_domain_verified = (
            isinstance(manifest_domain, dict)
            and manifest_domain.get("policy")
            == "physical_sensor_branch_with_injective_guard"
        )
        projection_integrity = (
            "legacy_distortion_unverified"
            if legacy_region_ids or not manifest_domain_verified
            else "verified_physical_injective_domain"
        )
        if legacy_region_ids or not manifest_domain_verified:
            warnings.append(
                f"legacy distortion-unverified source evidence affects "
                f"{len(legacy_region_ids)} region(s); accepted paint is diagnostic only"
            )
        protected_inputs.extend((
            run_manifest_path,
            input_manifest_path,
            filtered_root.parent / "filtered_surface_evidence.manifest.json",
            delta_root.parent / f"{delta_root.name}.manifest.json",
        ))
        if summary_path is not None:
            protected_inputs.append(summary_path)
        viewer_file = viewer_file or repository_root / "configs" / "viewer.local.yaml"
        final_dataset_root: Path | None = None
        final_assignments: dict[str, dict[str, Any]] = {}
        baseline_statuses: dict[str, str] = {}
        baseline_status_provenance: dict[str, dict[str, Any]] = {}
        quality_diagnostics: dict[str, dict[str, Any]] = {}
        final_visibility_records: tuple[dict[str, Any], ...] = ()
        spatial_restrictions: tuple[dict[str, Any], ...] = ()
        spatial_physical_overrides: tuple[dict[str, Any], ...] = ()
        spatial_settings: dict[str, Any] = {}
        source_learnability_root: Path | None = None
        if viewer_file.is_file():
            viewer_paths = yaml.safe_load(viewer_file.read_text(encoding="utf-8"))
            configured_dataset = viewer_paths.get("final_dataset_root") if isinstance(viewer_paths, dict) else None
            if configured_dataset:
                configured_root = _profile_path(
                    viewer_file.resolve(strict=True), configured_dataset, strict=False
                )
                manifest_candidates = (
                    configured_root / "metadata" / "approach3_learnability_dataset_manifest.json",
                    configured_root / "metadata" / "approach3_robust_dataset_manifest.json",
                )
                final_manifest_path = next(
                    (value for value in manifest_candidates if value.is_file()), None
                )
                if final_manifest_path is not None:
                    final_manifest_path = final_manifest_path.resolve(strict=True)
                    final_manifest = _read_json(final_manifest_path)
                    schema = final_manifest.get("schema_version")
                    if schema not in {
                        "approach3_robust_dataset_manifest_v1",
                        "approach3_robust_dataset_manifest_v2",
                        "approach3_learnability_dataset_manifest_v1",
                        "approach3_learnability_dataset_manifest_v2",
                        "approach3_learnability_dataset_manifest_v3",
                    }:
                        raise ViewerDataError(
                            f"unsupported final dataset manifest: {final_manifest_path}"
                        )
                    is_learnability = str(schema).startswith(
                        "approach3_learnability_dataset_manifest_"
                    )
                    expected_run = (
                        final_manifest.get("parent_run")
                        if is_learnability else final_manifest.get("run_name")
                    )
                    identity_matches = True
                    if is_learnability:
                        references = final_manifest.get("parent_references", {})
                        input_reference = references.get("input_manifest", {})
                        robust_reference = references.get("robust_summary", {})
                        robust_summary = run_root / "summary.json"
                        identity_matches = (
                            input_reference.get("sha256")
                            == hashlib.sha256(input_manifest_path.read_bytes()).hexdigest()
                            and robust_summary.is_file()
                            and robust_reference.get("sha256")
                            == hashlib.sha256(robust_summary.read_bytes()).hexdigest()
                        )
                        if robust_summary.is_file():
                            protected_inputs.append(robust_summary)
                    else:
                        identity_matches = (
                            final_manifest.get("input_identity")
                            == input_manifest.get("input_identity")
                        )
                    if expected_run != run_root.name:
                        warnings.append(
                            "configured final dataset belongs to another run; "
                            "the Final label layer is unavailable for this selection"
                        )
                    elif not identity_matches:
                        warnings.append(
                            "configured final dataset input identity differs from the selected "
                            "run; the Final label layer is unavailable"
                        )
                    else:
                        final_dataset_root = configured_root.resolve(strict=True)
                        final_assignments = {
                            str(item["camera_id"]): item
                            for item in final_manifest.get("assignments", [])
                        }
                        baseline_statuses = _source_baseline_statuses(
                            final_dataset_root, final_assignments.values(),
                            protected_inputs=protected_inputs,
                            provenance_out=baseline_status_provenance,
                        )
                        final_visibility_records = _final_visibility_records(
                            final_dataset_root, final_assignments.values()
                        )
                        (
                            spatial_restrictions,
                            spatial_physical_overrides,
                            spatial_settings,
                            source_learnability_root,
                        ) = _spatial_restrictions_from_export(
                            final_dataset_root, protected_inputs=protected_inputs
                        )
                        quality_diagnostics = {
                            region_id: {
                                "schema_version": "approach3_legacy_source_quality_v1",
                                "region_id": region_id,
                                "effective_instance_quality": (
                                    "lqsource" if baseline_statuses[region_id]
                                    == "low_quality_source" else
                                    "needs_review" if baseline_statuses[region_id]
                                    == "needs_review" else "hq"
                                ),
                                "source_observation_quality": baseline_statuses[region_id],
                                "reason_codes": sorted({
                                    str(code)
                                    for item in provenance.get("source_assignments", [])
                                    for code in item.get("source_learnability", {}).get(
                                        "reason_codes", []
                                    )
                                }),
                                "reason_text": [],
                                "source_learnability": next((
                                    item["source_learnability"]
                                    for item in provenance.get("source_assignments", [])
                                    if isinstance(item.get("source_learnability"), dict)
                                ), {}),
                            }
                            for region_id, provenance in baseline_status_provenance.items()
                            if any(
                                isinstance(item.get("source_learnability"), dict)
                                for item in provenance.get("source_assignments", [])
                            )
                        }
                        if schema == "approach3_learnability_dataset_manifest_v3":
                            quality_relative = final_manifest.get("quality_diagnostics", {}).get(
                                "instance_quality_json",
                                "metadata/container/instance_quality.json",
                            )
                            quality_path = final_dataset_root / quality_relative
                            baseline_statuses, quality_diagnostics = _effective_quality_statuses(
                                quality_path,
                                protected_inputs=protected_inputs,
                            )
                            baseline_status_provenance = {
                                region_id: {
                                    "baseline_status": baseline_statuses[region_id],
                                    "quality_diagnostic": quality_diagnostics[region_id],
                                    "source_assignments": [],
                                }
                                for region_id in baseline_statuses
                            }
                    protected_inputs.append(final_manifest_path)
                else:
                    warnings.append(
                        f"final export is not available yet under: {configured_root / 'metadata'}"
                    )
            protected_inputs.append(viewer_file)
        class_ids = {region.class_id for region in regions.values()} or {0}
        return cls(
            repository_root=repository_root,
            run_root=run_root,
            cameras=cameras,
            regions=regions,
            mesh=mesh,
            delta_root=delta_root,
            final_dataset_root=final_dataset_root,
            final_assignments=final_assignments,
            baseline_statuses=baseline_statuses,
            baseline_status_provenance=baseline_status_provenance,
            quality_diagnostics=quality_diagnostics,
            class_catalog=_class_catalog(repository_root, class_ids),
            protected_inputs=protected_inputs,
            final_visibility_records=final_visibility_records,
            spatial_restrictions=spatial_restrictions,
            spatial_physical_overrides=spatial_physical_overrides,
            spatial_settings=spatial_settings,
            source_learnability_root=source_learnability_root,
            warnings=warnings,
            projection_integrity=projection_integrity,
        )

    @classmethod
    def load_selected_manifest(
        cls,
        repository_root: Path,
        run_manifest: Path,
        *,
        fallback_paths_file: Path | None = None,
        fallback_viewer_file: Path | None = None,
    ) -> "ViewerDataset":
        paths_file, viewer_file = discover_viewer_project_files(
            repository_root,
            run_manifest,
            fallback_paths_file=fallback_paths_file,
            fallback_viewer_file=fallback_viewer_file,
        )
        return cls.load(
            repository_root,
            run_manifest=run_manifest,
            paths_file=paths_file,
            viewer_file=viewer_file,
        )

    def assert_inputs_unchanged(self) -> None:
        changed = []
        for identity in self._protected_identity:
            stat = identity.path.stat()
            if stat.st_size != identity.size or stat.st_mtime_ns != identity.mtime_ns:
                changed.append(str(identity.path))
        if changed:
            raise ViewerDataError(f"viewer input changed while open: {changed}")

    def delta(self, camera_id: str) -> dict[str, Any]:
        if self.review_mode == "prediction_inspection":
            return {
                "camera_id": camera_id,
                "alignment": {"status": "trusted_input"},
                "candidates": [],
            }
        camera = self.cameras.get(camera_id)
        if camera is not None and not camera.calibrated:
            return {
                "camera_id": camera_id,
                "alignment": {"status": "unavailable_uncalibrated"},
                "candidates": [],
            }
        cached = self._delta_cache.get(camera_id)
        if cached is not None:
            return cached
        path = self.delta_root / f"{camera_id}.json"
        value = _payload(_read_json(path))
        if value.get("camera_id") != camera_id:
            raise ViewerDataError(f"candidate checkpoint identity mismatch: {path}")
        self._delta_cache[camera_id] = value
        return value

    def corrected_camera(self, camera_id: str) -> ViewerCamera:
        camera = self.cameras[camera_id]
        if not camera.calibrated:
            return camera
        alignment = self.delta(camera_id).get("alignment", {})
        if alignment.get("status") != "corrected_high_confidence":
            return camera
        correction = np.asarray(alignment.get("correction_matrix"), dtype=np.float64)
        if correction.shape != (4, 4):
            raise ViewerDataError(f"invalid alignment correction for {camera_id}")
        return replace(
            camera,
            world_to_camera_rotation=correction[:3, :3] @ camera.world_to_camera_rotation,
        )

    def target_masks(self, camera_id: str) -> tuple[TargetMask, ...]:
        masks: list[TargetMask] = []
        for candidate in self.delta(camera_id).get("candidates", []):
            region_id = str(candidate["region_id"])
            for component in candidate.get("components", []):
                document = component.get("mask_rle")
                if not isinstance(document, dict):
                    continue
                decision = component.get("decision", {})
                masks.append(TargetMask(
                    region_id=region_id,
                    component_id=int(component.get("component_id", 0)),
                    status=str(decision.get("status", "unknown")),
                    reason_codes=tuple(str(item) for item in decision.get("reason_codes", [])),
                    mask_document=document,
                    geometry_metrics={
                        str(key): float(value)
                        for key, value in decision.get("geometry_metrics", {}).items()
                    },
                    appearance_metrics={
                        str(key): float(value)
                        for key, value in decision.get("appearance_metrics", {}).items()
                    },
                    score=(float(decision["score"]) if decision.get("score") is not None else None),
                    spatial_correspondence={
                        str(key): value for key, value in component.get("spatial_correspondence", {}).items()
                    },
                ))
        return tuple(masks)

    def source_spatial_restriction(self, region_id: str) -> dict[str, Any] | None:
        """Lazily evaluate a GT polygon without changing the source label.

        Source suggestions are reviewer aids only.  They use the same spatial
        policy but never become effective until an append-only review decision
        explicitly accepts the proposal.
        """

        from .spatial_restrictions import (
            SpatialRestrictionError,
            source_restriction_proposal,
        )

        if region_id in self._source_spatial_restriction_cache:
            value = self._source_spatial_restriction_cache[region_id]
            return dict(value) if value is not None else None
        region = self.regions.get(region_id)
        camera = self.cameras.get(region.source_camera_id) if region is not None else None
        if (
            region is None
            or camera is None
            or camera.image_path is None
            or not self.spatial_settings.get("spatial_quality")
        ):
            self._source_spatial_restriction_cache[region_id] = None
            return None
        reference: dict[str, Any] = {}
        if self.source_learnability_root is not None:
            path = self.source_learnability_root / f"{region_id}.json"
            if path.is_file():
                value = _payload(_read_json(path))
                reference = dict(value.get("metrics", {}))
                identity = FileIdentity(path, path.stat().st_size, path.stat().st_mtime_ns)
                if identity not in self._protected_identity:
                    self._protected_identity += (identity,)
        if not reference:
            self._source_spatial_restriction_cache[region_id] = None
            return None
        try:
            proposal = source_restriction_proposal(
                region_id=region_id,
                camera_id=region.source_camera_id,
                normalized_polygon=region.normalized_polygon,
                image_path=camera.image_path,
                image_size=(camera.width, camera.height),
                source_reference=reference,
                settings=self.spatial_settings,
            )
        except (OSError, SpatialRestrictionError, ValueError):
            proposal = None
        self._source_spatial_restriction_cache[region_id] = proposal
        return dict(proposal) if proposal is not None else None

    def spatial_restriction_proposals(
        self, region_ids: Iterable[str], camera_id: str
    ) -> tuple[dict[str, Any], ...]:
        selected = set(map(str, region_ids))
        values = [
            dict(item) for item in self.spatial_restrictions
            if str(item.get("region_id")) in selected
            and str(item.get("camera_id")) == str(camera_id)
        ]
        for region_id in sorted(selected):
            region = self.regions.get(region_id)
            if region is None or region.source_camera_id != camera_id:
                continue
            proposal = self.source_spatial_restriction(region_id)
            if proposal is not None:
                values.append(proposal)
        return tuple(sorted(values, key=lambda value: value["proposal_id"]))

    def source_regions(self, camera_id: str) -> tuple[PaintRegion, ...]:
        return tuple(
            region for region in self.regions.values()
            if region.source_camera_id == camera_id
        )

    def inspect_surface(
        self,
        point_local: np.ndarray,
        *,
        face_id: int | None,
        radius_m: float,
    ) -> tuple[SurfaceInspectionMatch, ...]:
        point = np.asarray(point_local, dtype=np.float64).reshape(3)
        exact_accepted = self._accepted_face_index.get(int(face_id), set()) if face_id is not None else set()
        exact_diagnostic = self._diagnostic_face_index.get(int(face_id), set()) if face_id is not None else set()
        result: list[SurfaceInspectionMatch] = []
        for region in self.regions.values():
            low, high = region.bounds_local
            nearest = np.clip(point, low, high)
            bounds_distance = float(np.linalg.norm(point-nearest))
            if region.region_id in exact_accepted:
                relation, exact, distance = "accepted_paint_face", True, 0.0
            elif region.region_id in exact_diagnostic:
                relation, exact, distance = "filtered_or_diagnostic_face", True, 0.0
            elif bounds_distance <= radius_m:
                face_ids = np.unique(np.concatenate((
                    region.accepted_face_ids, region.diagnostic_face_ids,
                )))
                if len(face_ids):
                    triangles = self.mesh.positions[self.mesh.faces[face_ids]]
                    distance = _minimum_surface_distance(point, triangles)
                else:
                    distance = bounds_distance
                if distance > radius_m:
                    continue
                relation, exact = (
                    "nearby_accepted_paint" if len(region.accepted_face_ids) else "nearby_filtered_or_ambiguous"
                ), False
            else:
                continue
            result.append(SurfaceInspectionMatch(
                region_id=region.region_id, relation=relation,
                distance_m=distance, exact_face=exact,
            ))
        return tuple(sorted(
            result,
            key=lambda item: (
                not item.exact_face,
                "filtered" not in item.relation and "ambiguous" not in item.relation,
                item.distance_m,
                item.region_id,
            ),
        ))

    def display_labels(self, camera_id: str) -> FinalLabelSet:
        """Read every label written by the selected export, including review queues."""

        assignment = self.final_assignments.get(camera_id)
        if self.final_dataset_root is None or assignment is None:
            return FinalLabelSet(camera_id, "not_exported", (), None)
        role = str(assignment.get("assignment", "unknown"))
        metadata_path = self.final_dataset_root / assignment["metadata_file"]
        label_path = self.final_dataset_root / assignment["label_file"]
        metadata = _read_json(metadata_path)
        lines = label_path.read_text(encoding="utf-8").splitlines()
        labels: list[FinalLabel] = []
        for record in metadata.get("label_rows", []):
            row_index = int(record["row_index"])
            if row_index < 0 or row_index >= len(lines):
                raise ViewerDataError(f"final label row is missing: {label_path}:{row_index+1}")
            fields = lines[row_index].split()
            if len(fields) < 7 or (len(fields)-1) % 2:
                raise ViewerDataError(f"invalid final YOLO polygon: {label_path}:{row_index+1}")
            coordinates = np.asarray([float(value) for value in fields[1:]], dtype=np.float64).reshape(-1, 2)
            if np.any(coordinates < 0.0) or np.any(coordinates > 1.0):
                raise ViewerDataError(f"final YOLO coordinate outside [0,1]: {label_path}:{row_index+1}")
            labels.append(FinalLabel(
                region_id=str(record["region_id"]),
                class_id=int(fields[0]), row_index=row_index,
                normalized_vertices=coordinates,
                visibility_basis=str(record.get("visibility_basis", "unknown")),
                visibility_kind=(
                    label_visibility_kind(record) or "needs_review_projection"
                ),
                decision_status=str(record.get("decision", {}).get("status", "source")),
                assignment=role,
                component_id=(
                    int(record["component_id"])
                    if record.get("component_id") is not None else None
                ),
            ))
        return FinalLabelSet(camera_id, f"dataset_{role}", tuple(labels), label_path)

    def final_labels(self, camera_id: str) -> FinalLabelSet:
        assignment = self.final_assignments.get(camera_id)
        role = str(assignment.get("assignment", "unknown")) if assignment else "unknown"
        # Review/provisional rows remain inspectable through display_labels(),
        # but cannot silently enter the canonical final-label/export path.
        if role != "main":
            return FinalLabelSet(camera_id, f"{role}_not_final", (), None)
        labels = self.display_labels(camera_id)
        return FinalLabelSet(camera_id, "final_main", labels.labels, labels.label_file)
