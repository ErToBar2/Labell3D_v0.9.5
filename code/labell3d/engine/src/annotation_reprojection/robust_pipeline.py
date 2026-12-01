from __future__ import annotations

import copy
import json
import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .checkpoints import CheckpointStore
from .camera import PROJECTION_DOMAIN_CONTRACT
from .config import LoadedConfiguration, repository_root
from .correspondence import ImageFeatureCache, CorrespondenceReferenceBank, spatial_correspondence
from .scheduler import DeterministicProcessScheduler, ScheduledItem
from .resource_governor import automatic_limits, detect_hardware
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .implicit_union import exact_implicit_overlap_aliases
from .inputs import load_cameras, load_polygon_labels
from .mesh_cache import MeshCache
from .meshlet_renderer import MeshletGBufferRenderer
from .meshlets import MeshletCache
from .policy import evaluate_candidate
from .progress import ProgressReporter, SingleRunLock
from .robust_alignment import StructuralEdgeAlignmentProvider, apply_angular_correction
from .robust_surface import filter_source_record, load_parent_source_records, validate_frozen_parent
from .rle import decode_binary_mask
from .trajectory import build_trajectory_index, find_temporal_holes

# Sampling and execution defaults.
ROBUST_PIPELINE_PARAM_RUN_INTEGER_LIMIT = 8
ROBUST_PIPELINE_PARAM_AUDIT_DEFAULT = 999
ROBUST_PIPELINE_PARAM_AUDIT_INTEGER_LIMIT = 999


# Sampling and execution defaults.
ROBUST_PIPELINE_PARAM_AUDIT_UNCALIBRATED_SOURCE_POLICY = 'error'


# Module parameters. Explicit configuration overrides take precedence.
ROBUST_PIPELINE_DEFAULT_SCORE = 0.0
ROBUST_PIPELINE_DEFAULT_CONNECTIVITY = 8
ROBUST_PIPELINE_DEFAULT_VISIBLE_PIXELS = 0
ROBUST_PIPELINE_ROBUST_CAMERA_PAYLOAD_FLOAT_RECORD_GET_CLUSTER_SELECTION_METRICS_GET_TOP_WEIGHTED_SUPPORT_ = 0.95
ROBUST_PIPELINE_ROBUST_CAMERA_PAYLOAD_GROUP_SIZES_COMPONENT_INDEX_THRESHOLD = 16
ROBUST_PIPELINE_DEFAULT_COVERAGE_PIXELS = 0
ROBUST_PIPELINE_AUDIT_LEN_OFFSETS_THRESHOLD = 4
ROBUST_PIPELINE_AUDIT_MIN_VALUE_FOR_VALUE_IN_OFFSETS_IF_VALUE_0_DEFAULT_999_THRESHOLD = 2
ROBUST_PIPELINE_DEFAULT_TOP_WEIGHTED_SUPPORT_SHARE = 0.0
ROBUST_PIPELINE_AUDIT_FLOAT_NEIGHBOR_GET_BORDER_CLEARANCE_PX_1000000000_0_THRESHOLD = 0.05
ROBUST_PIPELINE_AUDIT_MAX_VALUE_FOR_VALUE_IN_OFFSETS_IF_VALUE_0_DEFAULT_999_THRESHOLD = 2
ROBUST_PIPELINE_DEFAULT_BORDER_CLEARANCE_PX = 1000000000.0
ROBUST_PIPELINE_DEFAULT_BBOX_MIN_X = 0
ROBUST_PIPELINE_DEFAULT_BBOX_MIN_Y = 0
ROBUST_PIPELINE_DEFAULT_BBOX_MAX_X = 0
ROBUST_PIPELINE_DEFAULT_BBOX_MAX_Y = 0



class RobustPipelineError(RuntimeError):
    pass


def load_robustness_configuration(path: Path | None = None) -> dict[str, Any]:
    selected = path or repository_root() / "configs" / "robustness.yaml"
    value = yaml.safe_load(selected.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != "approach3_robustness_config_v1":
        raise RobustPipelineError(f"invalid robustness configuration: {selected}")
    return value


def _mesh_cache(configuration: LoadedConfiguration) -> MeshCache:
    values = sorted(configuration.paths.cache_root.glob("mesh_*"))
    if len(values) != 1:
        raise RobustPipelineError(f"expected one mesh cache, found {len(values)}")
    return MeshCache.open(values[0])


def _meshlets(mesh: MeshCache) -> MeshletCache:
    values = sorted(mesh.root.glob("meshlets_*"))
    if len(values) != 1:
        raise RobustPipelineError(f"expected one meshlet cache, found {len(values)}")
    return MeshletCache.open(values[0])


def _manifest_hash(path: Path) -> str:
    if not path.is_file():
        raise RobustPipelineError(f"required parent manifest is missing: {path}")
    return sha256_file(path)


def _decision_dict(status: str, reasons: list[str], *, geometry: dict[str, Any] | None = None,
                   appearance: dict[str, Any] | None = None, score: float = ROBUST_PIPELINE_DEFAULT_SCORE) -> dict[str, Any]:
    return {
        "status": status,
        "reason_codes": sorted(set(reasons)),
        "geometry_metrics": geometry or {},
        "appearance_metrics": appearance or {},
        "score": float(score),
    }


def _fragment_groups(components: list[dict[str, Any]], maximum_gap: int) -> list[list[int]]:
    masks: list[tuple[np.ndarray, int, int]] = []
    for item in components:
        document = item["mask_rle"]
        roi = document.get("roi")
        if roi is None:
            masks.append((decode_binary_mask(document), 0, 0))
        else:
            x, y, width, height = (int(value) for value in roi)
            local = {**document, "size": [height, width]}; local.pop("roi", None)
            masks.append((decode_binary_mask(local), x, y))
    if not masks:
        return []
    x0 = min(value[1] for value in masks)
    y0 = min(value[2] for value in masks)
    x1 = max(value[1] + value[0].shape[1] for value in masks)
    y1 = max(value[2] + value[0].shape[0] for value in masks)
    union = np.zeros((y1-y0, x1-x0), dtype=np.uint8)
    for mask, x, y in masks:
        union[y-y0:y-y0+mask.shape[0], x-x0:x-x0+mask.shape[1]] |= mask
    radius = (maximum_gap + 1) // 2
    kernel = np.ones((2 * radius + 1,) * 2, dtype=np.uint8)
    connected = cv2.dilate(union, kernel) if maximum_gap else union
    _, labels = cv2.connectedComponents(connected, connectivity=ROBUST_PIPELINE_DEFAULT_CONNECTIVITY)
    groups_by_label: dict[int, list[int]] = defaultdict(list)
    for index, (mask, x, y) in enumerate(masks):
        ys, xs = np.nonzero(mask)
        if not len(xs):
            groups_by_label[-index-1].append(index)
            continue
        label_values = labels[ys + y-y0, xs + x-x0]
        label_id = int(np.bincount(label_values).argmax())
        groups_by_label[label_id].append(index)
    return [sorted(value) for _, value in sorted(groups_by_label.items())]


def _robust_camera_payload(path_text: str, context: dict[str, Any]) -> dict[str, Any]:
    path = Path(path_text)
    payload = json.loads(path.read_text(encoding="utf-8"))["payload"]
    camera_id = payload["camera_id"]
    camera_map, alignments = context["camera_map"], context["alignments"]
    evidence_by_region, source_cameras = context["evidence_by_region"], context["source_cameras"]
    holes_by_camera, settings = context["holes_by_camera"], context["settings"]
    decision_policy, decision_policy_sha256 = context["decision_policy"], context["decision_policy_sha256"]
    previous_delta_root = Path(context["previous_delta_root"])
    mesh, cache = context["mesh"], context["cache"]
    previous_path = previous_delta_root / f"{camera_id}.json"
    previous_payload = (
        json.loads(previous_path.read_text(encoding="utf-8"))["payload"]
        if previous_path.is_file()
        else {"candidates": []}
    )
    previous_candidates = {
        item["region_id"]: item
        for item in previous_payload.get("candidates", [])
        if item.get("components")
    }
    target_camera = RobustProjectionPipeline._corrected_camera(camera_map[camera_id], alignments[camera_id])
    target_features = None
    output_candidates: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    accepted_count = 0
    for candidate in payload.get("candidates", []):
        region_id = candidate["region_id"]
        components = candidate.get("components", [])
        source_records = evidence_by_region.get(region_id, [])
        source_ambiguous = bool(source_records) and not any(record.get("accepted_face_ids") for record in source_records)
        source_pruned = any(
            "source_surface_cluster_pruned" in record.get("filtered_reason_codes", [])
            and float(record.get("cluster_selection_metrics", {}).get("top_weighted_support_share", ROBUST_PIPELINE_DEFAULT_TOP_WEIGHTED_SUPPORT_SHARE)) < ROBUST_PIPELINE_ROBUST_CAMERA_PAYLOAD_FLOAT_RECORD_GET_CLUSTER_SELECTION_METRICS_GET_TOP_WEIGHTED_SUPPORT_
            for record in source_records
        )
        if candidate.get("capture_status") != "captured" or not components:
            output_candidates.append({
                "region_id": region_id, "capture_status": candidate.get("capture_status"),
                "logical_visible_pixels": int(candidate.get("coverage_pixels", ROBUST_PIPELINE_DEFAULT_COVERAGE_PIXELS)), "components": [],
            })
            continue
        groups = _fragment_groups(components, int(settings["fragmentation"]["maximum_non_occluding_gap_pixels"]))
        logical_pixels = {member: sum(int(components[value]["geometry_metrics"].get("visible_pixels", ROBUST_PIPELINE_DEFAULT_VISIBLE_PIXELS)) for value in group) for group in groups for member in group}
        group_sizes = {member: len(group) for group in groups for member in group}
        component_records: list[dict[str, Any]] = []
        for component_index, component in enumerate(components):
            geometry = copy.deepcopy(component["geometry_metrics"])
            component_pixels = float(geometry.get("visible_pixels", ROBUST_PIPELINE_DEFAULT_VISIBLE_PIXELS))
            geometry["component_visible_pixels"] = component_pixels
            geometry["logical_visible_pixels"] = logical_pixels[component_index]
            # Every emitted YOLO component must independently meet
            # the 500 px learnability floor.  A cloud of tiny
            # fragments cannot borrow area from its neighbours.
            geometry["visible_pixels"] = component_pixels
            base = evaluate_candidate(
                geometry, component["appearance_metrics"], decision_policy
            )
            # Hard trainability gates always win.  Source or
            # correspondence uncertainty must never promote a
            # sub-500-pixel or unlearnably slender component.
            if base.status not in {"accepted", "ambiguous"}:
                decision = _decision_dict(
                    base.status,
                    list(base.reason_codes),
                    geometry=base.geometry_metrics,
                    appearance=base.appearance_metrics,
                    score=base.score,
                )
                correspondence = {
                    "status": "not_run_hard_filter_rejected",
                    "reason_codes": list(base.reason_codes),
                    "metrics": {},
                }
            elif source_ambiguous:
                decision = _decision_dict("reject_source_surface", ["ambiguous_source_surface"], geometry=geometry, appearance=component["appearance_metrics"])
                correspondence = {"status": "not_run", "reason_codes": ["ambiguous_source_surface"], "metrics": {}}
            elif group_sizes[component_index] > ROBUST_PIPELINE_ROBUST_CAMERA_PAYLOAD_GROUP_SIZES_COMPONENT_INDEX_THRESHOLD:
                decision = _decision_dict(
                    "ambiguous", ["excessive_fragmentation_requires_secondary_processing"],
                    geometry=geometry, appearance=component["appearance_metrics"],
                )
                correspondence = {
                    "status": "deferred_fragmentation_secondary_processing",
                    "reason_codes": ["excessive_fragmentation_requires_secondary_processing"],
                    "metrics": {"fragment_count": group_sizes[component_index]},
                }
            elif not source_pruned and region_id in previous_candidates:
                previous_component = next(
                    (
                        value
                        for value in previous_candidates[region_id].get(
                            "components", []
                        )
                        if value.get("component_id")
                        == component.get("component_id")
                    ),
                    None,
                )
                if previous_component is None:
                    decision = _decision_dict(
                        "ambiguous",
                        ["previous_correspondence_record_missing"],
                        geometry=geometry,
                        appearance=component["appearance_metrics"],
                    )
                    correspondence = {
                        "status": "unresolved",
                        "reason_codes": [
                            "previous_correspondence_record_missing"
                        ],
                        "metrics": {},
                    }
                else:
                    decision = copy.deepcopy(previous_component["decision"])
                    decision["geometry_metrics"] = geometry
                    correspondence = copy.deepcopy(
                        previous_component.get(
                            "spatial_correspondence",
                            {
                                "status": "unresolved",
                                "reason_codes": [
                                    "previous_correspondence_record_missing"
                                ],
                                "metrics": {},
                            },
                        )
                    )
                    if decision["status"] == "accepted":
                        accepted_count += 1
            elif base.status in {"accepted", "ambiguous"}:
                if target_features is None:
                    target_features = cache.get(target_camera)
                checks = []
                for source_record in source_records:
                    if (
                        not source_record.get("accepted_face_ids")
                        or not source_record.get("surface_appearance_samples")
                        or source_record.get("filtered_status")
                        == "ambiguous_source_surface"
                    ):
                        continue
                    source_camera = camera_map[source_record["source_camera_id"]]
                    checks.append(spatial_correspondence(
                        samples=() if context.get("reference_bank") else source_record["surface_appearance_samples"],
                        source_camera=source_camera, target_camera=target_camera,
                        target_mask_rle=component["mask_rle"], mesh=mesh, cache=cache,
                        settings=settings["correspondence"],
                        captured_appearance=component["appearance_metrics"],
                        target_features=target_features,
                        prepared_reference=(context["reference_bank"].get(source_record["label"]["region_id"]) if context.get("reference_bank") else None),
                    ))
                verified = [value for value in checks if value["status"] == "verified"]
                rejected = [value for value in checks if value["status"] == "rejected"]
                correspondence = verified[0] if verified else rejected[0] if rejected else (checks[0] if checks else {"status": "unresolved", "reason_codes": ["insufficient_correspondence_support"], "metrics": {"sample_count": 0}})
                if correspondence["status"] == "verified":
                    reasons = (
                        ["source_cluster_pruned_correspondence_verified"]
                        if source_pruned
                        else []
                    )
                    decision = _decision_dict("accepted", reasons, geometry=geometry, appearance={**component["appearance_metrics"], **correspondence["metrics"]}, score=base.score)
                    accepted_count += 1
                elif correspondence["status"] == "rejected":
                    decision = _decision_dict("reject_appearance", correspondence["reason_codes"], geometry=geometry, appearance={**component["appearance_metrics"], **correspondence["metrics"]})
                else:
                    decision = _decision_dict("ambiguous", correspondence["reason_codes"], geometry=geometry, appearance=component["appearance_metrics"])
            record = {
                "component_id": component["component_id"], "mask_rle": component["mask_rle"],
                "decision": decision, "spatial_correspondence": correspondence,
                "logical_fragment_group_pixels": logical_pixels[component_index],
                "parent_component_sha256": canonical_json_sha256(component),
            }
            component_records.append(record)
            if decision["status"] == "ambiguous":
                unresolved.append({"region_id": region_id, "component_id": component["component_id"], "reason_codes": decision["reason_codes"]})
        output_candidates.append({
            "region_id": region_id, "capture_status": candidate["capture_status"],
            "logical_visible_pixels": int(candidate.get("coverage_pixels", ROBUST_PIPELINE_DEFAULT_COVERAGE_PIXELS)),
            "components": component_records,
        })
    for hole in holes_by_camera.get(camera_id, []):
        resolution = hole.get("non_alignment_resolution")
        needs_secondary = bool(
            hole["alignment_trigger"]
            or resolution == "fragmentation_secondary_processing"
        )
        reason = (
            "alignment_unresolved"
            if hole["alignment_trigger"] and alignments[camera_id]["status"] != "corrected_high_confidence"
            else "temporally_recovered_exact_projection_pending"
            if hole["alignment_trigger"]
            else resolution or "temporal_visibility_conflict"
        )
        if needs_secondary:
            unresolved.append({"region_id": hole["region_id"], "component_id": None,
                               "reason_codes": [reason]})
        output_candidates.append({
            "region_id": hole["region_id"], "capture_status": "temporal_hole",
            "logical_visible_pixels": hole["focal_visible_pixels"], "components": [],
            "temporal_audit": hole, "deterministic_resolution": reason,
        })
    has_source = camera_id in {value for values in source_cameras.values() for value in values}
    if unresolved:
        camera_status = "needs_review"
    elif accepted_count or has_source:
        camera_status = "main_eligible"
    else:
        camera_status = "excluded_no_verified_label"
    delta = {
        "schema_version": "approach3_candidate_delta_v4",
        "camera_id": camera_id, "image_name": payload.get("image_name"),
        "parent_candidate_sha256": sha256_file(path),
        "decision_policy_sha256": decision_policy_sha256,
        "alignment": alignments[camera_id], "camera_status": camera_status,
        "accepted_component_count": accepted_count,
        "unresolved_meaningful_components": unresolved,
        "candidates": output_candidates,
    }
    return delta

def _compact_robust_evidence(evidence: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    # Workers read exact sample arrays from the immutable reference bank. Avoid
    # copying full source masks/face lists/sample dictionaries into every process.
    records = {}
    for values in evidence.values():
        for record in values:
            rid = record["label"]["region_id"]
            if rid not in records:
                records[rid] = {
                    "label": {"region_id": rid}, "source_camera_id": record["source_camera_id"],
                    "accepted_face_ids": bool(record.get("accepted_face_ids")),
                    "surface_appearance_samples": bool(record.get("surface_appearance_samples")),
                    "filtered_status": record.get("filtered_status"),
                    "filtered_reason_codes": record.get("filtered_reason_codes", []),
                    "cluster_selection_metrics": {"top_weighted_support_share": record.get("cluster_selection_metrics", {}).get("top_weighted_support_share", ROBUST_PIPELINE_DEFAULT_TOP_WEIGHTED_SUPPORT_SHARE)},
                }
    return {key: [records[r["label"]["region_id"]] for r in values] for key, values in evidence.items()}


_ROBUST_WORKER_CONTEXT: dict[str, Any] | None = None


def _initialize_robust_worker(context: dict[str, Any]) -> None:
    global _ROBUST_WORKER_CONTEXT
    cv2.setNumThreads(1)
    loaded = dict(context)
    loaded["mesh"] = MeshCache.open(Path(context["mesh_root"]))
    loaded["cache"] = ImageFeatureCache(maximum_images=1)
    loaded["reference_bank"] = CorrespondenceReferenceBank(Path(context["reference_bank_root"]))
    _ROBUST_WORKER_CONTEXT = loaded


def _process_robust_camera(path_text: str) -> dict[str, Any]:
    if _ROBUST_WORKER_CONTEXT is None:
        raise RuntimeError("Robust correspondence worker was not initialized")
    return _robust_camera_payload(path_text, _ROBUST_WORKER_CONTEXT)


class RobustProjectionPipeline:
    def __init__(self, configuration: LoadedConfiguration, *, parent_run: str,
                 run_name: str, robustness_file: Path | None = None,
                 policy_file: Path | None = None):
        self.configuration = configuration
        self.parent_run = parent_run
        self.run_name = run_name
        self.parent_root = configuration.paths.run_root / parent_run
        self.run_root = configuration.paths.validate_write_target(configuration.paths.run_root / run_name)
        self.settings = load_robustness_configuration(robustness_file)
        selected_policy = policy_file or repository_root() / "configs" / "review_policy_hardened_500px.yaml"
        self.policy = yaml.safe_load(selected_policy.read_text(encoding="utf-8"))
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.progress = ProgressReporter(self.run_root / "pipeline_state.json")
        self.lock = SingleRunLock(self.run_root / ".run.lock")

    def _identity(self) -> str:
        return canonical_json_sha256({
            "schema_version": "approach3_robust_run_identity_v1",
            "parent_run": self.parent_run,
            "run_name": self.run_name,
            "parent_input": _manifest_hash(self.parent_root / "input_manifest.json"),
            "parent_surface": _manifest_hash(self.parent_root / "checkpoints" / "implicit_surface_evidence.manifest.json"),
            "parent_candidates": _manifest_hash(self.parent_root / "checkpoints" / "candidate_store.manifest.json"),
            "labell3d_clean_aliases": _manifest_hash(self.parent_root / "labell3d_clean_surface_overlap_groups.json") if (self.parent_root / "labell3d_clean_surface_overlap_groups.json").exists() else None,
            "robustness": self.settings,
            "policy": self.policy,
        })

    def _load_filtered_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for path in sorted((self.run_root / "checkpoints" / "filtered_surface_evidence").glob("*.json")):
            records.extend(json.loads(path.read_text(encoding="utf-8"))["payload"]["labels"])
        return sorted(records, key=lambda value: value["label"]["region_id"])

    def audit(self) -> Path:
        mesh = _mesh_cache(self.configuration)
        identity = self._identity()
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
        cameras = load_cameras(self.configuration.paths.camera_csv, self.configuration.paths.image_root)
        camera_map = {camera.camera_id.casefold(): camera for camera in cameras}
        integrity = validate_frozen_parent(
            self.parent_root,
            mapping_gt_root=self.configuration.paths.mapping_gt_root,
            camera_csv=self.configuration.paths.camera_csv,
            mesh_obj=self.configuration.paths.mesh_obj,
            mesh=mesh,
            cameras=camera_map,
            maximum_roundtrip_error_px=float(
                self.configuration.pipeline["source_surface"]["maximum_roundtrip_error_px"]
            ),
        )
        labels = load_polygon_labels(
            self.configuration.paths.mapping_gt_root,
            {key: (value.width, value.height) for key, value in camera_map.items()},
            class_ids=(0,), label_enlargement_factor=1.0,
            skip_uncalibrated_camera_labels=(
                self.configuration.pipeline.get("uncalibrated_source_policy", ROBUST_PIPELINE_PARAM_AUDIT_UNCALIBRATED_SOURCE_POLICY)
                == "record_and_skip"
            ),
        )
        label_map = {label.region_id: label for label in labels}

        parent_paths = sorted((self.parent_root / "checkpoints" / "implicit_surface_evidence").glob("*.json"))
        changed_regions: list[str] = []
        ambiguous_regions: list[str] = []
        completed = 0
        for path in parent_paths:
            existing = store.read_unit("filtered_surface_evidence", path.stem)
            if existing is None:
                parent = json.loads(path.read_text(encoding="utf-8"))
                filtered = []
                for record in parent["payload"].get("labels", []):
                    result = filter_source_record(record, mesh, self.settings["source_clusters"])
                    filtered.append(result.record)
                    if result.changed:
                        changed_regions.append(result.record["label"]["region_id"])
                    if result.record["filtered_status"] == "ambiguous_source_surface":
                        ambiguous_regions.append(result.record["label"]["region_id"])
                store.write_unit("filtered_surface_evidence", path.stem, {
                    "schema_version": "approach3_filtered_surface_evidence_v3",
                    "parent_unit": path.name, "parent_sha256": sha256_file(path),
                    "camera_id": parent["payload"]["camera_id"], "labels": filtered,
                })
            else:
                for record in existing["labels"]:
                    parent_faces = set(record.get("accepted_face_ids", []))
                    if record.get("filtered_reason_codes"):
                        changed_regions.append(record["label"]["region_id"])
                    if record.get("filtered_status") == "ambiguous_source_surface":
                        ambiguous_regions.append(record["label"]["region_id"])
            completed += 1
            self.progress.update(stage="robust_source_clustering", completed=completed,
                                 total=len(parent_paths), current_id=path.stem)
        store.freeze_stage("filtered_surface_evidence")
        records = self._load_filtered_records()
        clean_alias_path = self.parent_root / "labell3d_clean_surface_overlap_groups.json"
        aliases = json.loads(clean_alias_path.read_text(encoding="utf-8"))["aliases"] if clean_alias_path.exists() else exact_implicit_overlap_aliases(records, label_map, camera_map, mesh)
        groups: dict[str, list[str]] = defaultdict(list)
        for child, parent in aliases.items():
            groups[parent].append(child)
        atomic_write_json(self.run_root / "exact_surface_overlap_groups.json", {
            "schema_version": "approach3_filtered_exact_overlap_groups_v1",
            "aliases": aliases,
            "groups": {key: sorted(value) for key, value in sorted(groups.items())},
        })

        observations: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        candidate_paths = sorted((self.parent_root / "checkpoints" / "candidate_store").glob("*.json"))
        for index, path in enumerate(candidate_paths, start=1):
            payload = json.loads(path.read_text(encoding="utf-8"))["payload"]
            for candidate in payload.get("candidates", []):
                components = candidate.get("components", [])
                sizes = [int(item["geometry_metrics"].get("visible_pixels", ROBUST_PIPELINE_DEFAULT_VISIBLE_PIXELS)) for item in components]
                border = min((float(item["geometry_metrics"].get("border_clearance_px", ROBUST_PIPELINE_DEFAULT_BORDER_CLEARANCE_PX)) for item in components), default=1e9)
                bounds = [
                    [
                        float(item["geometry_metrics"].get("bbox_min_x", ROBUST_PIPELINE_DEFAULT_BBOX_MIN_X)),
                        float(item["geometry_metrics"].get("bbox_min_y", ROBUST_PIPELINE_DEFAULT_BBOX_MIN_Y)),
                        float(item["geometry_metrics"].get("bbox_max_x", ROBUST_PIPELINE_DEFAULT_BBOX_MAX_X)),
                        float(item["geometry_metrics"].get("bbox_max_y", ROBUST_PIPELINE_DEFAULT_BBOX_MAX_Y)),
                    ]
                    for item in components
                ]
                observations[payload["camera_id"]][candidate["region_id"]] = {
                    "logical_visible_pixels": int(candidate.get("coverage_pixels", ROBUST_PIPELINE_DEFAULT_COVERAGE_PIXELS)),
                    "largest_component_pixels": max(sizes, default=0),
                    "component_count": len(sizes),
                    "fragmentation_conflict": bool(sum(sizes) >= int(self.settings["fragmentation"]["minimum_logical_visible_pixels"]) and max(sizes, default=0) < int(self.settings["fragmentation"]["minimum_logical_visible_pixels"])),
                    "border_clearance_px": border,
                    "component_bounds_xyxy": bounds,
                }
            if index % 250 == 0 or index == len(candidate_paths):
                self.progress.update(stage="robust_trajectory_inventory", completed=index,
                                     total=len(candidate_paths), current_id=payload["camera_id"])
        trajectory = build_trajectory_index(cameras, self.settings["trajectory"])
        holes = find_temporal_holes(
            trajectory, observations,
            neighbor_count=int(self.settings["trajectory"]["neighbor_count"]),
            meaningful_pixels=int(self.settings["fragmentation"]["minimum_logical_visible_pixels"]),
        )
        for item in holes:
            offsets = [int(value["relative_csv_offset"]) for value in item["supporting_neighbors"]]
            two_sided = any(value < 0 for value in offsets) and any(value > 0 for value in offsets)
            near_border = any(
                float(neighbor.get("border_clearance_px", ROBUST_PIPELINE_DEFAULT_BORDER_CLEARANCE_PX))
                <= max(camera_map[neighbor["camera_id"].casefold()].width,
                       camera_map[neighbor["camera_id"].casefold()].height) * ROBUST_PIPELINE_AUDIT_FLOAT_NEIGHBOR_GET_BORDER_CLEARANCE_PX_1000000000_0_THRESHOLD
                for neighbor in item["supporting_neighbors"]
            )
            item["alignment_trigger"] = bool(
                item["reason_code"] == "temporal_visibility_hole"
                and two_sided and near_border
                and len(offsets) >= ROBUST_PIPELINE_AUDIT_LEN_OFFSETS_THRESHOLD
                and max((value for value in offsets if value < 0), default=-ROBUST_PIPELINE_PARAM_AUDIT_INTEGER_LIMIT) >= -ROBUST_PIPELINE_AUDIT_MAX_VALUE_FOR_VALUE_IN_OFFSETS_IF_VALUE_0_DEFAULT_999_THRESHOLD
                and min((value for value in offsets if value > 0), default=ROBUST_PIPELINE_PARAM_AUDIT_DEFAULT) <= ROBUST_PIPELINE_AUDIT_MIN_VALUE_FOR_VALUE_IN_OFFSETS_IF_VALUE_0_DEFAULT_999_THRESHOLD
            )
            if not item["alignment_trigger"]:
                item["non_alignment_resolution"] = (
                    "fragmentation_secondary_processing"
                    if item["reason_code"] == "temporal_fragmentation_conflict"
                    else "calibrated_outside_frame" if near_border and not two_sided
                    else "deterministically_absent_or_occluded"
                )
        trajectory_path = self.run_root / "trajectory_audit.json"
        atomic_write_json(trajectory_path, {
            "schema_version": "approach3_trajectory_audit_v2",
            "camera_count": len(cameras), "segment_count": len(trajectory.cameras_by_segment),
            "breaks": list(trajectory.break_reasons), "temporal_holes": holes,
        })
        audit = {
            "schema_version": "approach3_robustness_audit_v1",
            "run_identity": identity, "parent_run": self.parent_run,
            "parent_integrity": integrity,
            "filtered_surface_manifest_sha256": sha256_file(self.run_root / "checkpoints" / "filtered_surface_evidence.manifest.json"),
            "source_region_count": len(records),
            "changed_source_region_ids": sorted(set(changed_regions)),
            "ambiguous_source_region_ids": sorted(set(ambiguous_regions)),
            "temporal_hole_count": len(holes),
            "alignment_trigger_count": sum(bool(item["alignment_trigger"]) for item in holes),
            "trajectory_audit_sha256": sha256_file(trajectory_path),
        }
        output = self.run_root / "robustness_audit.json"
        atomic_write_json(output, audit)
        atomic_write_json(self.run_root / "run_manifest.json", {
            "schema_version": "approach3_robust_run_manifest_v1",
            "run_identity": identity, "parent_run": self.parent_run,
            "projection_domain_contract": PROJECTION_DOMAIN_CONTRACT,
            "parent_run_root_relative": self.parent_root.relative_to(self.configuration.paths.run_root).as_posix(),
            "parent_input_manifest_sha256": integrity["parent_input_manifest_sha256"],
            "robustness_configuration_sha256": canonical_json_sha256(self.settings),
            "policy_sha256": canonical_json_sha256(self.policy),
        })
        self.progress.update(stage="robustness_audit", completed=1, total=1,
                             current_id=self.run_name, status="complete")
        return output

    def _alignment_stage(self, cameras: tuple[Any, ...], mesh: MeshCache, identity: str) -> dict[str, dict[str, Any]]:
        audit = json.loads((self.run_root / "trajectory_audit.json").read_text(encoding="utf-8"))
        triggers = {item["camera_id"] for item in audit["temporal_holes"] if item["alignment_trigger"]}
        store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
        renderer = provider = None
        if triggers:
            renderer = MeshletGBufferRenderer(mesh, _meshlets(mesh))
            provider = StructuralEdgeAlignmentProvider(renderer, self.settings["alignment"])
        results: dict[str, dict[str, Any]] = {}
        try:
            for index, camera in enumerate(cameras, start=1):
                existing = store.read_unit("camera_alignment", camera.camera_id)
                if existing is None:
                    if camera.camera_id in triggers:
                        assert provider is not None
                        aligned = provider.align(camera)
                        payload = {
                            "schema_version": "camera_alignment_v2",
                            "camera_id": camera.camera_id, "status": aligned.status,
                            "correction_matrix": aligned.correction_matrix.tolist(),
                            "diagnostics": aligned.diagnostics,
                            "triggered": True,
                        }
                    else:
                        payload = {
                            "schema_version": "camera_alignment_v2",
                            "camera_id": camera.camera_id, "status": "trusted_identity_no_trigger",
                            "correction_matrix": np.eye(4).tolist(),
                            "diagnostics": {"refinement_applied": False}, "triggered": False,
                        }
                    store.write_unit("camera_alignment", camera.camera_id, payload)
                    existing = payload
                results[camera.camera_id] = existing
                if index % 100 == 0 or index == len(cameras):
                    self.progress.update(stage="robust_camera_alignment", completed=index,
                                         total=len(cameras), current_id=camera.camera_id)
        finally:
            if renderer is not None:
                renderer.release()
        store.freeze_stage("camera_alignment")
        return results

    @staticmethod
    def _corrected_camera(camera: Any, alignment: dict[str, Any]) -> Any:
        if alignment.get("status") != "corrected_high_confidence":
            return camera
        pitch, yaw, _ = alignment["diagnostics"]["rotation_degrees"]
        return apply_angular_correction(camera, np.deg2rad(yaw), np.deg2rad(pitch))[0]

    def run(self) -> Path:
        if not (self.run_root / "robustness_audit.json").is_file():
            self.audit()
        with self.lock:
            identity = self._identity()
            mesh = _mesh_cache(self.configuration)
            cameras = load_cameras(self.configuration.paths.camera_csv, self.configuration.paths.image_root)
            camera_map = {camera.camera_id: camera for camera in cameras}
            alignments = self._alignment_stage(cameras, mesh, identity)
            filtered = {record["label"]["region_id"]: record for record in self._load_filtered_records()}
            parent_groups_path = self.parent_root / "labell3d_clean_surface_overlap_groups.json"
            if not parent_groups_path.exists():
                parent_groups_path = self.parent_root / "exact_surface_overlap_groups.json"
            parent_groups = json.loads(parent_groups_path.read_text(encoding="utf-8")) if parent_groups_path.is_file() else {"groups": {key: [key] for key in filtered}}
            evidence_by_region = {
                parent: [filtered[child] for child in children if child in filtered]
                for parent, children in parent_groups.get("groups", {}).items()
            }
            for region_id, record in filtered.items():
                evidence_by_region.setdefault(region_id, [record])
            source_cameras = defaultdict(set)
            for region_id, records in evidence_by_region.items():
                for record in records:
                    source_cameras[region_id].add(record["source_camera_id"])
            trajectory_audit = json.loads((self.run_root / "trajectory_audit.json").read_text(encoding="utf-8"))
            holes_by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for item in trajectory_audit["temporal_holes"]:
                holes_by_camera[item["camera_id"]].append(item)
            store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
            candidate_paths = sorted((self.parent_root / "checkpoints" / "candidate_store").glob("*.json"))
            # Exact target masks already encode real partial occlusion.  The
            # 75%-visibility review queue is therefore not a trainability
            # failure.  Keep every other hardened 500 px / slender / exposure
            # gate and record this derived policy with the new decision stage.
            decision_policy = copy.deepcopy(self.policy)
            decision_policy.get("geometry", {}).pop(
                "minimum_automatic_visible_fraction", None
            )
            decision_policy_sha256 = canonical_json_sha256(decision_policy)
            delta_stage = "candidate_delta_v3"
            previous_delta_root = self.run_root / "checkpoints" / "candidate_delta_v2"
            summary = defaultdict(int)
            pending = []
            completed = 0
            for path in candidate_paths:
                existing = store.read_unit(delta_stage, path.stem)
                if existing is not None:
                    summary[existing["camera_status"]] += 1
                    completed += 1
                else:
                    pending.append(path)
            if pending:
                cv2.setNumThreads(1)
                references = {
                    region_id: {"camera_id": record["source_camera_id"],
                                "surface_appearance_samples": record["surface_appearance_samples"]}
                    for region_id, record in filtered.items()
                    if record.get("accepted_face_ids") and record.get("surface_appearance_samples")
                    and record.get("filtered_status") != "ambiguous_source_surface"
                }
                bank = CorrespondenceReferenceBank.build(
                    self.run_root / "correspondence_reference_bank", references=references,
                    cameras=camera_map, mesh=mesh,
                    progress=lambda stage, done, total, camera: self.progress.update(
                        stage="robust_" + stage, completed=done, total=total, current_id=camera),
                )
                limits = automatic_limits(detect_hardware())
                # Eight processes improved sustained throughput in the BR03 benchmark;
                # retain spare cores and respect smaller/background resource profiles.
                workers = min(ROBUST_PIPELINE_PARAM_RUN_INTEGER_LIMIT, limits.cv_workers, len(pending))
                context = {
                    "mesh_root": str(mesh.root), "reference_bank_root": str(bank.root),
                    "camera_map": camera_map, "alignments": alignments,
                    "evidence_by_region": _compact_robust_evidence(evidence_by_region), "source_cameras": dict(source_cameras),
                    "holes_by_camera": dict(holes_by_camera), "settings": self.settings,
                    "decision_policy": decision_policy, "decision_policy_sha256": decision_policy_sha256,
                    "previous_delta_root": str(previous_delta_root),
                }
                scheduler = DeterministicProcessScheduler(
                    workers=workers, maximum_pending=limits.maximum_camera_batch,
                    initializer=_initialize_robust_worker, initargs=(context,), limits=limits,
                )
                atomic_write_json(self.run_root / "analytics_execution.json", {
                    "schema_version": "approach3_analytics_execution_v2", "stage": "robust",
                    "worker_model": "adaptive_bounded_process_pool", "analysis_workers": workers,
                    "maximum_in_flight_cameras": limits.maximum_camera_batch,
                    "opencv_worker_threads": 1, "reference_bank": str(bank.root),
                    "resumed_completed_camera_count": completed,
                    "decision_semantics": "unchanged; exact source samples and stable camera/component order",
                })
                tasks = [ScheduledItem(unit_id=path.stem, value=str(path),
                          estimated_ram_bytes=camera_map[path.stem].width * camera_map[path.stem].height * 32)
                         for path in pending]
                for camera_id, delta in scheduler.map_ordered(tasks, _process_robust_camera):
                    store.write_unit(delta_stage, camera_id, delta)
                    summary[delta["camera_status"]] += 1
                    completed += 1
                    if completed % 25 == 0 or completed == len(candidate_paths):
                        self.progress.update(stage="robust_correspondence_and_delta", completed=completed,
                            total=len(candidate_paths), current_id=camera_id,
                            extra={"analysis_workers": workers, **scheduler.diagnostics})
            store.freeze_stage(delta_stage)
            document = {
                "schema_version": "approach3_robust_run_summary_v2",
                "run_identity": identity, "parent_run": self.parent_run,
                "camera_counts": dict(sorted(summary.items())),
                "filtered_surface_manifest_sha256": sha256_file(self.run_root / "checkpoints" / "filtered_surface_evidence.manifest.json"),
                "alignment_manifest_sha256": sha256_file(self.run_root / "checkpoints" / "camera_alignment.manifest.json"),
                "candidate_delta_manifest_sha256": sha256_file(self.run_root / "checkpoints" / f"{delta_stage}.manifest.json"),
                "candidate_delta_stage": delta_stage,
                "decision_policy_sha256": decision_policy_sha256,
            }
            output = self.run_root / "summary.json"
            atomic_write_json(output, document)
            self.progress.update(stage="robust_pipeline", completed=1, total=1,
                                 current_id=self.run_name, status="complete")
            return output


RobustApproach3Pipeline = RobustProjectionPipeline
