from __future__ import annotations

import copy
import json
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from .config import LoadedConfiguration, repository_root
from .hashing import atomic_write_bytes, atomic_write_json, sha256_file
from .inputs import build_image_index, load_cameras
from .learnability import _local_mask, load_learnability_configuration
from .progress import ProgressReporter
from .vectorization import vectorize_mask_p3
from .visible_dataset import _copy_checkpoint_stage, _copy_verified, _safe_external_output_root


class LearnabilityExportError(RuntimeError):
    pass


def _write_rows(path: Path, rows: list[str]) -> None:
    if not rows:
        raise LearnabilityExportError(f"refusing to create an empty label file: {path}")
    atomic_write_bytes(path, ("\n".join(rows) + "\n").encode("utf-8"))


def _remove_stale_previous_assignment_files(
    output_root: Path,
    previous_manifest: dict[str, Any] | None,
    new_assignments: list[dict[str, Any]],
) -> int:
    """Remove only prior exporter-owned files absent from the new manifest.

    Cleanup happens after all replacement files have been written.  Every
    target must be a relative, non-link path contained by the selected output
    root, so a malformed previous manifest cannot escape the dataset folder.
    """
    if previous_manifest is None:
        return 0
    keys = ("image_file", "label_file", "metadata_file")
    preserved = {
        str(item[key]).replace("\\", "/")
        for item in new_assignments
        for key in keys
    }
    root = output_root.resolve()
    removed = 0
    for assignment in previous_manifest.get("assignments", []):
        for key in keys:
            raw = assignment.get(key)
            if not isinstance(raw, str) or not raw:
                raise LearnabilityExportError(
                    f"previous dataset manifest has an invalid {key} entry"
                )
            relative = Path(raw)
            normalized = relative.as_posix()
            if relative.is_absolute() or ".." in relative.parts:
                raise LearnabilityExportError(
                    f"previous dataset manifest path escapes output root: {raw}"
                )
            if normalized in preserved:
                continue
            target = (output_root / relative).resolve(strict=False)
            if not target.is_relative_to(root):
                raise LearnabilityExportError(
                    f"previous dataset manifest path escapes output root: {raw}"
                )
            if target.is_symlink():
                raise LearnabilityExportError(
                    f"refusing to remove linked previous export path: {target}"
                )
            if target.is_file():
                target.unlink()
                removed += 1
            elif target.exists():
                raise LearnabilityExportError(
                    f"previous assignment path is not a regular file: {target}"
                )
    # Older exporter versions could overwrite the manifest before removing a
    # camera from its former split.  Reconcile the exact exporter-owned leaf
    # directories as well, while leaving container/debug/global metadata alone.
    owned_directories = (
        "images",
        "labels",
        "metadata/images",
        "NeedsReview/images",
        "NeedsReview/labels",
        "NeedsReview/metadata",
        "NeedsReview/LQsource/images",
        "NeedsReview/LQsource/labels",
        "NeedsReview/LQsource/metadata",
    )
    for relative_directory in owned_directories:
        directory = output_root / relative_directory
        if not directory.exists():
            continue
        for target in sorted(directory.iterdir()):
            normalized = target.relative_to(output_root).as_posix()
            if normalized in preserved:
                continue
            if target.is_symlink():
                raise LearnabilityExportError(
                    f"refusing to remove linked stale export path: {target}"
                )
            if target.is_file():
                target.unlink()
                removed += 1
            elif target.exists():
                raise LearnabilityExportError(
                    f"unexpected directory in exporter-owned leaf: {target}"
                )
    return removed


def _source_rows(
    labels: list[dict[str, Any]],
    source_quality: dict[str, dict[str, Any]],
    *,
    source_references: dict[str, dict[str, Any]],
    aliases: dict[str, str],
    rejected_region_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[str], list[dict[str, Any]]]:
    rows: list[str] = []
    records: list[dict[str, Any]] = []
    for label in sorted(labels, key=lambda item: (int(item["source_line_number"]), item["region_id"])):
        if str(label["region_id"]) in rejected_region_ids:
            continue
        coordinates = " ".join(
            f"{float(value):.6f}"
            for vertex in label["normalized_vertices"]
            for value in vertex
        )
        quality = source_quality[label["region_id"]]
        canonical = aliases.get(label["region_id"], label["region_id"])
        reference = source_references.get(canonical, {})
        replacement_applied = reference.get("reference_type") == "projected_source"
        # The historical source polygon remains in the immutable input and
        # effective-reference metadata, but once replaced it is provenance,
        # not a training label in a known low-quality image.
        if replacement_applied:
            continue
        rows.append(f"0 {coordinates}")
        records.append(
            {
                "row_index": len(rows) - 1,
                "class_id": 0,
                "region_id": label["region_id"],
                "component_id": None,
                "normalized_vertices": label["normalized_vertices"],
                "visibility_basis": "human_authored_source_annotation",
                "reviewer_source_role": "active_source_reference",
                "active_source_reference": {
                    "reference_type": reference.get("reference_type", "original_source"),
                    "camera_id": reference.get("camera_id", label["source_camera_id"]),
                    "component_id": reference.get("component_id"),
                },
                "source_line_sha256": label["source_line_sha256"],
                "effective_coordinate_fingerprint": label["effective_coordinate_fingerprint"],
                "source_learnability": quality,
            }
        )
    return rows, records


def _target_rows(
    camera: dict[str, Any],
    *,
    include_ambiguous: bool,
    labels: dict[str, dict[str, Any]],
    aliases: dict[str, str],
    groups: dict[str, list[str]],
    source_references: dict[str, dict[str, Any]],
    settings: dict[str, Any],
    rejected_region_ids: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[str] = []
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    vector_settings = settings["vectorization"]
    spatial_mode = str(settings.get("spatial_quality", {}).get("mode", "off"))
    for candidate in sorted(camera.get("candidates", []), key=lambda item: item["region_id"]):
        members = candidate.get("semantic_owner_region_ids") or groups.get(
            candidate["region_id"], [candidate["region_id"]]
        )
        rejected_members = sorted(set(map(str, members)) & set(rejected_region_ids))
        if rejected_members:
            if len(members) > 1:
                failures.append(
                    {
                        "region_id": candidate["region_id"],
                        "reason_code": "semantic_union_contains_rejected_instance_requires_rerender",
                        "rejected_region_ids": rejected_members,
                    }
                )
            # A reviewer-rejected physical instance must never re-enter the
            # dataset through a source view, target view, or legacy union.
            continue
        prefer_quadrilateral = any(
            len(labels[item]["pixel_vertices"]) == 4 for item in members if item in labels
        )
        for component in sorted(
            candidate.get("components", []),
            key=lambda item: (-1 if item.get("component_id") is None else int(item["component_id"])),
        ):
            status = component.get("decision", {}).get("status")
            if status != "accepted" and not (include_ambiguous and status == "ambiguous"):
                continue
            if "mask_rle" not in component:
                failures.append(
                    {
                        "region_id": candidate["region_id"],
                        "component_id": component.get("component_id"),
                        "reason_code": "accepted_component_mask_missing",
                    }
                )
                continue
            physical_mask_rle = component.get("physical_mask_rle", component["mask_rle"])
            annotation_mask_rle = (
                component.get("annotation_mask_rle", component["mask_rle"])
                if spatial_mode == "enforce"
                else component["mask_rle"]
            )
            mask, offset_x, offset_y, image_shape = _local_mask(annotation_mask_rle)
            reasons = set(component.get("decision", {}).get("reason_codes", []))
            allow_hole_repair = not bool(
                reasons & {"foreground_occlusion_supported", "true_occlusion_split"}
            )
            try:
                vector = vectorize_mask_p3(
                    mask,
                    stride_px=int(settings["model_head"]["stride_px"]),
                    prefer_quadrilateral=prefer_quadrilateral,
                    minimum_p3_iou=float(vector_settings["minimum_p3_iou"]),
                    minimum_native_iou=float(vector_settings["minimum_native_iou"]),
                    maximum_boundary_p95_px=float(vector_settings["maximum_boundary_p95_px"]),
                    maximum_vertices=int(vector_settings["maximum_vertices"]),
                    quadrilateral_minimum_p3_iou=float(
                        vector_settings["quadrilateral_minimum_p3_iou"]
                    ),
                    quadrilateral_minimum_native_precision=float(
                        vector_settings["quadrilateral_minimum_native_precision"]
                    ),
                    quadrilateral_minimum_native_recall=float(
                        vector_settings["quadrilateral_minimum_native_recall"]
                    ),
                    maximum_repair_hole_fraction=float(
                        vector_settings["maximum_repair_hole_fraction"]
                    ),
                    maximum_remove_island_pixels=int(
                        vector_settings["maximum_remove_island_pixels"]
                    ),
                    maximum_remove_island_fraction=float(
                        vector_settings["maximum_remove_island_fraction"]
                    ),
                    allow_hole_repair=allow_hole_repair,
                    p3_comparison_mode=str(
                        vector_settings.get("p3_comparison_mode", "binary_occupancy")
                    ),
                )
            except ValueError as error:
                failures.append(
                    {
                        "region_id": candidate["region_id"],
                        "component_id": component.get("component_id"),
                        "reason_code": "p3_vectorization_requires_review",
                        "detail": str(error),
                        "authoritative_mask_rle": physical_mask_rle,
                        "annotation_mask_rle": annotation_mask_rle,
                    }
                )
                continue
            image_height, image_width = image_shape
            normalized = [
                [
                    round((float(x) + offset_x) / image_width, 6),
                    round((float(y) + offset_y) / image_height, 6),
                ]
                for x, y in vector.pixel_vertices
            ]
            if any(value < 0.0 or value > 1.0 for vertex in normalized for value in vertex):
                failures.append(
                    {
                        "region_id": candidate["region_id"],
                        "component_id": component.get("component_id"),
                        "reason_code": "vector_outside_normalized_image",
                    }
                )
                continue
            rows.append(
                "0 " + " ".join(f"{value:.6f}" for vertex in normalized for value in vertex)
            )
            reference = source_references.get(candidate["region_id"], {})
            is_projected_source = bool(
                reference.get("reference_type") == "projected_source"
                and reference.get("camera_id") == camera["camera_id"]
                and reference.get("component_id") == component.get("component_id")
            )
            records.append(
                {
                    "row_index": len(rows) - 1,
                    "class_id": 0,
                    "region_id": candidate["region_id"],
                    "alias_member_region_ids": members,
                    "surface_ownership": candidate.get(
                        "surface_ownership", "hardened_physical_instance"
                    ),
                    "instance_quality_eligible": bool(
                        candidate.get("instance_quality_eligible", True)
                    ),
                    "component_id": component.get("component_id"),
                    "normalized_vertices": normalized,
                    "visibility_basis": (
                        "projected_source"
                        if is_projected_source
                        else "p3_learnability_verified_projection"
                    ),
                    "reviewer_source_role": (
                        "active_source_reference" if is_projected_source else "target_projection"
                    ),
                    "authoritative_mask_rle": physical_mask_rle,
                    "annotation_mask_rle": annotation_mask_rle,
                    "spatial_quality": component.get("spatial_quality"),
                    "decision": component["decision"],
                    "vectorization": {
                        "method": vector.vectorization_method,
                        "vertex_count": len(normalized),
                        "native_iou": vector.raster_iou,
                        "native_precision": vector.native_precision,
                        "native_recall": vector.native_recall,
                        "p3_iou": vector.p3_raster_iou,
                        "p3_comparison_mode": vector_settings.get(
                            "p3_comparison_mode", "binary_occupancy"
                        ),
                        "boundary_p95_px": vector.boundary_p95_px,
                        "tolerance_px": vector.tolerance_px,
                        "source_hole_pixels": vector.source_hole_pixels,
                        "repaired_hole_pixels": vector.repaired_hole_pixels,
                        "source_island_pixels": vector.source_island_pixels,
                        "removed_island_pixels": vector.removed_island_pixels,
                    },
                }
            )
    return rows, records, failures


def _copy_debug_originals(
    configuration: LoadedConfiguration,
    *,
    input_manifest: dict[str, Any],
    destination: Path,
) -> Path:
    fixture_path = repository_root() / "configs" / "kennedy_manual_review_v1.yaml"
    fixture = yaml.safe_load(fixture_path.read_text(encoding="utf-8"))
    image_index = build_image_index(configuration.paths.image_root)
    labels = input_manifest["labels"]
    destination.mkdir(parents=True, exist_ok=True)
    images_root = destination / "images"
    labels_root = destination / "labels"
    images_root.mkdir(parents=True, exist_ok=True)
    labels_root.mkdir(parents=True, exist_ok=True)
    mappings: list[dict[str, Any]] = []
    copied: dict[str, dict[str, Any]] = {}
    for request in fixture["requested_originals"]:
        request_sources: list[dict[str, Any]] = []
        for source in request["sources"]:
            camera_id = source["camera_id"]
            rows = [
                item
                for item in labels
                if item["source_camera_id"] == camera_id
                and int(item["source_line_number"]) in set(map(int, source["lines"]))
            ]
            if len(rows) != len(source["lines"]):
                raise LearnabilityExportError(
                    f"debug source mapping is incomplete: {camera_id} {source['lines']}"
                )
            image_path = image_index.get(camera_id.casefold())
            if image_path is None:
                raise LearnabilityExportError(f"debug source image is missing: {camera_id}")
            label_path = configuration.paths.mapping_gt_root / rows[0]["source_relative_path"]
            image_target = images_root / image_path.name
            label_target = labels_root / label_path.name
            for source_path, target_path in ((image_path, image_target), (label_path, label_target)):
                if target_path.is_file() and sha256_file(target_path) != sha256_file(source_path):
                    raise LearnabilityExportError(
                        f"existing debug original differs and will not be overwritten: {target_path}"
                    )
                if not target_path.is_file():
                    shutil.copy2(source_path, target_path)
            copied[camera_id] = {
                "camera_id": camera_id,
                "image_file": image_target.relative_to(destination).as_posix(),
                "image_sha256": sha256_file(image_target),
                "label_file": label_target.relative_to(destination).as_posix(),
                "label_sha256": sha256_file(label_target),
            }
            request_sources.extend(
                {
                    "source_camera_id": camera_id,
                    "source_line_number": int(item["source_line_number"]),
                    "region_id": item["region_id"],
                    "source_line_sha256": item["source_line_sha256"],
                }
                for item in rows
            )
        mappings.append(
            {
                "requested_target_camera_id": request["target_camera_id"],
                "sources": sorted(
                    request_sources,
                    key=lambda item: (item["source_camera_id"], item["source_line_number"]),
                ),
            }
        )
    index = {
        "schema_version": "approach3_debug_originals_index_v1",
        "source_copy_policy": "byte_identical_full_image_and_label_file",
        "mappings": mappings,
        "copied_sources": [copied[key] for key in sorted(copied)],
    }
    atomic_write_json(destination / "index.json", index)
    return destination / "index.json"


def export_learnability_dataset(
    configuration: LoadedConfiguration,
    *,
    run_name: str,
    output_path: Path,
    debug_originals_path: Path | None = None,
    spatial_quality_mode_override: str | None = None,
) -> Path:
    run_root = configuration.paths.run_root / run_name
    summary = json.loads((run_root / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
    parent_root = configuration.paths.run_root / manifest["parent_run"]
    parent_manifest = json.loads((parent_root / "run_manifest.json").read_text(encoding="utf-8"))
    input_path = configuration.paths.run_root / parent_manifest["parent_run"] / "input_manifest.json"
    input_manifest = json.loads(input_path.read_text(encoding="utf-8"))
    settings_path = run_root / "learnability_settings.json"
    settings = (
        json.loads(settings_path.read_text(encoding="utf-8"))
        if settings_path.is_file()
        else load_learnability_configuration()
    )
    if spatial_quality_mode_override is not None:
        if spatial_quality_mode_override not in {"enforce", "audit", "off"}:
            raise LearnabilityExportError(
                "spatial-quality export mode must be enforce, audit, or off"
            )
        settings = copy.deepcopy(settings)
        settings.setdefault("spatial_quality", {})["mode"] = spatial_quality_mode_override
    selected_spatial_mode = str(settings.get("spatial_quality", {}).get("mode", "off"))
    data_root = run_root
    # An enforce-mode checkpoint contains changed decisions as well as changed
    # masks.  Merely switching back to the physical mask would therefore not
    # be a real rollback.  Audit/off exports deliberately read all decisions,
    # statuses, and masks from the frozen effective-quality parent.  Spatial
    # diagnostics remain available in the output container, but cannot affect
    # which images or rows are exported.
    if (
        manifest.get("schema_version") == "approach3_spatial_quality_run_manifest_v1"
        and selected_spatial_mode in {"audit", "off"}
    ):
        base_name = str(manifest.get("base_effective_quality_run", ""))
        if not base_name:
            raise LearnabilityExportError(
                "spatial rollback export has no frozen effective-quality parent"
            )
        data_root = configuration.paths.run_root / base_name
        audit_path = run_root / "spatial_quality_audit.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        protected = audit.get("protected_parent_files", {})
        protected_paths = {
            "run_manifest.json": data_root / "run_manifest.json",
            "summary.json": data_root / "summary.json",
            "candidate_learnability.manifest.json": (
                data_root / "checkpoints" / "candidate_learnability.manifest.json"
            ),
        }
        for name, path in protected_paths.items():
            expected = protected.get(name)
            if not path.is_file() or not expected or sha256_file(path) != expected:
                raise LearnabilityExportError(
                    f"frozen rollback parent identity changed: {name}"
                )
    output_root = _safe_external_output_root(configuration, output_path)
    previous_manifest: dict[str, Any] | None = None
    if output_root.exists() and any(output_root.iterdir()):
        existing = output_root / "metadata" / "approach3_learnability_dataset_manifest.json"
        if not existing.is_file():
            raise LearnabilityExportError(
                f"non-empty output has no matching manifest and will not be overwritten: {output_root}"
            )
        previous_manifest = json.loads(existing.read_text(encoding="utf-8"))
        if previous_manifest.get("run_name") != run_name:
            raise LearnabilityExportError(
                "existing output belongs to a different learnability run"
            )
    for relative in (
        "images",
        "labels",
        "metadata/images",
        "metadata/container",
        "NeedsReview/images",
        "NeedsReview/labels",
        "NeedsReview/metadata",
        "NeedsReview/LQsource/images",
        "NeedsReview/LQsource/labels",
        "NeedsReview/LQsource/metadata",
    ):
        (output_root / relative).mkdir(parents=True, exist_ok=True)

    source_quality = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))["payload"]
        for path in sorted((data_root / "checkpoints" / "source_learnability").glob("*.json"))
    }
    source_references = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))["payload"]
        for path in sorted((data_root / "checkpoints" / "source_reference").glob("*.json"))
    }
    labels_by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels_by_region = {item["region_id"]: item for item in input_manifest["labels"]}
    for label in input_manifest["labels"]:
        labels_by_camera[label["source_camera_id"]].append(label)
    hardened_alias_path = data_root / "hardened_exact_surface_overlap_groups.json"
    alias_document = json.loads(hardened_alias_path.read_text(encoding="utf-8"))
    aliases = alias_document.get("aliases", {})
    groups = alias_document.get("groups", {})
    effective_references_path = data_root / "effective_source_references.json"
    if effective_references_path.is_file():
        source_references = json.loads(
            effective_references_path.read_text(encoding="utf-8")
        ).get("references", source_references)
    quality_path = data_root / "quality_diagnostics.json"
    quality_document = (
        json.loads(quality_path.read_text(encoding="utf-8"))
        if quality_path.is_file()
        else {}
    )
    source_diagnostics = {
        str(item["region_id"]): item
        for item in quality_document.get("source_observations", [])
    }
    target_diagnostics = {
        (str(item["region_id"]), str(item.get("camera_id")), str(item.get("component_id"))): item
        for item in quality_document.get("target_components", [])
    }
    instance_diagnostics = {
        str(item["region_id"]): item
        for item in quality_document.get("effective_instances", [])
    }
    rejected_region_ids = frozenset(
        region_id
        for region_id, item in instance_diagnostics.items()
        if item.get("review_state") == "rejected"
        or (
            item.get("effective_instance_quality") == "rejected"
            and item.get("review_state") != "superseded"
        )
    )
    superseded_region_ids = frozenset(
        region_id
        for region_id, item in instance_diagnostics.items()
        if item.get("review_state") == "superseded"
    )
    cameras = {
        camera.camera_id: camera
        for camera in load_cameras(configuration.paths.camera_csv, configuration.paths.image_root)
    }
    paths = sorted((data_root / "checkpoints" / "candidate_learnability").glob("*.json"))
    assignments: list[dict[str, Any]] = []
    sets: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, int] = defaultdict(int)
    progress = ProgressReporter(run_root / "export_state.json")
    copy_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="approach3-p3-export")
    futures = []
    try:
        for index, path in enumerate(paths, start=1):
            camera_record = json.loads(path.read_text(encoding="utf-8"))["payload"]
            camera_id = camera_record["camera_id"]
            camera = cameras[camera_id]
            if camera.image_path is None:
                continue
            source_rows, source_records = _source_rows(
                labels_by_camera.get(camera_id, []),
                source_quality,
                source_references=source_references,
                aliases=aliases,
                rejected_region_ids=rejected_region_ids | superseded_region_ids,
            )
            requested_assignment = camera_record["camera_status"]
            if requested_assignment == "excluded_no_verified_label":
                continue
            include_ambiguous = requested_assignment in {"needs_review", "lqsource"}
            target_rows, target_records, failures = _target_rows(
                camera_record,
                include_ambiguous=include_ambiguous,
                labels=labels_by_region,
                aliases=aliases,
                groups=groups,
                source_references=source_references,
                settings=settings,
                rejected_region_ids=rejected_region_ids,
            )
            if failures and requested_assignment == "main_eligible":
                requested_assignment = "needs_review"
                include_ambiguous = True
                target_rows, target_records, additional = _target_rows(
                    camera_record,
                    include_ambiguous=True,
                    labels=labels_by_region,
                    aliases=aliases,
                    groups=groups,
                    source_references=source_references,
                    settings=settings,
                    rejected_region_ids=rejected_region_ids,
                )
                failures.extend(additional)
            if camera_record.get("contains_lqsource"):
                requested_assignment = "lqsource"
            rows = source_rows + target_rows
            if not rows:
                counts["empty_images_omitted"] += 1
                continue
            records = source_records + [
                {**item, "row_index": int(item["row_index"]) + len(source_rows)}
                for item in target_records
            ]
            for record in records:
                region_id = str(record.get("region_id", ""))
                if record.get("reviewer_source_role") == "active_source_reference" and record.get("visibility_basis") == "human_authored_source_annotation":
                    record["quality_diagnostic"] = source_diagnostics.get(region_id)
                else:
                    record["quality_diagnostic"] = target_diagnostics.get(
                        (region_id, camera_id, str(record.get("component_id")))
                    )
                record["effective_instance_quality"] = instance_diagnostics.get(region_id)
            if requested_assignment == "main_eligible":
                assignment = "main"
                base = output_root
                metadata_root = output_root / "metadata" / "images"
            elif requested_assignment == "lqsource":
                assignment = "needs_review_lqsource"
                base = output_root / "NeedsReview" / "LQsource"
                metadata_root = base / "metadata"
            else:
                assignment = "needs_review"
                base = output_root / "NeedsReview"
                metadata_root = base / "metadata"
            if any(camera_id in values for key, values in sets.items() if key != assignment):
                raise LearnabilityExportError(f"camera assigned to multiple splits: {camera_id}")
            sets[assignment].add(camera_id)
            image_target = base / "images" / camera.image_path.name
            label_target = base / "labels" / f"{camera_id}.txt"
            metadata_target = metadata_root / f"{camera_id}.json"
            futures.append(copy_pool.submit(_copy_verified, camera.image_path, image_target))
            _write_rows(label_target, rows)
            metadata = {
                "schema_version": "approach3_p3_learnability_export_image_v3",
                "camera_id": camera_id,
                "image_name": camera.image_path.name,
                "assignment": assignment,
                "training_eligible": assignment == "main",
                "label_file": label_target.relative_to(output_root).as_posix(),
                "label_rows": records,
                "unresolved": camera_record.get("unresolved_meaningful_components", []) + failures,
                "camera_alignment": camera_record.get("alignment"),
                "parent_candidate_sha256": camera_record["parent_candidate_delta_sha256"],
                "learnability_checkpoint_sha256": sha256_file(path),
            }
            atomic_write_json(metadata_target, metadata)
            assignments.append(
                {
                    "camera_id": camera_id,
                    "assignment": assignment,
                    "training_eligible": assignment == "main",
                    "image_file": image_target.relative_to(output_root).as_posix(),
                    "label_file": label_target.relative_to(output_root).as_posix(),
                    "metadata_file": metadata_target.relative_to(output_root).as_posix(),
                    "row_count": len(rows),
                    "unresolved_count": len(metadata["unresolved"]),
                }
            )
            counts[assignment] += 1
            counts["label_rows"] += len(rows)
            if index % 20 == 0 or index == len(paths):
                progress.update(
                    stage="p3_dataset_export",
                    completed=index,
                    total=len(paths),
                    current_id=camera_id,
                )
        for future in futures:
            future.result()
    finally:
        copy_pool.shutdown(wait=True, cancel_futures=True)

    if any(sets[first] & sets[second] for first in sets for second in sets if first < second):
        raise LearnabilityExportError("dataset splits overlap")
    container_root = output_root / "metadata" / "container"
    stage_records = {
        stage: _copy_checkpoint_stage(data_root, container_root, stage)
        for stage in ("source_learnability", "source_reference", "candidate_learnability")
    }
    for name in (
        "run_manifest.json",
        "learnability_audit.json",
        "summary.json",
        "hardened_exact_surface_overlap_groups.json",
        "learnability_settings.json",
        "manual_review_feedback.json",
        "quality_diagnostics.json",
        "instance_quality.json",
        "effective_source_references.json",
        "quality_metrics.csv",
        "instance_quality.csv",
        "spatial_quality_audit.json",
        "spatial_quality_changes.json",
        "spatial_quality_changes.csv",
        "spatial_suggestion_rankings.json",
    ):
        source_root = (
            run_root
            if name in {
                "run_manifest.json",
                "summary.json",
                "spatial_quality_audit.json",
                "spatial_quality_changes.json",
                "spatial_quality_changes.csv",
                "spatial_suggestion_rankings.json",
            }
            else data_root
        )
        if (source_root / name).is_file():
            source = source_root / name
            target = container_root / name
            if name in {
                "quality_diagnostics.json",
                "instance_quality.json",
                "effective_source_references.json",
                "quality_metrics.csv",
                "instance_quality.csv",
            }:
                # These are deterministic policy products, intentionally
                # replaceable when thresholds/templates change inside the same
                # run. Atomic replacement never applies to render checkpoints.
                atomic_write_bytes(target, source.read_bytes())
            else:
                _copy_verified(source, target)
    dataset_manifest = {
        "schema_version": "approach3_learnability_dataset_manifest_v3",
        "run_name": run_name,
        "parent_run": manifest["parent_run"],
        "model_head": settings["model_head"],
        "class_ids": [0],
        "label_enlargement_factor": 1.0,
        "spatial_quality": {
            "mode": selected_spatial_mode,
            "physical_masks_preserved": True,
            "annotation_masks_used_only_in_enforce_mode": True,
            "decision_source_run": data_root.name,
            "rollback_uses_frozen_parent": data_root != run_root,
        },
        "training_split": {"images": "images", "labels": "labels"},
        "review_splits_training_eligible": False,
        "reviewer_rejected_region_ids_excluded": sorted(rejected_region_ids),
        "reviewer_superseded_region_ids_excluded_as_standalone": sorted(
            superseded_region_ids
        ),
        "assignments": sorted(assignments, key=lambda item: item["camera_id"]),
        "counts": dict(sorted(counts.items())),
        "source_references": {
            "projected_source_region_ids": sorted(
                region_id
                for region_id, reference in source_references.items()
                if reference.get("reference_type") == "projected_source"
            ),
            "original_annotations_preserved_as_provenance": True,
            "provenance_only_originals_excluded_from_training_labels": True,
        },
        "quality_diagnostics": {
            "schema_version": quality_document.get("schema_version"),
            "policy_hash": quality_document.get("policy_hash"),
            "counts": quality_document.get("counts", {}),
            "quality_metrics_csv": "metadata/container/quality_metrics.csv",
            "instance_quality_csv": "metadata/container/instance_quality.csv",
            "instance_quality_json": "metadata/container/instance_quality.json",
        },
        "stage_records": stage_records,
        "parent_references": {
            "input_manifest": {"path": str(input_path), "sha256": sha256_file(input_path)},
            "robust_summary": {
                "path": str(parent_root / "summary.json"),
                "sha256": sha256_file(parent_root / "summary.json"),
            },
        },
    }
    _remove_stale_previous_assignment_files(output_root, previous_manifest, assignments)
    manifest_path = output_root / "metadata" / "approach3_learnability_dataset_manifest.json"
    atomic_write_json(manifest_path, dataset_manifest)
    atomic_write_json(
        output_root / "metadata" / "export_summary.json",
        {
            "schema_version": "approach3_learnability_export_summary_v1",
            "dataset_manifest_sha256": sha256_file(manifest_path),
            "counts": dict(sorted(counts.items())),
            "main_and_review_disjoint": True,
            "empty_label_files_written": 0,
        },
    )
    if debug_originals_path is not None:
        _copy_debug_originals(
            configuration,
            input_manifest=input_manifest,
            destination=debug_originals_path,
        )
    progress.update(
        stage="p3_dataset_export", completed=len(paths), total=len(paths), status="complete"
    )
    return manifest_path
