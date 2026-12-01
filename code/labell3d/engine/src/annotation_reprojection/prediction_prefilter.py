from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .hashing import atomic_write_bytes, atomic_write_json, canonical_json_sha256, sha256_file
from .mesh_cache import MeshCache
from .prediction_pipeline import (
    SemanticPredictionProjectionPipeline,
    _UnionFind,
    _cells_unique,
)
from .prediction_surface import (
    CELL_DTYPE,
    SURFACE_CELL_SCHEMA,
    atomic_write_npz,
    surface_cell_area_m2,
)


PREFILTER_SCHEMA = "annotation_reprojection_prediction_source_area_prefilter_v1"


class PredictionPrefilterError(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PredictionPrefilterError(f"cannot read JSON object {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PredictionPrefilterError(f"JSON root is not an object: {path}")
    return value


def _source_region_inventory(
    archive: Path, *, minimum_area_exclusive: int,
) -> tuple[dict[tuple[str, int], int], dict[str, Any]]:
    area_by_region: dict[tuple[str, int], int] = {}
    image_count = 0
    positive_image_count = 0
    retained_image_count = 0
    raw_count = 0
    retained_count = 0
    equal_threshold_count = 0
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        try:
            metadata = json.loads(next(stream))
        except (StopIteration, json.JSONDecodeError) as exc:
            raise PredictionPrefilterError(f"invalid prediction archive: {archive}") from exc
        if metadata.get("record_type") != "metadata":
            raise PredictionPrefilterError("prediction archive lacks its metadata record")
        for line_number, line in enumerate(stream, 2):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PredictionPrefilterError(
                    f"invalid prediction record at {archive}:{line_number}"
                ) from exc
            if record.get("record_type") != "prediction":
                continue
            image_count += 1
            camera_id = str(record["image_id"])
            regions = record.get("regions", [])
            if int(record.get("region_count", len(regions))) != len(regions):
                raise PredictionPrefilterError(
                    f"stored region count differs for {camera_id}"
                )
            positive_image_count += bool(regions)
            retained_here = 0
            for region in regions:
                region_id = int(region["region_id"])
                area = int(region["area_pixels"])
                key = (camera_id.casefold(), region_id)
                if key in area_by_region:
                    raise PredictionPrefilterError(
                        f"duplicate source prediction region: {camera_id}:R{region_id}"
                    )
                area_by_region[key] = area
                raw_count += 1
                equal_threshold_count += area == minimum_area_exclusive
                if area > minimum_area_exclusive:
                    retained_count += 1
                    retained_here += 1
            retained_image_count += retained_here > 0
    return area_by_region, {
        "schema_version": PREFILTER_SCHEMA,
        "connectivity": 8,
        "source_unit": "thresholded_full_frame_binary_mask_connected_region",
        "minimum_area_rule": f"area_pixels > {minimum_area_exclusive}",
        "minimum_area_exclusive_px": int(minimum_area_exclusive),
        "image_count": image_count,
        "positive_image_count": positive_image_count,
        "retained_image_count": retained_image_count,
        "raw_source_region_count": raw_count,
        "retained_source_region_count": retained_count,
        "removed_source_region_count": raw_count - retained_count,
        "equal_threshold_source_region_count": equal_threshold_count,
        "prediction_archive": str(archive),
        "prediction_archive_sha256": sha256_file(archive),
    }


def build_source_area_prefiltered_review(
    *,
    base_prediction_review: Path,
    output_root: Path,
    minimum_area_exclusive_px: int = 512,
) -> Path:
    """Refuse retained mapped evidence after a strict source-region area gate.

    Projection of each connected source region is independent.  Reusing its
    immutable mapped surface-cell checkpoint and refusion after removing small
    parents is therefore exactly equivalent to applying the gate immediately
    before projection, while avoiding an unnecessary second GPU render.
    """

    if minimum_area_exclusive_px < 0:
        raise ValueError("minimum_area_exclusive_px must be non-negative")
    base_prediction_review = base_prediction_review.resolve(strict=True)
    output_root = output_root.resolve(strict=False)
    output_root.mkdir(parents=True, exist_ok=True)
    base = _read_json(base_prediction_review)
    if base.get("review_mode") != "prediction_inspection":
        raise PredictionPrefilterError("base input is not a prediction inspection review")
    if base.get("analysis_mode") == "surface_comparison":
        raise PredictionPrefilterError("GT comparison artifacts cannot be prefilter inputs")

    run_root = Path(str(base["run_root"])).resolve(strict=True)
    mesh_root = Path(str(base["mesh_cache_root"])).resolve(strict=True)
    mesh = MeshCache.open(mesh_root)
    if mesh.mesh_sha256 != str(base["mesh_sha256"]):
        raise PredictionPrefilterError("base review and mesh cache identities differ")
    archive = Path(str(base["predictions_jsonl"])).resolve(strict=True)
    if sha256_file(archive) != str(base["prediction_jsonl_sha256"]):
        raise PredictionPrefilterError("prediction archive hash differs from base review")
    area_by_region, prefilter = _source_region_inventory(
        archive, minimum_area_exclusive=minimum_area_exclusive_px
    )

    source_documents: dict[str, dict[str, Any]] = {}
    for proposal in base.get("proposals", []):
        for raw in proposal.get("contributing_observations", []):
            component_id = str(raw["component_id"])
            previous = source_documents.get(component_id)
            if previous is not None and previous != raw:
                raise PredictionPrefilterError(
                    f"mapped component metadata differs: {component_id}"
                )
            source_documents[component_id] = dict(raw)

    components: list[dict[str, Any]] = []
    cell_parts: list[np.ndarray] = []
    by_file: dict[Path, list[dict[str, Any]]] = defaultdict(list)
    retained_parent_keys: set[tuple[str, int]] = set()
    mapped_parent_keys: set[tuple[str, int]] = set()
    for document in source_documents.values():
        camera_id = str(document["source_camera_id"])
        parent_id = int(document["parent_component_id"])
        source_key = (camera_id.casefold(), parent_id)
        mapped_parent_keys.add(source_key)
        expected_area = area_by_region.get(source_key)
        if expected_area is None:
            raise PredictionPrefilterError(
                f"mapped component has no source region: {camera_id}:R{parent_id}"
            )
        if int(document.get("source_positive_pixels", -1)) != expected_area:
            raise PredictionPrefilterError(
                f"mapped/source areas differ: {camera_id}:R{parent_id}"
            )
        if expected_area <= minimum_area_exclusive_px:
            continue
        retained_parent_keys.add(source_key)
        relative = Path(str(document["surface_cells_file"]))
        path = relative if relative.is_absolute() else run_root / relative
        by_file[path.resolve(strict=True)].append(document)

    for path in sorted(by_file, key=lambda value: str(value).casefold()):
        documents = sorted(by_file[path], key=lambda value: str(value["component_id"]))
        expected_hashes = {str(value["surface_cells_sha256"]) for value in documents}
        if len(expected_hashes) != 1 or sha256_file(path) not in expected_hashes:
            raise PredictionPrefilterError(f"surface-cell checkpoint hash differs: {path}")
        with np.load(path, allow_pickle=False) as archive_file:
            cells = np.asarray(archive_file["cells"], dtype=CELL_DTYPE)
        for document in documents:
            start = int(document["surface_cell_start"])
            count = int(document["surface_cell_count"])
            selected = np.asarray(cells[start:start + count], dtype=CELL_DTYPE)
            if len(selected) != count or not len(selected):
                raise PredictionPrefilterError(
                    f"invalid mapped component cell slice: {document['component_id']}"
                )
            components.append(dict(document))
            cell_parts.append(selected)

    union = _UnionFind(len(components))
    if components:
        all_cells = np.concatenate(cell_parts)
        owners = np.concatenate([
            np.full(len(values), index, dtype=np.uint32)
            for index, values in enumerate(cell_parts)
        ])
        order = np.argsort(all_cells, order=CELL_DTYPE.names, kind="stable")
        ordered_cells = all_cells[order]
        ordered_owners = owners[order]
        changed = np.ones(len(ordered_cells), dtype=np.bool_)
        if len(ordered_cells) > 1:
            changed[1:] = False
            for field in CELL_DTYPE.names or ():
                changed[1:] |= ordered_cells[field][1:] != ordered_cells[field][:-1]
        starts = np.flatnonzero(changed)
        ends = np.append(starts[1:], len(ordered_cells))
        for start, end in zip(starts, ends, strict=True):
            if end - start < 2:
                continue
            group_owners = np.unique(ordered_owners[start:end])
            for owner in group_owners[1:]:
                union.union(int(group_owners[0]), int(owner))
        by_parent: dict[tuple[str, int], list[int]] = defaultdict(list)
        for index, component in enumerate(components):
            by_parent[(
                str(component["observation_id"]),
                int(component["parent_component_id"]),
            )].append(index)
        for indexes in by_parent.values():
            for offset, first in enumerate(indexes):
                for second in indexes[offset + 1:]:
                    if SemanticPredictionProjectionPipeline._component_shared_real_edge(
                        cell_parts[first], cell_parts[second], mesh
                    ):
                        union.union(first, second)

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(components)):
        groups[union.find(index)].append(index)
    proposals: list[dict[str, Any]] = []
    proposal_cells: list[np.ndarray] = []
    proposal_offsets = [0]
    ordered_groups = sorted(
        groups.values(),
        key=lambda values: min(str(components[index]["component_id"]) for index in values),
    )
    for member_indexes in ordered_groups:
        members = sorted(
            (components[index] for index in member_indexes),
            key=lambda value: str(value["component_id"]),
        )
        cells = _cells_unique(np.concatenate([
            cell_parts[index] for index in member_indexes
        ]))
        member_ids = [str(value["component_id"]) for value in members]
        proposal_id = "a3p_" + canonical_json_sha256({
            "mesh_sha256": mesh.mesh_sha256,
            "members": member_ids,
            "surface_cell_schema": SURFACE_CELL_SCHEMA,
        })[:32]
        representative = max(
            members,
            key=lambda value: (
                int(value["mapped_pixel_count"]), str(value["component_id"])
            ),
        )
        bounds = np.asarray([value["bounds_local"] for value in members], dtype=np.float64)
        cameras = sorted({str(value["source_camera_id"]) for value in members})
        reasons = sorted({
            str(reason) for value in members for reason in value.get("reason_codes", [])
        })
        confidence_values = [
            float(value["prediction_confidence"])
            for value in members if value.get("prediction_confidence") is not None
        ]
        confidence = max(confidence_values) if confidence_values else None
        face_ids = np.unique(cells["face_id"]).astype(np.uint32)
        proposals.append({
            "schema_version": "annotation_reprojection_surface_prediction_v1",
            "region_id": proposal_id,
            "observation_origin": "model_prediction_source_area_prefiltered",
            "is_ground_truth": False,
            "class_id": 0,
            "instance_identity": "derived_connected_surface_proposal",
            "status": "needs_review" if reasons else "unreviewed",
            "reason_codes": reasons,
            "prediction_confidence": confidence,
            "confidence_kind": (
                "maximum_contributing_region_mean_raw_model_score"
                if confidence is not None else "unavailable_binary_semantic"
            ),
            "confidence_calibration": (
                "raw_model_score_not_empirically_calibrated_probability_of_correctness"
                if confidence is not None else None
            ),
            "representative_source_camera_id": representative["source_camera_id"],
            "normalized_polygon": representative["normalized_polygon"],
            "source_mask_rle": representative["source_mask_rle"],
            "accepted_face_ids": [int(value) for value in face_ids],
            "component_ids": member_ids,
            "contributing_observations": members,
            "evidence_support": {
                "supporting_camera_count": len(cameras),
                "supporting_camera_ids": cameras,
                "component_count": len(members),
                "is_model_confidence": False,
                "proposal_confidence_aggregation": (
                    "maximum_active_contributing_region_mean"
                    if confidence is not None else None
                ),
                "source_area_prefilter": {
                    "minimum_area_rule": f"area_pixels > {minimum_area_exclusive_px}",
                    "minimum_contributing_source_area_px": min(
                        int(value["source_positive_pixels"]) for value in members
                    ),
                },
            },
            "surface_area_m2": surface_cell_area_m2(mesh, cells),
            "surface_cell_count": int(len(cells)),
            "surface_cell_start": proposal_offsets[-1],
            "bounds_local": [
                bounds[:, 0].min(axis=0).tolist(),
                bounds[:, 1].max(axis=0).tolist(),
            ],
        })
        proposal_cells.append(cells)
        proposal_offsets.append(proposal_offsets[-1] + len(cells))

    cells_path = output_root / "prediction_surface_proposal_cells.npz"
    cells_hash = atomic_write_npz(
        cells_path,
        cells=(
            np.concatenate(proposal_cells)
            if proposal_cells else np.empty(0, dtype=CELL_DTYPE)
        ),
        proposal_offsets=np.asarray(proposal_offsets, dtype=np.uint64),
    )
    run_identity = canonical_json_sha256({
        "base_run_identity": base["run_identity"],
        "base_prediction_review_sha256": sha256_file(base_prediction_review),
        "prefilter": prefilter,
        "fusion": "exact_surface_cell_and_real_mesh_edge_refusion_v1",
    })
    prefilter.update({
        "base_prediction_review": str(base_prediction_review),
        "base_prediction_review_sha256": sha256_file(base_prediction_review),
        "mapped_source_region_count_before_prefilter": len(mapped_parent_keys),
        "mapped_source_region_count_after_prefilter": len(retained_parent_keys),
        "retained_source_regions_without_mapped_surface": (
            int(prefilter["retained_source_region_count"]) - len(retained_parent_keys)
        ),
        "mapped_surface_fragment_count_after_prefilter": len(components),
        "fused_3d_proposal_count_after_prefilter": len(proposals),
        "reuse_equivalence": (
            "source components project independently; immutable retained component "
            "surface cells were refused after the pre-projection source-area gate"
        ),
    })
    atomic_write_json(output_root / "prefilter_summary.json", prefilter)
    review = {
        "schema_version": "annotation_reprojection_prediction_inspection_review_v2",
        "review_mode": "prediction_inspection",
        "analysis_mode": "independent_prediction_review",
        "run_identity": run_identity,
        # Contributors continue to reference immutable component checkpoints in
        # the base run. The session itself remains isolated beside this manifest.
        "run_root": str(run_root),
        "cache_root": str(base["cache_root"]),
        "mesh_obj": str(base["mesh_obj"]),
        "mesh_cache_root": str(mesh_root),
        "mesh_sha256": mesh.mesh_sha256,
        "camera_csv": str(base["camera_csv"]),
        "image_root": str(base.get("image_root", "")),
        "predictions_jsonl": str(archive),
        "prediction_jsonl_sha256": prefilter["prediction_archive_sha256"],
        "surface_coordinate_system": base["surface_coordinate_system"],
        "surface_cells_file": str(cells_path),
        "surface_cells_sha256": cells_hash,
        "camera_registry": base["camera_registry"],
        "class_catalog": base["class_catalog"],
        "proposals": proposals,
        "prefilter": prefilter,
        "summary": {
            "camera_count": int(base["summary"]["camera_count"]),
            "prediction_count": int(base["summary"]["prediction_count"]),
            "nonempty_prediction_count": int(base["summary"]["nonempty_prediction_count"]),
            "empty_prediction_count": int(base["summary"]["empty_prediction_count"]),
            "raw_source_region_count": int(prefilter["raw_source_region_count"]),
            "retained_source_region_count": int(prefilter["retained_source_region_count"]),
            "mapped_source_region_count": len(retained_parent_keys),
            "source_component_count": len(components),
            "proposal_count": len(proposals),
        },
        "ground_truth": {
            "loaded": False,
            "role": "not_loaded",
            "reason": "independent_prediction_review",
        },
    }
    review_path = output_root / "prediction_review.json"
    atomic_write_json(review_path, review)
    repository = Path(__file__).resolve().parents[2]
    launcher = (
        "@echo off\r\n"
        "@chcp 65001 >nul\r\n"
        "setlocal\r\n"
        f"set \"ANNOTATION_REPROJECTION_ROOT={repository}\"\r\n"
        f"set \"PYTHONPATH={repository / 'src'}\"\r\n"
        f'"{Path(sys.executable).resolve()}" -m '
        "annotation_reprojection.reviewer.qt_app "
        f'--prediction-review "{review_path}"\r\n'
        "if errorlevel 1 pause\r\n"
    )
    atomic_write_bytes(
        output_root / "Open_Prefiltered_Prediction_Review.bat",
        launcher.encode("utf-8-sig"),
    )
    return review_path

