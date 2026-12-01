from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw

from .config import LoadedConfiguration
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .inputs import load_cameras
from .learned_verifier import DiskLightGlueBorderlineVerifier
from .models import CandidateDecision
from .policy import PrecomputedBorderlineVerifier, camera_is_eligible, evaluate_candidate
from .rle import decode_binary_mask

# Sampling and execution defaults.
REVIEW_PARAM_DIAGNOSTIC_CROP_INTEGER_LIMIT = 16


# Sampling and execution defaults.
REVIEW_PARAM_DIAGNOSTIC_CROP_PADDING = 0.2


# Module parameters. Explicit configuration overrides take precedence.
REVIEW_DEFAULT_ENABLED = False
REVIEW_DEFAULT_IMAGE_AVAILABLE = False
REVIEW_DEFAULT_MINIMUM_MATCHES = 12
REVIEW_DEFAULT_COVERAGE_PIXELS = 0
REVIEW_DEFAULT_EXTENT_PX = 0
REVIEW_DEFAULT_VISIBLE_FRACTION = 0



class ReviewExportError(RuntimeError):
    pass


def _candidate_files(run_root: Path) -> list[Path]:
    return sorted(
        (run_root / "checkpoints" / "candidate_store").glob("*.json"),
        key=lambda path: path.name.casefold(),
    )


def _decision_to_dict(decision: CandidateDecision) -> dict[str, Any]:
    return {
        "status": decision.status,
        "reason_codes": list(decision.reason_codes),
        "score": decision.score,
        "geometry_metrics": decision.geometry_metrics,
        "appearance_metrics": decision.appearance_metrics,
    }


def evaluate_policy(configuration: LoadedConfiguration, policy: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    run_name = configuration.pipeline["checkpoints"]["run_name"]
    run_root = configuration.paths.run_root / run_name
    input_manifest_path = run_root / "input_manifest.json"
    if not input_manifest_path.is_file():
        raise ReviewExportError("input preparation has not completed")
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    candidate_files = _candidate_files(run_root)
    if not candidate_files:
        raise ReviewExportError("candidate checkpoint is empty")

    alias_path = run_root / "exact_surface_overlap_groups.json"
    alias_document = (
        json.loads(alias_path.read_text(encoding="utf-8"))
        if alias_path.exists()
        else {
            "aliases": {label["region_id"]: label["region_id"] for label in input_manifest["labels"]},
            "groups": {label["region_id"]: [label["region_id"]] for label in input_manifest["labels"]},
        }
    )
    aliases = alias_document["aliases"]
    camera_index: dict[str, Any] | None = None
    label_by_canonical: dict[str, dict[str, Any]] = {}
    for label in input_manifest["labels"]:
        label_by_canonical.setdefault(aliases.get(label["region_id"], label["region_id"]), label)
    learned_policy = policy.get("learned_borderline", {})
    deferred_verifier = (
        DiskLightGlueBorderlineVerifier(
            minimum_matches=int(learned_policy.get("minimum_matches", REVIEW_DEFAULT_MINIMUM_MATCHES))
        )
        if bool(learned_policy.get("enabled", REVIEW_DEFAULT_ENABLED))
        else None
    )
    learned_cache_root = run_root / "review" / "learned_cache"
    source_cameras_by_region: dict[str, set[str]] = defaultdict(set)
    for label in input_manifest["labels"]:
        canonical = aliases.get(label["region_id"], label["region_id"])
        source_cameras_by_region[canonical].add(label["source_camera_id"])
    evaluated_cameras: list[dict[str, Any]] = []
    accepted_by_region: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rejected_by_region: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for path in candidate_files:
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        payload = checkpoint["payload"]
        candidate_decisions: list[CandidateDecision] = []
        candidates: list[dict[str, Any]] = []
        for candidate in payload.get("candidates", []):
            if candidate["capture_status"] != "captured":
                is_subresolution = (
                    float(candidate.get("coverage_pixels", REVIEW_DEFAULT_COVERAGE_PIXELS))
                    < float(policy["meaningful_resolution"]["minimum_pixels"])
                    or float(candidate.get("extent_px", REVIEW_DEFAULT_EXTENT_PX))
                    < float(policy["meaningful_resolution"]["minimum_extent_px"])
                )
                decision = CandidateDecision(
                    status="subresolution" if is_subresolution else "reject_geometry",
                    reason_codes=(
                        "below_meaningful_resolution"
                        if is_subresolution
                        else "below_permissive_visibility_floor",
                    ),
                    geometry_metrics={
                        "visible_pixels": float(candidate.get("coverage_pixels", REVIEW_DEFAULT_COVERAGE_PIXELS)),
                        "projected_extent_px": float(candidate.get("extent_px", REVIEW_DEFAULT_EXTENT_PX)),
                        "visible_fraction": float(candidate.get("visible_fraction", REVIEW_DEFAULT_VISIBLE_FRACTION)),
                    },
                    appearance_metrics={},
                    score=0.0,
                )
                component_records = [{"component_id": None, "decision": _decision_to_dict(decision)}]
                candidate_decisions.append(decision)
            else:
                component_records = []
                for component in candidate.get("components", []):
                    learned_status = component.get("learned_verification", "unavailable")
                    if learned_status == "deferred_policy_stage" and deferred_verifier is not None:
                        provisional = evaluate_candidate(
                            component["geometry_metrics"], component["appearance_metrics"], policy
                        )
                        if "borderline_gradient_retention" in provisional.reason_codes:
                            if camera_index is None:
                                camera_index = {
                                    camera.camera_id: camera
                                    for camera in load_cameras(
                                        configuration.paths.camera_csv,
                                        configuration.paths.image_root,
                                    )
                                }
                            cache_identity = canonical_json_sha256(
                                {
                                    "verifier": deferred_verifier.verifier_id,
                                    "camera": payload["camera_id"],
                                    "region": candidate["region_id"],
                                    "component": component["component_id"],
                                    "mask": component["mask_rle"],
                                }
                            )
                            cache_path = learned_cache_root / f"{cache_identity}.json"
                            if cache_path.is_file():
                                learned_result = json.loads(cache_path.read_text(encoding="utf-8"))["result"]
                            else:
                                source_label = label_by_canonical[candidate["region_id"]]
                                source_camera = camera_index.get(source_label["source_camera_id"])
                                target_camera = camera_index.get(payload["camera_id"])
                                learned_result = deferred_verifier.verify(
                                    {
                                        "source_image_path": (
                                            source_camera.image_path if source_camera else None
                                        ),
                                        "target_image_path": (
                                            target_camera.image_path if target_camera else None
                                        ),
                                        "source_polygon": source_label["pixel_vertices"],
                                        "target_mask": decode_binary_mask(component["mask_rle"]),
                                    }
                                )
                                if learned_result is not None:
                                    atomic_write_json(cache_path, {"result": learned_result})
                            learned_status = (
                                "pass" if learned_result is True
                                else "reject" if learned_result is False
                                else "unavailable"
                            )
                    precomputed = (
                        True if learned_status == "pass"
                        else False if learned_status == "reject"
                        else None
                    )
                    decision = evaluate_candidate(
                        component["geometry_metrics"],
                        component["appearance_metrics"],
                        policy,
                        borderline_verifier=PrecomputedBorderlineVerifier(precomputed),
                    )
                    candidate_decisions.append(decision)
                    component_records.append(
                        {
                            "component_id": component["component_id"],
                            "mask_rle": component["mask_rle"],
                            "decision": _decision_to_dict(decision),
                        }
                    )
            accepted = any(
                record["decision"]["status"] == "accepted" for record in component_records
            )
            aggregate_score = max(
                (float(record["decision"]["score"]) for record in component_records),
                default=0.0,
            )
            record = {
                "region_id": candidate["region_id"],
                "camera_id": payload["camera_id"],
                "is_source_camera": payload["camera_id"].casefold()
                in {
                    value.casefold()
                    for value in source_cameras_by_region.get(candidate["region_id"], set())
                },
                "accepted_component_present": accepted,
                "aggregate_score": aggregate_score,
                "components": component_records,
            }
            candidates.append(record)

        eligible = camera_is_eligible(candidate_decisions, policy)
        camera_record = {
            "camera_id": payload["camera_id"],
            "image_available": payload.get("image_available", REVIEW_DEFAULT_IMAGE_AVAILABLE),
            "image_name": payload.get("image_name"),
            "camera_center_world": payload.get("camera_center_world"),
            "camera_optical_axis_world": payload.get("camera_optical_axis_world"),
            "eligible": eligible,
            "candidates": candidates,
        }
        evaluated_cameras.append(camera_record)
        for candidate in candidates:
            indexed = {"camera": camera_record, "candidate": candidate}
            if eligible and candidate["accepted_component_present"] and not candidate["is_source_camera"]:
                accepted_by_region[candidate["region_id"]].append(indexed)
            elif not candidate["is_source_camera"]:
                rejected_by_region[candidate["region_id"]].append(indexed)

    selection_policy = policy["selection"]
    maximum = int(selection_policy["maximum_suggestions_per_region"])
    minimum_separation = np.deg2rad(float(selection_policy["minimum_camera_direction_separation_degrees"]))
    selected_by_region: dict[str, list[str]] = {}
    for region_id in source_cameras_by_region:
        ranked = sorted(
            accepted_by_region.get(region_id, []),
            key=lambda item: (-item["candidate"]["aggregate_score"], item["camera"]["camera_id"]),
        )
        selected: list[dict[str, Any]] = []
        selected_axes: list[np.ndarray] = []
        for item in ranked:
            axis_value = item["camera"].get("camera_optical_axis_world")
            axis = np.asarray(axis_value, dtype=np.float64) if axis_value is not None else None
            if axis is not None and selected_axes:
                angles = [
                    np.arccos(np.clip(float(np.dot(axis, previous) / (np.linalg.norm(axis)*np.linalg.norm(previous))), -1.0, 1.0))
                    for previous in selected_axes
                ]
                if all(angle < minimum_separation for angle in angles):
                    continue
            selected.append(item)
            if axis is not None:
                selected_axes.append(axis)
            if len(selected) == maximum:
                break
        selected_by_region[region_id] = [item["camera"]["camera_id"] for item in selected]

    selected_camera_ids = sorted({camera for values in selected_by_region.values() for camera in values})
    retain_rejected = int(selection_policy["retain_top_rejected_per_region"])
    top_rejected = {
        region_id: [
            {
                "camera_id": item["camera"]["camera_id"],
                "components": item["candidate"]["components"],
            }
            for item in sorted(
                rejected_by_region.get(region_id, []),
                key=lambda item: (-item["candidate"]["aggregate_score"], item["camera"]["camera_id"]),
            )[:retain_rejected]
        ]
        for region_id in source_cameras_by_region
    }

    policy_identity = canonical_json_sha256(policy)
    output_root = run_root / "review" / f"policy_{policy_identity[:16]}"
    output_root.mkdir(parents=True, exist_ok=True)
    document = {
        "schema_version": "approach3_policy_evaluation_v1",
        "policy_sha256": policy_identity,
        "input_identity": input_manifest["input_identity"],
        "provisional_development_snapshot": input_manifest["provisional_development_snapshot"],
        "selected_camera_ids": selected_camera_ids,
        "selected_cameras_by_region": selected_by_region,
        "shortages": {
            region_id: maximum - len(cameras)
            for region_id, cameras in selected_by_region.items()
            if len(cameras) < maximum
        },
        "top_rejected_by_region": top_rejected,
        "exact_surface_overlap_groups": alias_document.get("groups", {}),
        "camera_evaluations": evaluated_cameras,
    }
    path = output_root / "policy_evaluation.json"
    atomic_write_json(path, document)
    return path, document


def _overlay_image(image: Image.Image, masks: list[np.ndarray]) -> Image.Image:
    base = image.convert("RGBA")
    union = np.zeros((image.height, image.width), dtype=bool)
    for mask in masks:
        union |= mask
    overlay = np.zeros((image.height, image.width, 4), dtype=np.uint8)
    overlay[union] = (255, 45, 35, 105)
    composited = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    return composited.convert("RGB")


def _diagnostic_crop(image: Image.Image, masks: list[np.ndarray], caption: str) -> Image.Image | None:
    if not masks:
        return None
    union = np.zeros((image.height, image.width), dtype=bool)
    for mask in masks:
        union |= mask
    ys, xs = np.nonzero(union)
    if not len(xs):
        return None
    padding = max(REVIEW_PARAM_DIAGNOSTIC_CROP_INTEGER_LIMIT, int(REVIEW_PARAM_DIAGNOSTIC_CROP_PADDING * max(xs.max()-xs.min()+1, ys.max()-ys.min()+1)))
    x0, x1 = max(0, int(xs.min())-padding), min(image.width, int(xs.max())+padding+1)
    y0, y1 = max(0, int(ys.min())-padding), min(image.height, int(ys.max())+padding+1)
    crop_image = image.crop((x0, y0, x1, y1))
    crop_masks = [mask[y0:y1, x0:x1] for mask in masks]
    overlay = _overlay_image(crop_image, crop_masks)
    overlay.thumbnail((320, 216), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (320, 240), (30, 30, 30))
    tile.paste(overlay, ((320-overlay.width)//2, 0))
    ImageDraw.Draw(tile).text((6, 220), caption[:48], fill=(255, 210, 75))
    return tile


def export_review(configuration: LoadedConfiguration, policy: dict[str, Any]) -> Path:
    evaluation_path, evaluation = evaluate_policy(configuration, policy)
    run_name = configuration.pipeline["checkpoints"]["run_name"]
    run_root = configuration.paths.run_root / run_name
    output_root = evaluation_path.parent
    overlay_root = output_root / "overlays"
    overlay_root.mkdir(parents=True, exist_ok=True)
    input_manifest = json.loads((run_root / "input_manifest.json").read_text(encoding="utf-8"))
    class_catalog = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "configs" / "classes.yaml").read_text(encoding="utf-8")
    )
    cameras = load_cameras(configuration.paths.camera_csv, configuration.paths.image_root)
    camera_index = {camera.camera_id: camera for camera in cameras}
    evaluation_index = {item["camera_id"]: item for item in evaluation["camera_evaluations"]}
    selected_observations: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    for camera_id in evaluation["selected_camera_ids"]:
        camera = camera_index[camera_id]
        camera_record = evaluation_index[camera_id]
        if camera.image_path is None:
            continue
        masks: list[np.ndarray] = []
        observations: list[dict[str, Any]] = []
        for candidate in camera_record["candidates"]:
            for component in candidate["components"]:
                if component["decision"]["status"] == "accepted" and "mask_rle" in component:
                    mask = decode_binary_mask(component["mask_rle"])
                    masks.append(mask)
                    observation = {
                        "region_id": candidate["region_id"],
                        "camera_id": camera_id,
                        "component_id": component["component_id"],
                        "mask_rle": component["mask_rle"],
                        "decision": component["decision"],
                        "review_state": "unreviewed",
                    }
                    observations.append(observation)
                    selected_observations.append(observation)
        relative_overlay = Path("overlays") / f"{camera_id}.jpg"
        _overlay_image(Image.open(camera.image_path), masks).save(
            output_root / relative_overlay, quality=92, subsampling=0
        )
        images.append(
            {
                "camera_id": camera_id,
                "image_name": camera.image_path.name,
                "overlay_relative_path": relative_overlay.as_posix(),
                "observation_count": len(observations),
            }
        )

    diagnostic_root = output_root / "diagnostics"
    diagnostic_root.mkdir(parents=True, exist_ok=True)
    diagnostic_sheets: dict[str, str] = {}
    for region_id, rejected in evaluation["top_rejected_by_region"].items():
        tiles: list[Image.Image] = []
        for item in rejected:
            camera = camera_index.get(item["camera_id"])
            if camera is None or camera.image_path is None:
                continue
            masks = [
                decode_binary_mask(component["mask_rle"])
                for component in item["components"]
                if "mask_rle" in component
            ]
            reasons = sorted(
                {
                    reason
                    for component in item["components"]
                    for reason in component["decision"].get("reason_codes", [])
                }
            )
            tile = _diagnostic_crop(
                Image.open(camera.image_path).convert("RGB"),
                masks,
                f"{camera.camera_id}: {','.join(reasons)}",
            )
            if tile is not None:
                tiles.append(tile)
        if tiles:
            sheet = Image.new("RGB", (320 * len(tiles), 240), (20, 20, 20))
            for index, tile in enumerate(tiles):
                sheet.paste(tile, (320*index, 0))
            relative = Path("diagnostics") / f"{region_id}.jpg"
            sheet.save(output_root / relative, quality=90, subsampling=0)
            diagnostic_sheets[region_id] = relative.as_posix()

    source_observations = [
        {
            "region_id": label["region_id"],
            "camera_id": label["source_camera_id"],
            "class_id": label["class_id"],
            "normalized_vertices": label["normalized_vertices"],
            "pixel_vertices": label["pixel_vertices"],
            "effective_coordinate_fingerprint": label["effective_coordinate_fingerprint"],
            "human_verified_source": True,
            "label_enlargement_factor": 1.0,
        }
        for label in input_manifest["labels"]
    ]
    surface_stage = (
        "implicit_surface_evidence"
        if (run_root / "checkpoints" / "implicit_surface_evidence.manifest.json").is_file()
        else "surface_evidence"
    )
    review = {
        "schema_version": "approach3_projection_review_v1",
        "project_id": input_manifest["project_id"],
        "class_ids": [0],
        "class_catalog": class_catalog["classes"],
        "label_enlargement_factor": 1.0,
        "input_identity": input_manifest["input_identity"],
        "policy_sha256": evaluation["policy_sha256"],
        "provisional_development_snapshot": input_manifest["provisional_development_snapshot"],
        "authoritative_artifacts": {
            "surface_evidence_manifest": f"checkpoints/{surface_stage}.manifest.json",
            "surface_evidence_representation": (
                "implicit_source_projection_v2"
                if surface_stage == "implicit_surface_evidence"
                else "triangle_local_fragments_v1"
            ),
            "candidate_store_manifest": "checkpoints/candidate_store.manifest.json",
            "policy_evaluation": evaluation_path.name,
        },
        "images": images,
        "source_observations": source_observations,
        "selected_target_observations": selected_observations,
        "selected_cameras_by_region": evaluation["selected_cameras_by_region"],
        "exact_surface_overlap_groups": evaluation.get("exact_surface_overlap_groups", {}),
        "shortages": evaluation["shortages"],
        "diagnostic_contact_sheets": diagnostic_sheets,
        "review_state": {"status": "unreviewed", "revision": 1, "edits": []},
        "future_reviewer_contract": {
            "camera_alignment_revision_field": "reserved",
            "surface_paint_edit_field": "reserved",
            "observation_decision_override_field": "reserved",
        },
    }
    output = output_root / "approach3_projection_review.json"
    atomic_write_json(output, review)
    atomic_write_json(
        output_root / "summary.json",
        {
            "schema_version": "approach3_review_summary_v1",
            "source_region_count": len(source_observations),
            "selected_image_count": len(images),
            "selected_target_component_count": len(selected_observations),
            "shortage_region_count": len(evaluation["shortages"]),
            "review_json_sha256": sha256_file(output),
        },
    )
    return output
