from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import LoadedConfiguration
from .hashing import atomic_write_json
from .policy import evaluate_candidate
from .rle import decode_binary_mask


def _payloads(root: Path, stage: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in sorted((root / "checkpoints" / stage).glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        result[path.stem] = document["payload"]
    return result


def _legacy_faces(record: dict[str, Any]) -> set[int]:
    return {
        int(face)
        for component in record.get("evidence_components", [])
        if component.get("status") == "accepted"
        for face in component.get("primitive_ids", [])
    }


def _candidate_masks(payload: dict[str, Any]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for candidate in payload.get("candidates", []):
        masks = [
            decode_binary_mask(component["mask_rle"])
            for component in candidate.get("components", [])
            if "mask_rle" in component
        ]
        if masks:
            union = np.zeros_like(masks[0], dtype=bool)
            for mask in masks:
                union |= mask
            result[candidate["region_id"]] = union
    return result


def _decision_statuses(payload: dict[str, Any], policy: dict[str, Any]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for candidate in payload.get("candidates", []):
        statuses = [
            evaluate_candidate(
                component["geometry_metrics"], component["appearance_metrics"], policy
            ).status
            for component in candidate.get("components", [])
            if "geometry_metrics" in component and "appearance_metrics" in component
        ]
        result[candidate["region_id"]] = sorted(statuses)
    return result


def _boundary_distances(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    union = first | second
    ys, xs = np.nonzero(union)
    if not len(xs):
        return 0.0, 0.0
    x0, x1 = max(0, int(xs.min()) - 2), min(first.shape[1], int(xs.max()) + 3)
    y0, y1 = max(0, int(ys.min()) - 2), min(first.shape[0], int(ys.max()) + 3)
    a = first[y0:y1, x0:x1].astype(np.uint8)
    b = second[y0:y1, x0:x1].astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    edge_a = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, kernel).astype(bool)
    edge_b = cv2.morphologyEx(b, cv2.MORPH_GRADIENT, kernel).astype(bool)
    distance_a = cv2.distanceTransform((~edge_a).astype(np.uint8), cv2.DIST_L2, 5)
    distance_b = cv2.distanceTransform((~edge_b).astype(np.uint8), cv2.DIST_L2, 5)
    distances = np.concatenate((distance_b[edge_a], distance_a[edge_b]))
    return (
        float(np.quantile(distances, 0.95)) if len(distances) else 0.0,
        float(np.max(distances, initial=0.0)),
    )


def validate_equivalence(
    configuration: LoadedConfiguration,
    *,
    baseline_name: str,
    candidate_name: str,
) -> tuple[Path, dict[str, Any]]:
    baseline = configuration.paths.run_root / baseline_name
    candidate = configuration.paths.run_root / candidate_name
    baseline_manifest = json.loads((baseline / "input_manifest.json").read_text(encoding="utf-8"))
    candidate_manifest = json.loads((candidate / "input_manifest.json").read_text(encoding="utf-8"))
    failures: list[dict[str, Any]] = []
    if baseline_manifest["input_identity"] != candidate_manifest["input_identity"]:
        failures.append({"gate": "input_identity", "detail": "raw/effective inputs differ"})

    legacy_source = _payloads(baseline, "surface_evidence")
    fast_source = _payloads(candidate, "implicit_surface_evidence")
    compared_labels = 0
    for camera_id in sorted(set(legacy_source) & set(fast_source)):
        legacy_records = {
            item["label"]["region_id"]: item for item in legacy_source[camera_id]["labels"]
        }
        fast_records = {
            item["label"]["region_id"]: item for item in fast_source[camera_id]["labels"]
        }
        for region_id in sorted(set(legacy_records) & set(fast_records)):
            compared_labels += 1
            legacy = legacy_records[region_id]
            fast = fast_records[region_id]
            if legacy["label"]["effective_coordinate_fingerprint"] != fast["label"]["effective_coordinate_fingerprint"]:
                failures.append({"gate": "effective_coordinates", "region_id": region_id})
            if _legacy_faces(legacy) != set(int(value) for value in fast["accepted_face_ids"]):
                failures.append({"gate": "accepted_faces", "region_id": region_id})
            if float(fast["source_roundtrip_max_error_px"]) > 0.25 + 1e-6 and not fast.get("legacy_fragments"):
                failures.append({"gate": "source_roundtrip", "region_id": region_id})

    legacy_targets = _payloads(baseline, "candidate_store")
    fast_targets = _payloads(candidate, "candidate_store")
    compared_target_masks = 0
    for camera_id in sorted(set(legacy_targets) & set(fast_targets)):
        legacy_masks = _candidate_masks(legacy_targets[camera_id])
        fast_masks = _candidate_masks(fast_targets[camera_id])
        for region_id in sorted(legacy_masks):
            if region_id not in fast_masks:
                failures.append(
                    {"gate": "candidate_false_negative", "camera_id": camera_id, "region_id": region_id}
                )
                continue
            compared_target_masks += 1
            first, second = legacy_masks[region_id], fast_masks[region_id]
            intersection = int(np.count_nonzero(first & second))
            union = int(np.count_nonzero(first | second))
            iou = intersection / max(1, union)
            difference = int(np.count_nonzero(first ^ second))
            area = int(np.count_nonzero(first))
            p95, maximum = _boundary_distances(first, second)
            if area >= 256 and (iou < 0.999 or p95 > 0.5 + 1e-6 or maximum > 1.0 + 1e-6):
                failures.append(
                    {
                        "gate": "ordinary_mask_fidelity", "camera_id": camera_id,
                        "region_id": region_id, "iou": iou,
                        "boundary_p95_px": p95, "boundary_max_px": maximum,
                    }
                )
            if 16 <= area < 256 and difference > 1:
                failures.append(
                    {"gate": "small_mask_fidelity", "camera_id": camera_id, "region_id": region_id, "different_pixels": difference}
                )
        legacy_status = _decision_statuses(legacy_targets[camera_id], configuration.policy)
        fast_status = _decision_statuses(fast_targets[camera_id], configuration.policy)
        for region_id in sorted(set(legacy_status) & set(fast_status)):
            if legacy_status[region_id] != fast_status[region_id]:
                failures.append(
                    {"gate": "policy_decision", "camera_id": camera_id, "region_id": region_id, "baseline": legacy_status[region_id], "candidate": fast_status[region_id]}
                )
    document = {
        "schema_version": "approach3_fast_equivalence_v1",
        "baseline_run": baseline_name,
        "candidate_run": candidate_name,
        "input_identity_matches": baseline_manifest["input_identity"] == candidate_manifest["input_identity"],
        "compared_source_labels": compared_labels,
        "compared_target_masks": compared_target_masks,
        "failure_count": len(failures),
        "failures": failures,
        "status": "valid" if not failures else "failed",
    }
    output = candidate / "equivalence" / "equivalence.json"
    atomic_write_json(output, document)
    return output, document

