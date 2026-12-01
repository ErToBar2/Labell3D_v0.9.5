from __future__ import annotations

import csv
import io
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
import yaml
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .config import repository_root
from .dataset_constructor import (
    UniversalDatasetConstructor,
    _json,
    load_constructor_configuration,
)
from .hashing import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json_sha256,
    sha256_file,
)
from .human_plus_4_nr import _bridge_spec, _payload
from .metrics import transverse_width_p20
from .rle import decode_binary_mask_roi
from .semantic_experiment import HumanPolygon, _human_polygons


CONFIG_SCHEMA = "annotation_reprojection_completion_audit_config_v1"
MANIFEST_SCHEMA = "annotation_reprojection_completion_audit_manifest_v1"
STAGES = ("B1-physical", "B2-filtered")


class CompletionAuditError(RuntimeError):
    pass


@dataclass(frozen=True)
class AuditMask:
    image_shape: tuple[int, int]
    x: int
    y: int
    values: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.bool_)
        if values.ndim != 2:
            raise ValueError("audit mask must be two-dimensional")
        height, width = self.image_shape
        if (
            self.x < 0
            or self.y < 0
            or self.x + values.shape[1] > width
            or self.y + values.shape[0] > height
        ):
            raise ValueError("audit mask ROI exceeds its image")
        object.__setattr__(self, "values", values)

    @property
    def width(self) -> int:
        return int(self.values.shape[1])

    @property
    def height(self) -> int:
        return int(self.values.shape[0])

    @property
    def pixels(self) -> int:
        return int(np.count_nonzero(self.values))

    @property
    def bbox_xyxy(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.width, self.y + self.height


@dataclass(frozen=True)
class AuditReference:
    reference_id: str
    bridge_id: str
    site_folder: str
    camera_id: str
    source_path: Path
    source_line_number: int
    source_line_sha256: str
    quality: str
    source_status: str
    reason_codes: tuple[str, ...]
    mask: AuditMask
    metrics: Mapping[str, Any]


@dataclass(frozen=True)
class AuditProposal:
    proposal_id: str
    stage: str
    bridge_id: str
    camera_id: str
    canonical_region_id: str
    source_region_ids: tuple[str, ...]
    nominated: bool
    camera_status: str
    component_count: int
    accepted_component_count: int
    decision_status_counts: Mapping[str, int]
    authoritative_mask: AuditMask | None
    mask: AuditMask | None
    physical_pixels_before_exclusion: int
    metrics: Mapping[str, float | None]


@dataclass(frozen=True)
class AuditConfiguration:
    config_file: Path
    audit_id: str
    constructor_config: Path
    constructor_paths: Path
    b4_config: Path
    visibility_evidence: Path
    completion_timing: Path
    b1_root: Path
    b2_root: Path
    b4_root: Path
    output_root: Path
    evaluation: Mapping[str, Any]
    expectations: Mapping[str, Any]
    raw: Mapping[str, Any]


def _resolved(root: Path, value: Any, *, must_exist: bool) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise CompletionAuditError("audit path must be a non-empty string")
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise CompletionAuditError(f"audit input is missing: {path}")
    return path


def load_completion_audit_configuration(
    config_file: Path | None = None, *, output_root: Path | None = None
) -> AuditConfiguration:
    root = repository_root()
    path = (config_file or root / "configs" / "completion_audit.yaml").resolve(
        strict=True
    )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CompletionAuditError(f"cannot read completion-audit config: {path}") from exc
    if not isinstance(raw, dict) or raw.get("schema_version") != CONFIG_SCHEMA:
        raise CompletionAuditError("unsupported completion-audit configuration schema")
    inputs = raw.get("inputs")
    evaluation = raw.get("evaluation")
    expectations = raw.get("golden_expectations")
    if not isinstance(inputs, dict) or not isinstance(evaluation, dict):
        raise CompletionAuditError("audit inputs and evaluation must be mappings")
    if not isinstance(expectations, dict):
        raise CompletionAuditError("golden_expectations must be a mapping")
    thresholds = tuple(float(value) for value in evaluation.get("iou_thresholds", ()))
    if not thresholds or thresholds != tuple(sorted(set(thresholds))):
        raise CompletionAuditError("IoU thresholds must be unique and sorted")
    if any(value <= 0.0 or value > 1.0 for value in thresholds):
        raise CompletionAuditError("IoU thresholds must lie in (0, 1]")
    configured_output = output_root.resolve() if output_root else _resolved(
        root, raw.get("output_root"), must_exist=False
    )
    return AuditConfiguration(
        config_file=path,
        audit_id=str(raw.get("audit_id", "")),
        constructor_config=_resolved(root, inputs.get("constructor_config"), must_exist=True),
        constructor_paths=_resolved(root, inputs.get("constructor_paths"), must_exist=True),
        b4_config=_resolved(root, inputs.get("b4_config"), must_exist=True),
        visibility_evidence=_resolved(
            root, inputs.get("human_visibility_evidence"), must_exist=True
        ),
        completion_timing=_resolved(root, inputs.get("completion_timing"), must_exist=True),
        b1_root=_resolved(root, inputs.get("b1_root"), must_exist=True),
        b2_root=_resolved(root, inputs.get("b2_root"), must_exist=True),
        b4_root=_resolved(root, inputs.get("b4_root"), must_exist=True),
        output_root=configured_output,
        evaluation=evaluation,
        expectations=expectations,
        raw=raw,
    )


def crop_mask(mask: AuditMask | None) -> AuditMask | None:
    if mask is None or not mask.values.any():
        return None
    ys, xs = np.nonzero(mask.values)
    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    return AuditMask(
        mask.image_shape,
        mask.x + left,
        mask.y + top,
        mask.values[top:bottom, left:right].copy(),
    )


def polygon_to_mask(
    vertices: Iterable[Iterable[float]], width: int, height: int
) -> AuditMask:
    normalized = np.asarray(list(vertices), dtype=np.float64)
    if normalized.ndim != 2 or normalized.shape[1:] != (2,) or len(normalized) < 3:
        raise ValueError("invalid normalized polygon")
    points = np.rint(normalized * np.asarray([width, height])).astype(np.int32)
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    left, top = np.min(points, axis=0)
    right, bottom = np.max(points, axis=0)
    values = np.zeros((int(bottom - top + 1), int(right - left + 1)), dtype=np.uint8)
    shifted = points - np.asarray([left, top], dtype=np.int32)
    cv2.fillPoly(values, [shifted], 1)
    result = crop_mask(AuditMask((height, width), int(left), int(top), values.astype(bool)))
    if result is None:
        raise ValueError("polygon rasterized to an empty mask")
    return result


def rle_to_mask(document: Mapping[str, Any]) -> AuditMask:
    values, image_shape, offset_xy = decode_binary_mask_roi(dict(document))
    result = crop_mask(
        AuditMask(image_shape, int(offset_xy[0]), int(offset_xy[1]), values)
    )
    if result is None:
        raise ValueError("RLE decoded to an empty mask")
    return result


def union_masks(
    masks: Iterable[AuditMask | None], *, image_shape: tuple[int, int] | None = None
) -> AuditMask | None:
    values = [mask for mask in masks if mask is not None and mask.pixels]
    if not values:
        return None
    shape = image_shape or values[0].image_shape
    if any(mask.image_shape != shape for mask in values):
        raise ValueError("cannot union masks with different image dimensions")
    left = min(mask.x for mask in values)
    top = min(mask.y for mask in values)
    right = max(mask.x + mask.width for mask in values)
    bottom = max(mask.y + mask.height for mask in values)
    output = np.zeros((bottom - top, right - left), dtype=np.bool_)
    for mask in values:
        x0, y0 = mask.x - left, mask.y - top
        output[y0 : y0 + mask.height, x0 : x0 + mask.width] |= mask.values
    return crop_mask(AuditMask(shape, left, top, output))


def subtract_mask(source: AuditMask | None, exclusion: AuditMask | None) -> AuditMask | None:
    if source is None or exclusion is None:
        return source
    if source.image_shape != exclusion.image_shape:
        raise ValueError("cannot subtract masks with different image dimensions")
    left = max(source.x, exclusion.x)
    top = max(source.y, exclusion.y)
    right = min(source.x + source.width, exclusion.x + exclusion.width)
    bottom = min(source.y + source.height, exclusion.y + exclusion.height)
    if left >= right or top >= bottom:
        return source
    output = source.values.copy()
    sy, sx = top - source.y, left - source.x
    ey, ex = top - exclusion.y, left - exclusion.x
    output[sy : sy + bottom - top, sx : sx + right - left] &= ~exclusion.values[
        ey : ey + bottom - top, ex : ex + right - left
    ]
    return crop_mask(AuditMask(source.image_shape, source.x, source.y, output))


def dilate_mask(mask: AuditMask | None, radius: int) -> AuditMask | None:
    if mask is None or radius <= 0:
        return mask
    height, width = mask.image_shape
    left = max(0, mask.x - radius)
    top = max(0, mask.y - radius)
    right = min(width, mask.x + mask.width + radius)
    bottom = min(height, mask.y + mask.height + radius)
    canvas = np.zeros((bottom - top, right - left), dtype=np.uint8)
    x0, y0 = mask.x - left, mask.y - top
    canvas[y0 : y0 + mask.height, x0 : x0 + mask.width] = mask.values
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return crop_mask(AuditMask(mask.image_shape, left, top, cv2.dilate(canvas, kernel) > 0))


def _intersection_pixels(first: AuditMask | None, second: AuditMask | None) -> int:
    if first is None or second is None:
        return 0
    if first.image_shape != second.image_shape:
        raise ValueError("cannot compare masks with different image dimensions")
    left = max(first.x, second.x)
    top = max(first.y, second.y)
    right = min(first.x + first.width, second.x + second.width)
    bottom = min(first.y + first.height, second.y + second.height)
    if left >= right or top >= bottom:
        return 0
    first_values = first.values[
        top - first.y : bottom - first.y, left - first.x : right - first.x
    ]
    second_values = second.values[
        top - second.y : bottom - second.y, left - second.x : right - second.x
    ]
    return int(np.count_nonzero(first_values & second_values))


def confusion_counts(reference: AuditMask | None, prediction: AuditMask | None) -> dict[str, int]:
    true_positive = _intersection_pixels(reference, prediction)
    reference_pixels = reference.pixels if reference is not None else 0
    prediction_pixels = prediction.pixels if prediction is not None else 0
    return {
        "tp": true_positive,
        "fp": prediction_pixels - true_positive,
        "fn": reference_pixels - true_positive,
        "reference_pixels": reference_pixels,
        "prediction_pixels": prediction_pixels,
    }


def rates_from_counts(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    union = tp + fp + fn
    iou = tp / union if union else None
    dice_denominator = 2 * tp + fp + fn
    dice = 2 * tp / dice_denominator if dice_denominator else None
    return {"precision": precision, "recall": recall, "iou": iou, "dice": dice}


def _mask_centroid(mask: AuditMask) -> tuple[float, float]:
    ys, xs = np.nonzero(mask.values)
    return float(np.mean(xs) + mask.x), float(np.mean(ys) + mask.y)


def _compact_pair(
    first: AuditMask, second: AuditMask, padding: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    if first.image_shape != second.image_shape:
        raise ValueError("cannot compare masks with different image dimensions")
    height, width = first.image_shape
    left = max(0, min(first.x, second.x) - padding)
    top = max(0, min(first.y, second.y) - padding)
    right = min(width, max(first.x + first.width, second.x + second.width) + padding)
    bottom = min(height, max(first.y + first.height, second.y + second.height) + padding)
    a = np.zeros((bottom - top, right - left), dtype=np.bool_)
    b = np.zeros_like(a)
    a[first.y - top : first.y - top + first.height, first.x - left : first.x - left + first.width] = first.values
    b[second.y - top : second.y - top + second.height, second.x - left : second.x - left + second.width] = second.values
    return a, b


def boundary_metrics(
    reference: AuditMask, prediction: AuditMask, tolerance_px: int
) -> tuple[float | None, float | None]:
    reference_values, prediction_values = _compact_pair(
        reference, prediction, padding=max(1, tolerance_px + 1)
    )
    kernel3 = np.ones((3, 3), dtype=np.uint8)
    ref_boundary = reference_values & ~cv2.erode(
        reference_values.astype(np.uint8), kernel3, iterations=1
    ).astype(bool)
    pred_boundary = prediction_values & ~cv2.erode(
        prediction_values.astype(np.uint8), kernel3, iterations=1
    ).astype(bool)
    if not ref_boundary.any() or not pred_boundary.any():
        return None, None
    tolerance_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * tolerance_px + 1, 2 * tolerance_px + 1)
    )
    ref_near = cv2.dilate(ref_boundary.astype(np.uint8), tolerance_kernel) > 0
    pred_near = cv2.dilate(pred_boundary.astype(np.uint8), tolerance_kernel) > 0
    precision = float(np.mean(ref_near[pred_boundary]))
    recall = float(np.mean(pred_near[ref_boundary]))
    f_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ref_distance = cv2.distanceTransform((~ref_boundary).astype(np.uint8), cv2.DIST_L2, 5)
    pred_distance = cv2.distanceTransform((~pred_boundary).astype(np.uint8), cv2.DIST_L2, 5)
    distances = np.concatenate((ref_distance[pred_boundary], pred_distance[ref_boundary]))
    hd95 = float(np.quantile(distances, 0.95)) if len(distances) else None
    return f_score, hd95


def mask_metrics(
    reference: AuditMask, prediction: AuditMask, boundary_tolerances: Sequence[int]
) -> dict[str, float | int | None]:
    counts = confusion_counts(reference, prediction)
    rates = rates_from_counts(counts["tp"], counts["fp"], counts["fn"])
    ref_centroid = _mask_centroid(reference)
    pred_centroid = _mask_centroid(prediction)
    centroid = math.dist(ref_centroid, pred_centroid)
    equivalent_diameter = math.sqrt(4.0 * reference.pixels / math.pi)
    result: dict[str, float | int | None] = {
        **counts,
        **rates,
        "reference_coverage": counts["tp"] / reference.pixels,
        "area_ratio": prediction.pixels / reference.pixels,
        "centroid_error_px": centroid,
        "centroid_error_normalized": centroid / equivalent_diameter,
    }
    hd95_values: list[float] = []
    for tolerance in boundary_tolerances:
        boundary_f, hd95 = boundary_metrics(reference, prediction, int(tolerance))
        result[f"boundary_f_{int(tolerance)}px"] = boundary_f
        if hd95 is not None:
            hd95_values.append(hd95)
    result["hd95_px"] = hd95_values[0] if hd95_values else None
    return result


def match_one_to_one(
    references: Sequence[AuditReference],
    proposals: Sequence[AuditProposal],
    *,
    boundary_tolerances: Sequence[int] = (1, 2, 5),
) -> tuple[list[dict[str, Any]], set[int], set[int]]:
    usable = [(index, proposal) for index, proposal in enumerate(proposals) if proposal.mask is not None]
    if not references or not usable:
        return [], set(), set()
    ious = np.zeros((len(references), len(usable)), dtype=np.float64)
    for row, reference in enumerate(references):
        for column, (_proposal_index, proposal) in enumerate(usable):
            intersection = _intersection_pixels(reference.mask, proposal.mask)
            if intersection:
                union = reference.mask.pixels + proposal.mask.pixels - intersection
                ious[row, column] = intersection / union
    size = len(references) + len(usable)
    weights = np.zeros((size, size), dtype=np.float64)
    weights[: len(references), : len(usable)] = ious
    rows, columns = linear_sum_assignment(-weights)
    matches: list[dict[str, Any]] = []
    matched_references: set[int] = set()
    matched_usable: set[int] = set()
    for row, column in zip(rows, columns):
        if row >= len(references) or column >= len(usable) or ious[row, column] <= 0.0:
            continue
        reference = references[int(row)]
        proposal_index, proposal = usable[int(column)]
        metrics = mask_metrics(reference.mask, proposal.mask, boundary_tolerances)
        ranked = np.sort(ious[row])[::-1]
        top_two_margin = float(ranked[0] - ranked[1]) if len(ranked) > 1 else float(ranked[0])
        matches.append(
            {
                "reference_index": int(row),
                "proposal_index": proposal_index,
                "reference_id": reference.reference_id,
                "proposal_id": proposal.proposal_id,
                "top_two_iou_margin": top_two_margin,
                **metrics,
            }
        )
        matched_references.add(int(row))
        matched_usable.add(int(column))
    proposal_indices = {usable[index][0] for index in matched_usable}
    return matches, matched_references, proposal_indices


def _json_cell(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _csv_bytes(rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> bytes:
    keys = list(fieldnames or sorted({key for row in rows for key in row}))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: _json_cell(value)
                if isinstance(value, (dict, list, tuple))
                else ""
                if value is None
                else value
                for key, value in row.items()
            }
        )
    return stream.getvalue().encode("utf-8")


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    atomic_write_bytes(path, _csv_bytes(rows))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def _quantiles(values: Iterable[float | int | None]) -> dict[str, float | None]:
    data = np.asarray([float(value) for value in values if value is not None], dtype=np.float64)
    if not len(data):
        return {"median": None, "q1": None, "q3": None}
    return {
        "median": float(np.median(data)),
        "q1": float(np.quantile(data, 0.25)),
        "q3": float(np.quantile(data, 0.75)),
    }


def _threshold_key(value: float) -> str:
    return f"{value:.2f}".replace(".", "_")


def _safe_rate(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def array_to_mask(values: np.ndarray) -> AuditMask | None:
    data = np.asarray(values, dtype=np.bool_)
    if data.ndim != 2 or not data.any():
        return None
    ys, xs = np.nonzero(data)
    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    return AuditMask(data.shape, left, top, data[top:bottom, left:right].copy())


def _mask_row(mask: AuditMask | None) -> dict[str, Any]:
    if mask is None:
        return {
            "pixels": 0,
            "bbox_min_x": None,
            "bbox_min_y": None,
            "bbox_max_x": None,
            "bbox_max_y": None,
        }
    return {
        "pixels": mask.pixels,
        "bbox_min_x": mask.x,
        "bbox_min_y": mask.y,
        "bbox_max_x": mask.x + mask.width - 1,
        "bbox_max_y": mask.y + mask.height - 1,
    }


def _physical_rle(component: Mapping[str, Any]) -> Mapping[str, Any] | None:
    for key in ("physical_mask_rle", "mask_rle"):
        value = component.get(key)
        if isinstance(value, dict):
            return value
    return None


def _component_metrics(
    components: Sequence[Mapping[str, Any]], masks: Sequence[AuditMask]
) -> dict[str, float | None]:
    keys = (
        "gsd_m_per_px",
        "incidence_mean",
        "incidence_p10",
        "visible_fraction",
        "clipped_fraction",
        "transverse_width_p20_px",
        "projected_extent_px",
        "highlight_fraction",
        "dark_fraction",
        "multiscale_sharpness",
        "damage_specific_contrast_retention",
    )
    totals: dict[str, float] = defaultdict(float)
    weights: dict[str, float] = defaultdict(float)
    for component, mask in zip(components, masks):
        decision = component.get("decision", {})
        geometry = decision.get("geometry_metrics", {}) if isinstance(decision, dict) else {}
        appearance = decision.get("appearance_metrics", {}) if isinstance(decision, dict) else {}
        merged = {**geometry, **appearance} if isinstance(geometry, dict) and isinstance(appearance, dict) else {}
        weight = float(mask.pixels)
        for key in keys:
            value = merged.get(key)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                totals[key] += float(value) * weight
                weights[key] += weight
    return {key: totals[key] / weights[key] if weights[key] else None for key in keys}


class CompletionAudit:
    def __init__(self, configuration: AuditConfiguration):
        self.configuration = configuration
        constructor_configuration = load_constructor_configuration(
            config_file=configuration.constructor_config,
            paths_file=configuration.constructor_paths,
        )
        self.constructor = UniversalDatasetConstructor(constructor_configuration)
        self.constructor_configuration = constructor_configuration
        self._visibility = _json(configuration.visibility_evidence)
        self._inventory_cache: tuple[
            dict[tuple[str, str], dict[str, Any]],
            dict[tuple[str, str], list[AuditReference]],
            dict[tuple[str, str], list[HumanPolygon]],
            list[dict[str, Any]],
        ] | None = None
        self._selection_cache: dict[str, dict[str, set[str]]] | None = None
        self._fullframe_cache: dict[Path, dict[tuple[str, str], dict[str, str]]] = {}

    def _dataset_manifest(self, root: Path) -> dict[str, Any]:
        path = root / "manifests" / "dataset_manifest.json"
        if not path.is_file():
            raise CompletionAuditError(f"dataset manifest is missing: {path}")
        return _json(path)

    def _fullframe_index(self, root: Path) -> dict[tuple[str, str], dict[str, str]]:
        cached = self._fullframe_cache.get(root)
        if cached is not None:
            return cached
        path = root / "manifests" / "full_frame_images.csv"
        rows = _read_csv(path)
        result: dict[tuple[str, str], dict[str, str]] = {}
        for row in rows:
            key = (str(row["bridge_id"]), str(row["camera_id"]))
            if key in result:
                raise CompletionAuditError(f"duplicate full-frame manifest row: {key}")
            result[key] = row
        self._fullframe_cache[root] = result
        return result

    def _selection_document(self, root: Path) -> dict[str, Any]:
        path = root / "manifests" / "camera_selections.json"
        if not path.is_file():
            raise CompletionAuditError(f"camera selections are missing: {path}")
        return _json(path)

    def _nominations(self) -> dict[str, dict[str, set[str]]]:
        if self._selection_cache is not None:
            return self._selection_cache
        manifest = self._dataset_manifest(self.configuration.b1_root)
        group = str(manifest["policy"]["selection_group"])
        document = self._selection_document(self.configuration.b1_root)
        result: dict[str, dict[str, set[str]]] = {}
        for bridge in self.constructor_configuration.bridges:
            groups = document["bridges"][bridge.bridge_id]["selection_groups"]
            if group not in groups:
                raise CompletionAuditError(f"selection group is missing for {bridge.bridge_id}")
            result[bridge.bridge_id] = {
                str(region): {str(item["camera_id"]) for item in items}
                for region, items in groups[group].items()
            }
        self._selection_cache = result
        return result

    def _visibility_by_observation(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        bridges = self._visibility.get("bridges", {})
        for bridge_id, bridge in bridges.items():
            for observation in bridge.get("observations", []):
                observation_id = str(observation["observation_id"])
                if observation_id in result:
                    raise CompletionAuditError(
                        f"duplicate human-visibility observation: {observation_id}"
                    )
                result[observation_id] = {**observation, "bridge_id": bridge_id}
        return result

    def _inventory(
        self,
    ) -> tuple[
        dict[tuple[str, str], dict[str, Any]],
        dict[tuple[str, str], list[AuditReference]],
        dict[tuple[str, str], list[HumanPolygon]],
        list[dict[str, Any]],
    ]:
        if self._inventory_cache is not None:
            return self._inventory_cache
        visibility = self._visibility_by_observation()
        images: dict[tuple[str, str], dict[str, Any]] = {}
        references: dict[tuple[str, str], list[AuditReference]] = defaultdict(list)
        class0: dict[tuple[str, str], list[HumanPolygon]] = defaultdict(list)
        reference_rows: list[dict[str, Any]] = []
        for bridge in self.constructor_configuration.bridges:
            context = self.constructor._context(bridge)
            # This also establishes the immutable observation-to-region map.
            self.constructor._human_inventory(bridge)
            polygons = _human_polygons(
                _bridge_spec(bridge),
                self.constructor_configuration.paths.human_raw_root,
                self.constructor_configuration.paths.projection_processing_root,
            )
            polygons_by_camera: dict[str, list[HumanPolygon]] = defaultdict(list)
            for polygon in polygons:
                polygons_by_camera[polygon.camera_id].append(polygon)
                if polygon.class_id == 0:
                    class0[(bridge.bridge_id, polygon.camera_id)].append(polygon)
            label_root = (
                self.constructor_configuration.paths.human_raw_root
                / bridge.site_folder
                / "labels_orig"
            )
            for label_path in sorted(label_root.glob("*.txt"), key=lambda value: value.name.casefold()):
                camera_id = label_path.stem
                camera_polygons = polygons_by_camera.get(camera_id, [])
                if camera_polygons:
                    width = int(camera_polygons[0].image_width)
                    height = int(camera_polygons[0].image_height)
                    if any(
                        item.image_width != width or item.image_height != height
                        for item in camera_polygons
                    ):
                        raise CompletionAuditError(
                            f"human polygon image dimensions disagree: {bridge.bridge_id}/{camera_id}"
                        )
                else:
                    image_path = context["mapping_images"].get(camera_id.casefold())
                    if image_path is None:
                        raise CompletionAuditError(
                            f"checked label file has no corresponding image: {label_path}"
                        )
                    with Image.open(image_path) as opened:
                        width, height = map(int, opened.size)
                key = (bridge.bridge_id, camera_id)
                images[key] = {
                    "bridge_id": bridge.bridge_id,
                    "site_folder": bridge.site_folder,
                    "camera_id": camera_id,
                    "label_path": label_path.resolve(),
                    "width": width,
                    "height": height,
                    "image_path": context["mapping_images"].get(camera_id.casefold()),
                }
            for polygon in polygons:
                if polygon.class_id != 1:
                    continue
                quality = visibility.get(polygon.observation_id)
                if quality is None:
                    raise CompletionAuditError(
                        f"class-1 reference lacks visibility evidence: {polygon.observation_id}"
                    )
                if str(quality.get("source_line_sha256")) != polygon.source_line_sha256:
                    raise CompletionAuditError(
                        f"class-1 visibility evidence hash mismatch: {polygon.observation_id}"
                    )
                mask = polygon_to_mask(
                    polygon.normalized_vertices, polygon.image_width, polygon.image_height
                )
                status = str(quality.get("source_status", ""))
                quality_class = "recognizable" if status == "trainable_source" else "weak"
                reason_codes = tuple(map(str, quality.get("reason_codes", [])))
                reference = AuditReference(
                    reference_id=polygon.observation_id,
                    bridge_id=bridge.bridge_id,
                    site_folder=bridge.site_folder,
                    camera_id=polygon.camera_id,
                    source_path=polygon.source_path,
                    source_line_number=polygon.source_line_number,
                    source_line_sha256=polygon.source_line_sha256,
                    quality=quality_class,
                    source_status=status,
                    reason_codes=reason_codes,
                    mask=mask,
                    metrics=quality.get("metrics", {}),
                )
                references[(bridge.bridge_id, polygon.camera_id)].append(reference)
                source_metrics = quality.get("metrics", {})
                centroid_x, centroid_y = _mask_centroid(mask)
                reference_rows.append(
                    {
                        "reference_id": reference.reference_id,
                        "bridge_id": bridge.bridge_id,
                        "site_folder": bridge.site_folder,
                        "camera_id": polygon.camera_id,
                        "source_label_relative": polygon.source_path.relative_to(
                            self.constructor_configuration.paths.human_raw_root
                        ).as_posix(),
                        "source_line_number": polygon.source_line_number,
                        "source_line_sha256": polygon.source_line_sha256,
                        "quality": quality_class,
                        "source_status": status,
                        "reason_codes": reason_codes,
                        "image_width": polygon.image_width,
                        "image_height": polygon.image_height,
                        "area_px": mask.pixels,
                        "effective_width_px": transverse_width_p20(mask.values),
                        "centroid_x_px": centroid_x,
                        "centroid_y_px": centroid_y,
                        **{f"quality_{key}": value for key, value in source_metrics.items()},
                    }
                )
        if len(images) != len(set(images)):
            raise CompletionAuditError("checked-image identifiers are not unique")
        self._inventory_cache = (images, dict(references), dict(class0), reference_rows)
        return self._inventory_cache

    def _class0_masks(
        self,
        images: Mapping[tuple[str, str], Mapping[str, Any]],
        class0: Mapping[tuple[str, str], Sequence[HumanPolygon]],
    ) -> dict[tuple[str, str], AuditMask | None]:
        dilation = int(self.configuration.evaluation.get("class0_exclusion_dilation_px", 0))
        result: dict[tuple[str, str], AuditMask | None] = {}
        for key, image in images.items():
            masks = [
                polygon_to_mask(item.normalized_vertices, item.image_width, item.image_height)
                for item in class0.get(key, ())
            ]
            result[key] = dilate_mask(
                union_masks(masks, image_shape=(int(image["height"]), int(image["width"]))),
                dilation,
            )
        return result

    def _exported_region_masks(
        self,
        *,
        root: Path,
        bridge_id: str,
        camera_id: str,
        image_shape: tuple[int, int],
        excluded_regions: set[str] | None = None,
    ) -> dict[str, AuditMask]:
        frame = self._fullframe_index(root).get((bridge_id, camera_id))
        if frame is None:
            return {}
        mask_relative = Path(str(frame["mask"]))
        metadata_path = (
            root
            / mask_relative.parent.parent
            / "metadata"
            / f"{camera_id}.json"
        )
        if not metadata_path.is_file():
            raise CompletionAuditError(f"full-frame metadata is missing: {metadata_path}")
        metadata = _json(metadata_path)
        label_path = root / str(metadata["full_frame"]["labels"])
        rows = [row for row in label_path.read_text(encoding="utf-8").splitlines() if row.strip()]
        diagnostics = metadata.get("vectorization", [])
        if len(rows) != len(diagnostics):
            raise CompletionAuditError(
                f"full-frame labels/vectorization lineage differ: {bridge_id}/{camera_id}"
            )
        grouped: dict[str, list[AuditMask]] = defaultdict(list)
        marker = f"::{camera_id}"
        for row, diagnostic in zip(rows, diagnostics):
            instance_id = str(diagnostic.get("instance_id", ""))
            if marker not in instance_id:
                # Unchanged human source polygons carry their a3h observation ID.
                continue
            canonical = instance_id.split(marker, 1)[0]
            if canonical in (excluded_regions or set()):
                # Merged human source polygons can also use canonical::camera
                # instance IDs after ownership composition.
                continue
            fields = row.split()
            if not fields or fields[0] != "0":
                raise CompletionAuditError(f"invalid exported polygon row: {label_path}")
            coordinates = np.asarray(list(map(float, fields[1:])), dtype=np.float64)
            if len(coordinates) < 6 or len(coordinates) % 2:
                raise CompletionAuditError(f"invalid exported polygon geometry: {label_path}")
            grouped[canonical].append(
                polygon_to_mask(coordinates.reshape(-1, 2), image_shape[1], image_shape[0])
            )
        result: dict[str, AuditMask] = {}
        for canonical, masks in sorted(grouped.items()):
            union = union_masks(masks, image_shape=image_shape)
            if union is None:
                raise CompletionAuditError(
                    f"exported region vectorization is empty: {bridge_id}/{camera_id}/{canonical}"
                )
            result[canonical] = union
        return result

    def _proposals_for_camera(
        self,
        *,
        bridge: Any,
        camera_id: str,
        image_shape: tuple[int, int],
        class0_exclusion: AuditMask | None,
        target_human_regions: set[str],
    ) -> tuple[dict[str, list[AuditProposal]], str, bool]:
        context = self.constructor._context(bridge)
        path = context["candidate_paths"].get(camera_id)
        b1_frames = self._fullframe_index(self.configuration.b1_root)
        selected = (bridge.bridge_id, camera_id) in b1_frames
        if path is None or not selected:
            return {stage: [] for stage in STAGES}, "unavailable", False
        record = _payload(path)
        if str(record.get("camera_id", camera_id)) != camera_id:
            raise CompletionAuditError(
                f"candidate checkpoint camera mismatch: {bridge.bridge_id}/{camera_id}"
            )
        aliases: dict[str, str] = context["aliases"]
        grouped: dict[str, list[tuple[str, Mapping[str, Any], AuditMask]]] = defaultdict(list)
        for candidate in record.get("candidates", []):
            source_region = str(candidate.get("region_id", ""))
            canonical = aliases.get(source_region, source_region)
            if not canonical or canonical in target_human_regions:
                continue
            for component in candidate.get("components", []):
                rle = _physical_rle(component)
                if rle is None:
                    continue
                mask = rle_to_mask(rle)
                if mask.image_shape != image_shape:
                    raise CompletionAuditError(
                        f"candidate mask size mismatch: {bridge.bridge_id}/{camera_id}/{canonical}"
                    )
                grouped[canonical].append((source_region, component, mask))
        nominations = self._nominations()[bridge.bridge_id]
        exported_by_stage = {
            "B1-physical": self._exported_region_masks(
                root=self.configuration.b1_root,
                bridge_id=bridge.bridge_id,
                camera_id=camera_id,
                image_shape=image_shape,
                excluded_regions=target_human_regions,
            ),
            "B2-filtered": self._exported_region_masks(
                root=self.configuration.b2_root,
                bridge_id=bridge.bridge_id,
                camera_id=camera_id,
                image_shape=image_shape,
                excluded_regions=target_human_regions,
            ),
        }
        by_stage: dict[str, list[AuditProposal]] = {stage: [] for stage in STAGES}
        for canonical, values in sorted(grouped.items()):
            source_regions = tuple(sorted({item[0] for item in values}))
            components = [item[1] for item in values]
            physical_masks = [item[2] for item in values]
            accepted_indices = [
                index
                for index, component in enumerate(components)
                if component.get("decision", {}).get("status") == "accepted"
            ]
            statuses = Counter(
                str(component.get("decision", {}).get("status", "missing"))
                for component in components
            )
            for stage, indices in (
                ("B1-physical", list(range(len(components)))),
                ("B2-filtered", accepted_indices),
            ):
                included_components = [components[index] for index in indices]
                included_masks = [physical_masks[index] for index in indices]
                physical = union_masks(included_masks, image_shape=image_shape)
                before_exclusion = physical.pixels if physical is not None else 0
                authoritative = subtract_mask(physical, class0_exclusion)
                mask = subtract_mask(
                    exported_by_stage[stage].get(canonical), class0_exclusion
                )
                proposal = AuditProposal(
                    proposal_id=(
                        f"{bridge.bridge_id}::{camera_id}::{canonical}::{stage}"
                    ),
                    stage=stage,
                    bridge_id=bridge.bridge_id,
                    camera_id=camera_id,
                    canonical_region_id=canonical,
                    source_region_ids=source_regions,
                    nominated=camera_id in nominations.get(canonical, set()),
                    camera_status=str(record.get("camera_status", "missing")),
                    component_count=len(components),
                    accepted_component_count=len(accepted_indices),
                    decision_status_counts=dict(sorted(statuses.items())),
                    authoritative_mask=authoritative,
                    mask=mask,
                    physical_pixels_before_exclusion=before_exclusion,
                    metrics=_component_metrics(included_components, included_masks),
                )
                by_stage[stage].append(proposal)
        for stage in STAGES:
            unknown = set(exported_by_stage[stage]) - set(grouped)
            if unknown:
                raise CompletionAuditError(
                    f"exported regions lack authoritative checkpoint lineage: "
                    f"{bridge.bridge_id}/{camera_id}/{stage}: {sorted(unknown)}"
                )
        return by_stage, str(record.get("camera_status", "missing")), True

    def _b4_effort(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        timing_rows = {
            str(row["site_id"]): row
            for row in _read_csv(self.configuration.completion_timing)
            if str(row.get("site_id")) in {"BR-01", "BR-02", "BR-03"}
        }
        if set(timing_rows) != {"BR-01", "BR-02", "BR-03"}:
            raise CompletionAuditError("completion timing lacks one or more training bridges")
        b4_manifest = self._dataset_manifest(self.configuration.b4_root)
        group_name = str(b4_manifest["policy"]["selection_group"])
        selections = self._selection_document(self.configuration.b4_root)
        rows: list[dict[str, Any]] = []
        projected_total = 0
        active_total = 0.0
        additions_total = 0
        checked_total = 0
        additions_images_total = 0
        manual_equivalent_total = 0.0
        projected_images_all: set[tuple[str, str]] = set()
        for bridge in self.constructor_configuration.bridges:
            selected = selections["bridges"][bridge.bridge_id]["selection_groups"][group_name]
            projected_pairs: set[tuple[str, str]] = set()
            for region, observations in selected.items():
                for observation in observations:
                    if observation.get("observation_kind") == "projected":
                        projected_pairs.add((str(region), str(observation["camera_id"])))
            projected_images = {camera for _region, camera in projected_pairs}
            timing = timing_rows[bridge.bridge_id]
            active_seconds = float(timing["active_seconds"])
            additions = int(timing["manual_completion_observations"])
            rate = additions * 3600.0 / active_seconds
            manual_hours = len(projected_pairs) / rate
            row = {
                "bridge_id": bridge.bridge_id,
                "site_folder": bridge.site_folder,
                "checked_images": int(timing["checked_images"]),
                "images_with_additions": int(timing["images_with_additions"]),
                "class1_references": additions,
                "active_seconds": active_seconds,
                "active_hours": active_seconds / 3600.0,
                "class1_masks_per_active_hour": rate,
                "b4_projected_observations": len(projected_pairs),
                "b4_projected_images": len(projected_images),
                "site_rate_manual_equivalent_hours": manual_hours,
                "estimate_kind": "bridge_specific_rate",
            }
            rows.append(row)
            projected_total += len(projected_pairs)
            active_total += active_seconds
            additions_total += additions
            checked_total += int(timing["checked_images"])
            additions_images_total += int(timing["images_with_additions"])
            manual_equivalent_total += manual_hours
            projected_images_all.update((bridge.bridge_id, camera) for camera in projected_images)
        pooled_rate = additions_total * 3600.0 / active_total
        pooled_hours = projected_total / pooled_rate
        rows.append(
            {
                "bridge_id": "ALL",
                "site_folder": "pooled",
                "checked_images": checked_total,
                "images_with_additions": additions_images_total,
                "class1_references": additions_total,
                "active_seconds": active_total,
                "active_hours": active_total / 3600.0,
                "class1_masks_per_active_hour": pooled_rate,
                "b4_projected_observations": projected_total,
                "b4_projected_images": len(projected_images_all),
                "site_rate_manual_equivalent_hours": manual_equivalent_total,
                "pooled_rate_manual_equivalent_hours": pooled_hours,
                "estimate_kind": "site_stratified_primary_and_pooled_sensitivity",
            }
        )
        summary = {
            "observed": {
                "checked_images": checked_total,
                "images_with_additions": additions_images_total,
                "class1_references": additions_total,
                "active_seconds": active_total,
                "active_hours": active_total / 3600.0,
                "pooled_masks_per_active_hour": pooled_rate,
            },
            "b4": {
                "projected_observations": projected_total,
                "projected_images": len(projected_images_all),
            },
            "manual_equivalent_hours": {
                "site_stratified_primary": manual_equivalent_total,
                "pooled_rate_sensitivity": pooled_hours,
            },
            "interpretation": "optimistic estimated avoidable manual drawing effort",
            "excluded_effort": [
                "gaps longer than 20 minutes",
                "scanning images without additions",
                "setup and idle time",
                "actions before the first and after the last recorded addition",
                "projection review and correction",
            ],
        }
        return rows, summary

    def validate(self) -> dict[str, Any]:
        b1_manifest = self._dataset_manifest(self.configuration.b1_root)
        b2_manifest = self._dataset_manifest(self.configuration.b2_root)
        b4_manifest = self._dataset_manifest(self.configuration.b4_root)
        for expected_id, manifest in (
            ("B1-H+3P-NF", b1_manifest),
            ("B2-H+3P", b2_manifest),
            ("B4-allP", b4_manifest),
        ):
            if manifest.get("dataset_id") != expected_id:
                raise CompletionAuditError(f"unexpected dataset identity: {expected_id}")
            if manifest.get("class_ids") != [0] or manifest.get("excluded_human_classes") != [1]:
                raise CompletionAuditError(f"{expected_id} is not class-0-only")
        if b1_manifest["policy"].get("projection_composition") != "physical":
            raise CompletionAuditError("B1 is not the physical projection control")
        if b2_manifest["policy"].get("projection_composition") != "visibility_filtered":
            raise CompletionAuditError("B2 is not visibility filtered")
        if b1_manifest["policy"].get("selection_group") != b2_manifest["policy"].get(
            "selection_group"
        ):
            raise CompletionAuditError("B1/B2 selection groups differ")
        b1_selection = self.configuration.b1_root / "manifests" / "camera_selections.json"
        b2_selection = self.configuration.b2_root / "manifests" / "camera_selections.json"
        if sha256_file(b1_selection) != sha256_file(b2_selection):
            raise CompletionAuditError("B1/B2 camera selections are not byte-identical")
        b1_frames = set(self._fullframe_index(self.configuration.b1_root))
        b2_frames = set(self._fullframe_index(self.configuration.b2_root))
        if b1_frames != b2_frames:
            raise CompletionAuditError("B1/B2 full-frame camera sets differ")

        images, references, class0, reference_rows = self._inventory()
        reference_count = sum(len(values) for values in references.values())
        recognizable = sum(row["quality"] == "recognizable" for row in reference_rows)
        weak = reference_count - recognizable
        images_with_additions = sum(bool(references.get(key)) for key in images)
        class0_count = sum(len(values) for values in class0.values())
        if class0_count != int(b1_manifest["counts"]["class0_source_polygons"]):
            raise CompletionAuditError("class-0 inventory differs from B1 manifest")

        available_images = 0
        unavailable: list[dict[str, Any]] = []
        alias_counts: dict[str, int] = {}
        for bridge in self.constructor_configuration.bridges:
            context = self.constructor._context(bridge)
            input_classes = {
                int(item.get("class_id", -1)) for item in context["input_manifest"].get("labels", [])
            }
            if input_classes != {0}:
                raise CompletionAuditError(
                    f"projection input contains a non-class-0 label: {bridge.bridge_id}"
                )
            aliases: dict[str, str] = context["aliases"]
            groups: dict[str, list[str]] = context["groups"]
            members: dict[str, str] = {}
            for canonical, values in groups.items():
                for member in values:
                    previous = members.setdefault(member, canonical)
                    if previous != canonical:
                        raise CompletionAuditError(
                            f"alias belongs to multiple canonical groups: {member}"
                        )
            for alias, canonical in aliases.items():
                if alias in members and members[alias] != canonical:
                    raise CompletionAuditError(f"alias mapping is ambiguous: {alias}")
            alias_counts[bridge.bridge_id] = len(aliases)
            for key in sorted(item for item in images if item[0] == bridge.bridge_id):
                camera_id = key[1]
                candidate = context["candidate_paths"].get(camera_id)
                if key in b1_frames and candidate is not None:
                    available_images += 1
                else:
                    unavailable.append(
                        {
                            "bridge_id": bridge.bridge_id,
                            "camera_id": camera_id,
                            "reference_count": len(references.get(key, ())),
                            "in_b1_b2_full_frames": key in b1_frames,
                            "candidate_checkpoint_present": candidate is not None,
                        }
                    )

        effort_rows, effort_summary = self._b4_effort()
        actual = {
            "checked_images": len(images),
            "images_with_additions": images_with_additions,
            "class1_references": reference_count,
            "recognizable_references": recognizable,
            "weak_references": weak,
            "class0_sources": class0_count,
            "b4_projected_observations": effort_summary["b4"]["projected_observations"],
            "observed_active_seconds": effort_summary["observed"]["active_seconds"],
            "site_stratified_manual_equivalent_hours": effort_summary[
                "manual_equivalent_hours"
            ]["site_stratified_primary"],
        }
        for key, expected in self.configuration.expectations.items():
            if key in {"site_stratified_hours_tolerance"}:
                continue
            if key not in actual:
                continue
            if key == "site_stratified_manual_equivalent_hours":
                tolerance = float(
                    self.configuration.expectations.get("site_stratified_hours_tolerance", 0.01)
                )
                if abs(float(actual[key]) - float(expected)) > tolerance:
                    raise CompletionAuditError(
                        f"golden expectation changed: {key}: expected {expected}, found {actual[key]}"
                    )
            elif key == "observed_active_seconds":
                if abs(float(actual[key]) - float(expected)) > 0.1:
                    raise CompletionAuditError(
                        f"golden expectation changed: {key}: expected {expected}, found {actual[key]}"
                    )
            elif int(actual[key]) != int(expected):
                raise CompletionAuditError(
                    f"golden expectation changed: {key}: expected {expected}, found {actual[key]}"
                )
        return {
            "schema_version": "annotation_reprojection_completion_audit_validation_v1",
            "status": "valid",
            "audit_id": self.configuration.audit_id,
            "counts": actual,
            "available_checked_images": available_images,
            "unavailable_checked_images": unavailable,
            "b1_b2_selection_sha256": sha256_file(b1_selection),
            "alias_counts": alias_counts,
            "effort": effort_summary,
            "notes": {
                "class1_projection_input": False,
                "b1_b2_paired_selection": True,
                "unavailable_images_are_explicit": True,
            },
        }

    def _export_fidelity(
        self,
        *,
        root: Path,
        manifest_row: Mapping[str, str],
        class0_exclusion: AuditMask | None,
        candidate_union: AuditMask | None,
        image_shape: tuple[int, int],
        prefix: str = "region_export",
    ) -> dict[str, Any]:
        path = root / str(manifest_row["mask"])
        if not path.is_file():
            raise CompletionAuditError(f"exported full-frame mask is missing: {path}")
        values = np.asarray(Image.open(path))
        if values.shape != image_shape or values.dtype != np.uint8:
            raise CompletionAuditError(f"invalid exported full-frame mask: {path}")
        allowed = {0, 1, 255} if root == self.configuration.b2_root else {0, 1}
        if not set(map(int, np.unique(values))).issubset(allowed):
            raise CompletionAuditError(f"unexpected semantic values in {path}")
        exported = array_to_mask(values == 1)
        exported_projected = subtract_mask(exported, class0_exclusion)
        counts = confusion_counts(candidate_union, exported_projected)
        rates = rates_from_counts(counts["tp"], counts["fp"], counts["fn"])
        if candidate_union is None and exported_projected is None:
            rates = {"precision": 1.0, "recall": 1.0, "iou": 1.0, "dice": 1.0}
        return {
            f"{prefix}_tp": counts["tp"],
            f"{prefix}_fp": counts["fp"],
            f"{prefix}_fn": counts["fn"],
            f"{prefix}_candidate_pixels": counts["reference_pixels"],
            f"{prefix}_foreground_pixels": counts["prediction_pixels"],
            f"{prefix}_precision": rates["precision"],
            f"{prefix}_recall": rates["recall"],
            f"{prefix}_iou": rates["iou"],
            f"{prefix}_dice": rates["dice"],
        }

    def _proposal_row(self, proposal: AuditProposal) -> dict[str, Any]:
        status = (
            "available"
            if proposal.mask is not None
            else "filtered_all"
            if proposal.stage == "B2-filtered" and proposal.component_count
            else "empty_after_class0_exclusion"
        )
        authoritative_counts = confusion_counts(proposal.authoritative_mask, proposal.mask)
        authoritative_rates = rates_from_counts(
            authoritative_counts["tp"], authoritative_counts["fp"], authoritative_counts["fn"]
        )
        if proposal.authoritative_mask is None and proposal.mask is None:
            authoritative_rates = {
                "precision": 1.0,
                "recall": 1.0,
                "iou": 1.0,
                "dice": 1.0,
            }
        return {
            "proposal_id": proposal.proposal_id,
            "stage": proposal.stage,
            "bridge_id": proposal.bridge_id,
            "camera_id": proposal.camera_id,
            "canonical_region_id": proposal.canonical_region_id,
            "source_region_ids": proposal.source_region_ids,
            "nominated": proposal.nominated,
            "camera_status": proposal.camera_status,
            "component_count": proposal.component_count,
            "accepted_component_count": proposal.accepted_component_count,
            "decision_status_counts": proposal.decision_status_counts,
            "proposal_status": status,
            "physical_pixels_before_class0_exclusion": proposal.physical_pixels_before_exclusion,
            "authoritative_pixels_after_class0_exclusion": (
                proposal.authoritative_mask.pixels
                if proposal.authoritative_mask is not None
                else 0
            ),
            "authoritative_to_export_tp": authoritative_counts["tp"],
            "authoritative_to_export_fp": authoritative_counts["fp"],
            "authoritative_to_export_fn": authoritative_counts["fn"],
            **{
                f"authoritative_to_export_{key}": value
                for key, value in authoritative_rates.items()
            },
            **_mask_row(proposal.mask),
            **proposal.metrics,
        }

    def _reference_match_rows(
        self,
        *,
        stage: str,
        references: Sequence[AuditReference],
        proposals: Sequence[AuditProposal],
        available: bool,
        camera_status: str,
    ) -> tuple[list[dict[str, Any]], set[int], dict[str, dict[str, Any]]]:
        tolerances = tuple(
            int(value) for value in self.configuration.evaluation["boundary_tolerances_px"]
        )
        matches, matched_reference_indices, matched_proposal_indices = match_one_to_one(
            references, proposals, boundary_tolerances=tolerances
        )
        matches_by_reference = {str(item["reference_id"]): item for item in matches}
        rows: list[dict[str, Any]] = []
        by_reference: dict[str, dict[str, Any]] = {}
        nonempty = [proposal for proposal in proposals if proposal.mask is not None]
        for index, reference in enumerate(references):
            assigned = matches_by_reference.get(reference.reference_id)
            overlaps: list[tuple[float, float, str]] = []
            for proposal in nonempty:
                intersection = _intersection_pixels(reference.mask, proposal.mask)
                if not intersection:
                    continue
                union = reference.mask.pixels + proposal.mask.pixels - intersection
                overlaps.append(
                    (
                        intersection / union,
                        intersection / reference.mask.pixels,
                        proposal.proposal_id,
                    )
                )
            overlaps.sort(key=lambda item: (-item[0], item[2]))
            best_iou = overlaps[0][0] if overlaps else 0.0
            best_coverage = overlaps[0][1] if overlaps else 0.0
            best_proposal_id = overlaps[0][2] if overlaps else None
            if not available:
                outcome = "unavailable_camera_or_checkpoint"
            elif assigned is not None:
                outcome = "matched"
            elif not nonempty:
                outcome = "no_stage_proposal"
            elif overlaps:
                outcome = "unmatched_one_to_one_conflict"
            else:
                outcome = "unmatched_no_overlap"
            base: dict[str, Any] = {
                "row_type": "reference",
                "stage": stage,
                "bridge_id": reference.bridge_id,
                "camera_id": reference.camera_id,
                "camera_available": available,
                "camera_status": camera_status,
                "reference_id": reference.reference_id,
                "reference_quality": reference.quality,
                "reference_source_status": reference.source_status,
                "reference_reason_codes": reference.reason_codes,
                "reference_area_px": reference.mask.pixels,
                "reference_effective_width_px": transverse_width_p20(reference.mask.values),
                "proposal_id": None,
                "canonical_region_id": None,
                "nominated": None,
                "outcome": outcome,
                "best_iou": best_iou,
                "best_reference_coverage": best_coverage,
                "best_proposal_id": best_proposal_id,
                "iou": 0.0,
                "reference_coverage": 0.0,
            }
            if assigned is not None:
                proposal = proposals[int(assigned["proposal_index"])]
                base.update(
                    {
                        key: value
                        for key, value in assigned.items()
                        if key not in {"reference_index", "proposal_index"}
                    }
                )
                base.update(
                    {
                        "canonical_region_id": proposal.canonical_region_id,
                        "nominated": proposal.nominated,
                        **{f"proposal_{key}": value for key, value in proposal.metrics.items()},
                    }
                )
            rows.append(base)
            by_reference[reference.reference_id] = base
        for index, proposal in enumerate(proposals):
            if proposal.mask is None or index in matched_proposal_indices:
                continue
            best_overlap = max(
                (_intersection_pixels(reference.mask, proposal.mask) for reference in references),
                default=0,
            )
            rows.append(
                {
                    "row_type": "unsupported_proposal",
                    "stage": stage,
                    "bridge_id": proposal.bridge_id,
                    "camera_id": proposal.camera_id,
                    "camera_available": available,
                    "camera_status": camera_status,
                    "reference_id": None,
                    "reference_quality": None,
                    "proposal_id": proposal.proposal_id,
                    "canonical_region_id": proposal.canonical_region_id,
                    "nominated": proposal.nominated,
                    "outcome": (
                        "unsupported_one_to_one_conflict"
                        if best_overlap
                        else "unsupported_no_completion_reference"
                    ),
                    "proposal_pixels": proposal.mask.pixels,
                    **{f"proposal_{key}": value for key, value in proposal.metrics.items()},
                }
            )
        return rows, matched_proposal_indices, by_reference

    def _source_consistency(
        self,
        class0: Mapping[tuple[str, str], Sequence[HumanPolygon]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        tolerances = tuple(
            int(value) for value in self.configuration.evaluation["boundary_tolerances_px"]
        )
        roundtrip_tolerance = float(
            self.configuration.evaluation["source_roundtrip_tolerance_px"]
        )
        rows: list[dict[str, Any]] = []
        for bridge in self.constructor_configuration.bridges:
            context = self.constructor._context(bridge)
            spatial_manifest = _json(context["spatial_root"] / "run_manifest.json")
            quality_root = context["loaded"].paths.run_root / str(
                spatial_manifest["base_effective_quality_run"]
            )
            quality_manifest = _json(quality_root / "run_manifest.json")
            robust_root = context["loaded"].paths.run_root / str(quality_manifest["parent_run"])
            robust_manifest = _json(robust_root / "run_manifest.json")
            fast_root = context["loaded"].paths.run_root / str(robust_manifest["parent_run"])
            evidence_root = fast_root / "checkpoints" / "implicit_surface_evidence"
            if not evidence_root.is_dir():
                raise CompletionAuditError(f"source evidence directory is missing: {evidence_root}")
            evidence_by_region: dict[str, dict[str, Any]] = {}
            source_cameras = sorted(
                camera_id for bid, camera_id in class0 if bid == bridge.bridge_id
            )
            for camera_id in source_cameras:
                path = evidence_root / f"{camera_id}.json"
                if not path.is_file():
                    continue
                payload = _payload(path)
                if str(payload.get("camera_id")) != camera_id:
                    raise CompletionAuditError(f"source evidence camera mismatch: {path}")
                for item in payload.get("labels", []):
                    label = item.get("label", {})
                    if int(label.get("class_id", -1)) != 0:
                        raise CompletionAuditError(f"non-class-0 source evidence: {path}")
                    region_id = str(label.get("region_id", ""))
                    if region_id in evidence_by_region:
                        raise CompletionAuditError(
                            f"duplicate source evidence region: {bridge.bridge_id}/{region_id}"
                        )
                    evidence_by_region[region_id] = item
            region_by_observation: dict[str, str] = context["region_by_observation"]
            for key in sorted(item for item in class0 if item[0] == bridge.bridge_id):
                for polygon in class0[key]:
                    region_id = region_by_observation[polygon.observation_id]
                    evidence = evidence_by_region.get(region_id)
                    reference_mask = polygon_to_mask(
                        polygon.normalized_vertices, polygon.image_width, polygon.image_height
                    )
                    row: dict[str, Any] = {
                        "bridge_id": bridge.bridge_id,
                        "camera_id": polygon.camera_id,
                        "observation_id": polygon.observation_id,
                        "region_id": region_id,
                        "source_line_number": polygon.source_line_number,
                        "source_line_sha256": polygon.source_line_sha256,
                        "reference_pixels": reference_mask.pixels,
                        "evidence_available": evidence is not None,
                        "lift_success": False,
                        "source_status": "unavailable",
                        "roundtrip_tolerance_px": roundtrip_tolerance,
                        "roundtrip_pass": False,
                    }
                    if evidence is not None:
                        label = evidence.get("label", {})
                        if str(label.get("source_line_sha256")) != polygon.source_line_sha256:
                            raise CompletionAuditError(
                                f"source evidence label hash mismatch: {bridge.bridge_id}/{region_id}"
                            )
                        status = str(evidence.get("status", "missing"))
                        accepted_rle = evidence.get("accepted_mask_rle")
                        lift_success = False
                        error = evidence.get("source_roundtrip_max_error_px")
                        support: AuditMask | None = None
                        if status == "accepted" and isinstance(accepted_rle, dict):
                            try:
                                support = rle_to_mask(accepted_rle)
                            except ValueError:
                                status = "accepted_empty_support"
                            else:
                                lift_success = True
                        row.update(
                            {
                                "source_status": status,
                                "lift_success": lift_success,
                                "accepted_face_count": int(evidence.get("accepted_face_count", 0)),
                                "source_roundtrip_max_error_px": error,
                                "roundtrip_pass": bool(
                                    lift_success
                                    and isinstance(error, (int, float))
                                    and float(error) <= roundtrip_tolerance
                                ),
                            }
                        )
                        if support is not None:
                            if support.image_shape != reference_mask.image_shape:
                                raise CompletionAuditError(
                                    f"source support mask dimensions differ: {bridge.bridge_id}/{region_id}"
                                )
                            row.update(mask_metrics(reference_mask, support, tolerances))
                    rows.append(row)
        errors = [
            _number(row.get("source_roundtrip_max_error_px"))
            for row in rows
            if bool(row.get("lift_success"))
        ]
        errors = [value for value in errors if value is not None]
        successful = [row for row in rows if bool(row.get("lift_success"))]
        primary_boundary = int(
            self.configuration.evaluation["primary_boundary_tolerance_px"]
        )
        summary = {
            "source_count": len(rows),
            "evidence_available": sum(bool(row["evidence_available"]) for row in rows),
            "lift_success_count": len(successful),
            "lift_success_rate": _safe_rate(len(successful), len(rows)),
            "roundtrip_pass_count": sum(bool(row["roundtrip_pass"]) for row in rows),
            "roundtrip_pass_rate_all_sources": _safe_rate(
                sum(bool(row["roundtrip_pass"]) for row in rows), len(rows)
            ),
            "roundtrip_error_px": {
                "median": float(np.median(errors)) if errors else None,
                "p95": float(np.quantile(errors, 0.95)) if errors else None,
                "maximum": max(errors) if errors else None,
            },
            "mask_agreement": {
                metric: _quantiles(row.get(metric) for row in successful)
                for metric in (
                    "precision",
                    "recall",
                    "iou",
                    "dice",
                    f"boundary_f_{primary_boundary}px",
                )
            },
            "interpretation": "same-camera geometric consistency, not independent cross-view accuracy",
        }
        return rows, summary

    def _bootstrap_intervals(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        subset: str,
        seed_key: str,
    ) -> dict[str, dict[str, float | None]]:
        iterations = int(self.configuration.evaluation["bootstrap_iterations"])
        seed = int(self.configuration.evaluation["random_seed"])
        seed += int(canonical_json_sha256(seed_key)[:8], 16)
        rng = np.random.default_rng(seed)
        by_bridge: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            by_bridge[str(row["bridge_id"])].append(row)
        primary = float(self.configuration.evaluation["primary_iou_threshold"])
        threshold_key = _threshold_key(primary)
        samples: dict[str, list[float]] = defaultdict(list)
        for _iteration in range(iterations):
            selected: list[Mapping[str, Any]] = []
            for bridge_rows in by_bridge.values():
                indices = rng.integers(0, len(bridge_rows), size=len(bridge_rows))
                selected.extend(bridge_rows[int(index)] for index in indices)
            if subset == "recognizable":
                reference_total = sum(int(row["recognizable_reference_count"]) for row in selected)
                recovered = sum(
                    int(row[f"recognizable_recovered_iou_{threshold_key}"])
                    for row in selected
                )
                coverage = sum(
                    int(row["recognizable_recovered_coverage_0_50"]) for row in selected
                )
            else:
                reference_total = sum(int(row["reference_count"]) for row in selected)
                recovered = sum(
                    int(row[f"recovered_iou_{threshold_key}"]) for row in selected
                )
                coverage = sum(int(row["recovered_coverage_0_50"]) for row in selected)
            if reference_total:
                samples["recovery_iou_primary"].append(recovered / reference_total)
                samples["recovery_coverage_0_50"].append(coverage / reference_total)
            if subset == "all":
                tp = sum(int(row["pixel_tp"]) for row in selected)
                fp = sum(int(row["pixel_fp"]) for row in selected)
                fn = sum(int(row["pixel_fn"]) for row in selected)
                rates = rates_from_counts(tp, fp, fn)
                for key in ("precision", "recall", "iou", "dice"):
                    if rates[key] is not None:
                        samples[f"pixel_{key}"].append(float(rates[key]))
                samples["unsupported_proposals_per_image"].append(
                    sum(int(row["unsupported_proposals"]) for row in selected)
                    / len(selected)
                )
        intervals: dict[str, dict[str, float | None]] = {}
        for metric, values in samples.items():
            data = np.asarray(values, dtype=np.float64)
            intervals[metric] = {
                "low": float(np.quantile(data, 0.025)) if len(data) else None,
                "high": float(np.quantile(data, 0.975)) if len(data) else None,
            }
        return intervals

    def _accuracy_summary(
        self,
        *,
        match_rows: Sequence[Mapping[str, Any]],
        proposal_rows: Sequence[Mapping[str, Any]],
        image_rows: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        thresholds = tuple(float(value) for value in self.configuration.evaluation["iou_thresholds"])
        primary_boundary = int(
            self.configuration.evaluation["primary_boundary_tolerance_px"]
        )
        summary_rows: list[dict[str, Any]] = []
        nested: dict[str, Any] = {}
        for subset in ("all", "recognizable"):
            nested[subset] = {}
            for stage in STAGES:
                nested[subset][stage] = {}
                stage_images = [
                    row
                    for row in image_rows
                    if row["stage"] == stage and bool(row["camera_available"])
                ]
                for scope in ("BR-01", "BR-02", "BR-03", "ALL"):
                    images = [
                        row for row in stage_images if scope == "ALL" or row["bridge_id"] == scope
                    ]
                    refs = [
                        row
                        for row in match_rows
                        if row.get("row_type") == "reference"
                        and row.get("stage") == stage
                        and bool(row.get("camera_available"))
                        and (scope == "ALL" or row.get("bridge_id") == scope)
                        and (subset == "all" or row.get("reference_quality") == "recognizable")
                    ]
                    matched = [row for row in refs if float(row.get("iou", 0.0) or 0.0) > 0.0]
                    proposals = [
                        row
                        for row in proposal_rows
                        if row["stage"] == stage
                        and int(row["pixels"]) > 0
                        and (scope == "ALL" or row["bridge_id"] == scope)
                    ]
                    unsupported = [
                        row
                        for row in match_rows
                        if row.get("row_type") == "unsupported_proposal"
                        and row.get("stage") == stage
                        and (scope == "ALL" or row.get("bridge_id") == scope)
                    ]
                    record: dict[str, Any] = {
                        "reference_subset": subset,
                        "stage": stage,
                        "scope": scope,
                        "evaluable_images": len(images),
                        "references": len(refs),
                        "matched_positive_overlap": len(matched),
                        "proposal_count": len(proposals),
                        "unsupported_proposal_count": len(unsupported),
                        "unsupported_proposals_per_image": _safe_rate(
                            len(unsupported), len(images)
                        ),
                    }
                    for threshold in thresholds:
                        key = _threshold_key(threshold)
                        recovered = sum(float(row.get("iou", 0.0) or 0.0) >= threshold for row in refs)
                        record[f"recovered_iou_{key}"] = recovered
                        record[f"recovery_iou_{key}"] = _safe_rate(recovered, len(refs))
                    coverage_recovered = sum(
                        float(row.get("reference_coverage", 0.0) or 0.0)
                        >= float(self.configuration.evaluation["primary_coverage_threshold"])
                        for row in refs
                    )
                    record["recovered_coverage_0_50"] = coverage_recovered
                    record["recovery_coverage_0_50"] = _safe_rate(
                        coverage_recovered, len(refs)
                    )
                    for metric in (
                        "iou",
                        "dice",
                        "precision",
                        "recall",
                        "reference_coverage",
                        "area_ratio",
                        "centroid_error_px",
                        "centroid_error_normalized",
                        f"boundary_f_{primary_boundary}px",
                        "hd95_px",
                    ):
                        values = _quantiles(_number(row.get(metric)) for row in matched)
                        for statistic_name, value in values.items():
                            record[f"matched_{metric}_{statistic_name}"] = value
                    if subset == "all":
                        tp = sum(int(row["pixel_tp"]) for row in images)
                        fp = sum(int(row["pixel_fp"]) for row in images)
                        fn = sum(int(row["pixel_fn"]) for row in images)
                        rates = rates_from_counts(tp, fp, fn)
                        record.update(
                            {
                                "pixel_tp": tp,
                                "pixel_fp": fp,
                                "pixel_fn": fn,
                                **{f"pixel_{key}": value for key, value in rates.items()},
                            }
                        )
                    intervals = self._bootstrap_intervals(
                        images,
                        subset=subset,
                        seed_key=f"{subset}/{stage}/{scope}",
                    )
                    for metric, interval in intervals.items():
                        record[f"{metric}_ci95_low"] = interval["low"]
                        record[f"{metric}_ci95_high"] = interval["high"]
                    summary_rows.append(record)
                    nested[subset][stage][scope] = record
        return summary_rows, nested

    def _strata_rows(self, match_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        primary = float(self.configuration.evaluation["primary_iou_threshold"])
        reference_rows = [row for row in match_rows if row.get("row_type") == "reference"]

        def area_bin(row: Mapping[str, Any]) -> str:
            area = float(row["reference_area_px"])
            return "<500 px" if area < 500 else "500-3999 px" if area < 4000 else ">=4000 px"

        def width_bin(row: Mapping[str, Any]) -> str:
            width = float(row["reference_effective_width_px"])
            return "<8 px" if width < 8 else "8-<16 px" if width < 16 else ">=16 px"

        definitions = {
            "bridge": lambda row: str(row["bridge_id"]),
            "reference_quality": lambda row: str(row["reference_quality"]),
            "reference_area": area_bin,
            "reference_width": width_bin,
            "overexposure": lambda row: (
                "overexposed"
                if "source_overexposed" in tuple(row.get("reference_reason_codes", ()))
                else "not_flagged"
            ),
            "damage_saliency": lambda row: (
                "insufficient"
                if "source_insufficient_damage_saliency"
                in tuple(row.get("reference_reason_codes", ()))
                else "not_flagged"
            ),
            "camera_status": lambda row: str(row.get("camera_status", "missing")),
        }
        output: list[dict[str, Any]] = []
        for stage in STAGES:
            stage_rows = [
                row
                for row in reference_rows
                if row["stage"] == stage and bool(row["camera_available"])
            ]
            for stratum, function in definitions.items():
                groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
                for row in stage_rows:
                    groups[function(row)].append(row)
                for value, rows in sorted(groups.items()):
                    recovered = sum(float(row.get("iou", 0.0) or 0.0) >= primary for row in rows)
                    output.append(
                        {
                            "stage": stage,
                            "stratum": stratum,
                            "value": value,
                            "references": len(rows),
                            "recovered_iou_0_50": recovered,
                            "recovery_iou_0_50": _safe_rate(recovered, len(rows)),
                            "matched_iou_median": _quantiles(
                                _number(row.get("iou"))
                                for row in rows
                                if float(row.get("iou", 0.0) or 0.0) > 0
                            )["median"],
                        }
                    )
        return output

    def evaluate(self) -> Path:
        validation = self.validate()
        images, references_by_image, class0, reference_rows = self._inventory()
        class0_masks = self._class0_masks(images, class0)
        b1_frames = self._fullframe_index(self.configuration.b1_root)
        b2_frames = self._fullframe_index(self.configuration.b2_root)
        bridges = {bridge.bridge_id: bridge for bridge in self.constructor_configuration.bridges}
        proposal_rows: list[dict[str, Any]] = []
        match_rows: list[dict[str, Any]] = []
        image_rows: list[dict[str, Any]] = []
        match_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        for key in sorted(images):
            bridge_id, camera_id = key
            bridge = bridges[bridge_id]
            image = images[key]
            image_shape = (int(image["height"]), int(image["width"]))
            context = self.constructor._context(bridge)
            region_by_observation: dict[str, str] = context["region_by_observation"]
            aliases: dict[str, str] = context["aliases"]
            target_human_regions = {
                aliases.get(region_by_observation[item.observation_id], region_by_observation[item.observation_id])
                for item in class0.get(key, ())
            }
            proposals_by_stage, camera_status, available = self._proposals_for_camera(
                bridge=bridge,
                camera_id=camera_id,
                image_shape=image_shape,
                class0_exclusion=class0_masks[key],
                target_human_regions=target_human_regions,
            )
            references = references_by_image.get(key, [])
            reference_union = union_masks(
                (reference.mask for reference in references), image_shape=image_shape
            )
            stage_reference_rows: dict[str, dict[str, dict[str, Any]]] = {}
            physical_opportunities = len(proposals_by_stage["B1-physical"])
            for stage, root, frames in (
                ("B1-physical", self.configuration.b1_root, b1_frames),
                ("B2-filtered", self.configuration.b2_root, b2_frames),
            ):
                proposals = proposals_by_stage[stage]
                proposal_rows.extend(self._proposal_row(proposal) for proposal in proposals)
                rows, _matched_proposals, by_reference = self._reference_match_rows(
                    stage=stage,
                    references=references,
                    proposals=proposals,
                    available=available,
                    camera_status=camera_status,
                )
                match_rows.extend(rows)
                stage_reference_rows[stage] = by_reference
                for reference_id, row in by_reference.items():
                    match_lookup[(stage, reference_id)] = row
                proposal_union = union_masks(
                    (proposal.mask for proposal in proposals), image_shape=image_shape
                )
                authoritative_union = union_masks(
                    (proposal.authoritative_mask for proposal in proposals),
                    image_shape=image_shape,
                )
                counts = confusion_counts(reference_union, proposal_union)
                rates = rates_from_counts(counts["tp"], counts["fp"], counts["fn"])
                authoritative_counts = confusion_counts(authoritative_union, proposal_union)
                authoritative_rates = rates_from_counts(
                    authoritative_counts["tp"],
                    authoritative_counts["fp"],
                    authoritative_counts["fn"],
                )
                if authoritative_union is None and proposal_union is None:
                    authoritative_rates = {
                        "precision": 1.0,
                        "recall": 1.0,
                        "iou": 1.0,
                        "dice": 1.0,
                    }
                unsupported_count = sum(
                    row["row_type"] == "unsupported_proposal" for row in rows
                )
                row: dict[str, Any] = {
                    "stage": stage,
                    "bridge_id": bridge_id,
                    "camera_id": camera_id,
                    "camera_available": available,
                    "camera_status": camera_status,
                    "reference_count": len(references),
                    "recognizable_reference_count": sum(
                        reference.quality == "recognizable" for reference in references
                    ),
                    "proposal_opportunities": physical_opportunities,
                    "proposal_count": sum(proposal.mask is not None for proposal in proposals),
                    "unsupported_proposals": unsupported_count,
                    "pixel_tp": counts["tp"] if available else 0,
                    "pixel_fp": counts["fp"] if available else 0,
                    "pixel_fn": counts["fn"] if available else 0,
                    **{
                        f"pixel_{metric}": value if available else None
                        for metric, value in rates.items()
                    },
                    "authoritative_to_export_tp": authoritative_counts["tp"],
                    "authoritative_to_export_fp": authoritative_counts["fp"],
                    "authoritative_to_export_fn": authoritative_counts["fn"],
                    **{
                        f"authoritative_to_export_{metric}": value
                        for metric, value in authoritative_rates.items()
                    },
                }
                for threshold in self.configuration.evaluation["iou_thresholds"]:
                    threshold = float(threshold)
                    threshold_key = _threshold_key(threshold)
                    row[f"recovered_iou_{threshold_key}"] = sum(
                        float(value.get("iou", 0.0) or 0.0) >= threshold
                        for value in by_reference.values()
                    )
                    row[f"recognizable_recovered_iou_{threshold_key}"] = sum(
                        value["reference_quality"] == "recognizable"
                        and float(value.get("iou", 0.0) or 0.0) >= threshold
                        for value in by_reference.values()
                    )
                coverage_threshold = float(
                    self.configuration.evaluation["primary_coverage_threshold"]
                )
                row["recovered_coverage_0_50"] = sum(
                    float(value.get("reference_coverage", 0.0) or 0.0) >= coverage_threshold
                    for value in by_reference.values()
                )
                row["recognizable_recovered_coverage_0_50"] = sum(
                    value["reference_quality"] == "recognizable"
                    and float(value.get("reference_coverage", 0.0) or 0.0)
                    >= coverage_threshold
                    for value in by_reference.values()
                )
                if available:
                    if key not in frames:
                        raise CompletionAuditError(
                            f"available camera is absent from {stage} full-frame manifest: {key}"
                        )
                    row.update(
                        self._export_fidelity(
                            root=root,
                            manifest_row=frames[key],
                            class0_exclusion=class0_masks[key],
                            candidate_union=proposal_union,
                            image_shape=image_shape,
                            prefix="region_export",
                        )
                    )
                image_rows.append(row)
            primary = float(self.configuration.evaluation["primary_iou_threshold"])
            for reference in references:
                raw = stage_reference_rows["B1-physical"][reference.reference_id]
                filtered = stage_reference_rows["B2-filtered"][reference.reference_id]
                raw_iou = float(raw.get("iou", 0.0) or 0.0)
                filtered_iou = float(filtered.get("iou", 0.0) or 0.0)
                if not available:
                    transition = "unavailable"
                elif raw_iou >= primary and filtered_iou >= primary:
                    transition = "recovery_retained"
                elif raw_iou >= primary and filtered_iou < primary:
                    transition = "filtered_recovery_loss"
                elif raw_iou < primary and filtered_iou >= primary:
                    transition = "filtered_matching_gain"
                elif raw_iou > 0.0 and filtered_iou == 0.0:
                    transition = "positive_overlap_filtered"
                elif filtered_iou > 0.0:
                    transition = "accepted_below_primary_iou"
                else:
                    transition = "unmatched_both_stages"
                filtered["raw_to_filtered_transition"] = transition
                filtered["b1_iou"] = raw_iou
                filtered["b2_minus_b1_iou"] = filtered_iou - raw_iou

        source_rows, source_summary = self._source_consistency(class0)
        effort_rows, effort_summary = self._b4_effort()
        summary_rows, accuracy_summary = self._accuracy_summary(
            match_rows=match_rows,
            proposal_rows=proposal_rows,
            image_rows=image_rows,
        )
        strata_rows = self._strata_rows(match_rows)
        transitions = Counter(
            str(row.get("raw_to_filtered_transition"))
            for row in match_rows
            if row.get("stage") == "B2-filtered" and row.get("row_type") == "reference"
        )
        export_validation: dict[str, Any] = {}
        minimum_export_iou = float(
            self.configuration.evaluation["exported_region_union_minimum_iou"]
        )
        for stage in STAGES:
            rows = [
                row
                for row in image_rows
                if row["stage"] == stage and bool(row["camera_available"])
            ]
            tp = sum(int(row["region_export_tp"]) for row in rows)
            fp = sum(int(row["region_export_fp"]) for row in rows)
            fn = sum(int(row["region_export_fn"]) for row in rows)
            rates = rates_from_counts(tp, fp, fn)
            authoritative_tp = sum(
                int(row["authoritative_to_export_tp"]) for row in rows
            )
            authoritative_fp = sum(
                int(row["authoritative_to_export_fp"]) for row in rows
            )
            authoritative_fn = sum(
                int(row["authoritative_to_export_fn"]) for row in rows
            )
            authoritative_rates = rates_from_counts(
                authoritative_tp, authoritative_fp, authoritative_fn
            )
            below = [
                f"{row['bridge_id']}/{row['camera_id']}"
                for row in rows
                if float(row.get("region_export_iou", 1.0) or 0.0) < minimum_export_iou
            ]
            export_validation[stage] = {
                "exported_region_vectors_to_fullframe_png_micro": rates,
                "authoritative_rle_to_exported_region_vectors_micro": authoritative_rates,
                "minimum_required_export_reconstruction_micro_iou": minimum_export_iou,
                "images_below_per_image_threshold": below,
            }
            if rates["iou"] is None or float(rates["iou"]) < minimum_export_iou:
                raise CompletionAuditError(
                    f"{stage} authoritative-to-export micro IoU is below {minimum_export_iou}: "
                    f"{rates['iou']}"
                )

        summary = {
            "schema_version": "annotation_reprojection_completion_audit_summary_v1",
            "audit_id": self.configuration.audit_id,
            "counts": validation["counts"],
            "accuracy": accuracy_summary,
            "raw_to_filtered_transitions": dict(sorted(transitions.items())),
            "export_validation": export_validation,
            "geometric_consistency": source_summary,
            "annotation_effort": effort_summary,
            "interpretation": {
                "primary_accuracy_reference": "independent exhaustive class-1 human completion masks",
                "geometric_consistency_is_independent_accuracy": False,
                "time_quantity": "optimistic estimated avoidable manual drawing effort",
                "unsupported_definition": "unsupported relative to the exhaustive completion reference",
            },
        }
        output = self.configuration.output_root
        output.mkdir(parents=True, exist_ok=True)
        reference_rows.sort(key=lambda row: (row["bridge_id"], row["camera_id"], row["source_line_number"]))
        proposal_rows.sort(
            key=lambda row: (
                row["stage"], row["bridge_id"], row["camera_id"], row["canonical_region_id"]
            )
        )
        match_rows.sort(
            key=lambda row: (
                row["stage"],
                row["bridge_id"],
                row["camera_id"],
                row["row_type"],
                str(row.get("reference_id") or ""),
                str(row.get("proposal_id") or ""),
            )
        )
        image_rows.sort(key=lambda row: (row["stage"], row["bridge_id"], row["camera_id"]))
        source_rows.sort(
            key=lambda row: (row["bridge_id"], row["camera_id"], row["source_line_number"])
        )
        summary_rows.sort(key=lambda row: (row["reference_subset"], row["stage"], row["scope"]))
        strata_rows.sort(key=lambda row: (row["stage"], row["stratum"], row["value"]))
        _write_csv(output / "references.csv", reference_rows)
        _write_csv(output / "proposals.csv", proposal_rows)
        _write_csv(output / "matches.csv", match_rows)
        _write_csv(output / "image_metrics.csv", image_rows)
        _write_csv(output / "source_consistency.csv", source_rows)
        _write_csv(output / "summary.csv", summary_rows)
        _write_csv(output / "strata.csv", strata_rows)
        _write_csv(output / "time_extrapolation.csv", effort_rows)
        atomic_write_json(output / "summary.json", summary)
        outputs = {
            name: sha256_file(output / name)
            for name in (
                "references.csv",
                "proposals.csv",
                "matches.csv",
                "image_metrics.csv",
                "source_consistency.csv",
                "summary.csv",
                "strata.csv",
                "time_extrapolation.csv",
                "summary.json",
            )
        }
        input_paths = {
            "audit_config": self.configuration.config_file,
            "constructor_config": self.configuration.constructor_config,
            "constructor_paths": self.configuration.constructor_paths,
            "b4_config": self.configuration.b4_config,
            "visibility_evidence": self.configuration.visibility_evidence,
            "completion_timing": self.configuration.completion_timing,
            "b1_manifest": self.configuration.b1_root
            / "manifests"
            / "dataset_manifest.json",
            "b2_manifest": self.configuration.b2_root
            / "manifests"
            / "dataset_manifest.json",
            "b4_manifest": self.configuration.b4_root
            / "manifests"
            / "dataset_manifest.json",
            "b1_b2_selections": self.configuration.b1_root
            / "manifests"
            / "camera_selections.json",
            "implementation": Path(__file__).resolve(),
        }
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "audit_id": self.configuration.audit_id,
            "run_identity": canonical_json_sha256(
                {
                    "configuration": self.configuration.raw,
                    "inputs": {key: sha256_file(path) for key, path in input_paths.items()},
                }
            ),
            "configuration_sha256": canonical_json_sha256(self.configuration.raw),
            "settings": dict(self.configuration.evaluation),
            "input_sha256": {key: sha256_file(path) for key, path in input_paths.items()},
            "validation": validation,
            "outputs_sha256": outputs,
            "deterministic": True,
        }
        atomic_write_json(output / "audit_manifest.json", manifest)
        return output / "audit_manifest.json"

    @staticmethod
    def _latex_escape(value: Any) -> str:
        text = str(value)
        for source, replacement in (
            ("\\", r"\textbackslash{}"),
            ("&", r"\&"),
            ("%", r"\%"),
            ("_", r"\_"),
            ("#", r"\#"),
        ):
            text = text.replace(source, replacement)
        return text

    @staticmethod
    def _percent(value: Any, digits: int = 1) -> str:
        number = _number(value)
        return "--" if number is None else f"{100.0 * number:.{digits}f}"

    @staticmethod
    def _decimal(value: Any, digits: int = 2) -> str:
        number = _number(value)
        return "--" if number is None else f"{number:.{digits}f}"

    def _projection_table_tex(self, rows: Sequence[Mapping[str, Any]]) -> str:
        selected = [
            row
            for row in rows
            if row["reference_subset"] == "all"
            and row["scope"] in {"BR-01", "BR-02", "BR-03", "ALL"}
        ]
        selected.sort(
            key=lambda row: (
                ("BR-01", "BR-02", "BR-03", "ALL").index(str(row["scope"])),
                STAGES.index(str(row["stage"])),
            )
        )
        lines = [
            "% AUTO-GENERATED by annotation-reprojection-completion-audit report",
            r"\begin{tabular}{llrrrrrrr}",
            r"\toprule",
            r"Scope & Stage & Ref. & Prop. & Rec.@.50 & Prec. & Recall & IoU & Unsup./img \\",
            r"\midrule",
        ]
        for row in selected:
            stage = "Physical" if row["stage"] == "B1-physical" else "Filtered"
            lines.append(
                "{} & {} & {} & {} & {} & {} & {} & {} & {} \\\\".format(
                    self._latex_escape(row["scope"]),
                    stage,
                    int(float(row["references"])),
                    int(float(row["proposal_count"])),
                    self._percent(row.get("recovery_iou_0_50")),
                    self._percent(row.get("pixel_precision")),
                    self._percent(row.get("pixel_recall")),
                    self._percent(row.get("pixel_iou")),
                    self._decimal(row.get("unsupported_proposals_per_image")),
                )
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", ""])
        return "\n".join(lines)

    def _effort_table_tex(self, rows: Sequence[Mapping[str, Any]]) -> str:
        ordered = sorted(
            rows,
            key=lambda row: ("BR-01", "BR-02", "BR-03", "ALL").index(
                str(row["bridge_id"])
            ),
        )
        lines = [
            "% AUTO-GENERATED by annotation-reprojection-completion-audit report",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Bridge & Checked & Class-1 & Active h & Masks/h & B4 proj. & Manual-eq. h \\",
            r"\midrule",
        ]
        for row in ordered:
            lines.append(
                "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                    self._latex_escape(row["bridge_id"]),
                    int(float(row["checked_images"])),
                    int(float(row["class1_references"])),
                    self._decimal(row["active_hours"]),
                    self._decimal(row["class1_masks_per_active_hour"], 1),
                    int(float(row["b4_projected_observations"])),
                    self._decimal(row["site_rate_manual_equivalent_hours"]),
                )
            )
        lines.extend([r"\bottomrule", r"\end{tabular}", ""])
        return "\n".join(lines)

    def _consistency_table_tex(self, summary: Mapping[str, Any]) -> str:
        agreement = summary["mask_agreement"]
        boundary = int(self.configuration.evaluation["primary_boundary_tolerance_px"])
        lines = [
            "% AUTO-GENERATED by annotation-reprojection-completion-audit report",
            r"\begin{tabular}{lrr}",
            r"\toprule",
            r"Quantity & Value & Unit \\",
            r"\midrule",
            f"Sources & {int(summary['source_count'])} & masks " + r"\\",
            f"Successful lift & {self._percent(summary['lift_success_rate'])} & " + r"\\",
            f"Round-trip pass & {self._percent(summary['roundtrip_pass_rate_all_sources'])} & " + r"\\",
            f"Round-trip error median & {self._decimal(summary['roundtrip_error_px']['median'], 3)} & px "
            + r"\\",
            f"Round-trip error p95 & {self._decimal(summary['roundtrip_error_px']['p95'], 3)} & px "
            + r"\\",
            f"Support IoU median & {self._percent(agreement['iou']['median'])} & " + r"\\",
            f"Boundary F$_1$@{boundary}px median & "
            f"{self._percent(agreement[f'boundary_f_{boundary}px']['median'])} & "
            + r"\\",
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
        return "\n".join(lines)

    def _recovery_svg(self, summary_rows: Sequence[Mapping[str, Any]]) -> bytes:
        thresholds = tuple(float(value) for value in self.configuration.evaluation["iou_thresholds"])
        pooled = {
            str(row["stage"]): row
            for row in summary_rows
            if row["reference_subset"] == "all" and row["scope"] == "ALL"
        }
        width, height = 640, 400
        left, top, plot_width, plot_height = 70, 30, 530, 300
        colors = {"B1-physical": "#3b6fb6", "B2-filtered": "#d24b40"}
        elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<path d="M {left} {top} V {top+plot_height} H {left+plot_width}" fill="none" stroke="#222" stroke-width="1.5"/>',
        ]
        for tick in range(0, 6):
            value = tick / 5
            y = top + plot_height * (1.0 - value)
            elements.append(
                f'<path d="M {left} {y:.1f} H {left+plot_width}" stroke="#ddd" stroke-width="1"/>'
            )
            elements.append(
                f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.1f}</text>'
            )
        for index, threshold in enumerate(thresholds):
            x = left + plot_width * index / max(1, len(thresholds) - 1)
            elements.append(
                f'<text x="{x:.1f}" y="{top+plot_height+25}" text-anchor="middle" font-family="sans-serif" font-size="12">{threshold:.2f}</text>'
            )
        for stage in STAGES:
            points: list[str] = []
            for index, threshold in enumerate(thresholds):
                x = left + plot_width * index / max(1, len(thresholds) - 1)
                value = float(pooled[stage][f"recovery_iou_{_threshold_key(threshold)}"])
                y = top + plot_height * (1.0 - value)
                points.append(f"{x:.1f},{y:.1f}")
                elements.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colors[stage]}"/>'
                )
            elements.append(
                f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[stage]}" stroke-width="3"/>'
            )
        elements.extend(
            [
                f'<text x="{left+plot_width/2}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="14">One-to-one IoU threshold</text>',
                f'<text x="18" y="{top+plot_height/2}" text-anchor="middle" transform="rotate(-90 18 {top+plot_height/2})" font-family="sans-serif" font-size="14">Observation recovery</text>',
                f'<line x1="390" y1="52" x2="420" y2="52" stroke="{colors["B1-physical"]}" stroke-width="3"/><text x="428" y="56" font-family="sans-serif" font-size="12">B1 physical</text>',
                f'<line x1="390" y1="72" x2="420" y2="72" stroke="{colors["B2-filtered"]}" stroke-width="3"/><text x="428" y="76" font-family="sans-serif" font-size="12">B2 filtered</text>',
                "</svg>",
            ]
        )
        return "\n".join(elements).encode("utf-8")

    def _render_qualitative_gallery(
        self, matches: Sequence[Mapping[str, str]]
    ) -> list[dict[str, Any]]:
        limit = int(self.configuration.evaluation.get("qualitative_cases_per_category", 3))
        references = [row for row in matches if row.get("row_type") == "reference"]
        categories: dict[str, list[Mapping[str, str]]] = {
            "filtered_success": sorted(
                (
                    row
                    for row in references
                    if row["stage"] == "B2-filtered" and float(row.get("iou") or 0) >= 0.5
                ),
                key=lambda row: (-float(row["iou"]), row["reference_id"]),
            ),
            "filter_recovery_loss": sorted(
                (
                    row
                    for row in references
                    if row["stage"] == "B2-filtered"
                    and row.get("raw_to_filtered_transition") == "filtered_recovery_loss"
                ),
                key=lambda row: (-float(row.get("b1_iou") or 0), row["reference_id"]),
            ),
            "accepted_low_agreement": sorted(
                (
                    row
                    for row in references
                    if row["stage"] == "B2-filtered"
                    and 0 < float(row.get("iou") or 0) < 0.25
                ),
                key=lambda row: (float(row["iou"]), row["reference_id"]),
            ),
            "raw_unmatched": sorted(
                (
                    row
                    for row in references
                    if row["stage"] == "B1-physical"
                    and bool(str(row.get("camera_available", "")).casefold() == "true")
                    and float(row.get("iou") or 0) == 0
                ),
                key=lambda row: (-float(row["reference_area_px"]), row["reference_id"]),
            ),
        }
        chosen = [
            (category, row)
            for category, rows in categories.items()
            for row in rows[:limit]
        ]
        if not chosen:
            return []
        images, references_by_image, class0, _reference_rows = self._inventory()
        class0_masks = self._class0_masks(images, class0)
        bridge_map = {bridge.bridge_id: bridge for bridge in self.constructor_configuration.bridges}
        raw_lookup = {
            (row["reference_id"], row["stage"]): row for row in references
        }
        gallery_rows: list[dict[str, Any]] = []
        gallery_root = self.configuration.output_root / "qualitative"
        for index, (category, selected) in enumerate(chosen, 1):
            key = (selected["bridge_id"], selected["camera_id"])
            image = images[key]
            bridge = bridge_map[key[0]]
            context = self.constructor._context(bridge)
            region_by_observation: dict[str, str] = context["region_by_observation"]
            aliases: dict[str, str] = context["aliases"]
            target_human_regions = {
                aliases.get(region_by_observation[item.observation_id], region_by_observation[item.observation_id])
                for item in class0.get(key, ())
            }
            proposals_by_stage, _status, _available = self._proposals_for_camera(
                bridge=bridge,
                camera_id=key[1],
                image_shape=(int(image["height"]), int(image["width"])),
                class0_exclusion=class0_masks[key],
                target_human_regions=target_human_regions,
            )
            stage = selected["stage"]
            display_row = selected
            proposal_id = selected.get("proposal_id") or selected.get("best_proposal_id")
            if category == "filter_recovery_loss":
                stage = "B1-physical"
                display_row = raw_lookup[(selected["reference_id"], stage)]
                proposal_id = display_row.get("proposal_id") or display_row.get("best_proposal_id")
            proposal = next(
                (
                    item
                    for item in proposals_by_stage[stage]
                    if item.proposal_id == proposal_id
                ),
                None,
            )
            reference = next(
                item
                for item in references_by_image[key]
                if item.reference_id == selected["reference_id"]
            )
            masks = [reference.mask]
            if proposal is not None and proposal.mask is not None:
                masks.append(proposal.mask)
            left = max(0, min(mask.x for mask in masks) - 96)
            top = max(0, min(mask.y for mask in masks) - 96)
            right = min(
                int(image["width"]), max(mask.x + mask.width for mask in masks) + 96
            )
            bottom = min(
                int(image["height"]), max(mask.y + mask.height for mask in masks) + 96
            )
            image_path = image.get("image_path")
            if image_path is None or not Path(image_path).is_file():
                continue
            with Image.open(image_path) as opened:
                crop = np.asarray(opened.convert("RGB").crop((left, top, right, bottom)))
            overlay = crop.astype(np.float32)
            for mask, color in (
                (reference.mask, np.asarray([30, 220, 80], dtype=np.float32)),
                (proposal.mask if proposal is not None else None, np.asarray([230, 40, 190], dtype=np.float32)),
            ):
                if mask is None:
                    continue
                x0, y0 = mask.x - left, mask.y - top
                region = mask.values
                target = overlay[y0 : y0 + mask.height, x0 : x0 + mask.width]
                target[region] = 0.55 * target[region] + 0.45 * color
                boundary = region & ~cv2.erode(
                    region.astype(np.uint8), np.ones((3, 3), np.uint8)
                ).astype(bool)
                target[boundary] = color
            rendered = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
            if rendered.width > 1400:
                ratio = 1400 / rendered.width
                rendered = rendered.resize(
                    (1400, max(1, round(rendered.height * ratio))), Image.Resampling.LANCZOS
                )
            stream = io.BytesIO()
            rendered.save(stream, format="JPEG", quality=82, optimize=True)
            filename = f"{index:02d}_{category}_{selected['reference_id']}.jpg"
            atomic_write_bytes(gallery_root / filename, stream.getvalue())
            gallery_rows.append(
                {
                    "category": category,
                    "bridge_id": key[0],
                    "camera_id": key[1],
                    "reference_id": selected["reference_id"],
                    "display_stage": stage,
                    "proposal_id": proposal_id,
                    "iou": display_row.get("iou"),
                    "reference_coverage": display_row.get("reference_coverage"),
                    "image": f"qualitative/{filename}",
                    "legend": "green=human class-1 reference; magenta=class-0-only projection",
                }
            )
        _write_csv(self.configuration.output_root / "qualitative_cases.csv", gallery_rows)
        return gallery_rows

    def report(self) -> Path:
        output = self.configuration.output_root
        required = (
            "audit_manifest.json",
            "summary.json",
            "summary.csv",
            "time_extrapolation.csv",
            "matches.csv",
        )
        missing = [name for name in required if not (output / name).is_file()]
        if missing:
            raise CompletionAuditError(
                "evaluate must complete before report; missing: " + ", ".join(missing)
            )
        summary = _json(output / "summary.json")
        summary_rows = _read_csv(output / "summary.csv")
        effort_rows = _read_csv(output / "time_extrapolation.csv")
        matches = _read_csv(output / "matches.csv")
        tables = output / "latex"
        atomic_write_bytes(
            tables / "projection_accuracy_table.tex",
            self._projection_table_tex(summary_rows).encode("utf-8"),
        )
        atomic_write_bytes(
            tables / "effort_scale_table.tex",
            self._effort_table_tex(effort_rows).encode("utf-8"),
        )
        atomic_write_bytes(
            tables / "geometric_consistency_table.tex",
            self._consistency_table_tex(summary["geometric_consistency"]).encode("utf-8"),
        )
        pooled_physical = summary["accuracy"]["all"]["B1-physical"]["ALL"]
        pooled_filtered = summary["accuracy"]["all"]["B2-filtered"]["ALL"]
        effort = summary["annotation_effort"]
        abstract_sentence = (
            "We evaluate the construction workflow against "
            f"{int(summary['counts']['class1_references']):,} independently added human masks "
            "from three bridges, measuring cross-view recovery, mask agreement, and geometric "
            f"consistency. The human completion pass required {effort['observed']['active_hours']:.2f} h "
            "of timestamp-derived active drawing time. Applying the observed per-bridge rates to "
            f"{int(effort['b4']['projected_observations']):,} accepted projected observations "
            f"corresponds to {effort['manual_equivalent_hours']['site_stratified_primary']:.1f} h "
            "of optimistic manual-equivalent drawing effort."
        )
        results_text = (
            "% AUTO-GENERATED by annotation-reprojection-completion-audit report\n"
            f"% Abstract-ready wording:\n% {abstract_sentence}\n\n"
            "The independent completion audit used "
            f"{int(summary['counts']['class1_references']):,} class-1 masks, of which "
            f"{int(summary['counts']['recognizable_references']):,} were recognizable under the "
            "source-quality policy. At one-to-one IoU $\\geq0.50$, the physical and filtered "
            f"proposals recovered {100*float(pooled_physical['recovery_iou_0_50']):.1f}\\% and "
            f"{100*float(pooled_filtered['recovery_iou_0_50']):.1f}\\% of evaluable references, "
            "respectively. These are dataset-construction baselines, not detector results. "
            "Unsupported proposals are defined only relative to the exhaustive completion reference.\n"
        )
        atomic_write_bytes(tables / "results_snippet.tex", results_text.encode("utf-8"))
        atomic_write_bytes(output / "recovery_curve.svg", self._recovery_svg(summary_rows))
        gallery = self._render_qualitative_gallery(matches)
        report_files = (
            "latex/projection_accuracy_table.tex",
            "latex/effort_scale_table.tex",
            "latex/geometric_consistency_table.tex",
            "latex/results_snippet.tex",
            "recovery_curve.svg",
            "qualitative_cases.csv",
        )
        report_manifest = {
            "schema_version": "annotation_reprojection_completion_audit_report_v1",
            "audit_id": self.configuration.audit_id,
            "abstract_sentence": abstract_sentence,
            "qualitative_case_count": len(gallery),
            "files_sha256": {
                name: sha256_file(output / name)
                for name in report_files
                if (output / name).is_file()
            },
        }
        path = output / "report_manifest.json"
        atomic_write_json(path, report_manifest)
        return path
