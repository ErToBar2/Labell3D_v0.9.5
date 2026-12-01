from __future__ import annotations

import copy
import json
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

from .camera import project_world_physical
from .checkpoints import CheckpointStore
from .config import LoadedConfiguration, repository_root
from .correspondence import (
    CorrespondenceReferenceBank,
    ImageFeatureCache,
    spatial_correspondence,
)
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .implicit_union import hardened_exact_implicit_overlap_aliases
from .inputs import build_image_index, load_cameras, load_polygon_labels
from .metrics import transverse_width_p20
from .mesh_cache import MeshCache
from .progress import ProgressReporter, SingleRunLock
from .resource_governor import automatic_limits, detect_hardware
from .robust_pipeline import _mesh_cache, load_robustness_configuration
from .scheduler import DeterministicProcessScheduler, ScheduledItem

# Sampling and execution defaults.
LEARNABILITY_PARAM_GRADIENT_KSIZE = 3
LEARNABILITY_PARAM_RUN_INTEGER_LIMIT = 10


# Sampling and execution defaults.
LEARNABILITY_PARAM_DECISION_SOURCE_SHARPNESS = 1e-09
LEARNABILITY_PARAM_DECISION_SOURCE_CONTRAST = 1e-09
LEARNABILITY_PARAM_LOAD_LEARNABILITY_CONFIGURATION_FOCUS_MODE = 'legacy_multi_signal'
LEARNABILITY_PARAM_LOAD_LEARNABILITY_CONFIGURATION_MODE = 'off'


# Module parameters. Explicit configuration overrides take precedence.
LEARNABILITY_FEATURE_CELLS_DISTANCE_SETTING = 5
LEARNABILITY_DEFAULT_SHARPNESS = 0.01
LEARNABILITY_DEFAULT_TRANSVERSE_WIDTH_P20_PX = 0.0
LEARNABILITY_DEFAULT_SOURCE_RELATIVE_TRANSVERSE_WIDTH = 0.0
LEARNABILITY_DEFAULT_SAMPLE_COUNT = 0
LEARNABILITY_DEFAULT_GRADIENT_RETENTION = 0.0
LEARNABILITY_DEFAULT_LOCAL_CHROMATIC_CONTRAST_MAGNITUDE = 0.0
LEARNABILITY_DEFAULT_GRADIENT_ORIENTATION_AGREEMENT = 0.0
LEARNABILITY_DEFAULT_AFFINE_LUMINANCE_CORRELATION = 0.0
LEARNABILITY_DEFAULT_MAXIMUM_IMAGES = 2
LEARNABILITY_DEFAULT_MAXIMUM_AUTOMATIC_REMOVED_FRACTION = 0.25
LEARNABILITY_FEATURE_CELLS_FLOAT_LOCAL_MASK_MEAN_THRESHOLD = 0.25
LEARNABILITY_DEFAULT_VISIBLE_PIXELS = 0
LEARNABILITY_DEFAULT_SHARPNESS_2 = 0.0
LEARNABILITY_DEFAULT_DAMAGE_SPECIFIC_CONTRAST = 0.0
LEARNABILITY_DEFAULT_REQUIRE_VERIFIED_CORRESPONDENCE = False
LEARNABILITY_DEFAULT_MINIMUM_DAMAGE_CONTRAST_RETENTION = 0.0
LEARNABILITY_DEFAULT_CLIPPED_FRACTION = 0.0
LEARNABILITY_DEFAULT_MAXIMUM_AUTOMATIC_CLIPPED_FRACTION = 1.0
LEARNABILITY_DEFAULT_SCORE = 0.0
LEARNABILITY_DEFAULT_LOGICAL_FRAGMENT_GROUP_PIXELS = 0
LEARNABILITY_DEFAULT_INCIDENCE_P10 = 0.0
LEARNABILITY_DEFAULT_CLIPPED_FRACTION_2 = 1.0
LEARNABILITY_DEFAULT_BORDER_CLEARANCE_PX = 0.0
LEARNABILITY_DEFAULT_USABLE_SALIENT_FEATURE_CELLS = 0
LEARNABILITY_DEFAULT_SALIENT_HIGHLIGHT_FRACTION = 1.0
LEARNABILITY_DEFAULT_SALIENT_DARK_FRACTION = 1.0
LEARNABILITY_DEFAULT_WINDOW_PX = 2
LEARNABILITY_DEFAULT_MINIMUM_WEAK_CELLS = 4
LEARNABILITY_DEFAULT_FAR_DEPTH_QUANTILE = 0.65
LEARNABILITY_DEFAULT_LUMINANCE_RANGE = 0.95
LEARNABILITY_DEFAULT_LUMINANCE_RANGE_2 = 0.05
LEARNABILITY_DEFAULT_SALIENT_HIGHLIGHT_FRACTION_2 = 0.96
LEARNABILITY_DEFAULT_SALIENT_DARK_FRACTION_2 = 0.04
LEARNABILITY_DEFAULT_MINIMUM_REFERENCE_CHROMATIC_CONTRAST = 1.0
LEARNABILITY_DEFAULT_MINIMUM_CHROMATIC_CONTRAST_RETENTION = 0.0
LEARNABILITY_DEFAULT_SHARPNESS_3 = 1.0
LEARNABILITY_DEFAULT_MINIMUM_CONSENSUS_VIEWS = 3
LEARNABILITY_DEFAULT_MINIMUM_SURFACE_AREA_M2 = 0.1
LEARNABILITY_DEFAULT_MINIMUM_DEPTH_CELLS = 8
LEARNABILITY_DEFAULT_MINIMUM_DEPTH_SPAN_RATIO = 1.08
LEARNABILITY_FEATURE_CELLS_FLOAT_NP_MEAN_LOCAL_VALUES_0_96_THRESHOLD = 0.35
LEARNABILITY_FEATURE_CELLS_FLOAT_NP_MEAN_LOCAL_VALUES_0_04_THRESHOLD = 0.35
LEARNABILITY_DEFAULT_PROJECTED_SHORT_AXIS_PX = 0.0
LEARNABILITY_DEFAULT_ENABLED = False
LEARNABILITY_FEATURE_CELLS_ANNULUS_SETTING = 2
LEARNABILITY_FEATURE_CELLS_CORE_FLOOR_SETTING = 0.25
LEARNABILITY_DEFAULT_MAX_WORKERS = 2
LEARNABILITY_RUN_LEN_PENDING_WRITES_THRESHOLD = 2
LEARNABILITY_FEATURE_CELLS_OUTER_SETTING = 2
LEARNABILITY_FEATURE_CELLS_LOCAL_VALUES_THRESHOLD = 0.96
LEARNABILITY_FEATURE_CELLS_LOCAL_VALUES_THRESHOLD_2 = 0.04
LEARNABILITY_FEATURE_CELLS_OUTER_SETTING_2 = 3



class LearnabilityError(RuntimeError):
    pass


def load_learnability_configuration(path: Path | None = None) -> dict[str, Any]:
    selected = path or repository_root() / "configs" / "learnability_p3.yaml"
    value = yaml.safe_load(selected.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema_version")
        not in {
            "approach3_learnability_config_v1",
            "approach3_learnability_config_v2",
            "approach3_learnability_config_v3",
        }
    ):
        raise LearnabilityError(f"invalid learnability configuration: {selected}")
    if int(value["model_head"]["stride_px"]) <= 0:
        raise LearnabilityError("feature stride must be positive")
    spatial = value.get("spatial_quality")
    if spatial is not None:
        if not isinstance(spatial, dict):
            raise LearnabilityError("spatial_quality must be an object")
        if str(spatial.get("mode", LEARNABILITY_PARAM_LOAD_LEARNABILITY_CONFIGURATION_MODE)) not in {"enforce", "audit", "off"}:
            raise LearnabilityError("spatial_quality.mode must be enforce, audit, or off")
        stride = int(spatial.get("stride_px", value["model_head"]["stride_px"]))
        window = int(spatial.get("window_px", LEARNABILITY_DEFAULT_WINDOW_PX * stride))
        if stride <= 0 or window < stride or window % stride:
            raise LearnabilityError(
                "spatial quality window must be a positive multiple of its stride"
            )
        removed = float(spatial.get("maximum_automatic_removed_fraction", LEARNABILITY_DEFAULT_MAXIMUM_AUTOMATIC_REMOVED_FRACTION))
        if not 0.0 <= removed <= 1.0:
            raise LearnabilityError(
                "maximum_automatic_removed_fraction must be between zero and one"
            )
        if int(spatial.get("minimum_weak_cells", LEARNABILITY_DEFAULT_MINIMUM_WEAK_CELLS)) <= 0:
            raise LearnabilityError("minimum_weak_cells must be positive")
        focus_mode = str(spatial.get("focus_mode", LEARNABILITY_PARAM_LOAD_LEARNABILITY_CONFIGURATION_FOCUS_MODE))
        if focus_mode not in {"legacy_multi_signal", "depth_supported_blur"}:
            raise LearnabilityError("unsupported spatial_quality.focus_mode")
        if focus_mode == "depth_supported_blur":
            if float(spatial.get("minimum_surface_area_m2", LEARNABILITY_DEFAULT_MINIMUM_SURFACE_AREA_M2)) <= 0.0:
                raise LearnabilityError("minimum_surface_area_m2 must be positive")
            if int(spatial.get("minimum_depth_cells", LEARNABILITY_DEFAULT_MINIMUM_DEPTH_CELLS)) <= 0:
                raise LearnabilityError("minimum_depth_cells must be positive")
            if float(spatial.get("minimum_depth_span_ratio", LEARNABILITY_DEFAULT_MINIMUM_DEPTH_SPAN_RATIO)) <= 1.0:
                raise LearnabilityError("minimum_depth_span_ratio must exceed one")
            quantile = float(spatial.get("far_depth_quantile", LEARNABILITY_DEFAULT_FAR_DEPTH_QUANTILE))
            if not 0.0 < quantile < 1.0:
                raise LearnabilityError("far_depth_quantile must be between zero and one")
    return value


def _load_review_feedback(settings: dict[str, Any]) -> dict[str, Any]:
    raw = settings.get("review_feedback_file")
    if raw is None:
        return {}
    selected = Path(str(raw))
    if not selected.is_absolute():
        selected = repository_root() / selected
    value = yaml.safe_load(selected.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != "approach3_manual_projection_feedback_v2"
    ):
        raise LearnabilityError(f"invalid learnability review feedback: {selected}")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise LearnabilityError(f"required file is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_filtered_records(run_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((run_root / "checkpoints" / "filtered_surface_evidence").glob("*.json")):
        records.extend(_read_json(path)["payload"].get("labels", []))
    return sorted(records, key=lambda item: item["label"]["region_id"])


def _aligned_bounds(
    vertices: np.ndarray, width: int, height: int, stride: int, padding: int
) -> tuple[int, int, int, int]:
    x0 = max(0, int(np.floor((float(vertices[:, 0].min()) - padding) / stride)) * stride)
    y0 = max(0, int(np.floor((float(vertices[:, 1].min()) - padding) / stride)) * stride)
    x1 = min(width, int(np.ceil((float(vertices[:, 0].max()) + padding) / stride)) * stride)
    y1 = min(height, int(np.ceil((float(vertices[:, 1].max()) + padding) / stride)) * stride)
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


def _gradient(luminance: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=LEARNABILITY_PARAM_GRADIENT_KSIZE)
    gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=LEARNABILITY_PARAM_GRADIENT_KSIZE)
    return np.hypot(gx, gy)


def _feature_cells(
    mask: np.ndarray,
    luminance: np.ndarray,
    *,
    stride: int,
    absolute_contrast: float,
    rgb: np.ndarray | None = None,
) -> dict[str, Any]:
    height, width = mask.shape
    padded_height = int(np.ceil(height / stride)) * stride
    padded_width = int(np.ceil(width / stride)) * stride
    rgb_values = None if rgb is None else np.asarray(rgb, dtype=np.float32)
    if rgb_values is not None and rgb_values.shape[:2] != (height, width):
        raise LearnabilityError("RGB feature image and mask shapes differ")
    if (padded_height, padded_width) != (height, width):
        mask = np.pad(mask, ((0, padded_height - height), (0, padded_width - width)))
        luminance = np.pad(
            luminance,
            ((0, padded_height - height), (0, padded_width - width)),
            mode="edge",
        )
        if rgb_values is not None:
            rgb_values = np.pad(
                rgb_values,
                ((0, padded_height - height), (0, padded_width - width), (0, 0)),
                mode="edge",
            )
    gradient = _gradient(luminance.astype(np.float32))
    annulus = (
        cv2.dilate(mask.astype(np.uint8), np.ones((LEARNABILITY_FEATURE_CELLS_ANNULUS_SETTING * stride + 1,) * LEARNABILITY_FEATURE_CELLS_ANNULUS_SETTING, np.uint8))
        .astype(bool)
        & ~mask
    )
    annulus_values = luminance[annulus]
    annulus_reference = (
        float(np.median(annulus_values))
        if len(annulus_values)
        else float(np.median(luminance[mask]))
    )
    occupied = 0
    salient = 0
    usable_salient = 0
    contrasts: list[float] = []
    salient_pixels: list[np.ndarray] = []
    for y in range(0, padded_height, stride):
        for x in range(0, padded_width, stride):
            local_mask = mask[y : y + stride, x : x + stride]
            if float(local_mask.mean()) < LEARNABILITY_FEATURE_CELLS_FLOAT_LOCAL_MASK_MEAN_THRESHOLD:
                continue
            occupied += 1
            local_values = luminance[y : y + stride, x : x + stride][local_mask]
            local_ring = annulus[y : y + stride, x : x + stride]
            reference = (
                float(np.median(luminance[y : y + stride, x : x + stride][local_ring]))
                if local_ring.any()
                else annulus_reference
            )
            contrast = abs(float(np.median(local_values)) - reference)
            contrasts.append(contrast)
            if contrast >= absolute_contrast:
                salient += 1
                salient_pixels.append(local_values)
                if (
                    float(np.mean(local_values >= LEARNABILITY_FEATURE_CELLS_LOCAL_VALUES_THRESHOLD)) <= LEARNABILITY_FEATURE_CELLS_FLOAT_NP_MEAN_LOCAL_VALUES_0_96_THRESHOLD
                    and float(np.mean(local_values <= LEARNABILITY_FEATURE_CELLS_LOCAL_VALUES_THRESHOLD_2)) <= LEARNABILITY_FEATURE_CELLS_FLOAT_NP_MEAN_LOCAL_VALUES_0_04_THRESHOLD
                ):
                    usable_salient += 1
    interior = luminance[mask]
    selected = np.concatenate(salient_pixels) if salient_pixels else interior
    result = {
        "occupied_feature_cells": occupied,
        "salient_feature_cells": salient,
        "usable_salient_feature_cells": usable_salient,
        "damage_specific_contrast": float(np.median(contrasts)) if contrasts else 0.0,
        "luminance_range": float(np.quantile(interior, LEARNABILITY_DEFAULT_LUMINANCE_RANGE) - np.quantile(interior, LEARNABILITY_DEFAULT_LUMINANCE_RANGE_2)),
        "sharpness": float(np.median(gradient[mask])),
        "salient_highlight_fraction": float(np.mean(selected >= LEARNABILITY_DEFAULT_SALIENT_HIGHLIGHT_FRACTION_2)),
        "salient_dark_fraction": float(np.mean(selected <= LEARNABILITY_DEFAULT_SALIENT_DARK_FRACTION_2)),
    }
    if rgb_values is not None:
        lab = cv2.cvtColor(rgb_values, cv2.COLOR_RGB2LAB)
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, LEARNABILITY_FEATURE_CELLS_DISTANCE_SETTING)
        positive = distance[mask]
        core_floor = (
            max(1.0, min(float(stride) / 2.0, float(np.quantile(positive, LEARNABILITY_FEATURE_CELLS_CORE_FLOOR_SETTING))))
            if len(positive)
            else 1.0
        )
        core = distance >= core_floor
        if not core.any():
            core = mask
        outer = (
            cv2.dilate(mask.astype(np.uint8), np.ones((LEARNABILITY_FEATURE_CELLS_OUTER_SETTING * stride + 1,) * LEARNABILITY_FEATURE_CELLS_OUTER_SETTING, np.uint8))
            .astype(bool)
            & ~cv2.dilate(mask.astype(np.uint8), np.ones((LEARNABILITY_FEATURE_CELLS_OUTER_SETTING_2, LEARNABILITY_FEATURE_CELLS_OUTER_SETTING_2), np.uint8)).astype(bool)
        )
        if not outer.any():
            outer = annulus
        if outer.any():
            inside_median = np.asarray(
                [
                    np.median(lab[..., 0][core]) / 100.0,
                    np.median(lab[..., 1][core]) / 128.0,
                    np.median(lab[..., 2][core]) / 128.0,
                ],
                dtype=np.float64,
            )
            outside_median = np.asarray(
                [
                    np.median(lab[..., 0][outer]) / 100.0,
                    np.median(lab[..., 1][outer]) / 128.0,
                    np.median(lab[..., 2][outer]) / 128.0,
                ],
                dtype=np.float64,
            )
            contrast_vector = inside_median - outside_median
        else:
            contrast_vector = np.zeros(3, dtype=np.float64)
        result.update(
            {
                "local_lab_contrast_vector": [float(value) for value in contrast_vector],
                "local_lab_contrast_magnitude": float(np.linalg.norm(contrast_vector)),
                "local_chromatic_contrast_magnitude": float(
                    np.linalg.norm(contrast_vector[1:])
                ),
            }
        )
    return result


def _source_metrics(
    label: dict[str, Any], image_path: Path, settings: dict[str, Any]
) -> dict[str, Any]:
    stride = int(settings["model_head"]["stride_px"])
    vertices = np.asarray(label["pixel_vertices"], dtype=np.float64)
    with Image.open(image_path) as opened:
        rgb = np.asarray(opened.convert("RGB"))
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = _aligned_bounds(vertices, width, height, stride, 2 * stride)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    local_vertices = vertices - np.asarray([x0, y0], dtype=np.float64)
    cv2.fillPoly(mask, [np.rint(local_vertices).astype(np.int32)], 1)
    mask_bool = mask.astype(bool)
    values = rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
    luminance = 0.2126 * values[..., 0] + 0.7152 * values[..., 1] + 0.0722 * values[..., 2]
    features = _feature_cells(
        mask_bool,
        luminance,
        stride=stride,
        absolute_contrast=float(settings["source"]["absolute_salient_contrast"]),
        rgb=values,
    )
    return {
        "source_mask_pixels": int(mask_bool.sum()),
        "transverse_width_p20_px": transverse_width_p20(mask_bool),
        **features,
    }


def _local_mask(document: dict[str, Any]) -> tuple[np.ndarray, int, int, tuple[int, int]]:
    from .rle import decode_binary_mask

    image_shape = tuple(int(value) for value in document["size"])
    roi = document.get("roi")
    if roi is None:
        return decode_binary_mask(document), 0, 0, image_shape
    x, y, width, height = (int(value) for value in roi)
    local_document = {**document, "size": [height, width]}
    local_document.pop("roi", None)
    return decode_binary_mask(local_document), x, y, image_shape


def _target_feature_metrics(
    document: dict[str, Any], opened: Image.Image, settings: dict[str, Any]
) -> dict[str, Any]:
    mask, mask_x, mask_y, image_shape = _local_mask(document)
    stride = int(settings["model_head"]["stride_px"])
    height, width = image_shape
    x0 = max(0, (mask_x - 2 * stride) // stride * stride)
    y0 = max(0, (mask_y - 2 * stride) // stride * stride)
    x1 = min(width, int(np.ceil((mask_x + mask.shape[1] + 2 * stride) / stride)) * stride)
    y1 = min(height, int(np.ceil((mask_y + mask.shape[0] + 2 * stride) / stride)) * stride)
    expanded = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    expanded[
        mask_y - y0 : mask_y - y0 + mask.shape[0],
        mask_x - x0 : mask_x - x0 + mask.shape[1],
    ] = mask
    rgb = np.asarray(opened.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.float32) / 255.0
    luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return _feature_cells(
        expanded,
        luminance,
        stride=stride,
        absolute_contrast=float(settings["source"]["absolute_salient_contrast"]),
        rgb=rgb,
    )


def target_mask_feature_metrics(
    mask_document: dict[str, Any], image_path: Path, settings: dict[str, Any]
) -> dict[str, Any]:
    """Side-effect-free public evaluator shared by pipeline and reviewer."""
    with Image.open(image_path) as opened:
        return _target_feature_metrics(mask_document, opened, settings)


def target_mask_feature_metrics_rgb(
    mask_document: dict[str, Any], image_rgb: np.ndarray, settings: dict[str, Any]
) -> dict[str, Any]:
    """Equivalent target evaluator for an image already decoded by the caller."""
    mask, mask_x, mask_y, image_shape = _local_mask(mask_document)
    stride = int(settings["model_head"]["stride_px"])
    height, width = image_shape
    values = np.asarray(image_rgb)
    if values.shape[:2] != (height, width) or values.ndim != 3:
        raise ValueError("decoded target image dimensions differ from mask metadata")
    x0 = max(0, (mask_x - 2 * stride) // stride * stride)
    y0 = max(0, (mask_y - 2 * stride) // stride * stride)
    x1 = min(width, int(np.ceil((mask_x + mask.shape[1] + 2 * stride) / stride)) * stride)
    y1 = min(height, int(np.ceil((mask_y + mask.shape[0] + 2 * stride) / stride)) * stride)
    expanded = np.zeros((y1-y0, x1-x0), dtype=bool)
    expanded[
        mask_y-y0:mask_y-y0+mask.shape[0],
        mask_x-x0:mask_x-x0+mask.shape[1],
    ] = mask
    rgb = values[y0:y1, x0:x1, :3].astype(np.float32)/255.0
    luminance = 0.2126*rgb[..., 0]+0.7152*rgb[..., 1]+0.0722*rgb[..., 2]
    return _feature_cells(
        expanded, luminance, stride=stride,
        absolute_contrast=float(settings["source"]["absolute_salient_contrast"]),
        rgb=rgb,
    )


def source_polygon_feature_metrics(
    pixel_vertices: list[list[float]] | np.ndarray,
    image_path: Path,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a continuous source polygon without constructing pipeline state."""
    return _source_metrics(
        {"pixel_vertices": np.asarray(pixel_vertices, dtype=np.float64).tolist()},
        image_path,
        settings,
    )


def source_polygon_feature_metrics_rgb(
    pixel_vertices: list[list[float]] | np.ndarray,
    image_rgb: np.ndarray,
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one source polygon against an image decoded by the caller.

    Multi-label source images are common in the semantic experiment.  Keeping
    decoding outside this function lets the experiment evaluate every polygon
    in an image while reading the (often network-hosted) image exactly once.
    The numerical path intentionally mirrors :func:`_source_metrics`.
    """

    stride = int(settings["model_head"]["stride_px"])
    vertices = np.asarray(pixel_vertices, dtype=np.float64)
    values = np.asarray(image_rgb)
    if values.ndim != 3 or values.shape[2] < 3:
        raise LearnabilityError("decoded source image must be RGB")
    height, width = values.shape[:2]
    x0, y0, x1, y1 = _aligned_bounds(vertices, width, height, stride, 2 * stride)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    local_vertices = vertices - np.asarray([x0, y0], dtype=np.float64)
    cv2.fillPoly(mask, [np.rint(local_vertices).astype(np.int32)], 1)
    mask_bool = mask.astype(bool)
    rgb = values[y0:y1, x0:x1, :3].astype(np.float32) / 255.0
    luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    features = _feature_cells(
        mask_bool,
        luminance,
        stride=stride,
        absolute_contrast=float(settings["source"]["absolute_salient_contrast"]),
        rgb=rgb,
    )
    return {
        "source_mask_pixels": int(mask_bool.sum()),
        "transverse_width_p20_px": transverse_width_p20(mask_bool),
        **features,
    }


def _project_baseline(metrics: list[dict[str, Any]], settings: dict[str, Any]) -> dict[str, float]:
    source = settings["source"]
    prelim = [
        item
        for item in metrics
        if item["transverse_width_p20_px"] >= float(source["minimum_transverse_width_px"])
        and item["occupied_feature_cells"] >= int(source["minimum_occupied_feature_cells"])
    ] or metrics
    quantile = float(source["project_lower_quantile"])
    return {
        "damage_specific_contrast": max(
            float(source["absolute_salient_contrast"]),
            float(np.quantile([item["damage_specific_contrast"] for item in prelim], quantile)),
        ),
        "sharpness": max(
            LEARNABILITY_DEFAULT_SHARPNESS,
            float(np.quantile([item["sharpness"] for item in prelim], quantile)),
        ),
    }


def _source_decision(
    metrics: dict[str, Any], baseline: dict[str, float], settings: dict[str, Any]
) -> tuple[str, list[str]]:
    source = settings["source"]
    appearance = settings["appearance"]
    reasons: list[str] = []
    if metrics["transverse_width_p20_px"] < float(source["minimum_transverse_width_px"]):
        reasons.append("source_below_p3_transverse_width")
    if metrics["occupied_feature_cells"] < int(source["minimum_occupied_feature_cells"]):
        reasons.append("source_insufficient_p3_cells")
    if metrics["salient_feature_cells"] < int(source["minimum_salient_feature_cells"]):
        reasons.append("source_insufficient_damage_saliency")
    # The project quantile is diagnostic context, not a single-metric veto. A
    # physically large, sharp annotation can legitimately be lower contrast
    # than the project median while still containing ample P3 evidence. Only
    # the fixed safety floor participates in automatic LQ classification.
    # Salient-cell count already proves whether localized damage evidence
    # survives at P3. Median polygon contrast is retained as an advisory metric
    # because broad concrete areas can lower it despite many strong cells.
    if metrics["salient_highlight_fraction"] > float(appearance["maximum_salient_highlight_fraction"]):
        reasons.append("source_overexposed")
    if metrics["salient_dark_fraction"] > float(appearance["maximum_salient_dark_fraction"]):
        reasons.append("source_underexposed")
    return ("ground_truth_feature_weak" if reasons else "trainable_source", sorted(reasons))


def _decision(
    component: dict[str, Any],
    target_features: dict[str, Any],
    source_reference: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    previous = component.get("decision", {})
    geometry = copy.deepcopy(previous.get("geometry_metrics", {}))
    appearance = copy.deepcopy(previous.get("appearance_metrics", {}))
    correspondence_document = component.get("spatial_correspondence", {})
    correspondence_status = str(correspondence_document.get("status", "unresolved"))
    correspondence = correspondence_document.get("metrics", {})
    target = settings["target"]
    appearance_settings = settings["appearance"]
    geometry.update(target_features)
    logical_pixels = int(component.get("logical_fragment_group_pixels", geometry.get("visible_pixels", LEARNABILITY_DEFAULT_VISIBLE_PIXELS)))
    width = float(geometry.get("transverse_width_p20_px", LEARNABILITY_DEFAULT_TRANSVERSE_WIDTH_P20_PX))
    relative_width = float(geometry.get("source_relative_transverse_width", LEARNABILITY_DEFAULT_SOURCE_RELATIVE_TRANSVERSE_WIDTH))
    sample_count = int(correspondence.get("sample_count", LEARNABILITY_DEFAULT_SAMPLE_COUNT))
    source_sharpness = max(float(source_reference.get("sharpness", LEARNABILITY_DEFAULT_SHARPNESS_2)), LEARNABILITY_PARAM_DECISION_SOURCE_SHARPNESS)
    captured_retention = float(appearance.get("gradient_retention", LEARNABILITY_DEFAULT_GRADIENT_RETENTION))
    local_retention = float(target_features["sharpness"]) / source_sharpness
    damage_retention = (
        max(0.0, local_retention)
        if source_reference.get("reference_type") == "projected_source"
        else min(max(0.0, captured_retention), max(0.0, local_retention))
    )
    broad_settings = target["broad_multibranch_support"]
    broad_multibranch_support = bool(
        logical_pixels >= int(broad_settings["minimum_logical_pixels"])
        and float(geometry.get("projected_short_axis_px", LEARNABILITY_DEFAULT_PROJECTED_SHORT_AXIS_PX))
        >= float(broad_settings["minimum_projected_short_axis_px"])
        and target_features["occupied_feature_cells"]
        >= int(broad_settings["minimum_occupied_feature_cells"])
        and target_features["salient_feature_cells"]
        >= int(broad_settings["minimum_salient_feature_cells"])
        and damage_retention >= float(target["minimum_damage_gradient_retention"])
    )
    geometry["p3_stride_px"] = int(settings["model_head"]["stride_px"])
    geometry["logical_visible_pixels"] = logical_pixels
    geometry["broad_multibranch_feature_support"] = broad_multibranch_support
    appearance["damage_specific_gradient_retention"] = damage_retention
    source_contrast = max(float(source_reference.get("damage_specific_contrast", LEARNABILITY_DEFAULT_DAMAGE_SPECIFIC_CONTRAST)), LEARNABILITY_PARAM_DECISION_SOURCE_CONTRAST)
    contrast_retention = float(target_features["damage_specific_contrast"]) / source_contrast
    source_chromatic = float(source_reference.get("local_chromatic_contrast_magnitude", LEARNABILITY_DEFAULT_LOCAL_CHROMATIC_CONTRAST_MAGNITUDE))
    target_chromatic = float(target_features.get("local_chromatic_contrast_magnitude", LEARNABILITY_DEFAULT_LOCAL_CHROMATIC_CONTRAST_MAGNITUDE))
    chromatic_retention = (
        target_chromatic / source_chromatic
        if source_chromatic >= float(target.get("minimum_reference_chromatic_contrast", LEARNABILITY_DEFAULT_MINIMUM_REFERENCE_CHROMATIC_CONTRAST))
        else None
    )
    appearance["damage_specific_contrast_retention"] = contrast_retention
    appearance["local_chromatic_contrast_retention"] = chromatic_retention
    appearance["correspondence_status"] = correspondence_status
    reasons: list[str] = []
    if logical_pixels < int(target["minimum_logical_pixels"]):
        reasons.append("below_minimum_logical_region_pixels")
    if width < float(target["hard_minimum_transverse_width_px"]):
        reasons.append("below_p3_hard_transverse_width")
    if relative_width < float(target["hard_minimum_source_relative_width"]):
        reasons.append("too_small_relative_to_source")
    if target_features["occupied_feature_cells"] < int(target["minimum_occupied_feature_cells"]):
        reasons.append("insufficient_p3_feature_cells")
    if target_features["salient_feature_cells"] < int(target["minimum_salient_feature_cells"]):
        reasons.append("damage_detail_not_retained")
    if target_features["usable_salient_feature_cells"] < int(target["minimum_salient_feature_cells"]):
        reasons.append("insufficient_unclipped_damage_features")
    if sample_count < int(appearance_settings["minimum_correspondence_samples"]):
        reasons.append("insufficient_correspondence_support")
    if bool(target.get("require_verified_correspondence", LEARNABILITY_DEFAULT_REQUIRE_VERIFIED_CORRESPONDENCE)) and correspondence_status != "verified":
        reasons.extend(correspondence_document.get("reason_codes", []))
        reasons.append("verified_spatial_correspondence_required")
    if damage_retention < float(target["minimum_damage_gradient_retention"]):
        reasons.append("damage_detail_not_retained")
    if contrast_retention < float(target.get("minimum_damage_contrast_retention", LEARNABILITY_DEFAULT_MINIMUM_DAMAGE_CONTRAST_RETENTION)):
        reasons.append("damage_specific_contrast_not_retained")
    if (
        chromatic_retention is not None
        and chromatic_retention < float(target.get("minimum_chromatic_contrast_retention", LEARNABILITY_DEFAULT_MINIMUM_CHROMATIC_CONTRAST_RETENTION))
    ):
        reasons.append("damage_chromatic_evidence_not_retained")
    if float(geometry.get("clipped_fraction", LEARNABILITY_DEFAULT_CLIPPED_FRACTION)) > float(
        target.get("maximum_automatic_clipped_fraction", LEARNABILITY_DEFAULT_MAXIMUM_AUTOMATIC_CLIPPED_FRACTION)
    ):
        reasons.append("excessive_projection_clipping")
    if (
        target_features["salient_highlight_fraction"]
        > float(appearance_settings["maximum_salient_highlight_fraction"])
    ):
        reasons.append("overexposed_damage_support")
    if (
        target_features["salient_dark_fraction"]
        > float(appearance_settings["maximum_salient_dark_fraction"])
    ):
        reasons.append("underexposed_damage_support")
    if (
        target_features["luminance_range"] < float(appearance_settings["minimum_absolute_luminance_range"])
        and target_features["sharpness"] < float(appearance_settings["minimum_absolute_sharpness"])
    ):
        reasons.append("damage_detail_not_retained")
    orientation = float(correspondence.get("gradient_orientation_agreement", LEARNABILITY_DEFAULT_GRADIENT_ORIENTATION_AGREEMENT))
    correlation = float(correspondence.get("affine_luminance_correlation", LEARNABILITY_DEFAULT_AFFINE_LUMINANCE_CORRELATION))
    if (
        orientation < float(appearance_settings["minimum_gradient_orientation_agreement"])
        and correlation
        < float(appearance_settings["minimum_correlation_for_orientation_bypass"])
    ):
        reasons.append("source_target_appearance_mismatch")
    if reasons:
        status = "reject_p3_learnability"
        tier = "rejected"
    elif (
        width < float(target["main_minimum_transverse_width_px"])
        or relative_width < float(target["main_minimum_source_relative_width"])
    ):
        status = "ambiguous"
        tier = "needs_review"
        if width < float(target["main_minimum_transverse_width_px"]):
            reasons.append("p3_width_review_band")
        if relative_width < float(target["main_minimum_source_relative_width"]):
            reasons.append("source_relative_width_review_band")
    else:
        status = "accepted"
        # Quality belongs to this verified target observation. The quality of
        # the historical source photograph is kept separately and must not
        # downgrade an independently verified projection.
        tier = "main"
    return {
        "status": status,
        "quality_tier": tier,
        "reason_codes": sorted(set(reasons)),
        "geometry_metrics": geometry,
        "appearance_metrics": appearance,
        "source_learnability": {
            key: value
            for key, value in source_reference.items()
            if key not in {"surface_appearance_samples", "reference_mask_rle"}
        },
        "score": float(previous.get("score", LEARNABILITY_DEFAULT_SCORE)),
    }


def _deterministic_hard_failure_reasons(
    component: dict[str, Any], settings: dict[str, Any]
) -> list[str]:
    """Return failures which make later image metrics unable to change the verdict."""

    geometry = component.get("decision", {}).get("geometry_metrics", {})
    target = settings["target"]
    logical_pixels = int(
        component.get("logical_fragment_group_pixels", geometry.get("visible_pixels", LEARNABILITY_DEFAULT_VISIBLE_PIXELS))
    )
    reasons: list[str] = []
    if logical_pixels < int(target["minimum_logical_pixels"]):
        reasons.append("below_minimum_logical_region_pixels")
    if float(geometry.get("transverse_width_p20_px", LEARNABILITY_DEFAULT_TRANSVERSE_WIDTH_P20_PX)) < float(
        target["hard_minimum_transverse_width_px"]
    ):
        reasons.append("below_p3_hard_transverse_width")
    if float(geometry.get("source_relative_transverse_width", LEARNABILITY_DEFAULT_SOURCE_RELATIVE_TRANSVERSE_WIDTH)) < float(
        target["hard_minimum_source_relative_width"]
    ):
        reasons.append("too_small_relative_to_source")
    if float(geometry.get("clipped_fraction", LEARNABILITY_DEFAULT_CLIPPED_FRACTION)) > float(
        target.get("maximum_automatic_clipped_fraction", LEARNABILITY_DEFAULT_MAXIMUM_AUTOMATIC_CLIPPED_FRACTION)
    ):
        reasons.append("excessive_projection_clipping")
    return sorted(set(reasons))


def _deterministic_hard_failure_batch(
    components: list[dict[str, Any]], settings: dict[str, Any]
) -> list[list[str]]:
    """Vectorized preflight for camera-level component batches."""

    if not components:
        return []
    target = settings["target"]
    geometry = [item.get("decision", {}).get("geometry_metrics", {}) for item in components]
    logical = np.asarray(
        [
            int(item.get("logical_fragment_group_pixels", values.get("visible_pixels", LEARNABILITY_DEFAULT_VISIBLE_PIXELS)))
            for item, values in zip(components, geometry, strict=True)
        ],
        dtype=np.int64,
    )
    width = np.asarray(
        [float(values.get("transverse_width_p20_px", LEARNABILITY_DEFAULT_TRANSVERSE_WIDTH_P20_PX)) for values in geometry],
        dtype=np.float64,
    )
    relative = np.asarray(
        [float(values.get("source_relative_transverse_width", LEARNABILITY_DEFAULT_SOURCE_RELATIVE_TRANSVERSE_WIDTH)) for values in geometry],
        dtype=np.float64,
    )
    clipped = np.asarray(
        [float(values.get("clipped_fraction", LEARNABILITY_DEFAULT_CLIPPED_FRACTION)) for values in geometry],
        dtype=np.float64,
    )
    failures = [list() for _ in components]
    for indices, reason in (
        (np.flatnonzero(logical < int(target["minimum_logical_pixels"])), "below_minimum_logical_region_pixels"),
        (np.flatnonzero(width < float(target["hard_minimum_transverse_width_px"])), "below_p3_hard_transverse_width"),
        (np.flatnonzero(relative < float(target["hard_minimum_source_relative_width"])), "too_small_relative_to_source"),
        (
            np.flatnonzero(
                clipped > float(target.get("maximum_automatic_clipped_fraction", LEARNABILITY_DEFAULT_MAXIMUM_AUTOMATIC_CLIPPED_FRACTION))
            ),
            "excessive_projection_clipping",
        ),
    ):
        for index in indices:
            failures[int(index)].append(reason)
    return [sorted(set(value)) for value in failures]


def _hard_rejection_decision(
    component: dict[str, Any],
    source_reference: dict[str, Any],
    settings: dict[str, Any],
    reasons: list[str],
) -> dict[str, Any]:
    """Create a decision-identical rejection without evaluating image evidence."""

    previous = component.get("decision", {})
    geometry = copy.deepcopy(previous.get("geometry_metrics", {}))
    logical_pixels = int(
        component.get("logical_fragment_group_pixels", geometry.get("visible_pixels", LEARNABILITY_DEFAULT_VISIBLE_PIXELS))
    )
    geometry.update(
        {
            "p3_stride_px": int(settings["model_head"]["stride_px"]),
            "logical_visible_pixels": logical_pixels,
            "broad_multibranch_feature_support": False,
        }
    )
    return {
        "status": "reject_p3_learnability",
        "quality_tier": "rejected",
        "reason_codes": sorted(set(reasons)),
        "geometry_metrics": geometry,
        "appearance_metrics": copy.deepcopy(previous.get("appearance_metrics", {})),
        "source_learnability": {
            key: value
            for key, value in source_reference.items()
            if key not in {"surface_appearance_samples", "reference_mask_rle"}
        },
        "analysis_evaluation": {
            "status": "not_evaluated_after_hard_failure",
            "metric_origin": "not_evaluated_after_hard_failure",
            "skipped_metrics": ["target_appearance", "spatial_correspondence"],
            "decisive_reason_codes": sorted(set(reasons)),
        },
        "score": float(previous.get("score", LEARNABILITY_DEFAULT_SCORE)),
    }


def evaluate_target_learnability(
    component: dict[str, Any],
    target_features: dict[str, Any],
    source_reference: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Public pure wrapper used by interactive reviewer reprojection."""
    return _decision(component, target_features, source_reference, settings)


def _projected_source_gate(
    component: dict[str, Any], features: dict[str, Any], settings: dict[str, Any]
) -> list[str]:
    configured = settings["projected_source"]
    decision = component.get("decision", {})
    geometry = decision.get("geometry_metrics", {})
    correspondence = component.get("spatial_correspondence", {})
    reasons: list[str] = []
    if correspondence.get("status") != "verified":
        reasons.append("projected_source_correspondence_not_verified")
    if int(component.get("logical_fragment_group_pixels", LEARNABILITY_DEFAULT_LOGICAL_FRAGMENT_GROUP_PIXELS)) < int(
        configured["minimum_visible_pixels"]
    ):
        reasons.append("projected_source_too_small")
    if float(geometry.get("transverse_width_p20_px", LEARNABILITY_DEFAULT_TRANSVERSE_WIDTH_P20_PX)) < float(
        configured["minimum_transverse_width_px"]
    ):
        reasons.append("projected_source_too_narrow")
    if float(geometry.get("incidence_p10", LEARNABILITY_DEFAULT_INCIDENCE_P10)) < float(
        configured["minimum_incidence_p10"]
    ):
        reasons.append("projected_source_too_oblique")
    if float(geometry.get("clipped_fraction", LEARNABILITY_DEFAULT_CLIPPED_FRACTION_2)) > float(
        configured["maximum_clipped_fraction"]
    ):
        reasons.append("projected_source_clipped")
    if float(geometry.get("border_clearance_px", LEARNABILITY_DEFAULT_BORDER_CLEARANCE_PX)) < float(
        configured["minimum_border_clearance_px"]
    ):
        reasons.append("projected_source_border_risk")
    if float(features.get("damage_specific_contrast", LEARNABILITY_DEFAULT_DAMAGE_SPECIFIC_CONTRAST)) < float(
        configured["minimum_damage_contrast"]
    ):
        reasons.append("projected_source_insufficient_damage_contrast")
    if int(features.get("usable_salient_feature_cells", LEARNABILITY_DEFAULT_USABLE_SALIENT_FEATURE_CELLS)) < int(
        configured["minimum_usable_salient_cells"]
    ):
        reasons.append("projected_source_insufficient_salient_cells")
    appearance = settings["appearance"]
    if float(features.get("salient_highlight_fraction", LEARNABILITY_DEFAULT_SALIENT_HIGHLIGHT_FRACTION)) > float(
        appearance["maximum_salient_highlight_fraction"]
    ):
        reasons.append("projected_source_overexposed")
    if float(features.get("salient_dark_fraction", LEARNABILITY_DEFAULT_SALIENT_DARK_FRACTION)) > float(
        appearance["maximum_salient_dark_fraction"]
    ):
        reasons.append("projected_source_underexposed")
    return sorted(set(reasons))


def _projected_source_rank(item: dict[str, Any]) -> tuple[Any, ...]:
    features = item["features"]
    geometry = item["geometry_metrics"]
    return (
        float(features.get("damage_specific_contrast", LEARNABILITY_DEFAULT_DAMAGE_SPECIFIC_CONTRAST)),
        int(features.get("usable_salient_feature_cells", LEARNABILITY_DEFAULT_USABLE_SALIENT_FEATURE_CELLS)),
        float(geometry.get("incidence_p10", LEARNABILITY_DEFAULT_INCIDENCE_P10)),
        float(geometry.get("transverse_width_p20_px", LEARNABILITY_DEFAULT_TRANSVERSE_WIDTH_P20_PX)),
        -float(geometry.get("gsd_m_per_px", float("inf"))),
        str(item["camera_id"]),
    )


def _project_samples_to_reference(
    samples: list[dict[str, Any]],
    *,
    camera: Any,
    mask_rle: dict[str, Any],
    mesh: Any,
) -> list[dict[str, Any]]:
    if not samples:
        return []
    face_ids = np.asarray([int(item["face_id"]) for item in samples], dtype=np.int64)
    barycentric = np.asarray([item["barycentric"] for item in samples], dtype=np.float64)
    triangles = np.asarray(mesh.positions[mesh.faces[face_ids]], dtype=np.float64)
    points = np.einsum("ni,nij->nj", barycentric, triangles) + mesh.origin_world
    pixels, depth = project_world_physical(points, camera)
    mask, offset_x, offset_y, _ = _local_mask(mask_rle)
    rounded = np.zeros((len(pixels), 2), dtype=np.int64)
    finite = np.isfinite(pixels).all(axis=1) & (depth > 0.0)
    rounded[finite] = np.rint(pixels[finite]).astype(np.int64)
    local_x = rounded[:, 0] - offset_x
    local_y = rounded[:, 1] - offset_y
    inside = (
        finite
        & (local_x >= 0)
        & (local_x < mask.shape[1])
        & (local_y >= 0)
        & (local_y < mask.shape[0])
    )
    indices = np.flatnonzero(inside)
    if len(indices):
        indices = indices[mask[local_y[indices], local_x[indices]]]
    projected: list[dict[str, Any]] = []
    for index in indices:
        projected.append(
            {
                **samples[int(index)],
                "source_pixel": [float(pixels[index, 0]), float(pixels[index, 1])],
            }
        )
    return projected


_LEARNABILITY_WORKER_CONTEXT: dict[str, Any] | None = None


def _initialize_learnability_worker(context: dict[str, Any]) -> None:
    """Initialize one isolated CPU worker with read-only shared inputs."""

    global _LEARNABILITY_WORKER_CONTEXT
    cv2.setNumThreads(1)
    loaded = dict(context)
    loaded["cameras"] = {
        camera.camera_id: camera
        for camera in load_cameras(
            Path(context["camera_csv"]), Path(context["image_root"])
        )
    }
    loaded["mesh"] = MeshCache.open(Path(context["mesh_root"]))
    loaded["reference_bank"] = CorrespondenceReferenceBank(
        Path(context["reference_bank_root"])
    )
    loaded["feature_cache"] = ImageFeatureCache(maximum_images=LEARNABILITY_DEFAULT_MAXIMUM_IMAGES)
    _LEARNABILITY_WORKER_CONTEXT = loaded


def _process_learnability_camera(path_text: str) -> dict[str, Any]:
    context = _LEARNABILITY_WORKER_CONTEXT
    if context is None:
        raise RuntimeError("learnability worker was not initialized")
    path = Path(path_text)
    parent = _read_json(path)["payload"]
    camera_id = str(parent["camera_id"])
    cameras = context["cameras"]
    camera = cameras[camera_id]
    settings = context["settings"]
    source_cameras = context["source_cameras"]
    active_references = context["active_references"]
    target_feature_cache = context["target_feature_cache"]
    eligible_components = [
        component
        for candidate in parent.get("candidates", [])
        if camera_id.casefold()
        not in source_cameras.get(str(candidate["region_id"]), set())
        for component in candidate.get("components", [])
        if "mask_rle" in component
    ]
    hard_failures = {
        id(component): reasons
        for component, reasons in zip(
            eligible_components,
            _deterministic_hard_failure_batch(eligible_components, settings),
            strict=True,
        )
    }
    needs_image = any(not hard_failures[id(item)] for item in eligible_components)
    opened = (
        Image.open(camera.image_path)
        if needs_image and camera.image_path is not None
        else None
    )
    accepted = 0
    unresolved: list[dict[str, Any]] = []
    contains_lq = False
    candidates: list[dict[str, Any]] = []
    try:
        for candidate in parent.get("candidates", []):
            region_id = str(candidate["region_id"])
            reference = active_references.get(
                region_id,
                {
                    "region_id": region_id,
                    "reference_type": "original_source",
                    "source_status": "ground_truth_feature_weak",
                    "reason_codes": ["source_learnability_record_missing"],
                    "sharpness": LEARNABILITY_DEFAULT_SHARPNESS_3,
                    "surface_appearance_samples": [],
                },
            )
            output_components: list[dict[str, Any]] = []
            is_source_camera = camera_id.casefold() in source_cameras.get(region_id, set())
            for component in candidate.get("components", []):
                output = copy.deepcopy(component)
                if is_source_camera:
                    output["decision"] = {
                        **output.get("decision", {}),
                        "status": "source_observation_not_duplicate_target",
                        "quality_tier": "source_only",
                        "reason_codes": ["alias_expanded_source_camera_excluded"],
                    }
                elif "mask_rle" not in component:
                    output["decision"] = {
                        **output.get("decision", {}),
                        "status": "reject_p3_learnability",
                        "quality_tier": "rejected",
                        "reason_codes": ["target_image_or_mask_unavailable"],
                    }
                elif hard_failures.get(id(component)):
                    reasons = hard_failures[id(component)]
                    output["decision"] = _hard_rejection_decision(
                        output, reference, settings, reasons
                    )
                    output["spatial_correspondence"] = {
                        "status": "not_evaluated_after_hard_failure",
                        "reason_codes": reasons,
                        "metrics": {},
                        "metric_origin": "not_evaluated_after_hard_failure",
                    }
                elif opened is None:
                    output["decision"] = {
                        **output.get("decision", {}),
                        "status": "reject_p3_learnability",
                        "quality_tier": "rejected",
                        "reason_codes": ["target_image_or_mask_unavailable"],
                    }
                else:
                    feature_key = (
                        camera_id,
                        region_id,
                        component.get("component_id"),
                    )
                    features = target_feature_cache.get(feature_key)
                    if features is None:
                        features = _target_feature_metrics(
                            component["mask_rle"], opened, settings
                        )
                    correspondence = copy.deepcopy(
                        component.get("spatial_correspondence", {})
                    )
                    if (
                        reference.get("reference_type") == "projected_source"
                        or correspondence.get("status") != "verified"
                    ):
                        reference_camera = cameras.get(str(reference.get("camera_id")))
                        if reference_camera is None:
                            correspondence = {
                                "status": "unresolved",
                                "reason_codes": ["source_reference_camera_missing"],
                                "metrics": {"sample_count": 0},
                            }
                        else:
                            try:
                                correspondence = spatial_correspondence(
                                    samples=reference.get(
                                        "surface_appearance_samples", []
                                    ),
                                    source_camera=reference_camera,
                                    target_camera=camera,
                                    target_mask_rle=component["mask_rle"],
                                    mesh=context["mesh"],
                                    cache=context["feature_cache"],
                                    settings=context["correspondence_settings"],
                                    captured_appearance=component.get(
                                        "decision", {}
                                    ).get("appearance_metrics", {}),
                                    prepared_reference=context["reference_bank"].get(
                                        region_id
                                    ),
                                )
                            except (OSError, ValueError) as error:
                                correspondence = {
                                    "status": "unresolved",
                                    "reason_codes": [
                                        "spatial_correspondence_recompute_failed"
                                    ],
                                    "metrics": {
                                        "sample_count": 0,
                                        "detail": str(error),
                                    },
                                }
                    output["spatial_correspondence"] = correspondence
                    output["decision"] = _decision(
                        output, features, reference, settings
                    )
                    status = output["decision"]["status"]
                    if status == "accepted":
                        accepted += 1
                        contains_lq |= output["decision"]["quality_tier"] == "lqsource"
                    elif status == "ambiguous":
                        unresolved.append(
                            {
                                "region_id": region_id,
                                "component_id": component.get("component_id"),
                                "reason_codes": output["decision"]["reason_codes"],
                            }
                        )
                output_components.append(output)
            candidates.append({**candidate, "components": output_components})
        for item in parent.get("unresolved_meaningful_components", []):
            reasons = set(item.get("reason_codes", []))
            if reasons & {
                "alignment_unresolved",
                "temporal_visibility_conflict",
                "temporally_recovered_exact_projection_pending",
                "fragmentation_secondary_processing",
            }:
                unresolved.append(item)
    finally:
        if opened is not None:
            opened.close()
    source_ids = context["source_ids_by_camera"].get(camera_id.casefold(), [])
    weak_source_ids = context["weak_source_ids_by_camera"].get(camera_id.casefold(), [])
    contains_lq |= bool(weak_source_ids)
    if unresolved:
        status = "needs_review"
    elif accepted or source_ids:
        status = "lqsource" if contains_lq else "main_eligible"
    else:
        status = "excluded_no_verified_label"
    return {
        "schema_version": "approach3_candidate_learnability_v2",
        "camera_id": camera_id,
        "image_name": parent.get("image_name"),
        "parent_candidate_delta_sha256": sha256_file(path),
        "camera_status": status,
        "accepted_component_count": accepted,
        "contains_lqsource": contains_lq,
        "weak_source_region_ids": weak_source_ids,
        "unresolved_meaningful_components": unresolved,
        "alignment": parent.get("alignment"),
        "candidates": candidates,
    }


class LearnabilityPipeline:
    def __init__(
        self,
        configuration: LoadedConfiguration,
        *,
        parent_run: str,
        run_name: str,
        learnability_file: Path | None = None,
    ) -> None:
        if parent_run == run_name:
            raise LearnabilityError("learnability stage requires a new run name")
        self.configuration = configuration
        self.parent_run = parent_run
        self.parent_root = configuration.paths.run_root / parent_run
        self.run_name = run_name
        self.run_root = configuration.paths.validate_write_target(configuration.paths.run_root / run_name)
        self.settings = load_learnability_configuration(learnability_file)
        self.feedback = _load_review_feedback(self.settings)
        self.progress = ProgressReporter(self.run_root / "pipeline_state.json")
        self.lock = SingleRunLock(self.run_root / ".run.lock")

    def _identity(self) -> str:
        return canonical_json_sha256(
            {
                "schema_version": "approach3_learnability_run_identity_v2",
                "parent_run": self.parent_run,
                "parent_summary_sha256": sha256_file(self.parent_root / "summary.json"),
                "parent_input_sha256": sha256_file(
                    self.configuration.paths.run_root
                    / _read_json(self.parent_root / "run_manifest.json")["parent_run"]
                    / "input_manifest.json"
                ),
                "settings": self.settings,
                "review_feedback": self.feedback,
            }
        )

    def _parent_input(self) -> tuple[Path, dict[str, Any]]:
        parent_fast = _read_json(self.parent_root / "run_manifest.json")["parent_run"]
        path = self.configuration.paths.run_root / parent_fast / "input_manifest.json"
        return path, _read_json(path)

    def audit(self) -> Path:
        with self.lock:
            identity = self._identity()
            audit_path = self.run_root / "learnability_audit.json"
            source_manifest_path = (
                self.run_root / "checkpoints" / "source_learnability.manifest.json"
            )
            if audit_path.is_file() and source_manifest_path.is_file():
                existing_audit = _read_json(audit_path)
                if existing_audit.get("run_identity") != identity:
                    raise LearnabilityError(
                        "completed learnability audit identity differs from current inputs"
                    )
                self.progress.update(
                    stage="source_learnability_adopted",
                    completed=1,
                    total=1,
                    status="stage_complete",
                )
                return audit_path
            input_path, input_manifest = self._parent_input()
            image_index = build_image_index(self.configuration.paths.image_root)
            preliminary: list[dict[str, Any]] = []
            labels = sorted(input_manifest["labels"], key=lambda item: item["region_id"])
            labels_by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for label in labels:
                labels_by_camera[str(label["source_camera_id"]).casefold()].append(label)
            completed = 0
            for camera_key in sorted(labels_by_camera):
                image_path = image_index.get(camera_key)
                if image_path is None:
                    raise LearnabilityError(
                        f"source image is missing: {labels_by_camera[camera_key][0]['source_camera_id']}"
                    )
                with Image.open(image_path) as opened:
                    image_rgb = np.asarray(opened.convert("RGB"))
                for label in labels_by_camera[camera_key]:
                    metrics = source_polygon_feature_metrics_rgb(
                        label["pixel_vertices"], image_rgb, self.settings
                    )
                    preliminary.append(
                        {"label": label, "metrics": metrics, "image_path": image_path}
                    )
                    completed += 1
                    self.progress.update(
                        stage="source_learnability_scan",
                        completed=completed,
                        total=len(labels),
                        current_id=label["region_id"],
                    )
            baseline = _project_baseline([item["metrics"] for item in preliminary], self.settings)
            store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
            source_records: list[dict[str, Any]] = []
            feedback_by_region = {
                str(item["region_id"]): item
                for item in self.feedback.get("source_quality_feedback", [])
            }
            for item in preliminary:
                label = item["label"]
                status, reasons = _source_decision(item["metrics"], baseline, self.settings)
                feedback = feedback_by_region.get(label["region_id"])
                if feedback is not None and feedback.get("verdict") == "low_quality_original_source":
                    status = "ground_truth_feature_weak"
                    reasons = sorted(
                        set(reasons)
                        | set(map(str, feedback.get("reason_codes", [])))
                        | {"reviewer_confirmed_low_quality_original_source"}
                    )
                record = {
                    "schema_version": "approach3_source_learnability_v2",
                    "region_id": label["region_id"],
                    "source_camera_id": label["source_camera_id"],
                    "source_line_number": label["source_line_number"],
                    "source_line_sha256": label["source_line_sha256"],
                    "effective_coordinate_fingerprint": label["effective_coordinate_fingerprint"],
                    "source_status": status,
                    "reason_codes": reasons,
                    "metrics": item["metrics"],
                    "project_baseline": baseline,
                    "review_feedback": feedback,
                }
                store.write_unit("source_learnability", label["region_id"], record)
                source_records.append(record)
            source_manifest = store.freeze_stage("source_learnability")

            cameras = load_cameras(
                self.configuration.paths.camera_csv, self.configuration.paths.image_root
            )
            camera_map = {camera.camera_id.casefold(): camera for camera in cameras}
            polygon_labels = load_polygon_labels(
                self.configuration.paths.mapping_gt_root,
                {key: (camera.width, camera.height) for key, camera in camera_map.items()},
                class_ids=(0,),
                label_enlargement_factor=1.0,
                skip_uncalibrated_camera_labels=True,
            )
            label_map = {label.region_id: label for label in polygon_labels}
            filtered = _load_filtered_records(self.parent_root)
            aliases, alias_diagnostics = hardened_exact_implicit_overlap_aliases(
                filtered,
                label_map,
                camera_map,
                _mesh_cache(self.configuration),
                minimum_smaller_coverage=float(
                    self.settings["alias"]["minimum_smaller_surface_coverage"]
                ),
                minimum_larger_coverage=float(
                    self.settings["alias"]["minimum_larger_surface_coverage"]
                ),
                tolerance_px=float(
                    self.configuration.pipeline["source_surface"]["maximum_roundtrip_error_px"]
                ),
                maximum_depth=int(
                    self.configuration.pipeline["source_surface"][
                        "maximum_distortion_subdivision_depth"
                    ]
                ),
                edge_precision=int(
                    self.configuration.pipeline["source_surface"][
                        "shared_edge_parameter_precision"
                    ]
                ),
            )
            groups = {
                canonical: sorted(raw for raw, target in aliases.items() if target == canonical)
                for canonical in sorted(set(aliases.values()))
            }
            alias_document = {
                "schema_version": "approach3_hardened_exact_overlap_groups_v1",
                "rule": "physical_overlap_95pct_smaller_70pct_larger_complete_link",
                "aliases": aliases,
                "groups": groups,
                "pair_diagnostics": alias_diagnostics,
            }
            atomic_write_json(self.run_root / "hardened_exact_surface_overlap_groups.json", alias_document)
            parent_aliases = _read_json(self.parent_root / "exact_surface_overlap_groups.json")
            audit = {
                "schema_version": "approach3_learnability_audit_v1",
                "run_identity": identity,
                "parent_run": self.parent_run,
                "parent_files": {
                    "summary.json": sha256_file(self.parent_root / "summary.json"),
                    "run_manifest.json": sha256_file(self.parent_root / "run_manifest.json"),
                    "input_manifest.json": sha256_file(input_path),
                    "candidate_delta_manifest": sha256_file(
                        self.parent_root / "checkpoints" / "candidate_delta_v3.manifest.json"
                    ),
                },
                "model_head": self.settings["model_head"],
                "project_baseline": baseline,
                "source_region_count": len(source_records),
                "weak_source_region_ids": sorted(
                    item["region_id"]
                    for item in source_records
                    if item["source_status"] == "ground_truth_feature_weak"
                ),
                "source_learnability_manifest_sha256": sha256_file(source_manifest),
                "parent_aliases_sha256": canonical_json_sha256(parent_aliases.get("aliases", {})),
                "hardened_aliases_sha256": canonical_json_sha256(aliases),
            }
            atomic_write_json(self.run_root / "learnability_audit.json", audit)
            atomic_write_json(self.run_root / "learnability_settings.json", self.settings)
            if self.feedback:
                atomic_write_json(self.run_root / "manual_review_feedback.json", self.feedback)
            atomic_write_json(
                self.run_root / "run_manifest.json",
                {
                    "schema_version": "approach3_learnability_run_manifest_v2",
                    "run_identity": identity,
                    "parent_run": self.parent_run,
                    "settings_sha256": canonical_json_sha256(self.settings),
                    "parent_summary_sha256": sha256_file(self.parent_root / "summary.json"),
                },
            )
            return self.run_root / "learnability_audit.json"

    def run(self) -> Path:
        with self.lock:
            if not (self.run_root / "learnability_audit.json").is_file():
                raise LearnabilityError("run audit-learnability before run-learnability")
            identity = self._identity()
            audit = _read_json(self.run_root / "learnability_audit.json")
            if audit["run_identity"] != identity:
                raise LearnabilityError("learnability audit identity differs from current inputs")
            source_records = {
                path.stem: _read_json(path)["payload"]
                for path in sorted(
                    (self.run_root / "checkpoints" / "source_learnability").glob("*.json")
                )
            }
            input_path, input_manifest = self._parent_input()
            parent_groups = _read_json(self.parent_root / "exact_surface_overlap_groups.json")
            old_groups = parent_groups.get("groups", {})
            old_aliases = parent_groups.get("aliases", {})
            members_by_canonical = {
                canonical: list(members) for canonical, members in old_groups.items()
            }
            for region_id in source_records:
                canonical = old_aliases.get(region_id, region_id)
                members_by_canonical.setdefault(canonical, []).append(region_id)
            source_cameras: dict[str, set[str]] = defaultdict(set)
            label_by_region = {item["region_id"]: item for item in input_manifest["labels"]}
            for canonical, members in members_by_canonical.items():
                for member in sorted(set(members)):
                    label = label_by_region.get(member)
                    if label is not None:
                        source_cameras[canonical].add(label["source_camera_id"].casefold())

            def original_source_reference(region_id: str) -> dict[str, Any]:
                members = sorted(set(members_by_canonical.get(region_id, [region_id])))
                choices = [source_records[item] for item in members if item in source_records]
                if not choices:
                    return {
                        "region_id": region_id,
                        "reference_type": "original_source",
                        "source_status": "ground_truth_feature_weak",
                        "reason_codes": ["source_learnability_record_missing"],
                        "sharpness": 1.0,
                        "surface_appearance_samples": [],
                    }
                best = max(
                    choices,
                    key=lambda item: (
                        item["source_status"] == "trainable_source",
                        float(item["metrics"]["damage_specific_contrast"]),
                        item["region_id"],
                    ),
                )
                filtered = filtered_by_region.get(best["region_id"], {})
                return {
                    "region_id": best["region_id"],
                    "reference_type": "original_source",
                    "camera_id": best["source_camera_id"],
                    "source_status": (
                        "trainable_source"
                        if any(item["source_status"] == "trainable_source" for item in choices)
                        else "ground_truth_feature_weak"
                    ),
                    "member_region_ids": members,
                    "reason_codes": sorted(
                        {reason for item in choices for reason in item["reason_codes"]}
                    ),
                    "surface_appearance_samples": copy.deepcopy(
                        filtered.get("surface_appearance_samples", [])
                    ),
                    **best["metrics"],
                }

            cameras = {
                camera.camera_id: camera
                for camera in load_cameras(
                    self.configuration.paths.camera_csv, self.configuration.paths.image_root
                )
            }
            paths = sorted(
                (self.parent_root / "checkpoints" / "candidate_delta_v3").glob("*.json")
            )
            filtered_by_region = {
                item["label"]["region_id"]: item for item in _load_filtered_records(self.parent_root)
            }
            mesh = _mesh_cache(self.configuration)
            base_references = {
                canonical: original_source_reference(canonical)
                for canonical in sorted(members_by_canonical)
            }
            weak_regions = {
                region_id
                for region_id, reference in base_references.items()
                if reference["source_status"] == "ground_truth_feature_weak"
            }
            store = CheckpointStore(self.run_root / "checkpoints", run_identity=identity)
            frozen_reference_manifest = (
                self.run_root / "checkpoints" / "source_reference.manifest.json"
            )
            resumed_references = {
                path.stem: _read_json(path)["payload"]
                for path in sorted(
                    (self.run_root / "checkpoints" / "source_reference").glob("*.json")
                )
            } if frozen_reference_manifest.is_file() else {}
            resume_references = bool(
                frozen_reference_manifest.is_file()
                and set(base_references).issubset(resumed_references)
            )
            projected_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
            target_feature_cache: dict[tuple[str, str, int | None], dict[str, Any]] = {}
            if (
                bool(self.settings.get("projected_source", {}).get("enabled", LEARNABILITY_DEFAULT_ENABLED))
                and not resume_references
            ):
                for path_index, path in enumerate(paths, start=1):
                    parent = _read_json(path)["payload"]
                    camera_id = parent["camera_id"]
                    relevant = [
                        candidate
                        for candidate in parent.get("candidates", [])
                        if candidate["region_id"] in weak_regions
                        and camera_id.casefold()
                        not in source_cameras.get(candidate["region_id"], set())
                    ]
                    if not relevant:
                        continue
                    camera = cameras[camera_id]
                    if camera.image_path is None:
                        continue
                    with Image.open(camera.image_path) as opened:
                        for candidate in relevant:
                            for component in candidate.get("components", []):
                                if "mask_rle" not in component:
                                    continue
                                features = _target_feature_metrics(
                                    component["mask_rle"], opened, self.settings
                                )
                                target_feature_cache[
                                    (camera_id, str(candidate["region_id"]), component.get("component_id"))
                                ] = features
                                reasons = _projected_source_gate(component, features, self.settings)
                                if reasons:
                                    continue
                                projected_candidates[candidate["region_id"]].append(
                                    {
                                        "camera_id": camera_id,
                                        "component_id": component.get("component_id"),
                                        "mask_rle": component["mask_rle"],
                                        "features": features,
                                        "geometry_metrics": copy.deepcopy(
                                            component["decision"].get("geometry_metrics", {})
                                        ),
                                        "spatial_correspondence": copy.deepcopy(
                                            component.get("spatial_correspondence", {})
                                        ),
                                    }
                                )
                    if path_index % 50 == 0:
                        self.progress.update(
                            stage="projected_source_discovery",
                            completed=path_index,
                            total=len(paths),
                            current_id=camera_id,
                        )

            active_references: dict[str, dict[str, Any]] = {}
            minimum_consensus = int(
                self.settings.get("projected_source", {}).get("minimum_consensus_views", LEARNABILITY_DEFAULT_MINIMUM_CONSENSUS_VIEWS)
            )
            correspondence_settings = load_robustness_configuration()["correspondence"]
            for region_id in sorted(base_references):
                if resume_references:
                    active_references[region_id] = resumed_references[region_id]
                    continue
                original = base_references[region_id]
                pool = projected_candidates.get(region_id, [])
                distinct_cameras = {item["camera_id"] for item in pool}
                selected: dict[str, Any] | None = None
                projected_samples: list[dict[str, Any]] = []
                if (
                    original["source_status"] == "ground_truth_feature_weak"
                    and len(distinct_cameras) >= minimum_consensus
                ):
                    members = sorted(set(members_by_canonical.get(region_id, [region_id])))
                    raw_samples = [
                        copy.deepcopy(sample)
                        for member in members
                        for sample in filtered_by_region.get(member, {}).get(
                            "surface_appearance_samples", []
                        )
                    ]
                    for candidate in sorted(pool, key=_projected_source_rank, reverse=True):
                        projected = _project_samples_to_reference(
                            raw_samples,
                            camera=cameras[candidate["camera_id"]],
                            mask_rle=candidate["mask_rle"],
                            mesh=mesh,
                        )
                        if len(projected) >= int(correspondence_settings["minimum_samples"]):
                            selected = candidate
                            projected_samples = projected
                            break
                if selected is None:
                    reference = {
                        **original,
                        "projected_source_search": {
                            "eligible_camera_count": len(distinct_cameras),
                            "minimum_consensus_views": minimum_consensus,
                            "replacement_applied": False,
                        },
                    }
                else:
                    reference = {
                        "schema_version": "approach3_active_source_reference_v1",
                        "region_id": region_id,
                        "member_region_ids": original.get("member_region_ids", [region_id]),
                        "reference_type": "projected_source",
                        "source_status": "projected_source",
                        "camera_id": selected["camera_id"],
                        "component_id": selected["component_id"],
                        "reason_codes": ["low_quality_original_replaced_by_best_verified_projection"],
                        "original_source_reference": {
                            key: value
                            for key, value in original.items()
                            if key not in {"surface_appearance_samples"}
                        },
                        "reference_mask_rle": selected["mask_rle"],
                        "surface_appearance_samples": projected_samples,
                        "geometry_metrics": selected["geometry_metrics"],
                        "projected_source_search": {
                            "eligible_camera_count": len(distinct_cameras),
                            "minimum_consensus_views": minimum_consensus,
                            "replacement_applied": True,
                            "rank_policy": "damage_contrast_cells_incidence_width_gsd_camera",
                        },
                        **selected["features"],
                    }
                if "schema_version" not in reference:
                    reference["schema_version"] = "approach3_active_source_reference_v1"
                active_references[region_id] = reference
                store.write_unit("source_reference", region_id, reference)
            source_reference_manifest = (
                frozen_reference_manifest
                if resume_references
                else store.freeze_stage("source_reference")
            )

            def source_reference(region_id: str) -> dict[str, Any]:
                return active_references.get(region_id, original_source_reference(region_id))

            try:
                reference_bank = CorrespondenceReferenceBank.build(
                    self.run_root / "cache" / "correspondence_reference_bank",
                    references=active_references,
                    cameras=cameras,
                    mesh=mesh,
                    progress=lambda stage, completed, total, current_id: self.progress.update(
                        stage=stage,
                        completed=completed,
                        total=total,
                        current_id=current_id,
                    ),
                )
            except Exception as error:
                self.progress.update(
                    stage="reference_bank",
                    completed=0,
                    total=len(active_references),
                    status="failed",
                    error=str(error),
                )
                raise
            atomic_write_json(
                self.run_root / "analytics_execution.json",
                {
                    "schema_version": "approach3_analytics_execution_v1",
                    "decision_semantics": "decision_identical",
                    "hard_failure_short_circuit": True,
                    "correspondence_reference_bank_identity": reference_bank.identity,
                    "opencv_worker_threads": 1,
                },
            )
            source_ids_by_camera: dict[str, list[str]] = defaultdict(list)
            weak_source_ids_by_camera: dict[str, list[str]] = defaultdict(list)
            for label in input_manifest["labels"]:
                camera_key = str(label["source_camera_id"]).casefold()
                region_id = str(label["region_id"])
                source_ids_by_camera[camera_key].append(region_id)
                if source_records.get(region_id, {}).get("source_status") == "ground_truth_feature_weak":
                    weak_source_ids_by_camera[camera_key].append(region_id)

            counts: dict[str, int] = defaultdict(int)
            pending_paths: list[Path] = []
            completed = 0
            for path in paths:
                existing = store.read_unit("candidate_learnability", path.stem)
                if existing is None:
                    pending_paths.append(path)
                else:
                    counts[str(existing["camera_status"])] += 1
                    completed += 1

            limits = automatic_limits(detect_hardware())
            workers = min(LEARNABILITY_PARAM_RUN_INTEGER_LIMIT, limits.cv_workers)
            cv2.setNumThreads(1)
            worker_context = {
                "camera_csv": str(self.configuration.paths.camera_csv),
                "image_root": str(self.configuration.paths.image_root),
                "mesh_root": str(mesh.root),
                "reference_bank_root": str(reference_bank.root),
                "settings": self.settings,
                "correspondence_settings": correspondence_settings,
                "source_cameras": dict(source_cameras),
                "active_references": active_references,
                "source_ids_by_camera": dict(source_ids_by_camera),
                "weak_source_ids_by_camera": dict(weak_source_ids_by_camera),
                "target_feature_cache": target_feature_cache,
            }
            execution = _read_json(self.run_root / "analytics_execution.json")
            execution.update(
                {
                    "worker_model": "adaptive_bounded_process_pool",
                    "analysis_workers": workers,
                    "maximum_in_flight_cameras": limits.maximum_camera_batch,
                    "checkpoint_writer_threads": 2,
                    "maximum_ram_bytes": limits.maximum_ram_bytes,
                    "resumed_completed_camera_count": completed,
                }
            )
            atomic_write_json(self.run_root / "analytics_execution.json", execution)

            scheduler = DeterministicProcessScheduler(
                workers=workers,
                maximum_pending=limits.maximum_camera_batch,
                limits=limits,
                initializer=_initialize_learnability_worker,
                initargs=(worker_context,),
            )
            scheduled = [
                ScheduledItem(unit_id=path.stem, value=str(path), estimated_ram_bytes=768 * 1024**2)
                for path in pending_paths
            ]
            pending_writes: deque[
                tuple[str, str, Future[Any]]
            ] = deque()

            def finish_write(unit_id: str, status: str, future: Future[Any]) -> None:
                nonlocal completed
                future.result()
                counts[status] += 1
                completed += 1
                if completed % 10 == 0 or completed == len(paths):
                    self.progress.update(
                        stage="p3_learnability",
                        completed=completed,
                        total=len(paths),
                        current_id=unit_id,
                    )

            try:
                with ThreadPoolExecutor(
                    max_workers=LEARNABILITY_DEFAULT_MAX_WORKERS, thread_name_prefix="annotation-checkpoint"
                ) as writers:
                    for unit_id, payload in scheduler.map_ordered(
                        scheduled, _process_learnability_camera
                    ):
                        pending_writes.append(
                            (
                                unit_id,
                                str(payload["camera_status"]),
                                writers.submit(
                                    store.write_unit,
                                    "candidate_learnability",
                                    unit_id,
                                    payload,
                                ),
                            )
                        )
                        if len(pending_writes) >= LEARNABILITY_RUN_LEN_PENDING_WRITES_THRESHOLD:
                            finish_write(*pending_writes.popleft())
                    while pending_writes:
                        finish_write(*pending_writes.popleft())
            except Exception as error:
                self.progress.update(
                    stage="p3_learnability",
                    completed=completed,
                    total=len(paths),
                    status="failed",
                    error=str(error),
                )
                raise
            manifest = store.freeze_stage("candidate_learnability")
            summary = {
                "schema_version": "approach3_learnability_summary_v2",
                "run_identity": identity,
                "parent_run": self.parent_run,
                "camera_counts": dict(sorted(counts.items())),
                "source_learnability_manifest_sha256": sha256_file(
                    self.run_root / "checkpoints" / "source_learnability.manifest.json"
                ),
                "candidate_learnability_manifest_sha256": sha256_file(manifest),
                "source_reference_manifest_sha256": sha256_file(source_reference_manifest),
                "projected_source_region_ids": sorted(
                    region_id
                    for region_id, reference in active_references.items()
                    if reference.get("reference_type") == "projected_source"
                ),
            }
            atomic_write_json(self.run_root / "summary.json", summary)
            self.progress.update(
                stage="p3_learnability", completed=len(paths), total=len(paths), status="complete"
            )
            return self.run_root / "summary.json"
