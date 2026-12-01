from __future__ import annotations

import json
import base64
import gzip
import hashlib
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .hashing import canonical_json_sha256, sha256_file
from .models import Camera, SemanticMaskObservation

# Module parameters. Explicit configuration overrides take precedence.
SEMANTIC_PREDICTIONS_DEFAULT_VERIFY_MASKS = True
SEMANTIC_PREDICTIONS_DEFAULT_VERIFY_IMAGES = False
SEMANTIC_PREDICTIONS_DECODE_COMPRESSED_COCO_COUNTS_LEN_RESULT_THRESHOLD = 2
SEMANTIC_PREDICTIONS_LOAD_SEMANTIC_PREDICTION_INVENTORY_ABS_FLOAT_RECORD_GET_PREDICTION_POSITIVE_FRACTION_1_0_E = 1e-12
SEMANTIC_PREDICTIONS_DEFAULT_SCALE = 65535.0
SEMANTIC_PREDICTIONS_DECODE_POSITIVE_CONFIDENCE_QUANTIZED_ABS_SCALE_FLOAT_SPECIFICATION_SCALE_THRESHOLD = 1e-15
SEMANTIC_PREDICTIONS_DEFAULT_CONNECTIVITY = 8
SEMANTIC_PREDICTIONS_VALIDATE_CONFIDENCE_REGIONS_STATS_SHAPE_1_THRESHOLD = 5
SEMANTIC_PREDICTIONS_VALIDATE_CONFIDENCE_REGIONS_ABS_ACTUAL_MEAN_MEAN_THRESHOLD = 1e-08
SEMANTIC_PREDICTIONS_VALIDATE_CONFIDENCE_REGIONS_ABS_ACTUAL_MEAN_MEAN_THRESHOLD_2 = 0.5
SEMANTIC_PREDICTIONS_DECODE_COMPRESSED_COCO_COUNTS_CODE_THRESHOLD = 63
SEMANTIC_PREDICTIONS_LOAD_SEMANTIC_PREDICTION_INVENTORY_INFERENCE_THRESHOLD_THRESHOLD = 0.5
SEMANTIC_PREDICTIONS_LOAD_SEMANTIC_PREDICTION_INVENTORY_LEN_CHECKPOINT_HASH_THRESHOLD = 64
SEMANTIC_PREDICTIONS_DEFAULT_SOURCE_INDEX = 1
SEMANTIC_PREDICTIONS_DEFAULT_WIDTH = 1
SEMANTIC_PREDICTIONS_DEFAULT_HEIGHT = 1
SEMANTIC_PREDICTIONS_DEFAULT_CATEGORY_ID = 1
SEMANTIC_PREDICTIONS_DEFAULT_PREDICTION_POSITIVE_PIXELS = 1
SEMANTIC_PREDICTIONS_DEFAULT_THRESHOLD = 1.0
SEMANTIC_PREDICTIONS_DEFAULT_SOURCE_BYTE_SIZE = 1
SEMANTIC_PREDICTIONS_DEFAULT_COUNT = 0
SEMANTIC_PREDICTIONS_DEFAULT_IMAGE_COUNT = 1
SEMANTIC_PREDICTIONS_LOAD_SEMANTIC_PREDICTION_INVENTORY_LEN_VALUE_THRESHOLD = 64
SEMANTIC_PREDICTIONS_DEFAULT_REGION_COUNT = 1
SEMANTIC_PREDICTIONS_DEFAULT_PREDICTION_POSITIVE_FRACTION = 0.0
SEMANTIC_PREDICTIONS_DEFAULT_SCALE_2 = 1.0
SEMANTIC_PREDICTIONS_DEFAULT_SCALE_3 = 255.0
SEMANTIC_PREDICTIONS_DEFAULT_PREDICTION_POSITIVE_FRACTION_2 = 1.0



SEMANTIC_SCHEMA = "labell3d-semantic-full-dataset-rle-v1"
SEMANTIC_CONFIDENCE_SCHEMA = (
    "labell3d-semantic-full-dataset-confidence-rle-v1"
)
SEMANTIC_CONFIDENCE_U16_SCHEMA = (
    "labell3d-semantic-full-dataset-confidence-rle-u16-v1"
)
SUPPORTED_SEMANTIC_SCHEMAS = {
    SEMANTIC_SCHEMA,
    SEMANTIC_CONFIDENCE_SCHEMA,
    SEMANTIC_CONFIDENCE_U16_SCHEMA,
}
CONFIDENCE_SEMANTIC_SCHEMAS = {
    SEMANTIC_CONFIDENCE_SCHEMA,
    SEMANTIC_CONFIDENCE_U16_SCHEMA,
}


def _format_schema(value):
    """Match the encoding of producer-qualified legacy WACV prediction inventories."""
    if isinstance(value, str) and value.startswith("wacv-"):
        producer, separator, encoding = value[5:].partition("-semantic-full-dataset-")
        if producer and separator:
            return "labell3d-semantic-full-dataset-" + encoding
    return value


class SemanticPredictionError(ValueError):
    pass


@dataclass(frozen=True)
class SemanticPredictionInventory:
    path: Path
    file_sha256: str
    metadata: dict[str, Any]
    observations: tuple[SemanticMaskObservation, ...]
    input_category_to_class: dict[int, int]

    @property
    def nonempty_count(self) -> int:
        return sum(item.positive_pixels > 0 for item in self.observations)

    @property
    def empty_count(self) -> int:
        return len(self.observations) - self.nonempty_count

    @property
    def has_positive_pixel_confidence(self) -> bool:
        return _format_schema(self.metadata.get("schema_version")) in CONFIDENCE_SEMANTIC_SCHEMAS

    @property
    def has_region_mean_confidence(self) -> bool:
        return self.metadata.get('confidence', {}).get('kind') == 'connected_region_mean_raw_model_score'

    @property
    def has_region_confidence(self) -> bool:
        return self.has_positive_pixel_confidence or self.has_region_mean_confidence


def decode_positive_confidence_quantized(
    document: dict[str, Any], *, expected_count: int | None = None
) -> np.ndarray:
    """Decode validated uint8 or little-endian uint16 positive-pixel scores."""

    specifications = {
        "wacv-positive-pixel-confidence-u8-v1": {
            "dtype_name": "uint8",
            "dtype": np.dtype(np.uint8),
            "hash_key": "uint8_sha256",
            "scale": 1.0/255.0,
        },
        "wacv-positive-pixel-confidence-u16-v1": {
            "dtype_name": "uint16_little_endian",
            "dtype": np.dtype("<u2"),
            "hash_key": "uint16_le_sha256",
            "scale": 1.0/SEMANTIC_PREDICTIONS_DEFAULT_SCALE,
        },
    }
    try:
        specification = specifications.get(str(document["schema_version"]))
        if specification is None:
            raise SemanticPredictionError("unsupported positive-pixel confidence schema")
        if document["compression"] != "zlib_level_6_then_base64":
            raise SemanticPredictionError("unsupported positive-pixel confidence compression")
        if document["dtype"] != specification["dtype_name"]:
            raise SemanticPredictionError("positive-pixel confidence dtype differs from schema")
        if document["order"] != "COCO_column_major_foreground_pixel_order":
            raise SemanticPredictionError("positive-pixel confidence order differs")
        if document["scope"] != "predicted_positive_pixels_only":
            raise SemanticPredictionError("positive-pixel confidence scope differs")
        count = int(document["count"])
        compressed = base64.b64decode(str(document["data"]), validate=True)
        if len(compressed) != int(document["compressed_bytes"]):
            raise SemanticPredictionError("compressed confidence byte count differs")
        raw = zlib.decompress(compressed)
        expected_bytes = count*int(specification["dtype"].itemsize)
        if len(raw) != expected_bytes:
            raise SemanticPredictionError("positive-pixel confidence byte count differs")
        if hashlib.sha256(raw).hexdigest() != str(document[specification["hash_key"]]):
            raise SemanticPredictionError("positive-pixel confidence hash mismatch")
        if expected_count is not None and count != int(expected_count):
            raise SemanticPredictionError("confidence and binary-mask counts differ")
        scale = float(document["scale"])
        offset = float(document["offset"])
        if abs(scale-float(specification["scale"])) > SEMANTIC_PREDICTIONS_DECODE_POSITIVE_CONFIDENCE_QUANTIZED_ABS_SCALE_FLOAT_SPECIFICATION_SCALE_THRESHOLD or offset != 0.0:
            raise SemanticPredictionError("positive-pixel confidence quantization differs")
    except (KeyError, TypeError, ValueError, zlib.error) as exc:
        if isinstance(exc, SemanticPredictionError):
            raise
        raise SemanticPredictionError("invalid positive-pixel confidence payload") from exc
    return np.frombuffer(raw, dtype=specification["dtype"]).copy()


def decode_positive_confidence_u8(
    document: dict[str, Any], *, expected_count: int | None = None
) -> np.ndarray:
    """Decode and validate positive-pixel scores from the confidence schema.

    The array follows the positive pixels of the binary mask in COCO/F-order.
    Values are raw quantized model scores, not calibrated probabilities of a
    correct 3D proposal.
    """

    values = decode_positive_confidence_quantized(
        document, expected_count=expected_count
    )
    if values.dtype != np.dtype(np.uint8):
        raise SemanticPredictionError("positive-pixel confidence dtype is not uint8")
    return values


def validate_confidence_regions(
    mask: np.ndarray,
    confidence_quantized: np.ndarray,
    regions: tuple[dict[str, Any], ...],
    *,
    component_labels: np.ndarray | None = None,
    component_stats: np.ndarray | None = None,
) -> dict[int, float]:
    """Validate producer 8-connected regions and return their mean scores."""

    import cv2

    values = np.asarray(mask, dtype=np.uint8)
    if component_labels is None or component_stats is None:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            values, connectivity=SEMANTIC_PREDICTIONS_DEFAULT_CONNECTIVITY
        )
    else:
        labels = np.asarray(component_labels)
        stats = np.asarray(component_stats)
        count = len(stats)
        if labels.shape != values.shape or stats.ndim != 2 or stats.shape[1] < SEMANTIC_PREDICTIONS_VALIDATE_CONFIDENCE_REGIONS_STATS_SHAPE_1_THRESHOLD:
            raise SemanticPredictionError(
                "precomputed confidence component geometry is invalid"
            )
    if len(regions) != count-1:
        raise SemanticPredictionError("confidence region count differs from binary mask")
    flat_mask = values.reshape(-1, order="F").astype(bool)
    # reshape(order='F') can return a copy for a C-contiguous image.  Assign in
    # F-order and reshape back explicitly to avoid relying on view semantics.
    confidence_quantized = np.asarray(confidence_quantized)
    if confidence_quantized.dtype == np.dtype(np.uint8):
        scale = 1.0/255.0
    elif confidence_quantized.dtype == np.dtype("<u2"):
        scale = 1.0/65535.0
    else:
        raise SemanticPredictionError("unsupported confidence array dtype")
    linear = np.zeros(values.size, dtype=confidence_quantized.dtype)
    linear[flat_mask] = confidence_quantized
    confidence_image = linear.reshape(values.shape, order="F")
    output: dict[int, float] = {}
    for expected, record in enumerate(regions, 1):
        try:
            region_id = int(record["region_id"])
            area = int(record["area_pixels"])
            bbox = [int(value) for value in record["bbox_xywh"]]
            mean = float(record["mean_confidence"])
        except (KeyError, TypeError, ValueError) as exc:
            raise SemanticPredictionError("invalid confidence region record") from exc
        if region_id != expected:
            raise SemanticPredictionError("confidence region IDs are not deterministic")
        x, y, width, height, actual_area = (
            int(value) for value in stats[region_id]
        )
        if area != actual_area or bbox != [x, y, width, height]:
            raise SemanticPredictionError("confidence region geometry differs from binary mask")
        actual_mean = float(confidence_image[labels == region_id].mean()*scale)
        if abs(actual_mean-mean) > (SEMANTIC_PREDICTIONS_VALIDATE_CONFIDENCE_REGIONS_ABS_ACTUAL_MEAN_MEAN_THRESHOLD_2*scale+SEMANTIC_PREDICTIONS_VALIDATE_CONFIDENCE_REGIONS_ABS_ACTUAL_MEAN_MEAN_THRESHOLD):
            raise SemanticPredictionError("confidence region mean differs from pixel scores")
        output[region_id] = mean
    return output


def decode_compressed_coco_counts(value: str | bytes) -> np.ndarray:
    """Decode the standard COCO compressed-count byte stream.

    This is a direct, deterministic implementation of the public mask API
    integer codec.  It deliberately returns only run lengths so callers can
    inspect sparse masks without introducing a native pycocotools dependency.
    """

    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError as exc:
            raise SemanticPredictionError("COCO counts are not ASCII") from exc
    if not isinstance(value, str):
        raise SemanticPredictionError("COCO counts must be a string")
    result: list[int] = []
    position = 0
    while position < len(value):
        number = 0
        shift = 0
        more = True
        while more:
            if position >= len(value):
                raise SemanticPredictionError("truncated compressed COCO count")
            code = ord(value[position]) - 48
            position += 1
            if code < 0 or code > SEMANTIC_PREDICTIONS_DECODE_COMPRESSED_COCO_COUNTS_CODE_THRESHOLD:
                raise SemanticPredictionError("invalid compressed COCO count byte")
            number |= (code & 0x1F) << (5 * shift)
            more = bool(code & 0x20)
            if not more and (code & 0x10):
                number |= -1 << (5 * (shift + 1))
            shift += 1
        if len(result) > SEMANTIC_PREDICTIONS_DECODE_COMPRESSED_COCO_COUNTS_LEN_RESULT_THRESHOLD:
            number += result[-2]
        if number < 0:
            raise SemanticPredictionError("negative decoded COCO run length")
        result.append(int(number))
    return np.asarray(result, dtype=np.int64)


def decode_compressed_coco_rle(document: dict[str, Any]) -> np.ndarray:
    try:
        height, width = (int(item) for item in document["size"])
        counts = decode_compressed_coco_counts(document["counts"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SemanticPredictionError("invalid compressed COCO RLE") from exc
    if height <= 0 or width <= 0 or int(counts.sum()) != height * width:
        raise SemanticPredictionError("COCO RLE does not cover its declared image")
    flat = np.zeros(height * width, dtype=np.uint8)
    boundaries = np.cumsum(counts, dtype=np.int64)
    starts = np.concatenate((np.asarray([0], dtype=np.int64), boundaries[:-1]))
    for start, end in zip(starts[1::2], boundaries[1::2]):
        flat[int(start) : int(end)] = 1
    return flat.reshape((height, width), order="F").astype(np.bool_)


def compressed_coco_positive_pixels(document: dict[str, Any]) -> int:
    """Validate an RLE and count foreground without materializing its raster."""

    try:
        height, width = (int(item) for item in document["size"])
        counts = decode_compressed_coco_counts(document["counts"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SemanticPredictionError("invalid compressed COCO RLE") from exc
    if height <= 0 or width <= 0 or int(counts.sum()) != height*width:
        raise SemanticPredictionError("COCO RLE does not cover its declared image")
    return int(counts[1::2].sum())


def mask_packbits_sha256(mask: np.ndarray) -> str:
    """Return the producer's canonical F-order/little-bit packed-mask hash."""

    import hashlib

    flat = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    return hashlib.sha256(np.packbits(flat, bitorder="little").tobytes()).hexdigest()


def empty_mask_packbits_sha256(height: int, width: int) -> str:
    """Hash an all-zero packed mask without allocating the full image."""

    remaining = (int(height)*int(width)+7)//8
    digest = hashlib.sha256()
    block = bytes(1024*1024)
    while remaining:
        amount = min(remaining, len(block))
        digest.update(block[:amount])
        remaining -= amount
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    opener = gzip.open if path.suffix.casefold() == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SemanticPredictionError(
                    f"invalid JSONL at line {line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise SemanticPredictionError(
                    f"JSONL line {line_number} is not an object"
                )
            yield line_number, value


def load_semantic_prediction_inventory(
    path: Path,
    cameras: tuple[Camera, ...],
    *,
    category_mapping: dict[int, int] | None = None,
    verify_masks: bool = SEMANTIC_PREDICTIONS_DEFAULT_VERIFY_MASKS,
    verify_images: bool = SEMANTIC_PREDICTIONS_DEFAULT_VERIFY_IMAGES,
) -> SemanticPredictionInventory:
    path = path.resolve(strict=True)
    category_mapping = dict(category_mapping or {1: 0})
    camera_map = {item.camera_id.casefold(): item for item in cameras}
    metadata: dict[str, Any] | None = None
    observations: list[SemanticMaskObservation] = []
    seen_cameras: set[str] = set()
    seen_indices: set[int] = set()
    expected_spec: str | None = None
    for line_number, record in iter_jsonl(path):
        if _format_schema(record.get("schema_version")) not in SUPPORTED_SEMANTIC_SCHEMAS:
            raise SemanticPredictionError(
                f"unsupported semantic prediction schema at line {line_number}"
            )
        kind = record.get("record_type")
        if kind == "metadata":
            if metadata is not None or observations:
                raise SemanticPredictionError("metadata must be the first and only metadata record")
            metadata = record
            expected_spec = str(record.get("spec_sha256", ""))
            if not expected_spec:
                raise SemanticPredictionError("metadata has no inference spec hash")
            if int(record.get("source", {}).get("image_count", -SEMANTIC_PREDICTIONS_DEFAULT_IMAGE_COUNT)) != len(cameras):
                raise SemanticPredictionError("metadata image count differs from camera registry")
            try:
                inference_threshold = float(record["inference"]["threshold"])
                output_threshold = float(record["output"]["binary_mask_threshold"])
                checkpoint_hash = str(record["model"]["checkpoint_sha256"])
                execution = record["execution_code"]
            except (KeyError, TypeError, ValueError) as exc:
                raise SemanticPredictionError("metadata provenance contract is incomplete") from exc
            if inference_threshold != SEMANTIC_PREDICTIONS_LOAD_SEMANTIC_PREDICTION_INVENTORY_INFERENCE_THRESHOLD_THRESHOLD or output_threshold != inference_threshold:
                raise SemanticPredictionError("binary decision threshold contract differs from 0.5")
            execution_hashes = (
                [str(execution["sha256"])]
                if "sha256" in execution else
                [str(value["sha256"]) for value in execution.values()]
            )
            if len(checkpoint_hash) != SEMANTIC_PREDICTIONS_LOAD_SEMANTIC_PREDICTION_INVENTORY_LEN_CHECKPOINT_HASH_THRESHOLD or not execution_hashes or any(
                len(value) != SEMANTIC_PREDICTIONS_LOAD_SEMANTIC_PREDICTION_INVENTORY_LEN_VALUE_THRESHOLD for value in execution_hashes
            ):
                raise SemanticPredictionError("metadata provenance hash is invalid")
            continue
        if kind != "prediction" or metadata is None:
            raise SemanticPredictionError(
                f"prediction line {line_number} precedes metadata or has an unknown type"
            )
        if record.get("schema_version") != metadata.get("schema_version"):
            raise SemanticPredictionError(
                f"prediction schema differs from metadata at line {line_number}"
            )
        camera_id = str(record.get("image_id", ""))
        camera_key = camera_id.casefold()
        camera = camera_map.get(camera_key)
        if camera is None:
            raise SemanticPredictionError(f"prediction has no calibrated camera: {camera_id}")
        if camera_key in seen_cameras:
            raise SemanticPredictionError(f"duplicate prediction camera: {camera_id}")
        seen_cameras.add(camera_key)
        source_index = int(record.get("source_index", -SEMANTIC_PREDICTIONS_DEFAULT_SOURCE_INDEX))
        if source_index < 0 or source_index in seen_indices:
            raise SemanticPredictionError(f"invalid or duplicate source index: {source_index}")
        seen_indices.add(source_index)
        if str(record.get("spec_sha256", "")) != expected_spec:
            raise SemanticPredictionError(f"inference spec mismatch: {camera_id}")
        width = int(record.get("width", -SEMANTIC_PREDICTIONS_DEFAULT_WIDTH))
        height = int(record.get("height", -SEMANTIC_PREDICTIONS_DEFAULT_HEIGHT))
        if (width, height) != (camera.width, camera.height):
            raise SemanticPredictionError(f"camera dimensions differ: {camera_id}")
        category_id = int(record.get("category_id", -SEMANTIC_PREDICTIONS_DEFAULT_CATEGORY_ID))
        if category_id not in category_mapping:
            raise SemanticPredictionError(
                f"prediction category {category_id} has no explicit project mapping"
            )
        segmentation = record.get("segmentation")
        if not isinstance(segmentation, dict):
            raise SemanticPredictionError(f"prediction has no RLE: {camera_id}")
        if list(segmentation.get("size", [])) != [height, width] or not isinstance(
            segmentation.get("counts"), str
        ):
            raise SemanticPredictionError(f"prediction RLE dimensions differ: {camera_id}")
        positive_pixels = int(record.get("prediction_positive_pixels", -SEMANTIC_PREDICTIONS_DEFAULT_PREDICTION_POSITIVE_PIXELS))
        if positive_pixels < 0:
            raise SemanticPredictionError(f"invalid positive pixel count: {camera_id}")
        if compressed_coco_positive_pixels(segmentation) != positive_pixels:
            raise SemanticPredictionError(f"positive pixel count mismatch: {camera_id}")
        decision_threshold = float(record.get("threshold", -SEMANTIC_PREDICTIONS_DEFAULT_THRESHOLD))
        if decision_threshold != float(metadata["inference"]["threshold"]):
            raise SemanticPredictionError(f"prediction threshold mismatch: {camera_id}")
        expected_fraction = positive_pixels / float(width*height)
        if abs(float(record.get("prediction_positive_fraction", -SEMANTIC_PREDICTIONS_DEFAULT_PREDICTION_POSITIVE_FRACTION_2))-expected_fraction) > SEMANTIC_PREDICTIONS_LOAD_SEMANTIC_PREDICTION_INVENTORY_ABS_FLOAT_RECORD_GET_PREDICTION_POSITIVE_FRACTION_1_0_E:
            raise SemanticPredictionError(f"prediction positive fraction mismatch: {camera_id}")
        mask: np.ndarray | None = None
        if verify_masks:
            actual_mask_hash = (
                mask_packbits_sha256(
                    mask := decode_compressed_coco_rle(segmentation)
                )
                if positive_pixels else
                empty_mask_packbits_sha256(height, width)
            )
            if actual_mask_hash != str(record.get("binary_mask_packbits_sha256", "")):
                raise SemanticPredictionError(f"binary mask hash mismatch: {camera_id}")
        confidence: dict[str, Any] | None = None
        confidence_regions: tuple[dict[str, Any], ...] = ()
        confidence_kind = "unavailable_binary_semantic"
        if _format_schema(record.get("schema_version")) in CONFIDENCE_SEMANTIC_SCHEMAS:
            value = record.get("confidence")
            regions_value = record.get("regions")
            if not isinstance(value, dict) or not isinstance(regions_value, list):
                raise SemanticPredictionError(f"confidence payload is unavailable: {camera_id}")
            confidence = dict(value)
            confidence_regions = tuple(dict(item) for item in regions_value)
            confidence_quantized = decode_positive_confidence_quantized(
                confidence, expected_count=positive_pixels
            )
            if int(record.get("region_count", -SEMANTIC_PREDICTIONS_DEFAULT_REGION_COUNT)) != len(confidence_regions):
                raise SemanticPredictionError(f"confidence region count mismatch: {camera_id}")
            if verify_masks and mask is not None:
                validate_confidence_regions(mask, confidence_quantized, confidence_regions)
            elif verify_masks and confidence_regions:
                raise SemanticPredictionError(
                    f"empty mask has confidence regions: {camera_id}"
                )
            quantization_name = (
                "u8" if confidence_quantized.dtype == np.dtype(np.uint8) else "u16"
            )
            confidence_kind = (
                f"raw_positive_pixel_{quantization_name}_and_region_mean"
            )
        image_path = camera.image_path
        expected_size = int(record.get("source_byte_size", -SEMANTIC_PREDICTIONS_DEFAULT_SOURCE_BYTE_SIZE))
        expected_image_hash = str(record.get("source_sha256", ""))
        if image_path is None or not image_path.is_file():
            raise SemanticPredictionError(f"source image is unavailable: {camera_id}")
        if image_path.stat().st_size != expected_size:
            raise SemanticPredictionError(f"source image size mismatch: {camera_id}")
        if verify_images and sha256_file(image_path) != expected_image_hash:
            raise SemanticPredictionError(f"source image hash mismatch: {camera_id}")
        record_hash = canonical_json_sha256(record)
        observations.append(SemanticMaskObservation(
            observation_id="a3o_" + record_hash[:32],
            source_index=source_index,
            source_camera_id=camera_id,
            relative_image_path=str(record.get("relative_path", "")),
            image_width=width,
            image_height=height,
            source_sha256=expected_image_hash,
            source_byte_size=expected_size,
            mask_packbits_sha256=str(record.get("binary_mask_packbits_sha256", "")),
            positive_pixels=positive_pixels,
            positive_fraction=float(record.get("prediction_positive_fraction", SEMANTIC_PREDICTIONS_DEFAULT_PREDICTION_POSITIVE_FRACTION)),
            input_category_id=category_id,
            class_id=int(category_mapping[category_id]),
            decision_threshold=decision_threshold,
            segmentation={"size": [height, width], "counts": str(segmentation["counts"])},
            record_sha256=record_hash,
            confidence_kind=confidence_kind,
            confidence=confidence,
            confidence_regions=confidence_regions,
        ))
    if metadata is None:
        raise SemanticPredictionError("semantic JSONL has no metadata record")
    observations.sort(key=lambda item: item.source_index)
    if seen_cameras != set(camera_map):
        missing = sorted(set(camera_map) - seen_cameras)
        raise SemanticPredictionError(
            f"prediction/camera registry mismatch; {len(missing)} camera(s) missing"
        )
    if [item.source_index for item in observations] != list(range(len(observations))):
        raise SemanticPredictionError("source indices are not contiguous from zero")
    return SemanticPredictionInventory(
        path=path,
        file_sha256=sha256_file(path),
        metadata=metadata,
        observations=tuple(observations),
        input_category_to_class=category_mapping,
    )


def observation_document(observation: SemanticMaskObservation) -> dict[str, Any]:
    return {
        "schema_version": "annotation_reprojection_semantic_prediction_observation_v1",
        "observation_id": observation.observation_id,
        "observation_origin": "model_prediction",
        "is_ground_truth": False,
        "model_output_kind": (
            "binary_semantic_mask_with_positive_pixel_confidence"
            if observation.confidence is not None else "binary_semantic_mask"
        ),
        "prediction_confidence": None,
        "confidence_kind": observation.confidence_kind,
        "decision_threshold": observation.decision_threshold,
        "source_index": observation.source_index,
        "source_camera_id": observation.source_camera_id,
        "relative_image_path": observation.relative_image_path,
        "image_size": [observation.image_height, observation.image_width],
        "source_sha256": observation.source_sha256,
        "source_byte_size": observation.source_byte_size,
        "mask_packbits_sha256": observation.mask_packbits_sha256,
        "positive_pixels": observation.positive_pixels,
        "positive_fraction": observation.positive_fraction,
        "input_category_id": observation.input_category_id,
        "class_id": observation.class_id,
        "record_sha256": observation.record_sha256,
        "segmentation": dict(observation.segmentation),
        "confidence_reference": (
            {
                "schema_version": observation.confidence.get("schema_version"),
                "uint8_sha256": observation.confidence.get("uint8_sha256"),
                "uint16_le_sha256": observation.confidence.get("uint16_le_sha256"),
                "dtype": observation.confidence.get("dtype"),
                "count": int(observation.confidence.get("count", SEMANTIC_PREDICTIONS_DEFAULT_COUNT)),
                "scale": float(observation.confidence.get("scale", SEMANTIC_PREDICTIONS_DEFAULT_SCALE_2/SEMANTIC_PREDICTIONS_DEFAULT_SCALE_3)),
                "scope": observation.confidence.get("scope"),
                "calibration": "raw_model_score_not_empirically_calibrated_probability_of_correctness",
            }
            if observation.confidence is not None else None
        ),
        "confidence_regions": [dict(item) for item in observation.confidence_regions],
    }
