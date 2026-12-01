from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class PolygonLabel:
    region_id: str
    class_id: int
    source_file: Path
    source_relative_path: str
    source_line_number: int
    source_line_sha256: str
    source_camera_id: str
    normalized_vertices: tuple[tuple[float, float], ...]
    pixel_vertices: tuple[tuple[float, float], ...]
    image_width: int
    image_height: int
    effective_coordinate_fingerprint: str


@dataclass(frozen=True)
class SemanticMaskObservation:
    """One immutable binary semantic model output in its authored camera.

    Semantic predictions intentionally do not implement ``PolygonLabel``.  They
    have no model-provided instance identity.  Their COCO RLE remains the
    authoritative image-space evidence.  Newer inputs may additionally retain
    quantized positive-pixel scores and deterministic connected-region means;
    those raw scores are not treated as calibrated correctness probabilities.
    """

    observation_id: str
    source_index: int
    source_camera_id: str
    relative_image_path: str
    image_width: int
    image_height: int
    source_sha256: str
    source_byte_size: int
    mask_packbits_sha256: str
    positive_pixels: int
    positive_fraction: float
    input_category_id: int
    class_id: int
    decision_threshold: float
    segmentation: dict[str, Any]
    record_sha256: str
    confidence_kind: str = "unavailable_binary_semantic"
    confidence: dict[str, Any] | None = None
    confidence_regions: tuple[dict[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Camera:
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


@dataclass(frozen=True)
class AlignmentResult:
    camera: Camera
    correction_matrix: np.ndarray
    status: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


class CameraAlignmentProvider(Protocol):
    provider_id: str

    def align(self, camera: Camera) -> AlignmentResult: ...


@dataclass(frozen=True)
class SurfacePaintFragment:
    region_id: str
    class_id: int
    face_id: int
    vertex_ids: tuple[int, int, int]
    barycentric_vertices: tuple[tuple[float, float, float], ...]
    roundtrip_max_error_px: float
    source_line_sha256: str
    edge_keys: tuple[str | None, ...]


@dataclass(frozen=True)
class CandidateDecision:
    status: str
    reason_codes: tuple[str, ...]
    geometry_metrics: dict[str, float]
    appearance_metrics: dict[str, float]
    score: float
