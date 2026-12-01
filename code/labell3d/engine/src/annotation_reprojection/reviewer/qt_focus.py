from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class DamageFocus:
    logical_region_id: str
    source_region_id: str
    evidence_status: Literal["accepted", "diagnostic"]
    point_local: np.ndarray
    face_id: int


@dataclass(frozen=True)
class SurfaceFocus:
    point_local: np.ndarray
    face_id: int
    normal_local: np.ndarray
    anchor_camera_id: str | None = None
    anchor_normalized_pixel: tuple[float, float] | None = None


ReviewFocus = DamageFocus | SurfaceFocus


def face_normal(positions: np.ndarray, faces: np.ndarray, face_id: int) -> np.ndarray:
    triangle = np.asarray(positions[np.asarray(faces[int(face_id)])], dtype=np.float64)
    normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    length = float(np.linalg.norm(normal))
    return normal / length if length > 1e-12 else np.asarray([0.0, 0.0, 1.0])
