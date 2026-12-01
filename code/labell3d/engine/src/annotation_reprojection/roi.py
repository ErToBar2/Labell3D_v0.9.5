from __future__ import annotations

from dataclasses import replace

import numpy as np

from .models import Camera, PolygonLabel

# Module parameters. Explicit configuration overrides take precedence.
ROI_DEFAULT_PADDING_PX = 16



def polygon_roi(
    label: PolygonLabel, *, padding_px: int = ROI_DEFAULT_PADDING_PX
) -> tuple[int, int, int, int]:
    vertices = np.asarray(label.pixel_vertices, dtype=np.float64)
    x0 = max(0, int(np.floor(vertices[:, 0].min())) - padding_px)
    y0 = max(0, int(np.floor(vertices[:, 1].min())) - padding_px)
    x1 = min(label.image_width, int(np.ceil(vertices[:, 0].max())) + padding_px + 1)
    y1 = min(label.image_height, int(np.ceil(vertices[:, 1].max())) + padding_px + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("label polygon has an empty image ROI")
    return x0, y0, x1, y1


def union_roi(
    labels: list[PolygonLabel], *, padding_px: int = ROI_DEFAULT_PADDING_PX
) -> tuple[int, int, int, int]:
    if not labels:
        raise ValueError("cannot create an ROI for no labels")
    rois = [polygon_roi(label, padding_px=padding_px) for label in labels]
    return (
        min(item[0] for item in rois),
        min(item[1] for item in rois),
        max(item[2] for item in rois),
        max(item[3] for item in rois),
    )


def camera_for_roi(camera: Camera, roi_xyxy: tuple[int, int, int, int]) -> Camera:
    x0, y0, x1, y1 = roi_xyxy
    if x0 < 0 or y0 < 0 or x1 > camera.width or y1 > camera.height or x1 <= x0 or y1 <= y0:
        raise ValueError("camera ROI is outside the image")
    return replace(
        camera,
        width=x1 - x0,
        height=y1 - y0,
        cx=camera.cx - x0,
        cy=camera.cy - y0,
    )


def local_polygon(label: PolygonLabel, roi_xyxy: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, _, _ = roi_xyxy
    return np.asarray(label.pixel_vertices, dtype=np.float64) - np.asarray((x0, y0))

