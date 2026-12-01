from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .metrics import connected_component_masks
from .rle import encode_binary_mask

# Module parameters. Explicit configuration overrides take precedence.
CANDIDATES_DEFAULT_MINIMUM_COVERAGE_PIXELS = 4
CANDIDATES_DEFAULT_MINIMUM_EXTENT_PX = 2.0



@dataclass(frozen=True)
class CapturedRegion:
    region_id: str
    components_rle: tuple[dict[str, Any], ...]
    coverage_pixels: int
    extent_px: float


def capture_regions(
    region_id_raster: np.ndarray,
    numeric_region_ids: dict[str, int],
    *,
    minimum_coverage_pixels: int = CANDIDATES_DEFAULT_MINIMUM_COVERAGE_PIXELS,
    minimum_extent_px: float = CANDIDATES_DEFAULT_MINIMUM_EXTENT_PX,
) -> tuple[CapturedRegion, ...]:
    raster = np.asarray(region_id_raster, dtype=np.uint32)
    output: list[CapturedRegion] = []
    for region_name, numeric_id in sorted(numeric_region_ids.items()):
        mask = raster == numeric_id
        count = int(mask.sum())
        if count < minimum_coverage_pixels:
            continue
        ys, xs = np.nonzero(mask)
        extent = float(max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
        if extent < minimum_extent_px:
            continue
        components = connected_component_masks(mask)
        output.append(
            CapturedRegion(
                region_id=region_name,
                components_rle=tuple(encode_binary_mask(component) for component in components),
                coverage_pixels=count,
                extent_px=extent,
            )
        )
    return tuple(output)

