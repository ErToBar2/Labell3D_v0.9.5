from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image

# Sampling and execution defaults.
LEARNED_VERIFIER_PARAM_CROP_INTEGER_LIMIT = 8
LEARNED_VERIFIER_PARAM_CROP_PATH_INTEGER_LIMIT = 8


# Sampling and execution defaults.
LEARNED_VERIFIER_PARAM_CROP_PADDING = 0.2
LEARNED_VERIFIER_PARAM_CROP_PATH_PADDING = 0.2


# Module parameters. Explicit configuration overrides take precedence.
LEARNED_VERIFIER_DEFAULT_MINIMUM_MATCHES = 12
LEARNED_VERIFIER_DEFAULT_MAXIMUM_DIMENSION = 768
LEARNED_VERIFIER_DEFAULT_OFFSET_XY = 0
LEARNED_VERIFIER_DEFAULT_TARGET_MASK_OFFSET_XY = 0



class DiskLightGlueBorderlineVerifier:
    """Optional DISK/LightGlue verifier used only for borderline candidates.

    Any missing dependency, model-weight, image, or inference error returns None.
    Policy evaluation therefore fails closed rather than promoting the view.
    """

    verifier_id = "disk_lightglue_borderline_v1"

    def __init__(self, *, minimum_matches: int = LEARNED_VERIFIER_DEFAULT_MINIMUM_MATCHES, maximum_dimension: int = LEARNED_VERIFIER_DEFAULT_MAXIMUM_DIMENSION):
        self.minimum_matches = minimum_matches
        self.maximum_dimension = maximum_dimension
        self._models: tuple[Any, Any, Any] | None = None
        self._load_attempted = False
        self._source_crop_cache: dict[tuple[str, tuple[tuple[float, float], ...]], np.ndarray] = {}

    def _load(self) -> tuple[Any, Any, Any] | None:
        if self._models is not None:
            return self._models
        if self._load_attempted:
            return None
        self._load_attempted = True
        try:
            import torch
            import kornia as K
            import kornia.feature as KF

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            disk = KF.DISK.from_pretrained("depth").to(device).eval()
            matcher = KF.LightGlueMatcher("disk").to(device).eval()
            self._models = (torch, K, (disk, matcher, device))
            return self._models
        except Exception:
            return None

    def _crop(
        self, image: np.ndarray, mask: np.ndarray, offset_xy: tuple[int, int] = (LEARNED_VERIFIER_DEFAULT_OFFSET_XY, LEARNED_VERIFIER_DEFAULT_OFFSET_XY)
    ) -> np.ndarray | None:
        ys, xs = np.nonzero(mask)
        if not len(xs):
            return None
        padding = max(LEARNED_VERIFIER_PARAM_CROP_INTEGER_LIMIT, int(LEARNED_VERIFIER_PARAM_CROP_PADDING * max(xs.max()-xs.min()+1, ys.max()-ys.min()+1)))
        offset_x, offset_y = offset_xy
        x0 = max(0, int(xs.min())+offset_x-padding)
        x1 = min(image.shape[1], int(xs.max())+offset_x+padding+1)
        y0 = max(0, int(ys.min())+offset_y-padding)
        y1 = min(image.shape[0], int(ys.max())+offset_y+padding+1)
        crop = np.asarray(image[y0:y1, x0:x1, :3], dtype=np.uint8)
        scale = min(1.0, self.maximum_dimension / max(crop.shape[:2]))
        if scale < 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return crop

    def _crop_path(
        self, path: object, mask: np.ndarray, offset_xy: tuple[int, int] = (LEARNED_VERIFIER_DEFAULT_OFFSET_XY, LEARNED_VERIFIER_DEFAULT_OFFSET_XY)
    ) -> np.ndarray | None:
        ys, xs = np.nonzero(mask)
        if not len(xs):
            return None
        padding = max(LEARNED_VERIFIER_PARAM_CROP_PATH_INTEGER_LIMIT, int(LEARNED_VERIFIER_PARAM_CROP_PATH_PADDING * max(xs.max()-xs.min()+1, ys.max()-ys.min()+1)))
        offset_x, offset_y = offset_xy
        with Image.open(path) as image:  # type: ignore[arg-type]
            x0 = max(0, int(xs.min())+offset_x-padding)
            x1 = min(image.width, int(xs.max())+offset_x+padding+1)
            y0 = max(0, int(ys.min())+offset_y-padding)
            y1 = min(image.height, int(ys.max())+offset_y+padding+1)
            crop = np.asarray(image.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.uint8)
        scale = min(1.0, self.maximum_dimension / max(crop.shape[:2]))
        if scale < 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return crop

    def verify(self, context: dict[str, Any]) -> bool | None:
        models = self._load()
        if models is None:
            return None
        source = context.get("source_image")
        target = context.get("target_image")
        source_mask = context.get("source_mask")
        target_mask = context.get("target_mask")
        try:
            if source_mask is None and source is not None and context.get("source_polygon"):
                source_mask = np.zeros(np.asarray(source).shape[:2], dtype=np.uint8)
                polygon = np.rint(np.asarray(context["source_polygon"])).astype(np.int32)
                cv2.fillPoly(source_mask, [polygon], 1)
                source_mask = source_mask.astype(bool)
        except Exception:
            return None
        if source_mask is None and context.get("source_polygon") and context.get("source_image_path"):
            polygon = np.asarray(context["source_polygon"], dtype=np.float64)
            minimum = np.floor(polygon.min(axis=0)).astype(int)
            maximum = np.ceil(polygon.max(axis=0)).astype(int)
            width = max(1, int(maximum[0] - minimum[0] + 1))
            height = max(1, int(maximum[1] - minimum[1] + 1))
            source_mask = np.zeros((height, width), dtype=np.uint8)
            local = np.rint(polygon - minimum).astype(np.int32)
            cv2.fillPoly(source_mask, [local], 1)
            source_offset = (int(minimum[0]), int(minimum[1]))
        else:
            source_offset = (0, 0)
        if source_mask is None or target_mask is None:
            return None
        if source is None and context.get("source_image_path"):
            key = (
                str(context["source_image_path"]),
                tuple(tuple(float(value) for value in vertex) for vertex in context.get("source_polygon", [])),
            )
            source_crop = self._source_crop_cache.get(key)
            if source_crop is None:
                source_crop = self._crop_path(
                    context["source_image_path"], np.asarray(source_mask, dtype=bool), source_offset
                )
                if source_crop is not None:
                    self._source_crop_cache[key] = source_crop
        elif source is not None:
            source_crop = self._crop(np.asarray(source), np.asarray(source_mask, dtype=bool))
        else:
            source_crop = None
        if target is None and context.get("target_image_path"):
            target_crop = self._crop_path(
                context["target_image_path"],
                np.asarray(target_mask, dtype=bool),
                tuple(context.get("target_mask_offset_xy", (LEARNED_VERIFIER_DEFAULT_TARGET_MASK_OFFSET_XY, LEARNED_VERIFIER_DEFAULT_TARGET_MASK_OFFSET_XY))),
            )
        elif target is not None:
            target_crop = self._crop(
                np.asarray(target), np.asarray(target_mask, dtype=bool),
                tuple(context.get("target_mask_offset_xy", (LEARNED_VERIFIER_DEFAULT_TARGET_MASK_OFFSET_XY, LEARNED_VERIFIER_DEFAULT_TARGET_MASK_OFFSET_XY))),
            )
        else:
            target_crop = None
        if source_crop is None or target_crop is None:
            return None
        torch, K, packed = models
        disk, matcher, device = packed
        try:
            first = K.image_to_tensor(source_crop, keepdim=False).float().to(device) / 255.0
            second = K.image_to_tensor(target_crop, keepdim=False).float().to(device) / 255.0
            with torch.inference_mode():
                first_features = disk(first, 1024, pad_if_not_divisible=True)[0]
                second_features = disk(second, 1024, pad_if_not_divisible=True)[0]
                _, matches = matcher(
                    first_features.descriptors,
                    second_features.descriptors,
                    first_features.lafs,
                    second_features.lafs,
                )
            return int(matches.shape[0]) >= self.minimum_matches
        except Exception:
            return None
