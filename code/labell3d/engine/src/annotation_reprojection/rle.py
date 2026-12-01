from __future__ import annotations

from typing import Any

import numpy as np

# Module parameters. Explicit configuration overrides take precedence.
RLE_DEFAULT_STARTS_WITH = 0



def encode_binary_mask(mask: np.ndarray) -> dict[str, Any]:
    values = np.asarray(mask, dtype=np.bool_)
    flat = values.reshape(-1)
    if not len(flat):
        counts = [0]
    else:
        # NumPy finds all run boundaries in compiled code.  The previous
        # Python loop visited every pixel once per visible component and was a
        # major cost for fragmented, large-ROI projections.
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        boundaries = np.concatenate(
            (np.asarray([0], dtype=np.int64), changes, np.asarray([len(flat)]))
        )
        lengths = np.diff(boundaries)
        if bool(flat[0]):
            lengths = np.concatenate((np.asarray([0], dtype=np.int64), lengths))
        counts = lengths.tolist()
    return {
        "schema_version": "approach3_binary_mask_rle_v1",
        "size": [int(values.shape[0]), int(values.shape[1])],
        "order": "row_major",
        "starts_with": 0,
        "counts": counts,
    }


def encode_binary_mask_roi(
    mask_roi: np.ndarray,
    *,
    image_shape: tuple[int, int],
    offset_xy: tuple[int, int],
) -> dict[str, Any]:
    encoded = encode_binary_mask(mask_roi)
    height, width = np.asarray(mask_roi).shape
    return {
        "schema_version": "approach3_binary_mask_roi_rle_v1",
        "size": [int(image_shape[0]), int(image_shape[1])],
        "roi": [int(offset_xy[0]), int(offset_xy[1]), int(width), int(height)],
        "order": "row_major",
        "starts_with": 0,
        "counts": encoded["counts"],
    }


def decode_binary_mask(document: dict[str, Any]) -> np.ndarray:
    mask_roi, image_shape, offset_xy = decode_binary_mask_roi(document)
    height, width = image_shape
    x, y = offset_xy
    if mask_roi.shape == (height, width) and (x, y) == (0, 0):
        return mask_roi
    output = np.zeros((height, width), dtype=np.bool_)
    roi_height, roi_width = mask_roi.shape
    output[y : y + roi_height, x : x + roi_width] = mask_roi
    return output


def decode_binary_mask_roi(
    document: dict[str, Any],
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Decode an RLE without expanding an ROI record to the full image.

    The returned tuple is ``(mask_roi, image_shape, offset_xy)``.  Full-frame
    records naturally return an offset of ``(0, 0)``.  Keeping the compact ROI
    is important for dataset construction, where one camera can contain dozens
    of tiny masks inside a 20-million-pixel photograph.
    """
    height, width = (int(value) for value in document["size"])
    counts = [int(value) for value in document["counts"]]
    roi = document.get("roi")
    if roi is not None:
        x, y, roi_width, roi_height = (int(value) for value in roi)
        if x < 0 or y < 0 or roi_width < 0 or roi_height < 0 or x+roi_width > width or y+roi_height > height:
            raise ValueError("invalid mask RLE ROI")
        expected = roi_width * roi_height
    else:
        expected = height * width
    if any(value < 0 for value in counts) or sum(counts) != expected:
        raise ValueError("invalid mask RLE counts")
    flat = np.zeros(expected, dtype=np.bool_)
    offset = 0
    value = int(document.get("starts_with", RLE_DEFAULT_STARTS_WITH))
    for count in counts:
        if value:
            flat[offset : offset + count] = True
        offset += count
        value = 1 - value
    if roi is None:
        return flat.reshape(height, width), (height, width), (0, 0)
    return flat.reshape(roi_height, roi_width), (height, width), (x, y)
