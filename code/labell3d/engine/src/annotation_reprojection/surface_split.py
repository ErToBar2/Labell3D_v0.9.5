"""Protect the train and validation partitions around complete damage footprints."""
from __future__ import annotations
import numpy as np

def protect_group_footprints(masks, candidates, source_polygons, groups, aliases, *, halo_px=64):
    """Exclude unknown/opposing footprints, including every semantic owner.

    A multi-owner candidate cannot be admitted because just its representative
    ID belongs to a split. Return guards for independent export auditing.
    """
    observations = []
    for candidate in candidates:
        ids = set(candidate.get("semantic_owner_region_ids", []))
        ids.add(candidate["region_id"])
        for component in candidate.get("components", []):
            rle = component.get("mask_rle") or component.get("annotation_mask_rle")
            if rle:
                x, y, w, h = rle["roi"]
                observations.append((ids, (x, y, x+w, y+h)))
    for source in source_polygons:
        vertices = np.asarray(source["vertices"])
        observations.append(({source["region_id"]}, (*vertices.min(0), *vertices.max(0))))
    guards = []
    for ids, box in observations:
        roles = set()
        for rid in ids:
            group = groups.get(aliases.get(rid, rid), {})
            roles.add(group.get("role") if not group.get("boundary_excluded", False) else None)
        x0, y0, x1, y1 = box
        for split, mask in masks.items():
            if roles == {split}:
                continue
            h, w = mask.shape
            left, top = max(0, int(np.floor(x0))-halo_px), max(0, int(np.floor(y0))-halo_px)
            right, bottom = min(w, int(np.ceil(x1))+halo_px), min(h, int(np.ceil(y1))+halo_px)
            if right > left and bottom > top:
                mask[top:bottom, left:right] = False
                guards.append(dict(split=split, region_ids=sorted(ids), box=[left, top, right, bottom]))
    return guards
