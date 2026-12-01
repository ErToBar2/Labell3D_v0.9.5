"""Keep geometric localization separate from source appearance acceptance."""
from __future__ import annotations

import numpy as np


def source_geometry_summary(components, mesh):
    """Bounds for geometrically supported manual-source components.

    Weak image gradients alone do not mean that the mesh has no location.
    Small, boundary-only and deeper background components remain ineligible.
    This metadata does not promote a component to quality-approved projection.
    """
    faces = set()
    appearance_only = 0
    for c in components:
        reasons = set(c.get("reason_codes", []))
        if c.get("status") == "accepted" or reasons == {"weak_source_appearance_support"}:
            faces.update(map(int, c.get("primitive_ids", [])))
            appearance_only += int(reasons == {"weak_source_appearance_support"})
    ids = np.asarray(sorted(faces), np.int64)
    if len(ids):
        if ids.min() < 0 or ids.max() >= len(mesh.faces):
            raise ValueError("Geometric source face IDs do not match mesh")
        xyz = np.asarray(mesh.positions[np.asarray(mesh.faces[ids])], np.float64).reshape(-1, 3)
        xyz += mesh.origin_world
        bounds = [xyz.min(0).tolist(), xyz.max(0).tolist()]
    else:
        bounds = None
    return dict(
        schema_version="source_geometry_association_v1",
        status="located" if len(ids) else "unresolved",
        world_bounds=bounds,
        geometric_face_ids=ids.tolist(),
        geometric_face_count=len(ids),
        appearance_only_components=appearance_only,
        quality_acceptance_unchanged=True,
        interpretation="Geometric localization only; not a quality verdict or precise union surface area.",
    )
