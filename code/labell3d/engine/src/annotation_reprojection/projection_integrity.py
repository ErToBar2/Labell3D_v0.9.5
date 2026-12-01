from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .camera import (
    PROJECTION_DOMAIN_POLICY,
    PROJECTION_DOMAIN_SCHEMA,
    projection_domain,
    world_to_camera,
)
from .mesh_cache import MeshCache
from .models import Camera

# Module parameters. Explicit configuration overrides take precedence.
PROJECTION_INTEGRITY_VALIDATE_SOURCE_EVIDENCE_PAYLOAD_CAMERA_POINT_2_THRESHOLD = 1e-09
PROJECTION_INTEGRITY_VALIDATE_SOURCE_EVIDENCE_PAYLOAD_ERROR_THRESHOLD = 1e-06
PROJECTION_INTEGRITY_VALIDATE_SOURCE_EVIDENCE_PAYLOAD_RADIUS_THRESHOLD = 1e-09
PROJECTION_INTEGRITY_DEFAULT_ATOL = 1e-10
PROJECTION_INTEGRITY_DEFAULT_ATOL_2 = 2e-05



class ProjectionIntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProjectionIntegrityAudit:
    camera_id: str
    label_count: int
    accepted_sample_count: int
    maximum_sample_radius: float
    maximum_roundtrip_error_px: float


def validate_source_evidence_payload(
    payload: dict[str, Any],
    *,
    camera: Camera,
    mesh: MeshCache,
    maximum_roundtrip_error_px: float,
) -> ProjectionIntegrityAudit:
    """Validate that a source checkpoint uses only the physical Brown branch."""

    if payload.get("schema_version") != "approach3_implicit_surface_evidence_v3":
        raise ProjectionIntegrityError(
            "source checkpoint predates distortion-safe V3 evidence; use a new run "
            "name or the repair-distortion command"
        )
    if payload.get("camera_id") != camera.camera_id:
        raise ProjectionIntegrityError(
            f"source checkpoint camera mismatch: {payload.get('camera_id')} != {camera.camera_id}"
        )
    expected_domain = projection_domain(camera)
    sample_count = 0
    maximum_radius = 0.0
    maximum_error = 0.0
    for record in payload.get("labels", []):
        region_id = str(record.get("label", {}).get("region_id", "unknown"))
        if record.get("schema_version") != "approach3_implicit_label_evidence_v3":
            raise ProjectionIntegrityError(
                f"{region_id} predates distortion-safe V3 label evidence"
            )
        domain = record.get("source_projection_domain", {})
        if (
            domain.get("schema_version") != PROJECTION_DOMAIN_SCHEMA
            or domain.get("policy") != PROJECTION_DOMAIN_POLICY
        ):
            raise ProjectionIntegrityError(
                f"{region_id} has no verified physical injective projection domain"
            )
        for key, expected in (
            ("maximum_normalized_radius", expected_domain.maximum_normalized_radius),
            ("sensor_boundary_radius", expected_domain.sensor_boundary_radius),
        ):
            try:
                actual = float(domain[key])
            except (KeyError, TypeError, ValueError) as exc:
                raise ProjectionIntegrityError(
                    f"{region_id} has an invalid projection-domain value: {key}"
                ) from exc
            if not np.isclose(actual, expected, rtol=0.0, atol=PROJECTION_INTEGRITY_DEFAULT_ATOL):
                raise ProjectionIntegrityError(
                    f"{region_id} projection domain differs from the current camera: {key}"
                )
        stored_injective = domain.get("injective_radius")
        expected_injective = expected_domain.injective_radius
        if (stored_injective is None) != (expected_injective is None) or (
            stored_injective is not None
            and not np.isclose(
                float(stored_injective), float(expected_injective), rtol=0.0, atol=PROJECTION_INTEGRITY_DEFAULT_ATOL
            )
        ):
            raise ProjectionIntegrityError(
                f"{region_id} injective radius differs from the current camera"
            )
        error_value = record.get("source_roundtrip_max_error_px")
        accepted_faces = set(map(int, record.get("accepted_face_ids", [])))
        if accepted_faces:
            if error_value is None or not np.isfinite(float(error_value)):
                raise ProjectionIntegrityError(
                    f"{region_id} has accepted faces without a finite round-trip error"
                )
            error = float(error_value)
            maximum_error = max(maximum_error, error)
            if error > float(maximum_roundtrip_error_px) + PROJECTION_INTEGRITY_VALIDATE_SOURCE_EVIDENCE_PAYLOAD_ERROR_THRESHOLD:
                raise ProjectionIntegrityError(
                    f"{region_id} source round-trip error {error:.6f}px exceeds "
                    f"{maximum_roundtrip_error_px:.6f}px"
                )
        if int(record.get("accepted_face_count", len(accepted_faces))) != len(accepted_faces):
            raise ProjectionIntegrityError(f"{region_id} accepted-face count is inconsistent")
        samples = record.get("surface_appearance_samples", [])
        if accepted_faces and not samples:
            raise ProjectionIntegrityError(
                f"{region_id} has accepted faces without physical-domain samples"
            )
        for sample in samples:
            face_id = int(sample["face_id"])
            if face_id not in accepted_faces or not 0 <= face_id < len(mesh.faces):
                raise ProjectionIntegrityError(
                    f"{region_id} sample references a non-accepted mesh face"
                )
            barycentric = np.asarray(sample["barycentric"], dtype=np.float64)
            if barycentric.shape != (3,) or not np.isclose(
                float(barycentric.sum()), 1.0, rtol=0.0, atol=PROJECTION_INTEGRITY_DEFAULT_ATOL_2
            ):
                raise ProjectionIntegrityError(f"{region_id} has invalid sample barycentrics")
            triangle = (
                np.asarray(mesh.positions[np.asarray(mesh.faces[face_id])], dtype=np.float64)
                + mesh.origin_world
            )
            point = barycentric @ triangle
            camera_point = world_to_camera(point[None, :], camera)[0]
            if camera_point[2] <= PROJECTION_INTEGRITY_VALIDATE_SOURCE_EVIDENCE_PAYLOAD_CAMERA_POINT_2_THRESHOLD:
                raise ProjectionIntegrityError(f"{region_id} sample lies behind its source camera")
            radius = float(np.linalg.norm(camera_point[:2] / camera_point[2]))
            maximum_radius = max(maximum_radius, radius)
            if radius > expected_domain.maximum_normalized_radius + PROJECTION_INTEGRITY_VALIDATE_SOURCE_EVIDENCE_PAYLOAD_RADIUS_THRESHOLD:
                raise ProjectionIntegrityError(
                    f"{region_id} sample radius {radius:.9f} leaves the physical injective "
                    f"domain {expected_domain.maximum_normalized_radius:.9f}"
                )
            sample_count += 1
    return ProjectionIntegrityAudit(
        camera_id=camera.camera_id,
        label_count=len(payload.get("labels", [])),
        accepted_sample_count=sample_count,
        maximum_sample_radius=maximum_radius,
        maximum_roundtrip_error_px=maximum_error,
    )
