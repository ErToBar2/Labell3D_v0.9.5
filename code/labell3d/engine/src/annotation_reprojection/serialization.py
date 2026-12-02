from __future__ import annotations

from typing import Any

from .models import PolygonLabel, SurfacePaintFragment


def label_to_dict(label: PolygonLabel) -> dict[str, Any]:
    return {
        "region_id": label.region_id,
        "class_id": label.class_id,
        "source_relative_path": label.source_relative_path,
        "source_line_number": label.source_line_number,
        "source_line_sha256": label.source_line_sha256,
        "source_camera_id": label.source_camera_id,
        "normalized_vertices": [list(vertex) for vertex in label.normalized_vertices],
        "pixel_vertices": [list(vertex) for vertex in label.pixel_vertices],
        "image_width": label.image_width,
        "image_height": label.image_height,
        "effective_coordinate_fingerprint": label.effective_coordinate_fingerprint,
        "label_enlargement_factor": 1.0,
    }


def fragment_to_dict(fragment: SurfacePaintFragment) -> dict[str, Any]:
    return {
        "region_id": fragment.region_id,
        "class_id": fragment.class_id,
        "face_id": fragment.face_id,
        "vertex_ids": list(fragment.vertex_ids),
        "barycentric_vertices": [list(vertex) for vertex in fragment.barycentric_vertices],
        "roundtrip_max_error_px": fragment.roundtrip_max_error_px,
        "source_line_sha256": fragment.source_line_sha256,
        "edge_keys": list(fragment.edge_keys),
    }


def fragment_from_dict(value: dict[str, Any]) -> SurfacePaintFragment:
    return SurfacePaintFragment(
        region_id=value["region_id"],
        class_id=int(value["class_id"]),
        face_id=int(value["face_id"]),
        vertex_ids=tuple(int(item) for item in value["vertex_ids"]),  # type: ignore[arg-type]
        barycentric_vertices=tuple(
            tuple(float(item) for item in vertex) for vertex in value["barycentric_vertices"]
        ),
        roundtrip_max_error_px=float(value["roundtrip_max_error_px"]),
        source_line_sha256=value["source_line_sha256"],
        edge_keys=tuple(value["edge_keys"]),
    )


def _camera_to_dict(camera: object) -> dict[str, Any]:
    return {
        "camera_id": camera.camera_id,
        "image_name": camera.image_path.name if camera.image_path else None,
        "width": camera.width,
        "height": camera.height,
        "center_world": camera.center_world.tolist(),
        "world_to_camera_rotation": camera.world_to_camera_rotation.tolist(),
        "intrinsics": {
            "fx": camera.fx,
            "fy": camera.fy,
            "cx": camera.cx,
            "cy": camera.cy,
            "skew": camera.skew,
        },
        "distortion": {
            "k1": camera.k1,
            "k2": camera.k2,
            "k3": camera.k3,
            "k4": camera.k4,
            "t1": camera.t1,
            "t2": camera.t2,
        },
    }
