from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Callable

import cv2
import numpy as np

from annotation_reprojection.camera import project_world_injective, project_world_physical
from annotation_reprojection.correspondence import ImageFeatureCache, spatial_correspondence
from annotation_reprojection.gpu_renderer import ModernGLGBufferRenderer
from annotation_reprojection.implicit_renderer import (
    ImplicitPaintBatch, ModernGLImplicitPaintRenderer,
)
from annotation_reprojection.mesh_cache import MeshCache
from annotation_reprojection.meshlets import MeshletCache
from annotation_reprojection.models import Camera
from annotation_reprojection.metrics import (
    appearance_metrics_cached, connected_component_masks, geometry_metrics,
    prepare_appearance_cache,
)
from annotation_reprojection.policy import camera_is_eligible, evaluate_candidate
from annotation_reprojection.learnability import (
    evaluate_target_learnability, source_polygon_feature_metrics,
    target_mask_feature_metrics_rgb,
)
from annotation_reprojection.rle import encode_binary_mask_roi
from annotation_reprojection.roi import camera_for_roi
from annotation_reprojection.source_evidence import source_appearance_support
from annotation_reprojection.source_evidence_fast import split_source_evidence_fast
from annotation_reprojection.vectorization import vectorize_mask

from .data import MeshData, PaintRegion, ViewerCamera, ViewerDataset


class ReviewProjectionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ProjectionProgress:
    stage: str
    current: int
    total: int
    item: str


def _camera(value: ViewerCamera) -> Camera:
    return Camera(
        camera_id=value.camera_id, image_path=value.image_path,
        width=value.width, height=value.height,
        center_world=np.asarray(value.center_world, dtype=np.float64),
        world_to_camera_rotation=np.asarray(value.world_to_camera_rotation, dtype=np.float64),
        fx=value.fx, fy=value.fy, cx=value.cx, cy=value.cy, skew=value.skew,
        k1=value.k1, k2=value.k2, k3=value.k3, k4=value.k4,
        t1=value.t1, t2=value.t2,
    )


def _polygon_roi(polygon_px: np.ndarray, width: int, height: int, pad: int = 8) -> tuple[int, int, int, int]:
    low = np.floor(polygon_px.min(axis=0)).astype(int)-pad
    high = np.ceil(polygon_px.max(axis=0)).astype(int)+pad+1
    x0, y0 = np.maximum(low, 0)
    x1, y1 = np.minimum(high, (width, height))
    if x1-x0 < 2 or y1-y0 < 2:
        raise ReviewProjectionError("source polygon has no usable image ROI")
    return int(x0), int(y0), int(x1), int(y1)


def _source_projection(
    dataset: ViewerDataset, region: PaintRegion,
    progress: Callable[[ProjectionProgress], None], policy: dict[str, Any],
) -> dict[str, Any]:
    source_view = dataset.corrected_camera(region.source_camera_id)
    if source_view.image_path is None:
        raise ReviewProjectionError("source image is missing")
    source = _camera(source_view)
    polygon_px = np.asarray(region.normalized_polygon, dtype=np.float64)*(
        source.width, source.height
    )
    roi = _polygon_roi(polygon_px, source.width, source.height)
    x0, y0, x1, y1 = roi
    tiled = camera_for_roi(source, roi)
    progress(ProjectionProgress("source_projection", 0, 1, region.region_id))
    renderer = ModernGLGBufferRenderer(
        dataset.mesh.positions, dataset.mesh.faces, dataset.mesh.origin_world
    )
    try:
        gbuffer = renderer.render(tiled)
    finally:
        renderer.release()
    local_polygon = np.rint(polygon_px-(x0, y0)).astype(np.int32)
    label_mask = np.zeros((y1-y0, x1-x0), dtype=np.uint8)
    cv2.fillPoly(label_mask, [local_polygon], 1)
    image = cv2.imread(str(source_view.image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ReviewProjectionError("source image cannot be decoded")
    crop = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    appearance = source_appearance_support(crop)
    appearance_cache = prepare_appearance_cache(crop)
    components = split_source_evidence_fast(
        label_mask=label_mask.astype(bool), primitive_id=gbuffer.primitive_id,
        linear_depth=gbuffer.linear_depth, world_normal=gbuffer.world_normal,
        appearance_support=appearance,
    )
    candidates = [item for item in components if item.status == "accepted"]
    distance = cv2.distanceTransform(label_mask, cv2.DIST_L2, 5)
    # Join source components only through a real shared mesh edge. This keeps
    # disconnected background layers separate while allowing legitimate paint
    # to continue around sharp rectangular-beam corners.
    parent = list(range(len(candidates)))
    def root(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]; value = parent[value]
        return value
    edge_owner: dict[tuple[int, int], int] = {}
    for index, item in enumerate(candidates):
        faces = np.asarray(item.primitive_ids, dtype=np.int64)
        for triangle in np.asarray(dataset.mesh.faces[faces], dtype=np.int64):
            for first, second in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
                edge = tuple(sorted((int(first), int(second))))
                other = edge_owner.setdefault(edge, index)
                first_root, second_root = root(index), root(other)
                if first_root != second_root:
                    parent[second_root] = first_root
    groups: dict[int, list[Any]] = {}
    for index, item in enumerate(candidates):
        groups.setdefault(root(index), []).append(item)
    grouped = []
    for items in groups.values():
        mask = np.logical_or.reduce([item.mask for item in items])
        grouped.append({
            "items": items, "mask": mask,
            "component_ids": [item.component_id for item in items],
            "faces": sorted({face for item in items for face in item.primitive_ids}),
            "pixel_count": int(np.count_nonzero(mask)),
            "median_depth_m": float(np.median(gbuffer.linear_depth[mask])),
        })
    scored = sorted(
        ((float(np.sum(np.square(distance[item["mask"]]))), item) for item in grouped),
        key=lambda value: (-value[0], value[1]["component_ids"]),
    )
    total = sum(value for value, _ in scored)
    selected: list[dict[str, Any]] = []
    if scored:
        share = scored[0][0]/max(total, 1e-12)
        ratio = scored[0][0]/max(scored[1][0], 1e-12) if len(scored) > 1 else math.inf
        if share >= 0.70 or ratio >= 3.0:
            selected = [scored[0][1]]
    accepted_faces = sorted({face for item in selected for face in item["faces"]})
    accepted_mask = (
        np.logical_or.reduce([item["mask"] for item in selected])
        if selected else np.zeros_like(label_mask, dtype=bool)
    )
    diagnostic_faces = sorted({face for item in components for face in item.primitive_ids})
    if accepted_faces:
        points = np.asarray(
            dataset.mesh.positions[dataset.mesh.faces[np.asarray(accepted_faces)]],
            dtype=np.float64,
        ).reshape(-1, 3)
        center = points.mean(axis=0)
        bounds = np.vstack((points.min(axis=0), points.max(axis=0)))
        status, reasons = "accepted", ()
    else:
        center = np.zeros(3); bounds = np.zeros((2, 3))
        status, reasons = "ambiguous_source_surface", ("ambiguous_source_surface",)
    cluster_docs = []
    for cluster_id, (score, item) in enumerate(scored):
        cluster_docs.append({
            "cluster_id": cluster_id,
            "component_ids": item["component_ids"],
            "weighted_support": score,
            "weighted_support_share": score/max(total, 1e-12),
            "pixel_count": item["pixel_count"],
            "median_depth_m": item["median_depth_m"],
            "selected": item in selected,
        })
    ys, xs = np.nonzero(accepted_mask)
    if len(xs) > 2048:
        indices = np.linspace(0, len(xs)-1, 2048).round().astype(np.int64)
        ys, xs = ys[indices], xs[indices]
    samples: list[dict[str, Any]] = []
    maximum_roundtrip = 0.0
    if len(xs):
        face_ids = gbuffer.primitive_id[ys, xs].astype(np.int64)-1
        barycentric = np.asarray(gbuffer.barycentric[ys, xs], dtype=np.float64)
        triangles = (
            np.asarray(dataset.mesh.positions[dataset.mesh.faces[face_ids]], dtype=np.float64)
            + dataset.mesh.origin_world
        )
        world = np.einsum("ni,nij->nj", barycentric, triangles)
        projected, _ = project_world_physical(world, source)
        source_pixels = np.column_stack((xs+x0+0.5, ys+y0+0.5))
        maximum_roundtrip = float(
            np.max(np.linalg.norm(projected-source_pixels, axis=1), initial=0.0)
        )
        for index in range(len(xs)):
            samples.append({
                "face_id": int(face_ids[index]),
                "barycentric": [float(value) for value in barycentric[index]],
                "source_pixel": [float(value) for value in source_pixels[index]],
                "source_gradient": float(appearance_cache.gradient[ys[index], xs[index]]),
                "source_luminance": float(appearance_cache.luminance[ys[index], xs[index]]),
            })
    source_geometry = geometry_metrics(label_mask.astype(bool))
    source_appearance = appearance_metrics_cached(
        appearance_cache, label_mask.astype(bool), gradient_retention=1.0
    )
    source_learnability = source_polygon_feature_metrics(
        polygon_px, source_view.image_path, policy["learnability"]
    )
    maximum_allowed = float(
        policy["locked_correctness"]["maximum_source_roundtrip_error_px"]
    )
    if maximum_roundtrip > maximum_allowed + 1e-6:
        status = "source_projection_roundtrip_failed"
        reasons = ("source_roundtrip_error_above_limit",)
        accepted_faces = []
        samples = []
        center = np.zeros(3); bounds = np.zeros((2, 3))
    progress(ProjectionProgress("source_projection", 1, 1, region.region_id))
    return {
        "status": status, "reason_codes": reasons,
        "accepted_face_ids": accepted_faces,
        "diagnostic_face_ids": diagnostic_faces,
        "center_local": center.tolist(), "bounds_local": bounds.tolist(),
        "source_roundtrip_max_error_px": maximum_roundtrip,
        "source_metrics": {
            "area_px": int(np.count_nonzero(label_mask)),
            "roi": list(roi), "component_count": len(components),
            "long_axis_px": source_geometry["projected_long_axis_px"],
            "short_axis_px": source_geometry["projected_short_axis_px"],
            "transverse_width_p20_px": source_geometry["transverse_width_p20_px"],
            "gradient_mean": source_appearance["interior_gradient_mean"],
            "luminance_range": source_appearance["luminance_range"],
            "multiscale_sharpness": source_appearance["multiscale_sharpness"],
            "learnability": source_learnability,
        },
        "source_clusters": cluster_docs,
        "evidence_components": [{
            "component_id": item.component_id, "status": item.status,
            "reason_codes": list(item.reason_codes), "pixel_count": item.pixel_count,
            "core_pixel_count": item.core_pixel_count,
            "median_depth_m": item.median_depth_m,
        } for item in components],
        "surface_appearance_samples": samples,
    }


def _evidence_record(region: PaintRegion, source: ViewerCamera) -> dict[str, Any]:
    pixels = np.asarray(region.normalized_polygon, dtype=np.float64)*(source.width, source.height)
    return {
        "status": "accepted",
        "source_camera_id": source.camera_id,
        "accepted_face_ids": region.accepted_face_ids.astype(int).tolist(),
        "label": {
            "region_id": region.region_id,
            "source_camera_id": source.camera_id,
            "pixel_vertices": pixels.tolist(),
        },
    }


def _target_roi(mesh: MeshData, faces: np.ndarray, camera: Camera) -> tuple[int, int, int, int] | None:
    points = np.asarray(mesh.positions[mesh.faces[faces]], dtype=np.float64).reshape(-1, 3)
    pixels, depth = project_world_injective(points+mesh.origin_world, camera)
    valid = np.isfinite(pixels).all(axis=1) & (depth > 0.05)
    if not np.any(valid):
        return None
    low = np.floor(pixels[valid].min(axis=0)).astype(int)-8
    high = np.ceil(pixels[valid].max(axis=0)).astype(int)+9
    low = np.maximum(low, 0); high = np.minimum(high, (camera.width, camera.height))
    if np.any(high-low < 2):
        return None
    return int(low[0]), int(low[1]), int(high[0]), int(high[1])


def _vectors(
    mask: np.ndarray, roi: tuple[int, int, int, int], size: tuple[int, int],
    policy: dict[str, Any],
) -> tuple[tuple[tuple[float, float], ...], ...]:
    output = []
    x0, y0, _, _ = roi; width, height = size
    export = policy["review_policy"].get("export", {})
    vector = policy["learnability"].get("vectorization", {})
    for component in connected_component_masks(mask, minimum_pixels=1):
        try:
            result = vectorize_mask(
                component,
                minimum_iou=float(export.get("minimum_vector_iou", 0.95)),
                maximum_repair_hole_pixels=int(export.get("maximum_repair_hole_pixels", 0)),
                maximum_repair_hole_fraction=float(export.get("maximum_repair_hole_fraction", 0.0)),
                maximum_remove_island_pixels=int(vector.get("maximum_remove_island_pixels", 4)),
                maximum_remove_island_fraction=float(vector.get("maximum_remove_island_fraction", 0.01)),
                maximum_vertices=int(vector.get("maximum_vertices", 256)),
            )
        except ValueError:
            continue
        output.append(tuple(
            ((x0+float(x))/width, (y0+float(y))/height)
            for x, y in result.pixel_vertices
        ))
    return tuple(output)


def _optimistic_appearance() -> dict[str, float]:
    return {
        "highlight_fraction": 0.0, "dark_fraction": 0.0,
        "luminance_range": 1.0, "multiscale_sharpness": 1.0,
        "annulus_contrast": 1.0, "profile_contrast_support": 1.0,
        "gradient_retention": 1.0,
    }


def _surface_metrics(
    *, mask: np.ndarray, projected: np.ndarray, rendered,
    camera: Camera, mesh: MeshCache, region: PaintRegion, roi: tuple[int, int, int, int],
) -> dict[str, float]:
    primitive = np.asarray(rendered.primitive_id[mask], dtype=np.int64)-1
    valid = (primitive >= 0) & (primitive < len(mesh.faces))
    primitive = primitive[valid]
    incidence = np.empty(0, dtype=np.float64)
    normals = np.empty((0, 3), dtype=np.float64)
    if len(primitive):
        barycentric = np.asarray(rendered.barycentric[mask], dtype=np.float64)[valid]
        triangles = np.asarray(mesh.positions[mesh.faces[primitive]], dtype=np.float64)
        points_world = np.einsum("ni,nij->nj", barycentric, triangles)+mesh.origin_world
        edge1 = triangles[:, 1]-triangles[:, 0]
        edge2 = triangles[:, 2]-triangles[:, 0]
        normals = np.cross(edge1, edge2)
        lengths = np.linalg.norm(normals, axis=1)
        keep = lengths > 1e-12
        normals = normals[keep]/lengths[keep, None]
        directions = camera.center_world-points_world[keep]
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
        incidence = np.abs(np.einsum("ij,ij->i", normals, directions))
    source = region.source_metrics
    return geometry_metrics(
        mask,
        projected_unoccluded_pixels=int(np.count_nonzero(projected)),
        projected_unclipped_pixels=int(np.count_nonzero(projected)),
        incidence_values=incidence,
        normal_values=normals,
        source_transverse_width_px=float(source.get("transverse_width_p20_px", source.get("short_axis_px", 0.0)) or 0.0),
        source_area_px=float(source.get("area_px", 0.0) or 0.0),
        source_long_axis_px=float(source.get("long_axis_px", 0.0) or 0.0),
        source_short_axis_px=float(source.get("short_axis_px", 0.0) or 0.0),
        surface_area_m2=float(source.get("surface_area_m2_estimate", 0.0) or 0.0),
        image_shape=(camera.height, camera.width),
        offset_xy=(roi[0], roi[1]),
    )


def _camera_completeness(
    dataset: ViewerDataset, camera_id: str, policy: dict[str, Any],
    *, exclude_region_ids: tuple[str, ...] = (),
    review_projection_records: tuple[dict[str, Any], ...] = (),
) -> tuple[bool, tuple[str, ...]]:
    if not bool(policy["review_policy"]["selection"].get(
        "ambiguous_component_vetoes_camera", True
    )):
        return True, ()
    floor = float(policy["review_policy"]["meaningful_resolution"]["minimum_pixels"])
    excluded = set(exclude_region_ids)
    unresolved = [
        value for value in dataset.target_masks(camera_id)
        if value.region_id not in excluded
        and float(value.geometry_metrics.get("visible_pixels", 0.0)) >= floor
        and value.status in {"ambiguous", "alignment_unresolved", "temporal_visibility_conflict"}
    ]
    for record in review_projection_records:
        if str(record.get("region_id", "")) in excluded:
            continue
        unresolved.extend(
            item for item in record.get("candidate_evaluations", [])
            if str(item.get("camera_id", "")) == camera_id
            and float(item.get("geometry_metrics", {}).get("visible_pixels", 0.0)) >= floor
            and str(item.get("status", "")) in {
                "ambiguous", "alignment_unresolved", "temporal_visibility_conflict"
            }
        )
    return (
        (False, ("camera_contains_unresolved_meaningful_projection",))
        if unresolved else (True, ())
    )


def _reevaluate_cached(
    evaluations: list[dict[str, Any]], policy: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    refreshed = []
    for item in evaluations:
        if "geometry_metrics" not in item:
            return None
        geometry_only = evaluate_candidate(
            item["geometry_metrics"], _optimistic_appearance(),
            policy["review_policy"],
        )
        if geometry_only.status != "accepted":
            refreshed.append({
                **item, "status": geometry_only.status,
                "reason_codes": list(geometry_only.reason_codes),
                "score": 0.0, "policy_hash": policy["policy_hash"],
            })
            continue
        if not all(key in item for key in (
            "appearance_metrics", "target_features", "source_reference",
            "spatial_correspondence", "vectors", "masks",
        )):
            # The new policy promoted a camera that previously failed before
            # image decoding.  Only that region's cameras need selective
            # appearance processing; the caller falls back without touching
            # any other damage or pipeline checkpoint.
            return None
        decision = evaluate_candidate(
            item["geometry_metrics"], item["appearance_metrics"],
            policy["review_policy"],
        )
        status = decision.status; reasons = list(decision.reason_codes)
        learnability = item.get("learnability", {})
        if status == "accepted":
            learnability = evaluate_target_learnability(
                {
                    "decision": {
                        "geometry_metrics": decision.geometry_metrics,
                        "appearance_metrics": decision.appearance_metrics,
                        "score": decision.score,
                    },
                    "spatial_correspondence": item["spatial_correspondence"],
                    "logical_fragment_group_pixels": int(
                        decision.geometry_metrics.get("visible_pixels", 0)
                    ),
                },
                item["target_features"], item["source_reference"],
                policy["learnability"],
            )
            status = "accepted" if learnability["status"] == "accepted" else "ambiguous"
            reasons.extend(learnability.get("reason_codes", ()))
        if (
            status == "accepted"
            and bool(policy["review_policy"]["selection"].get(
                "ambiguous_component_vetoes_camera", True
            ))
            and item.get("camera_complete") is False
        ):
            status = "ambiguous"
            reasons.append("camera_contains_unresolved_meaningful_projection")
        refreshed.append({
            **item, "status": status, "reason_codes": sorted(set(reasons)),
            "score": float(decision.score), "learnability": learnability,
            "policy_hash": policy["policy_hash"],
        })
    accepted = sorted(
        (item for item in refreshed if item["status"] == "accepted"),
        key=lambda item: (-float(item.get("score", 0.0)), item["camera_id"]),
    )[: int(policy["selection"]["suggestions_per_damage"])]
    return refreshed, accepted


def _preview_targets(
    dataset: ViewerDataset, region: PaintRegion, *, exhaustive: bool,
    progress: Callable[[ProjectionProgress], None], cancel: Callable[[], bool],
    policy: dict[str, Any],
    review_projection_records: tuple[dict[str, Any], ...] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not len(region.accepted_face_ids):
        return [], []
    mesh = MeshCache.open(dataset.mesh.cache_root)
    meshlets = MeshletCache.open(dataset.mesh.cache_root / "meshlets_512")
    cameras = {key: _camera(dataset.corrected_camera(key)) for key in dataset.cameras}
    source = dataset.corrected_camera(region.source_camera_id)
    paint = ImplicitPaintBatch.from_evidence(
        [_evidence_record(region, source)], cameras, mesh
    )
    renderer = ModernGLImplicitPaintRenderer(mesh, meshlets, paint)
    feature_cache = ImageFeatureCache(maximum_images=4)
    try:
        center_world = region.center_local+dataset.mesh.origin_world
        coarse = []
        for camera_id, camera in cameras.items():
            if camera_id == region.source_camera_id or camera.image_path is None:
                continue
            vector = center_world-camera.center_world
            camera_point = camera.world_to_camera_rotation @ vector
            if camera_point[2] <= 0.05:
                continue
            pixels, depth = project_world_injective(center_world[None, :], camera)
            if not np.isfinite(pixels[0]).all():
                continue
            u, v = pixels[0]
            border = min(u, v, camera.width-u, camera.height-v)
            if border < -0.05*max(camera.width, camera.height):
                continue
            score = border/max(camera.width, camera.height)-0.001*float(depth[0])
            coarse.append((-score, camera_id))
        coarse.sort()
        if not exhaustive:
            coarse = coarse[: int(policy["selection"]["preview_camera_limit"])]
        results: list[dict[str, Any]] = []
        accepted_results: list[dict[str, Any]] = []
        for index, (_, camera_id) in enumerate(coarse, 1):
            if cancel():
                break
            progress(ProjectionProgress("target_projection", index, len(coarse), camera_id))
            camera = cameras[camera_id]
            roi = _target_roi(mesh, region.accepted_face_ids, camera)
            if roi is None:
                continue
            rendered = renderer.render_tile(camera, roi)
            numeric = rendered.numeric_region_ids[region.region_id]
            mask = rendered.region_id == numeric
            projected = rendered.projected_region_id == numeric
            visible = int(np.count_nonzero(mask)); total = int(np.count_nonzero(projected))
            if total <= 0:
                continue
            geometry = _surface_metrics(
                mask=mask, projected=projected, rendered=rendered,
                camera=camera, mesh=mesh, region=region, roi=roi,
            )
            geometry_decision = evaluate_candidate(
                geometry, _optimistic_appearance(), policy["review_policy"]
            )
            if geometry_decision.status != "accepted":
                results.append({
                    "camera_id": camera_id, "status": geometry_decision.status,
                    "reason_codes": list(geometry_decision.reason_codes),
                    "geometry_metrics": geometry, "appearance_metrics": {},
                    "score": 0.0, "policy_hash": policy["policy_hash"],
                })
                continue
            image = cv2.imread(str(camera.image_path), cv2.IMREAD_COLOR)
            if image is None:
                results.append({
                    "camera_id": camera_id, "status": "ambiguous",
                    "reason_codes": ["image_quality_unavailable"],
                    "geometry_metrics": geometry, "appearance_metrics": {},
                    "score": 0.0, "policy_hash": policy["policy_hash"],
                })
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mask_doc = encode_binary_mask_roi(
                mask, image_shape=(camera.height, camera.width), offset_xy=(roi[0], roi[1])
            )
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)/255.0
            target_features_full = (
                gray,
                cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
                cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
            )
            correspondence = spatial_correspondence(
                samples=region.surface_appearance_samples,
                source_camera=cameras[region.source_camera_id], target_camera=camera,
                target_mask_rle=mask_doc, mesh=mesh, cache=feature_cache,
                settings=policy["correspondence"],
                captured_appearance=region.source_metrics,
                target_features=target_features_full,
            )
            corr_metrics = correspondence.get("metrics", {})
            retention_values = [
                max(0.0, float(corr_metrics.get("local_rank_agreement", 0.0))),
                max(0.0, float(corr_metrics.get("gradient_orientation_agreement", 0.0))),
                max(0.0, float(corr_metrics.get("affine_luminance_correlation", 0.0))),
            ]
            retention = float(np.median(retention_values))
            target_rgb = rgb[roi[1]:roi[3], roi[0]:roi[2]]
            appearance = appearance_metrics_cached(
                prepare_appearance_cache(target_rgb), mask,
                gradient_retention=retention,
            )
            decision = evaluate_candidate(
                geometry, appearance, policy["review_policy"]
            )
            vectors = _vectors(mask, roi, (camera.width, camera.height), policy)
            if not vectors:
                decision = type(decision)(
                    "ambiguous", ("vectorization_failed",), decision.geometry_metrics,
                    decision.appearance_metrics, 0.0,
                )
            source_reference = dict(region.source_metrics.get("learnability", {}))
            source_reference.setdefault("reference_type", "human_authored_source")
            source_reference.setdefault(
                "sharpness", float(region.source_metrics.get("multiscale_sharpness", 0.01))
            )
            source_reference.setdefault(
                "damage_specific_contrast", float(region.source_metrics.get("luminance_range", 0.01))
            )
            target_features = target_mask_feature_metrics_rgb(
                mask_doc, rgb, policy["learnability"]
            )
            learnability: dict[str, Any] = {}
            final_status = decision.status
            reasons = list(decision.reason_codes)
            if decision.status == "accepted":
                learnability = evaluate_target_learnability(
                    {
                        "decision": {
                            "geometry_metrics": decision.geometry_metrics,
                            "appearance_metrics": decision.appearance_metrics,
                            "score": decision.score,
                        },
                        "spatial_correspondence": correspondence,
                        "logical_fragment_group_pixels": visible,
                    },
                    target_features, source_reference, policy["learnability"],
                )
                if learnability["status"] != "accepted":
                    final_status = "ambiguous"
                    reasons.extend(learnability.get("reason_codes", ()))
            complete, complete_reasons = _camera_completeness(
                dataset, camera_id, policy, exclude_region_ids=(region.region_id,),
                review_projection_records=review_projection_records,
            )
            if final_status == "accepted" and not complete:
                final_status = "ambiguous"; reasons.extend(complete_reasons)
            record = {
                "camera_id": camera_id, "status": final_status,
                "reason_codes": sorted(set(reasons)), "score": float(decision.score),
                "visible_pixels": visible, "projected_pixels": total,
                "short_axis_px": geometry["projected_short_axis_px"],
                "vectors": [[list(point) for point in contour] for contour in vectors],
                "masks": [mask_doc],
                "geometry_metrics": geometry, "appearance_metrics": appearance,
                "spatial_correspondence": correspondence,
                "target_features": target_features,
                "source_reference": source_reference,
                "learnability": learnability,
                "camera_complete": complete,
                "policy_hash": policy["policy_hash"],
            }
            results.append(record)
            if final_status == "accepted":
                accepted_results.append(record)
            if not exhaustive and len(accepted_results) >= int(
                policy["selection"]["suggestions_per_damage"]
            ):
                break
        results.sort(key=lambda item: (item["camera_id"]))
        accepted_results.sort(key=lambda item: (-item["score"], item["camera_id"]))
        return results, accepted_results[: int(policy["selection"]["suggestions_per_damage"])]
    finally:
        renderer.release()


def project_reviewer_damage(
    dataset: ViewerDataset, region_id: str, *, exhaustive: bool = False,
    progress: Callable[[ProjectionProgress], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    policy: dict[str, Any] | None = None,
    existing_record: dict[str, Any] | None = None,
    review_projection_records: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    emit = progress or (lambda _value: None)
    cancelled = cancel or (lambda: False)
    region = dataset.regions[region_id]
    source_restriction = (
        (existing_record or {}).get("source_restriction")
        if isinstance(existing_record, dict) else None
    )
    restriction_hash: str | None = None
    effective_region = region
    if isinstance(source_restriction, dict) and source_restriction.get("decision") == "apply":
        components = source_restriction.get("normalized_components", [])
        if (
            source_restriction.get("observation_kind") != "source_annotation"
            or str(source_restriction.get("region_id")) != region_id
            or not source_restriction.get("source_projection_compatible")
            or len(components) != 1
        ):
            raise ReviewProjectionError("applied GT restriction is not source-projectable")
        polygon = np.asarray(components[0], dtype=np.float64)
        if (
            polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3
            or not np.all(np.isfinite(polygon))
            or np.any(polygon < 0.0) or np.any(polygon > 1.0)
        ):
            raise ReviewProjectionError("applied GT restriction polygon is invalid")
        effective_region = replace(region, normalized_polygon=polygon)
        restriction_hash = str(source_restriction.get("proposal_sha256", ""))
        if not restriction_hash:
            raise ReviewProjectionError("applied GT restriction has no identity")
    selected_policy = policy or getattr(dataset, "reviewer_reprojection_policy", None)
    if selected_policy is None:
        raise ReviewProjectionError("reviewer reprojection policy is unavailable")
    if dataset.projection_integrity != "verified_physical_injective_domain":
        raise ReviewProjectionError(
            "reviewer reprojection requires verified physical injective distortion"
        )
    if (
        region.source_projection_domain.get("policy")
        != selected_policy["locked_correctness"]["distortion_domain"]
    ):
        raise ReviewProjectionError("source paint uses an incompatible distortion domain")
    if (
        region.source_roundtrip_max_error_px is not None
        and float(region.source_roundtrip_max_error_px)
        > float(selected_policy["locked_correctness"]["maximum_source_roundtrip_error_px"])
        + 1e-6
    ):
        raise ReviewProjectionError("source paint exceeds the locked round-trip limit")
    stored_restriction_hash = (
        existing_record.get("source_restriction_projection_sha256")
        if existing_record else None
    )
    source_projection_matches = stored_restriction_hash == restriction_hash
    if (
        effective_region.status == "accepted"
        and len(effective_region.accepted_face_ids)
        and source_projection_matches
    ):
        reused_source_metrics = dict(
            (existing_record or {}).get("source_metrics", region.source_metrics)
        )
        source_camera = dataset.corrected_camera(region.source_camera_id)
        if (
            "learnability" not in reused_source_metrics
            and source_camera.image_path is not None
        ):
            reused_source_metrics["learnability"] = source_polygon_feature_metrics(
                np.asarray(effective_region.normalized_polygon, dtype=np.float64)
                * (source_camera.width, source_camera.height),
                source_camera.image_path,
                selected_policy["learnability"],
            )
        source_values = {
            "status": region.status, "reason_codes": region.reason_codes,
            "accepted_face_ids": region.accepted_face_ids.astype(int).tolist(),
            "diagnostic_face_ids": region.diagnostic_face_ids.astype(int).tolist(),
            "center_local": region.center_local.tolist(),
            "bounds_local": region.bounds_local.tolist(),
            "source_roundtrip_max_error_px": region.source_roundtrip_max_error_px,
            "source_metrics": reused_source_metrics,
            "source_clusters": list(region.source_clusters),
            "evidence_components": list(region.evidence_components),
            "surface_appearance_samples": list(region.surface_appearance_samples),
        }
        emit(ProjectionProgress("source_projection_reused", 1, 1, region_id))
    else:
        source_values = _source_projection(dataset, effective_region, emit, selected_policy)
    projected_region = PaintRegion(
        region_id=region.region_id, source_camera_id=region.source_camera_id,
        class_id=region.class_id,
        normalized_polygon=effective_region.normalized_polygon,
        accepted_face_ids=np.asarray(source_values["accepted_face_ids"], dtype=np.uint32),
        status=source_values["status"], reason_codes=tuple(source_values["reason_codes"]),
        source_roundtrip_max_error_px=source_values["source_roundtrip_max_error_px"],
        center_local=np.asarray(source_values["center_local"], dtype=np.float64),
        bounds_local=np.asarray(source_values["bounds_local"], dtype=np.float64),
        diagnostic_face_ids=np.asarray(source_values["diagnostic_face_ids"], dtype=np.uint32),
        source_metrics=source_values["source_metrics"],
        source_clusters=tuple(source_values["source_clusters"]),
        evidence_components=tuple(source_values["evidence_components"]),
        source_projection_domain=region.source_projection_domain,
        surface_appearance_samples=tuple(source_values.get("surface_appearance_samples", ())),
    )
    cached = None
    if (
        source_projection_matches
        and existing_record
        and existing_record.get("candidate_evaluations")
    ):
        cached = _reevaluate_cached(
            list(existing_record["candidate_evaluations"]), selected_policy
        )
    if cached is not None:
        evaluations, previews = cached
        emit(ProjectionProgress("policy_only_reevaluation", 1, 1, region_id))
    elif source_values["status"] == "accepted" and not cancelled():
        evaluations, previews = _preview_targets(
            dataset, projected_region, exhaustive=exhaustive, progress=emit,
            cancel=cancelled, policy=selected_policy,
            review_projection_records=review_projection_records,
        )
    else:
        evaluations, previews = [], []
    return {
        **source_values,
        "effective_source_normalized_polygon": (
            np.asarray(effective_region.normalized_polygon, dtype=float).tolist()
        ),
        "source_restriction_projection_sha256": restriction_hash,
        "source_restriction_applied": restriction_hash is not None,
        "preview_views": previews,
        "candidate_evaluations": evaluations,
        "coverage_state": (
            str(existing_record.get("coverage_state", "complete" if exhaustive else "preview_3"))
            if cached is not None and existing_record is not None
            else ("complete" if exhaustive else "preview_3")
        ),
        "reprojection_policy_hash": selected_policy["policy_hash"],
    }
