from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .data import FinalLabel, SurfaceInspectionMatch, TargetMask, ViewerCamera, ViewerDataset
from .distortion import camera_rays_for_pixels


@dataclass(frozen=True)
class InspectionQuery:
    origin: str
    camera_id: str | None
    normalized_pixel: tuple[float, float] | None
    point_local: np.ndarray | None
    face_id: int | None
    radius_m: float


@dataclass(frozen=True)
class RegionInspection:
    region_id: str
    category: str
    surface_relation: str
    distance_m: float | None
    source_status: str
    source_reason_codes: tuple[str, ...]
    accepted_face_count: int
    diagnostic_face_count: int
    source_metrics: dict[str, Any]
    source_clusters: tuple[dict[str, Any], ...]
    evidence_components: tuple[dict[str, Any], ...]
    source_polygon_hit: bool
    target_hits: tuple[TargetMask, ...]
    final_hits: tuple[FinalLabel, ...]
    direct_render_hit: bool


@dataclass(frozen=True)
class InspectionReport:
    query: InspectionQuery
    regions: tuple[RegionInspection, ...]


def point_in_polygon(point: tuple[float, float], vertices: np.ndarray) -> bool:
    x, y = point
    inside = False
    previous = len(vertices)-1
    for current in range(len(vertices)):
        xi, yi = vertices[current]; xj, yj = vertices[previous]
        if ((yi > y) != (yj > y)) and x < (xj-xi)*(y-yi)/(yj-yi)+xi:
            inside = not inside
        previous = current
    return inside


def rle_contains_normalized(document: dict[str, Any], point: tuple[float, float]) -> bool:
    height, width = (int(value) for value in document["size"])
    x = min(width-1, max(0, int(np.floor(point[0]*width))))
    y = min(height-1, max(0, int(np.floor(point[1]*height))))
    roi = document.get("roi")
    if roi is None:
        local_x, local_y, local_width, local_height = x, y, width, height
    else:
        roi_x, roi_y, local_width, local_height = (int(value) for value in roi)
        if not (roi_x <= x < roi_x+local_width and roi_y <= y < roi_y+local_height):
            return False
        local_x, local_y = x-roi_x, y-roi_y
    index = local_y*local_width+local_x
    cumulative = np.cumsum(np.asarray(document["counts"], dtype=np.int64))
    run = int(np.searchsorted(cumulative, index, side="right"))
    return (int(document.get("starts_with", 0))+run) % 2 == 1


def surface_point_on_face(
    dataset: ViewerDataset,
    camera: ViewerCamera,
    pixel: tuple[float, float],
    face_id: int | None,
) -> np.ndarray | None:
    if face_id is None or face_id < 0 or face_id >= len(dataset.mesh.faces):
        return None
    ray_world = camera_rays_for_pixels(np.asarray([pixel], dtype=np.float64), camera)[0]
    ray_local = ray_world
    origin_local = camera.center_world-dataset.mesh.origin_world
    triangle = np.asarray(dataset.mesh.positions[dataset.mesh.faces[face_id]], dtype=np.float64)
    normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
    denominator = float(np.dot(normal, ray_local))
    if abs(denominator) < 1e-12:
        return triangle.mean(axis=0)
    distance = float(np.dot(normal, triangle[0]-origin_local)/denominator)
    if distance <= 0:
        return triangle.mean(axis=0)
    return origin_local+ray_local*distance


def build_inspection_report(
    dataset: ViewerDataset,
    query: InspectionQuery,
    *,
    direct_region_id: str | None = None,
) -> InspectionReport:
    surface_matches = (
        dataset.inspect_surface(
            query.point_local, face_id=query.face_id, radius_m=query.radius_m
        )
        if query.point_local is not None else ()
    )
    by_region: dict[str, SurfaceInspectionMatch] = {
        item.region_id: item for item in surface_matches
    }
    target_hits: dict[str, list[TargetMask]] = {}
    source_hits: set[str] = set()
    final_hits: dict[str, list[FinalLabel]] = {}
    if query.camera_id is not None and query.normalized_pixel is not None:
        for item in dataset.target_masks(query.camera_id):
            if rle_contains_normalized(item.mask_document, query.normalized_pixel):
                target_hits.setdefault(item.region_id, []).append(item)
        for region in dataset.source_regions(query.camera_id):
            if point_in_polygon(query.normalized_pixel, region.normalized_polygon):
                source_hits.add(region.region_id)
        for item in dataset.final_labels(query.camera_id).labels:
            if point_in_polygon(query.normalized_pixel, item.normalized_vertices):
                final_hits.setdefault(item.region_id, []).append(item)
    region_ids = set(by_region) | set(target_hits) | source_hits | set(final_hits)
    if direct_region_id:
        region_ids.add(direct_region_id)
    reports: list[RegionInspection] = []
    for region_id in region_ids:
        region = dataset.regions.get(region_id)
        if region is None:
            continue
        surface = by_region.get(region_id)
        targets = tuple(target_hits.get(region_id, ()))
        finals = tuple(final_hits.get(region_id, ()))
        filtered = (
            "ambiguous" in region.status
            or (surface is not None and ("filtered" in surface.relation or "ambiguous" in surface.relation))
            or any(item.status not in {"accepted", "borderline"} for item in targets)
        )
        category = "filtered_or_ambiguous" if filtered else "accepted_evidence"
        if finals:
            category = "final_label" if not filtered else "final_label_with_filtered_evidence"
        reports.append(RegionInspection(
            region_id=region_id,
            category=category,
            surface_relation=surface.relation if surface else "pixel_evidence_only",
            distance_m=surface.distance_m if surface else None,
            source_status=region.status,
            source_reason_codes=region.reason_codes,
            accepted_face_count=len(region.accepted_face_ids),
            diagnostic_face_count=len(region.diagnostic_face_ids),
            source_metrics=region.source_metrics,
            source_clusters=region.source_clusters,
            evidence_components=region.evidence_components,
            source_polygon_hit=region_id in source_hits,
            target_hits=targets,
            final_hits=finals,
            direct_render_hit=region_id == direct_region_id,
        ))
    reports.sort(key=lambda item: (
        "filtered" not in item.category and "ambiguous" not in item.category,
        not item.direct_render_hit,
        item.distance_m if item.distance_m is not None else 1e9,
        item.region_id,
    ))
    return InspectionReport(query=query, regions=tuple(reports))


def _region_document(item: RegionInspection) -> dict[str, Any]:
    return {
        "region_id": item.region_id,
        "category": item.category,
        "surface_relation": item.surface_relation,
        "distance_m": item.distance_m,
        "source_status": item.source_status,
        "source_reason_codes": list(item.source_reason_codes),
        "accepted_face_count": item.accepted_face_count,
        "diagnostic_face_count": item.diagnostic_face_count,
        "source_polygon_hit": item.source_polygon_hit,
        "direct_render_hit": item.direct_render_hit,
        "source_metrics": item.source_metrics,
        "source_clusters": item.source_clusters,
        "evidence_components": item.evidence_components,
        "target_hits": [{
            "component_id": target.component_id,
            "status": target.status,
            "reason_codes": target.reason_codes,
            "score": target.score,
            "geometry_metrics": target.geometry_metrics,
            "appearance_metrics": target.appearance_metrics,
            "spatial_correspondence": target.spatial_correspondence,
        } for target in item.target_hits],
        "final_label_rows": [{
            "row_index": final.row_index,
            "class_id": final.class_id,
            "visibility_basis": final.visibility_basis,
            "normalized_vertices": final.normalized_vertices.tolist(),
        } for final in item.final_hits],
    }


def show_inspection_popup(
    root,
    report: InspectionReport,
    *,
    activate: Callable[[str, bool], None],
) -> None:
    import tkinter as tk
    from tkinter import ttk

    window = tk.Toplevel(root)
    window.title("AnnotationReprojection Info / Data Inspector — READ ONLY")
    window.geometry("1050x700")
    query = report.query
    point = None if query.point_local is None else (
        query.point_local+np.asarray([0.0, 0.0, 0.0])
    ).round(5).tolist()
    ttk.Label(
        window,
        text=(
            f"{query.origin} · camera {query.camera_id or '3D free view'} · face {query.face_id} · "
            f"local point {point} · search radius {query.radius_m:.3f} m"
        ),
        padding=8,
    ).pack(fill=tk.X)
    if not report.regions:
        ttk.Label(
            window,
            text=(
                "No stored accepted, rejected, pruned, or ambiguous label evidence was found in this area. "
                "This does not prove that no physical damage exists; it means the current annotation/checkpoint "
                "history contains no matching evidence."
            ),
            padding=16,
            foreground="#8a4b08",
            wraplength=950,
        ).pack(fill=tk.X)
    columns = ("category", "relation", "distance", "source", "target", "final")
    tree = ttk.Treeview(window, columns=columns, show="tree headings", height=10)
    tree.heading("#0", text="3D damage ID")
    for name, title, width in (
        ("category", "Category", 170), ("relation", "Surface relation", 190),
        ("distance", "Distance", 80), ("source", "Source status", 170),
        ("target", "Target hit", 120), ("final", "Final", 70),
    ):
        tree.heading(name, text=title); tree.column(name, width=width, stretch=True)
    tree.column("#0", width=285, stretch=True)
    tree.pack(fill=tk.X, padx=8)
    lookup = {item.region_id: item for item in report.regions}
    for item in report.regions:
        tree.insert("", "end", iid=item.region_id, text=item.region_id, values=(
            item.category, item.surface_relation,
            "" if item.distance_m is None else f"{item.distance_m:.4f} m",
            item.source_status,
            ", ".join(sorted({target.status for target in item.target_hits})) or "—",
            "yes" if item.final_hits else "no",
        ))
    text = tk.Text(window, wrap="none", font=("Consolas", 9))
    text.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))

    def selected_item() -> RegionInspection | None:
        selection = tree.selection()
        return lookup.get(selection[0]) if selection else None

    def update_text(_event=None) -> None:
        item = selected_item()
        document = _region_document(item) if item else {
            "query": {
                "origin": query.origin,
                "camera_id": query.camera_id,
                "normalized_pixel": query.normalized_pixel,
                "point_local": point,
                "face_id": query.face_id,
                "radius_m": query.radius_m,
            },
            "match_count": len(report.regions),
        }
        text.configure(state="normal"); text.delete("1.0", "end")
        text.insert("1.0", json.dumps(document, indent=2, default=str)); text.configure(state="disabled")

    tree.bind("<<TreeviewSelect>>", update_text)
    buttons = ttk.Frame(window, padding=(8, 4, 8, 8)); buttons.pack(fill=tk.X)
    ttk.Button(
        buttons, text="Activate in current views",
        command=lambda: selected_item() and activate(selected_item().region_id, True),
    ).pack(side=tk.LEFT)
    ttk.Button(
        buttons, text="Activate + source pose",
        command=lambda: selected_item() and activate(selected_item().region_id, False),
    ).pack(side=tk.LEFT, padx=(6, 0))

    def copy_data() -> None:
        root.clipboard_clear(); root.clipboard_append(text.get("1.0", "end-1c"))

    ttk.Button(buttons, text="Copy details", command=copy_data).pack(side=tk.LEFT, padx=(6, 0))
    ttk.Button(buttons, text="Close", command=window.destroy).pack(side=tk.RIGHT)
    if report.regions:
        tree.selection_set(report.regions[0].region_id); tree.focus(report.regions[0].region_id)
    update_text()
