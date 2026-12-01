from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from .camera import TrustedInputAlignment
from .config import LoadedConfiguration, load_configuration, repository_root
from .hashing import atomic_write_json, canonical_json_sha256, sha256_file
from .implicit_evidence import build_implicit_label_evidence
from .inputs import load_cameras, load_polygon_labels
from .mesh_cache import MeshCache
from .meshlet_renderer import MeshletGBufferRenderer
from .meshlets import MeshletCache
from .roi import union_roi
from .surface_paint import clip_face_to_label


SCHEMA_VERSION = "annotation_reprojection_projection_branch_benchmark_v1"
SUITE_SCHEMA_VERSION = "annotation_reprojection_projection_branch_suite_benchmark_v1"
BRIDGE_CONFIGS = {
    "BR-01": ("Br-01-LM.paths.local.yaml", "Br-01-LM.pipeline.yaml"),
    "BR-02": ("Br-02-DA.paths.local.yaml", "Br-02-DA.pipeline.yaml"),
    "BR-03": ("Br-03-DO.paths.local.yaml", "Br-03-DO.pipeline.yaml"),
}


def _exact_fragments_for_face(
    face_id: int,
    *,
    mesh: MeshCache,
    camera: Any,
    label: Any,
    tolerance_px: float,
    maximum_depth: int,
    edge_precision: int,
) -> tuple[Any, ...]:
    vertex_ids = tuple(int(value) for value in mesh.faces[face_id])
    triangle = (
        np.asarray(mesh.positions[list(vertex_ids)], dtype=np.float64)
        + mesh.origin_world
    )
    return clip_face_to_label(
        triangle_world=triangle,
        vertex_ids=vertex_ids,
        face_id=face_id,
        camera=camera,
        label=label,
        tolerance_px=tolerance_px,
        maximum_depth=maximum_depth,
        edge_precision=edge_precision,
    )


def _single_cache(root: Path, pattern: str, description: str) -> Path:
    values = sorted(root.glob(pattern))
    if len(values) != 1:
        raise RuntimeError(f"expected one {description} in {root}, found {len(values)}")
    return values[0]


def _finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _quantile(values: Sequence[float], probability: float) -> float | None:
    data = np.asarray([float(value) for value in values if math.isfinite(float(value))])
    return float(np.quantile(data, probability)) if len(data) else None


def _rate(numerator: int, denominator: int) -> float | None:
    return float(numerator) / denominator if denominator else None


def _bootstrap_speedup(
    rows: Sequence[dict[str, Any]], *, iterations: int, seed: int
) -> dict[str, float | None]:
    paired = [
        (float(row["fast_seconds"]), float(row["robust_exact_seconds"]))
        for row in rows
        if float(row.get("fast_seconds", 0.0)) > 0.0
        and float(row.get("robust_exact_seconds", 0.0)) > 0.0
    ]
    if not paired:
        return {"estimate": None, "ci95_low": None, "ci95_high": None}
    estimate = sum(exact for _, exact in paired) / sum(fast for fast, _ in paired)
    generator = np.random.default_rng(seed)
    samples = np.asarray(paired, dtype=np.float64)
    bootstrapped = np.empty(iterations, dtype=np.float64)
    for iteration in range(iterations):
        chosen = samples[generator.integers(0, len(samples), len(samples))]
        denominator = float(chosen[:, 0].sum())
        bootstrapped[iteration] = (
            float(chosen[:, 1].sum()) / denominator if denominator > 0.0 else np.nan
        )
    finite = bootstrapped[np.isfinite(bootstrapped)]
    return {
        "estimate": float(estimate),
        "ci95_low": float(np.quantile(finite, 0.025)) if len(finite) else None,
        "ci95_high": float(np.quantile(finite, 0.975)) if len(finite) else None,
    }


def _select_camera_ids(
    grouped: dict[str, list[Any]], *, camera_limit: int, seed: int
) -> list[str]:
    camera_ids = sorted(grouped)
    if camera_limit <= 0 or camera_limit >= len(camera_ids):
        return camera_ids
    generator = random.Random(seed)
    return sorted(generator.sample(camera_ids, camera_limit))


def _fast_camera(
    *,
    camera: Any,
    labels: Sequence[Any],
    image: np.ndarray,
    mesh: MeshCache,
    renderer: MeshletGBufferRenderer,
    source_config: dict[str, Any],
    fast_config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    roi = union_roi(labels, padding_px=int(fast_config["source_roi_padding_px"]))
    x0, y0, x1, y1 = roi
    image_roi = np.ascontiguousarray(image[y0:y1, x0:x1])
    started = time.perf_counter()
    render_started = time.perf_counter()
    gbuffer, diagnostics = renderer.render_roi(
        camera,
        roi,
        near=float(source_config["benchmark_near_plane_m"]),
        far=float(source_config["benchmark_far_plane_m"]),
        distortion_safety=float(fast_config["distortion_culling_safety"]),
    )
    render_seconds = time.perf_counter() - render_started
    evidence_started = time.perf_counter()
    records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for label in sorted(labels, key=lambda value: value.region_id):
        try:
            value = build_implicit_label_evidence(
                label=label,
                camera=camera,
                mesh=mesh,
                roi_xyxy=roi,
                gbuffer=gbuffer,
                image_roi_rgb=image_roi,
                source_config=source_config,
                maximum_samples=int(fast_config["maximum_source_samples"]),
            )
            records[label.region_id] = {
                "status": str(value["status"]),
                "accepted_face_ids": [int(item) for item in value["accepted_face_ids"]],
                "accepted_face_count": int(value["accepted_face_count"]),
                "roundtrip_max_error_px": _finite(
                    value.get("source_roundtrip_max_error_px")
                ),
                "requests_supersampling": bool(
                    value.get("boundary_supersample_required", False)
                ),
                "requests_exact_fallback": bool(
                    value.get("legacy_fallback_required", False)
                ),
                "boundary_reason_codes": list(
                    value.get("boundary_association", {}).get("reason_codes", [])
                ),
            }
        except Exception as error:  # benchmark must retain matched-case failures
            failures.append(
                {
                    "region_id": label.region_id,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            records[label.region_id] = {
                "status": "benchmark_error",
                "accepted_face_ids": [],
                "accepted_face_count": 0,
                "roundtrip_max_error_px": None,
                "requests_supersampling": False,
                "requests_exact_fallback": False,
                "boundary_reason_codes": ["benchmark_error"],
            }
    evidence_seconds = time.perf_counter() - evidence_started
    result = {
        "seconds": time.perf_counter() - started,
        "render_seconds": render_seconds,
        "evidence_seconds": evidence_seconds,
        "roi_xyxy": list(roi),
        "roi_pixels": int((x1 - x0) * (y1 - y0)),
        "render_diagnostics": diagnostics,
        "failures": failures,
    }
    del gbuffer, image_roi
    return result, records


def _robust_exact_camera(
    *,
    camera: Any,
    labels: Sequence[Any],
    mesh: MeshCache,
    source_config: dict[str, Any],
    fast_records: dict[str, dict[str, Any]],
    fallback_workers: ThreadPoolExecutor,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    started = time.perf_counter()
    records: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for label in sorted(labels, key=lambda value: value.region_id):
        try:
            candidate_faces = sorted(
                int(face_id)
                for face_id in fast_records[label.region_id]["accepted_face_ids"]
            )
            fragments = []
            clipped_by_face = fallback_workers.map(
                lambda face_id: _exact_fragments_for_face(
                    face_id,
                    mesh=mesh,
                    camera=camera,
                    label=label,
                    tolerance_px=float(source_config["maximum_roundtrip_error_px"]),
                    maximum_depth=int(
                        source_config["maximum_distortion_subdivision_depth"]
                    ),
                    edge_precision=int(source_config["shared_edge_parameter_precision"]),
                ),
                candidate_faces,
            )
            for face_fragments in clipped_by_face:
                fragments.extend(face_fragments)
            exact_faces = sorted({int(fragment.face_id) for fragment in fragments})
            exact_error = max(
                (float(fragment.roundtrip_max_error_px) for fragment in fragments),
                default=None,
            )
            records[label.region_id] = {
                "status": "accepted" if fragments else "no_accepted_surface_evidence",
                "candidate_face_count": len(candidate_faces),
                "accepted_face_ids": exact_faces,
                "accepted_face_count": len(exact_faces),
                "fragment_count": len(fragments),
                "roundtrip_max_error_px": exact_error,
            }
        except Exception as error:  # retain failure instead of biasing successful timing
            failures.append(
                {
                    "region_id": label.region_id,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            records[label.region_id] = {
                "status": "benchmark_error",
                "candidate_face_count": 0,
                "accepted_face_ids": [],
                "accepted_face_count": 0,
                "fragment_count": 0,
                "roundtrip_max_error_px": None,
            }
    exact_seconds = time.perf_counter() - started
    result = {
        "exact_refinement_seconds": exact_seconds,
        "failures": failures,
    }
    return result, records


def _comparison_rows(
    *, camera_id: str, fast: dict[str, dict[str, Any]], exact: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for region_id in sorted(set(fast) | set(exact)):
        fast_record = fast.get(region_id, {})
        exact_record = exact.get(region_id, {})
        fast_faces = set(map(int, fast_record.get("accepted_face_ids", [])))
        exact_faces = set(map(int, exact_record.get("accepted_face_ids", [])))
        intersection = len(fast_faces & exact_faces)
        union = len(fast_faces | exact_faces)
        rows.append(
            {
                "camera_id": camera_id,
                "region_id": region_id,
                "fast_status": fast_record.get("status", "missing"),
                "robust_exact_status": exact_record.get("status", "missing"),
                "fast_roundtrip_max_error_px": fast_record.get(
                    "roundtrip_max_error_px"
                ),
                "robust_exact_roundtrip_max_error_px": exact_record.get(
                    "roundtrip_max_error_px"
                ),
                "fast_face_count": len(fast_faces),
                "robust_exact_face_count": len(exact_faces),
                "face_set_equal": fast_faces == exact_faces,
                "face_jaccard": float(intersection / union) if union else 1.0,
                "fast_face_precision_against_exact": (
                    float(intersection / len(fast_faces)) if fast_faces else None
                ),
                "fast_face_recall_against_exact": (
                    float(intersection / len(exact_faces)) if exact_faces else None
                ),
                "fast_only_face_count": len(fast_faces - exact_faces),
                "robust_exact_only_face_count": len(exact_faces - fast_faces),
                "fast_requests_supersampling": bool(
                    fast_record.get("requests_supersampling", False)
                ),
                "fast_requests_exact_fallback": bool(
                    fast_record.get("requests_exact_fallback", False)
                ),
            }
        )
    return rows


def summarize(units: Sequence[dict[str, Any]], *, tolerance_px: float, seed: int,
              bootstrap_iterations: int) -> dict[str, Any]:
    timing_rows = [
        {
            "camera_id": unit["camera_id"],
            "fast_seconds": unit["fast"]["seconds"],
            "robust_exact_seconds": unit["robust_exact"]["seconds"],
        }
        for unit in units
    ]
    comparisons = [row for unit in units for row in unit["comparisons"]]
    fast_errors = [
        float(row["fast_roundtrip_max_error_px"])
        for row in comparisons
        if _finite(row.get("fast_roundtrip_max_error_px")) is not None
    ]
    exact_errors = [
        float(row["robust_exact_roundtrip_max_error_px"])
        for row in comparisons
        if _finite(row.get("robust_exact_roundtrip_max_error_px")) is not None
    ]
    fast_success = [row for row in comparisons if row["fast_status"] == "accepted"]
    exact_success = [
        row for row in comparisons if row["robust_exact_status"] == "accepted"
    ]
    comparable = [
        row
        for row in comparisons
        if row["fast_status"] == "accepted"
        and row["robust_exact_status"] == "accepted"
    ]
    speedup = _bootstrap_speedup(
        timing_rows, iterations=bootstrap_iterations, seed=seed
    )
    total_fast = sum(float(row["fast_seconds"]) for row in timing_rows)
    total_exact = sum(float(row["robust_exact_seconds"]) for row in timing_rows)
    return {
        "camera_count": len(units),
        "annotation_count": len(comparisons),
        "timing": {
            "fast_total_seconds": total_fast,
            "robust_exact_total_seconds": total_exact,
            "fast_annotations_per_second": (
                len(comparisons) / total_fast if total_fast > 0.0 else None
            ),
            "robust_exact_annotations_per_second": (
                len(comparisons) / total_exact if total_exact > 0.0 else None
            ),
            "fast_speedup_over_robust_exact": speedup,
            "fast_camera_seconds_median": _quantile(
                [float(row["fast_seconds"]) for row in timing_rows], 0.5
            ),
            "robust_exact_camera_seconds_median": _quantile(
                [float(row["robust_exact_seconds"]) for row in timing_rows], 0.5
            ),
        },
        "roundtrip": {
            "tolerance_px": tolerance_px,
            "fast": {
                "successful_annotations": len(fast_success),
                "median_px": _quantile(fast_errors, 0.5),
                "p95_px": _quantile(fast_errors, 0.95),
                "maximum_px": max(fast_errors, default=None),
                "above_tolerance_count": sum(value > tolerance_px for value in fast_errors),
            },
            "robust_exact": {
                "successful_annotations": len(exact_success),
                "median_px": _quantile(exact_errors, 0.5),
                "p95_px": _quantile(exact_errors, 0.95),
                "maximum_px": max(exact_errors, default=None),
                "above_tolerance_count": sum(value > tolerance_px for value in exact_errors),
            },
        },
        "conservatism": {
            "comparable_successful_annotations": len(comparable),
            "face_set_changed_count": sum(not row["face_set_equal"] for row in comparable),
            "face_set_changed_rate": _rate(
                sum(not row["face_set_equal"] for row in comparable), len(comparable)
            ),
            "face_jaccard_median": _quantile(
                [float(row["face_jaccard"]) for row in comparable], 0.5
            ),
            "fast_only_face_count": sum(
                int(row["fast_only_face_count"]) for row in comparable
            ),
            "robust_exact_only_face_count": sum(
                int(row["robust_exact_only_face_count"]) for row in comparable
            ),
            "fast_supersampling_request_count": sum(
                bool(row["fast_requests_supersampling"]) for row in comparisons
            ),
            "fast_exact_fallback_request_count": sum(
                bool(row["fast_requests_exact_fallback"]) for row in comparisons
            ),
            "interpretation": (
                "Face-set revisions and round-trip failures measure numerical "
                "conservatism, not independent 3D or cross-view accuracy."
            ),
        },
    }


def run_benchmark(
    configuration: LoadedConfiguration,
    *,
    output_root: Path,
    camera_limit: int,
    seed: int,
    bootstrap_iterations: int,
    progress: Callable[[str], None] = print,
) -> Path:
    progress(
        f"Loading {configuration.pipeline['project_id']} cameras and source annotations ..."
    )
    cameras = load_cameras(configuration.paths.camera_csv, configuration.paths.image_root)
    camera_map = {camera.camera_id.casefold(): camera for camera in cameras}
    labels = load_polygon_labels(
        configuration.paths.mapping_gt_root,
        {key: (value.width, value.height) for key, value in camera_map.items()},
        class_ids=(0,),
        label_enlargement_factor=1.0,
        skip_uncalibrated_camera_labels=(
            configuration.pipeline.get("uncalibrated_source_policy", "error")
            == "record_and_skip"
        ),
    )
    grouped: dict[str, list[Any]] = defaultdict(list)
    for label in labels:
        grouped[label.source_camera_id.casefold()].append(label)
    selected = _select_camera_ids(grouped, camera_limit=camera_limit, seed=seed)
    if not selected:
        raise RuntimeError("no calibrated source cameras were selected")

    progress("Opening the precomputed mesh and meshlet caches ...")
    mesh = MeshCache.open(
        _single_cache(configuration.paths.cache_root, "mesh_*", "mesh cache")
    )
    meshlets = MeshletCache.open(
        _single_cache(mesh.root, "meshlets_*", "meshlet cache")
    )
    source_config = dict(configuration.pipeline["source_surface"])
    source_config["benchmark_near_plane_m"] = float(
        configuration.pipeline["rendering"]["near_plane_m"]
    )
    source_config["benchmark_far_plane_m"] = float(
        configuration.pipeline["rendering"]["far_plane_m"]
    )
    fast_config = configuration.pipeline["fast_engine"]
    benchmark_identity = canonical_json_sha256(
        {
            "schema_version": SCHEMA_VERSION,
            "configuration_identity": configuration.identity,
            "mesh_sha256": mesh.mesh_sha256,
            "source_config": source_config,
            "fast_config": fast_config,
            "camera_limit": camera_limit,
            "seed": seed,
        }
    )
    output_root.mkdir(parents=True, exist_ok=True)
    unit_root = output_root / "camera_units"
    unit_root.mkdir(parents=True, exist_ok=True)

    progress("Initializing the fast ROI/meshlet renderer ...")
    fast_init_started = time.perf_counter()
    fast_renderer = MeshletGBufferRenderer(mesh, meshlets)
    fast_init_seconds = time.perf_counter() - fast_init_started
    progress("Warming the shared ROI renderer (excluded from timing) ...")
    gpu_information = dict(fast_renderer.ctx.info)
    units: list[dict[str, Any]] = []
    warmup: dict[str, float] = {}
    fallback_workers = ThreadPoolExecutor(
        max_workers=max(1, int(fast_config["cv_worker_count"]))
    )
    try:
        warm_camera = TrustedInputAlignment().align(camera_map[selected[0]]).camera
        warm_labels = grouped[selected[0]]
        warm_roi = union_roi(
            warm_labels, padding_px=int(fast_config["source_roi_padding_px"])
        )
        warm_started = time.perf_counter()
        warm_fast, _ = fast_renderer.render_roi(
            warm_camera,
            warm_roi,
            near=float(source_config["benchmark_near_plane_m"]),
            far=float(source_config["benchmark_far_plane_m"]),
            distortion_safety=float(fast_config["distortion_culling_safety"]),
        )
        warmup["fast_seconds"] = time.perf_counter() - warm_started
        del warm_fast
        gc.collect()

        for index, camera_key in enumerate(selected, start=1):
            camera = TrustedInputAlignment().align(camera_map[camera_key]).camera
            camera_labels = grouped[camera_key]
            unit_path = unit_root / f"{camera.camera_id}.json"
            if unit_path.is_file():
                cached_unit = json.loads(unit_path.read_text(encoding="utf-8"))
                if (
                    cached_unit.get("schema_version")
                    == "annotation_reprojection_projection_branch_camera_v1"
                    and cached_unit.get("benchmark_identity") == benchmark_identity
                    and cached_unit.get("camera_id") == camera.camera_id
                    and int(cached_unit.get("label_count", -1)) == len(camera_labels)
                ):
                    units.append(cached_unit)
                    progress(
                        f"[{index}/{len(selected)}] {camera.camera_id}: reused "
                        f"fast={cached_unit['fast']['seconds']:.3f}s "
                        f"robust={cached_unit['robust_exact']['seconds']:.3f}s "
                        f"labels={len(camera_labels)}"
                    )
                    continue
            if camera.image_path is None:
                raise RuntimeError(f"source image is unavailable: {camera.camera_id}")
            with Image.open(camera.image_path) as opened:
                image = np.asarray(opened.convert("RGB"))
            fast_result, fast_records = _fast_camera(
                camera=camera,
                labels=camera_labels,
                image=image,
                mesh=mesh,
                renderer=fast_renderer,
                source_config=source_config,
                fast_config=fast_config,
            )
            exact_result, exact_records = _robust_exact_camera(
                camera=camera,
                labels=camera_labels,
                mesh=mesh,
                source_config=source_config,
                fast_records=fast_records,
                fallback_workers=fallback_workers,
            )
            exact_result["seconds"] = (
                float(fast_result["seconds"])
                + float(exact_result["exact_refinement_seconds"])
            )
            comparisons = _comparison_rows(
                camera_id=camera.camera_id, fast=fast_records, exact=exact_records
            )
            unit = {
                "schema_version": "annotation_reprojection_projection_branch_camera_v1",
                "benchmark_identity": benchmark_identity,
                "project_id": configuration.pipeline["project_id"],
                "camera_id": camera.camera_id,
                "label_count": len(camera_labels),
                "execution_order": ["fast", "robust_exact_refinement"],
                "image_decode_excluded_from_timing": True,
                "fast": fast_result,
                "robust_exact": exact_result,
                "comparisons": comparisons,
            }
            atomic_write_json(unit_path, unit)
            units.append(unit)
            progress(
                f"[{index}/{len(selected)}] {camera.camera_id}: "
                f"fast={fast_result['seconds']:.3f}s "
                f"robust={exact_result['seconds']:.3f}s "
                f"labels={len(camera_labels)}"
            )
            del image, fast_records, exact_records
            gc.collect()
    finally:
        fallback_workers.shutdown(wait=True, cancel_futures=True)
        fast_renderer.release()

    summary = summarize(
        units,
        tolerance_px=float(source_config["maximum_roundtrip_error_px"]),
        seed=seed,
        bootstrap_iterations=bootstrap_iterations,
    )
    document = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "benchmark_identity": benchmark_identity,
        "scope": {
            "project_id": configuration.pipeline["project_id"],
            "source_camera_population": len(grouped),
            "source_annotation_population": len(labels),
            "selected_camera_ids": [camera_map[key].camera_id for key in selected],
            "selection": (
                "all_source_cameras"
                if len(selected) == len(grouped)
                else "seeded_simple_random_sample_without_replacement"
            ),
            "camera_limit": camera_limit,
            "random_seed": seed,
        },
        "branch_definitions": {
            "fast": (
                "Meshlet-culling ROI G-buffer plus implicit pixel/face/barycentric "
                "source evidence; production supersampling and exact fallback are "
                "intentionally excluded to expose the native fast branch."
            ),
            "robust_exact": (
                "The production uncertainty fallback, forced for every annotation: "
                "the fast ROI/G-buffer candidate evidence followed by continuous "
                "source-polygon clipping on every candidate mesh face."
            ),
            "downstream_robust_pipeline_is_not_an_alternative_projector": True,
        },
        "method": {
            "paired_by_camera_and_annotation": True,
            "robust_exact_includes_fast_candidate_discovery": True,
            "exact_refinement_forced_for_every_annotation": True,
            "shared_roi_renderer_included_in_both_branch_times": True,
            "legacy_full_frame_renderer_excluded": True,
            "renderer_shader_warmup_excluded": True,
            "image_decode_excluded": True,
            "mesh_cache_build_excluded": True,
            "renderer_initialization_seconds": {"shared_fast_roi": fast_init_seconds},
            "warmup_seconds": warmup,
            "bootstrap_iterations": bootstrap_iterations,
            "speedup_ci_resampling_unit": "source_camera",
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "gpu": gpu_information,
        },
        "input_identity": {
            "configuration_sha256": configuration.identity,
            "camera_csv_sha256": sha256_file(configuration.paths.camera_csv),
            "mesh_sha256": mesh.mesh_sha256,
        },
        "summary": summary,
        "camera_units": units,
    }
    output = output_root / "benchmark.json"
    atomic_write_json(output, document)
    return output


def aggregate_benchmarks(
    bridge_outputs: dict[str, Path],
    *,
    output_root: Path,
    seed: int,
    bootstrap_iterations: int,
) -> Path:
    documents = {
        bridge_id: json.loads(path.read_text(encoding="utf-8"))
        for bridge_id, path in bridge_outputs.items()
    }
    if not documents or any(
        document.get("schema_version") != SCHEMA_VERSION
        or document.get("status") != "complete"
        for document in documents.values()
    ):
        raise RuntimeError("all per-bridge benchmarks must be complete before aggregation")
    tolerances = {
        float(document["summary"]["roundtrip"]["tolerance_px"])
        for document in documents.values()
    }
    if len(tolerances) != 1:
        raise RuntimeError("per-bridge round-trip tolerances do not match")
    branch_definitions = next(iter(documents.values()))["branch_definitions"]
    if any(
        document["branch_definitions"] != branch_definitions
        for document in documents.values()
    ):
        raise RuntimeError("per-bridge benchmark branch definitions do not match")
    units = [
        unit
        for bridge_id in sorted(documents)
        for unit in documents[bridge_id]["camera_units"]
    ]
    summary = summarize(
        units,
        tolerance_px=tolerances.pop(),
        seed=seed,
        bootstrap_iterations=bootstrap_iterations,
    )
    benchmark_identity = canonical_json_sha256(
        {
            "schema_version": SUITE_SCHEMA_VERSION,
            "bridge_benchmark_identities": {
                bridge_id: document["benchmark_identity"]
                for bridge_id, document in sorted(documents.items())
            },
            "seed": seed,
            "bootstrap_iterations": bootstrap_iterations,
        }
    )
    document = {
        "schema_version": SUITE_SCHEMA_VERSION,
        "status": "complete",
        "benchmark_identity": benchmark_identity,
        "scope": {
            "bridge_ids": sorted(documents),
            "project_ids": [
                documents[bridge_id]["scope"]["project_id"]
                for bridge_id in sorted(documents)
            ],
            "bridge_count": len(documents),
            "source_camera_population": sum(
                int(value["scope"]["source_camera_population"])
                for value in documents.values()
            ),
            "source_annotation_population": sum(
                int(value["scope"]["source_annotation_population"])
                for value in documents.values()
            ),
            "selected_camera_count": len(units),
            "selection": (
                "all_source_cameras"
                if all(
                    value["scope"]["selection"] == "all_source_cameras"
                    for value in documents.values()
                )
                else "per_bridge_seeded_samples"
            ),
            "random_seed": seed,
        },
        "branch_definitions": branch_definitions,
        "method": {
            "paired_by_camera_and_annotation": True,
            "bridges_executed_sequentially": True,
            "robust_exact_includes_fast_candidate_discovery": True,
            "exact_refinement_forced_for_every_annotation": True,
            "shared_roi_renderer_included_in_both_branch_times": True,
            "legacy_full_frame_renderer_excluded": True,
            "renderer_shader_warmup_excluded": True,
            "image_decode_excluded": True,
            "mesh_cache_build_excluded": True,
            "bootstrap_iterations": bootstrap_iterations,
            "speedup_ci_resampling_unit": "source_camera",
            "camera_units_stored_in_per_bridge_documents": True,
        },
        "environment": next(iter(documents.values()))["environment"],
        "summary": summary,
        "bridges": {
            bridge_id: {
                "benchmark_path": bridge_outputs[bridge_id]
                .relative_to(output_root)
                .as_posix(),
                "benchmark_identity": documents[bridge_id]["benchmark_identity"],
                "scope": documents[bridge_id]["scope"],
                "summary": documents[bridge_id]["summary"],
            }
            for bridge_id in sorted(documents)
        },
    }
    output = output_root / "benchmark.json"
    atomic_write_json(output, document)
    return output


def build_parser() -> argparse.ArgumentParser:
    root = repository_root()
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark native fast 3D projection and robust exact refinement "
            "on identical cameras and annotations."
        )
    )
    parser.add_argument(
        "--bridges",
        nargs="+",
        choices=tuple(BRIDGE_CONFIGS),
        default=list(BRIDGE_CONFIGS),
        help="Bridges to run sequentially. Defaults to all training bridges.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "runs" / "ProjectionBranchBenchmarkBR01BR03Full",
    )
    parser.add_argument(
        "--camera-limit",
        type=int,
        default=0,
        help=(
            "Per-bridge camera limit. Zero benchmarks every calibrated source camera."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    root = repository_root()
    config_root = root / "configs" / "bridges"
    output_root = arguments.output_root.resolve(strict=False)
    bootstrap_iterations = max(100, int(arguments.bootstrap_iterations))
    bridge_outputs: dict[str, Path] = {}
    for bridge_id in arguments.bridges:
        paths_name, pipeline_name = BRIDGE_CONFIGS[bridge_id]
        print(f"=== {bridge_id} ===", flush=True)
        configuration = load_configuration(
            paths_file=config_root / paths_name,
            pipeline_file=config_root / pipeline_name,
        )
        bridge_outputs[bridge_id] = run_benchmark(
            configuration,
            output_root=output_root / bridge_id,
            camera_limit=max(0, int(arguments.camera_limit)),
            seed=int(arguments.seed),
            bootstrap_iterations=bootstrap_iterations,
            progress=lambda message: print(message, flush=True),
        )
    output = aggregate_benchmarks(
        bridge_outputs,
        output_root=output_root,
        seed=int(arguments.seed),
        bootstrap_iterations=bootstrap_iterations,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
