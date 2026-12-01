from __future__ import annotations

import threading
import hashlib
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from annotation_reprojection.camera import maximum_valid_normalized_radius
from annotation_reprojection.hashing import sha256_file

from .data import VISIBILITY_FILTER_KINDS, ViewerDataset
from .distortion import camera_rays_for_pixels, distort_normalized
from .qt_focus import DamageFocus, ReviewFocus, SurfaceFocus, face_normal
from .view_index import ViewIndex, load_aliases, source_regions_by_logical
from .data import PaintRegion
from .review_store import ReviewStore
from .review_history import ReviewCommand, ReviewHistory
from .reprojection_policy import (
    evaluate_fast_visibility, project_reprojection_policy,
    validate_reprojection_policy,
)
from .view_index import IndexedView


class _IndexSignals(QObject):
    ready = Signal(object)
    failed = Signal(str)
    progress = Signal(int, int, str)


class _IndexTask(QRunnable):
    def __init__(self, dataset: ViewerDataset, cancel: threading.Event) -> None:
        super().__init__()
        self.dataset = dataset
        self.cancel = cancel
        self.signals = _IndexSignals()

    def run(self) -> None:
        try:
            index = ViewIndex.open_or_build(
                self.dataset,
                cancel=self.cancel,
                progress=lambda current, total, item: self.signals.progress.emit(
                    current, total, item
                ),
            )
        except Exception as exc:
            if not self.cancel.is_set():
                self.signals.failed.emit(str(exc))
        else:
            if not self.cancel.is_set():
                self.signals.ready.emit(index)


class _ProjectionSignals(QObject):
    progress = Signal(str, str, int, int, str)
    ready = Signal(str, object)
    failed = Signal(str, str)
    finished = Signal()


class _ProjectionTask(QRunnable):
    def __init__(self, session: "ReviewSession", region_ids: tuple[str, ...], exhaustive: bool):
        super().__init__()
        self.session = session
        self.region_ids = region_ids
        self.exhaustive = exhaustive
        self.cancel = threading.Event()
        self.signals = _ProjectionSignals()

    def run(self) -> None:
        try:
            for region_id in self.region_ids:
                if self.cancel.is_set():
                    break
                try:
                    # Full reprojection imports the offline rendering and
                    # learnability stack (including SciPy/Numba).  Import it
                    # only when the reviewer explicitly starts such a job so
                    # opening an existing prediction review stays responsive.
                    from .review_projection import project_reviewer_damage

                    result = project_reviewer_damage(
                        self.session.dataset, region_id, exhaustive=self.exhaustive,
                        progress=lambda value, rid=region_id: self.signals.progress.emit(
                            rid, value.stage, value.current, value.total, value.item
                        ),
                        cancel=self.cancel.is_set,
                        policy=self.session.reprojection_policy,
                        existing_record=self.session.projection_record_with_restrictions(
                            region_id
                        ),
                        review_projection_records=self.session.review_store.projection_records(),
                    )
                except Exception as exc:
                    self.signals.failed.emit(region_id, str(exc))
                else:
                    self.signals.ready.emit(region_id, result)
        finally:
            self.signals.finished.emit()


class ReviewSession(QObject):
    datasetChanged = Signal(object)
    focusChanged = Signal(object)
    cameraChanged = Signal(str)
    indexChanged = Signal(object)
    indexProgress = Signal(int, int, str)
    statusChanged = Signal(str)
    layersChanged = Signal()
    requestOtherWindow = Signal(object)
    navigationChanged = Signal(int, int, str)
    reviewChanged = Signal()
    regionChanged = Signal(str)
    projectionProgress = Signal(str, str, int, int, str)
    projectionRunningChanged = Signal(bool)
    filtersChanged = Signal()
    labelMappingChanged = Signal()
    historyChanged = Signal(bool, bool, str, str)
    inspectionPoseRequested = Signal(str, object)
    reprojectionPolicyChanged = Signal(object)

    def __init__(self, dataset: ViewerDataset) -> None:
        super().__init__()
        self.dataset = dataset
        self.focus: ReviewFocus | None = None
        self.active_camera_id: str | None = None
        self.index: ViewIndex | None = None
        self.show_accepted = (
            dataset.projection_integrity == "verified_physical_injective_domain"
        )
        self.show_diagnostic = False
        self.highlight_active = True
        self.selected_only = False
        self.show_all_verified_labels = False
        self.show_final_labels = True
        self.show_source_annotations = True
        self.show_spatial_restrictions = False
        self.camera_marker_size = 5.0
        self.navigation_mode = "orbit"
        self.mesh_visual_mode = "grey"
        self.status_filters = {
            "accepted", "needs_review", "low_quality_source", "unreviewed"
        }
        self.filter_2d_visibility = dataset.review_mode != "prediction_inspection"
        self.minimum_surface_area_m2 = 0.0
        self.maximum_surface_area_m2: float | None = None
        self.minimum_prediction_confidence = 0.0
        self.maximum_prediction_confidence: float | None = None
        self.class_filters = {region.class_id for region in dataset.regions.values()}
        self._label_mapping: dict[int, dict[str, Any]] = {
            int(item["id"]): {
                "name": str(item.get("name", f"Class {int(item['id'])}")),
                "color_rgb": list(item.get("color_rgb", (128, 128, 128))),
                "export_replacement": None,
            }
            for item in dataset.class_catalog
        }
        self._aliases: dict[str, str] = {}
        self._source_groups: dict[str, tuple[str, ...]] = {}
        self._cancel = threading.Event()
        self._task: _IndexTask | None = None
        self._projection_task: _ProjectionTask | None = None
        self._projection_job_id: str | None = None
        self._surface_meshlets: tuple[np.ndarray, ...] | None = None
        self.history = ReviewHistory(limit=50)
        self._pending_creation_commands: dict[str, dict[str, Any]] = {}
        self._base_regions = dict(dataset.regions)
        review_root = dataset.review_root or (
            dataset.run_root.parent / f"{dataset.run_root.name}.a3review"
        )
        self.review_store = ReviewStore.open_or_create(
            review_root, run_root=dataset.run_root, mesh_sha256=dataset.mesh.mesh_sha256
        )
        self._project_reprojection_policy = project_reprojection_policy(dataset)
        stored_policy = self.review_store.document.get("reprojection_policy")
        self.reprojection_policy = (
            validate_reprojection_policy(stored_policy)
            if isinstance(stored_policy, dict) and stored_policy else
            dict(self._project_reprojection_policy)
        )
        self._load_added_regions()
        self._reset_derived()
        if dataset.review_mode == "prediction_inspection":
            logical_with_suppression = {
                str(key).split("::", 1)[0]
                for key in self.review_store.document.get(
                    "suppressed_observations", {}
                )
            }
            for logical in sorted(logical_with_suppression):
                self._refresh_prediction_surface(logical, emit=False)

    def _load_added_regions(self) -> None:
        active_added = {
            str(record["region_id"]): record for record in self.review_store.added_records()
        }
        for region_id in tuple(self.dataset.regions):
            if region_id.startswith("a3u_") and region_id not in active_added:
                self.dataset.regions.pop(region_id, None)
        for record in active_added.values():
            region_id = str(record["region_id"])
            polygon = np.asarray(record.get("normalized_vertices", []), dtype=np.float64)
            if polygon.shape != (len(polygon), 2) or len(polygon) < 3:
                continue
            accepted = np.asarray(record.get("accepted_face_ids", []), dtype=np.uint32)
            diagnostic = np.asarray(record.get("diagnostic_face_ids", []), dtype=np.uint32)
            center = np.asarray(record.get("center_local", [0.0, 0.0, 0.0]), dtype=np.float64)
            bounds = np.asarray(record.get("bounds_local", [center.tolist(), center.tolist()]), dtype=np.float64)
            self.dataset.regions[region_id] = PaintRegion(
                region_id=region_id,
                class_id=int(record.get("class_id", 0)),
                source_camera_id=str(record["source_camera_id"]),
                normalized_polygon=polygon,
                accepted_face_ids=accepted,
                status=str(record.get("status", "draft_pending_source_projection")),
                reason_codes=tuple(record.get("reason_codes", ())),
                source_roundtrip_max_error_px=record.get("source_roundtrip_max_error_px"),
                center_local=center,
                bounds_local=bounds,
                diagnostic_face_ids=diagnostic,
                source_metrics=dict(record.get("source_metrics", {})),
                source_clusters=tuple(record.get("source_clusters", ())),
                evidence_components=tuple(record.get("evidence_components", ())),
                source_projection_domain={
                    "policy": "physical_sensor_branch_with_injective_guard",
                    "origin": "reviewer_authored_source",
                },
                surface_appearance_samples=tuple(
                    dict(item) for item in record.get("surface_appearance_samples", ())
                    if isinstance(item, dict)
                ),
            )

    def _reset_derived(self) -> None:
        base_aliases = load_aliases(self.dataset)
        review_aliases = self.review_store.review_aliases()

        def resolve(value: str) -> str:
            seen: set[str] = set()
            while value in review_aliases and review_aliases[value] != value:
                if value in seen:
                    raise RuntimeError("cyclic reviewer damage aliases")
                seen.add(value)
                value = review_aliases[value]
            return value

        self._aliases = {}
        grouped: dict[str, list[str]] = {}
        for region_id in self.dataset.regions:
            base_logical = base_aliases.get(region_id, region_id)
            logical = resolve(base_logical)
            self._aliases[region_id] = logical
            self._aliases[base_logical] = logical
            grouped.setdefault(logical, []).append(region_id)
        for alias in review_aliases:
            self._aliases[alias] = resolve(alias)
        self._source_groups = {
            logical: tuple(values) for logical, values in grouped.items()
        }
        visibility: dict[str, list[dict[str, Any]]] = {}
        for record in self.dataset.final_visibility_records:
            raw = str(record.get("region_id", ""))
            logical = self.logical_region_id(raw)
            if logical not in self._source_groups:
                continue
            camera_id = str(record.get("camera_id", ""))
            kind = str(record.get("visibility_kind", ""))
            if camera_id and kind in VISIBILITY_FILTER_KINDS:
                visibility.setdefault(logical, []).append(dict(record))
        self._final_observations_by_logical = visibility

    def start_indexing(self) -> None:
        self._cancel.set()
        self._cancel = threading.Event()
        self.index = None
        task = _IndexTask(self.dataset, self._cancel)
        task.signals.ready.connect(self._index_ready, Qt.ConnectionType.QueuedConnection)
        task.signals.failed.connect(
            lambda message: self.statusChanged.emit(f"View index failed: {message}"),
            Qt.ConnectionType.QueuedConnection,
        )
        task.signals.progress.connect(
            self.indexProgress, Qt.ConnectionType.QueuedConnection
        )
        self._task = task
        QThreadPool.globalInstance().start(task)

    def _index_ready(self, index: ViewIndex) -> None:
        self.index = index
        self.indexChanged.emit(index)
        self.statusChanged.emit("Four-view index ready")

    def close(self) -> None:
        self._cancel.set()
        if self._projection_task is not None:
            self._projection_task.cancel.set()
        self.review_store.flush_manifest()
        self.dataset.assert_inputs_unchanged()

    def replace_dataset(self, dataset: ViewerDataset) -> None:
        old = self.dataset
        old.assert_inputs_unchanged()
        self._cancel.set()
        if self._projection_task is not None:
            self._projection_task.cancel.set()
            raise RuntimeError("wait for the reviewer projection job before loading another run")
        self.dataset = dataset
        self._base_regions = dict(dataset.regions)
        self.history.clear()
        self._pending_creation_commands.clear()
        self._emit_history()
        review_root = dataset.review_root or (
            dataset.run_root.parent / f"{dataset.run_root.name}.a3review"
        )
        self.review_store = ReviewStore.open_or_create(
            review_root, run_root=dataset.run_root, mesh_sha256=dataset.mesh.mesh_sha256
        )
        self._project_reprojection_policy = project_reprojection_policy(dataset)
        stored_policy = self.review_store.document.get("reprojection_policy")
        self.reprojection_policy = (
            validate_reprojection_policy(stored_policy)
            if isinstance(stored_policy, dict) and stored_policy else
            dict(self._project_reprojection_policy)
        )
        self._load_added_regions()
        self.show_accepted = (
            dataset.projection_integrity == "verified_physical_injective_domain"
        )
        self.focus = None
        self.active_camera_id = None
        self.index = None
        self.status_filters = {
            "accepted", "needs_review", "low_quality_source", "unreviewed"
        }
        self.filter_2d_visibility = dataset.review_mode != "prediction_inspection"
        self.minimum_surface_area_m2 = 0.0
        self.maximum_surface_area_m2 = None
        self.minimum_prediction_confidence = 0.0
        self.maximum_prediction_confidence = None
        self.class_filters = {region.class_id for region in dataset.regions.values()}
        for item in dataset.class_catalog:
            self._label_mapping.setdefault(int(item["id"]), {
                "name": str(item.get("name", f"Class {int(item['id'])}")),
                "color_rgb": list(item.get("color_rgb", (128, 128, 128))),
                "export_replacement": None,
            })
        self._reset_derived()
        if dataset.review_mode == "prediction_inspection":
            logical_with_suppression = {
                str(key).split("::", 1)[0]
                for key in self.review_store.document.get(
                    "suppressed_observations", {}
                )
            }
            for logical in sorted(logical_with_suppression):
                self._refresh_prediction_surface(logical, emit=False)
        self.datasetChanged.emit(dataset)
        self.filtersChanged.emit()
        self.focusChanged.emit(None)
        self.start_indexing()

    def project_policy(self) -> dict[str, Any]:
        import copy
        return copy.deepcopy(self._project_reprojection_policy)

    def set_reprojection_policy(self, policy: dict[str, Any]) -> None:
        if self._projection_task is not None:
            raise ValueError("wait for the running reprojection before changing policy")
        validated = validate_reprojection_policy(policy)
        if validated == self.reprojection_policy:
            return
        previous_order = self.all_damage_ids()
        pending = self._begin_review_command(
            "Change reprojection policy", (("reprojection_policy",),)
        )
        self.review_store.set_reprojection_policy(validated)
        self.reprojection_policy = validated
        self._finish_review_command(pending)
        self.reprojectionPolicyChanged.emit(dict(validated))
        self.reviewChanged.emit()
        # The interactive subset is metadata-only.  Apply it immediately to
        # canvases, the logical queue and GPU paint; never start a render job.
        self._filters_updated(previous_order)
        self.statusChanged.emit(
            "2D visibility thresholds applied from cached label metrics"
        )

    @staticmethod
    def _command_paths_for_status(logical: str) -> tuple[tuple[str, ...], ...]:
        return (
            ("damage_statuses", logical),
            ("damage_status_metadata", logical),
            ("rejected", "damages", logical),
        )

    def _focus_reference(self) -> dict[str, Any] | None:
        if isinstance(self.focus, DamageFocus):
            return {
                "kind": "damage", "logical_region_id": self.focus.logical_region_id,
                "source_region_id": self.focus.source_region_id,
            }
        if isinstance(self.focus, SurfaceFocus):
            return {
                "kind": "surface", "point_local": self.focus.point_local.tolist(),
                "face_id": int(self.focus.face_id),
                "anchor_camera_id": self.focus.anchor_camera_id,
                "anchor_normalized_pixel": self.focus.anchor_normalized_pixel,
            }
        return None

    def _restore_focus_reference(self, value: dict[str, Any] | None) -> None:
        if not value:
            self.focus = None
            self.focusChanged.emit(None)
            self._emit_navigation()
            return
        if value.get("kind") == "damage":
            source = str(value.get("source_region_id", ""))
            logical = str(value.get("logical_region_id", ""))
            if source not in self.dataset.regions:
                sources = self.source_region_ids(logical)
                source = sources[0] if sources and sources[0] in self.dataset.regions else ""
            if source and self.damage_matches_filters(self.logical_region_id(source)):
                self.focus_damage(source, activate_source_camera=False)
                return
        if value.get("kind") == "surface":
            point = np.asarray(value.get("point_local", ()), dtype=np.float64)
            if point.shape == (3,):
                self.focus_surface(
                    point, int(value.get("face_id", -1)),
                    anchor_camera_id=value.get("anchor_camera_id"),
                    anchor_normalized_pixel=(
                        tuple(value["anchor_normalized_pixel"])
                        if value.get("anchor_normalized_pixel") is not None else None
                    ),
                )
                return
        values = self.damage_ids()
        if values:
            self.focus_damage(self.source_region_ids(values[0])[0], activate_source_camera=False)
        else:
            self.focus = None; self.focusChanged.emit(None); self._emit_navigation()

    def _emit_history(self) -> None:
        pending_label = (
            str(next(reversed(self._pending_creation_commands.values()))["label"])
            if self._pending_creation_commands else ""
        )
        self.historyChanged.emit(
            self.history.can_undo or bool(self._pending_creation_commands),
            self.history.can_redo,
            pending_label or self.history.undo_label, self.history.redo_label,
        )

    def _begin_review_command(
        self, label: str, paths: Iterable[Iterable[str]],
    ) -> dict[str, Any]:
        return {
            "action_id": uuid.uuid4().hex, "label": label,
            "before_patch": self.review_store.snapshot_paths(paths),
            "focus_before": self._focus_reference(),
            "paths": tuple(tuple(value) for value in paths),
        }

    def _finish_review_command(self, pending: dict[str, Any]) -> ReviewCommand:
        command = ReviewCommand(
            action_id=str(pending["action_id"]), label=str(pending["label"]),
            before_patch=dict(pending["before_patch"]),
            after_patch=self.review_store.snapshot_paths(pending["paths"]),
            focus_before=pending.get("focus_before"),
            focus_after=self._focus_reference(),
        )
        self.history.push(command)
        self._emit_history()
        return command

    def _synchronize_review_state(self) -> None:
        # Base pipeline regions are immutable.  Reconstruct reviewer-created
        # regions from the materialized review state after an undo/redo patch.
        self.dataset.regions.clear()
        self.dataset.regions.update(self._base_regions)
        self._load_added_regions()
        self._reset_derived()
        prediction_surface_changed = False
        if self.dataset.review_mode == "prediction_inspection":
            logical_with_suppression = {
                str(key).split("::", 1)[0]
                for key in self.review_store.document.get(
                    "suppressed_observations", {}
                )
            }
            for logical in sorted(logical_with_suppression):
                self._refresh_prediction_surface(logical, emit=False)
            prediction_surface_changed = True
        stored_policy = self.review_store.document.get("reprojection_policy")
        self.reprojection_policy = (
            validate_reprojection_policy(stored_policy)
            if isinstance(stored_policy, dict) and stored_policy else
            dict(self._project_reprojection_policy)
        )
        self.reviewChanged.emit()
        if prediction_surface_changed:
            self.datasetChanged.emit(self.dataset)
        self.layersChanged.emit()
        self.regionChanged.emit("")
        self.filtersChanged.emit()
        self.reprojectionPolicyChanged.emit(dict(self.reprojection_policy))

    def undo(self) -> bool:
        if self._pending_creation_commands:
            # Finalize the newest provisional create so one Undo can cancel an
            # in-flight source/preview job and remove it atomically.
            region_id = next(reversed(self._pending_creation_commands))
            self.cancel_projection()
            pending = self._pending_creation_commands.pop(region_id)
            pending["paths"] = (("added_damages", region_id),)
            self._finish_review_command(pending)
        command = self.history.take_undo()
        if command is None:
            return False
        try:
            self.review_store.apply_state_patch(
                command.before_patch, action_id=command.action_id, direction="undo"
            )
            self._synchronize_review_state()
            self._restore_focus_reference(command.focus_before)
        except Exception:
            self.history.rollback_undo(command)
            self._emit_history()
            raise
        self._emit_history()
        self.statusChanged.emit(f"Undid: {command.label}")
        return True

    def redo(self) -> bool:
        command = self.history.take_redo()
        if command is None:
            return False
        try:
            self.review_store.apply_state_patch(
                command.after_patch, action_id=command.action_id, direction="redo"
            )
            self._synchronize_review_state()
            self._restore_focus_reference(command.focus_after)
        except Exception:
            self.history.rollback_redo(command)
            self._emit_history()
            raise
        self._emit_history()
        self.statusChanged.emit(f"Redid: {command.label}")
        return True

    def logical_region_id(self, source_region_id: str) -> str:
        return self._aliases.get(source_region_id, source_region_id)

    def source_region_ids(self, logical_region_id: str) -> tuple[str, ...]:
        return self._source_groups.get(logical_region_id, (logical_region_id,))

    def source_camera_ids(self, logical_region_id: str) -> tuple[str, ...]:
        if self.dataset.review_mode == "prediction_inspection":
            result = {
                str(item.get("source_camera_id", ""))
                for value in self.source_region_ids(logical_region_id)
                if value in self.dataset.regions
                for item in self.dataset.regions[value].contributing_observations
                if item.get("source_camera_id")
            }
            if result:
                return tuple(sorted(result))
        return tuple(sorted({
            self.dataset.regions[value].source_camera_id
            for value in self.source_region_ids(logical_region_id)
            if value in self.dataset.regions
        }))

    def logical_class_id(self, logical_region_id: str) -> int:
        values = {
            int(self.dataset.regions[value].class_id)
            for value in self.source_region_ids(logical_region_id)
            if value in self.dataset.regions
        }
        if not values:
            return 0
        if len(values) != 1:
            if self.dataset.analysis_mode == "surface_comparison":
                # A comparison instance deliberately groups differently
                # coloured GT-only, prediction-only, overlap and reference
                # surface layers.  Use the full-GT reference as its primary
                # navigation class while retaining per-layer paint colours.
                return 103 if 103 in values else min(values)
            raise ValueError(f"logical damage mixes source classes: {logical_region_id}")
        return next(iter(values))

    def logical_class_ids(self, logical_region_id: str) -> frozenset[int]:
        return frozenset(
            int(self.dataset.regions[value].class_id)
            for value in self.source_region_ids(self.logical_region_id(logical_region_id))
            if value in self.dataset.regions
        )

    def baseline_status(self, logical_region_id: str) -> str:
        priority = {
            "unreviewed": 0, "needs_review": 1,
            "low_quality_source": 2, "rejected": 3,
        }
        values = [
            self.dataset.baseline_statuses.get(value, "unreviewed")
            for value in self.source_region_ids(logical_region_id)
        ]
        return max(values or ["unreviewed"], key=priority.__getitem__)

    def baseline_status_provenance(self, logical_region_id: str) -> list[dict[str, Any]]:
        result = []
        for source in self.source_region_ids(logical_region_id):
            record = self.dataset.baseline_status_provenance.get(source)
            if record is not None:
                result.append({"source_region_id": source, **record})
        return result

    def quality_search_text(self, logical_region_id: str) -> str:
        records = [
            self.dataset.quality_diagnostics[value]
            for value in self.source_region_ids(logical_region_id)
            if value in self.dataset.quality_diagnostics
        ]
        return " ".join(
            [logical_region_id]
            + [
                str(value)
                for record in records
                for value in (
                    record.get("effective_instance_quality", ""),
                    record.get("source_observation_quality", ""),
                    record.get("geometry_confidence", ""),
                    " ".join(map(str, record.get("reason_codes", []))),
                    " ".join(map(str, record.get("reason_text", []))),
                )
            ]
        ).casefold()

    def status_details(self, logical_region_id: str) -> dict[str, Any]:
        logical = self.logical_region_id(logical_region_id)
        baseline = self.baseline_status(logical)
        override = self.review_store.status_override(logical)
        rejected = logical in self.review_store.rejected_damage_ids()
        baseline_provenance = self.baseline_status_provenance(logical)
        override_details = self.review_store.status_override_details(logical)
        rejected_details = self.review_store.document["rejected"]["damages"].get(
            logical, {}
        )
        quality_records = [
            self.dataset.quality_diagnostics[value]
            for value in self.source_region_ids(logical)
            if value in self.dataset.quality_diagnostics
        ]
        # In the effective-quality model, the historical LQ action describes
        # the source observation. It is not an instance-level override.
        source_quality_override = override == "low_quality_source" and bool(quality_records)
        if source_quality_override:
            override = None
        if rejected:
            reason = str(rejected_details.get("reason", "reviewer_rejected"))
            timestamp = rejected_details.get("rejected_utc")
        elif override is not None:
            reason = str((override_details or {}).get("reason", "reviewer_assignment"))
            timestamp = (override_details or {}).get("reviewed_utc")
        elif quality_records:
            reason = " ".join(
                str(text)
                for record in quality_records
                for text in record.get("reason_text", [])[:1]
            ) or "effective_quality_diagnostic_unavailable"
            timestamp = None
        else:
            assignments = sorted({
                str(item["assignment"])
                for record in baseline_provenance
                for item in record.get("source_assignments", [])
            })
            reason = "source_assignment:" + (
                ",".join(assignments) if assignments else "unavailable"
            )
            timestamp = None
        return {
            "logical_region_id": logical,
            "baseline_status": baseline,
            "reviewer_override": override,
            "effective_status": "rejected" if rejected else (override or baseline),
            "status_origin": (
                "rejected" if rejected else ("reviewer_override" if override else "source_assignment")
            ),
            "status_reason": reason,
            "status_timestamp_utc": timestamp,
            "baseline_provenance": baseline_provenance,
            "quality_diagnostics": quality_records,
            "source_quality_override_migrated": source_quality_override,
        }

    def review_status(self, logical_region_id: str) -> str:
        return str(self.status_details(logical_region_id)["effective_status"])

    def label_mapping(self) -> dict[int, dict[str, Any]]:
        return {int(key): dict(value) for key, value in self._label_mapping.items()}

    def set_label_mapping(self, mapping: dict[int, dict[str, Any]]) -> None:
        self._label_mapping = {int(key): dict(value) for key, value in mapping.items()}
        self.labelMappingChanged.emit()
        self.filtersChanged.emit()
        self.layersChanged.emit()

    def class_color(self, class_id: int) -> tuple[int, int, int]:
        values = self._label_mapping.get(int(class_id), {}).get("color_rgb", (128, 128, 128))
        return tuple(int(value) for value in values)

    def damage_matches_filters(self, logical_region_id: str) -> bool:
        logical = self.logical_region_id(logical_region_id)
        area = self.logical_surface_area_m2(logical)
        area_matches = (
            area is None
            or (
                area >= self.minimum_surface_area_m2
                and (
                    self.maximum_surface_area_m2 is None
                    or area <= self.maximum_surface_area_m2
                )
            )
        )
        confidence = self.logical_prediction_confidence(logical)
        confidence_matches = (
            confidence is None
            or (
                confidence >= self.minimum_prediction_confidence
                and (
                    self.maximum_prediction_confidence is None
                    or confidence <= self.maximum_prediction_confidence
                )
            )
        )
        return (
            self.review_status(logical) in self.status_filters
            and bool(self.logical_class_ids(logical) & self.class_filters)
            and area_matches
            and confidence_matches
            and (
                not self.filter_2d_visibility
                or self.logical_has_visible_observation(logical)
            )
        )

    def logical_surface_area_m2(self, logical_region_id: str) -> float | None:
        values = [
            self.dataset.regions[value].surface_area_m2
            for value in self.source_region_ids(self.logical_region_id(logical_region_id))
            if value in self.dataset.regions
            and self.dataset.regions[value].surface_area_m2 is not None
        ]
        if not values:
            return None
        # Ordinary logical aliases are separate immutable source paints and
        # cannot safely have their areas summed. Prediction proposals are one
        # already-unioned region, so max is exact for both cases.
        return max(float(value) for value in values)

    def logical_prediction_confidence(self, logical_region_id: str) -> float | None:
        """Best active connected-region score for reviewer workload filtering.

        A confident observation is enough to keep a proposal visible.  Camera
        support counts are deliberately excluded: they are geometric evidence,
        not model confidence.  Missing confidence fails open.
        """

        logical = self.logical_region_id(logical_region_id)
        values: list[float] = []
        for region_id in self.source_region_ids(logical):
            region = self.dataset.regions.get(region_id)
            if region is None:
                continue
            for item in region.contributing_observations:
                camera_id = str(item.get("source_camera_id", ""))
                if self.review_store.observation_suppressed(logical, camera_id):
                    continue
                value = item.get("prediction_confidence")
                if value is not None:
                    values.append(float(value))
            if not region.contributing_observations:
                value = region.source_metrics.get("prediction_confidence")
                if value is not None:
                    values.append(float(value))
        return max(values) if values else None

    def metric_area_distribution_m2(self) -> tuple[float, ...]:
        """Available logical 3D areas used by the area-filter histogram."""

        return tuple(
            value
            for logical in self.all_damage_ids()
            if (value := self.logical_surface_area_m2(logical)) is not None
        )

    def prediction_confidence_distribution(self) -> tuple[float, ...]:
        """Available active proposal scores used by the confidence histogram."""

        return tuple(
            value
            for logical in self.all_damage_ids()
            if (value := self.logical_prediction_confidence(logical)) is not None
        )

    def observation_inventory(self, logical_region_id: str) -> tuple[dict[str, Any], ...]:
        """Return all source/projected labels and their current visibility state."""
        logical = self.logical_region_id(logical_region_id)
        source_ids = set(self.source_region_ids(logical))
        target_restrictions: dict[str, list[dict[str, Any]]] = {}
        if self.show_spatial_restrictions:
            for proposal in getattr(self.dataset, "spatial_restrictions", ()):
                if (
                    proposal.get("observation_kind") == "projected_observation"
                    and str(proposal.get("region_id")) in source_ids
                ):
                    target_restrictions.setdefault(
                        str(proposal.get("camera_id", "")), []
                    ).append(proposal)
        decisions: dict[str, list[dict[str, Any]]] = {}
        for source in self.source_region_ids(logical):
            record = self.review_store.projection_record(source) or {}
            for item in record.get("candidate_evaluations", []):
                camera_id = str(item.get("camera_id", ""))
                if camera_id:
                    decisions.setdefault(camera_id, []).append(dict(item))
            for view in record.get("preview_views", []):
                camera_id = str(view.get("camera_id", ""))
                if camera_id and camera_id not in decisions:
                    decisions.setdefault(camera_id, []).append(dict(view))

        def fast_decision(
            metrics: dict[str, Any] | None, *, source_annotation: bool,
        ) -> tuple[bool, tuple[str, ...]]:
            passed, reasons, _checked = evaluate_fast_visibility(
                metrics, self.reprojection_policy,
                source_annotation=source_annotation,
            )
            return passed, reasons

        def reviewer_item_status(item: dict[str, Any]) -> str:
            decision = item.get("decision", {})
            return str(item.get(
                "status", decision.get("status", "unknown")
                if isinstance(decision, dict) else "unknown"
            ))

        def reviewer_item_metrics(item: dict[str, Any]) -> dict[str, Any]:
            value = item.get("geometry_metrics")
            if isinstance(value, dict):
                return value
            # Preview records from older reviewer sessions retained only the
            # two cheapest resolution values.
            return {
                key: item[key] for key in (
                    "visible_pixels", "transverse_width_p20_px",
                    "visible_fraction", "incidence_p10", "clipped_fraction",
                ) if item.get(key) is not None
            }

        result: list[dict[str, Any]] = []
        represented_cameras: set[str] = set()
        represented_sources: set[tuple[str, str]] = set()
        for index, raw in enumerate(self._final_observations_by_logical.get(logical, [])):
            camera_id = str(raw.get("camera_id", ""))
            kind = str(raw.get("visibility_kind", "unknown"))
            represented_cameras.add(camera_id)
            if kind == "source_annotation":
                represented_sources.add((str(raw.get("region_id", "")), camera_id))
            suppressed = self.review_store.observation_suppressed(logical, camera_id)
            # A reviewer reprojection supersedes imported target visibility for
            # the same damage/camera. Human-authored source labels remain valid.
            camera_decisions = decisions.get(camera_id, [])
            fast_pass, fast_reasons = fast_decision(
                raw.get("fast_visibility_metrics"),
                source_annotation=kind == "source_annotation",
            )
            if kind == "source_annotation":
                decision_pass = True
                decision_reason = "human_authored_source_annotation"
            elif camera_decisions:
                accepted_items = [
                    item for item in camera_decisions
                    if reviewer_item_status(item) == "accepted"
                ]
                accepted_fast = [
                    fast_decision(
                        reviewer_item_metrics(item), source_annotation=False
                    )
                    for item in accepted_items
                ]
                decision_pass = any(passed for passed, _reasons in accepted_fast)
                # The reviewer result supersedes the imported target mask and
                # therefore also supplies the authoritative fast metrics.
                fast_pass = True
                fast_reasons = next(
                    (reasons for passed, reasons in accepted_fast if not passed), ()
                ) if not decision_pass else ()
                decision_reason = (
                    "reviewer_reprojection_accepted" if decision_pass
                    else "reviewer_reprojection_filtered"
                )
            else:
                decision_pass = True
                decision_reason = "available_written_observation"
            visible = not suppressed and decision_pass and fast_pass
            if kind != "source_annotation" and camera_id in target_restrictions:
                # A spatial proposal is itself a reviewable observation.  It
                # must remain reachable even when the previous visibility
                # filter rejected the complete label it is intended to fix.
                visible = not suppressed
                proposal_states = {
                    (
                        self.spatial_restriction_decision(proposal) or {}
                    ).get("decision", "undecided")
                    for proposal in target_restrictions[camera_id]
                }
                decision_reason = "spatial_restriction_" + "+".join(
                    sorted(map(str, proposal_states))
                )
                fast_reasons = ()
            result.append({
                **raw,
                "observation_id": f"dataset:{index}:{camera_id}",
                "visible": bool(visible),
                "visibility_reason": (
                    "reviewer_suppressed" if suppressed else
                    fast_reasons[0] if fast_reasons else decision_reason
                ),
                "fast_visibility_reason_codes": list(fast_reasons),
            })

        for source in self.source_region_ids(logical):
            region = self.dataset.regions.get(source)
            if region is None:
                continue
            camera_id = region.source_camera_id
            if (source, camera_id) in represented_sources:
                continue
            suppressed = self.review_store.observation_suppressed(logical, camera_id)
            source_metrics = {
                "visible_pixels": region.source_metrics.get(
                    "source_mask_pixels", region.source_metrics.get("area_px")
                ),
                "transverse_width_p20_px": region.source_metrics.get(
                    "transverse_width_p20_px",
                    region.source_metrics.get("short_axis_px"),
                ),
            }
            fast_pass, fast_reasons = fast_decision(
                source_metrics, source_annotation=True
            )
            represented_cameras.add(camera_id)
            result.append({
                "observation_id": f"source:{source}:{camera_id}",
                "region_id": source, "camera_id": camera_id,
                "visibility_kind": "source_annotation",
                "assignment": "reviewer_or_checkpoint_source",
                "visible": not suppressed and fast_pass,
                "visibility_reason": (
                    "reviewer_suppressed" if suppressed
                    else fast_reasons[0] if fast_reasons
                    else "human_authored_source_annotation"
                ),
                "fast_visibility_metrics": {
                    key: value for key, value in source_metrics.items()
                    if value is not None
                },
                "fast_visibility_reason_codes": list(fast_reasons),
            })

        for camera_id, camera_decisions in sorted(decisions.items()):
            if camera_id in represented_cameras:
                continue
            suppressed = self.review_store.observation_suppressed(logical, camera_id)
            accepted_items = [
                item for item in camera_decisions
                if reviewer_item_status(item) == "accepted"
            ]
            accepted_results = [
                fast_decision(reviewer_item_metrics(item), source_annotation=False)
                for item in accepted_items
            ]
            visible = any(passed for passed, _reasons in accepted_results)
            reasons = next(
                (reason_values for passed, reason_values in accepted_results if not passed),
                (),
            )
            statuses = sorted({reviewer_item_status(item) for item in camera_decisions})
            result.append({
                "observation_id": f"reviewer:{logical}:{camera_id}",
                "region_id": logical, "camera_id": camera_id,
                "visibility_kind": "verified_projection",
                "assignment": "reviewer_projection",
                "decision_status": "accepted" if visible else "+".join(statuses),
                "visible": not suppressed and visible,
                "visibility_reason": (
                    "reviewer_suppressed" if suppressed
                    else reasons[0] if reasons
                    else "reviewer_reprojection_accepted" if visible
                    else f"reviewer_reprojection_{'+'.join(statuses)}"
                ),
                "fast_visibility_reason_codes": list(reasons),
            })
        for camera_id, proposals in sorted(target_restrictions.items()):
            if camera_id in represented_cameras:
                continue
            suppressed = self.review_store.observation_suppressed(logical, camera_id)
            states = {
                (self.spatial_restriction_decision(proposal) or {}).get(
                    "decision", "undecided"
                )
                for proposal in proposals
            }
            result.append({
                "observation_id": f"spatial:{logical}:{camera_id}",
                "region_id": logical, "camera_id": camera_id,
                "visibility_kind": "needs_review_projection",
                "assignment": "spatial_restriction_review",
                "decision_status": "+".join(sorted(map(str, states))),
                "visible": not suppressed,
                "visibility_reason": (
                    "reviewer_suppressed" if suppressed else
                    "spatial_restriction_" + "+".join(sorted(map(str, states)))
                ),
                "fast_visibility_reason_codes": [],
            })
        return tuple(result)

    def logical_has_visible_observation(self, logical_region_id: str) -> bool:
        return any(
            bool(item.get("visible"))
            for item in self.observation_inventory(logical_region_id)
        )

    def observation_is_visible(
        self, logical_region_id: str, camera_id: str, *, kind: str | None = None
    ) -> bool:
        logical = self.logical_region_id(logical_region_id)
        if self.review_store.observation_suppressed(logical, camera_id):
            return False
        if not self.filter_2d_visibility:
            return True
        values = [
            item for item in self.observation_inventory(logical_region_id)
            if item.get("camera_id") == camera_id
            and (kind is None or item.get("visibility_kind") == kind)
        ]
        # Candidate-store views not present in the final export were already
        # accepted by the selected run and remain visible unless suppressed.
        if not values:
            return True
        return any(bool(item.get("visible")) for item in values)

    def visibility_filter_summary(self) -> dict[str, int]:
        invisible = 0
        hidden_damages = 0
        total = 0
        for logical in self.all_damage_ids():
            observations = self.observation_inventory(logical)
            total += len(observations)
            invisible += sum(not bool(item.get("visible")) for item in observations)
            status_class_match = (
                self.review_status(logical) in self.status_filters
                and self.logical_class_id(logical) in self.class_filters
            )
            if status_class_match and observations and not any(
                bool(item.get("visible")) for item in observations
            ):
                hidden_damages += 1
        return {
            "hidden_damages": hidden_damages,
            "invisible_observations": invisible,
            "total_observations": total,
        }

    def all_damage_ids(self) -> tuple[str, ...]:
        ordered: list[str] = []
        seen: set[str] = set()
        for source_id in self.dataset.regions:
            logical = self.logical_region_id(source_id)
            if logical in seen:
                continue
            seen.add(logical); ordered.append(logical)
        return tuple(ordered)

    def filter_counts(self) -> dict[str, dict[Any, int]]:
        statuses = {value: 0 for value in (
            "accepted", "needs_review", "low_quality_source", "unreviewed", "rejected"
        )}
        classes = {int(value): 0 for value in self._label_mapping}
        for logical in self.all_damage_ids():
            statuses[self.review_status(logical)] += 1
            class_id = self.logical_class_id(logical)
            classes[class_id] = classes.get(class_id, 0)+1
        area_hidden = sum(
            1 for logical in self.all_damage_ids()
            if (
                (area := self.logical_surface_area_m2(logical)) is not None
                and (
                    area < self.minimum_surface_area_m2
                    or (
                        self.maximum_surface_area_m2 is not None
                        and area > self.maximum_surface_area_m2
                    )
                )
            )
        )
        area_unavailable = sum(
            self.logical_surface_area_m2(logical) is None
            for logical in self.all_damage_ids()
        )
        confidence_hidden = sum(
            1 for logical in self.all_damage_ids()
            if (
                (confidence := self.logical_prediction_confidence(logical)) is not None
                and (
                    confidence < self.minimum_prediction_confidence
                    or (
                        self.maximum_prediction_confidence is not None
                        and confidence > self.maximum_prediction_confidence
                    )
                )
            )
        )
        confidence_unavailable = sum(
            self.logical_prediction_confidence(logical) is None
            for logical in self.all_damage_ids()
        )
        return {
            "statuses": statuses, "classes": classes,
            "visibility": self.visibility_filter_summary(),
            "metric_area": {
                "hidden_damages": int(area_hidden),
                "unavailable_fail_open": int(area_unavailable),
                "minimum_m2": self.minimum_surface_area_m2,
                "maximum_m2": self.maximum_surface_area_m2,
            },
            "prediction_confidence": {
                "hidden_damages": int(confidence_hidden),
                "unavailable_fail_open": int(confidence_unavailable),
                "minimum": self.minimum_prediction_confidence,
                "maximum": self.maximum_prediction_confidence,
                "aggregation": "maximum_active_contributing_region_mean",
                "calibration": "raw_model_score_not_correctness_probability",
            },
        }

    def set_status_filter(self, status: str, enabled: bool) -> None:
        if status not in {"accepted", "needs_review", "low_quality_source", "unreviewed", "rejected"}:
            raise ValueError(f"unknown review status filter: {status}")
        previous_order = self.all_damage_ids()
        if enabled: self.status_filters.add(status)
        else: self.status_filters.discard(status)
        self._filters_updated(previous_order)

    def set_class_filter(self, class_id: int, enabled: bool) -> None:
        previous_order = self.all_damage_ids()
        if enabled: self.class_filters.add(int(class_id))
        else: self.class_filters.discard(int(class_id))
        self._filters_updated(previous_order)

    def set_2d_visibility_filter(self, enabled: bool) -> None:
        if self.dataset.review_mode == "prediction_inspection":
            enabled = False
        previous_order = self.all_damage_ids()
        self.filter_2d_visibility = bool(enabled)
        self._filters_updated(previous_order)

    def set_metric_area_filter(
        self, minimum_m2: float, maximum_m2: float | None
    ) -> None:
        minimum = max(0.0, float(minimum_m2))
        maximum = None if maximum_m2 is None or float(maximum_m2) <= 0 else float(maximum_m2)
        if maximum is not None and maximum < minimum:
            maximum = minimum
        previous_order = self.all_damage_ids()
        self.minimum_surface_area_m2 = minimum
        self.maximum_surface_area_m2 = maximum
        self._filters_updated(previous_order)

    def set_prediction_confidence_filter(
        self, minimum: float, maximum: float | None
    ) -> None:
        low = min(1.0, max(0.0, float(minimum)))
        high = None if maximum is None or float(maximum) <= 0 else min(
            1.0, max(0.0, float(maximum))
        )
        if high is not None and high < low:
            high = low
        previous_order = self.all_damage_ids()
        self.minimum_prediction_confidence = low
        self.maximum_prediction_confidence = high
        self._filters_updated(previous_order)

    def set_spatial_restrictions_visible(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self.show_spatial_restrictions:
            return
        self.show_spatial_restrictions = enabled
        self.layersChanged.emit()
        self.indexChanged.emit(self.index)

    def _filters_updated(self, previous_order: tuple[str, ...]) -> None:
        if isinstance(self.focus, DamageFocus) and not self.damage_matches_filters(
            self.focus.logical_region_id
        ):
            allowed = self.damage_ids()
            if allowed:
                try: position = previous_order.index(self.focus.logical_region_id)
                except ValueError: position = 0
                logical = min(
                    allowed, key=lambda value: (
                        (previous_order.index(value)-position) % max(1, len(previous_order)),
                        previous_order.index(value),
                    )
                )
                self.focus_damage(self.source_region_ids(logical)[0])
            else:
                self.focus = None; self.focusChanged.emit(None)
        self.filtersChanged.emit(); self.layersChanged.emit(); self._emit_navigation()

    def focus_damage(
        self,
        source_region_id: str,
        *,
        point_local: np.ndarray | None = None,
        face_id: int | None = None,
        status: str | None = None,
        activate_source_camera: bool = True,
    ) -> None:
        region = self.dataset.regions[source_region_id]
        logical = self.logical_region_id(source_region_id)
        if not self.damage_matches_filters(logical):
            self.statusChanged.emit(
                f"Damage {logical} is hidden by the active filters"
            )
            return
        if status is None:
            status = "accepted" if len(region.accepted_face_ids) else "diagnostic"
        if face_id is None:
            ids = region.accepted_face_ids if status == "accepted" else region.diagnostic_face_ids
            face_id = int(ids[0]) if len(ids) else -1
        if point_local is None:
            point_local = np.asarray(region.center_local, dtype=np.float64)
        self.focus = DamageFocus(
            logical_region_id=logical,
            source_region_id=source_region_id,
            evidence_status=status,
            point_local=np.asarray(point_local, dtype=np.float64),
            face_id=int(face_id),
        )
        self.focusChanged.emit(self.focus)
        if activate_source_camera:
            self.active_camera_id = region.source_camera_id
            self.cameraChanged.emit(self.active_camera_id)
        self._emit_navigation()

    def focus_surface(
        self, point_local: np.ndarray, face_id: int, *,
        anchor_camera_id: str | None = None,
        anchor_normalized_pixel: tuple[float, float] | None = None,
    ) -> None:
        self.focus = SurfaceFocus(
            point_local=np.asarray(point_local, dtype=np.float64),
            face_id=int(face_id),
            normal_local=face_normal(
                self.dataset.mesh.positions, self.dataset.mesh.faces, int(face_id)
            ),
            anchor_camera_id=anchor_camera_id,
            anchor_normalized_pixel=anchor_normalized_pixel,
        )
        self.focusChanged.emit(self.focus)

    def focus_surface_from_image(
        self, camera_id: str, normalized_pixel: tuple[float, float]
    ) -> SurfaceFocus | None:
        camera = self.dataset.corrected_camera(camera_id)
        point = np.asarray(normalized_pixel, dtype=np.float64)
        if point.shape != (2,) or not np.all(np.isfinite(point)) or np.any(point < 0) or np.any(point > 1):
            self.statusChanged.emit("Set Focus requires a point inside the image")
            return None
        try:
            direction = camera_rays_for_pixels(
                np.asarray([[point[0]*camera.width, point[1]*camera.height]]), camera
            )[0]
        except Exception as exc:
            self.statusChanged.emit(f"Set Focus failed in the physical distortion model: {exc}")
            return None
        camera_direction = camera.world_to_camera_rotation @ direction
        if camera_direction[2] <= 0:
            self.statusChanged.emit("Set Focus ray is outside the physical camera domain")
            return None
        ideal = camera_direction[:2]/camera_direction[2]
        if float(np.linalg.norm(ideal)) > maximum_valid_normalized_radius(camera)+1e-9:
            self.statusChanged.emit("Set Focus ray is outside the injective camera domain")
            return None
        origin = camera.center_world-self.dataset.mesh.origin_world
        centers, radii, offsets, counts, original_ids = self._meshlet_arrays()
        relative = np.asarray(centers, dtype=np.float64)-origin
        along = relative @ direction
        perpendicular2 = np.einsum("ij,ij->i", relative, relative)-along*along
        selected = np.flatnonzero(
            (perpendicular2 <= np.asarray(radii, dtype=np.float64)**2)
            & (along+np.asarray(radii, dtype=np.float64) >= 0.0)
        )
        if not len(selected):
            self.statusChanged.emit("Set Focus found no bridge mesh at this image point")
            return None
        face_ids = np.unique(np.concatenate([
            np.asarray(original_ids[int(offsets[index]):int(offsets[index])+int(counts[index])])
            for index in selected
        ])).astype(np.int64)
        triangles = np.asarray(
            self.dataset.mesh.positions[self.dataset.mesh.faces[face_ids]], dtype=np.float64
        )
        edge1, edge2 = triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]
        pvec = np.cross(np.broadcast_to(direction, edge2.shape), edge2)
        determinant = np.einsum("ij,ij->i", edge1, pvec)
        stable = np.abs(determinant) > 1e-12
        inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=stable)
        tvec = origin-triangles[:, 0]
        u = np.einsum("ij,ij->i", tvec, pvec)*inverse
        qvec = np.cross(tvec, edge1)
        v = np.einsum("j,ij->i", direction, qvec)*inverse
        distance = np.einsum("ij,ij->i", edge2, qvec)*inverse
        hits = stable & (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1.0+1e-8) & (distance > 1e-5)
        if not np.any(hits):
            self.statusChanged.emit("Set Focus ray missed the bridge mesh")
            return None
        hit_indices = np.flatnonzero(hits)
        nearest_local = int(hit_indices[np.argmin(distance[hits])])
        face_id = int(face_ids[nearest_local])
        point_local = origin+direction*float(distance[nearest_local])
        normalized = (float(point[0]), float(point[1]))
        self.focus_surface(
            point_local, face_id, anchor_camera_id=camera_id,
            anchor_normalized_pixel=normalized,
        )
        self.active_camera_id = camera_id
        # CameraChanged keeps the rest of the session synchronized.  The
        # inspection pose follows it and deliberately releases the exact
        # optical-axis lock while retaining the calibrated camera centre.
        self.cameraChanged.emit(camera_id)
        if hasattr(self, "inspectionPoseRequested"):
            self.inspectionPoseRequested.emit(camera_id, point_local.copy())
        self.statusChanged.emit(
            f"Surface focus set from {camera_id} at ({normalized[0]:.4f}, {normalized[1]:.4f})"
        )
        return self.focus if isinstance(self.focus, SurfaceFocus) else None

    def set_camera(self, camera_id: str) -> None:
        if camera_id not in self.dataset.cameras:
            return
        self.active_camera_id = camera_id
        self.cameraChanged.emit(camera_id)

    def search(self, query: str) -> str | None:
        needle = query.strip().casefold()
        if not needle:
            return None
        active = self.damage_ids()
        exact = [value for value in active if value.casefold() == needle]
        child_exact = [
            self.logical_region_id(value) for value in self.dataset.regions
            if value.casefold() == needle and self.logical_region_id(value) in active
        ]
        matches = exact or child_exact or sorted(value for value in active if needle in value.casefold())
        if not matches:
            return None
        source = self.source_region_ids(matches[0])[0]
        self.focus_damage(source)
        return matches[0]

    def activate_damage_id(self, value: str) -> str | None:
        """Activate an exact logical ID or exact source-child alias only."""
        needle = value.strip().casefold()
        if not needle:
            return None
        active = self.damage_ids()
        logical = next((item for item in active if item.casefold() == needle), None)
        if logical is None:
            source = next(
                (item for item in self.dataset.regions if item.casefold() == needle), None
            )
            candidate = self.logical_region_id(source) if source is not None else None
            logical = candidate if candidate in active else None
        if logical is None:
            return None
        self.focus_damage(self.source_region_ids(logical)[0])
        return logical

    def damage_ids(self) -> tuple[str, ...]:
        return tuple(
            logical for logical in self.all_damage_ids()
            if self.damage_matches_filters(logical)
        )

    def navigation_position(self) -> tuple[int, int, str]:
        values = self.damage_ids()
        if not isinstance(self.focus, DamageFocus):
            return 0, len(values), ""
        try:
            return values.index(self.focus.logical_region_id) + 1, len(values), self.focus.logical_region_id
        except ValueError:
            return 0, len(values), ""

    def _emit_navigation(self) -> None:
        self.navigationChanged.emit(*self.navigation_position())

    def navigate_damage(self, offset: int) -> str | None:
        values = self.damage_ids()
        if not values:
            return None
        position, _, _ = self.navigation_position()
        if position == 0:
            index = 0 if int(offset) >= 0 else len(values)-1
        else:
            index = min(len(values)-1, max(0, position-1+int(offset)))
        logical = values[index]
        source = self.source_region_ids(logical)[0]
        self.focus_damage(source)
        return logical

    def navigate_to_position(self, position: int) -> str | None:
        values = self.damage_ids()
        if not 1 <= int(position) <= len(values):
            return None
        logical = values[int(position)-1]
        self.focus_damage(self.source_region_ids(logical)[0])
        return logical

    def create_damage(self, camera_id: str, vertices: Iterable[Iterable[float]]) -> str:
        if self.dataset.projection_integrity != "verified_physical_injective_domain":
            raise ValueError(
                "new damage creation requires a physical injective-distortion run"
            )
        camera = self.dataset.cameras.get(camera_id)
        if camera is None or camera.image_path is None or not camera.calibrated:
            raise ValueError("new damage requires a calibrated camera image")
        polygon = np.asarray(list(vertices), dtype=np.float64)
        if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
            raise ValueError("new damage polygon requires at least three points")
        if len(polygon) > 64:
            raise ValueError("new damage polygon exceeds the 64-waypoint review limit")
        if not np.all(np.isfinite(polygon)) or np.any(polygon < 0.0) or np.any(polygon > 1.0):
            raise ValueError("new damage polygon leaves the image")
        from shapely.geometry import Polygon
        shape = Polygon(polygon)
        if not shape.is_valid or shape.area < 1e-8:
            raise ValueError("new damage polygon must be simple and non-empty")
        digest = hashlib.sha256(camera.image_path.read_bytes()).hexdigest()
        region_id = self.review_store.create_damage(
            camera_id=camera_id, normalized_vertices=polygon, image_sha256=digest
        )
        pending = {
            "action_id": uuid.uuid4().hex,
            "label": f"Create damage {region_id}",
            "before_patch": self.review_store.snapshot_entries([{
                "path": ["added_damages", region_id], "present": False,
            }]),
            "focus_before": self._focus_reference(),
            "paths": (("added_damages", region_id),),
        }
        self._pending_creation_commands[region_id] = pending
        self._emit_history()
        self.dataset.regions[region_id] = PaintRegion(
            region_id=region_id, source_camera_id=camera_id,
            class_id=0,
            normalized_polygon=polygon, accepted_face_ids=np.empty(0, np.uint32),
            status="draft_pending_source_projection", reason_codes=(),
            source_roundtrip_max_error_px=None, center_local=np.zeros(3),
            bounds_local=np.zeros((2, 3)), diagnostic_face_ids=np.empty(0, np.uint32),
            source_metrics={}, source_clusters=(), evidence_components=(),
            source_projection_domain={
                "policy": "physical_sensor_branch_with_injective_guard",
                "origin": "reviewer_authored_source",
            },
            surface_appearance_samples=(),
        )
        self._reset_derived()
        self.reviewChanged.emit()
        self.regionChanged.emit(region_id)
        self.focus_damage(region_id)
        return region_id

    def apply_region_projection(self, region_id: str, values: dict) -> None:
        previous_order = self.all_damage_ids()
        current = self.dataset.regions[region_id]
        accepted = np.asarray(values.get("accepted_face_ids", []), dtype=np.uint32)
        diagnostic = np.asarray(values.get("diagnostic_face_ids", []), dtype=np.uint32)
        center = np.asarray(values.get("center_local", current.center_local), dtype=np.float64)
        bounds = np.asarray(values.get("bounds_local", current.bounds_local), dtype=np.float64)
        self.dataset.regions[region_id] = PaintRegion(
            region_id=current.region_id, source_camera_id=current.source_camera_id,
            class_id=current.class_id,
            normalized_polygon=current.normalized_polygon, accepted_face_ids=accepted,
            status=str(values.get("status", "accepted")),
            reason_codes=tuple(values.get("reason_codes", ())),
            source_roundtrip_max_error_px=values.get("source_roundtrip_max_error_px"),
            center_local=center, bounds_local=bounds, diagnostic_face_ids=diagnostic,
            source_metrics=dict(values.get("source_metrics", {})),
            source_clusters=tuple(values.get("source_clusters", ())),
            evidence_components=tuple(values.get("evidence_components", ())),
            source_projection_domain=current.source_projection_domain,
            surface_appearance_samples=tuple(
                dict(item) for item in values.get(
                    "surface_appearance_samples", current.surface_appearance_samples
                )
            ),
        )
        serializable = {
            **values,
            "accepted_face_ids": accepted.astype(int).tolist(),
            "diagnostic_face_ids": diagnostic.astype(int).tolist(),
            "center_local": center.tolist(), "bounds_local": bounds.tolist(),
        }
        paths = (
            (("added_damages", region_id),)
            if region_id in self.review_store.document["added_damages"]
            else (("projection_overrides", region_id),)
        )
        pending = self._pending_creation_commands.pop(region_id, None)
        if pending is None:
            pending = self._begin_review_command(
                f"Reproject damage {region_id}", paths
            )
        self.review_store.update_projection(region_id, **serializable)
        self.reviewChanged.emit(); self.regionChanged.emit(region_id)
        self._filters_updated(previous_order)
        self.focus_damage(region_id)
        pending["paths"] = paths
        self._finish_review_command(pending)

    def suppress_observation(self, logical_region_id: str, camera_id: str, *, reason: str) -> None:
        previous_order = self.all_damage_ids()
        key = f"{logical_region_id}::{camera_id}"
        pending = self._begin_review_command(
            f"Delete reprojection {camera_id}",
            (("suppressed_observations", key), ("rejected", "observations", key)),
        )
        self.review_store.suppress_observation(logical_region_id, camera_id, reason=reason)
        if self.dataset.review_mode == "prediction_inspection":
            self._refresh_prediction_surface(logical_region_id)
        self.reviewChanged.emit(); self.indexChanged.emit(self.index)
        self._filters_updated(previous_order)
        self._finish_review_command(pending)

    def restore_observation(self, logical_region_id: str, camera_id: str) -> None:
        previous_order = self.all_damage_ids()
        key = f"{logical_region_id}::{camera_id}"
        pending = self._begin_review_command(
            f"Restore prediction evidence {camera_id}",
            (("suppressed_observations", key), ("rejected", "observations", key)),
        )
        self.review_store.restore_observation(logical_region_id, camera_id)
        if self.dataset.review_mode == "prediction_inspection":
            self._refresh_prediction_surface(logical_region_id)
        self.reviewChanged.emit(); self.indexChanged.emit(self.index)
        self._filters_updated(previous_order)
        self._finish_review_command(pending)

    def _refresh_prediction_surface(
        self, logical_region_id: str, *, emit: bool = True
    ) -> None:
        """Re-union active immutable contributors after suppress/restore."""

        from annotation_reprojection.prediction_surface import (
            CELL_DTYPE, surface_cell_area_m2, surface_cell_triangles,
        )

        logical = self.logical_region_id(logical_region_id)
        archives: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
        changed = False
        for region_id in self.source_region_ids(logical):
            region = self.dataset.regions.get(region_id)
            if region is None or not region.contributing_observations:
                continue
            parts: list[np.ndarray] = []
            for contributor in region.contributing_observations:
                camera_id = str(contributor.get("source_camera_id", ""))
                if self.review_store.observation_suppressed(logical, camera_id):
                    continue
                relative = contributor.get("surface_cells_file")
                if not relative:
                    continue
                path = (self.dataset.run_root / str(relative)).resolve(strict=True)
                if path not in archives:
                    if sha256_file(path) != str(contributor.get("surface_cells_sha256")):
                        raise ValueError(
                            f"prediction contributor checkpoint changed: {path}"
                        )
                    with np.load(path, allow_pickle=False) as archive:
                        archives[path] = (
                            np.asarray(archive["cells"], dtype=CELL_DTYPE),
                            np.asarray(archive["component_offsets"], dtype=np.uint64),
                        )
                cells, _offsets = archives[path]
                start = int(contributor.get("surface_cell_start", 0))
                count = int(contributor.get("surface_cell_count", 0))
                parts.append(cells[start:start+count])
            cells = (
                np.unique(np.concatenate(parts))
                if parts else np.empty(0, dtype=CELL_DTYPE)
            )
            triangles = surface_cell_triangles(self.dataset.mesh, cells)  # type: ignore[arg-type]
            if len(triangles):
                bounds = np.asarray(
                    [triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))],
                    dtype=np.float64,
                )
                center = bounds.mean(axis=0)
            else:
                bounds = np.asarray(region.bounds_local, dtype=np.float64)
                center = np.asarray(region.center_local, dtype=np.float64)
            self.dataset.regions[region_id] = replace(
                region,
                accepted_face_ids=np.unique(cells["face_id"]).astype(np.uint32),
                center_local=center, bounds_local=bounds,
                surface_area_m2=surface_cell_area_m2(
                    self.dataset.mesh, cells  # type: ignore[arg-type]
                ),
                surface_cell_triangles_local=triangles,
                surface_cell_face_ids=np.asarray(cells["face_id"], dtype=np.uint32),
            )
            changed = True
        if changed and emit:
            self.datasetChanged.emit(self.dataset)

    def reject_damage(self, logical_region_id: str, *, reason: str) -> None:
        logical = self.logical_region_id(logical_region_id)
        pending = self._begin_review_command(
            f"Reject damage {logical}", self._command_paths_for_status(logical)
        )
        previous_order = self.all_damage_ids()
        self.review_store.reject_damage(logical, reason=reason)
        self.reviewChanged.emit()
        self._filters_updated(previous_order)
        self._finish_review_command(pending)

    def set_review_status(self, logical_region_id: str, status: str) -> None:
        logical = self.logical_region_id(logical_region_id)
        if status in {
            "accepted", "needs_review", "low_quality_source", "unreviewed", "rejected"
        } and self.review_status(logical) == status and status != "unreviewed":
            status = "unreviewed"
        pending = self._begin_review_command(
            f"Set {logical} to {status.replace('_', ' ')}",
            self._command_paths_for_status(logical),
        )
        previous_order = self.all_damage_ids()
        rejected = logical in self.review_store.rejected_damage_ids()
        if status == "rejected":
            if not rejected:
                self.review_store.reject_damage(logical, reason="reviewer_status_assignment")
        elif status == "restore_previous":
            if rejected:
                self.review_store.restore_damage(logical)
        else:
            if rejected:
                self.review_store.restore_damage(logical)
            if status == "source_default":
                self.review_store.clear_damage_status(logical)
            else:
                self.review_store.set_damage_status(logical, status)
        self.reviewChanged.emit()
        self._filters_updated(previous_order)
        self._finish_review_command(pending)

    def _accepted_faces_for_logical(self, logical_region_id: str) -> np.ndarray:
        values = [
            np.asarray(self.dataset.regions[source].accepted_face_ids, dtype=np.int64)
            for source in self.source_region_ids(logical_region_id)
            if source in self.dataset.regions
            and len(self.dataset.regions[source].accepted_face_ids)
        ]
        return np.unique(np.concatenate(values)) if values else np.empty(0, np.int64)

    def merge_damages(self, first_id: str, second_id: str) -> str:
        """Manually merge two damages only after exact mesh connectivity succeeds."""
        first = self.logical_region_id(first_id)
        second = self.logical_region_id(second_id)
        if first == second:
            raise ValueError("the two damages are already in the same logical group")
        active = set(self.damage_ids())
        if first not in active or second not in active:
            raise ValueError("both damages must be active")
        if self.logical_class_id(first) != self.logical_class_id(second):
            raise ValueError("damages with different source classes cannot be merged")
        first_faces = self._accepted_faces_for_logical(first)
        second_faces = self._accepted_faces_for_logical(second)
        shared_faces = np.intersect1d(first_faces, second_faces, assume_unique=True)
        relation: dict[str, Any]
        if len(shared_faces):
            relation = {
                "kind": "exact_shared_accepted_face",
                "shared_face_count": int(len(shared_faces)),
            }
        else:
            mesh_faces = np.asarray(self.dataset.mesh.faces, dtype=np.int64)

            def edges(face_ids: np.ndarray) -> set[tuple[int, int]]:
                result: set[tuple[int, int]] = set()
                for triangle in mesh_faces[face_ids]:
                    a, b, c = map(int, triangle)
                    result.update((tuple(sorted(pair)) for pair in ((a, b), (b, c), (c, a))))
                return result

            shared_edges = edges(first_faces).intersection(edges(second_faces))
            if not shared_edges:
                raise ValueError(
                    "Damages are not connected by an accepted face or a real shared mesh edge"
                )
            relation = {
                "kind": "exact_shared_mesh_edge",
                "shared_edge_count": int(len(shared_edges)),
            }
        canonical = min(first, second)
        members = sorted({first, second})
        pending = (
            self._begin_review_command(
                f"Merge {first} and {second}",
                (
                    ("review_aliases",), ("merges",),
                    ("superseded_damages",),
                    ("damage_statuses", canonical),
                    ("damage_status_metadata", canonical),
                ),
            )
            if hasattr(self, "_begin_review_command") else None
        )
        self.review_store.merge_damages(
            canonical_id=canonical, member_ids=members, relation=relation
        )
        self._reset_derived()
        self.reviewChanged.emit()
        self.regionChanged.emit(canonical)
        self.focus_damage(self.source_region_ids(canonical)[0])
        self.statusChanged.emit(
            f"Merged {first} and {second} as {canonical} ({relation['kind']})"
        )
        if pending is not None:
            self._finish_review_command(pending)
        return canonical

    def accepted_region_ids(self) -> tuple[str, ...]:
        if not self.show_accepted:
            return ()
        values = tuple(
            value for value, region in self.dataset.regions.items()
            if len(region.accepted_face_ids)
            and self.damage_matches_filters(self.logical_region_id(value))
        )
        if self.selected_only and isinstance(self.focus, DamageFocus):
            selected = set(self.source_region_ids(self.focus.logical_region_id))
            return tuple(value for value in values if value in selected)
        return values

    def diagnostic_region_ids(self) -> tuple[str, ...]:
        if not self.show_diagnostic:
            return ()
        values = tuple(
            value for value, region in self.dataset.regions.items()
            if len(region.diagnostic_face_ids)
            and self.damage_matches_filters(self.logical_region_id(value))
        )
        if self.selected_only and isinstance(self.focus, DamageFocus):
            selected = set(self.source_region_ids(self.focus.logical_region_id))
            return tuple(value for value in values if value in selected)
        return values

    def alternate_views(self, logical_region_id: str, *, limit: int = 3):
        if self.dataset.review_mode == "prediction_inspection":
            return ()
        logical = self.logical_region_id(logical_region_id)
        sources = self.source_region_ids(logical)
        excluded = set(self.source_camera_ids(logical))
        by_camera: dict[str, IndexedView] = {}
        evaluated_cameras: set[str] = set()
        for source_id in sources:
            projection_record = self.review_store.projection_record(source_id) or {}
            evaluated_cameras.update(
                str(item.get("camera_id", ""))
                for item in projection_record.get("candidate_evaluations", [])
                if item.get("camera_id")
            )
            for item in projection_record.get("preview_views", []):
                camera_id = str(item["camera_id"])
                if camera_id in excluded or self.review_store.observation_suppressed(logical, camera_id):
                    continue
                if not self.observation_is_visible(logical, camera_id):
                    continue
                candidate = IndexedView(
                    logical_region_id=logical, camera_id=camera_id,
                    score=float(item.get("score", 0.0)),
                    visible_pixels=float(item.get("visible_pixels", 0.0)),
                    short_axis_px=float(item.get("short_axis_px", 0.0)), final=False,
                    vectors=tuple(tuple(tuple(map(float, point)) for point in contour)
                                  for contour in item.get("vectors", [])),
                    masks=tuple(item.get("masks", ())),
                    written=False, visibility_kinds=("verified_projection",),
                    assignment_roles=("reviewer_projection",),
                )
                previous = by_camera.get(camera_id)
                if previous is None or candidate.score > previous.score:
                    by_camera[camera_id] = candidate
        if self.index is not None:
            # Query the canonical and each child because a reviewer merge is an
            # overlay over an immutable base view index.
            for query_id in dict.fromkeys((logical, *sources)):
                for candidate in self.index.best_views(
                    query_id, excluded_camera_ids=excluded,
                    # The SQL query is already region-scoped.  Keep every
                    # indexed camera until restriction proposals have been
                    # prioritized; a low-score mixed-quality view must not be
                    # hidden behind the normal top-K suggestion cutoff.
                    limit=max(limit * 4, len(self.dataset.cameras)),
                ):
                    if self.review_store.observation_suppressed(logical, candidate.camera_id):
                        continue
                    restriction_proposals = (
                        self.spatial_restriction_proposals(logical, candidate.camera_id)
                        if self.show_spatial_restrictions else ()
                    )
                    if (
                        self.filter_2d_visibility
                        and candidate.camera_id in evaluated_cameras
                        and not restriction_proposals
                    ):
                        # The reviewer decision supersedes this immutable base
                        # vector; accepted replacements were inserted above.
                        continue
                    if (
                        not restriction_proposals
                        and not self.observation_is_visible(logical, candidate.camera_id)
                    ):
                        continue
                    previous = by_camera.get(candidate.camera_id)
                    if previous is None or (
                        candidate.final, candidate.score, candidate.visible_pixels
                    ) > (previous.final, previous.score, previous.visible_pixels):
                        by_camera[candidate.camera_id] = candidate
        ordered = sorted(
            by_camera.values(),
            key=lambda value: (
                not bool(
                    self.spatial_restriction_proposals(logical_region_id, value.camera_id)
                    if self.show_spatial_restrictions else ()
                ),
                not (
                    self.show_spatial_restrictions
                    and value.camera_id == self.active_camera_id
                    and bool(self.spatial_restriction_proposals(
                        logical_region_id, value.camera_id
                    ))
                ),
                not value.final,
                "needs_review_projection" in value.visibility_kinds,
                -value.score, -value.visible_pixels,
                -value.short_axis_px, value.camera_id,
            ),
        )
        return tuple(ordered[:limit])

    def spatial_restriction_proposals(
        self, logical_region_id: str, camera_id: str
    ) -> tuple[dict[str, Any], ...]:
        logical = self.logical_region_id(logical_region_id)
        return self.dataset.spatial_restriction_proposals(
            self.source_region_ids(logical), camera_id
        )

    def spatial_restriction_decision(
        self, proposal: dict[str, Any]
    ) -> dict[str, Any] | None:
        return self.review_store.restriction_decision(str(proposal["proposal_id"]))

    def spatial_restriction_proposals_for_damage(
        self, logical_region_id: str
    ) -> tuple[dict[str, Any], ...]:
        logical = self.logical_region_id(logical_region_id)
        sources = set(self.source_region_ids(logical))
        values = [
            dict(item) for item in getattr(self.dataset, "spatial_restrictions", ())
            if str(item.get("region_id")) in sources
        ]
        for source in sorted(sources):
            proposal = self.dataset.source_spatial_restriction(source)
            if proposal is not None:
                values.append(proposal)
        return tuple(sorted(
            {str(item["proposal_id"]): item for item in values}.values(),
            key=lambda item: (
                str(item.get("camera_id", "")), str(item.get("region_id", "")),
                -1 if item.get("component_id") is None else int(item["component_id"]),
            ),
        ))

    @staticmethod
    def _validate_restriction_application(proposals: Iterable[dict[str, Any]]) -> None:
        if any(
            item.get("observation_kind") == "source_annotation"
            and not item.get("source_projection_compatible")
            for item in proposals
        ):
            raise ValueError(
                "a GT restriction cannot be applied until it has one valid smooth component"
            )

    def _apply_spatial_restrictions(
        self, logical: str, proposals: tuple[dict[str, Any], ...], *, label: str
    ) -> int:
        if not proposals:
            raise ValueError("this damage has no unapplied spatial restriction proposal")
        self._validate_restriction_application(proposals)
        paths = tuple(
            ("observation_restrictions", str(item["proposal_id"])) for item in proposals
        )
        pending = self._begin_review_command(label, paths)
        for proposal in proposals:
            self.review_store.decide_observation_restriction(
                proposal, decision="apply", logical_region_id=logical
            )
        self.reviewChanged.emit()
        self.layersChanged.emit()
        self.indexChanged.emit(self.index)
        self._finish_review_command(pending)
        return len(proposals)

    def decide_spatial_restriction(
        self, logical_region_id: str, camera_id: str, decision: str
    ) -> int:
        logical = self.logical_region_id(logical_region_id)
        proposals = self.spatial_restriction_proposals(logical, camera_id)
        if not proposals:
            raise ValueError("this damage and image have no spatial restriction proposal")
        if decision != "apply":
            raise ValueError("restrictions are opt-in; only explicit apply is supported")
        count = self._apply_spatial_restrictions(
            logical, proposals,
            label="Apply suggested label restriction to selected image",
        )
        self.statusChanged.emit(
            f"Applied {count} restriction proposal(s) in {camera_id}; "
            "Undo restores the complete label."
        )
        return count

    def apply_all_spatial_restrictions(self, logical_region_id: str) -> int:
        logical = self.logical_region_id(logical_region_id)
        proposals = tuple(
            item for item in self.spatial_restriction_proposals_for_damage(logical)
            if (self.spatial_restriction_decision(item) or {}).get("decision") != "apply"
        )
        count = self._apply_spatial_restrictions(
            logical, proposals,
            label="Apply all suggested label restrictions for damage",
        )
        self.statusChanged.emit(
            f"Applied {count} restriction proposal(s) across this damage; "
            "Undo reverts the entire action."
        )
        return count

    def projection_record_with_restrictions(self, region_id: str) -> dict[str, Any] | None:
        record = self.review_store.projection_record(region_id) or {}
        source_decisions = [
            item for item in self.review_store.restriction_decisions()
            if item.get("decision") == "apply"
            and item.get("observation_kind") == "source_annotation"
            and str(item.get("region_id")) == str(region_id)
        ]
        if source_decisions:
            selected = max(source_decisions, key=lambda item: str(item.get("decided_utc", "")))
            record = dict(record)
            record["source_restriction"] = selected
        return record or None

    @staticmethod
    def _union_review_polygons(polygons: list[list[list[float]]]) -> tuple[list[list[list[float]]], bool]:
        """Union components for one canonical damage/camera label key."""
        from shapely.geometry import MultiPolygon, Polygon
        from shapely.ops import unary_union

        shapes = []
        for vertices in polygons:
            shape = Polygon(vertices)
            if not shape.is_valid:
                shape = shape.buffer(0)
            if not shape.is_empty and shape.area > 1e-12:
                shapes.append(shape)
        if not shapes:
            return [], False
        merged = unary_union(shapes)
        values = list(merged.geoms) if isinstance(merged, MultiPolygon) else [merged]
        components: list[list[list[float]]] = []
        has_holes = False
        for shape in sorted(values, key=lambda item: (-item.area, item.bounds)):
            if not isinstance(shape, Polygon) or shape.is_empty:
                continue
            has_holes = has_holes or bool(shape.interiors)
            coordinates = [
                [round(float(x), 6), round(float(y), 6)]
                for x, y in list(shape.exterior.coords)[:-1]
            ]
            if len(coordinates) >= 3:
                components.append(coordinates)
        return components, has_holes

    def _canonical_label_plan(self) -> dict[str, Any]:
        """Build a duplicate-safe label plan without writing training labels."""
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        rejected = self.review_store.rejected_damage_ids()
        restriction_records = (
            self.review_store.restriction_decisions()
            if hasattr(self.review_store, "restriction_decisions") else ()
        )
        restrictions: dict[tuple[str, str, Any, str], dict[str, Any]] = {}
        for item in sorted(
            restriction_records, key=lambda value: str(value.get("decided_utc", ""))
        ):
            restrictions[(
                str(item.get("region_id")), str(item.get("camera_id")),
                item.get("component_id"), str(item.get("observation_kind")),
            )] = item
        physical_overrides = {
            (
                str(item.get("region_id")), str(item.get("camera_id")),
                item.get("component_id"),
            ): item
            for item in getattr(self.dataset, "spatial_physical_overrides", ())
        }
        consumed_restrictions: set[str] = set()

        def add(
            region_id: str, camera_id: str, vertices: Iterable[Iterable[float]], origin: str,
            *, restriction_id: str | None = None,
        ) -> None:
            logical = self.logical_region_id(region_id)
            if logical in rejected or self.review_store.observation_suppressed(logical, camera_id):
                return
            points = [[float(x), float(y)] for x, y in vertices]
            if len(points) < 3:
                return
            record = grouped.setdefault((logical, camera_id), {
                "polygons": [], "origins": set(), "source_region_ids": set(),
                "restriction_proposal_ids": set(),
            })
            record["polygons"].append(points)
            record["origins"].add(origin)
            record["source_region_ids"].add(region_id)
            if restriction_id:
                record["restriction_proposal_ids"].add(restriction_id)

        # Every human source annotation remains represented, with merged
        # annotations sharing one canonical damage/camera key.
        for region_id, region in self.dataset.regions.items():
            restriction = restrictions.get(
                (region_id, region.source_camera_id, None, "source_annotation")
            )
            if restriction and restriction.get("decision") == "apply":
                for component in restriction.get("normalized_components", []):
                    add(
                        region_id, region.source_camera_id, component,
                        "reviewer_applied_source_restriction",
                        restriction_id=str(restriction["proposal_id"]),
                    )
            else:
                add(
                    region_id, region.source_camera_id, region.normalized_polygon,
                    "source_annotation",
                )

        # Preserve immutable final vectors where the selected run has them.
        for camera_id in sorted(self.dataset.final_assignments):
            for label in self.dataset.final_labels(camera_id).labels:
                override = physical_overrides.get((
                    label.region_id, camera_id, label.component_id,
                ))
                restriction = restrictions.get((
                    label.region_id, camera_id, label.component_id,
                    "projected_observation",
                ))
                if restriction and restriction.get("decision") in {"apply", "keep_physical"}:
                    consumed_restrictions.add(str(restriction["proposal_id"]))
                    components = (
                        restriction.get("normalized_components", [])
                        if restriction.get("decision") == "apply"
                        else restriction.get("physical_components", [])
                    )
                    if (
                        restriction.get("decision") == "keep_physical"
                        and not components and override is not None
                    ):
                        components = override.get("physical_components", [])
                    origin = (
                        "reviewer_applied_projection_restriction"
                        if restriction.get("decision") == "apply"
                        else "reviewer_kept_physical_projection"
                    )
                    for component in components:
                        add(
                            label.region_id, camera_id, component, origin,
                            restriction_id=str(restriction["proposal_id"]),
                        )
                elif override is not None:
                    # V7 was exported in enforce mode. Its final polygon may
                    # already be spatially trimmed, so an undecided reviewer
                    # proposal must explicitly restore geometric truth.
                    for component in override.get("physical_components", []):
                        add(
                            label.region_id, camera_id, component,
                            "physical_projection_restriction_not_accepted",
                        )
                else:
                    add(
                        label.region_id, camera_id, label.normalized_vertices,
                        "base_final_label",
                    )
        # Mixed-quality proposals may intentionally have no base vector row.
        # A reviewer decision makes them explicit: apply writes the restricted
        # components; keep_physical writes the complete physical projection.
        for restriction in restriction_records:
            proposal_id = str(restriction.get("proposal_id", ""))
            if (
                proposal_id in consumed_restrictions
                or restriction.get("observation_kind") != "projected_observation"
                or restriction.get("decision") not in {"apply", "keep_physical"}
            ):
                continue
            components = (
                restriction.get("normalized_components", [])
                if restriction.get("decision") == "apply"
                else restriction.get("physical_components", [])
            )
            if restriction.get("decision") == "keep_physical" and not components:
                override = physical_overrides.get((
                    str(restriction.get("region_id")),
                    str(restriction.get("camera_id")),
                    restriction.get("component_id"),
                ))
                if override is not None:
                    components = override.get("physical_components", [])
            origin = (
                "reviewer_applied_projection_restriction"
                if restriction.get("decision") == "apply"
                else "reviewer_kept_physical_projection"
            )
            for component in components:
                add(
                    str(restriction["region_id"]), str(restriction["camera_id"]),
                    component, origin, restriction_id=proposal_id,
                )

        # Reviewer projection previews/full results are deduplicated through the
        # same canonical key. Full projection replaces preview state in its record.
        projection_records = (
            self.review_store.projection_records()
            if hasattr(self.review_store, "projection_records") else
            tuple(self.review_store.document.get("added_damages", {}).values())
        )
        for record in projection_records:
            region_id = str(record["region_id"])
            for view in record.get("preview_views", []):
                for vector in view.get("vectors", []):
                    add(region_id, str(view["camera_id"]), vector, "reviewer_projection")

        observations = []
        hole_count = 0
        for (logical, camera_id), record in sorted(grouped.items()):
            components, has_holes = self._union_review_polygons(record["polygons"])
            if not components:
                continue
            hole_count += int(has_holes)
            source_class_id = self.logical_class_id(logical)
            replacement = self._label_mapping.get(source_class_id, {}).get("export_replacement")
            observations.append({
                "observation_key": f"{logical}::{camera_id}",
                "logical_region_id": logical,
                "camera_id": camera_id,
                "source_class_id": source_class_id,
                "class_id": source_class_id if replacement is None else int(replacement),
                "components": components,
                "source_region_ids": sorted(record["source_region_ids"]),
                "origins": sorted(record["origins"]),
                "restriction_proposal_ids": sorted(record["restriction_proposal_ids"]),
                "nested_ring_not_yolo_representable": bool(has_holes),
            })
        return {
            "schema_version": "approach3_canonical_label_plan_v1",
            "policy": (
                "one observation key per canonical logical damage and camera; exact polygon "
                "union removes overlap duplicates and retains disconnected components"
            ),
            "observations": observations,
            "observation_count": len(observations),
            "nested_ring_count": hole_count,
        }

    def save_review(self) -> Path:
        """Persist a versioned review checkpoint; never mutate pipeline inputs."""
        self.dataset.assert_inputs_unchanged()
        if self.dataset.review_mode == "prediction_inspection":
            region_ids = sorted(self.dataset.regions)
            suppressed = self.review_store.document.get(
                "suppressed_observations", {}
            )
            records = []
            for region_id in region_ids:
                region = self.dataset.regions[region_id]
                contributors = []
                for value in region.contributing_observations:
                    camera_id = str(value.get("source_camera_id", ""))
                    contributors.append({
                        "component_id": str(value.get("component_id", "")),
                        "source_camera_id": camera_id,
                        "surface_cells_file": value.get("surface_cells_file"),
                        "surface_cells_sha256": value.get("surface_cells_sha256"),
                        "surface_cell_start": value.get("surface_cell_start"),
                        "surface_cell_count": value.get("surface_cell_count"),
                        "prediction_confidence": value.get("prediction_confidence"),
                        "confidence_kind": value.get("confidence_kind"),
                        "active": f"{region_id}::{camera_id}" not in suppressed,
                    })
                records.append({
                    "region_id": region_id,
                    "review_status": self.review_status(region_id),
                    "surface_area_m2": region.surface_area_m2,
                    "active_prediction_confidence": self.logical_prediction_confidence(
                        region_id
                    ),
                    "confidence_aggregation": "maximum_active_contributing_region_mean",
                    "surface_cell_count": len(region.surface_cell_face_ids),
                    "contributors": contributors,
                })
            checkpoint = {
                "schema_version": "annotation_reprojection_prediction_review_checkpoint_v1",
                "summary": {
                    "proposal_count": len(records),
                    "accepted_count": sum(
                        item["review_status"] == "accepted" for item in records
                    ),
                    "rejected_count": sum(
                        item["review_status"] == "rejected" for item in records
                    ),
                    "needs_review_count": sum(
                        item["review_status"] == "needs_review" for item in records
                    ),
                    "suppressed_observation_count": len(suppressed),
                },
                "surface_snapshot": {
                    "snapshot_kind": "immutable_base_plus_append_only_review_delta",
                    "observation_origin": "model_prediction",
                    "is_ground_truth": False,
                    "base_review_manifest": str(
                        self.dataset.prediction_review_path
                    ),
                    "base_review_sha256": (
                        sha256_file(self.dataset.prediction_review_path)
                        if self.dataset.prediction_review_path else None
                    ),
                    "surface_coordinate_system_policy": (
                        "same mesh-hash and triangle-local-cell scheme required"
                    ),
                    "proposals": records,
                },
                "review_filter_snapshot": {
                    "policy": (
                        "workload_cohort_only; filter exclusion is not a model rejection"
                    ),
                    "metric_area": self.filter_counts()["metric_area"],
                    "prediction_confidence": self.filter_counts()[
                        "prediction_confidence"
                    ],
                    "enabled_statuses": sorted(self.status_filters),
                    "enabled_class_ids": sorted(self.class_filters),
                    "eligible_logical_region_ids": sorted(
                        logical for logical in self.all_damage_ids()
                        if self.damage_matches_filters(logical)
                    ),
                },
                "reviewer_merges": dict(
                    self.review_store.document.get("merges", {})
                ),
                "reviewer_superseded": dict(
                    self.review_store.document.get("superseded_damages", {})
                ),
                "target_reprojection_performed": False,
                "dataset_export_performed": False,
            }
            output = self.review_store.save_version(checkpoint)
            self.reviewChanged.emit()
            self.statusChanged.emit(f"Prediction review version saved: {output}")
            return output
        logical_records = []
        added = self.review_store.document["added_damages"]
        for logical in self.all_damage_ids():
            sources = self.source_region_ids(logical)
            coverages = [str(added[source].get("coverage_state", "none"))
                         for source in sources if source in added]
            pending = any(value != "complete" for value in coverages)
            details = self.status_details(logical)
            logical_records.append({
                "logical_region_id": logical,
                "source_region_ids": list(sources),
                "source_class_id": self.logical_class_id(logical),
                **details,
                "reviewer_created": any(source.startswith("a3u_") for source in sources),
                "projection_coverage_states": coverages,
                "pending_full_projection": pending,
            })
        plan = self._canonical_label_plan()
        checkpoint = {
            "summary": {
                "damage_count": len(logical_records),
                **{
                    f"{status}_count": sum(
                        item["effective_status"] == status for item in logical_records
                    )
                    for status in (
                        "accepted", "needs_review", "low_quality_source",
                        "unreviewed", "rejected",
                    )
                },
                "reviewer_created_count": sum(item["reviewer_created"] for item in logical_records),
                "pending_full_projection_count": sum(item["pending_full_projection"] for item in logical_records),
                "canonical_observation_count": plan["observation_count"],
            },
            "logical_damages": logical_records,
            "class_mapping_snapshot": self.label_mapping(),
            "label_write_plan": plan,
            "projection_job_running": self._projection_task is not None,
            "reprojection_policy": self.reprojection_policy,
            "reprojection_policy_hash": self.reprojection_policy["policy_hash"],
        }
        output = self.review_store.save_version(checkpoint)
        self.reviewChanged.emit()
        self.statusChanged.emit(f"Review version saved: {output}")
        return output

    def export_review(self, destination: Path) -> Path:
        """Export an independently reproducible effective review queue."""
        logical = [
            {
                "source_region_ids": list(self.source_region_ids(region_id)),
                "source_class_id": self.logical_class_id(region_id),
                **self.status_details(region_id),
            }
            for region_id in self.all_damage_ids()
        ]
        return self.review_store.export_reviewed_manifest(destination, context={
            "effective_damage_queue": logical,
            "effective_status_totals": {
                status: sum(item["effective_status"] == status for item in logical)
                for status in (
                    "accepted", "needs_review", "low_quality_source",
                    "unreviewed", "rejected",
                )
            },
            "class_mapping_snapshot": self.label_mapping(),
            "label_write_plan": self._canonical_label_plan(),
            "reprojection_policy": self.reprojection_policy,
            "reprojection_policy_hash": self.reprojection_policy["policy_hash"],
        })

    def start_projection(self, region_ids: Iterable[str], *, exhaustive: bool) -> bool:
        if self._projection_task is not None:
            self.statusChanged.emit("A reviewer projection job is already running")
            return False
        try:
            self.dataset.assert_inputs_unchanged()
        except Exception as exc:
            self.statusChanged.emit(f"Projection refused: protected input changed: {exc}")
            return False
        values = tuple(dict.fromkeys(
            value for value in region_ids
            if value in self.dataset.regions
            and value not in self.review_store.rejected_damage_ids()
        ))
        if not values:
            self.statusChanged.emit("No active damages to project")
            return False
        task = _ProjectionTask(self, values, exhaustive)
        task.signals.progress.connect(
            self.projectionProgress, Qt.ConnectionType.QueuedConnection
        )
        task.signals.ready.connect(
            self.apply_region_projection, Qt.ConnectionType.QueuedConnection
        )
        task.signals.failed.connect(
            lambda region_id, message: self.statusChanged.emit(
                f"Projection failed for {region_id}: {message}"
            ),
            Qt.ConnectionType.QueuedConnection,
        )
        task.signals.finished.connect(
            self._projection_finished, Qt.ConnectionType.QueuedConnection
        )
        self._projection_task = task
        self._projection_job_id = self.review_store.start_job(
            scope="exhaustive" if exhaustive else "preview_3", region_ids=values
        )
        self.projectionRunningChanged.emit(True)
        QThreadPool.globalInstance().start(task)
        return True

    def _projection_finished(self) -> None:
        cancelled = bool(self._projection_task and self._projection_task.cancel.is_set())
        if self._projection_job_id is not None:
            self.review_store.finish_job(
                self._projection_job_id, status="cancelled" if cancelled else "complete"
            )
            self._projection_job_id = None
        self._projection_task = None
        self.projectionRunningChanged.emit(False)
        self.statusChanged.emit("Reviewer projection job finished")

    def cancel_projection(self) -> None:
        if self._projection_task is not None:
            self._projection_task.cancel.set()

    def new_damage_ids(self) -> tuple[str, ...]:
        rejected = self.review_store.rejected_damage_ids()
        return tuple(
            value for value in self.dataset.regions
            if value.startswith("a3u_") and value not in rejected
        )

    def surface_view_candidates(
        self, focus: SurfaceFocus, *, limit: int = 12,
        exclude_camera_ids: Iterable[str] = (),
    ) -> tuple[str, ...]:
        """Rank surface views, then require exact mesh visibility and useful pixels."""
        point_world = focus.point_local+self.dataset.mesh.origin_world
        excluded = set(exclude_camera_ids)
        values: list[tuple[float, str, float, float]] = []
        for camera_id, camera in self.dataset.cameras.items():
            if camera_id in excluded or not camera.calibrated or camera.image_path is None:
                continue
            vector = point_world-camera.center_world
            distance = float(np.linalg.norm(vector))
            if distance <= 1e-8:
                continue
            camera_point = camera.world_to_camera_rotation @ vector
            if camera_point[2] <= 0.05:
                continue
            ideal = camera_point[:2]/camera_point[2]
            distorted = distort_normalized(ideal[None, :], camera)[0]
            u = camera.fx*distorted[0]+camera.skew*distorted[1]+camera.cx
            v = camera.fy*distorted[1]+camera.cy
            border = min(u, v, camera.width-1-u, camera.height-1-v)
            if border < 8.0:
                continue
            incidence = abs(float(np.dot(focus.normal_local, -vector/distance)))
            if incidence < 0.05:
                continue
            gsd = camera_point[2]/max(0.5*(camera.fx+camera.fy), 1e-9)
            score = 2.0*incidence + min(border/100.0, 2.0) - 25.0*gsd
            values.append((score, camera_id, float(u), float(v)))
        values.sort(key=lambda value: (-value[0], value[1]))
        result: list[str] = []
        for _, camera_id, u, v in values[:max(24, limit*8)]:
            camera = self.dataset.cameras[camera_id]
            if not self._surface_point_visible(focus.point_local, camera):
                continue
            if not self._surface_patch_usable(camera, u, v):
                continue
            result.append(camera_id)
            if len(result) >= limit:
                break
        return tuple(result)

    def _meshlet_arrays(self) -> tuple[np.ndarray, ...]:
        if self._surface_meshlets is not None:
            return self._surface_meshlets
        root = self.dataset.mesh.cache_root / "meshlets_512"
        self._surface_meshlets = tuple(np.load(root / name, mmap_mode="r") for name in (
            "centers_local.npy", "radii_m.npy", "offsets.npy", "counts.npy",
            "original_face_ids.npy",
        ))
        return self._surface_meshlets

    def _surface_point_visible(self, point_local: np.ndarray, camera) -> bool:
        origin = camera.center_world-self.dataset.mesh.origin_world
        target = np.asarray(point_local, dtype=np.float64)
        vector = target-origin
        target_distance = float(np.linalg.norm(vector))
        if target_distance <= 1e-8:
            return False
        direction = vector/target_distance
        centers, radii, offsets, counts, original_ids = self._meshlet_arrays()
        relative = np.asarray(centers, dtype=np.float64)-origin
        along = relative @ direction
        perpendicular2 = np.einsum("ij,ij->i", relative, relative)-along*along
        radii2 = np.asarray(radii, dtype=np.float64)**2
        selected = np.flatnonzero(
            (perpendicular2 <= radii2)
            & (along+np.asarray(radii) >= 0.0)
            & (along-np.asarray(radii) <= target_distance)
        )
        if not len(selected):
            return False
        face_parts = [
            np.asarray(original_ids[int(offsets[index]):int(offsets[index])+int(counts[index])])
            for index in selected
        ]
        face_ids = np.unique(np.concatenate(face_parts))
        triangles = np.asarray(
            self.dataset.mesh.positions[self.dataset.mesh.faces[face_ids]], dtype=np.float64
        )
        edge1 = triangles[:, 1]-triangles[:, 0]
        edge2 = triangles[:, 2]-triangles[:, 0]
        pvec = np.cross(np.broadcast_to(direction, edge2.shape), edge2)
        determinant = np.einsum("ij,ij->i", edge1, pvec)
        stable = np.abs(determinant) > 1e-12
        inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=stable)
        tvec = origin-triangles[:, 0]
        u = np.einsum("ij,ij->i", tvec, pvec)*inverse
        qvec = np.cross(tvec, edge1)
        v = np.einsum("j,ij->i", direction, qvec)*inverse
        distance = np.einsum("ij,ij->i", edge2, qvec)*inverse
        hits = stable & (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1.0+1e-8) & (distance > 1e-5)
        if not np.any(hits):
            return False
        nearest = float(np.min(distance[hits]))
        return nearest >= target_distance-max(0.003, target_distance*2e-5)

    @staticmethod
    def _surface_patch_usable(camera, u: float, v: float) -> bool:
        if camera.image_path is None:
            return False
        try:
            import cv2
            image = cv2.imread(str(camera.image_path), cv2.IMREAD_GRAYSCALE)
        except Exception:
            return False
        if image is None:
            return False
        x, y = int(round(u)), int(round(v))
        radius = 64
        crop = image[
            max(0, y-radius):min(image.shape[0], y+radius+1),
            max(0, x-radius):min(image.shape[1], x+radius+1),
        ]
        if crop.size < 32*32:
            return False
        luminance = crop.astype(np.float32)/255.0
        clipping = float(np.mean((luminance >= 0.96) | (luminance <= 0.04)))
        p05, p95 = np.percentile(luminance, (5, 95))
        adjacent = 0.5*(
            float(np.mean(np.abs(np.diff(luminance, axis=0))))
            +float(np.mean(np.abs(np.diff(luminance, axis=1))))
        )
        return clipping <= 0.35 and not ((p95-p05) < 0.08 and adjacent < 0.01)
