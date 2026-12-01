from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import (
    QElapsedTimer, QEvent, QObject, QPointF, QRunnable, QThreadPool, QTimer, Qt, Signal,
)
from PySide6.QtGui import QAction, QColor, QCursor, QKeySequence, QOpenGLContext, QPainter, QPen, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMenu, QMessageBox, QPushButton,
    QSizePolicy, QSlider, QStatusBar, QTextEdit, QToolBar, QToolButton, QVBoxLayout, QWidget,
)

from .data import ViewerDataError, ViewerDataset, ViewerCamera
from .distortion import distort_normalized
from .inspector import InspectionQuery, build_inspection_report, point_in_polygon
from .qt_focus import DamageFocus, SurfaceFocus
from .qt_images import ImageReviewWindow
from .qt_renderer import NativeRendererError, NativeSurfaceRenderer
from .qt_session import ReviewSession
from .qt_input import ReviewerInputRouter
from .qt_navigation import ReviewStatusBanner
from .qt_options import ReviewerOptionsDialog
from .renderer import OrbitView, orbit_camera
from .qt_settings import ReviewerSettings, keyboard_mapping
from .watchdog import GuiWatchdog
from ..config import repository_root


class _TextureSignals(QObject):
    ready = Signal(int, object)
    failed = Signal(int, str)


class _TextureDecodeTask(QRunnable):
    def __init__(
        self, generation: int, paths: tuple[Path, ...], maximum_size: int
    ) -> None:
        super().__init__()
        # The Python wrapper owns ``signals``.  QThreadPool's default
        # auto-delete can otherwise destroy that signal source before its
        # queued result is delivered to the GUI thread.
        self.setAutoDelete(False)
        self.generation = generation
        self.paths = paths
        self.maximum_size = maximum_size
        self.signals = _TextureSignals()

    def run(self) -> None:
        try:
            from PIL import Image
            layers: list[bytes] = []
            target_size = None
            for path in self.paths:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                    if target_size is None:
                        scale = min(1.0, float(self.maximum_size)/max(image.size))
                        target_size = (
                            max(1, round(image.width*scale)),
                            max(1, round(image.height*scale)),
                        )
                    if image.size != target_size:
                        image = image.resize(target_size, Image.Resampling.LANCZOS)
                    layers.append(np.ascontiguousarray(image, dtype=np.uint8).tobytes())
            if target_size is None:
                raise RuntimeError("no diffuse texture images were found")
            self.signals.ready.emit(
                self.generation,
                (target_size[0], target_size[1], tuple(layers), self.maximum_size),
            )
        except Exception as exc:
            self.signals.failed.emit(self.generation, str(exc))


def _angles_from_rotation(rotation: np.ndarray) -> tuple[float, float]:
    forward = np.asarray(rotation[2], dtype=np.float64)
    return (
        math.degrees(math.atan2(forward[1], forward[0])),
        math.degrees(math.asin(float(np.clip(forward[2], -1.0, 1.0)))),
    )


class NativeViewport(QOpenGLWidget):
    statusMessage = Signal(str)
    frameStats = Signal(str)
    inspectionRequested = Signal(object, object)

    textureProgress = Signal(int, int)
    textureBusyChanged = Signal(bool)
    rendererReady = Signal(float)

    def __init__(self, session: ReviewSession, settings: ReviewerSettings) -> None:
        super().__init__()
        self.session = session
        self.settings = settings
        self.renderer: NativeSurfaceRenderer | None = None
        self.render_error: str | None = None
        self.yaw = 35.0
        self.pitch = -25.0
        mesh_positions = np.asarray(session.dataset.mesh.positions, dtype=np.float64)
        mesh_low, mesh_high = mesh_positions.min(axis=0), mesh_positions.max(axis=0)
        self.pivot = (mesh_low+mesh_high)*0.5
        span = float(np.linalg.norm(mesh_high-mesh_low))
        self.distance = max(8.0, min(250.0, span*1.4))
        self.fly_speed = settings.movement_speed
        self.eye = self._orbit_eye()
        self._keys: set[str] = set()
        self._mouse_button: Qt.MouseButton | None = None
        self._mouse_last = QPointF()
        self._mouse_press = QPointF()
        self._moved = False
        self._last_tick = time.perf_counter()
        self._frame_times: list[float] = []
        self._frame_intervals: list[float] = []
        self._last_frame_started: float | None = None
        self._last_paint = 0.0
        self.info_mode = False
        # Surface-map review branches must not open under thousands of camera
        # markers, which visually read as a point cloud over the damage paint.
        self.show_camera_centers = (
            session.dataset.analysis_mode not in {
                "surface_comparison", "independent_prediction_review",
            }
        )
        self._locked_camera_id: str | None = None
        self.navigation_mode = "orbit"
        self._pilot_captured = False
        self._pilot_warp = False
        self._texture_generation = 0
        self._texture_upload = None
        self._texture_tasks: dict[int, _TextureDecodeTask] = {}
        self._loaded_texture_limit: int | None = None
        self._camera_settle_frames = 0
        self._navigation_moving = False
        self._navigation_settle = QTimer(self)
        self._navigation_settle.setSingleShot(True)
        self._navigation_settle.setInterval(180)
        self._navigation_settle.timeout.connect(self._navigation_settled)
        self.timer = QTimer(self)
        self.timer.setInterval(max(1, round(1000/self.settings.maximum_fps)))
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        session.layersChanged.connect(self.update)
        session.focusChanged.connect(self._focus_changed)
        session.cameraChanged.connect(self._camera_changed)
        session.inspectionPoseRequested.connect(self._inspection_pose)
        session.datasetChanged.connect(self._dataset_changed)
        session.labelMappingChanged.connect(self.apply_label_mapping)
        settings.changed.connect(self.apply_settings)

    def _orbit_eye(self) -> np.ndarray:
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        forward = np.asarray([
            math.cos(pitch)*math.cos(yaw), math.cos(pitch)*math.sin(yaw), math.sin(pitch)
        ])
        return np.asarray(self.pivot)-forward*self.distance

    def _rotation(self) -> np.ndarray:
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        forward = np.asarray([
            math.cos(pitch)*math.cos(yaw), math.cos(pitch)*math.sin(yaw), math.sin(pitch)
        ])
        up = np.asarray([0.0, 0.0, 1.0])
        if abs(float(np.dot(forward, up))) > 0.98:
            up = np.asarray([0.0, 1.0, 0.0])
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        down = -np.cross(right, forward)
        down /= np.linalg.norm(down)
        return np.vstack((right, down, forward))

    def _camera(self, render_scale: float = 1.0) -> ViewerCamera:
        ratio = self.devicePixelRatioF()
        width = max(1, round(self.width()*ratio*render_scale))
        height = max(1, round(self.height()*ratio*render_scale))
        if self._locked_camera_id in self.session.dataset.cameras:
            return self.session.dataset.corrected_camera(self._locked_camera_id).scaled(width, height)
        focal = 0.95*min(width, height)
        return ViewerCamera(
            camera_id="__qt_free_view__", image_path=None, width=width, height=height,
            center_world=self.eye+self.session.dataset.mesh.origin_world,
            world_to_camera_rotation=self._rotation(),
            fx=focal, fy=focal, cx=width/2.0, cy=height/2.0, skew=0.0,
            k1=0.0, k2=0.0, k3=0.0, k4=0.0, t1=0.0, t2=0.0,
        )

    def initializeGL(self) -> None:
        try:
            import moderngl
            context = moderngl.create_context(require=430)
            self.renderer = NativeSurfaceRenderer(
                context, self.session.dataset.mesh,
                self.session.dataset.cameras, self.session.dataset.regions,
            )
            self.apply_settings()
            if self.renderer.warning:
                self.statusMessage.emit(self.renderer.warning)
            self.rendererReady.emit(self.renderer.camera_point_size_range[1])
        except Exception as exc:
            self.render_error = str(exc)
            traceback.print_exc()
            self.statusMessage.emit(f"OpenGL initialization failed: {exc}")

    def paintGL(self) -> None:
        started = time.perf_counter()
        if self._last_frame_started is not None:
            self._frame_intervals.append(started-self._last_frame_started)
            self._frame_intervals = self._frame_intervals[-90:]
        self._last_frame_started = started
        if self.renderer is not None and self.render_error is None:
            try:
                moving = self._navigation_moving
                camera = self._camera(
                    self.settings.moving_render_scale if moving else 1.0
                )
                ratio = self.devicePixelRatioF()
                presentation_size = (
                    max(1, round(self.width()*ratio)),
                    max(1, round(self.height()*ratio)),
                )
                focus = self.session.focus
                selected = focus.source_region_id if isinstance(focus, DamageFocus) else None
                settle = self._camera_settle_frames > 0
                suppress_damage = self.settings.hide_damage_while_navigating and (
                    settle or moving
                )
                self.renderer.render(
                    camera, self.defaultFramebufferObject(),
                    presentation_size=presentation_size,
                    accepted_region_ids=(
                        () if suppress_damage else self.session.accepted_region_ids()
                    ),
                    diagnostic_region_ids=(
                        () if suppress_damage else self.session.diagnostic_region_ids()
                    ),
                    selected_region_id=selected,
                    highlight_selected=self.session.highlight_active,
                    accepted_verified=(
                        self.session.dataset.projection_integrity
                        == "verified_physical_injective_domain"
                    ),
                    show_camera_centers=self.show_camera_centers,
                    camera_point_size=self.renderer.camera_point_diameter(
                        self.session.camera_marker_size, self.devicePixelRatioF()
                    ),
                )
                if settle:
                    self._camera_settle_frames -= 1
                    QTimer.singleShot(0, self.update)
            except Exception as exc:
                self.render_error = str(exc)
                traceback.print_exc()
                self.statusMessage.emit(f"Render failed: {exc}")
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        center = QPointF(self.width()/2.0, self.height()/2.0)
        painter.setPen(QPen(QColor("#f4f7fa"), 1.2))
        painter.drawLine(QPointF(center.x()-9, center.y()), QPointF(center.x()+9, center.y()))
        painter.drawLine(QPointF(center.x(), center.y()-9), QPointF(center.x(), center.y()+9))
        if self.render_error:
            painter.setPen(QColor("#ff6655"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.render_error)
        elapsed = time.perf_counter()-started
        self._frame_times.append(elapsed)
        self._frame_times = self._frame_times[-90:]
        now = time.perf_counter()
        if now-self._last_paint > 0.5 and self._frame_times and self._frame_intervals:
            self._last_paint = now
            p95 = float(np.percentile(self._frame_intervals, 95))*1000.0
            fps = 1.0/max(float(np.mean(self._frame_intervals)), 1e-9)
            submit = float(np.percentile(self._frame_times, 95))*1000.0
            self.frameStats.emit(
                f"{fps:.0f} FPS · p95 frame {p95:.1f} ms · submit {submit:.1f} ms"
            )

    def _focus_changed(self, focus) -> None:
        self.update()

    def _camera_changed(self, camera_id: str) -> None:
        camera = self.session.dataset.cameras.get(camera_id)
        if camera is None or not camera.calibrated:
            return
        self.eye = camera.center_world-self.session.dataset.mesh.origin_world
        self._locked_camera_id = camera_id
        self.yaw, self.pitch = _angles_from_rotation(camera.world_to_camera_rotation)
        self.distance = (
            max(0.2, float(np.linalg.norm(self.session.focus.point_local-self.eye)))
            if isinstance(self.session.focus, (DamageFocus, SurfaceFocus)) else 10.0
        )
        self.pivot = self.eye+camera.world_to_camera_rotation[2]*self.distance
        self._camera_settle_frames = 1
        self._mark_navigation_change()
        self.update()

    def _inspection_pose(self, camera_id: str, point_local) -> None:
        """Use the calibrated camera centre but aim the free view at the picked point."""
        camera = self.session.dataset.cameras.get(camera_id)
        target = np.asarray(point_local, dtype=np.float64)
        if camera is None or not camera.calibrated or target.shape != (3,):
            return
        self.eye = np.asarray(camera.center_world, dtype=np.float64) - self.session.dataset.mesh.origin_world
        vector = target - self.eye
        distance = float(np.linalg.norm(vector))
        if distance <= 1e-8:
            return
        direction = vector / distance
        self.yaw = math.degrees(math.atan2(direction[1], direction[0]))
        self.pitch = math.degrees(math.asin(float(np.clip(direction[2], -1.0, 1.0))))
        self.distance = max(0.2, distance)
        self.pivot = target.copy()
        self._locked_camera_id = None
        self._camera_settle_frames = 1
        self._mark_navigation_change()
        self.update()

    def _dataset_changed(self, dataset) -> None:
        self.show_camera_centers = dataset.analysis_mode not in {
            "surface_comparison", "independent_prediction_review",
        }
        self.makeCurrent()
        if self.renderer is not None:
            self.renderer.release()
        self.renderer = None
        self.render_error = None
        try:
            import moderngl
            self.renderer = NativeSurfaceRenderer(
                moderngl.create_context(require=430), dataset.mesh,
                dataset.cameras, dataset.regions,
            )
            self.apply_settings()
        except Exception as exc:
            self.render_error = str(exc)
        finally:
            self.doneCurrent()
        self.update()

    def _start_timer(self) -> None:
        self._last_tick = time.perf_counter()
        if not self.timer.isActive():
            self.timer.start()

    def _stop_timer_if_idle(self) -> None:
        if not self._keys and self._mouse_button is None:
            self.timer.stop()

    def _mark_navigation_change(self) -> None:
        self._navigation_moving = True
        self._navigation_settle.start()

    def _navigation_settled(self) -> None:
        self._navigation_moving = False
        self.update()

    def _tick(self) -> None:
        now = time.perf_counter()
        dt = min(0.1, now-self._last_tick)
        self._last_tick = now
        if self._keys and self.navigation_mode == "pilot":
            self._locked_camera_id = None
            rotation = self._rotation()
            movement = np.zeros(3)
            if "forward" in self._keys: movement += rotation[2]
            if "back" in self._keys: movement -= rotation[2]
            if "right" in self._keys: movement += rotation[0]
            if "left" in self._keys: movement -= rotation[0]
            if "up" in self._keys: movement += np.asarray([0.0, 0.0, 1.0])
            if "down" in self._keys: movement -= np.asarray([0.0, 0.0, 1.0])
            length = float(np.linalg.norm(movement))
            if length > 0:
                modifiers = QApplication.keyboardModifiers()
                factor = 4.0 if modifiers & Qt.KeyboardModifier.ShiftModifier else 1.0
                if modifiers & Qt.KeyboardModifier.ControlModifier: factor *= 0.15
                delta = movement/length*self.fly_speed*factor*dt
                self.eye += delta
                self.pivot += delta
                self._mark_navigation_change()
        self.update()
        self._stop_timer_if_idle()

    @property
    def pilot_captured(self) -> bool:
        return self._pilot_captured

    def set_movement(self, action: str, pressed: bool) -> None:
        if pressed:
            self._keys.add(action); self._start_timer()
        else:
            self._keys.discard(action); self._stop_timer_if_idle()

    def mousePressEvent(self, event) -> None:
        if self.navigation_mode == "pilot" and event.button() == Qt.MouseButton.LeftButton:
            self.setFocus()
            self._capture_pilot_cursor()
            event.accept()
            return
        orbit_pan = (
            self.navigation_mode == "orbit"
            and event.button() == Qt.MouseButton.MiddleButton
        )
        if event.button() in (
            Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
        ) or orbit_pan:
            self.setFocus()
            self._mouse_button = event.button()
            self._mouse_last = event.position()
            self._mouse_press = event.position()
            self._moved = False
            self._start_timer()

    def mouseMoveEvent(self, event) -> None:
        if (self.navigation_mode == "pilot" and self._pilot_captured
                and self.window().isActiveWindow() and self.hasFocus()):
            center = QPointF(self.width()/2.0, self.height()/2.0)
            if self._pilot_warp:
                self._pilot_warp = False
                return
            delta = event.position()-center
            if abs(delta.x())+abs(delta.y()) > 0.1:
                horizontal = 1.0 if self.settings.invert_horizontal else -1.0
                self.yaw += horizontal*delta.x()*self.settings.pilot_sensitivity
                self.pitch = float(np.clip(
                    self.pitch-delta.y()*self.settings.pilot_sensitivity, -89.0, 89.0
                ))
                self._locked_camera_id = None
                self.pivot = self.eye+self._rotation()[2]*self.distance
                self._mark_navigation_change()
                self._pilot_warp = True
                QCursor.setPos(self.mapToGlobal(center.toPoint()))
                self.update()
            return
        if self._mouse_button is None:
            return
        delta = event.position()-self._mouse_last
        self._mouse_last = event.position()
        if abs(delta.x())+abs(delta.y()) > 0:
            self._moved = True
            self._mark_navigation_change()
        if self._mouse_button == Qt.MouseButton.MiddleButton:
            self._pan_orbit(float(delta.x()), float(delta.y()))
            self.update()
            return
        sensitivity = 0.22
        horizontal = 1.0 if self.settings.invert_horizontal else -1.0
        self.yaw += horizontal*delta.x()*sensitivity
        self._locked_camera_id = None
        self.pitch = float(np.clip(self.pitch-delta.y()*sensitivity, -89.0, 89.0))
        if self._mouse_button == Qt.MouseButton.LeftButton:
            self.eye = self._orbit_eye()
        else:
            self.pivot = self.eye+self._rotation()[2]*self.distance
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != self._mouse_button:
            return
        moved = (event.position()-self._mouse_press).manhattanLength()
        released_button = self._mouse_button
        self._mouse_button = None
        self._stop_timer_if_idle()
        if released_button == Qt.MouseButton.MiddleButton:
            event.accept()
            return
        if moved < 5.0:
            if self.info_mode:
                self._inspect_at(event.position())
            else:
                camera_id = self._camera_marker_at(event.position())
                if camera_id:
                    self.session.set_camera(camera_id)
                else:
                    self.statusMessage.emit(
                        "Focus unchanged · aim with the crosshair and press SPACE"
                    )

    def _pan_orbit(self, delta_x: float, delta_y: float) -> None:
        """Translate the orbit eye and pivot together in the screen plane."""
        logical_focal = 0.95*max(1.0, float(min(self.width(), self.height())))
        metres_per_pixel = max(0.2, float(self.distance))/logical_focal
        rotation = self._rotation()
        translation = -(
            rotation[0]*float(delta_x)+rotation[1]*float(delta_y)
        )*metres_per_pixel
        self.eye = np.asarray(self.eye, dtype=np.float64)+translation
        self.pivot = np.asarray(self.pivot, dtype=np.float64)+translation
        self._locked_camera_id = None

    def mouseDoubleClickEvent(self, event) -> None:
        if self.navigation_mode == "pilot":
            return
        pick = self._pick(event.position().x(), event.position().y())
        if pick is not None and pick.point_local is not None:
            self.pivot = pick.point_local
            self.distance = max(0.2, float(np.linalg.norm(self.eye-self.pivot)))
            forward = (self.pivot-self.eye)/self.distance
            self.yaw = math.degrees(math.atan2(forward[1], forward[0]))
            self.pitch = math.degrees(math.asin(float(np.clip(forward[2], -1.0, 1.0))))
            self._locked_camera_id = None
            self._mark_navigation_change()
            self.statusMessage.emit("Orbit pivot set from 3D double-click")
            self.update()

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y()/120.0
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            self.fly_speed = float(np.clip(self.fly_speed*math.pow(1.2, steps), 0.01, 500.0))
            self.statusMessage.emit(f"Fly speed: {self.fly_speed:.2f} m/s")
        else:
            self._locked_camera_id = None
            self.distance = float(np.clip(self.distance*math.pow(0.85, steps), 0.05, 3000.0))
            self.eye = self._orbit_eye()
            self._mark_navigation_change()
            self.update()

    def _pick(self, x: float, y: float):
        if self.renderer is None:
            return None
        ratio = self.devicePixelRatioF()
        physical_width = max(1.0, self.width()*ratio)
        physical_height = max(1.0, self.height()*ratio)
        render_width, render_height = self.renderer._size or (
            round(physical_width), round(physical_height)
        )
        self.makeCurrent()
        try:
            return self.renderer.pick(
                round(x*ratio*render_width/physical_width),
                round(y*ratio*render_height/physical_height),
                radius=1,
            )
        finally:
            self.doneCurrent()

    def pick_focus(self, x: float, y: float) -> None:
        pick = self._pick(x, y)
        if pick is None or pick.face_id is None or pick.point_local is None:
            self.statusMessage.emit("No mesh under crosshair")
            return
        direct_accepted = (
            pick.accepted_region_id
            if pick.accepted_region_id in self.session.dataset.regions
            and self.session.damage_matches_filters(
                self.session.logical_region_id(pick.accepted_region_id)
            ) else None
        )
        direct_diagnostic = (
            pick.diagnostic_region_id
            if pick.diagnostic_region_id in self.session.dataset.regions
            and self.session.damage_matches_filters(
                self.session.logical_region_id(pick.diagnostic_region_id)
            ) else None
        )
        accepted = (
            (direct_accepted,) if direct_accepted
            else self._paint_regions_at(pick, diagnostic=False)
        )
        diagnostic = (
            () if accepted else (
                (direct_diagnostic,) if direct_diagnostic
                else self._paint_regions_at(pick, diagnostic=True)
            )
        )
        region_id = accepted[0] if accepted else (diagnostic[0] if diagnostic else None)
        if region_id:
            self.session.focus_damage(
                region_id, point_local=pick.point_local, face_id=pick.face_id,
                status="accepted" if accepted else "diagnostic",
                activate_source_camera=False,
            )
            self.statusMessage.emit(f"Active damage: {region_id}")
        else:
            self.session.focus_surface(pick.point_local, pick.face_id)
            self.statusMessage.emit(f"Surface focus · face {pick.face_id} · no fabricated label")

    def _paint_regions_at(self, pick, *, diagnostic: bool) -> tuple[str, ...]:
        if pick.face_id is None or pick.point_local is None:
            return ()
        candidates = []
        face_index = (
            self.session.dataset._diagnostic_face_index
            if diagnostic else self.session.dataset._accepted_face_index
        )
        for region_id in face_index.get(int(pick.face_id), ()):
            logical = self.session.logical_region_id(region_id)
            if not self.session.damage_matches_filters(logical):
                continue
            region = self.session.dataset.regions[region_id]
            source = self.session.dataset.cameras.get(region.source_camera_id)
            if source is None or not source.calibrated:
                continue
            point_world = pick.point_local+self.session.dataset.mesh.origin_world
            value = source.world_to_camera_rotation @ (point_world-source.center_world)
            if value[2] <= 1e-8:
                continue
            distorted = distort_normalized((value[:2]/value[2])[None, :], source)[0]
            u = source.fx*distorted[0]+source.skew*distorted[1]+source.cx
            v = source.fy*distorted[1]+source.cy
            if point_in_polygon((u/source.width, v/source.height), region.normalized_polygon):
                candidates.append(region_id)
        previous = (
            self.session.focus.source_region_id
            if isinstance(self.session.focus, DamageFocus) else None
        )
        ordered = sorted(candidates)
        if previous in ordered:
            ordered.remove(previous)
            ordered.insert(0, previous)
        return tuple(ordered)

    def _inspect_at(self, position: QPointF) -> None:
        pick = self._pick(position.x(), position.y())
        if pick is None or pick.face_id is None:
            self.statusMessage.emit("No mesh under the Info/Data cursor")
            return
        query = InspectionQuery(
            origin="Qt 3D surface selection", camera_id=None, normalized_pixel=None,
            point_local=pick.point_local, face_id=pick.face_id, radius_m=0.10,
        )
        direct = pick.accepted_region_id or pick.diagnostic_region_id
        self.inspectionRequested.emit(query, direct)

    def _camera_marker_at(self, position: QPointF) -> str | None:
        if not self.show_camera_centers or self.renderer is None:
            return None
        camera = self._camera()
        centers = np.asarray([
            self.session.dataset.cameras[value].center_world for value in self.renderer.camera_ids
        ])
        points = (centers-camera.center_world) @ camera.world_to_camera_rotation.T
        valid = points[:, 2] > 0.05
        if not np.any(valid):
            return None
        ideal = points[valid, :2]/points[valid, 2:3]
        distorted = distort_normalized(ideal, camera)
        u = camera.fx*distorted[:, 0]+camera.skew*distorted[:, 1]+camera.cx
        v = camera.fy*distorted[:, 1]+camera.cy
        ratio = self.devicePixelRatioF()
        distance2 = (u-position.x()*ratio)**2+(v-position.y()*ratio)**2
        nearest = int(np.argmin(distance2))
        diameter = self.renderer.camera_point_diameter(
            self.session.camera_marker_size, ratio
        )
        radius = diameter/2.0
        if float(distance2[nearest]) > radius*radius:
            return None
        return tuple(np.asarray(self.renderer.camera_ids)[valid])[nearest]

    def close_renderer(self) -> None:
        self._release_pilot_cursor()
        self.makeCurrent()
        try:
            if self.renderer is not None:
                self.renderer.release()
                self.renderer = None
        finally:
            self.doneCurrent()

    def set_navigation_mode(self, mode: str) -> None:
        if mode not in {"orbit", "pilot"} or self.navigation_mode == mode:
            return
        self.release_input()
        self.navigation_mode = mode
        self.session.navigation_mode = mode
        if mode == "orbit":
            self.pivot = self.eye+self._rotation()[2]*self.distance
        self.statusMessage.emit(
            "Orbit mode" if mode == "orbit"
            else "Pilot mode: click the viewport to capture the mouse; Esc releases it"
        )
        self.update()

    def _capture_pilot_cursor(self) -> None:
        if self.navigation_mode != "pilot" or self._pilot_captured:
            return
        self._pilot_captured = True
        self.setCursor(Qt.CursorShape.BlankCursor)
        center = QPointF(self.width()/2.0, self.height()/2.0)
        self._pilot_warp = True
        QCursor.setPos(self.mapToGlobal(center.toPoint()))
        self._start_timer()

    def _release_pilot_cursor(self) -> None:
        if not self._pilot_captured:
            return
        self._pilot_captured = False
        self.unsetCursor()
        self._keys.clear()
        self._stop_timer_if_idle()

    def release_input(self) -> None:
        self._keys.clear()
        self._mouse_button = None
        self._release_pilot_cursor()
        self._stop_timer_if_idle()

    def focusOutEvent(self, event) -> None:
        self.release_input()
        super().focusOutEvent(event)

    def apply_settings(self) -> None:
        self.fly_speed = self.settings.movement_speed
        self.timer.setInterval(max(1, round(1000/self.settings.maximum_fps)))
        self.session.camera_marker_size = self.settings.camera_marker_size
        if self.renderer is not None:
            self.renderer.set_render_options(
                shade_faces=self.settings.shade_faces,
                background=self.settings.background,
                accepted_opacity=self.settings.accepted_opacity,
                diagnostic_opacity=self.settings.diagnostic_opacity,
                highlight_opacity=self.settings.highlight_opacity,
            )
            self.renderer.set_region_colors({
                class_id: self.session.class_color(class_id)
                for class_id in self.session.label_mapping()
            })
        self.update()

    def apply_label_mapping(self) -> None:
        if self.renderer is None:
            return
        self.makeCurrent()
        try:
            self.renderer.set_region_colors({
                class_id: self.session.class_color(class_id)
                for class_id in self.session.label_mapping()
            })
        finally:
            self.doneCurrent()
        self.update()

    def set_textured(self, enabled: bool) -> bool:
        """Schedule texture preparation; never decode images on the GUI thread."""
        if self.renderer is None:
            return False
        if not enabled:
            self._texture_generation += 1
            self.makeCurrent()
            try:
                self.renderer.set_textured(False)
            finally:
                self.doneCurrent()
            self._texture_upload = None
            self.textureBusyChanged.emit(False)
            self.session.mesh_visual_mode = "grey"
            self.update()
            return True
        if self.renderer.diffuse_texture is not None:
            if self._loaded_texture_limit != self.settings.texture_max_size:
                self.makeCurrent()
                try:
                    self.renderer.release_texture()
                finally:
                    self.doneCurrent()
                self._loaded_texture_limit = None
            else:
                self.makeCurrent()
                try:
                    self.renderer.diffuse_texture.use(location=0)
                    self.renderer.textured = True
                    self.renderer.bridge_program["use_textures"].value = True
                finally:
                    self.doneCurrent()
                self.session.mesh_visual_mode = "textured"
                self.update()
                return True
        if self._texture_upload is not None:
            self.statusMessage.emit("Texture preparation is already running")
            return True
        paths = self.renderer.texture_paths()
        if not paths:
            self.statusMessage.emit("Mesh MTL/diffuse textures are unavailable")
            return False
        self._texture_generation += 1
        generation = self._texture_generation
        self._texture_upload = "decoding"
        self.textureBusyChanged.emit(True)
        self.statusMessage.emit(f"Preparing {len(paths)} texture layers in backgroundâ€¦")
        task = _TextureDecodeTask(generation, paths, self.settings.texture_max_size)
        token = id(task)
        self._texture_tasks[token] = task
        task.signals.ready.connect(
            lambda ready_generation, payload, task_token=token: self._texture_ready(
                task_token, ready_generation, payload
            ),
            Qt.ConnectionType.QueuedConnection,
        )
        task.signals.failed.connect(
            lambda failed_generation, message, task_token=token: self._texture_failed(
                task_token, failed_generation, message
            ),
            Qt.ConnectionType.QueuedConnection,
        )
        QThreadPool.globalInstance().start(task)
        return True

    def _texture_ready(self, token: int, generation: int, payload) -> None:
        self._texture_tasks.pop(token, None)
        if generation != self._texture_generation or self.renderer is None:
            return
        width, height, layers, texture_limit = payload
        self._texture_upload = [generation, width, height, layers, 0, texture_limit]
        self.makeCurrent()
        try:
            self.renderer.begin_texture_upload(width, height, len(layers))
        finally:
            self.doneCurrent()
        QTimer.singleShot(0, self._upload_next_texture_layer)

    def _upload_next_texture_layer(self) -> None:
        state = self._texture_upload
        if not isinstance(state, list) or self.renderer is None:
            return
        generation, width, height, layers, index, texture_limit = state
        if generation != self._texture_generation:
            return
        try:
            self.makeCurrent()
            if index < len(layers):
                self.renderer.upload_texture_layer(index, width, height, layers[index])
            else:
                self.renderer.finish_texture_upload()
            self.doneCurrent()
        except Exception as exc:
            try: self.doneCurrent()
            except Exception: pass
            self._texture_failed(0, generation, str(exc)); return
        if index < len(layers):
            state[4] += 1
            self.textureProgress.emit(index+1, len(layers))
            self.statusMessage.emit(f"Uploading texture {index+1}/{len(layers)}")
            QTimer.singleShot(0, self._upload_next_texture_layer)
            return
        self._texture_upload = None
        self._loaded_texture_limit = texture_limit
        self.textureBusyChanged.emit(False)
        self.session.mesh_visual_mode = "textured"
        self.statusMessage.emit("Textured mesh ready")
        self.update()

    def _texture_failed(self, token: int, generation: int, message: str) -> None:
        self._texture_tasks.pop(token, None)
        if generation != self._texture_generation:
            return
        self._texture_upload = None
        self.textureBusyChanged.emit(False)
        self.statusMessage.emit(f"Cannot load mesh textures: {message}")

    def refresh_paint_regions(self, region_id: str = "") -> None:
        if self.renderer is None:
            return
        self.makeCurrent()
        try:
            if region_id:
                self.renderer.refresh_dynamic_region(region_id)
            else:
                self.renderer.refresh_paint_regions()
            self.renderer.set_region_colors({
                class_id: self.session.class_color(class_id)
                for class_id in self.session.label_mapping()
            })
        finally:
            self.doneCurrent()
        self.update()


class Reviewer3DWindow(QMainWindow):
    def __init__(
        self,
        session: ReviewSession,
        *,
        dataset_loader,
    ) -> None:
        super().__init__()
        self.session = session
        self.dataset_loader = dataset_loader
        self.settings = ReviewerSettings()
        if (
            session.dataset.analysis_mode == "independent_prediction_review"
            and self.settings.accepted_opacity >= 0.999
            and self.settings.highlight_opacity >= 0.999
        ):
            # Keep this review branch readable over the photogrammetric mesh;
            # the visible toolbar slider can still move from fully transparent
            # to fully opaque and persists once the reviewer changes it.
            self.settings.accepted_opacity = 0.65
            self.settings.highlight_opacity = 0.65
        self.settings.ensure_label_catalog(session.dataset.class_catalog)
        self.session.set_label_mapping(self.settings.label_mapping)
        self.session.camera_marker_size = self.settings.camera_marker_size
        self.setWindowTitle(
            "AnnotationReprojection Reviewer — Operational Surface Paint Review"
        )
        self.resize(1500, 920)
        self.viewport = NativeViewport(session, self.settings)
        self.setCentralWidget(self.viewport)
        self.images = ImageReviewWindow(session)
        self.images.show()
        self._build_status_banner()
        self._build_toolbar()
        self._build_status()
        self.viewport.statusMessage.connect(self.statusBar().showMessage)
        self.viewport.frameStats.connect(self.performance.setText)
        self.viewport.inspectionRequested.connect(self._show_inspection)
        self.viewport.rendererReady.connect(self._renderer_ready)
        self.viewport.textureBusyChanged.connect(
            lambda busy: self.mesh_mode.setEnabled(not busy)
        )
        session.focusChanged.connect(self._update_focus_panel)
        session.cameraChanged.connect(lambda _: self._update_focus_panel(session.focus))
        session.datasetChanged.connect(self._update_integrity)
        session.regionChanged.connect(self.viewport.refresh_paint_regions)
        session.statusChanged.connect(self.statusBar().showMessage)
        session.indexProgress.connect(
            lambda current, total, item: self.index_status.setText(
                f"Index {current}/{total} · {item}"
            )
        )
        self.settings.changed.connect(self._settings_changed)
        self.options_dialog = ReviewerOptionsDialog(self, self.settings, self.session)
        self._settings_changed()
        session.start_indexing()
        if session.dataset.analysis_mode in {
            "surface_comparison", "independent_prediction_review",
        }:
            project_ids = session.damage_ids()
            if project_ids:
                # These purpose-built review branches should open on their
                # first instance instead of presenting an apparently empty
                # image window until the reviewer presses Next.
                QTimer.singleShot(
                    0, lambda logical=project_ids[0]: session.activate_damage_id(logical)
                )
        if session.dataset.warnings:
            self.statusBar().showMessage(" · ".join(session.dataset.warnings))

    def _build_status_banner(self) -> None:
        toolbar = QToolBar("Current damage", self)
        toolbar.setMovable(False)
        self.status_banner = ReviewStatusBanner(self.session)
        self.status_banner.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        toolbar.addWidget(self.status_banner)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        self.navigator = self.status_banner.navigator
        self.addToolBarBreak(Qt.ToolBarArea.TopToolBarArea)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Review controls", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        load = QAction("Load data…", self)
        load.triggered.connect(self._load_data)
        toolbar.addAction(load)
        options = QAction("Options…", self)
        options.triggered.connect(self._show_options)
        toolbar.addAction(options)
        save_review = QAction("Save Review", self)
        save_review.setToolTip(
            "Create an immutable versioned checkpoint of statuses, edits, merges and projection coverage"
        )
        save_review.triggered.connect(self._save_review)
        toolbar.addAction(save_review)
        export_review = QAction("Export review…", self)
        export_review.setToolTip(
            "Write a reviewed overlay manifest without changing the loaded run"
        )
        export_review.triggered.connect(self._export_review)
        toolbar.addAction(export_review)
        toolbar.addSeparator()
        self.mesh_mode = QPushButton("Mesh: Grey")
        self.mesh_mode.setCheckable(True)
        self.mesh_mode.setToolTip("Toggle neutral grey / photogrammetric diffuse textures")
        self.mesh_mode.toggled.connect(self._mesh_mode_changed)
        toolbar.addWidget(self.mesh_mode)
        self.navigation_mode = QComboBox()
        self.navigation_mode.addItems(("Orbit", "Pilot"))
        self.navigation_mode.setToolTip(
            "Orbit: left-drag around pivot, middle-drag to pan, double-click sets pivot. "
            "SPACE selects the surface or damage under the crosshair. "
            "Pilot: click viewport, then mouse + W/A/S/D/Q/E."
        )
        self.navigation_mode.currentTextChanged.connect(
            lambda value: self.viewport.set_navigation_mode(value.casefold())
        )
        toolbar.addWidget(self.navigation_mode)
        toolbar.addSeparator()
        self.accepted = QCheckBox("Accepted paint")
        self.accepted.setChecked(self.session.show_accepted)
        self.diagnostic = QCheckBox("Diagnostic paint")
        self.highlight = QCheckBox("Highlight active")
        self.highlight.setChecked(True)
        self.selected_only = QCheckBox("Selected damage only")
        self.cameras = QCheckBox("Camera dots")
        self.cameras.setChecked(
            self.session.dataset.analysis_mode not in {
                "surface_comparison", "independent_prediction_review",
            }
        )
        for control in (
            self.accepted, self.diagnostic, self.selected_only, self.highlight, self.cameras
        ):
            toolbar.addWidget(control)
        self.accepted.toggled.connect(self._layers)
        self.diagnostic.toggled.connect(self._layers)
        self.highlight.toggled.connect(self._layers)
        self.selected_only.toggled.connect(self._layers)
        self.cameras.toggled.connect(self._layers)
        toolbar.addWidget(QLabel(" dot size "))
        self.dot_size = QSlider(Qt.Orientation.Horizontal)
        self.dot_size.setRange(2, 64)
        self.dot_size.setValue(round(self.settings.camera_marker_size))
        self.dot_size.setMaximumWidth(100)
        toolbar.addWidget(self.dot_size)
        self.dot_size_value = QLabel(str(round(self.settings.camera_marker_size)))
        toolbar.addWidget(self.dot_size_value)
        self.dot_size.valueChanged.connect(self._dot_size)
        toolbar.addWidget(QLabel(" damage opacity "))
        self.damage_opacity = QSlider(Qt.Orientation.Horizontal)
        self.damage_opacity.setRange(0, 100)
        self.damage_opacity.setValue(round(100*self.settings.accepted_opacity))
        self.damage_opacity.setMaximumWidth(110)
        self.damage_opacity.setToolTip(
            "Transparency of prediction surfaces and the active-damage highlight"
        )
        toolbar.addWidget(self.damage_opacity)
        self.damage_opacity_value = QLabel(
            f"{round(100*self.settings.accepted_opacity)}%"
        )
        toolbar.addWidget(self.damage_opacity_value)
        self.damage_opacity.valueChanged.connect(self._damage_opacity)
        toolbar.addSeparator()
        self.info = QPushButton("Info / Data")
        self.info.setCheckable(True)
        self.info.toggled.connect(self._info_toggled)
        toolbar.addWidget(self.info)
        self.merge_button = QToolButton()
        self.merge_button.setText("Merge active…")
        self.merge_button.setToolTip(
            "Merge with another damage after exact accepted-surface connectivity validation"
        )
        self.merge_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.merge_menu = QMenu(self.merge_button)
        self.merge_menu.aboutToShow.connect(self._rebuild_merge_menu)
        self.merge_button.setMenu(self.merge_menu)
        toolbar.addWidget(self.merge_button)
        reject = QPushButton("Reject damage")
        reject.setToolTip("Move the active damage and its reprojections to Rejected")
        reject.clicked.connect(self._reject_active_damage)
        toolbar.addWidget(reject)
        four = QPushButton("Four views [Tab]")
        four.clicked.connect(self._show_images)
        toolbar.addWidget(four)

    def _build_status(self) -> None:
        status = QStatusBar(self)
        self.setStatusBar(status)
        self.focus_status = QLabel("No active focus")
        self.index_status = QLabel("Index pending")
        self.performance = QLabel("— FPS")
        integrity = self.session.dataset.projection_integrity
        self.integrity_status = QLabel(
            "✓ injective distortion verified"
            if integrity == "verified_physical_injective_domain"
            else "⚠ legacy distortion unverified"
        )
        self.integrity_status.setStyleSheet(
            "color:#43d685" if integrity == "verified_physical_injective_domain"
            else "color:#ff9f43;font-weight:bold"
        )
        status.addPermanentWidget(self.focus_status, 3)
        status.addPermanentWidget(self.index_status, 2)
        status.addPermanentWidget(self.integrity_status)
        status.addPermanentWidget(self.performance)

    def _layers(self) -> None:
        self.session.show_accepted = self.accepted.isChecked()
        self.session.show_diagnostic = self.diagnostic.isChecked()
        self.session.highlight_active = self.highlight.isChecked()
        self.session.selected_only = self.selected_only.isChecked()
        self.viewport.show_camera_centers = self.cameras.isChecked()
        self.session.layersChanged.emit()

    def _update_integrity(self, dataset) -> None:
        verified = dataset.projection_integrity == "verified_physical_injective_domain"
        self.integrity_status.setText(
            "✓ injective distortion verified" if verified else "⚠ legacy distortion unverified"
        )
        self.integrity_status.setStyleSheet(
            "color:#43d685" if verified else "color:#ff9f43;font-weight:bold"
        )
        self.accepted.blockSignals(True)
        self.accepted.setChecked(self.session.show_accepted)
        self.accepted.blockSignals(False)

    def _dot_size(self, value: int) -> None:
        self.settings.set_value("camera_marker_size", float(value))
        self.settings.persist()
        self.dot_size_value.setText(str(value))

    def _damage_opacity(self, value: int) -> None:
        opacity = float(value)/100.0
        self.settings.set_value("accepted_opacity", opacity)
        self.settings.set_value("highlight_opacity", opacity)
        self.settings.persist()
        self.damage_opacity_value.setText(f"{value}%")

    def _mesh_mode_changed(self, textured: bool) -> None:
        self.settings.set_value("mesh_mode", "textured" if textured else "grey")
        self.settings.persist()

    def _info_toggled(self, checked: bool) -> None:
        self.viewport.info_mode = checked
        self.statusBar().showMessage(
            "Info/Data active: click a mesh area" if checked else "Info/Data inactive"
        )

    def _reject_active_damage(self) -> None:
        focus = self.session.focus
        if not isinstance(focus, DamageFocus):
            self.statusBar().showMessage("No active damage to reject")
            return
        answer = QMessageBox.warning(
            self, "Reject damage",
            "Remove the active damage, its 3D paint and every reprojection from the "
            "reviewed state? Provenance remains recoverable in the Rejected manifest.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Ok:
            self.session.reject_damage(
                focus.logical_region_id, reason="reviewer_rejected_damage"
            )

    def _rebuild_merge_menu(self) -> None:
        self.merge_menu.clear()
        focus = self.session.focus
        if not isinstance(focus, DamageFocus):
            action = self.merge_menu.addAction("No active damage")
            action.setEnabled(False)
            return
        candidates = [
            value for value in self.session.damage_ids()
            if value != focus.logical_region_id
        ]
        if not candidates:
            action = self.merge_menu.addAction("No other active damage")
            action.setEnabled(False)
            return
        for damage_id in candidates:
            action = self.merge_menu.addAction(damage_id)
            action.triggered.connect(
                lambda _checked=False, value=damage_id: self._merge_active_with(value)
            )

    def _merge_active_with(self, other_id: str) -> None:
        focus = self.session.focus
        if not isinstance(focus, DamageFocus):
            return
        first = focus.logical_region_id
        answer = QMessageBox.question(
            self, "Merge connected damages",
            f"Merge {first} with {other_id}?\n\n"
            "The merge is accepted only when their accepted paint shares a real face or mesh edge. "
            "Original IDs and paint remain traceable.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Ok:
            return
        try:
            self.session.merge_damages(first, other_id)
        except Exception as exc:
            QMessageBox.warning(self, "Damages were not merged", str(exc))

    def _search(self) -> None:
        # Retained for compatibility with older automated callers. The visible
        # interface is now the navigator's Search Damage ID dialog.
        self.navigator._search()

    def _update_focus_panel(self, focus) -> None:
        if isinstance(focus, DamageFocus):
            region = self.session.dataset.regions[focus.source_region_id]
            domain = region.source_projection_domain.get("policy", "unverified")
            roundtrip = region.source_roundtrip_max_error_px
            target_kind = "target view index pending"
            if self.session.active_camera_id:
                target_masks = [
                    item for item in self.session.dataset.target_masks(
                        self.session.active_camera_id
                    )
                    if self.session.logical_region_id(item.region_id)
                    == focus.logical_region_id
                ]
                accepted_targets = sum(
                    item.status in {"accepted", "borderline"} for item in target_masks
                )
                diagnostic_targets = len(target_masks)-accepted_targets
                final_targets = sum(
                    self.session.logical_region_id(item.region_id) == focus.logical_region_id
                    for item in self.session.dataset.final_labels(
                        self.session.active_camera_id
                    ).labels
                )
                target_kind = (
                    f"camera masks accepted {accepted_targets} / diagnostic {diagnostic_targets}"
                    f" / final {final_targets}"
                )
            text = (
                f"{focus.logical_region_id} · source {region.source_camera_id} · "
                f"A {len(region.accepted_face_ids)} / diagnostic {len(region.diagnostic_face_ids)} faces · "
                f"{region.status} · {domain} · round-trip "
                f"{roundtrip if roundtrip is not None else 'n/a'} px · {target_kind}"
            )
            if not len(region.accepted_face_ids):
                text += " · The 2D annotation exists, but no accepted 3D paint is available."
            self.focus_status.setText(text)
        elif isinstance(focus, SurfaceFocus):
            self.focus_status.setText(
                f"Surface focus · face {focus.face_id} · no damage ID and no fabricated label"
            )
        else:
            self.focus_status.setText("No active focus")

    def _show_images(self) -> None:
        self.viewport.release_input()
        self.images.show()
        self.images.raise_()
        self.images.activateWindow()

    def _show_3d(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()
        self.viewport.setFocus()

    def update_navigation_tooltip(self, mapping: dict[str, str]) -> None:
        self.navigation_mode.setToolTip(
            "Orbit: left-drag rotates, middle-drag pans, double-click sets pivot. "
            "SPACE selects only at the centre crosshair; ordinary clicks keep focus unchanged. "
            "Pilot: click to capture; "
            f"move {mapping['forward']}/{mapping['left']}/{mapping['back']}/"
            f"{mapping['right']}/{mapping['down']}/{mapping['up']}."
        )

    def _show_options(self) -> None:
        self.options_dialog.open_dialog()

    def _save_review(self) -> None:
        try:
            output = self.session.save_review()
        except Exception as exc:
            QMessageBox.critical(self, "Cannot save review", str(exc))
            return
        self.statusBar().showMessage(f"Review version saved: {output}")

    def _renderer_ready(self, driver_maximum: float) -> None:
        maximum = max(2, min(64, int(driver_maximum/self.devicePixelRatioF())))
        self.dot_size.setMaximum(maximum)
        if self.settings.camera_marker_size > maximum:
            self.settings.set_value("camera_marker_size", float(maximum))
        self._settings_changed()

    def _settings_changed(self) -> None:
        self.session.set_label_mapping(self.settings.label_mapping)
        self.session.camera_marker_size = self.settings.camera_marker_size
        self.dot_size.blockSignals(True)
        self.dot_size.setValue(round(self.settings.camera_marker_size))
        self.dot_size.blockSignals(False)
        self.dot_size_value.setText(str(round(self.settings.camera_marker_size)))
        self.damage_opacity.blockSignals(True)
        self.damage_opacity.setValue(round(100*self.settings.accepted_opacity))
        self.damage_opacity.blockSignals(False)
        self.damage_opacity_value.setText(
            f"{round(100*self.settings.accepted_opacity)}%"
        )
        desired = self.settings.mesh_mode == "textured"
        self.mesh_mode.blockSignals(True)
        self.mesh_mode.setChecked(desired)
        self.mesh_mode.setText("Mesh: Textured" if desired else "Mesh: Grey")
        self.mesh_mode.blockSignals(False)
        self.viewport.apply_settings()
        if self.viewport.renderer is None:
            return
        current = bool(self.viewport.renderer.textured)
        if desired != current:
            if not self.viewport.set_textured(desired) and desired:
                self.settings.mesh_mode = "grey"
                self.mesh_mode.blockSignals(True)
                self.mesh_mode.setChecked(False)
                self.mesh_mode.setText("Mesh: Grey")
                self.mesh_mode.blockSignals(False)
        self.session.layersChanged.emit()

    def _load_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select AnnotationReprojection run_manifest.json",
            str(self.session.dataset.run_root),
            "Run manifest (run_manifest.json)",
        )
        if not path:
            return
        try:
            dataset = self.dataset_loader(Path(path))
            self.session.replace_dataset(dataset)
            self.settings.ensure_label_catalog(dataset.class_catalog)
            self.session.set_label_mapping(self.settings.label_mapping)
            self.statusBar().showMessage(f"Loaded {dataset.run_root}")
        except Exception as exc:
            QMessageBox.critical(self, "Load data failed", str(exc))

    def _export_review(self) -> None:
        default = (
            self.session.review_store.root
            / "annotation_reprojection_reviewed_overlay.json"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Export reviewed overlay", str(default), "JSON (*.json)"
        )
        if not path:
            return
        try:
            output = self.session.export_review(Path(path))
        except Exception as exc:
            QMessageBox.critical(self, "Cannot export review", str(exc))
            return
        self.statusBar().showMessage(f"Reviewed overlay written: {output}")

    def _show_inspection(self, query: InspectionQuery, direct_region_id: str | None) -> None:
        report = build_inspection_report(
            self.session.dataset, query, direct_region_id=direct_region_id
        )
        document = {
            "review_session": {
                "session_id": self.session.review_store.document["session_id"],
                "revision": self.session.review_store.revision,
                "review_root": str(self.session.review_store.root),
            },
            "query": {
                "origin": query.origin, "camera_id": query.camera_id,
                "face_id": query.face_id, "radius_m": query.radius_m,
                "point_local": None if query.point_local is None else query.point_local.tolist(),
            },
            "regions": [
                {
                    **asdict(item),
                    "source_reason_codes": list(item.source_reason_codes),
                    "target_hits": [asdict(target) for target in item.target_hits],
                    "final_hits": [
                        {**asdict(label), "normalized_vertices": label.normalized_vertices.tolist()}
                        for label in item.final_hits
                    ],
                }
                for item in report.regions
            ],
        }
        dialog = QDialog(self)
        dialog.setWindowTitle("AnnotationReprojection Info / Data — READ ONLY")
        dialog.resize(950, 700)
        text = QTextEdit()
        text.setReadOnly(True)
        text.setPlainText(json.dumps(document, indent=2, default=str))
        layout = QVBoxLayout(dialog)
        if not report.regions:
            layout.addWidget(QLabel(
                "No stored accepted, diagnostic, rejected, or ambiguous evidence was found here."
            ))
        layout.addWidget(text)
        dialog.exec()

    def closeEvent(self, event) -> None:
        try:
            if hasattr(self, "input_router"):
                self.input_router.close()
            if hasattr(self, "watchdog"):
                self.watchdog.stop()
            self.session.close()
            self.viewport.close_renderer()
        except Exception as exc:
            QMessageBox.warning(self, "Read-only verification", str(exc))
        self.images.hide()
        event.accept()
        QApplication.instance().quit()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AnnotationReprojection PySide6 real-time reviewer"
    )
    parser.add_argument("--run-name", default="annotation_reprojection_robust_v1")
    parser.add_argument("--run-manifest", type=Path)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--viewer-config", type=Path)
    parser.add_argument("--prediction-review", type=Path)
    return parser


def _configure_gl() -> None:
    fmt = QSurfaceFormat()
    fmt.setVersion(4, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = repository_root()
    _configure_gl()
    application = QApplication(sys.argv[:1])
    application.setApplicationName("AnnotationReprojection Reviewer")
    try:
        if args.prediction_review is not None:
            dataset = ViewerDataset.load_prediction_review(root, args.prediction_review)
        elif args.run_manifest is not None:
            dataset = ViewerDataset.load_selected_manifest(
                root, args.run_manifest,
                fallback_paths_file=args.paths,
                fallback_viewer_file=args.viewer_config,
            )
        else:
            dataset = ViewerDataset.load(
                root, run_name=args.run_name,
                paths_file=args.paths, viewer_file=args.viewer_config,
            )

        def load_selected(manifest: Path) -> ViewerDataset:
            if manifest.name in {
                "prediction_review.json", "prediction_review_confidence.json"
            }:
                return ViewerDataset.load_prediction_review(root, manifest)
            return ViewerDataset.load_selected_manifest(
                root, manifest,
                fallback_paths_file=args.paths,
                fallback_viewer_file=args.viewer_config,
            )

        session = ReviewSession(dataset)
        window = Reviewer3DWindow(session, dataset_loader=load_selected)
        router = ReviewerInputRouter(
            application, session, window, window.images, window.settings
        )
        watchdog = GuiWatchdog(timeout_seconds=5.0)
        heartbeat = QTimer(window)
        heartbeat.setInterval(500)
        heartbeat.setTimerType(Qt.TimerType.PreciseTimer)
        heartbeat.timeout.connect(watchdog.heartbeat)
        window.input_router = router
        window.watchdog = watchdog
        window.heartbeat = heartbeat
        watchdog.start(); heartbeat.start()
        window.show()
        return application.exec()
    except Exception as exc:
        traceback.print_exc()
        QMessageBox.critical(None, "AnnotationReprojection Reviewer", str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
