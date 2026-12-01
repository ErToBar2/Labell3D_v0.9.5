from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QAction, QColor, QImage, QImageReader, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox, QDockWidget, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow,
    QDoubleSpinBox, QMenu, QMessageBox, QPushButton, QSlider, QTextEdit, QToolButton,
    QVBoxLayout, QWidget,
)

from .qt_focus import DamageFocus, SurfaceFocus
from .qt_session import ReviewSession
from .qt_navigation import ReviewStatusBanner


@dataclass(frozen=True)
class CanvasOverlay:
    points: tuple[tuple[float, float], ...]
    color: QColor
    width: float = 3.0
    fill_alpha: int = 45
    label: str = ""
    region_id: str | None = None
    line_style: Qt.PenStyle = Qt.PenStyle.SolidLine


class FilterHistogram(QWidget):
    """Compact distribution view with visible lower/upper filter bounds."""

    def __init__(self, *, kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        if kind not in {"confidence", "area"}:
            raise ValueError(f"unknown histogram kind: {kind}")
        self.kind = kind
        self.values: tuple[float, ...] = ()
        self.minimum = 0.0
        self.maximum: float | None = None
        self.setMinimumHeight(92)
        self.setMaximumHeight(92)
        self.setToolTip(
            "Distribution of all available proposal values. Blue bars are retained; "
            "dimmed ranges are excluded by the lower or upper filter."
        )

    def set_distribution(self, values: Iterable[float]) -> None:
        cleaned = tuple(sorted(
            float(value) for value in values
            if math.isfinite(float(value)) and float(value) >= 0.0
        ))
        if cleaned != self.values:
            self.values = cleaned
            self.update()

    def set_filter(self, minimum: float, maximum: float | None) -> None:
        low = max(0.0, float(minimum))
        high = None if maximum is None else max(0.0, float(maximum))
        if low != self.minimum or high != self.maximum:
            self.minimum = low
            self.maximum = high
            self.update()

    @staticmethod
    def _transform(value: float, *, log_scale: bool) -> float:
        return math.log10(max(value, 1.0e-12)) if log_scale else value

    def _label(self, value: float) -> str:
        if self.kind == "confidence":
            return f"{100.0*value:.0f}%"
        cm2 = value*10000.0
        if cm2 >= 1000.0:
            return f"{cm2:,.0f} cm²"
        if cm2 >= 10.0:
            return f"{cm2:.1f} cm²"
        return f"{cm2:.2f} cm²"

    def paintEvent(self, event) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        plot = QRectF(
            8.0, 6.0, max(1.0, self.width()-16.0), max(1.0, self.height()-28.0)
        )
        painter.fillRect(plot, QColor(28, 33, 40))
        if not self.values:
            painter.setPen(QColor(160, 166, 176))
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "No values available")
            return

        values = np.asarray(self.values, dtype=np.float64)
        positive = values[values > 0.0]
        log_scale = bool(
            self.kind == "area"
            and len(positive)
            and positive.max()/positive.min() >= 100.0
        )
        transformed = np.asarray([
            self._transform(float(value), log_scale=log_scale) for value in values
        ])
        domain_low = float(transformed.min())
        domain_high = float(transformed.max())
        if domain_high <= domain_low:
            padding = max(0.5, abs(domain_low)*0.05)
            domain_low -= padding
            domain_high += padding
        counts, edges = np.histogram(
            transformed, bins=24, range=(domain_low, domain_high)
        )
        peak = max(1, int(counts.max()))
        bar_width = plot.width()/len(counts)
        for index, count in enumerate(counts):
            midpoint = 0.5*(edges[index]+edges[index+1])
            raw_midpoint = 10.0**midpoint if log_scale else midpoint
            retained = (
                raw_midpoint >= self.minimum
                and (self.maximum is None or raw_midpoint <= self.maximum)
            )
            height = plot.height()*float(count)/peak
            bar = QRectF(
                plot.left()+index*bar_width+0.5,
                plot.bottom()-height,
                max(1.0, bar_width-1.0),
                height,
            )
            painter.fillRect(
                bar, QColor(61, 153, 219) if retained else QColor(72, 77, 84)
            )

        def draw_threshold(value: float, color: QColor) -> None:
            transformed_value = self._transform(value, log_scale=log_scale)
            ratio = (transformed_value-domain_low)/(domain_high-domain_low)
            if 0.0 <= ratio <= 1.0:
                x = plot.left()+ratio*plot.width()
                painter.setPen(QPen(color, 2.0))
                painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

        draw_threshold(self.minimum, QColor(255, 196, 64))
        if self.maximum is not None:
            draw_threshold(self.maximum, QColor(255, 118, 92))
        painter.setPen(QColor(185, 190, 200))
        label_rect = QRectF(8.0, self.height()-20.0, self.width()-16.0, 16.0)
        painter.drawText(
            label_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._label(float(values.min())),
        )
        painter.drawText(
            label_rect,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"{self._label(float(values.max()))}  ·  n={len(values):,}",
        )


def _decode_mask_contours(document: dict) -> tuple[tuple[tuple[float, float], ...], ...]:
    try:
        import cv2
        x, y, width, height = map(int, document["roi"])
        image_height, image_width = map(int, document["size"])
        counts = [int(value) for value in document["counts"]]
        value = int(document.get("starts_with", 0))
    except (KeyError, TypeError, ValueError):
        return ()
    flat = np.empty(width*height, dtype=np.uint8)
    offset = 0
    for count in counts:
        end = min(len(flat), offset+count)
        flat[offset:end] = value
        offset = end
        value = 1-value
    if offset != len(flat):
        return ()
    mask = flat.reshape(height, width)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = []
    for contour in contours:
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        result.append(tuple(
            ((x+float(px))/image_width, (y+float(py))/image_height)
            for px, py in points
        ))
    return tuple(result)


class _ImageSignals(QObject):
    loaded = Signal(str, int, object, bool)


class _ImageTask(QRunnable):
    def __init__(self, camera_id: str, generation: int, path: Path, native: bool) -> None:
        super().__init__()
        self.camera_id = camera_id
        self.generation = generation
        self.path = path
        self.native = native
        self.signals = _ImageSignals()

    def run(self) -> None:
        reader = QImageReader(str(self.path))
        reader.setAutoTransform(True)
        if not self.native:
            size = reader.size()
            if size.isValid() and max(size.width(), size.height()) > 1800:
                factor = 1800.0/max(size.width(), size.height())
                reader.setScaledSize(QSize(
                    max(1, round(size.width()*factor)), max(1, round(size.height()*factor))
                ))
        image = reader.read()
        self.signals.loaded.emit(self.camera_id, self.generation, image, self.native)


class _SurfaceSignals(QObject):
    ready = Signal(int, object, object)


class _SurfaceTask(QRunnable):
    def __init__(self, session: ReviewSession, generation: int, focus: SurfaceFocus) -> None:
        super().__init__()
        self.session = session
        self.generation = generation
        self.focus = focus
        self.signals = _SurfaceSignals()

    def run(self) -> None:
        excluded = (
            {self.focus.anchor_camera_id} if self.focus.anchor_camera_id else set()
        )
        camera_ids = self.session.surface_view_candidates(
            self.focus, limit=(3 if excluded else 4), exclude_camera_ids=excluded
        )
        self.signals.ready.emit(self.generation, self.focus, camera_ids)


class ImageCache(QObject):
    imageReady = Signal(str, int, object, bool)

    def __init__(self, *, entries: int = 12) -> None:
        super().__init__()
        self.entries = entries
        self._cache: OrderedDict[tuple[str, bool], QImage] = OrderedDict()
        self._pending: set[tuple[str, bool, int]] = set()

    def clear(self) -> None:
        self._cache.clear()
        self._pending.clear()

    def request(self, camera_id: str, generation: int, path: Path, *, native: bool) -> None:
        key = (camera_id, native)
        if key in self._cache:
            image = self._cache.pop(key)
            self._cache[key] = image
            self.imageReady.emit(camera_id, generation, image, native)
            return
        pending = (camera_id, native, generation)
        if pending in self._pending:
            return
        self._pending.add(pending)
        task = _ImageTask(camera_id, generation, path, native)
        task.signals.loaded.connect(self._loaded)
        QThreadPool.globalInstance().start(task)

    def _loaded(self, camera_id: str, generation: int, image: QImage, native: bool) -> None:
        self._pending.discard((camera_id, native, generation))
        if not image.isNull():
            key = (camera_id, native)
            self._cache[key] = image
            while len(self._cache) > self.entries:
                self._cache.popitem(last=False)
        self.imageReady.emit(camera_id, generation, image, native)


class ImageCanvas(QWidget):
    cameraActivated = Signal(str)
    damageActivated = Signal(str)
    nativeRequested = Signal(str, int, object)
    contextRequested = Signal(object, object)
    polygonFinished = Signal(str, object)

    def __init__(self, slot: int) -> None:
        super().__init__()
        self.slot = slot
        self.camera_id: str | None = None
        self.image_path: Path | None = None
        self.image = QImage()
        self.native_loaded = False
        self.generation = 0
        self.title = "Empty"
        self.subtitle = ""
        self.overlays: tuple[CanvasOverlay, ...] = ()
        self.reticle: tuple[float, float] | None = None
        self.source = False
        self.view_mode = "focus"
        self.zoom = 1.0
        self.pan = QPointF()
        self._drag_start: QPointF | None = None
        self._pan_start = QPointF()
        self._pressed = False
        self.drawing = False
        self.draw_vertices: list[tuple[float, float]] = []
        self.draw_hover: tuple[float, float] | None = None
        self.setMinimumSize(380, 260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

    def set_content(
        self,
        *,
        camera_id: str | None,
        image_path: Path | None,
        title: str,
        subtitle: str = "",
        overlays: Iterable[CanvasOverlay] = (),
        reticle: tuple[float, float] | None = None,
        source: bool = False,
        generation: int,
    ) -> None:
        self.camera_id = camera_id
        self.image_path = image_path
        self.title = title
        self.subtitle = subtitle
        self.overlays = tuple(overlays)
        self.reticle = reticle
        self.source = source
        self.generation = generation
        self.image = QImage()
        self.native_loaded = False
        self.reset_view()
        self.update()

    def set_image(self, image: QImage, *, native: bool) -> None:
        if image.isNull():
            return
        if native or self.image.isNull():
            self.image = image
            self.native_loaded = native
            self.update()

    def reset_view(self) -> None:
        self.zoom = 1.0
        self.pan = QPointF()
        self.update()

    def fit_image(self) -> None:
        self.view_mode = "image"
        self.reset_view()

    def fit_focus(self) -> None:
        self.view_mode = "focus"
        self.reset_view()

    def _focus_bounds(self) -> QRectF:
        points = [point for overlay in self.overlays for point in overlay.points]
        if self.reticle is not None:
            points.append(self.reticle)
        if not points:
            return QRectF(0.0, 0.0, 1.0, 1.0)
        xs, ys = zip(*points)
        low_x, high_x = min(xs), max(xs)
        low_y, high_y = min(ys), max(ys)
        width = max(high_x-low_x, 0.04)
        height = max(high_y-low_y, 0.04)
        padding = max(width, height)*0.35+0.015
        return QRectF(
            max(0.0, low_x-padding), max(0.0, low_y-padding),
            min(1.0, high_x+padding)-max(0.0, low_x-padding),
            min(1.0, high_y+padding)-max(0.0, low_y-padding),
        )

    def _image_transform(self) -> tuple[float, float, QPointF]:
        content = QRectF(8.0, 38.0, max(1.0, self.width()-16.0), max(1.0, self.height()-46.0))
        bounds = self._focus_bounds() if self.view_mode == "focus" else QRectF(0, 0, 1, 1)
        aspect = self.image.height()/max(self.image.width(), 1)
        scale_x = min(content.width()/max(bounds.width(), 1e-9),
                      content.height()/max(bounds.height()*aspect, 1e-9))*self.zoom
        scale_y = scale_x*aspect
        center = bounds.center()
        origin = QPointF(
            content.center().x()-center.x()*scale_x+self.pan.x(),
            content.center().y()-center.y()*scale_y+self.pan.y(),
        )
        return scale_x, scale_y, origin

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151a20"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        frame_color = QColor("#39d77f") if self.source else QColor("#3b4652")
        painter.setPen(QPen(frame_color, 3.0 if self.source else 1.0))
        painter.drawRect(self.rect().adjusted(2, 2, -3, -3))
        painter.setPen(QColor("#e8edf2"))
        painter.drawText(12, 23, self.title)
        if self.subtitle:
            painter.setPen(QColor("#aeb9c4"))
            painter.drawText(self.width()-280, 23, self.subtitle)
        if self.camera_id is None:
            painter.setPen(QColor("#788591"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No safe view")
            return
        if self.image.isNull():
            painter.setPen(QColor("#788591"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Loading image…")
            return
        scale_x, scale_y, origin = self._image_transform()
        target = QRectF(origin.x(), origin.y(), scale_x, scale_y)
        painter.drawImage(target, self.image)
        for overlay in self.overlays:
            if len(overlay.points) < 2:
                continue
            path = QPainterPath()
            first = overlay.points[0]
            path.moveTo(origin.x()+first[0]*scale_x, origin.y()+first[1]*scale_y)
            for x, y in overlay.points[1:]:
                path.lineTo(origin.x()+x*scale_x, origin.y()+y*scale_y)
            path.closeSubpath()
            fill = QColor(overlay.color)
            fill.setAlpha(overlay.fill_alpha)
            painter.fillPath(path, fill)
            pen = QPen(overlay.color, overlay.width)
            pen.setStyle(overlay.line_style)
            painter.setPen(pen)
            painter.drawPath(path)
        if self.reticle is not None:
            x = origin.x()+self.reticle[0]*scale_x
            y = origin.y()+self.reticle[1]*scale_y
            painter.setPen(QPen(QColor("#39d77f"), 2.5))
            painter.drawLine(QPointF(x-12, y), QPointF(x+12, y))
            painter.drawLine(QPointF(x, y-12), QPointF(x, y+12))
        if self.drawing and self.draw_vertices:
            points = list(self.draw_vertices)
            if self.draw_hover is not None:
                points.append(self.draw_hover)
            painter.setPen(QPen(QColor("#ff4fd8"), 2.5))
            for first, second in zip(points, points[1:]):
                painter.drawLine(
                    QPointF(origin.x()+first[0]*scale_x, origin.y()+first[1]*scale_y),
                    QPointF(origin.x()+second[0]*scale_x, origin.y()+second[1]*scale_y),
                )
            painter.setBrush(QColor("#ff4fd8"))
            for x, y in self.draw_vertices:
                painter.drawEllipse(QPointF(origin.x()+x*scale_x, origin.y()+y*scale_y), 3.5, 3.5)

    def wheelEvent(self, event) -> None:
        if self.camera_id is None:
            return
        before_scale_x, before_scale_y, before_origin = self._image_transform()
        pointer = event.position()
        normalized = QPointF(
            (pointer.x()-before_origin.x())/before_scale_x,
            (pointer.y()-before_origin.y())/before_scale_y,
        )
        factor = math.pow(1.15, event.angleDelta().y()/120.0)
        self.zoom = min(30.0, max(0.25, self.zoom*factor))
        after_scale_x, after_scale_y, after_origin = self._image_transform()
        projected = QPointF(
            after_origin.x()+normalized.x()*after_scale_x,
            after_origin.y()+normalized.y()*after_scale_y,
        )
        self.pan += pointer-projected
        if self.zoom >= 2.0 and not self.native_loaded and self.image_path is not None:
            self.nativeRequested.emit(self.camera_id, self.generation, self.image_path)
        self.update()

    def mousePressEvent(self, event) -> None:
        if self.drawing:
            if event.button() == Qt.MouseButton.RightButton:
                if self.draw_vertices:
                    self.draw_vertices.pop(); self.update()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                point = self._normalized_at(event.position())
                if point is not None:
                    self.draw_vertices.append(point); self.update()
                return
        if event.button() == Qt.MouseButton.RightButton:
            self.contextRequested.emit(self, event.globalPosition().toPoint())
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self._drag_start = event.position()
            self._pan_start = QPointF(self.pan)

    def mouseMoveEvent(self, event) -> None:
        if self.drawing:
            self.draw_hover = self._normalized_at(event.position())
            self.update(); return
        if self._pressed and self._drag_start is not None:
            self.pan = self._pan_start+(event.position()-self._drag_start)
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_start is not None:
            moved = (event.position()-self._drag_start).manhattanLength()
            self._pressed = False
            if moved < 5.0 and self.camera_id is not None:
                self.cameraActivated.emit(self.camera_id)
            self._drag_start = None

    def mouseDoubleClickEvent(self, event) -> None:
        if self.drawing and event.button() == Qt.MouseButton.LeftButton:
            point = self._normalized_at(event.position())
            if point is not None and (
                not self.draw_vertices or np.linalg.norm(np.asarray(point)-self.draw_vertices[-1]) > 1e-6
            ):
                self.draw_vertices.append(point)
            if self.camera_id is not None and len(self.draw_vertices) >= 3:
                vertices = tuple(self.draw_vertices)
                self.stop_drawing()
                self.polygonFinished.emit(self.camera_id, vertices)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            region_id = self.overlay_at(event.position())
            if region_id is not None:
                self.damageActivated.emit(region_id)
                event.accept()
                return
        self.reset_view()

    def _normalized_at(self, position: QPointF) -> tuple[float, float] | None:
        if self.image.isNull() or self.camera_id is None:
            return None
        scale_x, scale_y, origin = self._image_transform()
        x = (position.x()-origin.x())/max(scale_x, 1e-9)
        y = (position.y()-origin.y())/max(scale_y, 1e-9)
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            return float(x), float(y)
        return None

    def overlay_at(self, position: QPointF) -> str | None:
        point = self._normalized_at(position)
        if point is None:
            return None
        from shapely.geometry import Point, Polygon
        for overlay in reversed(self.overlays):
            if overlay.region_id and len(overlay.points) >= 3:
                try:
                    if Polygon(overlay.points).covers(Point(point)):
                        return overlay.region_id
                except Exception:
                    continue
        return None

    def start_drawing(self) -> None:
        self.drawing = self.camera_id is not None
        self.draw_vertices.clear(); self.draw_hover = None; self.update()

    def stop_drawing(self) -> None:
        self.drawing = False; self.draw_vertices.clear(); self.draw_hover = None; self.update()


class ImageReviewWindow(QMainWindow):
    def __init__(self, session: ReviewSession) -> None:
        super().__init__()
        self.session = session
        self.setWindowTitle("AnnotationReprojection — Four-View Inspection")
        self.resize(1500, 900)
        self.generation = 0
        self.cache = ImageCache(entries=12)
        self.cache.imageReady.connect(self._image_ready)
        self.canvases = tuple(ImageCanvas(index) for index in range(4))
        self._paged_logical_id: str | None = None
        self._loaded_image_slots = 4
        self._image_page = 0
        self._image_page_count = 1
        self._has_more_images = False
        self._keep_active_restriction_visible = False
        self._prediction_observations_by_camera: dict[
            str, tuple[tuple[str, dict], ...]
        ] = {}
        self._rebuild_prediction_observation_index()
        for canvas in self.canvases:
            canvas.cameraActivated.connect(session.set_camera)
            canvas.damageActivated.connect(session.activate_damage_id)
            canvas.contextRequested.connect(self._canvas_context)
            canvas.polygonFinished.connect(self._new_polygon)
            canvas.nativeRequested.connect(
                lambda camera_id, generation, path: self.cache.request(
                    camera_id, generation, Path(path), native=True
                )
            )
        header = QHBoxLayout()
        self.status_banner = ReviewStatusBanner(session, show_history=True)
        self.navigator = self.status_banner.navigator
        self.filters_button = QPushButton("Filters")
        self.filters_button.setCheckable(True)
        self.fit_focus_button = QPushButton("Fit focus")
        self.fit_image_button = QPushButton("Fit image")
        self.all_labels = QCheckBox("Show all verified labels")
        self.all_labels.setChecked(session.show_all_verified_labels)
        self.source_labels = QCheckBox("Source annotation")
        self.source_labels.setChecked(session.show_source_annotations)
        self.final_labels = QCheckBox("Final label")
        self.final_labels.setChecked(session.show_final_labels)
        self.status = QLabel("Source view available while the alternate index is built")
        self.show_restrictions = QPushButton("Show restriction suggestions")
        self.show_restrictions.setCheckable(True)
        self.apply_restriction = QPushButton("Use suggestion for selected image")
        self.apply_all_restrictions = QPushButton("Use all suggestions")
        self.apply_restriction.setEnabled(False)
        self.apply_all_restrictions.setEnabled(False)
        self.apply_restriction.setVisible(False)
        self.apply_all_restrictions.setVisible(False)
        self.previous_image_page = QPushButton("Previous images")
        self.next_image_page = QPushButton("Next images")
        self.load_more_images = QPushButton("Load 4 more images")
        self.image_page_status = QLabel("Page 1 / 1")
        self.new_damage = QPushButton("New damage")
        self.new_damage.setCheckable(True)
        self.new_damage.setToolTip(
            "Draw on any populated image: left-click points, RMB undo, double-click finish"
        )
        self.reproject = QToolButton()
        self.reproject.setText("Reproject")
        self.reproject.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        reproject_menu = QMenu(self.reproject)
        current = reproject_menu.addAction("Current damage")
        all_new = reproject_menu.addAction("All new damages")
        reproject_menu.addSeparator()
        cancel = reproject_menu.addAction("Cancel running job")
        current.triggered.connect(self._reproject_current)
        all_new.triggered.connect(
            lambda: session.start_projection(session.new_damage_ids(), exhaustive=True)
        )
        cancel.triggered.connect(session.cancel_projection)
        self.reproject.setMenu(reproject_menu)
        header.addWidget(self.filters_button)
        header.addWidget(self.new_damage)
        header.addWidget(self.reproject)
        header.addWidget(self.fit_focus_button)
        header.addWidget(self.fit_image_button)
        header.addWidget(self.source_labels)
        header.addWidget(self.final_labels)
        header.addWidget(self.all_labels)
        header.addWidget(self.show_restrictions)
        header.addWidget(self.apply_restriction)
        header.addWidget(self.apply_all_restrictions)
        header.addWidget(self.previous_image_page)
        header.addWidget(self.image_page_status)
        header.addWidget(self.next_image_page)
        header.addWidget(self.load_more_images)
        header.addStretch(1)
        header.addWidget(self.status)
        grid = QGridLayout()
        for index, canvas in enumerate(self.canvases):
            grid.addWidget(canvas, index//2, index%2)
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self.status_banner)
        layout.addLayout(header)
        layout.addLayout(grid, 1)
        self.setCentralWidget(central)
        self._build_filters_dock()
        self._build_quality_dock()
        self.fit_focus_button.clicked.connect(
            lambda: [canvas.fit_focus() for canvas in self.canvases]
        )
        self.fit_image_button.clicked.connect(
            lambda: [canvas.fit_image() for canvas in self.canvases]
        )
        self.all_labels.toggled.connect(self._all_labels_changed)
        self.source_labels.toggled.connect(self._source_labels_changed)
        self.final_labels.toggled.connect(self._final_labels_changed)
        self.new_damage.toggled.connect(self._drawing_toggled)
        self.show_restrictions.toggled.connect(self._show_restrictions_changed)
        self.apply_restriction.clicked.connect(self._apply_selected_restriction)
        self.apply_all_restrictions.clicked.connect(self._apply_all_restrictions)
        self.previous_image_page.clicked.connect(lambda: self._change_image_page(-1))
        self.next_image_page.clicked.connect(lambda: self._change_image_page(1))
        self.load_more_images.clicked.connect(self._load_more_images)
        self.filters_button.toggled.connect(self.filters_dock.setVisible)
        self.filters_dock.visibilityChanged.connect(self.filters_button.setChecked)
        if session.dataset.analysis_mode == "independent_prediction_review":
            self.filters_button.setChecked(True)
        session.focusChanged.connect(self.refresh)
        session.cameraChanged.connect(lambda _camera: self._update_restriction_controls())
        session.indexChanged.connect(lambda _: self.refresh(session.focus))
        session.datasetChanged.connect(self._dataset_changed)
        session.statusChanged.connect(self.status.setText)
        session.projectionProgress.connect(self._projection_progress)
        session.projectionRunningChanged.connect(
            lambda running: self.reproject.setText("Reproject (running)" if running else "Reproject")
        )
        session.filtersChanged.connect(self._filters_changed)
        session.labelMappingChanged.connect(self._rebuild_class_filters)
        session.reviewChanged.connect(self._update_quality_dock)
        session.reviewChanged.connect(lambda: self.refresh(session.focus))
        self._filters_changed()

    def _rebuild_prediction_observation_index(self) -> None:
        """Index source masks for 2D double-click activation without decoding them."""

        if self.session.dataset.review_mode != "prediction_inspection":
            self._prediction_observations_by_camera = {}
            return
        unique: dict[tuple[str, str, str], dict] = {}
        for logical in self.session.all_damage_ids():
            for source_id in self.session.source_region_ids(logical):
                region = self.session.dataset.regions.get(source_id)
                if region is None:
                    continue
                for observation in region.contributing_observations:
                    camera_id = str(observation.get("source_camera_id", ""))
                    if not camera_id:
                        continue
                    parent = str(observation.get(
                        "parent_component_id", observation.get("component_id", "")
                    ))
                    key = (logical, camera_id, parent)
                    previous = unique.get(key)
                    if previous is None or int(observation.get(
                        "mapped_pixel_count", 0
                    )) > int(previous.get("mapped_pixel_count", 0)):
                        unique[key] = observation
        grouped: dict[str, list[tuple[str, dict]]] = {}
        for (logical, camera_id, _parent), observation in unique.items():
            grouped.setdefault(camera_id, []).append((logical, observation))
        self._prediction_observations_by_camera = {
            camera_id: tuple(sorted(values, key=lambda value: (
                value[0], str(value[1].get("component_id", ""))
            )))
            for camera_id, values in grouped.items()
        }

    def _prediction_overlays_for_camera(
        self, camera_id: str, active_logical: str,
    ) -> list[CanvasOverlay]:
        overlays: list[CanvasOverlay] = []
        # Draw alternatives first and the active prediction last so its edge
        # remains legible and a coincident double-click keeps the active item.
        observations = sorted(
            self._prediction_observations_by_camera.get(camera_id, ()),
            key=lambda value: (value[0] == active_logical, value[0]),
        )
        for logical, observation in observations:
            if not self.session.damage_matches_filters(logical):
                continue
            if self.session.review_store.observation_suppressed(logical, camera_id):
                continue
            active = logical == active_logical
            color = QColor("#ffd34f") if active else QColor("#168bff")
            contours = _decode_mask_contours(
                dict(observation.get("source_mask_rle", {}))
            )
            if not contours and len(observation.get("normalized_polygon", [])) >= 3:
                contours = (tuple(
                    tuple(map(float, point))
                    for point in observation["normalized_polygon"]
                ),)
            overlays.extend(CanvasOverlay(
                points=contour,
                color=color,
                width=3.0 if active else 1.8,
                fill_alpha=52 if active else 24,
                label="active prediction" if active else "prediction",
                region_id=logical,
            ) for contour in contours)
        return overlays

    def _active_restriction_context(self):
        focus = self.session.focus
        camera_id = self.session.active_camera_id
        if not isinstance(focus, DamageFocus) or not camera_id:
            return None, None, ()
        proposals = self.session.spatial_restriction_proposals(
            focus.logical_region_id, camera_id
        )
        return focus, camera_id, proposals

    def _update_restriction_controls(self) -> None:
        focus, camera_id, proposals = self._active_restriction_context()
        all_proposals = (
            self.session.spatial_restriction_proposals_for_damage(
                focus.logical_region_id
            ) if focus is not None else ()
        )
        has_proposals = bool(all_proposals)
        if not has_proposals and self.show_restrictions.isChecked():
            self.show_restrictions.setChecked(False)
        self.show_restrictions.setEnabled(has_proposals)
        self.show_restrictions.setText(
            ("Hide" if self.show_restrictions.isChecked() else "Show")
            + f" restriction suggestions ({len(all_proposals)})"
            if has_proposals else "No restriction suggestions"
        )
        decisions = [
            self.session.spatial_restriction_decision(item) for item in proposals
        ]
        incompatible_source = any(
            item.get("observation_kind") == "source_annotation"
            and not item.get("source_projection_compatible")
            for item in proposals
        )
        visible = self.show_restrictions.isChecked() and has_proposals
        unapplied_selected = any(
            (item or {}).get("decision") != "apply" for item in decisions
        )
        unapplied_all = any(
            (self.session.spatial_restriction_decision(item) or {}).get("decision")
            != "apply" for item in all_proposals
        )
        all_compatible = not any(
            item.get("observation_kind") == "source_annotation"
            and not item.get("source_projection_compatible")
            for item in all_proposals
        )
        self.apply_restriction.setVisible(visible)
        self.apply_all_restrictions.setVisible(visible)
        self.apply_restriction.setEnabled(
            visible and bool(proposals) and unapplied_selected and not incompatible_source
        )
        self.apply_all_restrictions.setEnabled(
            visible and unapplied_all and all_compatible
        )
        if not proposals:
            message = "No spatial restriction proposal for the active damage and image"
        else:
            states = sorted({
                str(item.get("decision", "undecided")) if item else "undecided"
                for item in decisions
            })
            message = (
                f"{len(proposals)} proposal(s) in {camera_id}; current decision: "
                + ", ".join(states)
            )
            if incompatible_source:
                message += "; GT proposal has no safe single-component projection polygon"
        self.apply_restriction.setToolTip(message)
        self.apply_all_restrictions.setToolTip(
            f"Apply every available suggestion for this 3D damage as one undoable action"
        )

    def _show_restrictions_changed(self, visible: bool) -> None:
        self.session.set_spatial_restrictions_visible(visible)
        self._update_restriction_controls()

    def _apply_selected_restriction(self) -> None:
        focus, camera_id, proposals = self._active_restriction_context()
        if focus is None or camera_id is None or not proposals:
            return
        self._keep_active_restriction_visible = True
        try:
            self.session.decide_spatial_restriction(
                focus.logical_region_id, camera_id, "apply"
            )
        except Exception as exc:
            self._keep_active_restriction_visible = False
            QMessageBox.warning(self, "Restriction not applied", str(exc))
            return
        self.refresh(self.session.focus)

    def _apply_all_restrictions(self) -> None:
        focus = self.session.focus
        if not isinstance(focus, DamageFocus):
            return
        self._keep_active_restriction_visible = True
        try:
            self.session.apply_all_spatial_restrictions(focus.logical_region_id)
        except Exception as exc:
            self._keep_active_restriction_visible = False
            QMessageBox.warning(self, "Restrictions not applied", str(exc))
            return
        self.refresh(self.session.focus)

    def _restriction_overlays(
        self, logical_region_id: str, camera_id: str, *, source: bool
    ) -> tuple[list[CanvasOverlay], str | None]:
        if not self.session.show_spatial_restrictions:
            return [], None
        proposals = self.session.spatial_restriction_proposals(
            logical_region_id, camera_id
        )
        if not proposals:
            return [], None
        overlays: list[CanvasOverlay] = []
        states = []
        for proposal in proposals:
            decision = self.session.spatial_restriction_decision(proposal)
            state = str(decision.get("decision")) if decision else "undecided"
            states.append(state)
            if not source:
                overlays.extend(
                    CanvasOverlay(
                        points=tuple(tuple(map(float, point)) for point in contour),
                        color=QColor("#ff9f43"), width=3.0, fill_alpha=18,
                        label="complete physical projection",
                        region_id=logical_region_id,
                    )
                    for contour in proposal.get("physical_components", [])
                )
            proposal_color = (
                QColor("#39d77f") if state == "apply"
                else QColor("#8b949e") if state == "keep_physical"
                else QColor("#38d9ff")
            )
            overlays.extend(
                CanvasOverlay(
                    points=tuple(tuple(map(float, point)) for point in contour),
                    color=proposal_color, width=3.0, fill_alpha=0,
                    label="suggested learnable restriction",
                    region_id=logical_region_id,
                    line_style=Qt.PenStyle.DashLine,
                )
                for contour in proposal.get("proposed_components", [])
            )
        return overlays, "restriction: " + ", ".join(sorted(set(states)))

    def update_history_tooltips(self, mapping: dict[str, str]) -> None:
        self.status_banner.update_tooltips(mapping)

    def _update_image_paging_controls(self, *, damage_focus: bool) -> None:
        self.image_page_status.setText(
            f"Page {self._image_page + 1} / {self._image_page_count}"
            if damage_focus else "Page 1 / 1"
        )
        self.previous_image_page.setEnabled(damage_focus and self._image_page > 0)
        self.next_image_page.setEnabled(
            damage_focus and self._image_page + 1 < self._image_page_count
        )
        self.load_more_images.setEnabled(damage_focus and self._has_more_images)

    def _change_image_page(self, offset: int) -> None:
        target = min(
            max(0, self._image_page + int(offset)), self._image_page_count - 1
        )
        if target == self._image_page:
            return
        self._image_page = target
        self.refresh(self.session.focus)

    def _load_more_images(self) -> None:
        if not isinstance(self.session.focus, DamageFocus) or not self._has_more_images:
            return
        comparison = self.session.dataset.analysis_mode == "surface_comparison"
        page_size = 3 if comparison else 4
        self._loaded_image_slots += page_size
        self._image_page = max(0, self._loaded_image_slots // page_size - 1)
        self.refresh(self.session.focus)

    def _comparison_entries(self, focus: DamageFocus) -> list[dict]:
        """Build one immutable GT panel and up to three prediction panels.

        Prediction observations are grouped by source camera so every mapped
        prediction region present in an image is drawn together.  Pagination
        changes only the three prediction panels; the GT source panel remains
        pinned in the first slot.
        """

        instance = self.session.dataset.comparison_instances.get(
            focus.logical_region_id, {}
        )
        entries: list[dict] = []
        ground_truth = instance.get("ground_truth", {})
        gt_camera_id = str(ground_truth.get("source_camera_id", ""))
        gt_camera = self.session.dataset.cameras.get(gt_camera_id)
        gt_polygon = ground_truth.get("normalized_polygon", [])
        gt_overlays = []
        if len(gt_polygon) >= 3:
            gt_overlays.append(CanvasOverlay(
                points=tuple(tuple(map(float, point)) for point in gt_polygon),
                color=QColor(255, 212, 0), width=3.0, fill_alpha=45,
                label="ground-truth annotation",
                region_id=focus.logical_region_id,
            ))
        entries.append({
            "camera": gt_camera,
            "title": f"GT annotation — {gt_camera_id}" if gt_camera_id else "GT annotation unavailable",
            "subtitle": str(instance.get("match_label", "mapped ground truth")),
            "overlays": gt_overlays,
            "source": True,
        })

        by_camera: dict[str, list[dict]] = {}
        for raw in instance.get("prediction_observations", []):
            if not isinstance(raw, dict):
                continue
            camera_id = str(raw.get("source_camera_id", ""))
            if not camera_id or self.session.review_store.observation_suppressed(
                focus.logical_region_id, camera_id
            ):
                continue
            by_camera.setdefault(camera_id, []).append(raw)
        ordered = sorted(by_camera.items(), key=lambda item: (
            -sum(int(value.get("mapped_pixel_count", 0)) for value in item[1]),
            item[0],
        ))
        self._has_more_images = len(ordered) > self._loaded_image_slots
        loaded = ordered[:self._loaded_image_slots]
        self._image_page_count = max(1, math.ceil(len(loaded) / 3))
        self._image_page = min(self._image_page, self._image_page_count - 1)
        page = loaded[self._image_page * 3:(self._image_page + 1) * 3]
        for camera_id, observations in page:
            camera = self.session.dataset.cameras.get(camera_id)
            overlays: list[CanvasOverlay] = []
            prediction_ids: set[str] = set()
            for observation in observations:
                prediction_id = str(observation.get("prediction_id", "prediction"))
                prediction_ids.add(prediction_id)
                contours = _decode_mask_contours(
                    dict(observation.get("source_mask_rle", {}))
                )
                if not contours and len(observation.get("normalized_polygon", [])) >= 3:
                    contours = [tuple(
                        tuple(map(float, point))
                        for point in observation["normalized_polygon"]
                    )]
                overlays.extend(CanvasOverlay(
                    points=contour, color=QColor(22, 139, 255), width=2.5,
                    fill_alpha=38, label=f"prediction {prediction_id}",
                    region_id=focus.logical_region_id,
                ) for contour in contours)
            mapped_pixels = sum(
                int(value.get("mapped_pixel_count", 0)) for value in observations
            )
            entries.append({
                "camera": camera,
                "title": f"Prediction evidence — {camera_id}",
                "subtitle": (
                    f"{len(prediction_ids)} prediction region(s); "
                    f"{mapped_pixels} mapped pixels"
                ),
                "overlays": overlays,
                "source": False,
            })
        return entries

    def _build_quality_dock(self) -> None:
        self.quality_dock = QDockWidget("Automatic quality explanation", self)
        self.quality_dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self.quality_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        title = QWidget(); title_layout = QHBoxLayout(title)
        title_layout.setContentsMargins(6, 2, 6, 2)
        self.quality_toggle = QToolButton()
        self.quality_toggle.setText("Automatic quality explanation ▸")
        self.quality_toggle.setCheckable(True)
        self.quality_toggle.setToolTip(
            "Show the pipeline's recorded Needs Review / low-quality explanation"
        )
        title_layout.addWidget(self.quality_toggle); title_layout.addStretch(1)
        self.quality_dock.setTitleBarWidget(title)
        self.quality_text = QTextEdit()
        self.quality_text.setReadOnly(True)
        self.quality_text.setMinimumHeight(100)
        self.quality_dock.setWidget(self.quality_text)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.quality_dock)
        self.quality_toggle.toggled.connect(self._quality_expanded)
        self._quality_expanded(False)
        self._update_quality_dock()

    def _quality_expanded(self, expanded: bool) -> None:
        self.quality_text.setVisible(expanded)
        self.quality_toggle.setText(
            "Automatic quality explanation ▾" if expanded
            else "Automatic quality explanation ▸"
        )
        self.quality_dock.setMinimumHeight(28 if not expanded else 120)
        self.quality_dock.setMaximumHeight(28 if not expanded else 16777215)
        if expanded:
            self.resizeDocks([self.quality_dock], [240], Qt.Orientation.Vertical)

    @staticmethod
    def _format_quality_value(value) -> str:
        if value is None:
            return "N/A"
        if isinstance(value, float):
            return f"{value:.4g}"
        if isinstance(value, (list, tuple)):
            return ", ".join(map(str, value)) or "none"
        return str(value)

    def _update_quality_dock(self, *_args) -> None:
        focus = self.session.focus
        if not isinstance(focus, DamageFocus):
            self.quality_text.setPlainText("No active damage.")
            return
        details = self.session.status_details(focus.logical_region_id)
        lines = [
            f"Damage: {focus.logical_region_id}",
            f"Effective status: {details.get('effective_status')}",
            f"Source baseline: {details.get('baseline_status')}",
            f"Status origin: {details.get('status_origin')}",
            f"Explanation: {details.get('status_reason')}",
        ]
        records = details.get("quality_diagnostics", [])
        if not records:
            lines.extend(("", "No automatic quality explanation was recorded for this run."))
        for index, record in enumerate(records, 1):
            lines.extend(("", f"Recorded quality evidence {index}:"))
            for key in (
                "effective_instance_quality", "source_observation_quality",
                "geometry_confidence", "review_state", "reason_codes",
            ):
                if key in record:
                    lines.append(
                        f"  {key.replace('_', ' ').title()}: "
                        f"{self._format_quality_value(record.get(key))}"
                    )
            reference = record.get("active_source_reference")
            if isinstance(reference, dict):
                lines.append(
                    "  Active source reference: "
                    + self._format_quality_value(reference.get("reference_type"))
                    + (
                        f" — {reference.get('camera_id')}"
                        if reference.get("camera_id") else ""
                    )
                )
            for text in record.get("reason_text", []):
                lines.append(f"  Comment: {text}")
            for factor in record.get("primary_limiting_factors", []):
                if isinstance(factor, dict):
                    lines.append(
                        "  Limiting factor: "
                        + str(factor.get("text") or factor.get("metric") or factor)
                    )
            for check in record.get("checks", []):
                if isinstance(check, dict) and check.get("result") != "pass":
                    lines.append(
                        "  Failed check: "
                        f"{check.get('metric', 'unknown')}="
                        f"{self._format_quality_value(check.get('value'))} "
                        f"({check.get('comparison', 'threshold')} "
                        f"{self._format_quality_value(check.get('threshold'))})"
                    )
            for key, value in sorted(record.get("dimension_scores", {}).items()):
                lines.append(f"  {key.title()} score: {self._format_quality_value(value)}")
            for key, value in sorted(record.get("target_observation_counts", {}).items()):
                lines.append(f"  Target {key}: {self._format_quality_value(value)}")
            for section_name in (
                "measurements", "thresholds", "decision_evidence", "quality_thresholds"
            ):
                section = record.get(section_name)
                if isinstance(section, dict):
                    for key, value in sorted(section.items()):
                        if isinstance(value, dict):
                            for nested_key, nested_value in sorted(value.items()):
                                lines.append(
                                    f"  {section_name}/{key}/{nested_key}: "
                                    f"{self._format_quality_value(nested_value)}"
                                )
                        else:
                            lines.append(
                                f"  {section_name}/{key}: {self._format_quality_value(value)}"
                            )
            legacy = record.get("source_learnability", {})
            if isinstance(legacy, dict):
                for key, value in sorted(legacy.get("metrics", {}).items()):
                    lines.append(f"  Source {key}: {self._format_quality_value(value)}")
        self.quality_text.setPlainText("\n".join(lines))

    def _build_filters_dock(self) -> None:
        self.filters_dock = QDockWidget("Damage filters", self)
        self.filters_dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea)
        self.filters_dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        self.filters_dock.setMinimumWidth(230)
        panel = QWidget(); layout = QVBoxLayout(panel)
        status_group = QGroupBox("Status"); status_layout = QVBoxLayout(status_group)
        self.status_filter_boxes = {}
        labels = {
            "accepted": "Accepted", "needs_review": "Needs Review",
            "low_quality_source": "Low-quality Source", "unreviewed": "Unreviewed",
            "rejected": "Rejected",
        }
        for status, label in labels.items():
            box = QCheckBox(label)
            box.setChecked(status in self.session.status_filters)
            box.toggled.connect(
                lambda enabled, value=status: self.session.set_status_filter(value, enabled)
            )
            self.status_filter_boxes[status] = box; status_layout.addWidget(box)
            if (
                self.session.dataset.review_mode == "prediction_inspection"
                and status == "low_quality_source"
            ):
                box.hide()
        layout.addWidget(status_group)
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(separator)
        self.visibility_filter_box = QCheckBox("2D Visibility")
        self.visibility_filter_box.setChecked(self.session.filter_2d_visibility)
        self.visibility_filter_box.setToolTip(
            "Checked: hide projected/source observations that fail the current "
            "fast stored-metric visibility gates. Damages with no remaining visible 2D label leave "
            "the synchronized ID queue and cannot be activated in 3D."
        )
        self.visibility_filter_box.toggled.connect(
            self.session.set_2d_visibility_filter
        )
        layout.addWidget(self.visibility_filter_box)
        if self.session.dataset.review_mode == "prediction_inspection":
            self.visibility_filter_box.hide()
        self.class_group = QGroupBox("Damage class")
        self.class_layout = QVBoxLayout(self.class_group)
        self.class_filter_boxes: dict[int, QCheckBox] = {}
        layout.addWidget(self.class_group)
        confidence_group = QGroupBox("Confidence")
        confidence_layout = QVBoxLayout(confidence_group)
        self.confidence_histogram = FilterHistogram(kind="confidence")
        self.minimum_confidence = QDoubleSpinBox()
        self.minimum_confidence.setRange(0.0, 100.0)
        self.minimum_confidence.setDecimals(1)
        self.minimum_confidence.setSuffix("% minimum")
        self.maximum_confidence = QDoubleSpinBox()
        self.maximum_confidence.setRange(0.0, 100.0)
        self.maximum_confidence.setDecimals(1)
        self.maximum_confidence.setSuffix("% maximum (0 = none)")
        self.confidence_summary = QLabel(
            "Raw connected-region model score; not a calibrated probability of correctness."
        )
        self.confidence_summary.setWordWrap(True)
        self.minimum_confidence.valueChanged.connect(self._confidence_changed)
        self.maximum_confidence.valueChanged.connect(self._confidence_changed)
        confidence_layout.addWidget(self.confidence_histogram)
        confidence_layout.addWidget(self.minimum_confidence)
        confidence_layout.addWidget(self.maximum_confidence)
        confidence_layout.addWidget(self.confidence_summary)
        layout.addWidget(confidence_group)
        if self.session.dataset.review_mode != "prediction_inspection":
            confidence_group.hide()
        size_group = QGroupBox("3D metric area")
        size_layout = QVBoxLayout(size_group)
        self.area_histogram = FilterHistogram(kind="area")
        self.minimum_area = QDoubleSpinBox()
        self.minimum_area.setRange(0.0, 1000000000.0)
        self.minimum_area.setDecimals(2); self.minimum_area.setSuffix(" cm² minimum")
        self.maximum_area = QDoubleSpinBox()
        self.maximum_area.setRange(0.0, 1000000000.0)
        self.maximum_area.setDecimals(2); self.maximum_area.setSuffix(" cm² maximum (0 = none)")
        self.area_summary = QLabel("No metric-area restriction")
        self.area_summary.setWordWrap(True)
        self.minimum_area.valueChanged.connect(self._metric_area_changed)
        self.maximum_area.valueChanged.connect(self._metric_area_changed)
        size_layout.addWidget(self.area_histogram)
        size_layout.addWidget(self.minimum_area); size_layout.addWidget(self.maximum_area)
        size_layout.addWidget(self.area_summary); layout.addWidget(size_group)
        layout.addStretch(1)
        self.filters_dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.filters_dock)
        self.filters_dock.hide()
        self._rebuild_class_filters()

    def _rebuild_class_filters(self) -> None:
        while self.class_layout.count():
            item = self.class_layout.takeAt(0)
            if item.widget(): item.widget().deleteLater()
        self.class_filter_boxes = {}
        counts = self.session.filter_counts()["classes"]
        for class_id, record in sorted(self.session.label_mapping().items()):
            color = self.session.class_color(class_id)
            box = QCheckBox(f"{record['name']} ({counts.get(class_id, 0)})")
            box.setStyleSheet(
                "QCheckBox::indicator:checked{background:#%02X%02X%02X;}" % color
            )
            box.setChecked(class_id in self.session.class_filters)
            box.toggled.connect(
                lambda enabled, value=class_id: self.session.set_class_filter(value, enabled)
            )
            self.class_filter_boxes[class_id] = box; self.class_layout.addWidget(box)

    def _filters_changed(self) -> None:
        counts = self.session.filter_counts()
        labels = {
            "accepted": "Accepted", "needs_review": "Needs Review",
            "low_quality_source": "Low-quality Source", "unreviewed": "Unreviewed",
            "rejected": "Rejected",
        }
        for status, box in self.status_filter_boxes.items():
            box.blockSignals(True)
            box.setText(f"{labels[status]} ({counts['statuses'].get(status, 0)})")
            box.setChecked(status in self.session.status_filters)
            box.blockSignals(False)
        for class_id, box in self.class_filter_boxes.items():
            record = self.session.label_mapping()[class_id]
            box.blockSignals(True)
            box.setText(f"{record['name']} ({counts['classes'].get(class_id, 0)})")
            box.setChecked(class_id in self.session.class_filters)
            box.blockSignals(False)
        visibility = counts["visibility"]
        self.visibility_filter_box.blockSignals(True)
        self.visibility_filter_box.setText(
            "2D Visibility "
            f"({visibility['hidden_damages']} 3D instances filtered out) "
            f"({visibility['invisible_observations']} invisible projected + source labels)"
        )
        self.visibility_filter_box.setChecked(self.session.filter_2d_visibility)
        self.visibility_filter_box.blockSignals(False)
        metric = counts.get("metric_area", {})
        self.minimum_area.blockSignals(True); self.maximum_area.blockSignals(True)
        self.minimum_area.setValue(float(metric.get("minimum_m2", 0.0))*10000.0)
        maximum = metric.get("maximum_m2")
        self.maximum_area.setValue(0.0 if maximum is None else float(maximum)*10000.0)
        self.minimum_area.blockSignals(False); self.maximum_area.blockSignals(False)
        self.area_summary.setText(
            f"{int(metric.get('hidden_damages', 0))} proposal(s) hidden; "
            f"{int(metric.get('unavailable_fail_open', 0))} unavailable areas remain visible."
        )
        self.area_histogram.set_distribution(self.session.metric_area_distribution_m2())
        self.area_histogram.set_filter(
            float(metric.get("minimum_m2", 0.0)), metric.get("maximum_m2")
        )
        confidence = counts.get("prediction_confidence", {})
        self.minimum_confidence.blockSignals(True)
        self.maximum_confidence.blockSignals(True)
        self.minimum_confidence.setValue(
            100.0*float(confidence.get("minimum", 0.0))
        )
        maximum_confidence = confidence.get("maximum")
        self.maximum_confidence.setValue(
            0.0 if maximum_confidence is None else 100.0*float(maximum_confidence)
        )
        self.minimum_confidence.blockSignals(False)
        self.maximum_confidence.blockSignals(False)
        self.confidence_summary.setText(
            f"{int(confidence.get('hidden_damages', 0))} proposal(s) hidden; "
            f"{int(confidence.get('unavailable_fail_open', 0))} unavailable scores remain visible. "
            "Filter uses the best active contributing region mean. Scores are raw, not calibrated."
        )
        self.confidence_histogram.set_distribution(
            self.session.prediction_confidence_distribution()
        )
        self.confidence_histogram.set_filter(
            float(confidence.get("minimum", 0.0)), confidence.get("maximum")
        )
        self.refresh(self.session.focus)

    def _metric_area_changed(self, _value: float) -> None:
        minimum_m2 = float(self.minimum_area.value())/10000.0
        maximum_cm2 = float(self.maximum_area.value())
        self.session.set_metric_area_filter(
            minimum_m2,
            None if maximum_cm2 <= 0 else maximum_cm2/10000.0,
        )

    def _confidence_changed(self, _value: float) -> None:
        minimum = float(self.minimum_confidence.value())/100.0
        maximum_percent = float(self.maximum_confidence.value())
        self.session.set_prediction_confidence_filter(
            minimum,
            None if maximum_percent <= 0 else maximum_percent/100.0,
        )

    def _dataset_changed(self, dataset) -> None:
        self.cache.clear()
        self._rebuild_prediction_observation_index()
        self._rebuild_class_filters()
        self._filters_changed()
        self.refresh(None)

    def _all_labels_changed(self, checked: bool) -> None:
        self.session.show_all_verified_labels = checked
        self.refresh(self.session.focus)

    def _source_labels_changed(self, checked: bool) -> None:
        self.session.show_source_annotations = checked
        self.refresh(self.session.focus)

    def _final_labels_changed(self, checked: bool) -> None:
        self.session.show_final_labels = checked
        self.refresh(self.session.focus)

    def _overlays_for_camera(self, camera_id: str, active_logical: str) -> list[CanvasOverlay]:
        if not self.session.show_all_verified_labels or not self.session.show_final_labels:
            return []
        result = []
        final = self.session.dataset.display_labels(camera_id)
        for label in final.labels:
            logical = self.session.logical_region_id(label.region_id)
            if not self.session.observation_is_visible(
                logical, camera_id, kind=label.visibility_kind
            ):
                continue
            if logical == active_logical:
                continue
            if not self.session.damage_matches_filters(logical):
                continue
            if self.session.review_store.observation_suppressed(logical, camera_id):
                continue
            result.append(CanvasOverlay(
                points=tuple(map(tuple, label.normalized_vertices)),
                color=QColor(*self.session.class_color(label.class_id)), width=1.5, fill_alpha=20,
                region_id=logical,
            ))
        for record in self.session.review_store.projection_records():
            logical = str(record["region_id"])
            if logical == active_logical or not self.session.damage_matches_filters(logical):
                continue
            if self.session.review_store.observation_suppressed(logical, camera_id):
                continue
            if not self.session.observation_is_visible(logical, camera_id):
                continue
            for view in record.get("preview_views", []):
                if view.get("camera_id") != camera_id or view.get("status") != "accepted":
                    continue
                result.extend(CanvasOverlay(
                    points=tuple(tuple(map(float, point)) for point in contour),
                    color=QColor(*self.session.class_color(
                        self.session.logical_class_id(logical)
                    )), width=1.5, fill_alpha=20,
                    label="reviewer-created verified label", region_id=logical,
                ) for contour in view.get("vectors", []))
        return result

    def refresh(self, focus) -> None:
        self._update_quality_dock()
        self.generation += 1
        generation = self.generation
        entries: list[dict] = []
        if isinstance(focus, DamageFocus):
            if self._paged_logical_id != focus.logical_region_id:
                self._paged_logical_id = focus.logical_region_id
                comparison = self.session.dataset.analysis_mode == "surface_comparison"
                self._loaded_image_slots = 3 if comparison else 4
                self._image_page = 0
                self._has_more_images = False
            if self.session.dataset.analysis_mode == "surface_comparison":
                self.load_more_images.setText("Load 3 more prediction images")
                entries = self._comparison_entries(focus)
                self._update_image_paging_controls(damage_focus=True)
                self.status.setText(
                    "Native GT annotation plus all linked prediction regions per image"
                )
                self._apply_entries(entries, generation)
                self._update_restriction_controls()
                return
            self.load_more_images.setText("Load 4 more images")
            if self.session.dataset.review_mode == "prediction_inspection":
                region = self.session.dataset.regions[focus.source_region_id]
                observations = [
                    item for item in region.contributing_observations
                    if not self.session.review_store.observation_suppressed(
                        focus.logical_region_id, str(item.get("source_camera_id", ""))
                    )
                ]
                by_camera: dict[str, list[dict]] = {}
                for item in observations:
                    by_camera.setdefault(
                        str(item.get("source_camera_id", "")), []
                    ).append(item)
                ordered = sorted(by_camera.items(), key=lambda value: (
                    -sum(int(item.get("mapped_pixel_count", 0)) for item in value[1]),
                    value[0],
                ))
                self._has_more_images = len(ordered) > self._loaded_image_slots
                loaded = ordered[:self._loaded_image_slots]
                self._image_page_count = max(1, math.ceil(len(loaded)/4))
                self._image_page = min(self._image_page, self._image_page_count-1)
                page = loaded[self._image_page*4:(self._image_page+1)*4]
                for camera_id, active_observations in page:
                    camera = self.session.dataset.cameras.get(camera_id)
                    if camera is None or camera.image_path is None:
                        continue
                    overlays = self._prediction_overlays_for_camera(
                        camera_id, focus.logical_region_id
                    )
                    visible_prediction_count = len({
                        overlay.region_id for overlay in overlays
                        if overlay.region_id is not None
                    })
                    mapped_pixels = sum(
                        int(item.get("mapped_pixel_count", 0))
                        for item in active_observations
                    )
                    confidence_values = [
                        float(item["prediction_confidence"])
                        for item in active_observations
                        if item.get("prediction_confidence") is not None
                    ]
                    entries.append({
                        "camera": camera,
                        "title": f"Prediction evidence — {camera_id}",
                        "subtitle": (
                            f"{visible_prediction_count} visible prediction polygon(s); "
                            f"active: {mapped_pixels} mapped pixels; "
                            + (
                                f"score {100.0*max(confidence_values):.1f}% "
                                "(raw, uncalibrated)"
                                if confidence_values
                                else "confidence unavailable (binary @ 0.5)"
                            )
                        ),
                        "overlays": overlays,
                        "source": True,
                    })
                self._update_image_paging_controls(damage_focus=True)
                self.status.setText(
                    "All source prediction polygons are shown; double-click inside one to activate it"
                )
                self._apply_entries(entries, generation)
                self._update_restriction_controls()
                return
            source_candidates = [
                source for source in self.session.source_region_ids(
                    focus.logical_region_id
                )
                if source in self.session.dataset.regions
            ]
            display_source = (
                focus.source_region_id
                if focus.source_region_id in source_candidates
                else (source_candidates[0] if source_candidates else focus.source_region_id)
            )
            region = self.session.dataset.regions[display_source]
            source_camera = self.session.dataset.cameras.get(region.source_camera_id)
            source_overlay = CanvasOverlay(
                points=tuple(map(tuple, region.normalized_polygon)),
                color=QColor("#39d77f"), width=3.0, fill_alpha=45,
                label="source annotation",
                region_id=focus.logical_region_id,
            )
            source_available = (
                source_camera is not None and source_camera.image_path is not None
            )
            if source_available:
                source_overlays = (
                    [source_overlay] if self.session.show_source_annotations else []
                )
                restriction_overlays, restriction_status = self._restriction_overlays(
                    focus.logical_region_id, region.source_camera_id, source=True
                )
                source_overlays.extend(restriction_overlays)
                entries.append({
                    "camera": source_camera,
                    "title": f"Original — {region.source_camera_id}",
                    "subtitle": (
                        "source annotation"
                        + (f" / {restriction_status}" if restriction_status else "")
                    ),
                    "overlays": source_overlays,
                    "source": True,
                })
            alternate_capacity = max(
                0, self._loaded_image_slots - (1 if source_available else 0)
            )
            probed_views = self.session.alternate_views(
                focus.logical_region_id, limit=alternate_capacity + 1
            )
            self._has_more_images = len(probed_views) > alternate_capacity
            views = probed_views[:alternate_capacity]
            for view in views:
                camera = self.session.dataset.cameras.get(view.camera_id)
                overlays = self._overlays_for_camera(view.camera_id, focus.logical_region_id)
                restriction_overlays, restriction_status = self._restriction_overlays(
                    focus.logical_region_id, view.camera_id, source=False
                )
                if restriction_overlays:
                    overlays.extend(restriction_overlays)
                    subtitle = restriction_status or "spatial restriction proposal"
                elif self.session.show_final_labels and view.written and view.vectors:
                    overlays.extend(CanvasOverlay(
                        points=tuple(points), color=QColor("#ffb020"), width=3.0,
                        fill_alpha=42, label=(
                            "final exported vector" if view.final
                            else "written review-queue vector"
                        ),
                        region_id=focus.logical_region_id,
                    ) for points in view.vectors)
                    if view.final:
                        subtitle = "final exported label"
                    elif "needs_review_projection" in view.visibility_kinds:
                        subtitle = "written label — projection needs review"
                    elif "projected_source" in view.visibility_kinds:
                        subtitle = "written projected-source replacement"
                    else:
                        subtitle = "written review-queue label"
                else:
                    contours = [contour for mask in view.masks for contour in _decode_mask_contours(mask)]
                    overlays.extend(CanvasOverlay(
                        points=contour, color=QColor("#ff6655"), width=2.5,
                        fill_alpha=38, label="accepted checkpoint mask",
                        region_id=focus.logical_region_id,
                    ) for contour in contours)
                    subtitle = (
                        "ambiguous mask — requires review"
                        if "needs_review_projection" in view.visibility_kinds
                        else "accepted mask — non-final"
                    )
                entries.append({
                    "camera": camera, "title": view.camera_id, "subtitle": subtitle,
                    "overlays": overlays, "source": False,
                })
            self._image_page_count = max(1, math.ceil(len(entries) / 4))
            if (
                self._keep_active_restriction_visible
                and self.session.show_spatial_restrictions
                and self.session.active_camera_id
            ):
                active_index = next(
                    (
                        index for index, entry in enumerate(entries)
                        if entry["camera"] is not None
                        and entry["camera"].camera_id == self.session.active_camera_id
                        and self.session.spatial_restriction_proposals(
                            focus.logical_region_id, self.session.active_camera_id
                        )
                    ),
                    None,
                )
                if active_index is not None:
                    self._image_page = active_index // 4
                self._keep_active_restriction_visible = False
            self._image_page = min(self._image_page, self._image_page_count - 1)
            start = self._image_page * 4
            entries = entries[start:start + 4]
            self._update_image_paging_controls(damage_focus=True)
            self.status.setText(
                "Safe alternates are never filled with rejected views"
                if self.session.index is not None else "Indexing safe alternate views…"
            )
        elif isinstance(focus, SurfaceFocus):
            self._paged_logical_id = None
            self._image_page = 0
            self._image_page_count = 1
            self._has_more_images = False
            self._update_image_paging_controls(damage_focus=False)
            self.status.setText("Checking exact occlusion and image quality for this surface…")
            initial = self._surface_entries(
                focus,
                ((focus.anchor_camera_id,) if focus.anchor_camera_id else ()),
            )
            self._apply_entries(initial, generation)
            task = _SurfaceTask(self.session, generation, focus)
            task.signals.ready.connect(self._surface_ready)
            QThreadPool.globalInstance().start(task)
            return
        else:
            self._update_image_paging_controls(damage_focus=False)
        self._apply_entries(entries, generation)
        self._update_restriction_controls()

    def _surface_ready(
        self, generation: int, focus: SurfaceFocus, camera_ids: tuple[str, ...]
    ) -> None:
        if generation != self.generation or self.session.focus is not focus:
            return
        ordered_values = (
            ((focus.anchor_camera_id,) if focus.anchor_camera_id else ())
            + tuple(camera_ids)
        )
        ordered = tuple(dict.fromkeys(ordered_values))[:4]
        entries = self._surface_entries(focus, ordered)
        self.status.setText(
            "Exact visible surface views; green reticles are inspection aids, never labels"
        )
        self._apply_entries(entries, generation)

    def _surface_entries(
        self, focus: SurfaceFocus, camera_ids: Iterable[str]
    ) -> list[dict]:
        entries = []
        for index, camera_id in enumerate(camera_ids):
            if camera_id not in self.session.dataset.cameras:
                continue
            camera = self.session.dataset.cameras[camera_id]
            if camera_id == focus.anchor_camera_id and focus.anchor_normalized_pixel:
                normalized = focus.anchor_normalized_pixel
            else:
                point_world = focus.point_local+self.session.dataset.mesh.origin_world
                camera_point = camera.world_to_camera_rotation @ (point_world-camera.center_world)
                ideal = camera_point[:2]/camera_point[2]
                from .distortion import distort_normalized
                distorted = distort_normalized(ideal[None, :], camera)[0]
                u = camera.fx*distorted[0]+camera.skew*distorted[1]+camera.cx
                v = camera.fy*distorted[1]+camera.cy
                normalized = (float(u/camera.width), float(v/camera.height))
            entries.append({
                "camera": camera,
                "title": (
                    f"Selected focus — {camera_id}"
                    if camera_id == focus.anchor_camera_id else camera_id
                ),
                "subtitle": "exact visible surface — no fabricated label",
                "overlays": [], "reticle": normalized,
                "source": index == 0,
            })
        return entries

    def _apply_entries(self, entries: list[dict], generation: int) -> None:
        while len(entries) < 4:
            entries.append({"camera": None, "title": "No safe view", "overlays": []})
        for canvas, entry in zip(self.canvases, entries[:4]):
            camera = entry.get("camera")
            canvas.set_content(
                camera_id=(camera.camera_id if camera else None),
                image_path=(camera.image_path if camera else None),
                title=entry.get("title", ""), subtitle=entry.get("subtitle", ""),
                overlays=entry.get("overlays", ()), reticle=entry.get("reticle"),
                source=entry.get("source", False), generation=generation,
            )
            if camera is not None and camera.image_path is not None:
                self.cache.request(camera.camera_id, generation, camera.image_path, native=False)

    def _image_ready(self, camera_id: str, generation: int, image: QImage, native: bool) -> None:
        if generation != self.generation:
            return
        for canvas in self.canvases:
            if canvas.camera_id == camera_id and canvas.generation == generation:
                canvas.set_image(image, native=native)

    def _drawing_toggled(self, checked: bool) -> None:
        for canvas in self.canvases:
            if checked:
                canvas.start_drawing()
            else:
                canvas.stop_drawing()
        self.status.setText(
            "Draw polygon: left-click points · RMB undo · double-click finish · Esc/click New damage cancels"
            if checked else "New-damage drawing inactive"
        )

    def _new_polygon(self, camera_id: str, vertices) -> None:
        self.new_damage.blockSignals(True)
        self.new_damage.setChecked(False)
        self.new_damage.blockSignals(False)
        for canvas in self.canvases:
            canvas.stop_drawing()
        try:
            region_id = self.session.create_damage(camera_id, vertices)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot create damage", str(exc))
            return
        self.status.setText(f"Created {region_id}; building source paint and three-view preview…")
        self.session.start_projection((region_id,), exhaustive=False)

    def _reproject_current(self) -> None:
        focus = self.session.focus
        if not isinstance(focus, DamageFocus):
            self.status.setText("No active damage to reproject")
            return
        self.session.start_projection(
            self.session.source_region_ids(focus.logical_region_id), exhaustive=True
        )

    def _projection_progress(
        self, region_id: str, stage: str, current: int, total: int, item: str
    ) -> None:
        self.status.setText(
            f"{stage} · {region_id} · {current}/{total} · {item}"
        )

    def _canvas_context(self, canvas: ImageCanvas, global_position) -> None:
        if canvas.camera_id is None:
            return
        menu = QMenu(self)
        local = canvas.mapFromGlobal(global_position)
        clicked_point = canvas._normalized_at(QPointF(local))
        clicked_region = canvas.overlay_at(QPointF(local))
        focus_action = menu.addAction("Set Focus")
        focus_action.setEnabled(clicked_point is not None)
        focus_action.triggered.connect(
            lambda _checked=False, camera_id=canvas.camera_id, point=clicked_point:
            self._set_canvas_focus(camera_id, point)
        )
        focus = self.session.focus
        if isinstance(focus, DamageFocus):
            menu.addSeparator()
            source_ids = self.session.source_camera_ids(focus.logical_region_id)
            if (
                self.session.dataset.review_mode == "prediction_inspection"
                and canvas.camera_id in source_ids
            ):
                if self.session.review_store.observation_suppressed(
                    focus.logical_region_id, canvas.camera_id
                ):
                    restore = menu.addAction("Restore this prediction observation")
                    restore.triggered.connect(
                        lambda: self.session.restore_observation(
                            focus.logical_region_id, canvas.camera_id
                        )
                    )
                else:
                    suppress = menu.addAction("Suppress this prediction observation")
                    suppress.triggered.connect(
                        lambda: self.session.suppress_observation(
                            focus.logical_region_id, canvas.camera_id,
                            reason="reviewer_suppressed_prediction_observation",
                        )
                    )
            elif canvas.camera_id in source_ids:
                reject = menu.addAction("Reject source damage…")
                reject.triggered.connect(lambda: self._reject_damage(focus.logical_region_id))
            else:
                suppress = menu.addAction("Delete this reprojection")
                suppress.triggered.connect(
                    lambda: self.session.suppress_observation(
                        focus.logical_region_id, canvas.camera_id,
                        reason="reviewer_rejected_projection",
                    )
                )
        menu.exec(global_position)

    def _set_canvas_focus(
        self, camera_id: str, normalized_pixel: tuple[float, float] | None
    ) -> None:
        if normalized_pixel is None:
            self.status.setText("Set Focus requires a point inside the image")
            return
        if self.session.focus_surface_from_image(camera_id, normalized_pixel) is None:
            self.status.setText("No bridge mesh was found under the selected image point")

    def _reject_damage(self, region_id: str) -> None:
        answer = QMessageBox.warning(
            self, "Reject source damage",
            "This removes the damage, its active 3D paint and every reprojection from the "
            "reviewed state. Complete provenance remains in the Rejected manifest and can "
            "be restored later.",
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Ok:
            self.session.reject_damage(region_id, reason="reviewer_rejected_source")

    def closeEvent(self, event) -> None:
        event.ignore()
        self.hide()
