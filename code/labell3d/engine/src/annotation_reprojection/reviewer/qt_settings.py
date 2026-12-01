from __future__ import annotations

import json
from dataclasses import dataclass

from PySide6.QtCore import QObject, QSettings, Signal


KEYBOARD_LAYOUTS = ("QWERTZ", "QWERTY", "AZERTY")
CUSTOM_KEYBOARD_LAYOUT = "Custom"
KEYBOARD_ACTIONS = (
    "forward", "left", "back", "right", "down", "up",
    "previous", "next", "pilot_previous", "pilot_next",
    "accept_status", "reject_status", "undo_review", "redo_review",
)
KEYBOARD_ACTION_SECTIONS = {
    **{name: "Navigation" for name in (
        "forward", "left", "back", "right", "down", "up",
        "previous", "next", "pilot_previous", "pilot_next",
    )},
    "accept_status": "Status",
    "reject_status": "Status",
    "undo_review": "Review history",
    "redo_review": "Review history",
}


def keyboard_mapping(
    layout: str, custom_mapping: dict[str, str] | None = None
) -> dict[str, str]:
    """Return the user-visible mapping by physical key position."""
    if layout == "AZERTY":
        return {
            "forward": "Z", "left": "Q", "back": "S", "right": "D",
            "down": "A", "up": "E", "previous": "Q", "next": "D",
            "pilot_previous": "Ctrl+Q", "pilot_next": "Ctrl+D",
            "accept_status": "C", "reject_status": "Y",
            "undo_review": "Ctrl+Z", "redo_review": "Ctrl+Y",
        }
    standard = {
        "forward": "W", "left": "A", "back": "S", "right": "D",
        "down": "Q", "up": "E", "previous": "A", "next": "D",
        "pilot_previous": "Ctrl+A", "pilot_next": "Ctrl+D",
        "accept_status": "C", "reject_status": "Y",
        "undo_review": "Ctrl+Z", "redo_review": "Ctrl+Y",
    }
    if layout == CUSTOM_KEYBOARD_LAYOUT and custom_mapping:
        return {
            action: str(custom_mapping.get(action, standard[action]))
            for action in KEYBOARD_ACTIONS
        }
    return standard


@dataclass(frozen=True)
class ReviewerOptionsSnapshot:
    mesh_mode: str
    shade_faces: bool
    background: str
    texture_max_size: int
    hide_damage_while_navigating: bool
    moving_render_scale: float
    maximum_fps: int
    accepted_opacity: float
    diagnostic_opacity: float
    highlight_opacity: float
    camera_marker_size: float
    pilot_sensitivity: float
    movement_speed: float
    invert_horizontal: bool
    keyboard_layout: str
    custom_keyboard_mapping: dict[str, str]
    label_mapping: dict[int, dict[str, object]]


class ReviewerSettings(QObject):
    changed = Signal()
    keyboardChanged = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.store = QSettings("Infraspect", "AnnotationReprojectionViewer")
        try:
            settings_schema = int(self.store.value("settings/schema_version", 0))
        except (TypeError, ValueError):
            settings_schema = 0
        self.mesh_mode = str(self.store.value("render/mesh_mode", "grey"))
        self.shade_faces = self._bool("render/shade_faces", False)
        self.background = str(self.store.value("render/background", "dark"))
        self.texture_max_size = round(
            self._float("render/texture_max_size", 1024.0, 512.0, 4096.0)
        )
        self.hide_damage_while_navigating = self._bool(
            "render/hide_damage_while_navigating", False
        )
        self.moving_render_scale = self._float(
            "render/moving_render_scale", 1.0, 0.25, 1.0
        )
        self.maximum_fps = round(self._float("render/maximum_fps", 60.0, 10.0, 60.0))
        self.accepted_opacity = self._float("render/accepted_opacity", 1.0, 0.0, 1.0)
        self.diagnostic_opacity = self._float("render/diagnostic_opacity", 0.76, 0.0, 1.0)
        self.highlight_opacity = self._float("render/highlight_opacity", 1.0, 0.0, 1.0)
        self.camera_marker_size = self._float("render/camera_marker_size", 5.0, 2.0, 64.0)
        self.pilot_sensitivity = self._float("navigation/pilot_sensitivity", 0.08, 0.01, 1.0)
        self.movement_speed = self._float("navigation/movement_speed", 2.0, 0.01, 500.0)
        self.invert_horizontal = self._bool("navigation/invert_horizontal", False)
        # V3.1 corrects the old accidental true default. It was persisted by
        # unrelated toolbar changes, so migrate it once rather than treating it
        # as an intentional user choice.
        if settings_schema < 2:
            self.invert_horizontal = False
            self.store.setValue("navigation/invert_horizontal", False)
            self.store.setValue("settings/schema_version", 2)
            self.store.sync()
        # V3.5 makes all visibly changing navigation shortcuts opt-in.  Migrate
        # earlier persisted defaults as well, so an existing installation does
        # not keep the old small-frame or disappearing-overlay behaviour.
        if settings_schema < 5:
            self.hide_damage_while_navigating = False
            self.moving_render_scale = 1.0
            self.maximum_fps = 60
            self.store.setValue("render/hide_damage_while_navigating", False)
            self.store.setValue("render/moving_render_scale", 1.0)
            self.store.setValue("render/maximum_fps", 60)
            self.store.setValue("settings/schema_version", 5)
            self.store.sync()
        try:
            custom = json.loads(str(self.store.value("keyboard/custom_mapping", "{}")))
        except (TypeError, ValueError, json.JSONDecodeError):
            custom = {}
        self.custom_keyboard_mapping = {
            action: str(custom[action]) for action in KEYBOARD_ACTIONS
            if action in custom and str(custom[action]).strip()
        }
        try:
            raw_labels = json.loads(str(self.store.value("labels/mapping", "{}")))
        except (TypeError, ValueError, json.JSONDecodeError):
            raw_labels = {}
        self.label_mapping: dict[int, dict[str, object]] = {}
        for raw_id, record in raw_labels.items() if isinstance(raw_labels, dict) else ():
            try:
                class_id = int(raw_id)
                color = [max(0, min(255, int(value))) for value in record["color_rgb"]]
                replacement = record.get("export_replacement")
                replacement = None if replacement in {None, ""} else int(replacement)
                if len(color) != 3 or class_id < 0 or (replacement is not None and replacement < 0):
                    continue
                self.label_mapping[class_id] = {
                    "name": str(record.get("name", f"Class {class_id}")),
                    "color_rgb": color,
                    "export_replacement": replacement,
                }
            except (KeyError, TypeError, ValueError):
                continue
        stored_layout = str(self.store.value("keyboard/layout", "QWERTZ"))
        layout = (
            CUSTOM_KEYBOARD_LAYOUT
            if stored_layout.casefold() == CUSTOM_KEYBOARD_LAYOUT.casefold()
            else stored_layout.upper()
        )
        allowed = (*KEYBOARD_LAYOUTS, CUSTOM_KEYBOARD_LAYOUT)
        self.keyboard_layout = (
            layout if layout in allowed
            and (layout != CUSTOM_KEYBOARD_LAYOUT or self.custom_keyboard_mapping)
            else "QWERTZ"
        )
        if self.mesh_mode not in {"grey", "textured"}:
            self.mesh_mode = "grey"
        if self.background not in {"dark", "black", "light"}:
            self.background = "dark"

    def _bool(self, key: str, default: bool) -> bool:
        value = self.store.value(key, default)
        if isinstance(value, str):
            return value.casefold() in {"1", "true", "yes", "on"}
        return bool(value)

    def _float(self, key: str, default: float, low: float, high: float) -> float:
        try:
            value = float(self.store.value(key, default))
        except (TypeError, ValueError):
            value = default
        return max(low, min(high, value))

    def snapshot(self) -> ReviewerOptionsSnapshot:
        values = {
            name: getattr(self, name) for name in ReviewerOptionsSnapshot.__annotations__
        }
        values["custom_keyboard_mapping"] = dict(self.custom_keyboard_mapping)
        values["label_mapping"] = {
            int(key): dict(value) for key, value in self.label_mapping.items()
        }
        return ReviewerOptionsSnapshot(**values)

    def restore(self, snapshot: ReviewerOptionsSnapshot, *, emit: bool = True) -> None:
        old_layout = self.keyboard_layout
        for name in ReviewerOptionsSnapshot.__annotations__:
            value = getattr(snapshot, name)
            setattr(self, name, dict(value) if name == "custom_keyboard_mapping" else value)
        self.label_mapping = {
            int(key): dict(value) for key, value in snapshot.label_mapping.items()
        }
        if emit:
            self.changed.emit()
            if old_layout != self.keyboard_layout:
                self.keyboardChanged.emit(self.keyboard_layout)

    def persist(self) -> None:
        for key, value in {
            "render/mesh_mode": self.mesh_mode,
            "render/shade_faces": self.shade_faces,
            "render/background": self.background,
            "render/texture_max_size": self.texture_max_size,
            "render/hide_damage_while_navigating": self.hide_damage_while_navigating,
            "render/moving_render_scale": self.moving_render_scale,
            "render/maximum_fps": self.maximum_fps,
            "render/accepted_opacity": self.accepted_opacity,
            "render/diagnostic_opacity": self.diagnostic_opacity,
            "render/highlight_opacity": self.highlight_opacity,
            "render/camera_marker_size": self.camera_marker_size,
            "navigation/pilot_sensitivity": self.pilot_sensitivity,
            "navigation/movement_speed": self.movement_speed,
            "navigation/invert_horizontal": self.invert_horizontal,
            "keyboard/layout": self.keyboard_layout,
            "keyboard/custom_mapping": json.dumps(
                self.custom_keyboard_mapping, sort_keys=True, separators=(",", ":")
            ),
            "labels/mapping": json.dumps(
                self.label_mapping, sort_keys=True, separators=(",", ":")
            ),
            "settings/schema_version": 5,
        }.items():
            self.store.setValue(key, value)
        self.store.sync()

    def set_value(self, name: str, value) -> None:
        previous_layout = self.keyboard_layout
        setattr(self, name, value)
        self.changed.emit()
        if name == "keyboard_layout" and previous_layout != value:
            self.keyboardChanged.emit(str(value))

    def key_mapping(self) -> dict[str, str]:
        return keyboard_mapping(self.keyboard_layout, self.custom_keyboard_mapping)

    def set_custom_binding(self, action: str, binding: str) -> None:
        if action not in KEYBOARD_ACTIONS or not binding.strip():
            raise ValueError("unknown keyboard action or empty binding")
        mapping = dict(self.key_mapping())
        old_binding = mapping[action]
        conflict_groups = (
            {"forward", "left", "back", "right", "down", "up"},
            {"previous", "next"},
            {"pilot_previous", "pilot_next"},
            {"accept_status", "reject_status"},
            {"undo_review", "redo_review"},
        )
        group = next(value for value in conflict_groups if action in value)
        conflicting = next(
            (name for name in group if name != action and mapping[name] == binding), None
        )
        if conflicting is not None:
            mapping[conflicting] = old_binding
        mapping[action] = binding
        previous_layout = self.keyboard_layout
        self.custom_keyboard_mapping = mapping
        self.keyboard_layout = CUSTOM_KEYBOARD_LAYOUT
        self.changed.emit()
        if previous_layout != CUSTOM_KEYBOARD_LAYOUT or binding != old_binding:
            self.keyboardChanged.emit(CUSTOM_KEYBOARD_LAYOUT)

    def ensure_label_catalog(self, catalog) -> None:
        changed = False
        for item in catalog:
            class_id = int(item["id"])
            if class_id in self.label_mapping:
                continue
            color = [max(0, min(255, int(value))) for value in item.get("color_rgb", (128, 128, 128))]
            self.label_mapping[class_id] = {
                "name": str(item.get("name", f"Class {class_id}")),
                "color_rgb": color if len(color) == 3 else [128, 128, 128],
                "export_replacement": None,
            }
            changed = True
        if changed:
            self.persist()
            self.changed.emit()

    def set_label_mapping(self, mapping: dict[int, dict[str, object]]) -> None:
        validated: dict[int, dict[str, object]] = {}
        for raw_id, record in mapping.items():
            class_id = int(raw_id)
            name = str(record.get("name", "")).strip()
            color = [int(value) for value in record.get("color_rgb", ())]
            replacement = record.get("export_replacement")
            replacement = None if replacement in {None, ""} else int(replacement)
            if class_id < 0 or not name or len(color) != 3 or any(not 0 <= value <= 255 for value in color):
                raise ValueError(f"invalid label mapping for source class {class_id}")
            if replacement is not None and replacement < 0:
                raise ValueError("export replacement must be a non-negative class ID")
            validated[class_id] = {
                "name": name, "color_rgb": color,
                "export_replacement": replacement,
            }
        self.label_mapping = validated
        self.persist()
        self.changed.emit()
