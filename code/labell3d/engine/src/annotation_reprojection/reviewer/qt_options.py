from __future__ import annotations

import copy
from PySide6.QtCore import QKeyCombination, Qt
from PySide6.QtGui import QColor, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QColorDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QPushButton,
    QSlider, QSpinBox, QStackedWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from .qt_settings import (
    CUSTOM_KEYBOARD_LAYOUT, KEYBOARD_ACTIONS, KEYBOARD_ACTION_SECTIONS, KEYBOARD_LAYOUTS,
    ReviewerSettings, keyboard_mapping,
)
from .reprojection_policy import validate_reprojection_policy


class KeyCaptureDialog(QDialog):
    def __init__(self, parent, action_label: str) -> None:
        super().__init__(parent)
        self.binding: str | None = None
        self.setWindowTitle(f"Choose key — {action_label}")
        self.setModal(True)
        self.setFixedSize(430, 150)
        self.message = QLabel("Press the new key or key combination. Esc cancels.")
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cancel = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        cancel.rejected.connect(self.reject)
        layout = QVBoxLayout(self); layout.addWidget(self.message, 1); layout.addWidget(cancel)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.reject(); return
        if event.key() in {
            Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt,
            Qt.Key.Key_Meta, Qt.Key.Key_AltGr,
        }:
            return
        if event.key() in {Qt.Key.Key_Tab, Qt.Key.Key_F}:
            self.message.setText("Tab and F are reserved by the reviewer. Choose another key.")
            return
        modifiers = event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
            | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier
        )
        combination = QKeyCombination(modifiers, Qt.Key(event.key()))
        binding = QKeySequence(combination).toString(QKeySequence.SequenceFormat.PortableText)
        if binding:
            self.binding = binding
            self.accept()


class ReviewerOptionsDialog(QDialog):
    ACTION_LABELS = {
        "forward": "Move forward", "left": "Move left", "back": "Move back",
        "right": "Move right", "down": "Move down", "up": "Move up",
        "previous": "Previous (Orbit / 2D)", "next": "Next (Orbit / 2D)",
        "pilot_previous": "Previous (Pilot)", "pilot_next": "Next (Pilot)",
        "accept_status": "Set Accepted / toggle Unreviewed",
        "reject_status": "Set Rejected / toggle Unreviewed",
        "undo_review": "Undo review edit", "redo_review": "Redo review edit",
    }

    def __init__(self, parent, settings: ReviewerSettings, session=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.session = session
        self._opening_snapshot = None
        self.setWindowTitle("AnnotationReprojection Reviewer Options")
        self.setModal(False)
        self.resize(720, 520)
        self.categories = QListWidget()
        self.categories.addItems(("Render", "Navigation", "Keyboard", "2D Visibility", "Labels"))
        self.categories.setFixedWidth(145)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._render_page())
        self.pages.addWidget(self._navigation_page())
        self.pages.addWidget(self._keyboard_page())
        self.pages.addWidget(self._reprojection_page())
        self.pages.addWidget(self._labels_page())
        self.categories.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.categories.setCurrentRow(0)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Apply
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self._cancel)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self._apply)
        body = QHBoxLayout()
        body.addWidget(self.categories)
        body.addWidget(self.pages, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(body, 1)
        layout.addWidget(buttons)

    def _render_page(self) -> QWidget:
        page = QWidget(); form = QFormLayout(page)
        self.mesh = QComboBox(); self.mesh.addItems(("Grey", "Textured"))
        self.shade = QCheckBox()
        self.background = QComboBox(); self.background.addItems(("Dark", "Black", "Light"))
        self.texture_size = QComboBox()
        for label, value in (("512 px (lowest memory)", 512), ("1024 px (recommended)", 1024),
                             ("2048 px", 2048), ("4096 px (very high memory)", 4096)):
            self.texture_size.addItem(label, value)
        self.hide_damage_moving = QCheckBox("Hide damage overlays while navigating")
        self.moving_quality = QComboBox()
        for label, value in (("Fast (35%)", 0.35), ("Balanced (50%)", 0.5),
                             ("High (75%)", 0.75), ("Full (100%, default)", 1.0)):
            self.moving_quality.addItem(label, value)
        self.maximum_fps = QSpinBox(); self.maximum_fps.setRange(10, 60)
        self.maximum_fps.setSuffix(" FPS")
        self.accepted = self._opacity_slider()
        self.diagnostic = self._opacity_slider()
        self.highlight = self._opacity_slider()
        self.camera_size = QSlider(Qt.Orientation.Horizontal); self.camera_size.setRange(2, 64)
        self.camera_size_value = QLabel()
        camera_row = QWidget(); camera_layout = QHBoxLayout(camera_row)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        camera_layout.addWidget(self.camera_size, 1); camera_layout.addWidget(self.camera_size_value)
        form.addRow("Mesh", self.mesh); form.addRow("Shade faces", self.shade)
        form.addRow("Background", self.background)
        form.addRow("Texture resolution per tile", self.texture_size)
        form.addRow("", self.hide_damage_moving)
        form.addRow("Quality while navigating", self.moving_quality)
        form.addRow("Navigation frame-rate cap", self.maximum_fps)
        form.addRow("Accepted-paint opacity", self.accepted)
        form.addRow("Diagnostic-paint opacity", self.diagnostic)
        form.addRow("Active-highlight opacity", self.highlight)
        form.addRow("Camera-dot size", camera_row)
        self.mesh.currentTextChanged.connect(
            lambda value: self._set("mesh_mode", value.casefold())
        )
        self.shade.toggled.connect(lambda value: self._set("shade_faces", value))
        self.background.currentTextChanged.connect(
            lambda value: self._set("background", value.casefold())
        )
        self.texture_size.currentIndexChanged.connect(
            lambda _index: self._set("texture_max_size", int(self.texture_size.currentData()))
        )
        self.hide_damage_moving.toggled.connect(
            lambda value: self._set("hide_damage_while_navigating", value)
        )
        self.moving_quality.currentIndexChanged.connect(
            lambda _index: self._set(
                "moving_render_scale", float(self.moving_quality.currentData())
            )
        )
        self.maximum_fps.valueChanged.connect(
            lambda value: self._set("maximum_fps", int(value))
        )
        self.accepted.valueChanged.connect(
            lambda value: self._set("accepted_opacity", value/100.0)
        )
        self.diagnostic.valueChanged.connect(
            lambda value: self._set("diagnostic_opacity", value/100.0)
        )
        self.highlight.valueChanged.connect(
            lambda value: self._set("highlight_opacity", value/100.0)
        )
        self.camera_size.valueChanged.connect(self._camera_size_changed)
        return page

    def _navigation_page(self) -> QWidget:
        page = QWidget(); form = QFormLayout(page)
        self.sensitivity = QDoubleSpinBox(); self.sensitivity.setRange(0.01, 1.0)
        self.sensitivity.setDecimals(3); self.sensitivity.setSingleStep(0.01)
        self.speed = QDoubleSpinBox(); self.speed.setRange(0.01, 500.0)
        self.speed.setDecimals(2); self.speed.setSuffix(" m/s")
        self.invert = QCheckBox("Invert horizontal look/orbit")
        form.addRow("Pilot mouse sensitivity", self.sensitivity)
        form.addRow("Base movement speed", self.speed)
        form.addRow("", self.invert)
        self.sensitivity.valueChanged.connect(
            lambda value: self._set("pilot_sensitivity", float(value))
        )
        self.speed.valueChanged.connect(
            lambda value: self._set("movement_speed", float(value))
        )
        self.invert.toggled.connect(lambda value: self._set("invert_horizontal", value))
        return page

    def _keyboard_page(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page)
        self.keyboard = QComboBox(); self.keyboard.addItems(KEYBOARD_LAYOUTS)
        self.key_table = QTableWidget(0, 3)
        self.key_table.setHorizontalHeaderLabels(("Section", "Action", "Key"))
        self.key_table.horizontalHeader().setStretchLastSection(True)
        self.key_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.key_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.key_table.setToolTip("Double-click any row to choose a custom key")
        layout.addWidget(QLabel("Keyboard layout")); layout.addWidget(self.keyboard)
        layout.addWidget(self.key_table, 1)
        self.keyboard.currentTextChanged.connect(self._keyboard_changed)
        self.key_table.cellDoubleClicked.connect(self._edit_binding)
        return page

    def _labels_page(self) -> QWidget:
        page = QWidget(); layout = QVBoxLayout(page)
        layout.addWidget(QLabel(
            "Global viewer mapping. Source IDs are immutable; export replacement is optional."
        ))
        self.label_table = QTableWidget(0, 4)
        self.label_table.setHorizontalHeaderLabels(
            ("Source ID", "Class name", "Colour", "Export replacement")
        )
        self.label_table.horizontalHeader().setStretchLastSection(True)
        self.label_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.label_table.setToolTip("Double-click a colour cell to choose a new colour")
        self.label_table.cellDoubleClicked.connect(self._edit_label_cell)
        layout.addWidget(self.label_table, 1)
        return page

    @staticmethod
    def _nested(value: dict, path: tuple[str, ...]):
        for key in path:
            value = value[key]
        return value

    @staticmethod
    def _set_nested(value: dict, path: tuple[str, ...], selected) -> None:
        owner = value
        for key in path[:-1]:
            owner = owner[key]
        owner[path[-1]] = selected

    def _reprojection_page(self) -> QWidget:
        page = QWidget(); outer = QVBoxLayout(page)
        self.reprojection_identity = QLabel("No review session")
        self.reprojection_identity.setWordWrap(True)
        reset = QPushButton("Reset to Project Visibility")
        reset.clicked.connect(self._reset_reprojection_policy)
        heading = QHBoxLayout(); heading.addWidget(self.reprojection_identity, 1); heading.addWidget(reset)
        outer.addLayout(heading)
        self.reprojection_fields: dict[tuple[str, ...], QWidget] = {}

        # The operational reviewer intentionally exposes only values that can
        # be applied from metadata already loaded with the written labels.
        explanation = QLabel(
            "These five gates use stored scalar label metrics. Apply updates the "
            "image canvases, filtered damage queue and 3D paint immediately; it "
            "does not load images, render the mesh or run correspondence."
        )
        explanation.setWordWrap(True)
        outer.addWidget(explanation)
        group = QGroupBox("Fast label visibility")
        form = QFormLayout(group)
        fields = (
            (("review_policy", "geometry", "minimum_visible_pixels"),
             "Minimum visible area", 0, 100000, 0, " px²"),
            (("review_policy", "geometry", "minimum_transverse_width_px"),
             "Minimum transverse width (p20)", 0, 1000, 2, " px"),
            (("review_policy", "geometry", "minimum_visible_fraction"),
             "Minimum visible fraction", 0, 1, 3, ""),
            (("review_policy", "geometry", "minimum_incidence_p10"),
             "Minimum surface incidence (p10)", 0, 1, 3, ""),
            (("review_policy", "geometry", "maximum_clipped_fraction"),
             "Maximum clipped fraction", 0, 1, 3, ""),
        )
        for path, label, low, high, decimals, suffix in fields:
            if decimals == 0:
                widget = QSpinBox(); widget.setRange(int(low), int(high))
            else:
                widget = QDoubleSpinBox(); widget.setRange(float(low), float(high))
                widget.setDecimals(decimals)
                widget.setSingleStep(10 ** -min(decimals, 2))
            widget.setSuffix(suffix)
            self.reprojection_fields[path] = widget
            form.addRow(label, widget)
        outer.addWidget(group)
        note = QLabel(
            "Source annotations use recorded area and width. Target projections also "
            "use visible fraction, incidence and clipping. Missing metrics retain the "
            "pipeline decision and never trigger hidden processing."
        )
        note.setWordWrap(True); note.setEnabled(False)
        outer.addWidget(note); outer.addStretch(1)
        return page

    def _fill_reprojection_policy(self, policy: dict) -> None:
        self._reprojection_form_base = copy.deepcopy(policy)
        self.reprojection_identity.setText(
            f"Preset: {policy.get('preset', 'custom')} · "
            f"Hash: {policy.get('policy_hash', 'pending')[:12]}…"
        )
        for path, widget in self.reprojection_fields.items():
            value = self._nested(policy, path)
            widget.setValue(int(value) if isinstance(widget, QSpinBox) else float(value))

    def _policy_from_widgets(self) -> dict:
        # Start from the known project policy so obsolete hidden experimental
        # values cannot continue influencing a later explicit reprojection.
        policy = copy.deepcopy(self.session.project_policy())
        for path, widget in self.reprojection_fields.items():
            self._set_nested(policy, path, widget.value())
        # The production validator requires its permissive capture floor not
        # to exceed the selected visible-area gate.
        policy["review_policy"]["meaningful_resolution"]["minimum_pixels"] = min(
            float(policy["review_policy"]["meaningful_resolution"]["minimum_pixels"]),
            float(policy["review_policy"]["geometry"]["minimum_visible_pixels"]),
        )
        policy["preset"] = "reviewer_fast_visibility"
        policy.pop("policy_hash", None)
        return policy

    def _reset_reprojection_policy(self) -> None:
        if self.session is not None:
            self._fill_reprojection_policy(self.session.project_policy())

    def _fill_label_table(self, mapping: dict[int, dict[str, object]]) -> None:
        self.label_table.setRowCount(len(mapping))
        for row, (class_id, record) in enumerate(sorted(mapping.items())):
            source = QTableWidgetItem(str(class_id))
            source.setFlags(source.flags() & ~Qt.ItemFlag.ItemIsEditable)
            name = QTableWidgetItem(str(record["name"]))
            color_values = [int(value) for value in record["color_rgb"]]
            color = QTableWidgetItem("#{:02X}{:02X}{:02X}".format(*color_values))
            color.setData(Qt.ItemDataRole.UserRole, color_values)
            color.setBackground(QColor(*color_values))
            replacement = record.get("export_replacement")
            export = QTableWidgetItem("" if replacement is None else str(replacement))
            self.label_table.setItem(row, 0, source)
            self.label_table.setItem(row, 1, name)
            self.label_table.setItem(row, 2, color)
            self.label_table.setItem(row, 3, export)

    def _edit_label_cell(self, row: int, column: int) -> None:
        if column != 2:
            return
        item = self.label_table.item(row, column)
        current = QColor(*item.data(Qt.ItemDataRole.UserRole))
        selected = QColorDialog.getColor(current, self, "Choose class colour")
        if not selected.isValid():
            return
        values = [selected.red(), selected.green(), selected.blue()]
        item.setText(selected.name().upper())
        item.setData(Qt.ItemDataRole.UserRole, values)
        item.setBackground(selected)

    def _label_mapping_from_table(self) -> dict[int, dict[str, object]]:
        result = {}
        for row in range(self.label_table.rowCount()):
            class_id = int(self.label_table.item(row, 0).text())
            replacement_text = self.label_table.item(row, 3).text().strip()
            result[class_id] = {
                "name": self.label_table.item(row, 1).text().strip(),
                "color_rgb": list(self.label_table.item(row, 2).data(Qt.ItemDataRole.UserRole)),
                "export_replacement": (
                    None if not replacement_text else int(replacement_text)
                ),
            }
        return result

    @staticmethod
    def _opacity_slider() -> QSlider:
        value = QSlider(Qt.Orientation.Horizontal); value.setRange(0, 100)
        return value

    def _set(self, name: str, value) -> None:
        if self._opening_snapshot is not None:
            self.settings.set_value(name, value)

    def _camera_size_changed(self, value: int) -> None:
        self.camera_size_value.setText(str(value))
        self._set("camera_marker_size", float(value))

    def _keyboard_changed(self, value: str) -> None:
        self._set("keyboard_layout", value)
        self._fill_key_table(value)

    def _fill_key_table(self, layout: str) -> None:
        mapping = keyboard_mapping(layout, self.settings.custom_keyboard_mapping)
        self.key_table.setRowCount(len(KEYBOARD_ACTIONS))
        for row, action in enumerate(KEYBOARD_ACTIONS):
            section_item = QTableWidgetItem(KEYBOARD_ACTION_SECTIONS[action])
            section_item.setFlags(section_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            label_item = QTableWidgetItem(self.ACTION_LABELS[action])
            label_item.setData(Qt.ItemDataRole.UserRole, action)
            self.key_table.setItem(row, 0, section_item)
            self.key_table.setItem(row, 1, label_item)
            self.key_table.setItem(row, 2, QTableWidgetItem(mapping[action]))

    def _ensure_custom_choice(self) -> None:
        if self.keyboard.findText(CUSTOM_KEYBOARD_LAYOUT) < 0:
            self.keyboard.addItem(CUSTOM_KEYBOARD_LAYOUT)

    def _edit_binding(self, row: int, _column: int) -> None:
        if self._opening_snapshot is None:
            return
        item = self.key_table.item(row, 1)
        action = item.data(Qt.ItemDataRole.UserRole)
        dialog = KeyCaptureDialog(self, item.text())
        if dialog.exec() != QDialog.DialogCode.Accepted or not dialog.binding:
            return
        self.settings.set_custom_binding(str(action), dialog.binding)
        self._ensure_custom_choice()
        self.keyboard.blockSignals(True)
        self.keyboard.setCurrentText(CUSTOM_KEYBOARD_LAYOUT)
        self.keyboard.blockSignals(False)
        self._fill_key_table(CUSTOM_KEYBOARD_LAYOUT)

    def open_dialog(self) -> None:
        self._opening_snapshot = self.settings.snapshot()
        snapshot = self._opening_snapshot
        if snapshot.custom_keyboard_mapping:
            self._ensure_custom_choice()
        widgets = (self.mesh, self.shade, self.background, self.texture_size,
                   self.hide_damage_moving, self.moving_quality, self.maximum_fps, self.accepted,
                   self.diagnostic, self.highlight, self.camera_size,
                   self.sensitivity, self.speed, self.invert, self.keyboard)
        for widget in widgets: widget.blockSignals(True)
        self.mesh.setCurrentText(snapshot.mesh_mode.title())
        self.shade.setChecked(snapshot.shade_faces)
        self.background.setCurrentText(snapshot.background.title())
        texture_index = self.texture_size.findData(snapshot.texture_max_size)
        self.texture_size.setCurrentIndex(max(0, texture_index))
        self.hide_damage_moving.setChecked(snapshot.hide_damage_while_navigating)
        quality_index = self.moving_quality.findData(snapshot.moving_render_scale)
        self.moving_quality.setCurrentIndex(max(0, quality_index))
        self.maximum_fps.setValue(snapshot.maximum_fps)
        self.accepted.setValue(round(snapshot.accepted_opacity*100))
        self.diagnostic.setValue(round(snapshot.diagnostic_opacity*100))
        self.highlight.setValue(round(snapshot.highlight_opacity*100))
        self.camera_size.setValue(round(snapshot.camera_marker_size))
        self.camera_size_value.setText(str(round(snapshot.camera_marker_size)))
        self.sensitivity.setValue(snapshot.pilot_sensitivity)
        self.speed.setValue(snapshot.movement_speed)
        self.invert.setChecked(snapshot.invert_horizontal)
        self.keyboard.setCurrentText(snapshot.keyboard_layout)
        for widget in widgets: widget.blockSignals(False)
        self._fill_key_table(snapshot.keyboard_layout)
        self._fill_label_table(snapshot.label_mapping)
        if self.session is not None:
            self._fill_reprojection_policy(self.session.reprojection_policy)
        self.show(); self.raise_(); self.activateWindow()

    def _apply_changes(self, *, close: bool) -> bool:
        try:
            candidate_mapping = self._label_mapping_from_table()
            candidate_policy = (
                validate_reprojection_policy(self._policy_from_widgets())
                if self.session is not None else None
            )
        except (KeyError, TypeError, ValueError) as exc:
            self.reprojection_identity.setText(f"Invalid option value: {exc}")
            return False
        try:
            self.settings.set_label_mapping(candidate_mapping)
        except (TypeError, ValueError) as exc:
            self.label_table.setToolTip(str(exc))
            return False
        if self.session is not None:
            try:
                self.session.set_reprojection_policy(candidate_policy)
            except (KeyError, TypeError, ValueError) as exc:
                self.reprojection_identity.setText(f"Invalid reprojection policy: {exc}")
                return False
        self.settings.persist()
        if close:
            self._opening_snapshot = None
            self.hide()
        else:
            # Applying is a commit point; Cancel only reverts later previews.
            self._opening_snapshot = self.settings.snapshot()
            if self.session is not None:
                self._fill_reprojection_policy(self.session.reprojection_policy)
        return True

    def _apply(self) -> None:
        self._apply_changes(close=False)

    def _accept(self) -> None:
        self._apply_changes(close=True)

    def _cancel(self) -> None:
        if self._opening_snapshot is not None:
            self.settings.restore(self._opening_snapshot)
        self._opening_snapshot = None; self.hide()

    def reject(self) -> None:
        self._cancel()

    def closeEvent(self, event) -> None:
        self._cancel(); event.accept()
