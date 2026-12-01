from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QListWidget, QMessageBox, QPushButton, QSizePolicy, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from .qt_session import ReviewSession


class DamageIdBrowser(QFrame):
    def __init__(self, navigator: "DamageNavigator") -> None:
        super().__init__(navigator, Qt.WindowType.Popup)
        self.navigator = navigator
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter damage IDs")
        self.ids = QListWidget()
        self.ids.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.filter)
        layout.addWidget(self.ids, 1)
        self.resize(510, 440)
        self.filter.textChanged.connect(self.populate)
        self.filter.returnPressed.connect(self.activate_current)
        self.ids.itemDoubleClicked.connect(lambda _item: self.activate_current())
        self.ids.itemActivated.connect(lambda _item: self.activate_current())

    def open(self) -> None:
        self.filter.clear()
        self.populate("")
        position = self.navigator.search.mapToGlobal(QPoint(0, self.navigator.search.height()))
        self.move(position)
        self.show()
        self.raise_()
        self.filter.setFocus()

    def populate(self, value: str) -> None:
        needle = value.strip().casefold()
        self.ids.clear()
        for damage_id in self.navigator.session.damage_ids():
            searchable = self.navigator.session.quality_search_text(damage_id)
            if not needle or needle in searchable:
                self.ids.addItem(damage_id)
        if self.ids.count():
            self.ids.setCurrentRow(0)

    def activate_current(self) -> None:
        item = self.ids.currentItem()
        if item is None:
            return
        if self.navigator.activate_id(item.text()):
            self.hide()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.hide(); event.accept(); return
        super().keyPressEvent(event)


class DamageNavigator(QWidget):
    def __init__(self, session: ReviewSession) -> None:
        super().__init__()
        self.session = session
        self.previous = QPushButton("Previous")
        self.damage_label = QLabel("Damage")
        self.position = QLineEdit()
        self.position.setPlaceholderText("#")
        self.position.setFixedWidth(54)
        self.position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.position.setValidator(QIntValidator(1, 1, self.position))
        self.position.setToolTip(
            "Enter a damage number and press Enter to jump"
        )
        self.suffix = QLabel("from 0 |")
        self.suffix.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.suffix.setMinimumWidth(410)
        self.suffix.setToolTip("Current logical Damage ID (selectable for copy)")
        self.next = QPushButton("Next")
        self.search = QPushButton("Search Damage ID")
        self.browser = DamageIdBrowser(self)
        identity = QHBoxLayout()
        identity.setContentsMargins(0, 0, 0, 0); identity.setSpacing(4)
        for widget in (self.damage_label, self.position, self.suffix):
            identity.addWidget(widget)
        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0); controls.setSpacing(4)
        controls.addStretch(1)
        controls.addWidget(self.previous); controls.addWidget(self.next)
        controls.addWidget(self.search); controls.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0); layout.setSpacing(3)
        layout.addLayout(identity); layout.addLayout(controls)
        self.previous.clicked.connect(lambda: session.navigate_damage(-1))
        self.next.clicked.connect(lambda: session.navigate_damage(1))
        self.position.returnPressed.connect(self._activate_position)
        self.position.textEdited.connect(lambda _value: self._set_valid(True))
        self.search.clicked.connect(self.browser.open)
        session.navigationChanged.connect(self._update)
        session.focusChanged.connect(lambda _focus: self._sync())
        session.reviewChanged.connect(self._sync)
        session.datasetChanged.connect(lambda _dataset: self._sync())
        self._sync()

    def update_tooltips(self, mapping: dict[str, str]) -> None:
        self.previous.setToolTip(
            f"Previous damage ({mapping['previous']}; {mapping['pilot_previous']} in 3D Pilot)"
        )
        self.next.setToolTip(
            f"Next damage ({mapping['next']}; {mapping['pilot_next']} in 3D Pilot)"
        )

    def _set_valid(self, valid: bool) -> None:
        self.position.setStyleSheet("" if valid else "QLineEdit{border:1px solid #e14b4b;}")

    def _activate_position(self) -> None:
        try:
            requested = int(self.position.text())
        except ValueError:
            requested = 0
        if self.session.navigate_to_position(requested) is None:
            self._set_valid(False)
            self.session.statusChanged.emit("Damage number is outside the active range")

    def activate_id(self, value: str) -> bool:
        logical = self.session.activate_damage_id(value)
        if logical is None:
            self._set_valid(False)
            self.session.statusChanged.emit("Unknown Damage ID or source-child alias")
            return False
        self._set_valid(True)
        return True

    def _sync(self) -> None:
        self._update(*self.session.navigation_position())

    def _update(self, current: int, total: int, damage_id: str) -> None:
        self.previous.setEnabled(total > 0 and current > 1)
        self.next.setEnabled(total > 0 and (current == 0 or current < total))
        validator = self.position.validator()
        if isinstance(validator, QIntValidator):
            validator.setRange(1, max(1, total))
        display = str(current) if current else ""
        if self.position.text() != display:
            self.position.blockSignals(True)
            self.position.setText(display)
            self.position.setModified(False)
            self.position.blockSignals(False)
        self.suffix.setText(f"from {total} | {damage_id}" if damage_id else f"from {total} |")
        self._set_valid(True)
        if self.browser.isVisible():
            self.browser.populate(self.browser.filter.text())

    def _search(self) -> None:
        # Stable compatibility entry point used by older automation.
        self.browser.open()


class ReviewStatusBanner(QFrame):
    COLORS = {
        "accepted": ("#009E73", "white"),
        "needs_review": ("#E69F00", "#161616"),
        "low_quality_source": ("#E69F00", "#161616"),
        "rejected": ("#CC3311", "white"),
        "unreviewed": ("#777777", "white"),
    }
    LABELS = {
        "accepted": "Accepted", "needs_review": "Needs Review",
        "low_quality_source": "Low-quality Source", "unreviewed": "Unreviewed",
        "rejected": "Rejected",
    }

    def __init__(self, session: ReviewSession, *, show_history: bool = False) -> None:
        super().__init__()
        self.session = session
        self.setObjectName("reviewStatusBanner")
        self.setMinimumHeight(72)
        self.navigator = DamageNavigator(session)
        self.status = QComboBox()
        self.status.setMinimumWidth(190)
        self.status.addItem("Reset to source status", "source_default")
        self.status.addItem("Restore previous status", "restore_previous")
        for value in (
            "unreviewed", "needs_review", "low_quality_source", "accepted", "rejected"
        ):
            self.status.addItem(self.LABELS[value], value)
        self.status.activated.connect(self._assign_status)
        left = QWidget(); left_layout = QHBoxLayout(left)
        left_layout.setContentsMargins(8, 0, 0, 0)
        self.undo = QPushButton("Undo")
        self.redo = QPushButton("Redo")
        self.undo.clicked.connect(session.undo); self.redo.clicked.connect(session.redo)
        self.undo.setVisible(show_history); self.redo.setVisible(show_history)
        left_layout.addWidget(self.undo); left_layout.addWidget(self.redo); left_layout.addStretch(1)
        left.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        right = QWidget(); right_layout = QHBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 8, 0)
        right_layout.addStretch(1); right_layout.addWidget(QLabel("Status")); right_layout.addWidget(self.status)
        right.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout = QGridLayout(self); layout.setContentsMargins(8, 4, 8, 4)
        layout.setColumnStretch(0, 1); layout.setColumnStretch(2, 1)
        layout.addWidget(left, 0, 0); layout.addWidget(self.navigator, 0, 1); layout.addWidget(right, 0, 2)
        session.historyChanged.connect(self._history_changed)
        session.focusChanged.connect(lambda _focus: self.refresh())
        session.reviewChanged.connect(self.refresh)
        session.filtersChanged.connect(self.refresh)
        session.datasetChanged.connect(lambda _dataset: self.refresh())
        self.refresh()
        self._history_changed(
            session.history.can_undo, session.history.can_redo,
            session.history.undo_label, session.history.redo_label,
        )

    def _history_changed(
        self, can_undo: bool, can_redo: bool, undo_label: str, redo_label: str,
    ) -> None:
        self.undo.setEnabled(can_undo); self.redo.setEnabled(can_redo)
        self.undo.setToolTip(f"Undo {undo_label}" if undo_label else "Nothing to undo")
        self.redo.setToolTip(f"Redo {redo_label}" if redo_label else "Nothing to redo")

    def _show_why(self) -> None:
        from .qt_focus import DamageFocus
        focus = self.session.focus
        if not isinstance(focus, DamageFocus):
            return
        details = self.session.status_details(focus.logical_region_id)
        records = details.get("quality_diagnostics", [])
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Why? — {focus.logical_region_id}")
        dialog.resize(900, 520)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(str(details.get("status_reason", "No automatic reason available."))))
        rows: list[tuple[str, str]] = []
        for record in records:
            rows.extend((
                ("Effective quality", str(record.get("effective_instance_quality"))),
                ("Original source", str(record.get("source_observation_quality"))),
                ("Active reference", str(record.get("active_source_reference", {}).get("reference_type"))),
                ("Geometry confidence", str(record.get("geometry_confidence"))),
                ("Review state", str(record.get("review_state"))),
                ("Reason codes", ", ".join(map(str, record.get("reason_codes", []))) or "none"),
            ))
            for dimension, score in record.get("dimension_scores", {}).items():
                rows.append((f"{dimension.title()} score", "N/A" if score is None else f"{float(score):.1f}/100"))
            counts = record.get("target_observation_counts", {})
            for name in ("hq", "needs_review", "rejected", "total"):
                rows.append((f"Target {name}", str(counts.get(name, 0))))
        table = QTableWidget(len(rows), 2)
        table.setHorizontalHeaderLabels(("Metric", "Value / decision"))
        for row, (name, value) in enumerate(rows):
            table.setItem(row, 0, QTableWidgetItem(name))
            table.setItem(row, 1, QTableWidgetItem(value))
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(table)
        close = QPushButton("Close"); close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec()

    def update_tooltips(self, mapping: dict[str, str]) -> None:
        self.navigator.update_tooltips(mapping)
        self.status.setToolTip(
            f"Accepted: {mapping['accept_status']} · Rejected: {mapping['reject_status']}"
        )
        if self.undo.isVisible():
            self.undo.setText(f"Undo [{mapping['undo_review']}]")
            self.redo.setText(f"Redo [{mapping['redo_review']}]")

    def _assign_status(self, _index: int) -> None:
        if self.status.signalsBlocked():
            return
        focus = self.session.focus
        from .qt_focus import DamageFocus
        if not isinstance(focus, DamageFocus):
            return
        value = str(self.status.currentData())
        if value == "rejected" and self.session.review_status(focus.logical_region_id) != "rejected":
            answer = QMessageBox.warning(
                self, "Reject damage",
                "Move this damage and every reprojection to Rejected? Provenance remains recoverable.",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Ok:
                self.refresh(); return
        try:
            self.session.set_review_status(focus.logical_region_id, value)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot change review status", str(exc))
        self.refresh()

    def refresh(self) -> None:
        from .qt_focus import DamageFocus
        focus = self.session.focus
        if isinstance(focus, DamageFocus):
            details = self.session.status_details(focus.logical_region_id)
            effective = str(details["effective_status"])
            override = details["reviewer_override"]
            self.status.blockSignals(True)
            if override is None and effective != "rejected":
                self.status.setItemText(
                    0, f"Source: {self.LABELS.get(effective, effective)}"
                )
                self.status.setCurrentIndex(0)
            else:
                index = self.status.findData(effective)
                self.status.setCurrentIndex(max(0, index))
            self.status.setEnabled(True); self.status.blockSignals(False)
        else:
            effective = "unreviewed"
            self.status.blockSignals(True); self.status.setCurrentIndex(0)
            self.status.setEnabled(False); self.status.blockSignals(False)
        background, foreground = self.COLORS[effective]
        self.setStyleSheet(
            f"QFrame#reviewStatusBanner{{background:{background};border-radius:6px;}}"
            f"QFrame#reviewStatusBanner QLabel{{color:{foreground};font-weight:600;}}"
        )
