from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QComboBox, QDialog, QLineEdit,
    QPlainTextEdit, QTextEdit,
)

from .qt_settings import ReviewerSettings


_MODIFIER_MASK = (
    Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
    | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier
)


def _binding_parts(binding: str):
    sequence = QKeySequence.fromString(
        binding, QKeySequence.SequenceFormat.PortableText
    )
    if sequence.count() != 1:
        return None
    combination = sequence[0]
    return int(combination.key()), combination.keyboardModifiers() & _MODIFIER_MASK


def _matches_binding(event, binding: str, *, allow_speed_modifiers: bool = False) -> bool:
    parts = _binding_parts(binding)
    if parts is None or event.key() != parts[0]:
        return False
    expected = parts[1]
    actual = event.modifiers() & _MODIFIER_MASK
    if allow_speed_modifiers:
        allowed_extras = (
            Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.ControlModifier
        )
        return (actual & expected) == expected and not (actual & ~(expected | allowed_extras))
    return actual == expected


class ReviewerInputRouter(QObject):
    """One application-level owner for navigation and window switching keys."""

    def __init__(self, application: QApplication, session, window3d, window2d,
                 settings: ReviewerSettings) -> None:
        super().__init__(application)
        self.application = application
        self.session = session
        self.window3d = window3d
        self.window2d = window2d
        self.viewport = window3d.viewport
        self.settings = settings
        application.installEventFilter(self)
        settings.keyboardChanged.connect(lambda _layout: self.update_tooltips())
        self.update_tooltips()

    def close(self) -> None:
        self.viewport.release_input()
        self.application.removeEventFilter(self)

    def update_tooltips(self) -> None:
        mapping = self.settings.key_mapping()
        self.window3d.navigator.update_tooltips(mapping)
        self.window2d.navigator.update_tooltips(mapping)
        self.window3d.update_navigation_tooltip(mapping)
        self.window3d.status_banner.update_tooltips(mapping)
        self.window2d.status_banner.update_tooltips(mapping)
        self.window2d.update_history_tooltips(mapping)

    @staticmethod
    def _is_text_editor(widget) -> bool:
        return isinstance(widget, (QLineEdit, QTextEdit, QPlainTextEdit,
                                   QAbstractSpinBox, QComboBox))

    def _main_window_active(self):
        active = self.application.activeWindow()
        if active is self.window3d:
            return "3d"
        if active is self.window2d:
            return "2d"
        return None

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind in {QEvent.Type.ApplicationDeactivate, QEvent.Type.WindowDeactivate}:
            if watched in {self.window3d, self.viewport, self.application}:
                self.viewport.release_input()
            return False
        if kind not in {QEvent.Type.KeyPress, QEvent.Type.KeyRelease}:
            return False
        active = self._main_window_active()
        if active is None or isinstance(self.application.activeWindow(), QDialog):
            return False
        if (self.window3d.navigator.browser.isVisible()
                or self.window2d.navigator.browser.isVisible()):
            return False
        pressed = kind == QEvent.Type.KeyPress
        key = event.key()
        modifiers = event.modifiers()
        if key == Qt.Key.Key_Tab and pressed:
            self.viewport.release_input()
            (self.window3d._show_images if active == "3d" else self.window3d._show_3d)()
            return True
        if key == Qt.Key.Key_Escape and pressed:
            if self.viewport.pilot_captured:
                self.viewport.release_input()
                return True
            return False
        focus_widget = self.application.focusWidget()
        if self._is_text_editor(focus_widget):
            return False
        mapping = self.settings.key_mapping()
        pilot = active == "3d" and self.viewport.navigation_mode == "pilot"
        if pressed and not event.isAutoRepeat():
            if _matches_binding(event, mapping["undo_review"]):
                self.session.undo(); return True
            if _matches_binding(event, mapping["redo_review"]):
                self.session.redo(); return True
            if _matches_binding(event, mapping["accept_status"]):
                focus = self.session.focus
                if hasattr(focus, "logical_region_id"):
                    self.session.set_review_status(focus.logical_region_id, "accepted")
                return True
            if _matches_binding(event, mapping["reject_status"]):
                focus = self.session.focus
                if hasattr(focus, "logical_region_id"):
                    self.session.set_review_status(focus.logical_region_id, "rejected")
                return True
            if pilot:
                if _matches_binding(event, mapping["pilot_previous"]):
                    self.session.navigate_damage(-1); return True
                if _matches_binding(event, mapping["pilot_next"]):
                    self.session.navigate_damage(1); return True
            else:
                if _matches_binding(event, mapping["previous"]):
                    self.session.navigate_damage(-1); return True
                if _matches_binding(event, mapping["next"]):
                    self.session.navigate_damage(1); return True
            if active == "3d" and key == Qt.Key.Key_Space:
                self.viewport.pick_focus(self.viewport.width()/2, self.viewport.height()/2)
                return True
        if pilot:
            action = next((
                name for name in ("forward", "left", "back", "right", "down", "up")
                if (
                    (_matches_binding(event, mapping[name], allow_speed_modifiers=True) if pressed
                     else (_binding_parts(mapping[name]) or (-1,))[0] == key)
                )
            ), None)
            if action is not None:
                if not event.isAutoRepeat():
                    self.viewport.set_movement(action, pressed)
                return True
        return False
