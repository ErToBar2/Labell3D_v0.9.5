from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReviewCommand:
    """One reversible user operation.

    Patch payloads live in the review store.  The interactive history retains
    only their immutable references, so projection masks and vectors are never
    copied into the UI undo stack.
    """

    action_id: str
    label: str
    before_patch: dict[str, Any]
    after_patch: dict[str, Any]
    focus_before: dict[str, Any] | None = None
    focus_after: dict[str, Any] | None = None


class ReviewHistory:
    """Session-local bounded undo/redo history."""

    def __init__(self, limit: int = 50) -> None:
        if limit < 1:
            raise ValueError("review history limit must be positive")
        self.limit = int(limit)
        self._undo: list[ReviewCommand] = []
        self._redo: list[ReviewCommand] = []

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    def push(self, command: ReviewCommand) -> None:
        self._undo.append(command)
        if len(self._undo) > self.limit:
            del self._undo[: len(self._undo) - self.limit]
        self._redo.clear()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_label(self) -> str:
        return self._undo[-1].label if self._undo else ""

    @property
    def redo_label(self) -> str:
        return self._redo[-1].label if self._redo else ""

    def take_undo(self) -> ReviewCommand | None:
        if not self._undo:
            return None
        command = self._undo.pop()
        self._redo.append(command)
        return command

    def take_redo(self) -> ReviewCommand | None:
        if not self._redo:
            return None
        command = self._redo.pop()
        self._undo.append(command)
        return command

    def rollback_undo(self, command: ReviewCommand) -> None:
        if self._redo and self._redo[-1] is command:
            self._redo.pop()
        self._undo.append(command)

    def rollback_redo(self, command: ReviewCommand) -> None:
        if self._undo and self._undo[-1] is command:
            self._undo.pop()
        self._redo.append(command)

