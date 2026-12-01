from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .data import ViewerDataset, label_visibility_kind


INDEX_SCHEMA_VERSION = "approach3_reviewer_view_index_v4"


class ViewIndexError(RuntimeError):
    pass


class ViewIndexCancelled(ViewIndexError):
    pass


@dataclass(frozen=True)
class IndexedView:
    logical_region_id: str
    camera_id: str
    score: float
    visible_pixels: float
    short_axis_px: float
    final: bool
    vectors: tuple[tuple[tuple[float, float], ...], ...]
    masks: tuple[dict[str, Any], ...]
    written: bool = False
    visibility_kinds: tuple[str, ...] = ("verified_projection",)
    assignment_roles: tuple[str, ...] = ()


def _sha256(path: Path | None) -> str:
    if path is None or not path.is_file():
        return "missing"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _payload(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    return value.get("payload", value)


def load_aliases(dataset: ViewerDataset) -> dict[str, str]:
    explicit = getattr(dataset, "region_aliases", {})
    if explicit:
        return {
            region_id: str(explicit.get(region_id, region_id))
            for region_id in dataset.regions
        }
    final_path = (
        dataset.final_dataset_root / "metadata" / "container"
        / "hardened_exact_surface_overlap_groups.json"
        if dataset.final_dataset_root is not None else None
    )
    path = (
        final_path
        if final_path is not None and final_path.is_file()
        else dataset.run_root / "exact_surface_overlap_groups.json"
    )
    if not path.is_file():
        return {region_id: region_id for region_id in dataset.regions}
    value = json.loads(path.read_text(encoding="utf-8"))
    aliases = {str(key): str(target) for key, target in value.get("aliases", {}).items()}
    return {
        region_id: aliases.get(region_id, region_id)
        for region_id in dataset.regions
    }


def source_regions_by_logical(
    dataset: ViewerDataset, aliases: dict[str, str]
) -> dict[str, tuple[str, ...]]:
    values: dict[str, list[str]] = {}
    for region_id in sorted(dataset.regions):
        values.setdefault(aliases.get(region_id, region_id), []).append(region_id)
    return {key: tuple(value) for key, value in values.items()}


def index_identity(dataset: ViewerDataset) -> str:
    run_manifest = dataset.run_root / "run_manifest.json"
    delta_manifest = dataset.delta_root.parent / f"{dataset.delta_root.name}.manifest.json"
    final_manifest = None
    if dataset.final_dataset_root is not None:
        candidates = (
            dataset.final_dataset_root / "metadata" / "approach3_learnability_dataset_manifest.json",
            dataset.final_dataset_root / "metadata" / "approach3_robust_dataset_manifest.json",
        )
        final_manifest = next((path for path in candidates if path.is_file()), None)
    restriction_identity = hashlib.sha256(json.dumps(
        [
            (
                str(item.get("proposal_id", "")),
                str(item.get("physical_mask_sha256", "")),
                str(item.get("proposed_mask_sha256", "")),
            )
            for item in getattr(dataset, "spatial_restrictions", ())
        ],
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    value = "|".join((
        INDEX_SCHEMA_VERSION, _sha256(run_manifest), _sha256(delta_manifest),
        _sha256(final_manifest),
        _sha256(getattr(dataset, "prediction_review_path", None)),
        restriction_identity,
    ))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def default_index_root() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        base = str(Path.home() / "AppData" / "Local")
    return Path(base) / "Infraspect" / "AnnotationReprojectionViewer" / "indexes"


class ViewIndex:
    def __init__(self, path: Path, *, identity: str) -> None:
        self.path = path
        self.identity = identity

    @classmethod
    def open_or_build(
        cls,
        dataset: ViewerDataset,
        *,
        cache_root: Path | None = None,
        cancel: threading.Event | None = None,
        progress=None,
    ) -> "ViewIndex":
        identity = index_identity(dataset)
        root = cache_root or default_index_root()
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{identity}.sqlite3"
        if path.is_file() and cls._valid(path, identity):
            return cls(path, identity=identity)
        cls._build(dataset, path, identity, cancel=cancel, progress=progress)
        return cls(path, identity=identity)

    @staticmethod
    def _valid(path: Path, identity: str) -> bool:
        try:
            connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                row = connection.execute(
                    "SELECT value FROM metadata WHERE key='identity'"
                ).fetchone()
                schema = connection.execute("PRAGMA user_version").fetchone()[0]
            finally:
                connection.close()
            return bool(row and row[0] == identity and schema == 4)
        except (OSError, sqlite3.Error):
            return False

    @staticmethod
    def _build(
        dataset: ViewerDataset,
        destination: Path,
        identity: str,
        *,
        cancel: threading.Event | None,
        progress,
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        handle, raw = tempfile.mkstemp(
            prefix=f".{destination.stem}.", suffix=".sqlite3", dir=destination.parent
        )
        os.close(handle)
        temporary = Path(raw)
        aliases = load_aliases(dataset)
        try:
            connection = sqlite3.connect(temporary)
            try:
                connection.executescript("""
                    PRAGMA journal_mode=OFF;
                    PRAGMA synchronous=OFF;
                    PRAGMA user_version=4;
                    CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE aliases(source_region_id TEXT PRIMARY KEY, logical_region_id TEXT NOT NULL);
                    CREATE TABLE views(
                        logical_region_id TEXT NOT NULL,
                        camera_id TEXT NOT NULL,
                        visibility_kind TEXT NOT NULL,
                        assignment TEXT NOT NULL,
                        score REAL NOT NULL,
                        visible_pixels REAL NOT NULL,
                        short_axis_px REAL NOT NULL,
                        final INTEGER NOT NULL,
                        written INTEGER NOT NULL,
                        vectors_json TEXT NOT NULL,
                        masks_json TEXT NOT NULL,
                        PRIMARY KEY(logical_region_id, camera_id, visibility_kind)
                    );
                    CREATE INDEX views_by_region ON views(logical_region_id, final DESC, score DESC);
                """)
                connection.execute(
                    "INSERT INTO metadata(key,value) VALUES('identity',?)", (identity,)
                )
                connection.executemany(
                    "INSERT INTO aliases(source_region_id,logical_region_id) VALUES(?,?)",
                    sorted(aliases.items()),
                )
                if dataset.final_dataset_root is not None and dataset.final_assignments:
                    ViewIndex._build_from_final(
                        dataset, connection, aliases, cancel=cancel, progress=progress
                    )
                else:
                    ViewIndex._build_from_delta(
                        dataset, connection, aliases, cancel=cancel, progress=progress
                    )
                connection.commit()
            finally:
                connection.close()
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    @staticmethod
    def _check_cancel(cancel: threading.Event | None) -> None:
        if cancel is not None and cancel.is_set():
            raise ViewIndexCancelled("view-index construction was cancelled")

    @staticmethod
    def _upsert(connection: sqlite3.Connection, view: IndexedView) -> None:
        kind = view.visibility_kinds[0]
        assignment = view.assignment_roles[0] if view.assignment_roles else "unknown"
        previous = connection.execute(
            """SELECT assignment,score,visible_pixels,short_axis_px,final,written,
                      vectors_json,masks_json FROM views
               WHERE logical_region_id=? AND camera_id=? AND visibility_kind=?""",
            (view.logical_region_id, view.camera_id, kind),
        ).fetchone()
        vectors = list(view.vectors)
        masks = list(view.masks)
        if previous is not None:
            assignment = previous[0] if previous[0] == assignment else "mixed"
            score = max(float(previous[1]), view.score)
            visible_pixels = float(previous[2]) + view.visible_pixels
            short_axis = max(float(previous[3]), view.short_axis_px)
            final = bool(previous[4]) or view.final
            written = bool(previous[5]) or view.written
            vectors = json.loads(previous[6]) + vectors
            masks = json.loads(previous[7]) + masks
        else:
            score, visible_pixels, short_axis = (
                view.score, view.visible_pixels, view.short_axis_px
            )
            final, written = view.final, view.written
        connection.execute(
            "INSERT OR REPLACE INTO views VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                view.logical_region_id, view.camera_id, kind, assignment,
                score, visible_pixels, short_axis, int(final), int(written),
                json.dumps(vectors, separators=(",", ":")),
                json.dumps(masks, separators=(",", ":")),
            ),
        )

    @staticmethod
    def _build_from_final(dataset, connection, aliases, *, cancel, progress) -> None:
        assignments = list(dataset.final_assignments.values())
        total = len(assignments)
        for index, assignment in enumerate(sorted(assignments, key=lambda item: item["camera_id"]), 1):
            ViewIndex._check_cancel(cancel)
            path = dataset.final_dataset_root / assignment["metadata_file"]
            value = json.loads(path.read_text(encoding="utf-8"))
            grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for row in value.get("label_rows", []):
                kind = label_visibility_kind(row)
                if kind is None or kind == "source_annotation":
                    continue
                logical = aliases.get(str(row["region_id"]), str(row["region_id"]))
                grouped.setdefault((logical, kind), []).append(row)
            role = str(assignment.get("assignment", "unknown"))
            for (logical, kind), rows in grouped.items():
                metrics = [row.get("decision", {}).get("geometry_metrics", {}) for row in rows]
                ViewIndex._upsert(connection, IndexedView(
                    logical_region_id=logical,
                    camera_id=str(assignment["camera_id"]),
                    score=max(float(row.get("decision", {}).get("score", 0.0)) for row in rows),
                    visible_pixels=sum(float(item.get("visible_pixels", 0.0)) for item in metrics),
                    short_axis_px=max(float(item.get("projected_short_axis_px", 0.0)) for item in metrics),
                    final=role == "main",
                    vectors=tuple(tuple(tuple(map(float, vertex)) for vertex in row["normalized_vertices"]) for row in rows),
                    masks=tuple(row.get("authoritative_mask_rle", {}) for row in rows),
                    written=True, visibility_kinds=(kind,), assignment_roles=(role,),
                ))
            if progress and (index == total or index % 25 == 0):
                progress(index, total, str(assignment["camera_id"]))
        # A mixed-quality camera may deliberately have no exported label row
        # and therefore no ordinary dataset assignment.  It still has to be
        # discoverable when the reviewer opts in and explicitly applies the
        # exact spatial proposal. Add only missing region/camera pairs;
        # existing written views already make the proposal camera navigable.
        for proposal in getattr(dataset, "spatial_restrictions", ()):
            if (
                proposal.get("observation_kind") != "projected_observation"
                or proposal.get("outcome") not in {"trimmed", "mixed_requires_review"}
            ):
                continue
            raw = str(proposal["region_id"])
            logical = aliases.get(raw, raw)
            camera_id = str(proposal["camera_id"])
            represented = connection.execute(
                "SELECT 1 FROM views WHERE logical_region_id=? AND camera_id=? LIMIT 1",
                (logical, camera_id),
            ).fetchone()
            if represented:
                continue
            physical_components = proposal.get("physical_components", [])
            ViewIndex._upsert(connection, IndexedView(
                logical_region_id=logical, camera_id=camera_id, score=0.0,
                visible_pixels=float(
                    sum(proposal.get("physical_mask_rle", {}).get("counts", [])[1::2])
                ),
                short_axis_px=0.0, final=False,
                vectors=tuple(
                    tuple(tuple(map(float, point)) for point in contour)
                    for contour in physical_components
                ),
                masks=(proposal["physical_mask_rle"],), written=False,
                visibility_kinds=("needs_review_projection",),
                assignment_roles=("spatial_restriction_review",),
            ))

    @staticmethod
    def _build_from_delta(dataset, connection, aliases, *, cancel, progress) -> None:
        paths = sorted(dataset.delta_root.glob("*.json"))
        total = len(paths)
        for index, path in enumerate(paths, 1):
            ViewIndex._check_cancel(cancel)
            value = _payload(path)
            if value.get("camera_status") == "main_eligible":
                for candidate in value.get("candidates", []):
                    accepted = [
                        component for component in candidate.get("components", [])
                        if component.get("decision", {}).get("status") == "accepted"
                        and isinstance(component.get("mask_rle"), dict)
                    ]
                    if not accepted:
                        continue
                    raw = str(candidate["region_id"])
                    logical = aliases.get(raw, raw)
                    metrics = [item["decision"].get("geometry_metrics", {}) for item in accepted]
                    ViewIndex._upsert(connection, IndexedView(
                        logical_region_id=logical,
                        camera_id=str(value["camera_id"]),
                        score=max(float(item["decision"].get("score", 0.0)) for item in accepted),
                        visible_pixels=sum(float(item.get("visible_pixels", 0.0)) for item in metrics),
                        short_axis_px=max(float(item.get("projected_short_axis_px", 0.0)) for item in metrics),
                        final=False, vectors=(),
                        masks=tuple(item["mask_rle"] for item in accepted),
                        written=False, visibility_kinds=("verified_projection",),
                    ))
            if progress and (index == total or index % 25 == 0):
                progress(index, total, str(value.get("camera_id", path.stem)))

    def best_views(
        self,
        logical_region_id: str,
        *,
        excluded_camera_ids: Iterable[str] = (),
        visibility_kinds: Iterable[str] = (
            "projected_source", "verified_projection", "needs_review_projection"
        ),
        limit: int = 3,
    ) -> tuple[IndexedView, ...]:
        excluded = set(excluded_camera_ids)
        allowed = set(visibility_kinds)
        if not allowed:
            return ()
        connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            rows = connection.execute(
                """
                SELECT logical_region_id,camera_id,visibility_kind,assignment,
                       score,visible_pixels,short_axis_px,final,written,
                       vectors_json,masks_json
                FROM views WHERE logical_region_id=?
                """,
                (logical_region_id,),
            ).fetchall()
        finally:
            connection.close()
        grouped: dict[str, list[tuple[Any, ...]]] = {}
        for row in rows:
            if row[1] in excluded or row[2] not in allowed:
                continue
            grouped.setdefault(str(row[1]), []).append(row)
        result = []
        for camera_id, values in grouped.items():
            result.append(IndexedView(
                logical_region_id=str(values[0][0]), camera_id=camera_id,
                score=max(float(value[4]) for value in values),
                visible_pixels=sum(float(value[5]) for value in values),
                short_axis_px=max(float(value[6]) for value in values),
                final=any(bool(value[7]) for value in values),
                vectors=tuple(
                    tuple(tuple(vertex) for vertex in polygon)
                    for value in values for polygon in json.loads(value[9])
                ),
                masks=tuple(mask for value in values for mask in json.loads(value[10])),
                written=any(bool(value[8]) for value in values),
                visibility_kinds=tuple(sorted({str(value[2]) for value in values})),
                assignment_roles=tuple(sorted({str(value[3]) for value in values})),
            ))
        result.sort(key=lambda value: (
            not value.final,
            "needs_review_projection" in value.visibility_kinds,
            -value.score, -value.visible_pixels, -value.short_axis_px, value.camera_id,
        ))
        return tuple(result[:limit])
