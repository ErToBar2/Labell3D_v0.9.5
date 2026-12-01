from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

from .config import is_within, repository_root
from .hashing import atomic_write_bytes, atomic_write_json, canonical_json_sha256, sha256_bytes, sha256_file
from .learnability import (
    _project_baseline,
    _source_decision,
    load_learnability_configuration,
    source_polygon_feature_metrics_rgb,
)
from .semantic_experiment import BridgeSpec, HumanPolygon, _human_polygons, _image_index
from .semantic_predictions import decode_compressed_coco_rle


CONFIG_SCHEMA = "annotation_reprojection_human_visibility_config_v1"
PATHS_SCHEMA = "annotation_reprojection_human_visibility_paths_v1"
MANIFEST_SCHEMA = "annotation_reprojection_human_visibility_manifest_v1"


class HumanVisibilityDatasetError(RuntimeError):
    pass


@dataclass(frozen=True)
class Paths:
    human_raw_root: Path
    projection_processing_root: Path
    baseline_dataset_root: Path
    output_root: Path
    run_root: Path


@dataclass(frozen=True)
class Configuration:
    settings: dict[str, Any]
    paths: Paths
    bridges: tuple[BridgeSpec, ...]
    quality_file: Path
    identity: str


def _yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise HumanVisibilityDatasetError(f"cannot read configuration {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise HumanVisibilityDatasetError(f"configuration is not an object: {path}")
    return value


def _resolve(base: Path, value: Any, *, exists: bool) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise HumanVisibilityDatasetError("a required local path is missing")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    try:
        return path.resolve(strict=exists)
    except FileNotFoundError as exc:
        raise HumanVisibilityDatasetError(f"local path does not exist: {value}") from exc


def load_configuration(config_file: Path | None = None, paths_file: Path | None = None) -> Configuration:
    root = repository_root()
    config_path = (config_file or root / "configs" / "human_visibility_dataset.yaml").resolve(strict=True)
    local_path = (paths_file or root / "configs" / "human_visibility_dataset.paths.local.yaml").resolve(strict=True)
    settings = _yaml(config_path)
    local = _yaml(local_path)
    if settings.get("schema_version") != CONFIG_SCHEMA or local.get("schema_version") != PATHS_SCHEMA:
        raise HumanVisibilityDatasetError("unsupported human-visibility configuration schema")
    if settings.get("spatial_restrictions") not in {"off", False}:
        raise HumanVisibilityDatasetError("spatial restrictions must remain off for this experiment")
    if list(map(int, settings.get("source_classes", []))) != [0, 1]:
        raise HumanVisibilityDatasetError("the paired human experiment requires source classes 0 and 1")
    if float(settings.get("label_enlargement_factor", 0.0)) != 1.0:
        raise HumanVisibilityDatasetError("the paired human experiment requires magnification 1.0")
    paths = Paths(
        human_raw_root=_resolve(local_path.parent, local.get("human_raw_root"), exists=True),
        projection_processing_root=_resolve(local_path.parent, local.get("projection_processing_root"), exists=True),
        baseline_dataset_root=_resolve(local_path.parent, local.get("baseline_dataset_root"), exists=True),
        output_root=_resolve(local_path.parent, local.get("output_root"), exists=False),
        run_root=_resolve(local_path.parent, local.get("run_root"), exists=False),
    )
    for protected in (paths.human_raw_root, paths.projection_processing_root, paths.baseline_dataset_root):
        if is_within(paths.output_root, protected) or is_within(protected, paths.output_root):
            raise HumanVisibilityDatasetError(f"output overlaps protected input: {paths.output_root} / {protected}")
    if not is_within(paths.run_root, root / "runs"):
        raise HumanVisibilityDatasetError("run_root must remain below repository runs")
    quality_file = (root / str(settings["quality_config"])).resolve(strict=True)
    bridges = tuple(
        BridgeSpec(
            bridge_id=str(item["bridge_id"]),
            site_folder=str(item["site_folder"]),
            project_key=str(item["bridge_id"]).casefold(),
            split="train",
            paths_config=None,
            pipeline_config=None,
        )
        for item in settings.get("bridges", [])
    )
    if not bridges:
        raise HumanVisibilityDatasetError("no training bridges are configured")
    identity = canonical_json_sha256(
        {
            "schema_version": "annotation_reprojection_human_visibility_identity_v1",
            "settings": settings,
            "quality_sha256": sha256_file(quality_file),
            "baseline_observations_sha256": sha256_file(paths.baseline_dataset_root / "manifests" / "observations.coco.json"),
            "baseline_tiles_sha256": sha256_file(paths.baseline_dataset_root / "manifests" / "tile_manifest.csv"),
            "baseline_source_frames_sha256": sha256_file(paths.baseline_dataset_root / "manifests" / "source_frames.csv"),
            "source_labels": [
                {
                    "path": path.relative_to(paths.human_raw_root).as_posix(),
                    "sha256": sha256_file(path),
                }
                for bridge in bridges
                for path in sorted(
                    (paths.human_raw_root / bridge.site_folder / "labels_orig").glob("*.txt"),
                    key=lambda value: value.as_posix().casefold(),
                )
            ],
        }
    )
    return Configuration(settings, paths, bridges, quality_file, identity)


def _atomic_png(path: Path, values: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", np.asarray(values), [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise HumanVisibilityDatasetError(f"cannot encode PNG: {path}")
    data = encoded.tobytes()
    if path.is_file():
        if sha256_file(path) != sha256_bytes(data):
            raise HumanVisibilityDatasetError(f"completed artifact differs: {path}")
        return
    atomic_write_bytes(path, data)


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if sha256_file(source) != sha256_file(destination):
            raise HumanVisibilityDatasetError(f"completed artifact differs: {destination}")
        return
    try:
        os.link(source, destination)
    except OSError:
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.copying")
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _read_mask(path: Path) -> np.ndarray:
    values = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if values is None or values.ndim != 2:
        raise HumanVisibilityDatasetError(f"invalid semantic mask: {path}")
    return values


class HumanVisibilityDataset:
    def __init__(self, configuration: Configuration) -> None:
        self.configuration = configuration
        self.configuration.paths.run_root.mkdir(parents=True, exist_ok=True)
        self.evidence_path = self.configuration.paths.run_root / "human_visibility_evidence.json"

    def _inventories(self) -> dict[str, tuple[HumanPolygon, ...]]:
        return {
            bridge.bridge_id: _human_polygons(
                bridge,
                self.configuration.paths.human_raw_root,
                self.configuration.paths.projection_processing_root,
            )
            for bridge in self.configuration.bridges
        }

    def prepare(self, *, workers: int | None = None) -> Path:
        if self.evidence_path.is_file():
            existing = json.loads(self.evidence_path.read_text(encoding="utf-8"))
            if existing.get("run_identity") != self.configuration.identity:
                raise HumanVisibilityDatasetError("human-quality evidence has another input identity")
            return self.evidence_path
        settings = load_learnability_configuration(self.configuration.quality_file)
        inventories = self._inventories()
        with (
            self.configuration.paths.baseline_dataset_root / "manifests" / "source_frames.csv"
        ).open("r", encoding="utf-8", newline="") as stream:
            expected_image_hashes = {
                (str(row["site_id"]), str(row["image_id"]).casefold()): str(row["source_image_sha256"])
                for row in csv.DictReader(stream)
            }
        output: dict[str, Any] = {}
        worker_count = workers or int(self.configuration.settings.get("execution", {}).get("workers", 1))
        cv2.setNumThreads(1)
        for bridge in self.configuration.bridges:
            polygons = inventories[bridge.bridge_id]
            by_camera: dict[str, list[HumanPolygon]] = defaultdict(list)
            for polygon in polygons:
                by_camera[polygon.camera_id.casefold()].append(polygon)
            image_root = self.configuration.paths.projection_processing_root / bridge.site_folder / "3_Mapping"
            images = _image_index(image_root)

            def evaluate(camera_key: str) -> tuple[dict[str, dict[str, Any]], str]:
                image_bytes = images[camera_key].read_bytes()
                actual_hash = sha256_bytes(image_bytes)
                expected_hash = expected_image_hashes.get((bridge.bridge_id, camera_key))
                if expected_hash != actual_hash:
                    raise HumanVisibilityDatasetError(
                        f"source image changed since A1: {bridge.bridge_id}/{images[camera_key].name}"
                    )
                with Image.open(BytesIO(image_bytes)) as opened:
                    rgb = np.asarray(opened.convert("RGB"))
                return (
                    {
                        polygon.observation_id: source_polygon_feature_metrics_rgb(
                            np.asarray(polygon.pixel_vertices, dtype=np.float64), rgb, settings
                        )
                        for polygon in by_camera[camera_key]
                    },
                    actual_hash,
                )

            metrics: dict[str, dict[str, Any]] = {}
            camera_keys = sorted(by_camera)
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                for index, (values, _image_hash) in enumerate(pool.map(evaluate, camera_keys), 1):
                    metrics.update(values)
                    if index == 1 or index % 20 == 0 or index == len(camera_keys):
                        print(f"[A2 quality/{bridge.bridge_id}] {index}/{len(camera_keys)}", flush=True)
            calibration = [metrics[item.observation_id] for item in polygons if item.class_id == 0]
            baseline = _project_baseline(calibration, settings)
            observations: list[dict[str, Any]] = []
            for polygon in polygons:
                status, reasons = _source_decision(metrics[polygon.observation_id], baseline, settings)
                observations.append(
                    {
                        "observation_id": polygon.observation_id,
                        "baseline_observation_id": f"{bridge.bridge_id}__{polygon.camera_id}__obs-{polygon.source_line_number:04d}",
                        "camera_id": polygon.camera_id,
                        "source_line": polygon.source_line_number,
                        "source_line_sha256": polygon.source_line_sha256,
                        "provenance_class_id": polygon.class_id,
                        "source_status": status,
                        "reason_codes": reasons,
                        "metrics": metrics[polygon.observation_id],
                    }
                )
            output[bridge.bridge_id] = {
                "site_folder": bridge.site_folder,
                "project_baseline": baseline,
                "observations": observations,
                "counts": {
                    "total": len(observations),
                    "trainable": sum(item["source_status"] == "trainable_source" for item in observations),
                    "ignore": sum(item["source_status"] != "trainable_source" for item in observations),
                },
            }
        document = {
            "schema_version": "annotation_reprojection_human_visibility_evidence_v1",
            "run_identity": self.configuration.identity,
            "spatial_restrictions_applied": False,
            "projection_pipeline_used": False,
            "source_classes": [0, 1],
            "bridges": output,
        }
        atomic_write_json(self.evidence_path, document)
        return self.evidence_path

    def _baseline_coco(self) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        path = self.configuration.paths.baseline_dataset_root / "manifests" / "observations.coco.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        images = {int(item["id"]): item for item in document["images"]}
        by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for annotation in document["annotations"]:
            image = images[int(annotation["image_id"])]
            by_image[str(image["stable_id"])].append(annotation)
        return document, dict(by_image)

    def build(self, *, resume: bool = False) -> Path:
        evidence_path = self.prepare()
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        output = self.configuration.paths.output_root
        manifest_path = output / "manifests" / "dataset_manifest.json"
        if manifest_path.is_file():
            self.validate()
            return manifest_path
        baseline = self.configuration.paths.baseline_dataset_root
        _, annotations_by_image = self._baseline_coco()
        decision_by_baseline_id = {
            str(item["baseline_observation_id"]): item
            for bridge in evidence["bridges"].values()
            for item in bridge["observations"]
        }
        tile_manifest = baseline / "manifests" / "tile_manifest.csv"
        with tile_manifest.open("r", encoding="utf-8", newline="") as stream:
            tile_rows = [row for row in csv.DictReader(stream) if row["split"] == "train"]
        full_cache: dict[str, np.ndarray] = {}
        output_rows: list[dict[str, Any]] = []
        for index, row in enumerate(tile_rows, 1):
            stable_image = f"{row['site_id']}__{row['image_id']}"
            full = full_cache.get(stable_image)
            if full is None:
                site_folder = next(
                    bridge.site_folder for bridge in self.configuration.bridges if bridge.bridge_id == row["site_id"]
                )
                baseline_full = _read_mask(
                    self.configuration.paths.human_raw_root / site_folder / "masks" / f"{row['image_id']}.png"
                )
                accepted = np.zeros_like(baseline_full, dtype=bool)
                for annotation in annotations_by_image.get(stable_image, []):
                    decision = decision_by_baseline_id.get(str(annotation["stable_id"]))
                    if decision is None:
                        raise HumanVisibilityDatasetError(f"quality decision is missing: {annotation['stable_id']}")
                    if decision["source_status"] == "trainable_source":
                        accepted |= decode_compressed_coco_rle(annotation["segmentation"])
                foreground = (baseline_full == 1) & accepted
                ignored = (baseline_full == 1) & ~foreground
                full = np.zeros_like(baseline_full, dtype=np.uint8)
                full[ignored] = 255
                full[foreground] = 1
                full_cache[stable_image] = full
                full_target = output / "metadata" / "full_masks" / row["site_id"] / f"{row['image_id']}.png"
                _atomic_png(full_target, full)
            x0, y0, x1, y1 = map(int, (row["x0"], row["y0"], row["x1"], row["y1"]))
            tile = full[y0:y1, x0:x1]
            source_image = baseline / row["dataset_image"]
            target_image = output / row["dataset_image"]
            target_mask = output / "masks" / "train" / f"{row['tile_id']}.png"
            _link_or_copy(source_image, target_image)
            _atomic_png(target_mask, tile)
            output_rows.append(
                {
                    **row,
                    "foreground_pixels": int(np.count_nonzero(tile == 1)),
                    "ignore_pixels": int(np.count_nonzero(tile == 255)),
                    "dataset_mask": target_mask.relative_to(output).as_posix(),
                    "a1_tile_mask_sha256": row["tile_mask_sha256"],
                    "a2_tile_mask_sha256": sha256_file(target_mask),
                }
            )
            if index == 1 or index % 100 == 0 or index == len(tile_rows):
                print(f"[A2 paired tiles] {index}/{len(tile_rows)}", flush=True)
        for split in ("valid", "test"):
            for kind in ("images", "masks"):
                for source in sorted((baseline / kind / split).glob("*"), key=lambda path: path.name.casefold()):
                    if source.is_file():
                        _link_or_copy(source, output / kind / split / source.name)
        for name in ("train.txt", "valid_full.txt", "test_full.txt", "data.yaml"):
            source = baseline / name
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            data = source.read_bytes()
            if destination.is_file() and destination.read_bytes() != data:
                raise HumanVisibilityDatasetError(f"completed scaffold differs: {destination}")
            if not destination.is_file():
                atomic_write_bytes(destination, data)
        _write_csv(output / "manifests" / "tile_manifest.csv", output_rows)
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "dataset_id": str(self.configuration.settings["dataset_id"]),
            "run_identity": self.configuration.identity,
            "paired_baseline": str(baseline),
            "paired_baseline_manifest_sha256": sha256_file(tile_manifest),
            "source_classes_mapped_to_foreground": [0, 1],
            "spatial_restrictions_applied": False,
            "projection_pipeline_used": False,
            "filter_granularity": "whole_human_polygon_in_authored_image",
            "semantic_values": {"background": 0, "foreground": 1, "ignore": 255},
            "counts": {
                "train_tiles": len(tile_rows),
                "valid_tiles": len(list((output / "images" / "valid").glob("*"))),
                "test_tiles": len(list((output / "images" / "test").glob("*"))),
                "human_observations": sum(
                    len(item["observations"]) for item in evidence["bridges"].values()
                ),
                "ignored_human_observations": sum(
                    item["source_status"] != "trainable_source"
                    for bridge in evidence["bridges"].values()
                    for item in bridge["observations"]
                ),
            },
        }
        atomic_write_json(manifest_path, manifest)
        self.validate()
        return manifest_path

    def validate(self) -> Path:
        output = self.configuration.paths.output_root
        baseline = self.configuration.paths.baseline_dataset_root
        manifest_path = output / "manifests" / "dataset_manifest.json"
        if not manifest_path.is_file():
            raise HumanVisibilityDatasetError("dataset is incomplete")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != MANIFEST_SCHEMA or manifest.get("run_identity") != self.configuration.identity:
            raise HumanVisibilityDatasetError("dataset identity does not match current inputs")
        checks: list[dict[str, Any]] = []
        for split in ("train", "valid", "test"):
            source_images = {path.name: path for path in (baseline / "images" / split).glob("*") if path.is_file()}
            target_images = {path.name: path for path in (output / "images" / split).glob("*") if path.is_file()}
            if set(source_images) != set(target_images):
                raise HumanVisibilityDatasetError(f"A1/A2 image membership differs: {split}")
            if any(sha256_file(path) != sha256_file(target_images[name]) for name, path in source_images.items()):
                raise HumanVisibilityDatasetError(f"A1/A2 image contents differ: {split}")
            source_masks = {path.name: path for path in (baseline / "masks" / split).glob("*") if path.is_file()}
            target_masks = {path.name: path for path in (output / "masks" / split).glob("*") if path.is_file()}
            if set(source_masks) != set(target_masks):
                raise HumanVisibilityDatasetError(f"A1/A2 mask membership differs: {split}")
            for name, source_path in source_masks.items():
                source_mask = _read_mask(source_path)
                target_mask = _read_mask(target_masks[name])
                if split != "train" and not np.array_equal(source_mask, target_mask):
                    raise HumanVisibilityDatasetError(f"validation/test mask changed: {split}/{name}")
                if split == "train":
                    if not set(map(int, np.unique(target_mask))).issubset({0, 1, 255}):
                        raise HumanVisibilityDatasetError(f"invalid A2 mask values: {name}")
                    if np.any((target_mask == 1) & (source_mask != 1)) or np.any((target_mask == 255) & (source_mask != 1)):
                        raise HumanVisibilityDatasetError(f"A2 mask exceeds A1 foreground: {name}")
                    if not np.array_equal(target_mask != 0, source_mask == 1):
                        raise HumanVisibilityDatasetError(f"A2 does not partition A1 foreground: {name}")
            checks.append({"split": split, "items": len(source_images), "image_membership_identical": True})
        report = {
            "schema_version": "annotation_reprojection_human_visibility_validation_v1",
            "valid": True,
            "spatial_restrictions_applied": False,
            "checks": checks,
            "manifest_sha256": sha256_file(manifest_path),
        }
        path = output / "manifests" / "validation.json"
        atomic_write_json(path, report)
        return path

    def status(self) -> dict[str, Any]:
        manifest = self.configuration.paths.output_root / "manifests" / "dataset_manifest.json"
        return {
            "run_identity": self.configuration.identity,
            "evidence_complete": self.evidence_path.is_file(),
            "dataset_complete": manifest.is_file(),
            "output_root": str(self.configuration.paths.output_root),
            "spatial_restrictions": "off",
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="human-visibility-dataset")
    parser.add_argument("command", choices=("prepare", "build", "status", "validate"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        dataset = HumanVisibilityDataset(
            load_configuration(arguments.config, arguments.paths)
        )
        if arguments.command == "prepare":
            result: Any = {"evidence": str(dataset.prepare(workers=arguments.workers))}
        elif arguments.command == "build":
            result = {"manifest": str(dataset.build(resume=arguments.resume))}
        elif arguments.command == "validate":
            result = {"validation": str(dataset.validate())}
        else:
            result = dataset.status()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (HumanVisibilityDatasetError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
