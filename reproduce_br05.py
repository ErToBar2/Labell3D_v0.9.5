"""Rebuild BR-05 from the four published input folders, without opening its saved projection."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from labell3d import api

METRICS = ("cameras.csv", "source_instances.csv", "groups.json", "metric-catalog.json",
           "instance_distributions.csv", "group_distributions.csv")
STATIC_FILES = ("Open BR-05_Labell3D.bat", "Open BR-05_Labell3D.ps1", "README.txt")
OPTIONS = dict(source="originals", classId=1, originalClass=0, targets="all", quality=True,
               datasetVariant="ABC", projectionOnly=True, completeMetrics=True, spatial="audit",
               resources="auto", groupingMode="human", boundaryUncertaintyPx=2.0,
               rejectedPixels="ignore_255", thresholds={}, bridgeId="BR-05")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def source_inputs(bridge, label_dir):
    csv_file = bridge / "2_cameras/cameras.csv"
    (mesh,) = sorted((bridge / "3_model").glob("*.obj"))
    workspace = api.empty_workspace(class_name="Exposed rebar")
    workspace["name"] = "BR-05"
    cameras = {}
    with csv_file.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = PureWindowsPath(row["#name"]).name
            camera = dict(id=name, path=row["labell3d_image_binding"],
                          width=int(row["width"]), height=int(row["height"]),
                          center=[float(row[k]) for k in ("x", "y", "z")],
                          r=[float(row[f"R{i}{j}"]) for i in range(3) for j in range(3)])
            for key in ("fx", "fy", "cx", "cy", "skew", "k1", "k2", "k3", "k4", "t1", "t2"):
                camera[key] = float(row.get(key) or 0)
            cameras[Path(name).stem.casefold()] = camera
            workspace["cameras"].append(camera)
    label_dir.mkdir()
    for original in sorted((bridge / "4_annotations").glob("*.txt")):
        camera = cameras.get(original.stem.casefold())
        if camera is None:
            continue
        target = label_dir / original.name
        shutil.copyfile(original, target)
        for line_number, line in enumerate(original.read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.split()
            if not fields or int(fields[0]) != 0:
                continue
            coords = list(map(float, fields[1:]))
            points = [[coords[i] * camera["width"], coords[i+1] * camera["height"]]
                      for i in range(0, len(coords), 2)]
            workspace["labels"].append(dict(id=f"original-{original.stem}-{line_number}", classId=1,
                source=dict(kind="2d", cameraId=camera["id"], points=points, provenance="manual",
                            reviewed=False, originalFile=str(target), originalLine=line_number),
                world=[], projections=[], status="source", reviewed=False))
    if (len(workspace["cameras"]), len(workspace["labels"])) != (2329, 46):
        raise ValueError("Expected the published BR-05 inputs (2,329 cameras and 46 original annotations).")
    assets = dict(camera_csv=str(csv_file), image_root=str(bridge / "1_images"),
                  mesh_obj=str(mesh), labels_root=str(label_dir))
    return assets, workspace


def portable(value, photo_names):
    if isinstance(value, dict):
        return {key: portable(item, photo_names) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item, photo_names) for item in value]
    if isinstance(value, str) and (re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith("/")):
        name = PureWindowsPath(value).name
        return "1_images/" + name if name in photo_names else name
    return value


def application_digest():
    folder = Path(__file__).resolve().parent
    manifest = folder / "SOURCE-MANIFEST.json"
    for name, digest in read(manifest).items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Standalone source differs from its release manifest: {name}")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def publish(project, job, bridge):
    from project import sha
    from publication_export import build
    result = build(project, job.name, source_job=job, asset_layout="numbered-bridge.v1",
                   numbered_asset_root=bridge)
    projection = Path(result["path"]).parent
    templates = Path(__file__).resolve().parent / "templates/br05"
    for name in STATIC_FILES:
        shutil.copyfile(templates / name, projection / name)
    metrics = projection / "metrics"
    metrics.mkdir(exist_ok=True)
    names = {p.name for p in (bridge / "1_images").iterdir()}
    for name in METRICS:
        source = job / "metrics/complete" / name
        if source.suffix == ".json":
            save(metrics / name, portable(read(source), names))
            continue
        with source.open(encoding="utf-8-sig", newline="") as inp, (metrics / name).open(
                "w", encoding="utf-8", newline="") as out:
            rows = csv.DictReader(inp)
            writer = csv.DictWriter(out, fieldnames=rows.fieldnames)
            writer.writeheader()
            writer.writerows(portable(row, names) for row in rows)
    surface = job / "processing/runs/surface"
    coverage = read(surface / "source_surface_coverage.json")
    for row in coverage["sources"]:
        row.pop("patches", None)
    save(projection / "source_surface_coverage.json", coverage)
    save(projection / "grouping.json", portable(read(surface / "labell3d_clean_surface_overlap_groups.json"), names))
    assets = project.data["assets"]
    save(projection / "provenance.json", dict(
        schema="ubid.publication-provenance.v2", software_version="0.9.5",
        geometry_contract="completed-group-render.v6", source_job=job.name, result_sha256=sha(job / "result.json"),
        source_input_manifest_sha256=sha(surface / "input_manifest.json"),
        canonical_mesh_sha256=sha(assets["mesh_obj"]), calibration_sha256=sha(assets["camera_csv"]),
        original_labels_sha256={p.name: sha(p) for p in sorted(Path(assets["labels_root"]).glob("*.txt"))},
        cameras=result["counts"]["cameras"], sources=result["counts"]["annotations"],
        full_reprojection=True, application_sha256=application_digest(),
        worker_snapshot_sha256=PureWindowsPath(read(job / "latest-code.json")["snapshot"]).name,
        application_edition="Labell3D 0.9.5 (WACV 2027)"))
    save(project.root / "br05-test-export.json", dict(
        jobs={"BR-05": dict(job=str(job), image_root=assets["image_root"])},
        output="BR05-C", enabled_variants=["C"], train_fraction=.8, context_m=2.0,
        bridge_roles={"BR-05": "test"}, border_reference_dataset="C", suppress_validation=[],
        shared_validation_dataset="C", name_seed=20261024, html_viewer=False,
        include_ignore_only_test=True, full_test_grid=True, ignore_manual_review_status=True,
        class_name="Exposed rebar", review_status="all", test_tile_content="annotated",
        published_splits=["test"]))
    return projection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bridge", type=Path, help="BR-05 with folders 1_images through 4_annotations")
    parser.add_argument("output", type=Path, help="new working directory outside the input bridge")
    args = parser.parse_args()
    bridge, output = args.bridge.resolve(), args.output.resolve()
    if output.is_relative_to(bridge):
        parser.error("Choose an output outside the reference bridge.")
    output.mkdir(parents=True, exist_ok=False)
    assets, workspace = source_inputs(bridge, output / "source-labels")
    project = api.create_project(output / "work", assets, "BR-05")
    job = api.process(project, OPTIONS, workspace)
    print(f"Processing {job.folder}", flush=True)
    job.wait()
    print(f"Saved {publish(project, job.folder, bridge)}")


if __name__ == "__main__":
    main()
