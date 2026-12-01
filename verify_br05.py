"""Compare a regenerated BR-05 projection to its published scientific contents."""
import argparse
import csv
import json
import sys
from pathlib import Path

from reproduce_br05 import METRICS, STATIC_FILES, read
from labell3d.runtime import bootstrap

bootstrap()
from publication_codec import FILENAME, unpack


def difference(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path} keys differ: {sorted(a.keys() ^ b.keys())[:8]}"
        for key in a:
            result = difference(a[key], b[key], f"{path}/{key}")
            if result:
                return result
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path} lengths differ ({len(a)} and {len(b)})"
        for i, (left, right) in enumerate(zip(a, b)):
            result = difference(left, right, f"{path}/{i}")
            if result:
                return result
    elif a != b:
        return f"{path}: {str(a)[:100]} != {str(b)[:100]}"
    return None


def projection(path):
    return path if (path / FILENAME).is_file() else path / "5_projection"


def compare(reference, candidate):
    reference, candidate = map(projection, (reference, candidate))
    left, right = (read(base / FILENAME) for base in (reference, candidate))
    errors = []
    metadata = set()

    def check(a, b, label):
        if a != b:
            errors.append(difference(a, b, label) or label)

    def run_metadata(a, b, fields, label):
        for name in fields:
            if a.pop(name, None) != b.pop(name, None):
                metadata.add(f"{label}/{name}")

    run_metadata(left, right, ("id", "createdAt"), "project")
    run_metadata(left["run"], right["run"], ("id",), "run")
    run_metadata(left["workspace"]["localView"], right["workspace"]["localView"], ("run",), "workspace/localView")
    run_metadata(left["provenance"], right["provenance"], ("sourceJob", "resultSHA256"), "project/provenance")
    geometry = [doc.pop("geometry") for doc in (left, right)]
    check(unpack(geometry[0]), unpack(geometry[1]), "3D groups, sources and linked views")
    a, b = left.pop("frames"), right.pop("frames")
    check(sorted(a), sorted(b), "frame IDs")
    differing_frames = 0
    for cid in sorted(a.keys() & b.keys()):
        # unpack verifies the stored checksum and inflated byte count independently.
        x, y = unpack(a[cid]), unpack(b[cid])
        if x != y:
            if differing_frames < 5:
                check(x, y, f"frame/{cid}")
            differing_frames += 1
    check(left, right, "saved project")
    saved_labels_match = not errors
    image_gradient_roundoff = {}
    byte_identical = []
    for name in ("grouping.json", "source_surface_coverage.json", *("metrics/" + n for n in METRICS)):
        one, two = reference / name, candidate / name
        if one.read_bytes() == two.read_bytes():
            byte_identical.append(name)
            continue
        if name.endswith(".json"):
            check(read(one), read(two), name)
            continue
        with one.open(encoding="utf-8-sig", newline="") as f, two.open(encoding="utf-8-sig", newline="") as g:
            rows, other = csv.DictReader(f), csv.DictReader(g)
            check(rows.fieldnames, other.fieldnames, name + " columns")
            a_rows, b_rows = list(rows), list(other)
        if name == "metrics/cameras.csv":
            for ar, br in zip(a_rows, b_rows):
                run_metadata(ar, br, ("capture_checkpoint_sha256", "quality_checkpoint_sha256"), name)
        if name.endswith("_distributions.csv") and len(a_rows) == len(b_rows):
            changed_rows = changed_values = 0
            maximum = 0.0
            for ar, br in zip(a_rows, b_rows):
                if ar.get("metric") != "physical_image.gradient_magnitude_mean" or ar.get("metric") != br.get("metric"):
                    continue
                changed = 0
                for key in ("min", "p25", "median", "p75", "max", "mean", "std_population"):
                    if ar[key] != br[key] and ar[key] and br[key]:
                        maximum = max(maximum, abs(float(ar[key]) - float(br[key])))
                        changed += 1
                        # Count this mismatch separately. It still fails strict equality.
                        ar[key] = br[key]
                if changed:
                    changed_rows += 1
                    changed_values += changed
            if changed_values:
                image_gradient_roundoff[name] = dict(rows=changed_rows, values=changed_values,
                                                     max_absolute_difference=maximum)
        check(a_rows, b_rows, name)
    for name in STATIC_FILES:
        if (reference / name).read_bytes() == (candidate / name).read_bytes():
            byte_identical.append(name)
        else:
            errors.append(f"{name}: launcher or bridge instructions differ")
    pr, pc = (read(base / "provenance.json") for base in (reference, candidate))
    run_metadata(pr, pc, ("source_job", "result_sha256", "source_input_manifest_sha256", "calibration_sha256",
                          "application_sha256", "application_edition", "worker_snapshot_sha256"), "provenance")
    check(pr, pc, "input mesh, annotation hashes and processing contract")
    return dict(match=not errors and not image_gradient_roundoff, saved_labels_match=saved_labels_match,
                image_gradient_statistic_differences=image_gradient_roundoff, other_differences=errors, counts=right["counts"], quality=right["quality"]["summary"],
                frames_compared=len(a.keys() & b.keys()), differing_frames=differing_frames,
                identical_files=byte_identical, run_metadata_differences=sorted(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    report = compare(args.reference, args.candidate)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["match"] else 1)
