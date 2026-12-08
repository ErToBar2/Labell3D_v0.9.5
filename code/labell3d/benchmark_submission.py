"""Package native BR-05 prediction masks and combine the two benchmark ZIPs."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo


MAX_UPLOAD_BYTES = 32 * 2**20


def encode_coco_rle(mask):
    """Encode signed differential COCO runs in column-major order."""
    import numpy as np

    flat = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.r_[0, boundaries, len(flat)]).tolist()
    if flat[0]:
        counts.insert(0, 0)
    encoded = []
    for index, count in enumerate(counts):
        value = count - (counts[index - 2] if index > 2 else 0)
        while True:
            code = value & 0x1f
            value >>= 5
            more = value != (-1 if code & 0x10 else 0)
            encoded.append(chr((code | (0x20 if more else 0)) + 48))
            if not more:
                break
    return {"size": list(mask.shape), "counts": "".join(encoded)}


def pack(frame_list, mask_directory, output, *, expected_hashes=None):
    """Package the supplied raw PNGs. Omitted frames are scored as background."""
    import numpy as np
    from PIL import Image

    roster = json.loads(frame_list.read_bytes())
    frames, manifest = roster["frames"], roster["submission_manifest"]
    if manifest.get("schema") != "ubid-er-3d.2d-submission.v1" or not frames:
        raise ValueError("Use the benchmark's downloadable 2D frame list.")
    names = {row["frame_id"].casefold(): row["frame_id"] for row in frames}
    if len(names) != len(frames) or any(Path(name).name != name or name in ("", ".", "..")
                                       for name in names.values()):
        raise ValueError("The frame list has invalid or duplicate frame IDs.")

    supplied = {}
    for path in mask_directory.iterdir():
        if path.suffix.casefold() != ".png" or not path.is_file():
            continue
        key = path.stem.casefold()
        if key in supplied:
            raise ValueError(f"Duplicate PNG masks for {path.stem}.")
        supplied[key] = path
    extras = supplied.keys() - names.keys()
    if extras:
        raise ValueError(f"The mask folder contains {len(extras)} PNGs outside the frame list.")
    if expected_hashes is not None and (expected_hashes.keys() != names.keys() or supplied.keys() != names.keys()):
        raise ValueError("Keep the complete original PNG masks from the saved projection run together.")

    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / "submission.zip"
        with ZipFile(candidate, "w") as archive:
            archive.writestr(ZipInfo("manifest.json"), json.dumps(manifest, separators=(",", ":")))
            info = ZipInfo("predictions.jsonl")
            info.compress_type = ZIP_DEFLATED
            with archive.open(info, "w") as predictions:
                for frame in frames:
                    name = frame["frame_id"]
                    key = name.casefold()
                    if key not in supplied:
                        continue
                    data = supplied[key].read_bytes()
                    if expected_hashes is not None and sha256(data).hexdigest() != expected_hashes[key]:
                        raise ValueError(f"{name}.png changed since projection. Restore it or start a new projection run.")
                    height, width = frame["size"]
                    with Image.open(BytesIO(data)) as png:
                        if png.format != "PNG" or png.size != (width, height):
                            raise ValueError(f"{name}.png must be a {width} × {height} PNG.")
                        values = np.asarray(png)
                    if values.ndim != 2:
                        raise ValueError(f"{name}.png must be a single-channel prediction mask.")
                    if values.dtype != np.bool_:
                        foreground = int(values.max())
                        if foreground not in (0, 1, 255) or np.any((values != 0) & (values != foreground)):
                            raise ValueError(f"{name}.png must be binary. The benchmark reference supplies ignore regions.")
                        values = values != 0
                    row = {"frame_id": name, "segmentation": encode_coco_rle(values)}
                    predictions.write((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))
        candidate.replace(output)
    return len(supplied)


def _check_archive(path, data_member, **expected_manifest):
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(("manifest.json", data_member)):
            raise ValueError(f"{path.name} must contain manifest.json and {data_member}.")
        if archive.getinfo("manifest.json").file_size > 4096:
            raise ValueError(f"{path.name} has an oversized manifest.")
        manifest = json.loads(archive.read("manifest.json"))
        if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in expected_manifest.items()):
            raise ValueError(f"{path.name} must be a BR-05 test submission ZIP.")


def bundle(image, surface, output):
    """Combine existing single-track ZIPs, preserving their bytes and digests."""
    image, surface, output = map(Path, (image, surface, output))
    if output.resolve() in (image.resolve(), surface.resolve()):
        raise ValueError("Choose a combined output path separate from both input ZIPs.")
    _check_archive(image, "predictions.jsonl", schema="ubid-er-3d.2d-submission.v1", track="2d-test")
    _check_archive(surface, "surface_cells.npz", bridge="BR-05")
    limit_message = "The combined ZIP exceeds 32 MiB. Upload the individual ZIPs using an upload code."
    if image.stat().st_size + surface.stat().st_size >= MAX_UPLOAD_BYTES:
        raise ValueError(limit_message)
    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / "combined.zip"
        with ZipFile(candidate, "w") as archive:
            for path, name in ((image, "br05-2d.zip"), (surface, "br05-3d.zip")):
                with path.open("rb") as source, archive.open(ZipInfo(name), "w") as destination:
                    copyfileobj(source, destination)
        if candidate.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError(limit_message)
        candidate.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="Downloaded frame list JSON")
    parser.add_argument("masks", type=Path, help="Folder containing <frame_id>.png masks for predicted frames")
    parser.add_argument("output", type=Path, help="Path for the submission ZIP")
    parser.add_argument("--3d-zip", metavar="ZIP", dest="surface", type=Path,
                        help="Include an existing BR-05 3D ZIP in the same submission")
    args = parser.parse_args()
    try:
        if args.surface:
            with TemporaryDirectory(dir=args.output.parent) as temp:
                image = Path(temp) / "br05-2d.zip"
                count = pack(args.frames, args.masks, image)
                bundle(image, args.surface, args.output)
        else:
            count = pack(args.frames, args.masks, args.output)
    except (OSError, KeyError, TypeError, ValueError, BadZipFile) as error:
        parser.exit(1, f"Could not package predictions: {error}\n")
    print(f"Packaged {count:,} masks in {args.output}. Omitted 2D frames are scored as no detections.")


if __name__ == "__main__":
    main()
