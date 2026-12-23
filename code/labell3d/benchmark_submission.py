"""Check BR-05 prediction masks or a 2D submission and make an upload-ready ZIP."""

import argparse
from array import array
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import filecmp
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
from pathlib import Path, PureWindowsPath
import re
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
import zlib
from zipfile import Path as ZipPath
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo


MAX_UPLOAD_BYTES = 32 * 2**20
MAX_RECORD_BYTES = 8 * 2**20
MAX_PREDICTIONS_BYTES = 128 * 2**20
RUNS_COMMENT = b"ubid-er-3d.surface-runs.v1"


def workspace_submission(workspace, track):
    """Use the same visible output path for both benchmark tracks."""
    root = Path(workspace).expanduser().resolve()
    return root / f"Submission_{root.name}br05-{track}.zip"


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


def mask_folder(source):
    """Recognize the conventional workspace layout without searching unrelated folders."""
    source = Path(source)
    if source.is_dir() and not any(p.suffix.casefold() == ".png" and p.is_file() for p in source.iterdir()):
        nested = [p for p in (source / "masks", source / "Prediction" / "masks") if p.is_dir()]
        if len(nested) == 1:
            return nested[0]
    return source


@contextmanager
def png_files(source, names):
    """Read only known PNGs. Never extract paths supplied by a ZIP."""
    supplied = {}
    source = mask_folder(source)
    with ExitStack() as stack:
        if source.is_dir():
            paths = [p for p in source.iterdir() if p.suffix.casefold() == ".png" and p.is_file()]
        else:
            archive = stack.enter_context(ZipFile(source))
            paths = []
            for entry in archive.infolist():
                if entry.is_dir() or not entry.filename.casefold().endswith(".png"):
                    continue
                path = PureWindowsPath(entry.filename)
                if "__MACOSX" in path.parts or path.name.startswith("._"):
                    continue
                if entry.file_size > 64 * 2**20 or entry.flag_bits & 1:
                    raise ValueError("Use unencrypted mask PNGs of at most 64 MiB each.")
                paths.append(ZipPath(archive, entry.filename))
        if not paths:
            raise ValueError(f"No PNG masks in {source}. Choose the mask folder, a PNG ZIP or a BR-05 2D ZIP.")
        renamed = []
        for path in paths:
            stem = PureWindowsPath(path.name).stem
            key = stem.casefold()
            if key not in names:
                # Match only known, unambiguous export suffixes. Never use partial IDs.
                canonical = re.sub(r"(?:\.jpe?g)?(?:[_-](?:mask|pred|prediction))?$", "", key)
                if canonical in names:
                    key = canonical
                    renamed.append((stem, names[key]))
            if key in supplied:
                raise ValueError(f"Duplicate masks for {names.get(key, stem)}. Keep one PNG per photograph.")
            supplied[key] = path
        extras = supplied.keys() - names.keys()
        if extras:
            raise ValueError(f"Found {len(extras)} unknown PNGs, including {min(extras)}.png. "
                             "Use the original BR-05 image names. Export names with --write-frames frames.json.")
        if renamed:
            print(f"Matched {len(renamed):,} exported names, e.g. {renamed[0][0]}.png to {renamed[0][1]}.png. "
                  "Source files are unchanged.", flush=True)
        yield supplied


def normalized_mask(data, frame):
    """Read one native mask. Retain the exact foreground and reject ambiguous labels."""
    import numpy as np
    from PIL import Image, ImageChops

    name = frame["frame_id"] + ".png"
    height, width = frame["size"]
    try:
        png = Image.open(BytesIO(data), formats=["PNG"])
        if png.size != (width, height):
            raise ValueError(f"{name} is {png.width} x {png.height}. Expected {width} x {height}. "
                             "Stitch tiles onto the original image grid before packaging.")
        if png.is_animated:
            raise ValueError(f"{name} is animated. Supply one binary image per frame.")
        # Pillow can silently truncate each 16-bit RGB component to 8 bits.
        if data[24] == 16 and data[25] != 0:
            raise ValueError(f"{name} uses 16-bit color channels. Export one binary channel explicitly.")
        png.load()
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"Could not read {name} as a PNG. Check the original file.") from error

    reason = None
    if png.mode == "1":
        return png, reason
    if png.mode in ("LA", "RGBA", "RGB"):
        if "A" in png.getbands() and png.getchannel("A").getextrema() != (255, 255):
            raise ValueError(f"{name} contains transparency. Export one binary channel explicitly.")
        first = png.getchannel(0)
        if png.mode.startswith("RGB") and any(ImageChops.difference(first, png.getchannel(channel)).getbbox()
                                              for channel in (1, 2)):
            raise ValueError(f"{name} contains different color channels. Export a binary mask without overlays.")
        reason = f"{png.mode} to one channel"
        png = first
    if png.mode in ("L", "P"):
        # Check only the nonzero bounding rectangle. Preserve indexed label values.
        box = png.getbbox()
        if not box:
            return png, reason
        colors = png.crop(box).getcolors(2)
        if colors and ({v for _, v in colors} - {0}) in ({1}, {255}):
            return png, reason
    elif png.mode in ("I", "I;16"):
        values = np.asarray(png)
        high = int(values.max())
        if high in (0, 1, 255, 65535) and not np.any((values != 0) & (values != high)):
            return Image.fromarray(values != 0), "16-bit binary to one bit"
    raise ValueError(f"{name} must be binary. Use 0 for background and either 1 or 255 for rebar. "
                     "Apply your model's threshold before packaging.")


def decode_runs(segmentation, frame):
    """Validate compressed COCO counts without allocating a full-resolution mask."""
    name = frame["frame_id"]
    size = segmentation.get("size") if isinstance(segmentation, dict) else None
    if size != frame["size"] or not all(type(v) is int for v in size):
        raise ValueError(f"Invalid 2D segmentation or dimensions for {name}.")
    encoded = segmentation.get("counts")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError(f"Missing compressed COCO counts for {name}.")
    runs = array("I")
    remaining, shift, value = size[0] * size[1], 0, 0
    for character in encoded:
        code = ord(character) - 48
        if not 0 <= code <= 63 or shift == 35:
            raise ValueError(f"Invalid COCO run for {name}.")
        value |= (code & 31) << shift
        shift += 5
        if code & 32:
            continue
        if code & 16:
            value -= 1 << shift
        if len(runs) > 2:
            value += runs[-2]
        if not 0 <= value <= remaining or (value == 0 and runs):
            raise ValueError(f"COCO runs exceed the frame or contain an empty run for {name}.")
        runs.append(value)
        remaining -= value
        shift = value = 0
    if shift or remaining:
        raise ValueError(f"Incomplete COCO runs for {name}.")
    return runs


def submission_rows(archive, frames, manifest):
    """Yield known, unique frames. Call decode_runs on each segmentation before use."""
    if (sorted(archive.namelist()) != ["manifest.json", "predictions.jsonl"]
            or archive.getinfo("manifest.json").file_size > 4096
            or archive.getinfo("predictions.jsonl").file_size > MAX_PREDICTIONS_BYTES
            or any(info.flag_bits & 1 or info.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                   for info in archive.infolist())
            or json.loads(archive.read("manifest.json")) != manifest):
        raise ValueError("Expected the BR-05 2D test ZIP with manifest.json and predictions.jsonl at its root.")
    seen = set()
    with archive.open("predictions.jsonl") as stream:
        while line := stream.readline(MAX_RECORD_BYTES + 1):
            if len(line) > MAX_RECORD_BYTES:
                raise ValueError("A prediction exceeds the 8 MiB record limit.")
            row = json.loads(line)
            name = row.get("frame_id") if isinstance(row, dict) else None
            if not isinstance(name, str) or name not in frames or name in seen:
                raise ValueError(f"Unknown or duplicate frame in 2D submission on line {len(seen) + 1}.")
            seen.add(name)
            yield frames[name], row.get("segmentation")


def _record(frame, segmentation):
    """Emit only benchmark fields, never optional fields from a third-party ZIP."""
    row = {"frame_id": frame["frame_id"],
           "segmentation": {"size": frame["size"], "counts": segmentation["counts"]}}
    line = (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
    if len(line) > MAX_RECORD_BYTES:
        raise ValueError(f"{frame['frame_id']} exceeds the 8 MiB prediction record limit.")
    return line


@contextmanager
def _submission_stream(output, manifest, *, original=None):
    """Always build clean ZIP entries, including when verifying an existing archive."""
    with TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / "submission.zip"
        with ZipFile(candidate, "w") as archive:
            archive.writestr(ZipInfo("manifest.json"), json.dumps(manifest, separators=(",", ":")))
            info = ZipInfo("predictions.jsonl")
            info.compress_type = ZIP_DEFLATED
            with archive.open(info, "w") as stream:
                yield stream
        if candidate.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError("The 2D ZIP exceeds the 32 MiB upload limit.")
        if original is not None:
            identical = filecmp.cmp(original, candidate, shallow=False)
            if output.resolve() == original.resolve():
                if identical:
                    return
                raise ValueError("This ZIP needs repackaging. Choose a different output ZIP to preserve the original.")
            if not identical:
                print("Warning: Rebuilt the 2D ZIP with only benchmark fields and standard ZIP metadata. "
                      "The original is unchanged.", flush=True)
        candidate.replace(output)


def _pack_png(frame, path, expected_hashes):
    """Reuse the frozen encoder. Store cropped pixels directly in COCO column order."""
    import numpy as np

    name = frame["frame_id"]
    data = path.read_bytes()
    if expected_hashes is not None and sha256(data).hexdigest() != expected_hashes[name.casefold()]:
        raise ValueError(f"{name}.png changed since projection. Restore it or start a new projection run.")
    image, reason = normalized_mask(data, frame)
    with image:
        box = image.getbbox()
        mask = np.zeros(frame["size"], dtype=np.uint8, order="F")
        if box:
            x0, y0, x1, y1 = box
            mask[y0:y1, x0:x1] = np.asarray(image.crop(box)) != 0
    # Each run needs at least one byte. Reject oversized noisy masks before building
    # a Python list of millions of run lengths in the shared projection encoder.
    if box and (x1 - x0) * (y1 - y0 + 1) >= MAX_RECORD_BYTES:
        flat = mask.ravel(order="F")
        if np.count_nonzero(flat[1:] != flat[:-1]) >= MAX_RECORD_BYTES:
            raise ValueError(f"{name} exceeds the 8 MiB prediction record limit.")
    return _record(frame, encode_coco_rle(mask)), reason


def _write_predictions(stream, frames, supplied, expected_hashes, progress):
    # Bound in-flight masks and keep archive records in roster order regardless of completion order.
    entries = (frame for frame in frames if frame["frame_id"].casefold() in supplied)
    converted = {}
    total = count = 0

    def process(frame):
        return _pack_png(frame, supplied[frame["frame_id"].casefold()], expected_hashes)

    with ThreadPoolExecutor(max_workers=3) as pool:
        while batch := list(islice(entries, 12)):
            for line, reason in pool.map(process, batch):
                total += len(line)
                if total > MAX_PREDICTIONS_BYTES:
                    raise ValueError("The uncompressed predictions exceed the 128 MiB benchmark limit.")
                if reason:
                    converted[reason] = converted.get(reason, 0) + 1
                stream.write(line)
                count += 1
                if progress:
                    progress(count, len(supplied))
    for reason, count in converted.items():
        print(f"Converted {count:,} masks ({reason}). Source files are unchanged.", flush=True)


def pack(frame_list, mask_directory, output, *, expected_hashes=None, progress=None):
    """Package raw masks or verify a 2D submission without changing prediction runs."""
    builtin = json.loads(embedded_frames())
    roster = builtin if frame_list is None else json.loads(Path(frame_list).read_bytes())
    frames, manifest = roster["frames"], roster["submission_manifest"]
    if (not isinstance(manifest, dict) or manifest.get("schema") != "ubid-er-3d.2d-submission.v1"
            or not frames or any(k not in builtin["submission_manifest"] or builtin["submission_manifest"][k] != v
                                 for k, v in manifest.items())):
        raise ValueError("Omit the frame list argument to use the built-in BR-05 list.")
    names = {row["frame_id"].casefold(): row["frame_id"] for row in frames}
    if len(names) != len(frames) or any(PureWindowsPath(name).name != name or name in ("", ".", "..")
                                       for name in names.values()):
        raise ValueError("The frame list has invalid or duplicate frame IDs.")

    source, output = Path(mask_directory), Path(output)
    if output.suffix.casefold() == ".png" or (frame_list is not None and output.resolve() == Path(frame_list).resolve()):
        raise ValueError("Choose a separate output ZIP to keep the input masks and frame list intact.")
    if not source.exists():
        raise ValueError(f"Cannot find {source}. Choose a mask folder, PNG ZIP or BR-05 2D ZIP.")
    if source.is_file():
        with ZipFile(source) as archive:
            if "predictions.jsonl" in archive.namelist():
                if expected_hashes is not None:
                    raise ValueError("The original masks are required to verify the saved projection.")
                if source.stat().st_size > MAX_UPLOAD_BYTES:
                    raise ValueError("The 2D ZIP exceeds the 32 MiB upload limit.")
                indexed = {frame["frame_id"]: frame for frame in frames}
                count = total = 0
                with _submission_stream(output, manifest, original=source) as stream:
                    for frame, segmentation in submission_rows(archive, indexed, manifest):
                        decode_runs(segmentation, frame)
                        line = _record(frame, segmentation)
                        total += len(line)
                        if total > MAX_PREDICTIONS_BYTES:
                            raise ValueError("The uncompressed predictions exceed the 128 MiB benchmark limit.")
                        stream.write(line)
                        count += 1
                        if progress:
                            progress(count, None)
                return count
    if output.resolve() == source.resolve():
        raise ValueError("Choose a different output path from the mask ZIP.")
    with png_files(source, names) as supplied:
        if expected_hashes is not None and (expected_hashes.keys() != names.keys() or supplied.keys() != names.keys()):
            raise ValueError("Keep the complete original PNG masks from the saved projection run together.")

        with _submission_stream(output, manifest) as stream:
            _write_predictions(stream, frames, supplied, expected_hashes, progress)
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


def bundle(image, surface, output, *, frame_list=None):
    """Combine single-track ZIPs with a verified, metadata-free 2D submission."""
    image, surface, output = map(Path, (image, surface, output))
    if output.resolve() in (image.resolve(), surface.resolve()):
        raise ValueError("Choose a combined output path separate from both input ZIPs.")
    _check_archive(surface, "surface_cells.npz", bridge="BR-05")
    limit_message = "The combined ZIP exceeds 32 MiB. Upload both single-track ZIPs together."
    if image.stat().st_size + surface.stat().st_size >= MAX_UPLOAD_BYTES:
        raise ValueError(limit_message)
    with TemporaryDirectory(dir=output.parent) as temp:
        clean_image = Path(temp) / "br05-2d.zip"
        pack(frame_list, image, clean_image)
        candidate = Path(temp) / "combined.zip"
        with ZipFile(candidate, "w") as archive:
            with ZipFile(surface) as surface_archive:
                if surface_archive.comment == RUNS_COMMENT:
                    archive.comment = RUNS_COMMENT
            for path, name in ((clean_image, "br05-2d.zip"), (surface, "br05-3d.zip")):
                with path.open("rb") as source, archive.open(ZipInfo(name), "w") as destination:
                    copyfileobj(source, destination)
        if candidate.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError(limit_message)
        candidate.replace(output)
    return output


def embedded_frames():
    """Return the original BR-05 roster and submission manifest as UTF-8 JSON."""
    return zlib.decompress(base64.b64decode(_BR05_FRAMES))


def _progress(count, total):
    if count == 1 or count % 50 == 0 or count == total:
        if total is None:
            print(f"  Verified {count:,} predictions...", flush=True)
        else:
            print(f"  Packaged {count:,} / {total:,} masks ({count / total:.0%})", flush=True)


def _prompt(default):
    hint = f" [{default}]" if default else " (Enter to cancel)"
    try:
        choice = input("Paste a mask folder, PNG ZIP or 2D submission ZIP" + hint + ": ").strip()
    except EOFError:
        choice = ""
    if not choice and not default:
        raise SystemExit("Cancelled. No submission was written.")
    return Path(choice.strip("'\"")).expanduser() if choice else default


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s [[frames.json] masks [output.zip]] [--3d-zip ZIP]\n"
              "       %(prog)s --write-frames JSON",
        epilog="Example: python %(prog)s Prediction/masks",
    )
    parser.add_argument("paths", nargs="*", type=Path, metavar="PATH",
                        help="Folder of PNGs, a ZIP of PNGs or an existing BR-05 2D ZIP. "
                             "An optional frame list JSON before the paths overrides the built-in BR-05 list. "
                             "By default the ZIP is written to the current folder.")
    parser.add_argument("--write-frames", type=Path, metavar="JSON",
                        help="Save the built-in list of frame IDs and image sizes to a new JSON file and exit")
    parser.add_argument("--3d-zip", metavar="ZIP", dest="surface", type=Path,
                        help="Include an existing BR-05 3D ZIP in the same submission")
    args = parser.parse_args()
    if args.write_frames:
        if args.paths or args.surface:
            parser.error("Use --write-frames JSON on its own.")
        try:
            with args.write_frames.open("xb") as file:
                file.write(embedded_frames())
        except OSError as error:
            parser.exit(1, f"Could not save frame list: {error}\n")
        print(f"Saved the BR-05 frame list to {args.write_frames}.")
        return

    if len(args.paths) > 3:
        parser.error("Provide a mask folder or ZIP, and optionally an output ZIP.")
    interactive = sys.stdin and sys.stdin.isatty()
    frames = args.paths[0] if len(args.paths) == 3 else None
    output = args.paths[-1] if len(args.paths) >= 2 else workspace_submission(Path.cwd(), "2d")
    if args.paths:
        source = args.paths[1 if frames else 0].expanduser()
    else:
        default = mask_folder(Path.cwd())
        if not any(path.suffix.casefold() == ".png" and path.is_file() for path in default.iterdir()):
            zipped = Path.cwd() / "masks.zip"
            default = zipped if zipped.is_file() else None
        source = _prompt(default) if interactive else default
        if source is None:
            parser.error("No PNG masks found. Pass a mask folder, PNG ZIP or 2D submission ZIP as the first argument.")
    while True:
        try:
            print(f"Checking {source}...", flush=True)
            if args.surface:
                if output.resolve() == source.resolve():
                    raise ValueError("Choose a combined output path separate from your source ZIP.")
                with TemporaryDirectory(dir=output.parent) as temp:
                    image = Path(temp) / "br05-2d.zip"
                    count = pack(frames, source, image, progress=_progress)
                    bundle(image, args.surface, output, frame_list=frames)
            else:
                count = pack(frames, source, output, progress=_progress)
            break
        except ImportError:
            invoke = "& " if sys.platform == "win32" else ""
            parser.exit(1, "PNG conversion requires NumPy and Pillow. Install them with:\n"
                        f'  {invoke}"{sys.executable}" -m pip install numpy Pillow\n')
        except (OSError, KeyError, TypeError, ValueError, BadZipFile, NotImplementedError, zlib.error) as error:
            if not interactive:
                parser.exit(1, f"Could not package predictions: {error}\n")
            print(f"Could not package predictions: {error}", file=sys.stderr)
            source = _prompt(None)

    roster = json.loads(embedded_frames() if frames is None else frames.read_bytes())
    omitted = len(roster["frames"]) - count
    if omitted:
        print(f"Warning: {omitted:,} missing views will score as empty in both tracks.")
    print(f"Checked {count:,} masks. Ready to upload:\n  {output.resolve()}")


# Regenerate from the public br05-frames.json (LF line endings) with:
# print(base64.encodebytes(zlib.compress(Path("br05-frames.json").read_text(encoding="utf-8").encode(), 9)).decode())
_BR05_FRAMES = b"""
eNqtnTvPrceVHnP/DMaSsLtXr74oNJzYoQMng8EBL0czhK0LSI0DC/Pf3bVOE4YTw0FhYIDjEQuE
uGt9Zz/17v3947tf/+2HP//8668///UvX/78/V9+/tPXX//+3R//8d2vP/7r1z9//90fv/u3H37+
6fdff/l9/PSH/tPv/89/+g//s333u+/+/sv3P/73+5+6/6e/83f+7ru//fLXv//1x7/+j//7b/3h
l0/+4f2H/vC37//29Zdvf/8vX//09Zevf/nx65df//X7nvP+XftrxPyxfc7+IWKd2b7Gauf7Pvv3
f/pE/Dh/+OT3508f/ueHz9e15v5xrtg/fdqPn7P+9N2//+67P/3y/Z+//vrdH//pH9/+8svPP13y
f/ov//lL//T5Wb23jJHry+fzaV/+2/0H+eGXn3/6l6/3P/Qf/+vvP3n/P379+X/d//Wf4uT8Xfb9
+ed//93/G7aBdRMWEuwAGwosPx9gacKmBGvAlgTrwLYJOxIsLqx9JNgA1kxYl2AJLCTYBGYZwNVo
acIsA7gazTKAq9G2CZMMaFyNLhnQuBq9mTDJgMbV6JIBjavRJQMaovc0YZIBjavRJQMaV6NvE2YZ
wNUIywCuRjQTZhnA1QjJgM7VCMmAjuiRJkwyoHM1QjKgczVimzDJgM7VGJIBnasxJAM6oo9uwiwD
uBrDMgDRR5owywCuxpAMCK7G2CZMMiC4GikZEFyNlAwIRM9uwiQDgquRkgHB1UjJgED0nCbMMoCr
kZIBAwNSMmBgwJQMGBgwJQMGL9opGTB40U7JgMGLdkoGDF5nUzJg8DqbkgGDHyhTMmDwA2VKBiQG
TMmAxIAlGZAYsCQDEgOWZEBiwJIMSAxYkgGJAUsyoOboJRlQC/KSDKgFeTkGzBp915FgGLA/EgwD
dpNgGLC7BMOAHRIMA/aQYBiwU4JhwJ4SDAP2kmAYsCUDasDckgG1OR7JgNocj2RAbY5HMqAmryMZ
UCvVGSZMMqAmryMZUJPXkQyolepsEyYZwOTVPpIBrFRNasIPJhnA5NWkJjyZvJrUhCcrVZOa8INZ
BixglgEb2DZhlgH3ajSpCU9WqiY14QeTDGDyalITnkxeTWrCk5WqSU34wSQDmLya1IQnk1eTmvCD
SQYwebVuGcDV6M2EWQZwNbplAFdDasKTZa9JTfjBJAOYCZvUhCczYZOa8INJBrA5NqkJTzbHJjXh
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
"""


if __name__ == "__main__":
    main()
