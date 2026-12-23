"""Adapt user inputs to the frozen projector's native, complete PNG inventory."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .benchmark_submission import (
    decode_runs, embedded_frames, mask_folder, normalized_mask, png_files, submission_rows,
)


def _decode(segmentation, frame):
    """Decode bounded COCO runs in column-major order, including a leading zero."""
    h, w = frame["size"]
    runs = decode_runs(segmentation, frame)
    # Set bits directly for sparse frames, avoiding a full-size array per mask.
    lengths = np.asarray(runs, dtype=np.int64)
    positive = lengths[1::2]
    count = int(positive.sum())
    if count < h*w // 32:
        packed = np.zeros((h, (w+7)//8), dtype=np.uint8)
        bases = np.cumsum(lengths[::2])[:len(positive)]
        indices = np.arange(count) + np.repeat(bases, positive)
        x, y = np.divmod(indices, h)
        np.bitwise_or.at(packed, (y, x//8), (128 >> (x % 8)).astype(np.uint8))
    else:
        bits = np.repeat((np.arange(len(runs)) % 2).astype(np.uint8), lengths)
        packed = np.packbits(bits.reshape(w, h).T, axis=1)
    return Image.frombytes("1", (w, h), packed.tobytes())


def _from_submission(archive, target, frames, manifest, progress):
    seen = set()
    for frame, segmentation in submission_rows(archive, frames, manifest):
        name = frame["frame_id"]
        with _decode(segmentation, frame) as image:
            image.save(target / (name + ".png"), compress_level=1)
        seen.add(name.casefold())
        if progress:
            progress("Preparing 2D views", len(seen), len(frames))
    return seen


def _check_pngs(source, target, paths, frames, names, progress):
    """Check all supplied pixels before starting the projector, leaving originals intact."""
    if not paths:
        raise ValueError("No mask PNGs found.")
    direct = source.is_dir() and len(paths) == len(names)
    checked = set()
    changes = {}
    for i, (key, path) in enumerate(paths.items(), 1):
        name = names[key]
        frame = frames[name]
        data = path.read_bytes()
        # Many registered negative views share one identical blank PNG.
        signature = tuple(frame["size"]), sha256(data).digest()
        reason = None
        if signature not in checked:
            image, reason = normalized_mask(data, frame)
            with image:
                if reason:
                    image.save(target / (name + ".png"), compress_level=1)
                    changes[reason] = changes.get(reason, 0) + 1
                else:
                    checked.add(signature)
        if path.name.casefold() != name.casefold() + ".png" or reason:
            direct = False
        if not direct and not reason:
            (target / (name + ".png")).write_bytes(data)
        if progress:
            progress("Checking PNG masks", i, len(paths))
    if direct:
        return True
    # If a late mask needs conversion, retain the earlier canonical PNGs too.
    if source.is_dir() and len(paths) == len(names):
        for key, path in paths.items():
            dest = target / (names[key] + ".png")
            if not dest.is_file():
                dest.write_bytes(path.read_bytes())
    for reason, count in changes.items():
        print(f"  Normalized {count:,} masks. {reason}", flush=True)
    return False


def prepare_masks(source, output, *, progress=None, require_original=False):
    """Leave inputs untouched. Keep any generated masks with the project for resume."""
    source = mask_folder(Path(source))
    roster = json.loads(embedded_frames())
    frames = {row["frame_id"]: row for row in roster["frames"]}
    names = {name.casefold(): name for name in frames}
    scores = source.parent / "polygons_json" if source.is_dir() else None
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="BR-05-inputs-", dir=output) as temp:
        root = Path(temp)
        target = root / "masks"
        target.mkdir()
        supplied = None
        if source.is_file():
            with ZipFile(source) as archive:
                if "predictions.jsonl" in archive.namelist():
                    supplied = _from_submission(archive, target, frames, roster["submission_manifest"], progress)
        from_submission = supplied is not None
        if supplied is None:
            with png_files(source, names) as paths:
                if _check_pngs(source, target, paths, frames, names, progress):
                    return source, scores
                supplied = set(paths)
        if require_original:
            raise ValueError(f"Restore the complete original mask folder at {source} before resuming.")
        blanks = {}
        for i, key in enumerate(names.keys() - supplied, 1):
            name = names[key]
            h, w = frames[name]["size"]
            if (w, h) not in blanks:
                stream = BytesIO()
                Image.new("1", (w, h)).save(stream, format="PNG")
                blanks[w, h] = stream.getvalue()
            (target / (name + ".png")).write_bytes(blanks[w, h])
            if progress:
                if from_submission:
                    progress("Preparing 2D views", i + len(supplied), len(names))
                else:
                    progress("Preparing empty views", i, len(names) - len(supplied))
        print(f"  {len(supplied):,} masks supplied. {len(names) - len(supplied):,} omitted views count as empty.",
              flush=True)
        # Keep the optional confidence metadata for supplied masks. The projector
        # validates it against each mask, including any explicit negative views.
        if scores and scores.is_dir():
            staged = root / "polygons_json"
            staged.mkdir()
            for item in scores.iterdir():
                if item.is_file() and item.suffix.casefold() == ".json":
                    (staged / item.name).write_bytes(item.read_bytes())
            for key in names.keys() - supplied:
                name = names[key]
                path = staged / (name + ".json")
                if not path.exists():
                    h, w = frames[name]["size"]
                    path.write_text(json.dumps(dict(camera_id=name, width=w, height=h, regions=[],
                                                    statistics=dict(clean_foreground_pixels=0))), encoding="utf-8")
        saved = root.with_name(root.name + "-ready")
        root.rename(saved)
        return saved / "masks", saved / "polygons_json"
