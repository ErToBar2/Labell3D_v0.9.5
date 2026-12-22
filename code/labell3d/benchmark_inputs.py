"""Adapt user inputs to the frozen projector's native, complete PNG inventory."""

from array import array
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .benchmark_submission import embedded_frames, mask_folder, png_files


def _decode(segmentation, frame):
    """Decode bounded COCO runs in column-major order, including a leading zero."""
    h, w = frame["size"]
    name = frame["frame_id"]
    if (not isinstance(segmentation, dict) or segmentation.get("size") != [h, w]
            or not isinstance(segmentation.get("counts"), str)):
        raise ValueError(f"Invalid 2D segmentation or dimensions for {name}.")
    runs = array("I")
    remaining, shift, value = h*w, 0, 0
    for character in segmentation["counts"]:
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


def _from_submission(archive, target, frames, manifest):
    if (sorted(archive.namelist()) != ["manifest.json", "predictions.jsonl"]
            or archive.getinfo("manifest.json").file_size > 4096
            or archive.getinfo("predictions.jsonl").file_size > 128 * 2**20
            or json.loads(archive.read("manifest.json")) != manifest):
        raise ValueError("Use the BR-05 2D test submission ZIP or a ZIP of PNG masks.")
    seen = set()
    with archive.open("predictions.jsonl") as stream:
        while line := stream.readline(8 * 2**20 + 1):
            if len(line) > 8 * 2**20:
                raise ValueError("A prediction exceeds the 2D record limit.")
            row = json.loads(line)
            name = row.get("frame_id") if isinstance(row, dict) else None
            if not isinstance(name, str) or name not in frames or name in seen:
                raise ValueError("Unknown or duplicate frame in the 2D submission.")
            seen.add(name)
            with _decode(row.get("segmentation"), frames[name]) as image:
                image.save(target / (name + ".png"), compress_level=1)
            if len(seen) % 100 == 0:
                print(f"  Read {len(seen):,} masks from the 2D ZIP...", flush=True)
    return {name.casefold() for name in seen}


def prepare_masks(source, output):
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
                    supplied = _from_submission(archive, target, frames, roster["submission_manifest"])
        if supplied is None:
            with png_files(source, names) as paths:
                if source.is_dir() and len(paths) == len(names):
                    return source, scores
                supplied = set(paths)
                for key, path in paths.items():
                    (target / (names[key] + ".png")).write_bytes(path.read_bytes())
        blanks = {}
        for key in names.keys() - supplied:
            name = names[key]
            h, w = frames[name]["size"]
            if (w, h) not in blanks:
                stream = BytesIO()
                Image.new("1", (w, h)).save(stream, format="PNG")
                blanks[w, h] = stream.getvalue()
            (target / (name + ".png")).write_bytes(blanks[w, h])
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
