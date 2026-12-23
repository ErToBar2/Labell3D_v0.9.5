"""Exercise the stand-alone submission zipper and its shared 3D input adapters."""

from contextlib import chdir, redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image

from labell3d import benchmark_submission as zipper


class SubmissionZipperTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.masks = self.root / "Prediction/masks"
        self.masks.mkdir(parents=True)
        self.manifest = {"schema": "ubid-er-3d.2d-submission.v1", "track": "2d-test"}
        self.frames = [{"frame_id": name, "size": [11, 17]} for name in ("Photo1", "Photo2", "Photo3")]
        self.roster = json.dumps({"frames": self.frames, "submission_manifest": self.manifest}).encode()
        roster = patch.object(zipper, "embedded_frames", return_value=self.roster)
        roster.start()
        self.addCleanup(roster.stop)
        self.output = self.root / "packed.zip"
        self.mask = np.zeros((11, 17), dtype=np.uint8)
        self.mask[0, 0] = self.mask[-1, -1] = self.mask[3:9, 6:8] = 255
        self.image = self.masks / "Photo1.png"
        Image.fromarray(self.mask).save(self.image)

    def test_workspace_nested_zip_and_old_syntax_match_frozen_bytes(self):
        other = self.root / "frames.json"
        other.write_bytes(self.roster)
        raw = self.root / "raw.zip"
        with ZipFile(raw, "w") as archive:
            archive.write(self.image, "workspace/Prediction/masks/photo1.JPG.png")
        canonical = self.root / "canonical.zip"
        self.assertEqual(zipper.pack(other, self.root, canonical), 1)
        self.assertEqual(zipper.pack(None, raw, self.output), 1)
        self.assertEqual(canonical.read_bytes(), self.output.read_bytes())
        # Keep the original ZIP layout, whitespace, timestamps and delta encoding.
        expected = BytesIO()
        with ZipFile(expected, "w") as archive:
            archive.writestr(ZipInfo("manifest.json"), json.dumps(self.manifest, separators=(",", ":")))
            item = ZipInfo("predictions.jsonl")
            item.compress_type = ZIP_DEFLATED
            row = {"frame_id": "Photo1", "segmentation": zipper.encode_coco_rle(self.mask > 0)}
            archive.writestr(item, json.dumps(row, separators=(",", ":")) + "\n")
        self.assertEqual(canonical.read_bytes(), expected.getvalue())

    def test_lossless_variants_are_identical(self):
        zipper.pack(None, self.masks, self.output)
        expected = self.output.read_bytes()
        for mode in ("1", "L", "RGB", "RGBA", "LA", "I;16"):
            with self.subTest(mode=mode):
                data = self.mask.astype(np.uint16) * 257 if mode == "I;16" else self.mask
                Image.fromarray(data).convert(mode).save(self.image)
                zipper.pack(None, self.masks, self.output)
                self.assertEqual(self.output.read_bytes(), expected)
        self.image.rename(self.masks / "Photo1_prediction.PNG")
        zipper.pack(None, self.masks, self.output)
        self.assertEqual(self.output.read_bytes(), expected)

    def test_ambiguous_values_and_wrong_dimensions_never_replace_previous_output(self):
        self.output.write_bytes(b"keep this")
        for image in (Image.new("L", (17, 11), 42), Image.new("L", (16, 11)),
                      Image.new("RGB", (17, 11), "red"), Image.new("RGBA", (17, 11), (0, 0, 0, 128))):
            with self.subTest(mode=image.mode):
                image.save(self.image)
                with self.assertRaisesRegex(ValueError, "Photo1"):
                    zipper.pack(None, self.masks, self.output)
                self.assertEqual(self.output.read_bytes(), b"keep this")
        (self.masks / "Photo1_mask.png").write_bytes(self.image.read_bytes())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            zipper.pack(None, self.masks, self.output)

    def test_prepared_zip_verification_validates_runs_and_preserves_original(self):
        zipper.pack(None, self.masks, self.output)
        original = self.output.read_bytes()
        copied = self.root / "copy.zip"
        self.assertEqual(zipper.pack(None, self.output, copied), 1)
        self.assertEqual(zipper.pack(None, self.output, self.output), 1)
        self.assertEqual(copied.read_bytes(), original)
        self.assertEqual(self.output.read_bytes(), original)
        row = dict(frame_id="Photo1", segmentation=zipper.encode_coco_rle(self.mask > 0))
        for rows in ([dict(row, frame_id="unknown")], [row, row],
                     [dict(row, segmentation=dict(size=[11, 17], counts="0"))],
                     [dict(row, segmentation=dict(size=[11.0, 17], counts="0"))]):
            with ZipFile(copied, "w") as archive:
                archive.writestr("manifest.json", json.dumps(self.manifest))
                archive.writestr("predictions.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaises(ValueError):
                zipper.pack(None, copied, self.output)
            self.assertEqual(self.output.read_bytes(), original)

    def test_prepared_zip_sheds_custom_fields_comments_and_paths(self):
        zipper.pack(None, self.masks, self.output)
        canonical = self.output.read_bytes()
        source = self.root / "custom.zip"
        path = "private-workspace/masks/Photo1.png"
        segmentation = dict(zipper.encode_coco_rle(self.mask > 0), debug=path)
        with ZipFile(source, "w") as archive:
            archive.comment = path.encode()
            entry = ZipInfo("predictions.jsonl")
            entry.comment = path.encode()
            archive.writestr("manifest.json", json.dumps(self.manifest))
            archive.writestr(entry, json.dumps(dict(frame_id="Photo1", segmentation=segmentation, path=path)))
        previous = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "different output ZIP"):
            zipper.pack(None, source, source)
        warning = StringIO()
        with redirect_stdout(warning):
            zipper.pack(None, source, self.output)
        self.assertIn("Warning", warning.getvalue())
        self.assertEqual(self.output.read_bytes(), canonical)
        self.assertEqual(previous, source.read_bytes())

        surface = self.root / "surface.zip"
        with ZipFile(surface, "w") as archive:
            archive.writestr("manifest.json", '{"bridge":"BR-05"}')
            archive.writestr("surface_cells.npz", b"fixture")
        combined = self.root / "combined.zip"
        with redirect_stdout(warning):
            zipper.bundle(source, surface, combined)
        with ZipFile(combined) as archive:
            self.assertEqual(archive.read("br05-2d.zip"), canonical)
            self.assertEqual(archive.read("br05-3d.zip"), surface.read_bytes())

    def test_custom_manifest_and_extra_archive_members_rejected(self):
        for extra in (False, True):
            with self.subTest(extra=extra):
                source = self.root / "custom.zip"
                manifest = self.manifest if extra else dict(self.manifest, local_path="private")
                with ZipFile(source, "w") as archive:
                    archive.writestr("manifest.json", json.dumps(manifest))
                    archive.writestr("predictions.jsonl", b"")
                    if extra:
                        archive.writestr("private/notes.txt", "test")
                with self.assertRaises(ValueError):
                    zipper.pack(None, source, self.output)
                self.assertFalse(self.output.exists())
        roster = self.root / "frames.json"
        roster.write_text(json.dumps(dict(frames=self.frames, submission_manifest=dict(self.manifest, path="local"))))
        with self.assertRaises(ValueError):
            zipper.pack(roster, self.masks, self.output)
        self.assertFalse(self.output.exists())

    def test_full_roster_and_saved_mask_hash_checks(self):
        for frame in self.frames[1:]:
            Image.new("1", (17, 11)).save(self.masks / (frame["frame_id"] + ".png"))
        hashes = {path.stem.casefold(): sha256(path.read_bytes()).hexdigest() for path in self.masks.iterdir()}
        self.assertEqual(zipper.pack(None, self.masks, self.output, expected_hashes=hashes), 3)
        hashes["photo2"] = "stale"
        with self.assertRaisesRegex(ValueError, "changed since projection"):
            zipper.pack(None, self.masks, self.output, expected_hashes=hashes)

    def test_direct_command_default_prompt_retry_and_missing_dependency(self):
        out = self.root / f"Submission_{self.root.name}br05-2d.zip"
        stream = StringIO()
        with chdir(self.root), patch("sys.argv", ["2DSubmissionZipper.py"]), redirect_stdout(stream):
            with patch("sys.stdin.isatty", return_value=False):
                zipper.main()
            self.assertTrue(out.is_file())
            self.assertIn("2 missing views", stream.getvalue())
            with patch("sys.stdin.isatty", return_value=True), redirect_stderr(stream), \
                    patch("builtins.input", side_effect=["not found", f'"{self.masks}"']):
                zipper.main()
            self.assertIn("Cannot find", stream.getvalue())
            with patch("sys.stdin.isatty", return_value=False), redirect_stderr(stream), \
                    patch.object(zipper, "normalized_mask", side_effect=ImportError), self.assertRaises(SystemExit):
                zipper.main()
            self.assertIn("pip install numpy Pillow", stream.getvalue())
