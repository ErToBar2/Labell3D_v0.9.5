import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from shapely.geometry import Polygon

from labell3d import benchmark3d as bench, benchmark_runs as runs
from labell3d.benchmark_submission import RUNS_COMMENT


class CompactSurfaces(unittest.TestCase):
    def setUp(self):
        self.grid = np.array([4, 3], dtype="<u4")
        self.areas = np.array([4., 1.])
        self.cells = np.array([
            (f, u, v, t, n) for f, n in enumerate((4, 3)) for u in range(n)
            for v in range(n-u) for t in (0, 1) if u + v + t < n
        ], dtype=bench.CELL_DTYPE)
        self.offsets = np.array([0, len(self.cells)], dtype="<u8")

    def test_inverse_for_all_cells_and_orientations(self):
        restored = runs.expand(np.arange(16), 4, bench.CELL_DTYPE)
        np.testing.assert_array_equal(restored, self.cells[:16])

    def test_legacy_and_compact_scores_for_overlapping_groups(self):
        cells = np.concatenate((self.cells[:20], self.cells[2:12], self.cells[15:]))
        offsets = np.array([0, 20, 30, len(cells)], "<u8")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "cells.npz"
            np.savez_compressed(raw, cells=cells, proposal_offsets=offsets)
            legacy = bench.write_submission(raw, root / "legacy.zip")
            with patch.object(bench, "MAX_CELL_ROWS", 2):
                compact = bench.write_submission(raw, root / "compact.zip")
                again = bench.write_submission(raw, root / "again.zip")
            self.assertEqual(compact.read_bytes(), again.read_bytes())
            with ZipFile(compact) as archive:
                self.assertEqual(archive.comment, RUNS_COMMENT)
            ref = [{0: Polygon([(0, 0), (0.63, 0), (0, 0.81)])},
                   {1: Polygon([(0, 0), (1, 0), (0, 1)])}]
            events = []
            with patch.object(bench, "_reference", return_value=(self.grid, self.areas, ref)), \
                    patch.object(bench, "REFERENCE_IDS", ("a", "b")):
                original = bench.score_submission(legacy, root)
                result = bench.score_submission(compact, root, progress=lambda a,b: events.append((a,b)))
            self.assertEqual(events[0], (0, 4))
            self.assertEqual(events[-1], (4, 4))
            self.assertAlmostEqual(result["prediction_area_m2"], sum(self.areas))
            for key in ("prediction_area_m2", "iou", "dice", "precision", "recall"):
                self.assertAlmostEqual(original[key], result[key], places=12)
            for threshold in original["instance_detection"]:
                before = original["instance_detection"][threshold]
                after = result["instance_detection"][threshold]
                self.assertEqual(before["found"], after["found"])
                for x, y in zip(before["matches"], after["matches"]):
                    self.assertEqual(x["prediction_group"], y["prediction_group"])
                    self.assertAlmostEqual(x["iou"], y["iou"], places=12)

    def test_chunk_boundaries_and_empty_surface(self):
        for cells, offsets in ((self.cells, self.offsets), (self.cells[:0], self.offsets[:1])):
            payload = runs.encode(io.BytesIO(cells.tobytes()), len(cells), cells.dtype, offsets, chunk=3)
            decoded, boundaries = bench._read_cells(io.BytesIO(payload))
            self.assertEqual(decoded.length.sum(), len(cells))
            self.assertEqual(len(offsets), len(boundaries))
            union, _, _ = runs.prepare(decoded, boundaries, self.grid, self.areas, cells.dtype, bench.cell_uv)
            self.assertAlmostEqual(union, 5 if len(cells) else 0)

    def test_invalid_runs_and_offsets_are_rejected(self):
        for length, gap, count in ((0, 0, 1), (17, 0, 1), (2, 2**32-1, 1), (1, 1, 2)):
            archive = io.BytesIO()
            np.savez_compressed(archive, face_id=np.zeros(1, "<u4"), resolution=np.array([4], "<u2"),
                                gap_bytes=runs._planes([gap]), length_bytes=runs._planes([length]),
                                proposal_offsets=np.array([0, count], "<u8"))
            with self.assertRaises(ValueError):
                bench._read_cells(archive)
        with self.assertRaises(ValueError):
            data = self.cells.copy()
            data[1] = data[0]
            runs.encode(io.BytesIO(data.tobytes()), len(data), data.dtype, self.offsets, chunk=1)
