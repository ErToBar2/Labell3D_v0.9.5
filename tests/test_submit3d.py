"""Check Windows ZIP layout discovery without starting Labell3D."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import Submit3D


def create_app(folder):
    marker = folder / "code/labell3d/prediction_viewer/benchmark_selection.py"
    marker.parent.mkdir(parents=True)
    marker.touch()
    entry = folder / "Start Labell3d.bat"
    entry.touch()
    return entry


class Submit3DTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name).resolve() / "Workspace with spaces"

    def test_extract_locations(self):
        for index, relative in enumerate((
            ".",
            "Labell3D-0.9.5",
            "Standalone/Labell3D-0.9.5",
            "Standalone/Standalone/Labell3D-0.9.5",
            "Labell3D-0.9.5-br05/Standalone/Labell3D-0.9.5",
            "Standalone/Labell3D-0.9.5-br05/Standalone/Labell3D-0.9.5",
        )):
            with self.subTest(relative=relative):
                root = self.workspace / str(index)
                entry = create_app(root / relative)
                self.assertEqual(Submit3D.locate(root), entry)

    def test_only_complete_known_layouts_and_prefer_standard_location(self):
        create_app(self.workspace / "unrelated/Standalone/Labell3D-0.9.5")
        (self.workspace / "Start Labell3d.bat").touch()
        self.assertIsNone(Submit3D.locate(self.workspace))
        create_app(self.workspace / "Standalone/Standalone/Labell3D-0.9.5")
        expected = create_app(self.workspace / "Standalone/Labell3D-0.9.5")
        self.assertEqual(Submit3D.locate(self.workspace), expected)

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_double_standalone_preserves_workspace_and_arguments(self):
        entry = create_app(self.workspace / "Standalone/Standalone/Labell3D-0.9.5")
        with patch.object(Submit3D, "__file__", str(self.workspace / "Submit3D.py")), \
                patch.object(Path, "cwd", return_value=self.workspace), \
                patch("sys.argv", ["Submit3D.py", "--ui", "--resume", "job_1"]), \
                patch("builtins.input", side_effect=AssertionError("Unexpected prompt")), \
                patch("subprocess.call", return_value=0) as run:
            self.assertEqual(Submit3D.main(), 0)
        run.assert_called_once_with(
            [str(entry), "benchmark-project", "--workspace", ".", "--surface-only",
             "--prompt", "--ui", "--resume", "job_1"],
            cwd=self.workspace,
        )
