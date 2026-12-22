import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from labell3d.runtime import APP, bootstrap

bootstrap()

from labell3d.benchmark_progress import snapshot
from labell3d.benchmark_project import _input_folder, _missing_bridge_files, _missing_masks
from labell3d.benchmark_submission import embedded_frames


class BenchmarkLauncherTests(unittest.TestCase):
    def test_packer_roster_matches_the_release(self):
        roster = json.loads(embedded_frames())
        self.assertEqual(len(roster['frames']), 2329)
        self.assertEqual(roster, json.loads((APP / 'br05-frames.json').read_bytes()))

    def test_non_interactive_path_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch('sys.stdin', io.StringIO()):
            with self.assertRaisesRegex(ValueError, '--bridge'):
                _input_folder(Path(tmp), '--bridge', 'BR-05', _missing_bridge_files)

    def test_interactive_paths_accept_pasted_quotes(self):
        with tempfile.TemporaryDirectory() as tmp:
            masks = Path(tmp) / 'my masks'
            masks.mkdir()
            (masks / 'image.png').touch()
            with patch('sys.stdin.isatty', return_value=True), patch('builtins.input', return_value=f'"{masks}"'):
                result = _input_folder(Path(tmp), '--masks', 'masks', _missing_masks)
            self.assertEqual(result, masks.resolve())

    def test_worker_milestones_and_stage_counts_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            status = dict(status='running', stage='Projection', percent=30)
            (job / 'status.json').write_text(json.dumps(status))
            root = job / 'processing/predictions'
            (root / 'refined').mkdir(parents=True)
            (root / 'pipeline_state.json').write_text('{"completed": 5, "total": 10}')
            (root / 'refined/status.json').write_text('{"cameras": 2, "total_cameras": 10}')
            self.assertEqual(snapshot(job, status)['percent'], 30)
            self.assertIn('50.0%', snapshot(job, status)['detail'])
            status['percent'] = 65
            self.assertIn('20.0%', snapshot(job, status)['detail'])
            self.assertEqual(snapshot(job, status)['percent'], 65)
