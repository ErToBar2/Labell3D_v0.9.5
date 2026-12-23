"""Run the bundled BR-05 PNG-to-ZIP converter from an extracted release."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    script = Path("code/labell3d/benchmark_submission.py")
    converter = root / script
    if not converter.is_file():
        converter = root / "Standalone/Labell3D-0.9.5" / script
    if not converter.is_file():
        raise SystemExit("Extract the entire Labell3D archive or download the standalone 2DSubmissionZipper.py from the benchmark page.")
    run_path(str(converter), run_name="__main__")
