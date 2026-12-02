"""Run the bundled BR-05 PNG-to-ZIP converter from an extracted release."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    converter = Path(__file__).resolve().parent / "code/labell3d/benchmark_submission.py"
    run_path(str(converter), run_name="__main__")
