"""Start the Windows BR-05 projector from the current workspace using Python 3.12."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


def locate(folder):
    folder = folder.expanduser().resolve()
    app = "Labell3D-0.9.5"
    archive = app + "-br05"
    # Prefer the usual locations. Explorer can also wrap the ZIP in its own
    # folder, or the user may have unpacked it into an existing Standalone.
    for relative in (
        ".",
        app,
        f"Standalone/{app}",
        f"Standalone/Standalone/{app}",
        f"{archive}/Standalone/{app}",
        f"Standalone/{archive}/Standalone/{app}",
    ):
        parent = folder / relative
        entry = parent / "Start Labell3d.bat"
        if entry.is_file() and (parent / "code/labell3d/prediction_viewer/benchmark_selection.py").is_file():
            return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labell3d", type=Path, help="Extracted Labell3D folder")
    parser.add_argument("--ui", action="store_true", help="Open the live viewer immediately")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", metavar="JOB_ID", help="Resume a job or re-export its original result")
    modes.add_argument("--review", action="store_true", help="Open this workspace's saved project to review and export")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Use Windows with 64-bit Python 3.12 and an OpenGL 4.3 GPU.")
    if args.resume and not re.fullmatch(r"[A-Za-z0-9_-]+", args.resume):
        parser.error("Use the job folder name after --resume.")
    workspace = Path.cwd()
    print(f"BR-05 workspace  {workspace}", flush=True)
    entry = locate(args.labell3d) if args.labell3d else locate(Path(__file__).parent) or locate(workspace)
    while entry is None:
        print("Extract the current benchmark ZIP. Expected Standalone/Labell3D-0.9.5/Start Labell3d.bat.")
        if not sys.stdin or not sys.stdin.isatty():
            parser.error("Supply the extracted folder with --labell3d.")
        path = input("Paste the Labell3D folder path, or press Enter to cancel: ").strip().strip("'\"")
        if not path:
            return 1
        entry = locate(Path(path))
    print(f"Labell3D         {entry.parent}", flush=True)
    if args.review:
        project = Path("Prediction/BR-05-project")
        if not (project / "project.labell3d.json").is_file():
            parser.error("Open PowerShell in a workspace with a saved BR-05 projection.")
        command = ["--project", str(project)]
    else:
        command = ["benchmark-project", "--workspace", ".", "--surface-only", "--prompt"]
        if args.ui:
            command.append("--ui")
        if args.resume:
            command.extend(("--resume", args.resume))
    # Keep the workspace as the working directory. Paths pasted at the prompts
    # are read by Python, never interpolated into a shell command.
    return subprocess.call([str(entry), *command], cwd=workspace)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("Cancelled.")
