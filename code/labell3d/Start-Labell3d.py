"""Select the repository environment or an explicitly configured interpreter."""
from pathlib import Path
import os, shutil, subprocess, sys


def main():
    app=Path(__file__).resolve().parent;root=app.parent.parent
    suffix='Scripts/python.exe' if os.name=='nt' else 'bin/python'
    candidates=[os.environ.get('LABELL3D_PYTHON'),str(root/'.venv'/suffix),str(app/'.venv'/suffix),sys.executable,shutil.which('python3'),shutil.which('python')]
    probe='import sys,numpy,scipy,shapely,cv2,moderngl,yaml,psutil,PIL,numba,openpyxl; assert (3,12)<=sys.version_info<(3,13); from shapely import constrained_delaunay_triangles'
    for candidate in dict.fromkeys(c for c in candidates if c):
        try:
            check=subprocess.run([candidate,'-c',probe],capture_output=True,timeout=45,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if check.returncode==0:return subprocess.call([candidate,str(app/'local/server.py'),*sys.argv[1:]])
        except (OSError,subprocess.TimeoutExpired):pass
    print('Create .venv and install with pip install -e ., or set LABELL3D_PYTHON. See README.md.',file=sys.stderr)
    return 1


if __name__=='__main__':raise SystemExit(main())
