"""Locate bundled modules without assuming a checkout or installation directory."""
from pathlib import Path
import os
import sys

APP=Path(__file__).resolve().parent


def bootstrap():
    for directory in (APP/'local',APP/'engine/src'):
        value=str(directory)
        if value not in sys.path:sys.path.insert(0,value)
    os.environ['ANNOTATION_REPROJECTION_ROOT']=str(APP/'engine')
