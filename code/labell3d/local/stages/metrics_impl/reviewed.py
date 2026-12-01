"""Public compatibility name for reviewed measurements."""
from pathlib import Path
import sys
# The legacy measurement script also remains executable directly.
directory = str(Path(__file__).resolve().parent)
if directory not in sys.path:
    sys.path.insert(0, directory)
from .refresh_reviewed_metrics import *
