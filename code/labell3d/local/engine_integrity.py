"""Verify the bundled processing implementation before starting a job."""
from pathlib import Path
import hashlib
import json


def verify_engine_integrity(engine):
    engine = Path(engine)
    manifest = engine / 'integrity.json'
    if not manifest.is_file():
        raise ValueError('The engine integrity manifest is missing. Reinstall Labell3d.')
    document = json.loads(manifest.read_text(encoding='utf-8'))
    actual = {p.relative_to(engine).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for tree, pattern in [('src', '*.py'), ('configs', '*.yaml')]
              for p in (engine / tree).rglob(pattern)}
    mismatches = [name for name in sorted(actual.keys() | document['files'].keys())
                  if actual.get(name) != document['files'].get(name)]
    if mismatches:
        raise ValueError('Bundled engine files changed: ' + ', '.join(mismatches))
    return dict(version=document['version'], files_verified=len(actual),
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
