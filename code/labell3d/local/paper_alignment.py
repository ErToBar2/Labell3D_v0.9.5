"""Verify the explicitly reviewed engine version before starting a processing job."""
from pathlib import Path
import hashlib,json

def verify_engine_alignment(engine):
    engine=Path(engine)
    manifest=engine/'paper-alignment.json'
    if not manifest.is_file():raise ValueError('Paper-alignment manifest is missing; audit the processing engine before running.')
    document=json.loads(manifest.read_text(encoding='utf-8'))
    expected=document['files']
    actual={p.relative_to(engine).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for tree,pattern in [('src','*.py'),('configs','*.yaml')]
            for p in (engine/tree).rglob(pattern)}
    mismatches=[name for name in sorted(actual.keys()|expected.keys())
                if actual.get(name)!=expected.get(name,{}).get('sha256')]
    if mismatches:raise ValueError('Processing files differ from the reviewed paper-alignment manifest: '+', '.join(mismatches))
    return {'audit_id':document['audit_id'],'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'files_verified':len(actual),'historical_limit':document['historical_limit'],
            'export_contract':'paper_grid_manual_v1'}
