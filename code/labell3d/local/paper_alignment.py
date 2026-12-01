"""Record the verified processing engine used for a paper-grid export."""
from engine_integrity import verify_engine_integrity


def verify_engine_alignment(engine):
    result = verify_engine_integrity(engine)
    return {
        'audit_id': 'labell3d-0.9.5',
        'manifest_sha256': result['manifest_sha256'],
        'files_verified': result['files_verified'],
        'export_contract': 'paper_grid_manual_v1',
    }
