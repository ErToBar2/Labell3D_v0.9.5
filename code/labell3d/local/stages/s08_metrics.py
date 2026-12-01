"""Exhaustive per-source, per-group and per-image measurements (no frame sampling)."""
from pathlib import Path
import sys

def run_complete_metrics(project, job, options):
    folder = Path(__file__).parent / 'metrics_impl'
    sys.path.insert(0, str(folder))
    from enrich_bridge_metrics import enrich
    from refresh_reviewed_metrics import refresh
    enrich(options.get('bridgeId', project.data['name']), job, processing_ready=True)
    refresh(job)
