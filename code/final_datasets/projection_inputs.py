"""Complete immutable input binding for the standalone/connected ABC exporter."""
from pathlib import Path
from .exporter import inputs_signature as reviewed_inputs,digest
from project import sha


def inputs_signature(job):
    job=Path(job);result=reviewed_inputs(job)
    for name in ('config/paths.yaml','config/pipeline.yaml','inputs/cameras.csv',
                 'metrics/complete/cameras.csv','processing/runs/surface/input_manifest.json'):
        result[name]=sha(job/name)
    labels={path.name:sha(path) for path in sorted((job/'inputs/labels').glob('*.txt'))}
    result['authored_labels_inventory']=digest(labels)
    return result
