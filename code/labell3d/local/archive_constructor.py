"""ZIP-aware input context for the unchanged dataset composition algorithms."""
from collections import defaultdict
from pathlib import Path
from dataclasses import replace
import fnmatch
from archive_store import ArchivePath, locate
from project import read_json, sha


def context(constructor, bridge):
    from annotation_reprojection.config import load_configuration
    from annotation_reprojection.inputs import load_cameras
    from annotation_reprojection.human_plus_4_nr import _canonical_groups
    cached = constructor._contexts.get(bridge.bridge_id)
    if cached is not None:
        return cached
    loaded = load_configuration(paths_file=bridge.paths_config, pipeline_file=bridge.pipeline_config)
    spatial = ArchivePath(loaded.paths.run_root / bridge.spatial_run)
    required = [spatial / name for name in ('run_manifest.json','summary.json',
        'hardened_exact_surface_overlap_groups.json','checkpoints/candidate_learnability.manifest.json',
        'checkpoints/source_learnability.manifest.json')]
    if not all(path.is_file() for path in required):
        raise ValueError('Archived analytical checkpoints are incomplete.')
    quality = ArchivePath(loaded.paths.run_root / read_json(spatial/'run_manifest.json')['base_effective_quality_run'])
    robust = ArchivePath(loaded.paths.run_root / read_json(quality/'run_manifest.json')['parent_run'])
    surface = ArchivePath(loaded.paths.run_root / read_json(robust/'run_manifest.json')['parent_run'])
    input_path = surface / 'input_manifest.json'
    inputs = read_json(input_path)
    labels = [row for row in inputs.get('labels',[]) if int(row.get('class_id',-1))==0]
    aliases, groups = _canonical_groups(spatial)
    sources = defaultdict(set)
    for label in labels:
        region = str(label['region_id'])
        sources[aliases.get(region,region)].add(str(label['source_camera_id']))
    for canonical, members in groups.items():
        for member in members:
            sources[canonical].update(sources.get(member,set()))
    cameras = {c.camera_id:c for c in load_cameras(loaded.paths.camera_csv,loaded.paths.image_root)}
    records = {}
    for path in (spatial/'checkpoints/source_learnability').glob('*.json'):
        value = read_json(path)['payload']
        records[str(value['region_id'])] = value
    cached = dict(loaded=loaded, spatial_root=spatial, aliases=aliases, groups=groups,
        labels=labels, input_manifest=inputs, source_cameras=sources, source_records=records,
        cameras=cameras, mapping_images={k.casefold():v.image_path for k,v in cameras.items() if v.image_path},
        source_image_references={}, candidate_paths={p.stem:p for p in (spatial/'checkpoints/candidate_learnability').glob('*.json')},
        checkpoint_hashes={str(p.relative_to(spatial)):sha(p) for p in required})
    cached['checkpoint_hashes'][str(input_path)] = sha(input_path)
    constructor._contexts[bridge.bridge_id] = cached
    return cached


class BoundImages:
    """Expose only the exact calibrated photos to the engine's image index."""
    def __init__(self, cameras):
        self.paths = tuple(camera.image_path for camera in cameras.values() if camera.image_path)

    def glob(self, pattern):
        return (path for path in self.paths if fnmatch.fnmatchcase(path.name, pattern))


def human_bridge(constructor, bridge):
    store = locate(bridge.paths_config)
    if not store:
        return bridge
    return replace(bridge, source_images=BoundImages(constructor._context(bridge)['cameras']))
