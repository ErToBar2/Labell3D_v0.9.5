"""Native photograph export for Export v1.1."""
from pathlib import Path
import numpy as np
from PIL import Image

from . import VARIANTS
from .contract import CONTRACT, EXPORT_NAME, manual_observations, projected_observations, attach_sensor, tile, assert_bc
from .crop_support import POLICY, BC_POLICY, BC_REVISION
from .projection_geometry import POLICY as PROJECTION_POLICY
from .c_quality_support import POLICY as C_CROP_POLICY
from .artifact_integrity import sha as artifact_sha
from .local_photos import original_rgb, write_crop, IMAGE_POLICY, SPLIT_POLICY
from project import atomic_json, sha
from annotation_reprojection import dataset_constructor as dc


def export_camera(constructor, bridge, human, regions, frame, plan, root, metadata,
                  signature, payload, forbidden, variant, baseline, rgb_sources, release_root):
    cid=frame['camera_id']; role=frame['role']; shape=tuple(forbidden.shape)
    settings=constructor.configuration.settings['tiling']
    width,height=int(settings['width']),int(settings['height'])
    context=constructor._context(bridge)
    manual=attach_sensor(manual_observations(human.get(cid,[]),regions,context['aliases'],shape),shape)
    projected=attach_sensor(projected_observations(manual,payload,shape,context['aliases']),shape) if variant!='A' else manual
    observations=manual if variant=='A' else projected
    origins=dc.fixed_grid_origins(shape,settings) if variant!='C' else [(r['x'],r['y']) for r in baseline]
    record=dict(camera_id=cid,role=role,unit_id=frame['unit_id'],variant=variant,
        image_sha256=frame['image_sha256'],input_signature=signature,export_contract=CONTRACT,
        empty_policy='tile',export_name=EXPORT_NAME,crop_support_policy=POLICY if variant=='A' else BC_POLICY,
        bc_geometry_policy=BC_REVISION,
        c_crop_quality_policy=C_CROP_POLICY if variant=='C' else None,
        projection_geometry_policy=PROJECTION_POLICY,
        raw_capture_sha256=frame.get('raw_capture_sha256'),
        projection_geometry_decisions=[e for o in projected for e in o.geometry_evidence],
        tiles={k:[] for k in VARIANTS},omissions={},spatial_exclusions={},
        image_policy=IMAGE_POLICY,split_rgb_policy=SPLIT_POLICY,native_shape=list(shape),
        blacked_out_pixels=int(forbidden.sum()),original_annotations=len(manual),
        all_observations=len(projected),quality_passed_observations=sum(o.passed for o in projected),
        unresolved_projection_records=len(payload.get('unresolved_meaningful_components',[])),
        unusable_fragment_pixels=0,omitted_empty_tiles=0,
        payload_sha256=frame.get('payload_sha256'),
        rgb_transform='native original crop; authorized split-border blackout only')
    values=[]
    for x,y in origins:
        border=forbidden[y:y+height,x:x+width]
        if border.shape!=(height,width):raise RuntimeError('Grid crop exceeds original dimensions')
        # Test eligibility without expensive polygon encoding of omitted tiles.
        value=tile(observations,variant,x,y,(height,width),border,vectorize=False)
        record['unusable_fragment_pixels'] += value['fragment_ignore_pixels']
        if variant=='C':
            previous=next(r for r in baseline if (r['x'],r['y'])==(x,y))
            with Image.open(Path(release_root)/previous['files']['masks']) as opened:
                assert_bc(np.asarray(opened),value['mask'])
        if not value['foreground_pixels']:
            record['omitted_empty_tiles'] += 1
            continue
        value=tile(observations,variant,x,y,(height,width),border)
        values.append((x,y,value))
    record['omissions'][variant]={'omitted_grid_tiles':len(dc.fixed_grid_origins(shape,settings))-len(values),
        'reason':'No usable original fragment' if variant=='A' else 'No usable captured fragment' if variant=='B' else 'No usable foreground after quality screening'}
    if values:
        imagepath=Path(frame['original_image_path'])
        rgb=original_rgb(imagepath,frame['image_sha256'],shape)
        rgb[forbidden]=0
        record['original_image_path']=str(imagepath)
        for x,y,value in values:
            tile_id=plan['bridge']+'__'+frame['unit_id']+f'__x{x:04d}_y{y:04d}'
            paths={kind:root/VARIANTS[variant]/role/kind/(tile_id+('.txt' if kind=='labels' else '.png')) for kind in ('images','labels','masks')}
            write_crop(paths['images'],rgb[y:y+height,x:x+width],rgb_sources.get(tile_id))
            dc._atomic_png(paths['masks'],value['mask'])
            dc._atomic_text(paths['labels'],''.join(line+'\n' for line in value['rows']))
            row={k:v for k,v in value.items() if k not in ('mask','rows')}
            row.update(tile_id=tile_id,x=x,y=y,width=width,height=height,role=role,camera_id=cid,
                files={k:p.relative_to(root).as_posix() for k,p in paths.items()},sha256={k:artifact_sha(p) for k,p in paths.items()})
            record['tiles'][variant].append(row)
    from .exporter import validate_unit
    validate_unit(root,record,baseline=baseline)
    atomic_json(metadata,record)
    return record
