"""Shared serialized-artifact checks for clean A/B/C camera commits."""
from pathlib import Path
import numpy as np
from PIL import Image
from .clean_export import file_identity
from .clean_labels import rasterize
from .c_ignore import split_rows,rasterize_ignored,POLICY as IGNORE_POLICY
from .crop_support import usable_support
from .c_quality_support import support as c_support
from .instance_semantics import validate as validate_semantics
from .artifact_integrity import sha

# Module parameters. Explicit configuration overrides take precedence.
ABC_VALIDATION_DEFAULT_HASH_IMAGES = False



def validate_camera(root,record,hash_images=ABC_VALIDATION_DEFAULT_HASH_IMAGES,plan=None):
    root=Path(root)
    if record.get('full_test_grid'):
        from .tiling import origins,normalize
        if record['role']!='test' or set(record['tiles'])!={'C'} or record.get('omissions'):
            raise RuntimeError('Full grid export must contain only complete C test tiles')
        if plan and plan.get('whole_bridge_role')!='test':raise RuntimeError('Full grid test bridge has split groups')
        tile=normalize(record.get('tiling'))
        expected={(x,y,tile['width'],tile['height']) for x,y in origins(record['native_shape'],tile)}
        actual=[(r['x'],r['y'],r['width'],r['height']) for r in record['tiles']['C']]
        excluded=record.get('excluded_background_tiles',[])
        if excluded and record.get('test_tile_content','all')!='annotated':
            raise RuntimeError('Background exclusions require the annotated-only test policy')
        for row in excluded:
            if row.get('foreground_pixels')!=0 or row.get('ignored_pixels')!=0 or row.get('reason')!='no_class_0_or_255':
                raise RuntimeError('A test tile with annotations cannot be excluded as background')
            actual.append((row['x'],row['y'],row['width'],row['height']))
        if len(actual)!=len(expected) or set(actual)!=expected:
            raise RuntimeError('Missing, duplicated or unexpected full-grid test tile')
    baseline={r['tile_id']:r for r in record['tiles'].get('B',[])}
    for variant,rows in record['tiles'].items():
        for row in rows:
            paths={k:root/p for k,p in row['files'].items()}
            for kind,path in paths.items():
                if not path.resolve().is_relative_to(root.resolve()):
                    raise RuntimeError('Artifact escapes dataset output')
                if kind!='images' or hash_images:
                    if sha(path)!=row['sha256'][kind]:raise RuntimeError('Changed artifact: '+str(path))
                elif file_identity(path)!=row['file_identity'][kind]:
                    raise RuntimeError('Image identity changed: '+str(path))
            lines=paths['labels'].read_text().splitlines();classes=split_rows(lines)
            if record.get('test_tile_content')=='annotated' and record.get('full_test_grid') and not lines:
                raise RuntimeError('Annotated-only test export contains an empty label')
            shape=row['height'],row['width']
            validate_semantics(lines,shape)
            foreground=rasterize(classes[0],shape)
            if not foreground.any():
                permitted=(variant=='C' and record['role']=='test' and record.get('include_ignore_only_test') is True
                           and row.get('ignore_only') is True and row.get('known_ignored_damage_pixels',0)>0
                           and row.get('required_ignored_pixels',0)>0 and bool(classes[255])
                           and bool(row.get('instance_ownership',{}).get('rejected_groups')))
                permitted=permitted or (variant=='C' and record['role']=='test' and record.get('full_test_grid') is True
                    and row.get('background_only') is True and not lines
                    and row.get('known_ignored_damage_pixels',0)==0 and row.get('required_ignored_pixels',0)==0
                    and not row.get('instance_ownership',{}).get('rejected_groups'))
                if not permitted:raise RuntimeError('Empty or unauthorized ignore-only crop')
            with Image.open(paths['masks']) as im:mask=np.asarray(im)
            if mask.shape!=shape or not np.array_equal(mask==1,foreground):
                raise RuntimeError('Mask foreground differs from labels')
            if row.get('background_only') and mask.any():raise RuntimeError('Background-only tile contains labeled pixels')
            if record.get('test_tile_content')=='annotated' and record.get('full_test_grid') and not mask.any():
                raise RuntimeError('Annotated-only test export contains an empty mask')
            if int(foreground.sum())!=row['foreground_pixels'] or len(classes[0])!=row['polygons']:
                raise RuntimeError('Foreground metadata mismatch')
            if sum((len(line.split())-1)//2 for line in classes[0])!=row['vertices']:
                raise RuntimeError('Vertex metadata mismatch')
            if plan and any(plan['groups'][gid]['role']!=record['role'] for gid in row['groups']):
                raise RuntimeError('Foreground physical group belongs to another split')
            allowed={0,1,255} if variant=='C' else {0,1}
            if not set(np.unique(mask))<=allowed:raise RuntimeError('Unexpected semantic mask value')
            if variant!='C':
                if classes[255]:raise RuntimeError('Ignore polygons outside quality-screened C')
                if not np.array_equal(usable_support(foreground,variant=variant,validation_only=True)[0],foreground):
                    raise RuntimeError('Unusable foreground component')
                continue
            if record.get('ignore_annotation_policy')!=IGNORE_POLICY:
                raise RuntimeError('Obsolete C ownership policy')
            if not np.array_equal(rasterize_ignored(classes[255],shape),mask==255):
                raise RuntimeError('Ignored mask differs from labels')
            if row['ignored_pixels']!=int((mask==255).sum()) or row['ignored_polygons']!=len(classes[255]):
                raise RuntimeError('Ignored metadata mismatch')
            if not np.array_equal(c_support(foreground)[0],foreground):
                raise RuntimeError('C violates paper crop quality limits')
            ownership=row.get('instance_ownership',{})
            if ownership.get('mixed_instance_classes')!=0 or set(ownership.get('accepted_groups',[]))!=set(row['groups']):
                raise RuntimeError('Inconsistent physical-instance ownership')
            assigned=ownership.get('instance_class_ids',{})
            if any(assigned.get(gid)!=0 for gid in row['groups']) or any(assigned.get(gid)!=255 for gid in ownership.get('rejected_groups',[])):
                raise RuntimeError('Contradictory physical-instance class')
            if row.get('baseline_foreground_rows') is not None:
                b_mask=rasterize(row['baseline_foreground_rows'],shape)
            elif row['tile_id'] in baseline:
                base=baseline[row['tile_id']]
                with Image.open(root/base['files']['masks']) as im:b_mask=np.asarray(im)==1
                if base['sha256']['images']!=row['sha256']['images']:raise RuntimeError('B/C RGB differs')
            else:raise RuntimeError('Missing internal B support for C')
            if (foreground&~b_mask).any():raise RuntimeError('C foreground exceeds internal B support')
