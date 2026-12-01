"""Compose reviewed group masks without changing the A/B/C frozen evidence."""
import numpy as np
from annotation_reprojection.rle import decode_binary_mask_roi
from annotation_reprojection import dataset_constructor as engine
from review_decisions import effective

def recompose(constructor,bridge,policy,camera,composition,payload):
 settings=constructor.configuration.settings;gate=settings.get('manual_review_gate');revision=settings.get('geometry_review',{})
 if not gate and not revision.get('groups') and not settings.get('view_review',{}).get('views'):return composition
 if policy.projection_composition=='source_only':return composition
 shape=composition.foreground.shape
 # Keep frame-wide guards. All bounded physical damage is composed afresh so
 # the previous footprint cannot leave an ignore shadow after subtraction.
 ignore=composition.ignore&~composition.physical;physical=np.zeros(shape,bool);occupied=np.zeros(shape,bool);instances=[]
 selection=constructor._selection_document()['bridges'][bridge.bridge_id]['selection_groups'][policy.selection_group]
 nominated={gid for gid,rows in selection.items() if any(str(r['camera_id'])==camera for r in rows)}
 for row in sorted(payload.get('group_quality',[]),key=lambda r:(not r['hasOriginal'],r['id'])):
  mask,_,(x,y)=decode_binary_mask_roi(row['mask_rle']);h,w=mask.shape;physical[y:y+h,x:x+w]|=mask
  decision=effective(gate['reviews'],gate['processingJob'],row['id'],camera) if gate else 'unreviewed'
  accepted=(row['status']=='accepted' or not policy.quality_screening or decision=='accepted') and decision!='rejected'
  accepted &= row['id'] in nominated or row['hasOriginal'] and policy.source_selection=='required'
  if not accepted:
   omit=decision=='rejected' and settings.get('review_rejected_labels')=='omit'
   if not omit and (decision=='rejected' or policy.failed_quality_pixels=='ignore_255'):ignore[y:y+h,x:x+w]|=mask
   continue
  owned=mask&~occupied[y:y+h,x:x+w]
  if not owned.any():continue
  occupied[y:y+h,x:x+w]|=owned
  reasons=tuple(row['reasons'])+('manual_geometry_revision',) if row.get('geometryRevision') else tuple(row['reasons'])
  roi=engine.RoiMask(shape,x,y,owned)
  instances.append(engine.ComposedInstance(row['id']+'::'+camera+'::review',row['id'],None,roi,'human' if row['hasOriginal'] else 'projected',1.,reasons,prepared_components=engine._prepare_components(roi)))
 labels,valid,failed,vectors,failures=engine._rows_for_instances(instances,image_shape=shape,stride=int(settings['tiling']['stride_px']),preserve_human_polygon=True)
 ignore|=failed;foreground=engine._union_masks((item.mask for item in valid),shape);ignore&=~foreground
 fidelity=engine._mask_fidelity(foreground,engine._rasterize_rows(labels,shape))
 composition.foreground=foreground;composition.ignore=ignore;composition.physical=physical;composition.instances=valid;composition.label_rows=labels;composition.vectorization=vectors;composition.format_failures=failures;composition.foreground_components=None
 composition.training_eligible=not foreground.any() or min(fidelity)>=float(settings['vectorization']['minimum_union_fidelity'])
 composition.eligibility_reasons=[] if composition.training_eligible else ['review_label_mask_fidelity_failed']
 return composition
