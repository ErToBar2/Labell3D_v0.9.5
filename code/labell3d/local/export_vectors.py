"""Hole-free label masks shared by raster exports and polygon vectorisation."""
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
import threading
from surfaces import ENGINE
from annotation_reprojection import dataset_constructor as engine
from label_masks import fill_holes,POLICY

# Module parameters. Explicit configuration overrides take precedence.
EXPORT_VECTORS_DEFAULT_PRESERVE_HOLES = False


_LOCK=threading.RLock()
_LOCAL=threading.local()
_USERS=0
_ORIGINALS={}


def normalized_roi(mask):
    roi=engine._as_roi(mask)
    if roi is None:return mask
    values,count=fill_holes(roi.values)
    return engine.RoiMask(roi.image_shape,roi.x,roi.y,values) if count else roi


def normalized_instance(instance):
    if 'manual_geometry_revision' in instance.reason_codes:return instance
    roi=engine._as_roi(instance.mask)
    if roi is None:return instance
    values,count=fill_holes(roi.values)
    if not count:return instance
    return replace(instance,mask=engine.RoiMask(roi.image_shape,roi.x,roi.y,values),prepared_components=None)


def vectorize_component(original,component,*,image_shape,stride):
    values,count=fill_holes(component.values)
    if count:component=replace(component,values=values,pixels=int(values.sum()))
    points,diagnostic=original(component,image_shape=image_shape,stride=stride)
    return points,{**diagnostic,'labelMaskPolicy':POLICY,'filledHolePixels':count,
                   'fidelityReference':'hole-free label mask'}


@contextmanager
def export_vector_hooks(preserve_holes=EXPORT_VECTORS_DEFAULT_PRESERVE_HOLES):
    global _USERS,_ORIGINALS
    if getattr(_LOCAL,'active',False):
        yield
        return
    with _LOCK:
        if not _USERS:
            vector=engine._vectorize_prepared_component
            components=engine._instance_components
            rows=engine._rows_for_instances
            _ORIGINALS={'_vectorize_prepared_component':vector,'_instance_components':components,'_rows_for_instances':rows}
            def dispatch_vector(component,**kwargs):
                if not getattr(_LOCAL,'active',False) or getattr(_LOCAL,'preserve_holes',False):return vector(component,**kwargs)
                return vectorize_component(vector,component,**kwargs)
            def dispatch_components(instance):
                if not getattr(_LOCAL,'active',False) or getattr(_LOCAL,'preserve_holes',False):return components(instance)
                return components(normalized_instance(instance))
            def dispatch_rows(instances,**kwargs):
                if not getattr(_LOCAL,'preserve_holes',False):return rows(instances,**kwargs)
                from scipy.ndimage import binary_fill_holes
                import numpy as np
                expanded=[]
                for instance in instances:
                    pending=[engine._as_roi(instance.mask)]
                    pieces=[]
                    while pending:
                        roi=pending.pop();holes=binary_fill_holes(roi.values)&~roi.values
                        if not holes.any():pieces.append(roi);continue
                        # Split on a pixel boundary through a hole. This gives
                        # simple YOLO polygons without filling subtraction areas.
                        yy,xx=np.where(holes);cut=max(1,min(roi.width-1,int(np.median(xx))+1))
                        pending.extend([engine.RoiMask(roi.image_shape,roi.x,roi.y,roi.values[:,:cut]),engine.RoiMask(roi.image_shape,roi.x+cut,roi.y,roi.values[:,cut:])])
                    for i,roi in enumerate(pieces):expanded.append(replace(instance,instance_id=instance.instance_id+'__part'+str(i),mask=roi,normalized_vertices=None,prepared_components=None))
                return rows(expanded,**kwargs)
            engine._vectorize_prepared_component=dispatch_vector
            engine._instance_components=dispatch_components
            engine._rows_for_instances=dispatch_rows
        _USERS+=1;_LOCAL.active=True;_LOCAL.preserve_holes=preserve_holes
    try:yield
    finally:
        with _LOCK:
            _LOCAL.active=False;_LOCAL.preserve_holes=False;_USERS-=1
            if not _USERS:
                for name,original in _ORIGINALS.items():setattr(engine,name,original)
                _ORIGINALS={}


def with_export_vectors(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        constructor=args[0] if args else None
        settings=getattr(getattr(constructor,'configuration',None),'settings',{})
        with export_vector_hooks(preserve_holes=bool(settings.get('geometry_review',{}).get('groups'))):return function(*args,**kwargs)
    return wrapped
