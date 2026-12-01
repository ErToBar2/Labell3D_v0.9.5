"""Independent source-text/RLE reference masks for auditing A/B/C exports."""
from functools import lru_cache
from pathlib import Path
import hashlib
import cv2
import numpy as np

from project import read_json
from group_quality import apply_source_reviews,source_exclusions
from annotation_reprojection.dataset_constructor import _rasterize_rows,fixed_grid_origins
from annotation_reprojection.rle import decode_binary_mask_roi

# Module parameters. Explicit configuration overrides take precedence.
CONTRACT_AUDIT_DEFAULT_RAW_GEOMETRY = False
CONTRACT_AUDIT_DEFAULT_X = 0
CONTRACT_AUDIT_DEFAULT_Y = 0
CONTRACT_AUDIT_DEFAULT_NEW = False
CONTRACT_AUDIT_DEFAULT_NEW_BC = False
CONTRACT_AUDIT_DEFAULT_C_CROP_QUALITY = False
CONTRACT_AUDIT_WITHOUT_FLAT_BOUNDARY_COMPONENTS_LABELS_COUNT_LABELS_STATS_SETTING = 8
CONTRACT_AUDIT_DEFAULT_WIDTH = 1216
CONTRACT_AUDIT_DEFAULT_CONNECTIVITY = 8
CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_CONVOLVE_PART_ASTYPE_NP_UINT8_NP_ONES_3_3_NP_UINT8_MODE_CONSTANT_C = 9
CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_CORE_SUM_AREA_THRESHOLD = 0.1
CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_NP_COUNT_NONZERO_PART_RIM_AREA_THRESHOLD = 0.9
CONTRACT_AUDIT_C_PAPER_REFERENCE_AREA_THRESHOLD = 500
CONTRACT_AUDIT_WITHOUT_FLAT_BOUNDARY_COMPONENTS_INT_DX_DX_SUM_INT_DY_DY_SUM_THRESHOLD = 2
CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_AREA_THRESHOLD = 50
CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_AREA_THRESHOLD_2 = 500
CONTRACT_AUDIT_C_PAPER_REFERENCE_SPANS_MIN_THRESHOLD = 16
CONTRACT_AUDIT_C_PAPER_REFERENCE_SPANS_MIN_THRESHOLD_2 = 1e-06
CONTRACT_AUDIT_C_PAPER_REFERENCE_FIELD_SETTING = 5
CONTRACT_AUDIT_C_PAPER_REFERENCE_WIDTH_THRESHOLD = 16
CONTRACT_AUDIT_C_PAPER_REFERENCE_WIDTH_THRESHOLD_2 = 1e-06
CONTRACT_AUDIT_C_PAPER_REFERENCE_FIELD_THRESHOLD = 1e-06
CONTRACT_AUDIT_REFERENCE_PARTS_NUMBERS_0_THRESHOLD = 0.1
CONTRACT_AUDIT_REFERENCE_PARTS_NUMBERS_1_THRESHOLD = 0.1
CONTRACT_AUDIT_REFERENCE_PARTS_NUMBERS_2_THRESHOLD = 0.9
CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_CORE_SETTING = 2
CONTRACT_AUDIT_DEFAULT_SIZE = 3



def _without_flat_boundary_components(mask):
    """Independent rank test on the pixel coordinates of each boundary component."""
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), CONTRACT_AUDIT_WITHOUT_FLAT_BOUNDARY_COMPONENTS_LABELS_COUNT_LABELS_STATS_SETTING)
    edge_ids = set(np.unique(labels[0])) | set(np.unique(labels[-1])) | set(np.unique(labels[:,0])) | set(np.unique(labels[:,-1]))
    result = mask.copy()
    for identity in edge_ids - {0}:
        x,y,w,h,n = stats[identity]
        yy,xx = np.nonzero(labels[y:y+h,x:x+w] == identity)
        dx = xx.astype(np.int64)-int(xx[0]); dy = yy.astype(np.int64)-int(yy[0])
        # Integer covariance determinant is zero exactly for collinear pixels.
        flat = int((dx*dx).sum())*int((dy*dy).sum()) == int((dx*dy).sum())**CONTRACT_AUDIT_WITHOUT_FLAT_BOUNDARY_COMPONENTS_INT_DX_DX_SUM_INT_DY_DY_SUM_THRESHOLD
        if flat:
            local = result[y:y+h,x:x+w]
            local[labels[y:y+h,x:x+w] == identity] = False
    return result


def _reference_parts(job,cid,shape,plan,raw_geometry=CONTRACT_AUDIT_DEFAULT_RAW_GEOMETRY):
    aliases={rid:gid for gid,g in plan['groups'].items() for rid in g['members']}
    source=job/'inputs/labels'/(cid+'.txt')
    unregistered={r['label_sha256']:r for r in plan['unregistered_annotations'] if r['camera_id']==cid}
    if not source.exists() and unregistered:source=Path(next(iter(unregistered.values()))['file'])
    manifest=read_json(job/'group-quality.json')
    path=job/manifest['folder']/'candidates'/(cid+'.json')
    payload=apply_source_reviews(read_json(path)['payload'],source_exclusions(job)) if path.exists() else {}
    quality={r['id']:r['status']=='accepted' for r in payload.get('group_quality',[])}
    manuals=[];parts={}
    if raw_geometry:
        import math
        raw=read_json(job/'processing/runs/surface/checkpoints/candidate_store'/(cid+'.json'))['payload']
        for row in raw.get('candidates',[]):
            for component in row.get('components',[]):
                gid=aliases[row['region_id']]
                m=component.get('geometry_metrics',{})
                numbers=[m.get(n) for n in ('visible_fraction','incidence_p10','clipped_fraction')]
                valid=all(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1 for v in numbers)
                passed=valid and numbers[0]>=CONTRACT_AUDIT_REFERENCE_PARTS_NUMBERS_0_THRESHOLD and numbers[1]>=CONTRACT_AUDIT_REFERENCE_PARTS_NUMBERS_1_THRESHOLD and numbers[2]<CONTRACT_AUDIT_REFERENCE_PARTS_NUMBERS_2_THRESHOLD
                values,full,(x,y)=decode_binary_mask_roi(component['mask_rle'])
                assert tuple(full)==tuple(shape)
                parts.setdefault((gid,passed),[]).append((x,y,values))
                quality.setdefault(gid,False)
    else:
        for row in payload.get('group_quality',[]):
            values,full,(x,y)=decode_binary_mask_roi(row['mask_rle'])
            assert tuple(full)==tuple(shape)
            parts.setdefault(row['id'],[]).append((x,y,values))
    if source.exists():
        for raw_line in source.read_bytes().splitlines(keepends=True):
            line=raw_line.decode('utf-8-sig').strip();fields=line.split()
            if not fields or fields[0]!='0':continue
            fingerprint=hashlib.sha256(line.encode()).hexdigest()
            if fingerprint in unregistered:gid=unregistered[fingerprint]['source_id']
            else:
                rid=source_lookup(str(job))[(cid,hashlib.sha256(raw_line).hexdigest())];gid=aliases.get(rid,rid)
            points=np.rint(np.array(list(map(float,fields[1:]))).reshape(-1,2)*[shape[1],shape[0]]).astype(np.int32)
            lo=np.maximum([0,0],points.min(axis=0));hi=np.minimum([shape[1]-1,shape[0]-1],points.max(axis=0))
            values=np.zeros((hi[1]-lo[1]+1,hi[0]-lo[0]+1),np.uint8)
            cv2.fillPoly(values,[points-lo],1)
            part=(int(lo[0]),int(lo[1]),values.astype(bool))
            manuals.append(part);parts.setdefault((gid,True) if raw_geometry else gid,[]).append(part)
            quality.setdefault(gid,True)
    return manuals,parts,quality


def _crop_reference(part_list,x,y,border):
    height,width=border.shape;result=np.zeros(border.shape,bool)
    for px,py,values in part_list:
        left=max(x,px);top=max(y,py);right=min(x+width,px+values.shape[1]);bottom=min(y+height,py+values.shape[0])
        if right>left and bottom>top:
            result[top-y:bottom-y,left-x:right-x] |= values[top-py:bottom-py,left-px:right-px]
    result &= ~border
    return _without_flat_boundary_components(result)


@lru_cache(maxsize=8)
def source_lookup(job):
    manifest=read_json(Path(job)/'processing/runs/surface/input_manifest.json')
    return {(r['source_camera_id'],r['source_line_sha256']):r['region_id'] for r in manifest['labels']}


def reference_foregrounds(job,cid,shape,plan):
    """Rebuild references without the exporter's composition, tile or vector code."""
    aliases={rid:gid for gid,g in plan['groups'].items() for rid in g['members']}
    source=job/'inputs/labels'/(cid+'.txt')
    unregistered={r['label_sha256']:r for r in plan['unregistered_annotations'] if r['camera_id']==cid}
    if not source.exists() and unregistered:source=Path(next(iter(unregistered.values()))['file'])
    quality_manifest=read_json(job/'group-quality.json')
    path=job/quality_manifest['folder']/'candidates'/(cid+'.json')
    payload=apply_source_reviews(read_json(path)['payload'],source_exclusions(job)) if path.exists() else {}
    quality={r['id']:r['status']=='accepted' for r in payload.get('group_quality',[])}
    original=np.zeros(shape,bool);b=np.zeros(shape,bool);c=np.zeros(shape,bool)
    if source.exists():
        for raw_line in source.read_bytes().splitlines(keepends=True):
            line=raw_line.decode('utf-8-sig').strip()
            fields=line.split()
            if not fields or fields[0]!='0':continue
            fingerprint=hashlib.sha256(line.strip().encode()).hexdigest()
            if fingerprint in unregistered:gid=unregistered[fingerprint]['source_id']
            else:
                rid=source_lookup(str(job))[(cid,hashlib.sha256(raw_line).hexdigest())];gid=aliases.get(rid,rid)
            values=_rasterize_rows([line],shape)
            original|=values;b|=values
            if quality.get(gid,True):c|=values
    for row in payload.get('group_quality',[]):
        values,full,(x,y)=decode_binary_mask_roi(row['mask_rle'])
        assert tuple(full)==tuple(shape)
        h,w=values.shape;b[y:y+h,x:x+w]|=values
        if quality[row['id']]:c[y:y+h,x:x+w]|=values
    return {'A':original,'B':b,'C':c}


def verify_record(root,job,record,plan,border):
    from PIL import Image
    if record.get('export_contract')=='export-v1.1':
        return verify_v11_record(root,job,record,plan,border)
    shape=tuple(record['native_shape'])
    corrected=record.get('export_contract')=='border-only-shared-grid-abc.v3'
    expected=None if corrected else reference_foregrounds(job,record['camera_id'],shape,plan)
    if border is None:border=np.zeros(shape,bool)
    settings={'width':CONTRACT_AUDIT_DEFAULT_WIDTH,'height':1120}
    corrected_crops={}
    if corrected:
        manuals,parts,quality=_reference_parts(job,record['camera_id'],shape,plan)
        for x,y in fixed_grid_origins(shape,settings):
            bg=border[y:y+1120,x:x+1216]
            values={v:np.zeros(bg.shape,bool) for v in 'ABC'}
            for part in manuals:values['A'] |= _crop_reference([part],x,y,bg)
            for gid,group in parts.items():
                fragment=_crop_reference(group,x,y,bg)
                values['B'] |= fragment
                if quality[gid]:values['C'] |= fragment
            corrected_crops[x,y]=values
    counts={}
    for variant,rows in record['tiles'].items():
        if record['variant']!='combined' and variant!=record['variant']:continue
        origins={(r['x'],r['y']) for r in rows}
        if corrected:
            wanted={xy for xy,v in corrected_crops.items() if v['B' if variant=='C' else variant].any()}
        else:
            pool=expected['B' if variant=='C' else variant]&~border
            wanted={(x,y) for x,y in fixed_grid_origins(shape,settings) if pool[y:y+1120,x:x+1216].any()}
        assert origins==wanted,f'{variant} crop inventory is not exhaustive/paired'
        for row in rows:
            x,y=row['x'],row['y'];bg=border[y:y+1120,x:x+1216]
            foreground=corrected_crops[x,y][variant] if corrected else expected[variant][y:y+1120,x:x+1216]&~bg
            mask=np.zeros(bg.shape,np.uint8);mask[bg]=255;mask[foreground]=1
            if variant=='C':
                baseline=corrected_crops[x,y]['B'] if corrected else expected['B'][y:y+1120,x:x+1216]
                failed=baseline&~foreground&~bg
                mask[failed]=255
            with Image.open(root/row['files']['masks']) as opened:actual=np.asarray(opened)
            assert np.array_equal(actual,mask),f'{variant} mask differs from independent original/projection reference'
        counts[variant]=len(rows)
    return counts


def _v11_component_reference(mask,full=None,x=CONTRACT_AUDIT_DEFAULT_X,y=CONTRACT_AUDIT_DEFAULT_Y,new=CONTRACT_AUDIT_DEFAULT_NEW):
    """Independent reference; work only inside each connected component ROI."""
    from scipy.ndimage import convolve
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=CONTRACT_AUDIT_DEFAULT_CONNECTIVITY)
    good=np.zeros_like(mask)
    for k in range(1,count):
        area=int(stats[k,cv2.CC_STAT_AREA])
        if area<(CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_AREA_THRESHOLD if new else CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_AREA_THRESHOLD_2):continue
        left,top,cw,ch=map(int,stats[k,:4]);part=labels[top:top+ch,left:left+cw]==k
        if not new:
            core=cv2.erode(part.astype(np.uint8),np.ones((CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_CORE_SETTING,CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_CORE_SETTING),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
            if core.any():good[top:top+ch,left:left+cw]|=part
            continue
        core=convolve(part.astype(np.uint8),np.ones((3,3),np.uint8),mode='constant',cval=0)==CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_CONVOLVE_PART_ASTYPE_NP_UINT8_NP_ONES_3_3_NP_UINT8_MODE_CONSTANT_C
        if core.sum()/area<CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_CORE_SUM_AREA_THRESHOLD:continue
        h,w=mask.shape;rim=np.zeros_like(part)
        traces={}
        if left==0:traces['left']=part[:,0]
        if left+cw==w:traces['right']=part[:,-1]
        if top==0:traces['top']=part[0]
        if top+ch==h:traces['bottom']=part[-1]
        def beyond(side):
            vertical=side in ('left','right');start=y+top if vertical else x+left
            length=ch if vertical else cw;axis=x-1 if side=='left' else x+w if side=='right' else y-1 if side=='top' else y+h
            limit=full.shape[0 if vertical else 1];other=full.shape[1 if vertical else 0]
            values=np.zeros(length+2,bool)
            if 0<=axis<other:
                lo=max(0,start-1);hi=min(limit,start+length+1)
                values[lo-start+1:hi-start+1]=full[lo:hi,axis] if vertical else full[axis,lo:hi]
            return values
        physical={'left':x==0,'right':x+w==full.shape[1],'top':y==0,'bottom':y+h==full.shape[0]}
        for side,trace in traces.items():
            outside=beyond(side)
            crosses=np.any(trace&(outside[:-2]|outside[1:-1]|outside[2:]))
            if not trace.any() or not (physical[side] or crosses):continue
            if side=='left':rim[:,:min(3,cw)]=True
            elif side=='right':rim[:,max(0,cw-3):]=True
            elif side=='top':rim[:min(3,ch),:]=True
            else:rim[max(0,ch-3):,:]=True
        if np.count_nonzero(part&rim)/area>=CONTRACT_AUDIT_V11_COMPONENT_REFERENCE_NP_COUNT_NONZERO_PART_RIM_AREA_THRESHOLD:continue
        good[top:top+ch,left:left+cw]|=part
    return good


def _c_paper_reference(mask):
    """Independent connected-fragment implementation of the paper size gates."""
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=CONTRACT_AUDIT_DEFAULT_CONNECTIVITY)
    result=np.zeros_like(mask)
    for identity in range(1,count):
        x,y,w,h,area=map(int,stats[identity])
        if area<CONTRACT_AUDIT_C_PAPER_REFERENCE_AREA_THRESHOLD:continue
        part=labels[y:y+h,x:x+w]==identity
        yy,xx=np.where(part)
        coordinates=np.vstack((yy,xx)).astype(float)
        coordinates-=coordinates.mean(axis=1,keepdims=True)
        _,axes=np.linalg.eigh(coordinates@coordinates.T)
        spans=np.ptp(axes.T@coordinates,axis=1)+1
        if spans.min()<CONTRACT_AUDIT_C_PAPER_REFERENCE_SPANS_MIN_THRESHOLD-CONTRACT_AUDIT_C_PAPER_REFERENCE_SPANS_MIN_THRESHOLD_2:continue
        field=cv2.distanceTransform(np.pad(part.astype(np.uint8),1),cv2.DIST_L2,CONTRACT_AUDIT_C_PAPER_REFERENCE_FIELD_SETTING)[1:-1,1:-1]
        from scipy.ndimage import maximum_filter
        ridge=(field>=maximum_filter(field,size=CONTRACT_AUDIT_DEFAULT_SIZE,mode='constant')-CONTRACT_AUDIT_C_PAPER_REFERENCE_FIELD_THRESHOLD)&(field>0)
        widths=np.sort(field[ridge].astype(float)*2)
        if not len(widths):continue
        weighted=np.cumsum(widths**2)
        width=widths[min(len(widths)-1,int(np.searchsorted(weighted,weighted[-1]/5)))]
        if width<CONTRACT_AUDIT_C_PAPER_REFERENCE_WIDTH_THRESHOLD-CONTRACT_AUDIT_C_PAPER_REFERENCE_WIDTH_THRESHOLD_2:continue
        result[y:y+h,x:x+w]|=part
    return result


def v11_reference_crops(job,cid,shape,plan,border,variant=None,new_bc=CONTRACT_AUDIT_DEFAULT_NEW_BC,raw_geometry=CONTRACT_AUDIT_DEFAULT_RAW_GEOMETRY,c_crop_quality=CONTRACT_AUDIT_DEFAULT_C_CROP_QUALITY):
    """Rebuild directly from source text/RLE, with no export composition helpers."""
    from scipy.ndimage import binary_fill_holes
    manuals,parts,quality=_reference_parts(job,cid,shape,plan,raw_geometry=raw_geometry)
    # Fill enclosed holes on the original grid, before any crop or split guard.
    groups={}
    for gid,items in parts.items():
        full=np.zeros(shape,bool)
        for x,y,values in items:
            full[y:y+values.shape[0],x:x+values.shape[1]] |= values
        groups[gid]=full if raw_geometry else binary_fill_holes(full)
    originals=[]
    for x,y,values in manuals:
        full=np.zeros(shape,bool);full[y:y+values.shape[0],x:x+values.shape[1]]=values
        originals.append(full)
    result={}
    for x,y in fixed_grid_origins(shape,{'width':CONTRACT_AUDIT_DEFAULT_WIDTH,'height':1120}):
        bg=border[y:y+1120,x:x+1216]
        variants={}
        for v in ([variant] if variant in ('A','B','C') else 'ABC'):
            fg=np.zeros(bg.shape,bool);unknown=np.zeros(bg.shape,bool)
            pool=[(True,True,a) for a in originals] if v=='A' else [
                (quality[g[0]],g[1],a) if raw_geometry else (quality[g],True,a) for g,a in groups.items()]
            for passed,geometry,full in pool:
                local=full[y:y+1120,x:x+1216]&~bg
                good=_v11_component_reference(local,full,x,y,new=new_bc and v!='A')
                if not geometry:good[:]=False
                if v=='C' and passed and c_crop_quality:good=_c_paper_reference(good)
                unknown |= local&~good
                if v!='C' or passed:fg |= good
                else:unknown |= good
            expected=np.zeros(bg.shape,np.uint8);expected[unknown|bg]=255;expected[fg]=1
            variants[v]=expected
        result[x,y]=variants
    return result


def verify_v11_record(root,job,record,plan,border):
    from PIL import Image
    shape=tuple(record['native_shape'])
    if border is None:border=np.zeros(shape,bool)
    raw_geometry=bool(record.get('projection_geometry_policy')) and record['variant']!='A'
    if raw_geometry:
        path=job/'processing/runs/surface/checkpoints/candidate_store'/(record['camera_id']+'.json')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['raw_capture_sha256'],'Raw capture signature differs'
    expected=v11_reference_crops(job,record['camera_id'],shape,plan,border,record['variant'],
        new_bc=bool(record.get('bc_geometry_policy')),raw_geometry=raw_geometry,
        c_crop_quality=bool(record.get('c_crop_quality_policy')))
    counts={}
    for variant,rows in record['tiles'].items():
        if record['variant']!='combined' and variant!=record['variant']:continue
        wanted={xy for xy,masks in expected.items() if np.any(masks[variant]==1)}
        assert {(r['x'],r['y']) for r in rows}==wanted,f'{variant} crop eligibility differs from independent reference'
        for row in rows:
            with Image.open(root/row['files']['masks']) as opened:actual=np.asarray(opened)
            assert np.array_equal(actual,expected[row['x'],row['y']][variant]),f'{variant} differs from independent source mask'
        counts[variant]=len(rows)
    return counts
