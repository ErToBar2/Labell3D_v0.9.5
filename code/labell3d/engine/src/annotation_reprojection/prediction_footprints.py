"""Native pixel footprints on the first visible mesh face.

Dense 5 mm cells approximate area; clipped polygons remain authoritative for
display. This replaces the sparse one-cell-per-pixel-centre representation.
Projection/inverse distortion routines derive from the refined supplement.
"""
import numpy as np
import shapely
from shapely.geometry import Polygon
from .camera import project_world_physical as project_world, camera_ray_directions,world_to_camera,maximum_valid_normalized_radius
from .prediction_surface import CELL_DTYPE
UNIT=Polygon([(0,0),(1,0),(0,1)])

def polygons(geometry):
    if geometry.is_empty:return
    if geometry.geom_type=='Polygon':yield geometry
    elif hasattr(geometry,'geoms'):
        for part in geometry.geoms:yield from polygons(part)

def visible_pixel_polygons(faces,xs,ys):
    """Exact native pixel squares grouped by their first-hit face, with holes."""
    order=np.lexsort((xs,ys,faces));faces=faces[order];xs=xs[order];ys=ys[order]
    if not len(faces):return {}
    starts=np.r_[0,np.flatnonzero((faces[1:]!=faces[:-1])|(ys[1:]!=ys[:-1])|(xs[1:]!=xs[:-1]+1))+1]
    ends=np.r_[starts[1:]-1,len(faces)-1]
    boxes=shapely.box(xs[starts],ys[starts],xs[ends]+1,ys[ends]+1)
    ids=faces[starts];unique,begin,count=np.unique(ids,return_index=True,return_counts=True)
    return {int(f):shapely.union_all(boxes[b:b+n]) for f,b,n in zip(unique,begin,count)}

def from_visible_pixels(mesh,camera,faces,xs,ys,resolutions):
    sources=visible_pixel_polygons(faces,xs,ys)
    shapes,audit=clipped_faces(mesh,list(sources),camera,sources)
    cells=[rasterize_face(f,s,resolutions) for f,s in shapes.items()]
    cells=np.concatenate(cells) if cells else np.empty(0,CELL_DTYPE)
    # Degenerate sub-cell slivers retain their exact polygon for display; no
    # fabricated proxy-face coverage is added to the numerical cell domain.
    return shapes,cells,audit

def write_shapes(path,shapes):
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,faces=np.array(list(shapes),np.uint32),wkb=np.array([shapely.to_wkb(s,hex=True) for s in shapes.values()]))

def read_shapes(path):
    with np.load(path,allow_pickle=False) as a:return {int(f):shapely.from_wkb(w) for f,w in zip(a['faces'],a['wkb'])}

def adaptive_leaves(mesh,face_ids,camera,tolerance=.125,maximum_depth=8):
    faces=np.asarray(face_ids,np.int64)
    parents=np.asarray(mesh.positions[mesh.faces[faces]],np.float64)+mesh.origin_world
    bary=np.broadcast_to(np.eye(3),(len(faces),3,3)).copy()
    templates=np.array([[1/3,1/3,1/3],[.75,.25,0],[.5,.5,0],[.25,.75,0],[0,.75,.25],[0,.5,.5],[0,.25,.75],[.25,0,.75],[.5,0,.5],[.75,0,.25]])
    for level in range(maximum_depth+1):
        vertices=np.einsum('nvi,nij->nvj',bary,parents)
        uv,depth=project_world(vertices.reshape(-1,3),camera);uv=uv.reshape(-1,3,2);depth=depth.reshape(-1,3)
        samples=np.einsum('ki,nij->nkj',templates,vertices)
        actual,sd=project_world(samples.reshape(-1,3),camera);actual=actual.reshape(-1,len(templates),2)
        weights=templates[None,:,:]*depth[:,None,:]
        with np.errstate(invalid='ignore',divide='ignore'):
            approximate=np.einsum('nki,nij->nkj',weights,uv)/weights.sum(2)[:,:,None]
            error=np.linalg.norm(actual-approximate,axis=2).max(1)
        valid=np.isfinite(uv).all((1,2))&(depth.min(1)>1e-8)
        split=(~valid)|(error>tolerance)
        if level==maximum_depth:split[:]=False
        for i in np.flatnonzero(~split&valid):yield int(faces[i]),parents[i],bary[i],uv[i],depth[i]
        if not np.any(split):return
        faces=faces[split];parents=parents[split];bary=bary[split]
        a,b,c=bary[:,0],bary[:,1],bary[:,2];ab=(a+b)/2;bc=(b+c)/2;ca=(c+a)/2
        children=np.stack((np.stack((a,ab,ca),axis=1),np.stack((ab,b,bc),axis=1),np.stack((ca,bc,c),axis=1),np.stack((ab,bc,ca),axis=1)),axis=1)
        bary=children.reshape(-1,3,3);faces=np.repeat(faces,4);parents=np.repeat(parents,4,axis=0)


def inverse_on_face(points,parent,leaf_bary,projected,depth,camera):
    matrix=np.vstack((projected.T,np.ones(3)))
    screen=np.linalg.solve(matrix,np.column_stack((points,np.ones(len(points)))).T).T
    local=screen/depth;local/=local.sum(1)[:,None]
    approximate=local@leaf_bary
    near=world_to_camera(approximate@parent,camera)
    rays=camera_ray_directions(points,camera,initial_undistorted=near[:,:2]/near[:,2,None])
    e1,e2=parent[1]-parent[0],parent[2]-parent[0];normal=np.cross(e1,e2)
    den=rays@normal
    if np.any(np.abs(den)<1e-15):raise ValueError('Grazing source face')
    distance=((parent[0]-camera.center_world)@normal)/den
    world=camera.center_world+distance[:,None]*rays
    basis=np.column_stack((e1,e2));uv=np.linalg.lstsq(basis,(world-parent[0]).T,rcond=None)[0].T
    # A linearized curved mesh edge keeps its bounded edge parameter.
    edge=np.any(np.abs(approximate)<1e-9,axis=1)
    uv[edge]=approximate[edge,1:]
    uv[np.abs(uv)<1e-10]=0;uv[np.abs(uv-1)<1e-10]=1
    return uv


def clipped_faces(mesh,face_ids,camera,source):
    by_face={};roundtrip=0.;rejected=0
    for fid,parent,bary,projected,depth in adaptive_leaves(mesh,face_ids,camera):
        triangle=Polygon(projected)
        if not triangle.is_valid or triangle.area<1e-9:continue
        intersection=shapely.intersection(triangle,source[fid] if isinstance(source,dict) else source)
        for part in polygons(intersection):
            if part.area<1e-9:continue
            rings=[np.asarray(r.coords)[:-1] for r in [part.exterior,*part.interiors]]
            counts=[len(r) for r in rings];points=np.concatenate(rings)
            try:uv=inverse_on_face(points,parent,bary,projected,depth,camera)
            except (np.linalg.LinAlgError,ValueError):
                rejected+=1;continue
            world=parent[0]+uv[:,:1]*(parent[1]-parent[0])+uv[:,1:]*(parent[2]-parent[0])
            back,z=project_world(world,camera)
            error=float(np.linalg.norm(back-points,axis=1).max(initial=0))
            if not np.isfinite(uv).all() or np.any(z<=0):rejected+=1;continue
            # Never accept a folded Brown root outside the physical sensor.
            cp=world_to_camera(world,camera)
            if np.any(np.linalg.norm(cp[:,:2]/cp[:,2,None],axis=1)>maximum_valid_normalized_radius(camera)+1e-9):rejected+=1;continue
            if error>.251:
                raise RuntimeError(f'Face {fid} native-boundary roundtrip {error:.4f}px')
            roundtrip=max(roundtrip,error)
            offsets=np.cumsum([0,*counts]);mapped=[uv[offsets[i]:offsets[i+1]] for i in range(len(counts))]
            shape=Polygon(mapped[0],mapped[1:])
            if not shape.is_valid:shape=shapely.make_valid(shape)
            shape=shapely.intersection(shape,UNIT)
            if not shape.is_empty and shape.area>1e-14:by_face.setdefault(fid,[]).append(shape)
    return {f:shapely.union_all(shapes) for f,shapes in by_face.items()},dict(max_roundtrip_px=roundtrip,rejected_fragments=rejected)


def rasterize_face(fid,geometry,resolutions):
    n=int(resolutions[fid]);bounds=geometry.bounds
    low=np.maximum(0,np.floor(np.asarray(bounds[:2])*n-1).astype(int));high=np.minimum(n-1,np.ceil(np.asarray(bounds[2:])*n+1).astype(int))
    parts=[]
    if np.any(high<low):return np.empty(0,CELL_DTYPE)
    # Bounded row blocks prevent very large source faces from spiking memory.
    for start in range(low[1],high[1]+1,256):
        uu,vv=np.meshgrid(np.arange(low[0],high[0]+1),np.arange(start,min(start+256,high[1]+1)))
        u,v=uu.ravel(),vv.ravel()
        for orientation in (0,1):
            valid=u+v<=n-1-orientation;ou,ov=u[valid],v[valid]
            delta=(1+orientation)/3
            keep=shapely.intersects_xy(geometry,(ou+delta)/n,(ov+delta)/n)
            cells=np.empty(np.count_nonzero(keep),CELL_DTYPE)
            cells['face_id']=fid;cells['u']=ou[keep];cells['v']=ov[keep];cells['orientation']=orientation;cells['resolution']=n
            parts.append(cells)
    return np.unique(np.concatenate(parts)) if parts else np.empty(0,CELL_DTYPE)



def cell_uv(cells):
    u,v,n=(cells[k].astype(float) for k in ('u','v','resolution'))
    xy=np.stack([np.c_[u,v],np.c_[u+1,v],np.c_[u,v+1]],axis=1)
    down=cells['orientation'].astype(bool)
    xy[down]=np.stack([np.c_[u[down]+1,v[down]],np.c_[u[down]+1,v[down]+1],np.c_[u[down],v[down]+1]],axis=1)
    return xy/n[:,None,None]

def cell_shapes(cells):
    cells=np.unique(cells)
    out={}
    if not len(cells):return out
    starts=np.r_[0,np.flatnonzero(np.diff(cells['face_id']))+1,len(cells)]
    for lo,hi in zip(starts[:-1],starts[1:]):
        part=cells[lo:hi];tri=shapely.polygons(cell_uv(part))
        try:
            shape=shapely.coverage_union_all(tri)
            if not shape.is_valid:shape=shapely.union_all(tri)
        except shapely.errors.GEOSException:
            shape=shapely.union_all(tri)
        expected=np.sum(.5/part['resolution'].astype(float)**2)
        if not np.isclose(shape.area,expected,rtol=1e-8,atol=1e-11):raise ValueError('Saved cell union changed area')
        out[int(part['face_id'][0])]=shape
    return out

