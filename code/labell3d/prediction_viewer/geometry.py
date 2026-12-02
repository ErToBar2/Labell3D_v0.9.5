from collections import defaultdict
import numpy as np
import shapely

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

def shape_vertices(shapes,mesh,fallback_cells=None):
    result=[]
    for fid,shape in shapes.items():
        try:
            triangles=shapely.constrained_delaunay_triangles(shape)
            parts=[np.asarray(p.exterior.coords)[:3] for p in polygons(triangles)]
            xy=np.concatenate(parts) if parts else np.empty((0,2))
        except shapely.errors.GEOSException:
            if fallback_cells is None:raise
            # Preserve the exact saved surface when GEOS cannot triangulate a
            # numerically pinched union. Individual cells are already triangles.
            xy=cell_uv(fallback_cells[fallback_cells['face_id']==fid]).reshape(-1,2)
        parent=np.asarray(mesh.positions[mesh.faces[fid]],float)
        result.append(parent[0]+xy[:,:1]*(parent[1]-parent[0])+xy[:,1:]*(parent[2]-parent[0]))
    return np.concatenate(result).astype('<f4') if result else np.empty((0,3),'<f4')

def save_shapes(path,shapes):
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,faces=np.array(list(shapes),np.uint32),wkb=np.array([shapely.to_wkb(s,hex=True) for s in shapes.values()]))

def read_shapes(path):
    with np.load(path,allow_pickle=False) as a:return {int(f):shapely.from_wkb(w) for f,w in zip(a['faces'],a['wkb'])}

def polygons(shape):
    if shape.is_empty:return
    if shape.geom_type=="Polygon":yield shape
    elif hasattr(shape,"geoms"):
        for part in shape.geoms:yield from polygons(part)

def compact(cells, mesh):
    """Losslessly merge adjacent microtriangles on each original mesh face."""
    import shapely
    from annotation_reprojection.prediction_surface import surface_cell_triangles
    if not len(cells):
        return np.empty((0, 3), np.float32)
    cells = np.unique(cells)
    starts = np.r_[0, np.flatnonzero(cells['face_id'][1:] != cells['face_id'][:-1])+1, len(cells)]
    output = []
    for begin, end in zip(starts[:-1], starts[1:]):
        part = cells[begin:end]
        if len(part) < 4:
            output.append(surface_cell_triangles(mesh, part).reshape(-1, 3))
            continue
        n = float(part['resolution'][0])
        u, v = part['u'].astype(float), part['v'].astype(float)
        uv = np.stack((np.column_stack((u, v)), np.column_stack((u+1, v)), np.column_stack((u, v+1))), axis=1)
        down = part['orientation'].astype(bool)
        uv[down] = np.stack((np.column_stack((u[down]+1, v[down])), np.column_stack((u[down]+1, v[down]+1)),
                             np.column_stack((u[down], v[down]+1))), axis=1)
        uv /= n
        try:
            merged = shapely.coverage_union_all(shapely.polygons(uv))
            if not merged.is_valid:
                merged = shapely.union_all(shapely.polygons(uv))
            expected = len(part) * .5 / (n*n)
            if not np.isclose(merged.area, expected, atol=1e-11, rtol=1e-8):
                raise ValueError('UV union area changed')
            triangles = shapely.constrained_delaunay_triangles(merged)
            pieces = [np.asarray(p.exterior.coords)[:3] for p in triangles.geoms if p.geom_type == 'Polygon']
            xy = np.asarray(pieces).reshape(-1, 2)
            parent = np.asarray(mesh.positions[mesh.faces[int(part['face_id'][0])]], np.float64)
            output.append((parent[0]+xy[:, :1]*(parent[1]-parent[0])+xy[:, 1:]*(parent[2]-parent[0])).astype(np.float32))
        except Exception:
            output.append(surface_cell_triangles(mesh, part).reshape(-1, 3))
    return np.concatenate(output)



def boundary_segments(shapes,mesh):
    segments=[];on_mesh=defaultdict(list);endpoints={}
    for fid,geometry in shapes.items():
        parent=np.asarray(mesh.positions[mesh.faces[fid]],np.float64)
        for part in polygons(geometry):
            for ring in [part.exterior,*part.interiors]:
                coords=np.asarray(ring.coords)
                for uv0,uv1 in zip(coords[:-1],coords[1:]):
                    if np.linalg.norm(uv1-uv0)<1e-12:continue
                    edge=None
                    if max(abs(uv0[1]),abs(uv1[1]))<1e-8:edge=(0,1,uv0[0],uv1[0])
                    elif max(abs(uv0[0]),abs(uv1[0]))<1e-8:edge=(0,2,uv0[1],uv1[1])
                    elif max(abs(uv0.sum()-1),abs(uv1.sum()-1))<1e-8:edge=(1,2,uv0[1],uv1[1])
                    if edge is None:
                        uv=np.array([uv0,uv1]);points=parent[0]+uv[:,:1]*(parent[1]-parent[0])+uv[:,1:]*(parent[2]-parent[0]);segments.append(points);continue
                    a,b,t0,t1=edge;ka=tuple(np.round(parent[a],6));kb=tuple(np.round(parent[b],6))
                    if ka>kb:ka,kb=kb,ka;t0,t1=1-t0,1-t1;a,b=b,a
                    key=(ka,kb);endpoints[key]=(parent[a],parent[b]);lo,hi=sorted((round(float(t0),12),round(float(t1),12)))
                    on_mesh[key].append((fid,lo,hi))
    for key,intervals in on_mesh.items():
        values=sorted({v for _,a,b in intervals for v in (a,b)})
        start,end=endpoints[key]
        for a,b in zip(values[:-1],values[1:]):
            midpoint=(a+b)/2;covering={f for f,lo,hi in intervals if lo<midpoint<hi}
            if len(covering)==1 and (b-a)*np.linalg.norm(end-start)>1e-6:segments.append(np.array([start+a*(end-start),start+b*(end-start)]))
    return np.asarray(segments,np.float32).reshape(-1,2,3)


def ribbons(segments):
    if not len(segments):return np.empty((0,14),np.float32)
    values=np.zeros((len(segments),6,14),np.float32)
    values[:,:,0:3]=segments[:,0,None,:];values[:,:,3:6]=segments[:,1,None,:]
    values[:,:,6:9]=segments[:,0,None,:];values[:,:,9:12]=segments[:,1,None,:]
    values[:,:,12:14]=np.array([[0,-1],[0,1],[1,-1],[1,-1],[0,1],[1,1]])
    return values.reshape(-1,14)

