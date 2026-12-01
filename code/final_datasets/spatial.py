"""Length-based split and native surface guards, independent of label quality."""
import collections
import csv
import itertools
import math
from pathlib import Path

import cv2
import numpy as np

from . import ROOT
from project import read_json, atomic_json, sha
from stages.metrics_impl.native_surface_guard import load_bridge, freeze_face_roles, polygon_mask
from annotation_reprojection.surface_split import protect_group_footprints

# Module parameters. Explicit configuration overrides take precedence.
SPATIAL_DEFAULT_FRACTION = 0.25
SPATIAL_DEFAULT_CONTEXT_M = 2.0
SPATIAL_DEFAULT_REVERSE = False
SPATIAL_DEFAULT_HALO_PX = 64
SPATIAL_GEOMETRY_ASSIGNMENT_LEN_LOCATED_THRESHOLD = 2
SPATIAL_IDENTITY_EDGES_NP_LINALG_NORM_NP_MAXIMUM_0_NP_MAXIMUM_AA_0_BB_1_BB_0_AA_1_THRESHOLD = 0.25
SPATIAL_DEFAULT_OVERLAP_AREA_M2 = 0
SPATIAL_NATIVE_GUARD_SURFACE_THRESHOLD = 2
SPATIAL_BUILD_PLAN_ROLES_FACEIDS_THRESHOLD = 2
SPATIAL_DEFAULT_AREA_PX = 0
SPATIAL_ORIGINAL_TILE_FORBIDDEN_FORBIDDEN_SETTING = 2



class UnionFind:
    def __init__(self, keys):
        self.parents = {k: k for k in keys}

    def root(self, k):
        while self.parents[k] != k:
            self.parents[k] = self.parents[self.parents[k]]
            k = self.parents[k]
        return k

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)

    def groups(self):
        out = collections.defaultdict(list)
        for k in self.parents:
            out[self.root(k)].append(k)
        return {k: sorted(v) for k, v in sorted(out.items())}


def coordinate_bounds(bounds, axis, origin):
    values = (np.array(list(itertools.product(*zip(*bounds)))) - origin) @ axis
    return float(values.min()), float(values.max())


def geometry_assignment(groups, edges, vertices_world, fraction=SPATIAL_DEFAULT_FRACTION, context_m=SPATIAL_DEFAULT_CONTEXT_M, reverse=SPATIAL_DEFAULT_REVERSE):
    """The denominator is reconstructed bridge length, never annotation count."""
    groups = {g['group_id']: dict(g) for g in groups}
    located = [g for g in groups.values() if g['location_bounds_world'] is not None]
    if len(located) < SPATIAL_GEOMETRY_ASSIGNMENT_LEN_LOCATED_THRESHOLD:
        raise ValueError('Mixed split requires at least two located groups')
    sample = vertices_world[::max(1, len(vertices_world)//100000)]
    origin = np.median(sample, axis=0)
    _, _, v = np.linalg.svd(sample[:, :2]-origin[:2], full_matrices=False)
    axis = np.r_[v[0], 0.]
    early = sorted(located, key=lambda g: (min(g['source_cameras']), g['group_id']))[:max(1, math.ceil(.1*len(located)))]
    if np.median([(np.mean(g['location_bounds_world'], axis=0)-origin) @ axis for g in early]) > 0:
        axis = -axis
    if reverse:
        axis = -axis
    lo, hi = math.inf, -math.inf
    for begin in range(0, len(vertices_world), 200000):
        s = (vertices_world[begin:begin+200000]-origin) @ axis
        lo, hi = min(lo, float(s.min())), max(hi, float(s.max()))
    cutoff = lo + fraction*(hi-lo)
    uf = UnionFind(groups)
    for edge in edges:
        uf.join(edge['a'], edge['b'])
    for g in groups.values():
        if g['location_bounds_world'] is None:
            g.update(role='valid', assignment_reason='unlocated; validation only')
        else:
            g['axis_min_m'], g['axis_max_m'] = coordinate_bounds(g['location_bounds_world'], axis, origin)
            g.update(role='valid' if g['axis_min_m'] <= cutoff+context_m else 'train',
                     assignment_reason='length boundary with conservative context guard')
    for family, members in uf.groups().items():
        valid = any(groups[g]['role'] == 'valid' for g in members)
        for gid in members:
            groups[gid]['split_family'] = family
            if valid:
                groups[gid]['role'] = 'valid'
    return dict(origin_world=origin.tolist(), axis=axis.tolist(), axis_min_m=lo, axis_max_m=hi,
                reconstructed_length_m=hi-lo, cutoff_m=cutoff, context_m=context_m,
                target_fraction=fraction, target_denominator='reconstructed mesh length along horizontal principal axis',
                axis_orientation='earliest 10% of source-photo IDs at start' if not reverse else 'reversed source-photo direction',
                groups=groups, families=uf.groups(), identity_edges=edges)


def identity_edges(job, groups, native):
    aliases = {rid:g['group_id'] for g in groups for rid in g['members']}
    edges, faces = {}, collections.defaultdict(set)
    def link(a, b, reason):
        a, b = aliases.get(a, a), aliases.get(b, b)
        if a == b:
            return
        if a not in {g['group_id'] for g in groups} or b not in {g['group_id'] for g in groups}:
            raise ValueError('Unknown identity owner')
        edges.setdefault(tuple(sorted((a,b))), set()).add(reason)
    for rid, row in native.items():
        for face in row['native_mesh_face_ids']:
            faces[face].add(rid)
    for ids in faces.values():
        for a, b in itertools.combinations(sorted(ids), 2):
            link(a,b,'shared native original mesh face')
    grouping = read_json(job/'processing/runs/surface/labell3d_clean_surface_overlap_groups.json')
    for members in grouping.get('leakage_families', {}).values():
        for a,b in zip(members,members[1:]):
            link(a,b,'saved conservative leakage family')
    for r in grouping.get('relations', []):
        if r.get('overlap_area_m2', SPATIAL_DEFAULT_OVERLAP_AREA_M2) > 0:
            link(r['first_region_id'], r['second_region_id'], 'positive surface overlap')
    located = [g for g in groups if g['location_bounds_world'] is not None]
    for a,b in itertools.combinations(located,2):
        aa,bb = np.asarray(a['location_bounds_world']),np.asarray(b['location_bounds_world'])
        if np.linalg.norm(np.maximum(0,np.maximum(aa[0]-bb[1],bb[0]-aa[1]))) <= SPATIAL_IDENTITY_EDGES_NP_LINALG_NORM_NP_MAXIMUM_0_NP_MAXIMUM_AA_0_BB_1_BB_0_AA_1_THRESHOLD:
            link(a['group_id'],b['group_id'],'bounds within 0.25m')
    # Multi-owner footprints must never be split, even when grouping declined a merge.
    for path in (job/'processing/runs/surface/checkpoints/candidate_store').glob('*.json'):
        for c in read_json(path)['payload'].get('candidates',[]):
            owners = c.get('semantic_owner_region_ids') or [c['region_id']]
            for a,b in zip(owners,owners[1:]):
                link(a,b,'shared captured footprint')
    return [dict(a=a,b=b,reasons=sorted(v)) for (a,b),v in sorted(edges.items())]


def build_plan(bridge, job, destination, reverse=SPATIAL_DEFAULT_REVERSE, fraction=SPATIAL_DEFAULT_FRACTION, context_m=SPATIAL_DEFAULT_CONTEXT_M):
    from review_groups import identity_groups
    metrics = job/'metrics/complete'
    groups = read_json(metrics/'groups.json')
    current = identity_groups(job)
    if {g['group_id']:sorted(g['members']) for g in groups} != {g:sorted(v) for g,v in current.items()}:
        raise RuntimeError('Refresh complete metrics after identity changes before final export')
    mesh, cameras, sources = load_bridge(job)
    native = read_json(metrics/'native-original-support/inventory.json')
    assert set(native) == {rid for g in groups for rid in g['members']}
    if bridge in ('BR-04','BR-05'):
        role = 'valid' if bridge == 'BR-04' else 'test'
        plan = dict(whole_bridge_role=role, groups={g['group_id']:{**g,'role':role,'split_family':g['group_id']} for g in groups})
        roles = None
    else:
        edges = identity_edges(job, groups, native)
        world = np.asarray(mesh.positions,np.float64)+mesh.origin_world
        plan = geometry_assignment(groups,edges,world,fraction=fraction,context_m=context_m,reverse=reverse)
        del world
        roles = freeze_face_roles(mesh,plan,native)
        destination.mkdir(parents=True,exist_ok=True)
        rolefile = destination/'face-roles.npy'
        np.save(rolefile,roles)
        plan.update(face_roles_path=str(rolefile.resolve()),face_roles_sha256=sha(rolefile))
        for rid,row in native.items():
            gid = next(g for g,v in current.items() if rid in v)
            faceids = np.asarray(row['native_mesh_face_ids'],int)
            assert np.all(roles[faceids] == (1 if plan['groups'][gid]['role']=='train' else SPATIAL_BUILD_PLAN_ROLES_FACEIDS_THRESHOLD))
    plan.update(bridge=bridge, job_folder=str(job.resolve()), group_counts=dict(collections.Counter(g['role'] for g in plan['groups'].values())),
                unregistered_annotations=read_json(metrics/'unregistered_2d_labels.json'))
    atomic_json(destination/'plan.json',plan)
    return plan,mesh,cameras,sources,roles


def frame_roles(job, plan):
    evidence = collections.defaultdict(collections.Counter)
    originals = collections.defaultdict(set)
    with (job/'metrics/complete/observations.jsonl').open(encoding='utf-8') as f:
        for line in f:
            import json
            r=json.loads(line); cid=r['camera_id']
            if r['stage']=='original_manual':
                originals[cid].update(plan['groups'][g]['role'] for g in r.get('group_ids',[]))
                area=r['metrics']['area_px']
            elif r['stage']=='all_captured_projections':
                area=r['metrics'].get('physical_image',{}).get('area_px',SPATIAL_DEFAULT_AREA_PX)
            else:
                continue
            for role in {plan['groups'][g]['role'] for g in r.get('group_ids',[])}:
                evidence[cid][role]+=area
    with (job/'metrics/complete/cameras.csv').open(encoding='utf-8-sig',newline='') as f:
        frames=list(csv.DictReader(f))
    # Collapse byte-identical duplicate camera registrations first. A retained
    # photograph may have one copy per split if it observes damage from both.
    byhash=collections.defaultdict(list)
    for r in frames:
        byhash[r['image_sha256']].append(r)
    expanded=[]
    for rows in byhash.values():
        ordered=sorted(rows,key=lambda r:(-sum(evidence[r['camera_id']].values()),r['camera_id']))
        row=ordered[0];cid=row['camera_id']
        roles=[plan['whole_bridge_role']] if plan.get('whole_bridge_role') else [r for r in ('train','valid') if evidence[cid][r]>0 or r in originals[cid]]
        for role in roles or ['unused']:
            expanded.append(dict(row,role=role,unit_id=cid+'__'+role))
        for duplicate in ordered[1:]:
            expanded.append(dict(duplicate,role='unused',unit_id=duplicate['camera_id']+'__unused',
                exclusion='duplicate photograph',retained_camera=cid))
    return expanded


def native_guard(ids, roles, plan, camera, sources, candidates):
    """At native resolution exclude foreign faces, damage footprints and 64px halo."""
    role=camera['role']; wanted=1 if role=='train' else 2
    lookup=np.r_[0,roles]; surface=lookup[ids]; keep=surface==wanted
    aliases={rid:g for g,v in plan['groups'].items() for rid in v['members']}
    if role=='valid':
        for label in sources:
            if plan['groups'][aliases[label['region_id']]]['role']=='valid':
                mask=polygon_mask(label,ids.shape)
                assert not np.any(mask&(surface==1))
                keep|=mask
    guards=protect_group_footprints({role:keep},candidates,
        [{'region_id':s['region_id'],'vertices':s['pixel_vertices']} for s in sources],plan['groups'],aliases,halo_px=64)
    opposite=(surface==(SPATIAL_NATIVE_GUARD_SURFACE_THRESHOLD if role=='train' else 1)).astype(np.uint8)
    keep[cv2.dilate(opposite,np.ones((129,129),np.uint8))>0]=False
    for g in guards:
        x0,y0,x1,y1=g['box']; assert not keep[y0:y1,x0:x1].any()
    faces=np.unique(ids[keep&(ids>0)])-1
    assert np.all((roles[faces]==wanted)|((role=='valid')&(roles[faces]==0)))
    return keep,faces,guards


def original_tile_forbidden(ids, roles, role, footprint_guards, halo_px=SPATIAL_DEFAULT_HALO_PX):
    """Blackout mask for foreign/ambiguous bridge surfaces and damage footprints.

    Pixels without a mesh hit (sky, water, surroundings) retain original RGB.
    A known but unassigned mesh face is conservatively blacked out in both copies.
    This guards reconstructed surfaces; unseen geometry cannot be certified.
    """
    wanted=1 if role=='train' else 2
    surface=np.r_[0,roles][ids]
    foreign=(ids>0)&(surface!=wanted)
    forbidden=cv2.dilate(foreign.astype(np.uint8),
        np.ones((SPATIAL_ORIGINAL_TILE_FORBIDDEN_FORBIDDEN_SETTING*halo_px+1,SPATIAL_ORIGINAL_TILE_FORBIDDEN_FORBIDDEN_SETTING*halo_px+1),np.uint8)).astype(bool)
    for guard in footprint_guards:
        x0,y0,x1,y1=guard['box']
        forbidden[y0:y1,x0:x1]=True
    return forbidden


def exported_faces(ids, roles, role, record,blackout=None):
    """Inventory surfaces visible in the actual RGB crops, including background."""
    wanted=1 if role=='train' else 2
    crops={(r['x'],r['y'],r['width'],r['height']) for rows in record['tiles'].values() for r in rows}
    found=[]
    for x,y,width,height in crops:
        pixels=ids[y:y+height,x:x+width]
        if blackout is not None:pixels=pixels[~blackout[y:y+height,x:x+width]]
        values=np.unique(pixels)
        found.append(values[values>0]-1)
    faces=np.unique(np.concatenate(found)) if found else np.array([],dtype=np.uint32)
    if not np.all(roles[faces]==wanted):
        raise RuntimeError('An original RGB crop exposes a foreign or ambiguous split surface')
    return faces
