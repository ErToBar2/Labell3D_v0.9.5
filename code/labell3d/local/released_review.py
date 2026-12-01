"""Review the committed numeric C release using its authoritative index."""
from collections import Counter
from pathlib import Path
import csv,json,time
import numpy as np
from PIL import Image
from project import read_json,atomic_json,sha,within
from review_decisions import effective

# Module parameters. Explicit configuration overrides take precedence.
RELEASED_REVIEW_DEFAULT_TRAIN_FRACTION = 0.8



def latest(project):
    datasets=Path(__file__).resolve().parents[3]/'datasets'
    candidates=[]
    for folder in datasets.glob('*'):
        release=folder/'release.json';manifest=folder/'Meta/C_QualityFilter/manifest.json'
        if not release.exists() or not manifest.exists():continue
        progress=folder/'progress.json'
        if not progress.exists() or read_json(progress).get('status')!='complete':continue
        config=read_json(release)
        if any(Path(v['job'] if isinstance(v,dict) else v).parent.parent.resolve()==project.root.resolve() for v in config.get('jobs',{}).values()):
            candidates.append((manifest.stat().st_mtime,folder))
    return max(candidates,key=lambda r:r[0])[1] if candidates else None


class Release:
    def __init__(self,state,path):
        if not state.project:raise ValueError('Open the bridge project first.')
        path=Path(path).expanduser().resolve()
        if path.is_file():path=path.parent
        if (path/'release.json').exists():path=path/'Meta/C_QualityFilter'
        if path.name!='C_QualityFilter' or not (path/'manifest.json').is_file():raise ValueError('Choose a completed A/B/C release or its Meta/C_QualityFilter folder.')
        self.root=path;self.output=path.parent.parent;self.config=read_json(self.output/'release.json')
        self.manifest=read_json(path/'manifest.json')
        if self.manifest.get('status')!='complete':raise ValueError('The C release is incomplete.')
        matches=[(b,Path(v['job'] if isinstance(v,dict) else v).resolve()) for b,v in self.config['jobs'].items()
            if Path(v['job'] if isinstance(v,dict) else v).parent.parent.resolve()==state.project.root.resolve()]
        if len(matches)!=1:raise ValueError('This release does not identify exactly one run for the open bridge.')
        self.bridge,self.job=matches[0]
        if state.processing_job(self.job.name).resolve()!=self.job:raise ValueError('Release belongs to another processing run.')
        self.manifest_sha=sha(path/'manifest.json');index=path/'image_index.csv'
        if sha(index)!=self.manifest['image_index_sha256']:raise ValueError('C image index integrity failed.')
        by_id={r['tile_id']:r for r in self.manifest['tiles'] if r['bridge']==self.bridge}
        self.rows=[]
        with index.open(encoding='utf-8-sig',newline='') as stream:
            for r in csv.DictReader(stream):
                if r['bridge']!=self.bridge:continue
                proof=by_id.pop(r['tile_id'],None)
                if proof is None or proof['numeric_id']!=r['numeric_id'] or proof['role']!=r['split']:raise ValueError('C index and manifest disagree.')
                for kind,column in [('images','image'),('labels','label'),('masks','mask')]:
                    if (self.output/proof['files'][kind]).resolve()!=(self.root/r[column]).resolve():raise ValueError('C artifact paths disagree.')
                groups=json.loads(r['damage_groups'])
                if set(groups)!=set(proof['groups']):raise ValueError('C instance membership disagrees.')
                self.rows.append({**r,'labels':r['label'],'camera_id':r['source_camera_id'],
                    'x':int(r['tile_x']),'y':int(r['tile_y']),'width':int(r['tile_width']),'height':int(r['tile_height']),
                    'ignore_pixels':int(r.get('ignored_pixels',0)),'groups':groups,'proof':proof})
        if by_id:raise ValueError('C image index is missing manifest tiles.')
        self.rows.sort(key=lambda r:int(r['numeric_id']));self.by_id={r['tile_id']:r for r in self.rows}
        self.plan=read_json(self.output/'_audit'/self.bridge/'plan.json')
        self.cameras=sorted({r['camera_id'] for r in self.rows});self.groups=sorted({g for r in self.rows for g in r['groups']})

    def key(self,row):
        # A source crop may occur twice with different train/valid blackouts.
        # Those two released samples need independent human tile decisions.
        return f"{self.job.name}/{row['camera_id']}/tiles/{row['x']}/{row['y']}/{row['split']}"

    def pending_additions(self,state):
        if not hasattr(state.project,'workspace'):return {'cameras':[],'global_':False,'count':0}
        workspace=state.project.root/'workspace.json';stamp=workspace.stat().st_mtime_ns if workspace.exists() else 0
        if getattr(self,'_pending_stamp',None)==stamp:return self._pending
        source=read_json(self.job/'workspace.json');known={r['id']:r for r in source.get('labels',[])}
        def geometry(r):
            s=r.get('source',{})
            return (r.get('classId'),s.get('kind'),s.get('cameraId'),s.get('points') if s.get('kind')=='2d' else r.get('world'))
        changed=[r for r in (state.project.workspace() or {}).get('labels',[]) if r['id'] not in known or geometry(r)!=geometry(known[r['id']])]
        cameras=set();globally=False
        for row in changed:
            s=row.get('source',{})
            if s.get('kind')=='3d':globally=True
            for cid in [s.get('cameraId'),*(p.get('cameraId') for p in row.get('projections',[]))]:
                if cid:cameras.add(str(cid).replace('\\','/').split('/')[-1].rsplit('.',1)[0])
        self._pending_stamp=stamp;self._pending=dict(cameras=sorted(cameras),global_=globally,count=len(changed))
        return self._pending

    def reasons(self,row,reviews,pending=None):
        reasons=[];prefix=self.job.name+'/'+row['camera_id']+'/'
        if reviews.get(prefix+'image')!='accepted':reasons.append('whole_image_unreviewed')
        if reviews.get(self.key(row))!='accepted':reasons.append('tile_unreviewed')
        if any(effective(reviews,self.job.name,g,row['camera_id']) not in ('accepted','rejected') for g in row['groups']):reasons.append('labels_unreviewed')
        if any(k.startswith(prefix) and v=='needs-correction' for k,v in reviews.items()):reasons.append('needs_correction')
        if any(reviews.get(self.job.name+'/'+rid+'/'+stage)=='needs-correction' for gid in row['groups'] for rid in self.plan['groups'][gid].get('members',[]) for stage in ('source','surface')):reasons.append('source_needs_correction')
        if pending and (pending.get('global_') or row['camera_id'] in pending.get('cameras',[])):reasons.append('workspace_annotations_need_processing')
        return reasons

    def summary(self,state):
        reviews=state.project.data.get('reviews',{});run=self.job.name;pending=self.pending_additions(state)
        counts=Counter(reviews.get(self.key(r),'unreviewed') for r in self.rows)
        images=Counter(reviews.get(run+'/'+c+'/image','unreviewed') for c in self.cameras)
        groups=Counter(reviews.get(run+'/groups/'+g,'unreviewed') for g in self.groups)
        splits=Counter(r['split'] for r in self.rows);n=splits['train']+splits['valid']
        return dict(root=str(self.output),dataset=str(self.root),bridge=self.bridge,job=run,total=len(self.rows),
            tiles=dict(counts),images=dict(images),groups=dict(groups),splitCounts=dict(splits),
            ready=sum(not self.reasons(r,reviews,pending) for r in self.rows),pendingWorkspaceAnnotations=pending['count'],
            targetTrainPercent=100*self.config.get('train_fraction',RELEASED_REVIEW_DEFAULT_TRAIN_FRACTION),
            actualTrainPercent=100*splits['train']/n if n else None,
            wholeBridgeRole=self.plan.get('whole_bridge_role'),border=self.plan.get('border_selection'),
            naming='Shared numeric IDs from A/B/C; D retains every surviving ID.',
            splitPolicy='Frozen C ownership and blackouts; percentage changes require a new A/B/C release.')

    def tile(self,state,row,index,count):
        from mask_vectors import vector_layers
        assets={}
        for kind,column in [('images','image'),('masks','mask'),('labels','labels')]:
            path=(self.root/row[column]).resolve()
            if not within(path,self.root):raise ValueError('C asset escapes the selected dataset.')
            if sha(path)!=row['proof']['sha256'][kind]:raise ValueError('Released C artifact changed: '+path.name)
            assets[{'images':'image','masks':'mask','labels':'labels'}[kind]]=state.asset(path)
        with Image.open(self.root/row['mask']) as image:layers=vector_layers(np.asarray(image))
        reviews=state.project.data.get('reviews',{});key=self.key(row)
        return dict(released=True,row={k:v for k,v in row.items() if k!='proof'},assets=assets,
            vectors=layers,labelRows=(self.root/row['labels']).read_text(encoding='utf-8-sig').splitlines(),
            reviewKey=key,review=reviews.get(key,'unreviewed'),index=index,count=count,
            labels=[dict(group=g,decision=effective(reviews,self.job.name,g,row['camera_id'])) for g in row['groups']],
            imageDecision=reviews.get(self.job.name+'/'+row['camera_id']+'/image','unreviewed'),
            blockers=self.reasons(row,reviews,self.pending_additions(state)),job=self.job.name)


def active(state):
    if getattr(state,'release_review',None) is not None:return state.release_review
    if not state.project:return None
    saved=state.project.data.get('reviewRelease');path=saved or latest(state.project)
    if path:
        state.release_review=Release(state,path)
        return state.release_review


def open_release(state,path=None,filters=None):
    release=Release(state,path) if path else active(state)
    if release is None:raise ValueError('No completed numeric C release is linked to this bridge.')
    state.release_review=release;state.project.data['reviewRelease']=str(release.output);state.project.save()
    filters=filters or {};reviews=state.project.data.get('reviews',{})
    rows=release.rows
    if filters.get('group'):rows=[r for r in rows if filters['group'] in r['groups']]
    if filters.get('camera'):rows=[r for r in rows if filters['camera']==r['camera_id']]
    if filters.get('decision') in ('accepted','rejected','unreviewed','needs-correction'):
        rows=[r for r in rows if reviews.get(release.key(r),'unreviewed')==filters['decision']]
    if filters.get('split') in ('train','valid','test'):rows=[r for r in rows if r['split']==filters['split']]
    state.dataset=release.root;state.tiles=rows;state.dataset_released=True
    return dict(count=len(rows),root=str(release.root),released=True,manifest={'stage':'C'},summary=release.summary(state))
