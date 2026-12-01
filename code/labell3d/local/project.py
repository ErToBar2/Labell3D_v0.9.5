"""Local project storage; explicit asset paths, atomic state, immutable processing jobs."""
from __future__ import annotations
import csv,hashlib,json,os,shutil,time,uuid
from pathlib import Path

# Sampling and execution defaults.
PROJECT_PARAM_ATOMIC_JSON_ATTEMPT_ITERATIONS = 8


# Sampling and execution defaults.
PROJECT_PARAM_ATOMIC_JSON_NUMERICAL_CONTROL = 0.8
PROJECT_PARAM_ATOMIC_JSON_NUMERICAL_CONTROL_2 = 0.025


# Module parameters. Explicit configuration overrides take precedence.
PROJECT_ATOMIC_JSON_ATTEMPT_THRESHOLD = 7
PROJECT_ATOMIC_JSON_GETATTR_ERROR_WINERROR_NONE_THRESHOLD = 5
PROJECT_ATOMIC_JSON_GETATTR_ERROR_WINERROR_NONE_THRESHOLD_2 = 32
PROJECT_ATOMIC_JSON_GETATTR_ERROR_WINERROR_NONE_THRESHOLD_3 = 33


IMAGE_SUFFIXES={'.jpg','.jpeg','.png','.webp','.tif','.tiff','.bmp'}
SCHEMA='labell3d.local-project.v1'
def read_json(path):
 from archive_store import read_bytes
 return json.loads(read_bytes(path).decode('utf-8-sig'))
def atomic_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
  for attempt in range(PROJECT_PARAM_ATOMIC_JSON_ATTEMPT_ITERATIONS):
   try:os.replace(tmp,path);break
   except PermissionError as error:
    # Windows readers/scanners may momentarily deny replacement. Keep the old
    # complete JSON visible, retry only transient Windows sharing/access errors.
    if getattr(error,'winerror',None) not in (PROJECT_ATOMIC_JSON_GETATTR_ERROR_WINERROR_NONE_THRESHOLD,PROJECT_ATOMIC_JSON_GETATTR_ERROR_WINERROR_NONE_THRESHOLD_2,PROJECT_ATOMIC_JSON_GETATTR_ERROR_WINERROR_NONE_THRESHOLD_3) or attempt==PROJECT_ATOMIC_JSON_ATTEMPT_THRESHOLD:raise
    time.sleep(min(PROJECT_PARAM_ATOMIC_JSON_NUMERICAL_CONTROL_2*(2**attempt),PROJECT_PARAM_ATOMIC_JSON_NUMERICAL_CONTROL))
 finally:
  try:tmp.unlink(missing_ok=True)
  except OSError:pass
def sha(path):
 h=hashlib.sha256()
 from archive_store import open_file
 with open_file(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def within(path,root):
 try:Path(path).resolve().relative_to(Path(root).resolve());return True
 except ValueError:return False
def key(path):return str(path).replace('\\','/').rstrip('/').casefold()
def remap(path,rules):
 raw=str(path).replace('\\','/')
 for rule in sorted(rules,key=lambda r:len(r['from']),reverse=True):
  a=key(rule['from'])
  if a and (key(raw)==a or key(raw).startswith(a+'/')):return str(rule['to']).replace('\\','/').rstrip('/')+raw[len(a):]
 return raw
def camera_rows(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:
  rows=list(csv.DictReader(f))
 if not rows:raise ValueError('Camera CSV is empty.')
 for row in rows:
  row['#name']=row.get('#name') or row.get('name') or row.get('path','')
  for field in ('skew','k1','k2','k3','k4','t1','t2'):
   if not str(row.get(field,'')).strip():row[field]='0'
 names=[str(r.get('#name',r.get('name',r.get('path','')))).replace('\\','/').split('/')[-1] for r in rows]
 if any(not n for n in names) or len({Path(n).stem.casefold() for n in names})!=len(names):raise ValueError('Camera names must be nonempty and unique, including their filename stems.')
 return rows
def resolve_images(csv_path,image_root=None,rules=()):
 csv_path=Path(csv_path);rows=camera_rows(csv_path);root=Path(image_root) if image_root else None
 files=sorted((p.resolve() for p in root.rglob('*') if p.is_file() and p.suffix.casefold() in IMAGE_SUFFIXES),key=key) if root and root.is_dir() else []
 names={};by_path={key(p):p for p in files}
 for p in files:names.setdefault(p.name.casefold(),[]).append(p)
 bound={};missing=[];ambiguous=[];used=set()
 for row in rows:
  raw=row.get('labell3d_image_binding') or row.get('imagePath') or row.get('path') or row.get('#name') or row.get('name');raw=remap(raw,rules)
  camera_id=Path(str(row.get('#name',row.get('name',raw))).replace('\\','/')).stem
  path=Path(raw);exact=[path] if path.is_absolute() else [csv_path.parent/path]+([root/path] if root else [])
  # A selected image folder is authoritative. Do not probe historical network
  # or removable drives embedded in a camera export before resolving that folder.
  selected=next((by_path[key(os.path.abspath(p))] for p in exact if key(os.path.abspath(p)) in by_path),None)
  if not files and root is None:selected=next((p.resolve() for p in exact if p.is_file()),None)
  if selected is None:
   candidates=names.get(path.name.casefold(),[])
   parts=key(raw).split('/');ranked=[]
   for p in candidates:
    other=key(p).split('/');score=0
    while score<min(len(parts),len(other)) and parts[-1-score]==other[-1-score]:score+=1
    ranked.append((score,p))
   ranked.sort(key=lambda v:(-v[0],key(v[1])))
   if len(ranked)>1 and ranked[0][0]==ranked[1][0]:ambiguous.append(camera_id);continue
   if ranked:selected=ranked[0][1]
  if selected is None:missing.append(camera_id)
  else:bound[camera_id]=str(selected);used.add(key(selected))
 return {'bindings':bound,'missing':missing,'ambiguous':ambiguous,'excluded':[str(p) for p in files if key(p) not in used],'total':len(rows)}
class Project:
 def __new__(cls,folder):
  path=Path(folder).expanduser().resolve()
  if path.is_dir() and not (path/'project.labell3d.json').exists():
   for snapshot in (path/'project-status.labell3d.json', path/'5_projection'/'project-status.labell3d.json'):
    if snapshot.is_file():
     from publication_project import PublicationProject
     return PublicationProject(snapshot)
  if path.is_file() and path.name!='project.labell3d.json':
   from publication_project import PublicationProject
   return PublicationProject(path)
  return super().__new__(cls)
 def __init__(self,folder):
  folder=Path(folder).expanduser().resolve()
  if folder.name=='project.labell3d.json':folder=folder.parent
  self.root=folder;self.file=self.root/'project.labell3d.json'
  from archive_project import prepare
  prepare(self.root)
  if (self.root/'COPY-INCOMPLETE.json').exists():raise ValueError('Project copy is incomplete. Open the original project instead.')
  self.data=read_json(self.file)
  if self.data.get('schema')!=SCHEMA:raise ValueError('This folder is not a Labell3d project.')
  for k,v in self.data['assets'].items():
   if v and not Path(v).is_absolute():self.data['assets'][k]=str((self.root/v).resolve())
  self.relocations=self.root/'asset-relocations.json'
  if self.relocations.is_file():os.environ['LABELL3D_RELOCATIONS']=str(self.relocations)
  else:os.environ.pop('LABELL3D_RELOCATIONS',None)
  self.refresh()
 @classmethod
 def create(cls,folder,assets,name='Untitled project',rules=()):
  root=Path(folder).expanduser().resolve()
  if (root/'project.labell3d.json').exists():raise ValueError('Project already exists. Use Open.')
  if root.exists() and any(root.iterdir()):raise ValueError('Choose a new or empty project folder. Input folders can remain where they are.')
  normalized={}
  for k in ('camera_csv','image_root','mesh_obj','labels_root'):
   value=str(assets.get(k) or '').strip();p=((root/Path(value).expanduser()).resolve() if not Path(value).expanduser().is_absolute() else Path(value).expanduser().resolve()) if value else None
   if p and not p.exists():raise ValueError(f'{k}: path does not exist: {p}')
   normalized[k]=str(p) if p else None
  if not normalized['camera_csv']:raise ValueError('Choose a camera CSV.')
  if not normalized['image_root']:normalized['image_root']=str(Path(normalized['camera_csv']).parent)
  for k in ('image_root','labels_root'):
   if normalized[k] and within(root,normalized[k]):raise ValueError('Keep generated project data outside the selected image and label input folders.')
  camera_rows(normalized['camera_csv'])
  atomic_json(root/'project.labell3d.json',{'schema':SCHEMA,'version':'0.9.5','id':uuid.uuid4().hex,'name':name or root.name,'assets':normalized,'remapping':list(rules),'createdAt':time.time(),'runs':[],'datasets':[],'reviews':{}})
  project=cls(root);project.save();return project
 def update_assets(self,assets):
  next_assets=dict(self.data['assets'])
  for name in ('camera_csv','image_root','mesh_obj','labels_root'):
   value=str(assets.get(name,next_assets.get(name)) or '').strip()
   path=((self.root/Path(value).expanduser()).resolve() if not Path(value).expanduser().is_absolute() else Path(value).expanduser().resolve()) if value else None
   if path and not path.exists():raise ValueError(f'{name}: path does not exist.')
   if name=='camera_csv' and not path:raise ValueError('Choose a camera CSV.')
   if path and name in ('image_root','labels_root') and within(self.root,path):raise ValueError('Keep project outputs outside image and label folders.')
   if path and (path.is_file() if name in ('image_root','labels_root') else path.is_dir()):raise ValueError(f'{name}: choose a '+('folder' if name in ('image_root','labels_root') else 'file'))
   next_assets[name]=str(path) if path else None
  frozen=any((self.root/'jobs').glob('*/job.json')) or bool((self.workspace() or {}).get('labels'))
  if frozen:
   for name in ('camera_csv','mesh_obj'):
    old,new=self.data['assets'].get(name),next_assets.get(name)
    if old!=new and (not old or not new or sha(old)!=sha(new)):raise ValueError('This project contains annotations or processing runs. Use a new project for different geometry or calibration. Identical files can be relinked.')
  camera_rows(next_assets['camera_csv'])
  if self.data['assets'].get('mesh_obj')!=next_assets.get('mesh_obj'):
   self.data.pop('assetCompanions',None);self.data.pop('modelLogicalPaths',None)
  self.data['assets']=next_assets
  self.refresh();self.save()
 def write_launcher(self):
  # Both UI and headless projects receive entry points, even without export.
  from launchers import write_project_launchers
  write_project_launchers(self.root)
 def save(self):
  state=json.loads(json.dumps(self.data))
  for name,value in state['assets'].items():
   if not value:continue
   try:state['assets'][name]=Path(os.path.relpath(value,self.root)).as_posix()
   except ValueError:state['assets'][name]=value
  atomic_json(self.file,state);self.write_launcher()
 def refresh(self):
  a=self.data['assets'];self.report=resolve_images(a['camera_csv'],a.get('image_root'),self.data.get('remapping',[]));return self.report
 def workspace(self):
  p=self.root/'workspace.json';return read_json(p) if p.exists() else None
 def save_workspace(self,value):
  if value.get('schema')!='labell3d.project.v1':raise ValueError('Unsupported annotation state.')
  atomic_json(self.root/'workspace.json',value)
 def companions(self):
  mesh=self.data['assets'].get('mesh_obj')
  if not mesh:return []
  # Only the explicitly selected model directory. Relative MTL references may
  # select siblings; texture paths are resolved from those MTL files below.
  if self.data.get('assetCompanions'):return [(self.root/p).resolve() for p in self.data['assetCompanions']]
  root=Path(mesh).parent;result=[Path(mesh)]
  import mmap,shlex
  # Survey OBJs exceed 1 GB. Decoding every vertex/face line on each project
  # request makes opening time out. Search their byte buffer for the few MTL
  # declarations, and retain only those declarations while this OBJ is unchanged.
  info=Path(mesh).stat();signature=(str(Path(mesh).resolve()),info.st_size,info.st_mtime_ns)
  cached=getattr(self,'_material_references',None)
  if cached and cached[0]==signature:values=cached[1]
  else:
   values=[]
   if info.st_size:
    with Path(mesh).open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as buffer:
     start=3 if buffer[:3]==b'\xef\xbb\xbf' else 0
     while start>=0:
      if buffer[start:start+7] in (b'mtllib ',b'mtllib\t'):
       end=buffer.find(b'\n',start)
       values.append(buffer[start+7:end if end>=0 else len(buffer)].decode('utf-8-sig',errors='replace').strip())
      next_line=buffer.find(b'\nmtllib',start)
      start=next_line+1 if next_line>=0 else -1
   self._material_references=(signature,values)
  refs=[]
  for value in values:
   literal=root/value
   refs.extend([literal] if literal.is_file() else [root/v for v in shlex.split(value.replace('\\','/'))])
  for mtl in refs:
   if not mtl.is_file():continue
   result.append(mtl.resolve())
   for line in mtl.read_text(encoding='utf-8-sig',errors='replace').splitlines():
    if line.strip().startswith('map_Kd '):
     value=line.strip()[7:].strip().strip('"');candidate=mtl.parent/value
     if not candidate.is_file():
      parts=shlex.split(value.replace('\\','/'));candidate=mtl.parent/(parts[-1] if parts else '')
     if candidate.is_file():result.append(candidate.resolve())
  return list(dict.fromkeys(result))
 def portable(self,destination,progress=lambda *a:None):
  dest=Path(destination).resolve()
  if within(dest,self.root) or within(self.root,dest):raise ValueError('Portable copy must be outside the current project.')
  if dest.exists() and any(dest.iterdir()):raise ValueError('Portable destination must be empty.')
  dest.mkdir(parents=True,exist_ok=True);state=json.loads(json.dumps(self.data));assets=state['assets'];copies=[]
  # Copy the complete project (all runs/checkpoints/exports/reviews), followed by
  # the exact input assets. A failed copy remains marked incomplete.
  atomic_json(dest/'COPY-INCOMPLETE.json',{'source':str(self.root),'time':time.time()})
  for p in self.root.rglob('*'):
   if p.is_file() and p.name not in ('project.labell3d.json','COPY-INCOMPLETE.json') and not p.name.endswith('.tmp'):copies.append((p,dest/p.relative_to(self.root)))
  inputs=dest/'assets';bindings={};camera_dest=inputs/'cameras.csv'
  rows=camera_rows(assets['camera_csv'])
  for i,row in enumerate(rows):
   cam=Path(str(row.get('#name',row.get('name',''))).replace('\\','/')).stem
   src=self.report['bindings'].get(cam)
   if src:
    source=Path(src);target=inputs/'images'/f'{i:07d}_{source.name}';copies.append((source,target));bindings[cam]=target
    row['imagePath']=str(target.relative_to(dest))
    if 'labell3d_image_binding' in row:row['labell3d_image_binding']=str(target.relative_to(dest))
  model=assets.get('mesh_obj');model_dest=None
  companion_targets=[]
  if model:
   companions=self.companions()
   try:common=Path(os.path.commonpath([str(p.parent) for p in companions]))
   except ValueError:common=None
   state['modelLogicalPaths']={}
   for source in companions:
    relative=source.relative_to(common) if common else Path(source.drive.replace(':','') or 'root').joinpath(*source.parts[1:])
    target=inputs/'model'/relative;copies.append((source,target));companion_targets.append(target.relative_to(dest).as_posix())
    logical=self.data.get('modelLogicalPaths',{}).get(source.relative_to(self.root).as_posix(),str(source)) if within(source,self.root) else str(source)
    state['modelLogicalPaths'][target.relative_to(dest).as_posix()]=logical
    if source==Path(model):model_dest=target
   state['assetCompanions']=companion_targets
  if assets.get('labels_root'):
   for source in Path(assets['labels_root']).rglob('*'):
    if source.is_file():copies.append((source,inputs/'original-labels'/source.relative_to(assets['labels_root'])))
  relocations=[{'from':str(self.root),'to':'.'}]
  checks=[]
  for i,(source,target) in enumerate(copies):
   target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);digest=sha(source)
   if sha(target)!=digest:raise OSError(f'Copy verification failed: {source}')
   relocations.append({'from':str(source),'to':target.relative_to(dest).as_posix()})
   checks.append({'path':target.relative_to(dest).as_posix(),'sha256':digest,'bytes':target.stat().st_size});progress(i+1,len(copies))
  camera_dest.parent.mkdir(parents=True,exist_ok=True)
  with camera_dest.open('w',encoding='utf-8',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
  assets.update(camera_csv=camera_dest.relative_to(dest).as_posix(),image_root='assets/images',mesh_obj=model_dest.relative_to(dest).as_posix() if model_dest else None,labels_root='assets/original-labels' if assets.get('labels_root') else None)
  # Relative camera paths are resolved relative to the CSV directory.
  for row in rows:
   if row.get('imagePath','').startswith('assets/'):row['imagePath']=row['imagePath'][7:]
   if row.get('labell3d_image_binding','').startswith('assets/'):row['labell3d_image_binding']=row['labell3d_image_binding'][7:]
  with camera_dest.open('w',encoding='utf-8',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
  atomic_json(dest/'asset-relocations.json',{'schema':'labell3d.asset-relocations.v1','rules':relocations})
  # A group-quality cache is content-verified against its originating job, but
  # its signature includes absolute job paths. Rebind only validated pointers
  # when making a portable copy; immutable masks and revision folders stay intact.
  from group_quality import active as active_group_quality,signature as group_quality_signature
  for pointer in dest.glob('jobs/*/group-quality.json'):
   origin=self.root/'jobs'/pointer.parent.name
   value=read_json(pointer)
   if value.get('policy')!='physical-group-quality-v2':continue
   verified=active_group_quality(origin)
   if not verified or verified['signature']!=value['signature']:raise ValueError('Cannot relocate unverified group quality.')
   value['relocatedFromSignature']=value['signature'];value['signature']=group_quality_signature(pointer.parent)
   atomic_json(pointer,value)
   standard=pointer.parent/'standard-quality.json'
   if standard.exists():
    document=read_json(standard);document['groupSignature']=value['signature'];atomic_json(standard,document)
  state['remapping']=[];state['portableFrom']=self.data['id'];atomic_json(dest/'project.labell3d.json',state)
  from launchers import write_project_launchers
  write_project_launchers(dest)
  checks=[{'path':p.relative_to(dest).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size} for p in dest.rglob('*') if p.is_file() and p.name not in ('COPY-INCOMPLETE.json','portable-manifest.json')]
  atomic_json(dest/'portable-manifest.json',{'schema':'labell3d.portable.v1','files':checks,'source':str(self.root)})
  (dest/'COPY-INCOMPLETE.json').unlink();return str(dest)


def compatible_review_run(root, workspace, runs):
 """Recover the old startDraft exit only for unchanged processing inputs + additions.

 Explicit exits without additions, geometry/class edits, deletions, mesh changes
 and calibration changes remain editable-only. No files are changed here.
 """
 if not workspace or (workspace.get('localView') or {}).get('run'):return None
 labels={label['id']:label for label in workspace.get('labels',[])}
 if not any(label.get('source',{}).get('kind')=='3d' for label in labels.values()):return None
 def geometry(label):
  source=label.get('source',{});kind=source.get('kind')
  value={'classId':label.get('classId'),'kind':kind}
  if kind=='2d':
   points=source.get('points');points=points[:-1] if points and len(points)>3 and points[0]==points[-1] else points
   value.update(cameraId=source.get('cameraId'),points=points)
  else:value.update(view=source.get('view'),pixelPoints=source.get('pixelPoints'),world=label.get('world'))
  return value
 def calibration(state):
  keys=('width','height','center','r','fx','fy','cx','cy','skew','k1','k2','k3','k4','t1','t2')
  return {str(c['id']):{key:c.get(key,0) for key in keys} for c in state.get('cameras',[])}
 for run in reversed(runs):
  if not run.get('result'):continue
  job=Path(root)/'jobs'/run['id'];snapshot=job/'workspace.json'
  if not snapshot.exists() or read_json(job/'job.json').get('operation')=='dataset':continue
  original=read_json(snapshot);prior={label['id']:label for label in original.get('labels',[])}
  if not prior or not set(prior)<set(labels):continue
  additions=set(labels)-set(prior)
  if not any(labels[key].get('source',{}).get('kind')=='3d' for key in additions):continue
  fingerprint=(original.get('mesh') or {}).get('sha256')
  # CLI-created historical jobs did not always contain a viewer mesh fingerprint.
  # An explicitly recorded prior review context can restore that UI association;
  # it is not a new claim about the scientific run's input provenance.
  context=job/'review-display/reviewer-context.json'
  if not fingerprint and context.exists():
   prior_context=read_json(context)
   if prior_context.get('jobWorkspaceSHA256')==sha(snapshot):fingerprint=prior_context.get('mesh',{}).get('sha256')
  if not fingerprint or fingerprint!=(workspace.get('mesh') or {}).get('sha256'):continue
  if calibration(original)!=calibration(workspace):continue
  if all(geometry(label)==geometry(labels[key]) for key,label in prior.items()):return run['id']
 return None
