"""Loopback-only Labell3d server. Read access is restricted to selected assets."""
from __future__ import annotations
import argparse,csv,hashlib,json,mimetypes,os,re,secrets,subprocess,sys,threading,time,urllib.parse,webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from project import Project,atomic_json,read_json,sha,within,compatible_review_run
from loopback import read_service_status
from archive_store import exists as asset_exists,stat as asset_stat,open_file as asset_open
from dataset_variants import selected_variants,require_reviewed_export

# Sampling and execution defaults.
SERVER_PARAM_PROCESSING_JOB_ITERATIONS = 10
SERVER_PARAM_STATUS_INTEGER_LIMIT = 48000
SERVER_PARAM_SEND_FILE_INTEGER_LIMIT = 1024


# Sampling and execution defaults.
SERVER_PARAM_EXPORT_DATASETVARIANT = 'dataset'
SERVER_PARAM_DO_POST_VARIANT = 'C'
SERVER_PARAM_DO_POST_POLICY = 'foreground-evidence-v1'


# Module parameters. Explicit configuration overrides take precedence.
SERVER_DEFAULT_MUTATION = False
SERVER_DEFAULT_STATUS = 200
SERVER_DEFAULT_QUEUE = False
SERVER_ADOPT_WORKER_ABS_PROCESS_CREATE_TIME_RECORD_CREATEDAT_THRESHOLD = 0.1
SERVER_DO_POST_0_THRESHOLD = 65536
SERVER_DO_POST_0_THRESHOLD_2 = 1024
SERVER_DO_POST_0_THRESHOLD_3 = 256

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine/src'));os.environ['ANNOTATION_REPROJECTION_ROOT']=str(ROOT/'engine')
sys.path.insert(0,str(ROOT.parent))
def runtime_fingerprint():
 files=[*sorted((ROOT/'local').rglob('*.py')),*sorted(ROOT.glob('*.js')),ROOT/'index.html',ROOT/'style.css',ROOT/'benchmark3d.py',ROOT/'prediction_viewer/scoring.py']
 return hashlib.sha256(json.dumps({p.relative_to(ROOT).as_posix():sha(p) for p in files},sort_keys=True).encode()).hexdigest()

class AdoptedWorker:
 def __init__(self,process):self.process=process;self.pid=process.pid
 def poll(self):
  import psutil
  try:return None if self.process.is_running() and self.process.status()!=psutil.STATUS_ZOMBIE else 0
  except psutil.Error:return 0
 def terminate(self):self.process.terminate()
 def wait(self,timeout=None):return self.process.wait(timeout=timeout)

class State:
 def __init__(self):self.token=secrets.token_urlsafe(32);self.implementation=runtime_fingerprint();self.project=None;self.files={};self.process=None;self.active_job=None;self.dataset=None;self.tiles=[];self.lock=threading.RLock();self.release_review=None;self.dataset_released=False;self.released_export={'status':'idle'}
 def asset(self,path):
  path=Path(path).resolve();info=asset_stat(path);identifier=hashlib.sha256(str(path).encode()).hexdigest();self.files[identifier]=path
  return {'id':identifier,'name':path.name,'path':str(path),'size':info.st_size,'lastModified':int(info.st_mtime*1000),'url':f'/asset/{identifier}?token={self.token}'}
 def describe(self):
  p=self.project
  if not p:return {'project':None}
  if getattr(p,'publication',False):return p.describe(self)
  report=p.refresh();a=p.data['assets'];runs=[]
  for path in sorted((p.root/'jobs').glob('*/job.json')):
   folder=path.parent;status=read_json(folder/'status.json') if (folder/'status.json').exists() else {'status':'interrupted','stage':'Interrupted','percent':0}
   if status['status']=='running' and folder!=self.active_job:status={**status,'status':'interrupted'}
   runs.append({'id':folder.name,**status,'result':read_json(folder/'result.json') if (folder/'result.json').exists() else None})
  workspace=p.workspace()
  return {'project':{'folder':str(p.root),**p.data},'workspace':workspace,'resumeReviewRun':compatible_review_run(p.root,workspace,runs),'report':report,'camera':self.asset(a['camera_csv']),'model':[{**self.asset(path),'logicalPath':p.data.get('modelLogicalPaths',{}).get(path.relative_to(p.root).as_posix(),str(path)) if within(path,p.root) else str(path)} for path in p.companions()], 'images':{cid:self.asset(path) for cid,path in report['bindings'].items()},'runs':runs}
 def publication_snapshot(self,identifier):
  if not self.project:raise ValueError('Open a project first.')
  if getattr(self.project,'publication',False):
   self.project.save();return {'status':'complete','path':str(self.project.file)}
  if getattr(self,'snapshot_export',{}).get('status')=='running':return self.snapshot_export
  self.adopt_worker()
  if self.process and self.process.poll() is None:raise ValueError('Wait for processing to finish before exporting saved label state.')
  job=self.processing_job(identifier);project=self.project
  self.snapshot_export={'status':'running','stage':'Read saved label state'}
  def work():
   from publication_export import build
   def progress(value):self.snapshot_export={'status':'running',**value}
   try:self.snapshot_export={'status':'complete',**build(project,job.name,progress=progress)}
   except Exception as error:self.snapshot_export={'status':'failed','error':str(error)}
  threading.Thread(target=work,daemon=True,name='publication-project-export').start()
  return self.snapshot_export
 def job(self,identifier):
  if not self.project or not re.fullmatch(r'[A-Za-z0-9_-]+',identifier):raise ValueError('Invalid job.')
  folder=self.project.root/'jobs'/identifier
  if not (folder/'job.json').exists():raise ValueError('Job not found.')
  return folder
 def processing_job(self,identifier):
  for _ in range(SERVER_PARAM_PROCESSING_JOB_ITERATIONS):
   job=self.job(identifier);spec=read_json(job/'job.json')
   if spec.get('operation') not in ('dataset','dataset-delivery','publication-dataset'):return job
   identifier=spec['parent']
  raise ValueError('Invalid processing run reference.')
 def export(self,identifier,options):
  self.adopt_worker()
  parent=self.processing_job(identifier)
  source_options=read_json(parent/'job.json').get('options',{})
  if source_options.get('source') in ('prediction','predictions'):raise ValueError('Model predictions are inspection outputs. They cannot be exported as authored A/B/C supervision.')
  if self.project and (self.project.root/'PROCESSING-PAUSED.json').exists():raise ValueError('Processing is explicitly paused for this project. Review and saved results remain available.')
  if options.get('exportDialog'):
   from dataset_export import create
   return create(self,identifier,options)
  if not re.fullmatch(r'all|[1-9][0-9]{0,4}',str(options.get('targets',''))) or not isinstance(options.get('quality'),bool):raise ValueError('Choose 1–99999 targets or all, and a quality option.')
  selected_variants(options)
  queued=options.get('queue',SERVER_DEFAULT_QUEUE)
  if not isinstance(queued,bool):raise ValueError('Queue must be true or false.')
  running=self.process and self.process.poll() is None
  if running and not queued:raise ValueError('A job is already running. Select Queue export to run afterwards.')
  rejected=options.get('rejectedPixels','ignore_255')
  if rejected!='ignore_255':raise ValueError('Choose a valid rejected-projection pixel policy.')
  parent=self.processing_job(identifier)
  if not (parent/'result.json').exists() and not (queued and parent==self.active_job):raise ValueError('Choose a completed processing run, or queue after the current processing run.')
  export_options={'targets':options['targets'],'quality':bool(options['quality']),'rejectedPixels':rejected}
  if options.get('datasetVariant') is not None:export_options['datasetVariant']=options['datasetVariant']
  if 'D' in selected_variants(options):
   export_options['reviewSnapshot']={'processingJob':parent.name,'reviews':dict(self.project.data.get('reviews',{})),'capturedAt':time.time()}
   from review_revision import snapshot,status
   if status(parent).get('status')=='running':raise ValueError('Wait for geometry recalculation before exporting D.')
   export_options['geometrySnapshot']=snapshot(parent)
   from view_review import snapshot as view_snapshot
   export_options['viewSnapshot']=view_snapshot(parent)
   export_options['reviewRejectedLabels']=options.get('reviewRejectedLabels','ignore_255')
   if export_options['reviewRejectedLabels'] not in ('ignore_255','omit'):raise ValueError('Choose ignore or omit rejected labels.')
   require_reviewed_export(export_options,parent.name)
  if queued:
   for existing in (self.project.root/'jobs').glob('*/job.json'):
    spec=read_json(existing);status_path=existing.parent/'status.json'
    if spec.get('parent')==parent.name and spec.get('options')==export_options and status_path.exists() and read_json(status_path).get('status') in ('queued','running'):
     return {'job':existing.parent.name,'queued':True,'reused':True}
  folder=self.project.root/'jobs'/(time.strftime('%Y%m%d-%H%M%S')+'-export-'+secrets.token_hex(3));folder.mkdir(parents=True)
  atomic_json(folder/'job.json',{'schema':'labell3d.job.v1','operation':'dataset','parent':parent.name,'options':export_options,'createdAt':time.time()})
  if queued:
   atomic_json(folder/'status.json',{'status':'queued','stage':'Queued export: '+str(options.get('datasetVariant',SERVER_PARAM_EXPORT_DATASETVARIANT)),'percent':0})
   return {'job':folder.name,'queued':True}
  return self.launch(folder)
 def advance_queue(self):
  with self.lock:
   if getattr(self.project,'publication',False):return
   self.adopt_worker()
   if self.project and (self.project.root/'PROCESSING-PAUSED.json').exists():return
   if not self.project or (self.process and self.process.poll() is None):return
   if self.process and self.active_job:
    status_file=self.active_job/'status.json';previous=read_json(status_file)
    if previous.get('status')=='running':atomic_json(status_file,{**previous,'status':'failed','stage':'Worker exited before completion','error':'Processing exited before completion. See job.log.','exitCode':self.process.poll(),'updatedAt':time.time()})
   for path in sorted((self.project.root/'jobs').glob('*/status.json')):
    if read_json(path).get('status')!='queued':continue
    spec=read_json(path.parent/'job.json')
    if spec.get('operation') not in ('dataset','dataset-delivery','publication-dataset'):continue
    parent=self.job(spec['parent'])
    if not (parent/'result.json').exists():continue
    self.launch(path.parent);return
 def adopt_worker(self):
  if not self.project or getattr(self.project,'publication',False):return
  import psutil
  found=[]
  for path in (self.project.root/'jobs').glob('*/worker.json'):
   record=read_json(path)
   try:
    process=psutil.Process(record['pid']);args=process.cmdline()
    if abs(process.create_time()-record['createdAt'])>SERVER_ADOPT_WORKER_ABS_PROCESS_CREATE_TIME_RECORD_CREATEDAT_THRESHOLD:continue
    if '--job' not in args or Path(args[args.index('--job')+1]).resolve()!=path.parent.resolve():continue
    if not any(Path(arg).resolve()==(ROOT/'local/pipeline.py').resolve() for arg in args if arg.endswith('.py')):continue
    found.append((path.parent,AdoptedWorker(process)))
   except (psutil.Error,KeyError,ValueError):continue
  if len(found)>1:raise ValueError('Multiple live pipeline workers; do not start another service.')
  if found:self.active_job,self.process=found[0]
 def start(self,options,workspace):
  selected_variants(options)
  if options.get('rejectedPixels','ignore_255')!='ignore_255':raise ValueError('Screened projections use class 255 for rejected damage.')
  if options.get('qualityPlugin') or options.get('thresholds'):
   raise ValueError('Projection uses the published v0.9.5 quality thresholds.')
  self.adopt_worker()
  if self.project and (self.project.root/'PROCESSING-PAUSED.json').exists():raise ValueError('Processing is explicitly paused for this project. Review and saved results remain available.')
  selected_variants(options)
  if 'D' in selected_variants(options):raise ValueError('D requires a saved run and manual review; use Export saved run.')
  if self.process and self.process.poll() is None:raise ValueError('A job is already running.')
  if not self.project:raise ValueError('Open a local project first.')
  if (self.project.root/'COPY-INCOMPLETE.json').exists():raise ValueError('Project copy is incomplete.')
  identifier=time.strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(3);folder=self.project.root/'jobs'/identifier;folder.mkdir(parents=True)
  atomic_json(folder/'job.json',{'schema':'labell3d.job.v1','options':options,'createdAt':time.time()});atomic_json(folder/'workspace.json',workspace);atomic_json(folder/'status.json',{'status':'running','stage':'Starting','percent':0})
  self.project.save_workspace(workspace);return self.launch(folder)
 def launch(self,folder):
  if self.project and (self.project.root/'PROCESSING-PAUSED.json').exists():raise ValueError('Processing is explicitly paused for this project. Review and saved results remain available.')
  import importlib.util
  missing=[name for name in ('numpy','scipy','shapely','cv2','moderngl','yaml','psutil','PIL','numba') if importlib.util.find_spec(name) is None]
  if missing:
   error='Processing environment is missing: '+', '.join(missing)+'. Install the project dependencies, then run labell3d doctor.'
   atomic_json(folder/'status.json',{'status':'failed','stage':'Worker environment unavailable','percent':0,'error':error,'python':sys.executable,'updatedAt':time.time()})
   raise ValueError(error)
  self.active_job=folder;atomic_json(folder/'status.json',{'status':'running','stage':'Starting / resuming','percent':0})
  log=(folder/'job.log').open('a',encoding='utf-8')
  self.process=subprocess.Popen([sys.executable,str(ROOT/'local/pipeline.py'),'--project',str(self.project.root),'--job',str(folder)],stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0);log.close()
  import psutil
  atomic_json(folder/'worker.json',{'pid':self.process.pid,'createdAt':psutil.Process(self.process.pid).create_time(),'python':sys.executable})
  return {'job':folder.name}
 def cancel(self):
  if self.process and self.process.poll() is None:
   import psutil
   parent=psutil.Process(self.process.pid);owned=parent.children(recursive=True)
   for process in owned:
    try:process.terminate()
    except psutil.NoSuchProcess:pass
   self.process.terminate();_,alive=psutil.wait_procs(owned,timeout=5)
   for process in alive:
    try:process.kill()
    except psutil.NoSuchProcess:pass
   self.process.wait(timeout=10);atomic_json(self.active_job/'status.json',{'status':'cancelled','stage':'Cancelled; checkpoints retained','percent':0})
 def status(self):
  if self.project and (self.project.root/'PROCESSING-PAUSED.json').exists() and not (self.process and self.process.poll() is None):return {'status':'paused','stage':'Processing paused; saved data and review remain available','percent':0}
  if not self.active_job:return {'status':'idle','percent':100}
  folder=self.active_job;value=read_json(folder/'status.json');value['job']=folder.name
  if self.process and self.process.poll() is not None and value['status']=='running':value.update(status='failed',error='Processing exited before completion. See log.');atomic_json(folder/'status.json',value)
  if value['status']=='running':
   try:
    latest=max((folder/'processing/runs').glob('*/pipeline_state.json'),key=lambda p:p.stat().st_mtime,default=None)
    if latest:value['detail']=read_json(latest)
   except (FileNotFoundError,PermissionError):
    # A worker may be replacing this optional progress file during the poll.
    pass
  log=folder/'job.log';value['log']=''
  if log.exists():
   with log.open('rb') as handle:
    handle.seek(max(0,log.stat().st_size-SERVER_PARAM_STATUS_INTEGER_LIMIT));value['log']=handle.read().decode('utf-8',errors='replace')[-12000:]
  if value['status']=='running' and ('tile' in value.get('stage','').lower() or 'export' in value.get('stage','').lower()):
   clean_progress=folder/'build/ABC/progress.json'
   if clean_progress.exists():
    progress=read_json(clean_progress)
    if progress.get('total'):
     value['detail']={k:progress[k] for k in ('completed','total','camera','workers','worker_limit','event') if k in progress}
     value['percent']=min(94,8+int(86*progress.get('completed',0)/progress['total']))
   matches=re.findall(r'\[dataset/[^\]]+\] (\d+)/(\d+) ([^\r\n]+)',value['log'])
   if matches:
    done,total,item=matches[-1];value['detail']={'stage':value['stage'],'completed':int(done),'total':int(total),'current_id':item}
  return value
 def camera(self,job_id,camera_id):
  job=self.processing_job(job_id);result=read_json(job/'result.json');root=self.project.root/result['runs']['spatial']
  path=root/'checkpoints/candidate_learnability'/f'{camera_id}.json'
  if not within(path,root):raise ValueError('Invalid camera ID.')
  stage=root/'checkpoints/candidate_learnability.manifest.json'
  if not asset_exists(path):return {'camera_id':camera_id,'candidates':[]}
  units=read_json(stage)['units'];entry=next((x for x in units if x['name']==path.name),None)
  if not entry or sha(path)!=entry['sha256']:raise ValueError('Projection checkpoint integrity failed.')
  from quality_repair import revised_payload
  from group_quality import camera_payload
  data=camera_payload(job,camera_id,revised_payload(job,camera_id,read_json(path)['payload']))
  from review_revision import overlay_payload
  data=overlay_payload(job,camera_id,data);data['job']=job_id;data['classId']=result['sourceClass']
  notes=job/'source-boundary-reviews.json'
  if notes.exists():data['sourceBoundaryReviews']=read_json(notes).get('sources',{})
  return data
 def metrics(self,identifier,source_id=''):
  job=self.processing_job(identifier);base=job/'metrics';complete=base/'complete'
  status=read_json(complete/'complete.json') if (complete/'complete.json').exists() else (read_json(base/'summary.json') if (base/'summary.json').exists() else {'status':'pending'})
  files=[]
  for folder,names in [(base/'reviewed',['complete.json','groups.json','group_distributions.csv','source-group-map.json']),(base,['summary.json','group_metrics.csv','groups.json']),(complete,['complete.json','metric-catalog.json','source_instances.csv','instance_distributions.csv','group_distributions.csv','groups.json','cameras.csv','unregistered_2d_labels.json','observations.jsonl'])]:
   for name in names:
    path=folder/name
    if asset_exists(path):files.append({'label':str(path.relative_to(base)),**self.asset(path)})
  source=None
  if source_id:
   if not re.fullmatch(r'[A-Za-z0-9_-]+',source_id):raise ValueError('Invalid source ID.')
   path=complete/'sources'/(source_id+'.json')
   if asset_exists(path):source=read_json(path)
  if (base/'reviewed/complete.json').exists():
   status={**status,'reviewedIdentities':read_json(base/'reviewed/complete.json')}
   status['reviewedIdentities']['current']=all(status['reviewedIdentities']['signature'].get(key)==(sha(job/name) if (job/name).exists() else None) for name,key in [('review-identities.json','identity_sha256'),('regrouped-identities.json','regrouped_sha256')])
  return {'job':job.name,'exhaustive':(complete/'complete.json').exists(),'summary':status,'source':source,'files':files}
 def open_dataset(self,path):
  from dataset_export import open_delivery
  delivery=open_delivery(self,path)
  if delivery is not None:return delivery
  root=Path(path).expanduser().resolve();root=root.parent.parent if root.name=='dataset_manifest.json' else root
  if (root/'release.json').exists() or (root/'image_index.csv').exists() or root.name in ('manifest.json','image_index.csv'):
   from released_review import open_release
   return open_release(self,path)
  if not (root/'manifests/dataset_manifest.json').is_file():raise ValueError('Choose an exported dataset folder or dataset_manifest.json.')
  manifest=read_json(root/'manifests/dataset_manifest.json')
  with (root/'manifests/train_tiles.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
  self.dataset=root;self.tiles=rows;self.dataset_released=False;return {'count':len(rows),'manifest':manifest,'root':str(root)}
 def release_summary(self):
  from released_review import active
  release=active(self)
  return {'release':release.summary(self) if release else None,'export':self.released_export}
 def export_reviewed_release(self):
  from released_review import active
  from review_revision import snapshot,status
  from view_review import snapshot as view_snapshot
  from final_datasets.reviewed import export
  if self.released_export.get('status')=='running':raise ValueError('A reviewed D export is already running.')
  release=active(self)
  if release is None:raise ValueError('Link the completed C release first.')
  if status(release.job).get('status')=='running':raise ValueError('Wait for geometry recalculation before exporting D.')
  review={'reviews':dict(self.project.data.get('reviews',{})),'geometry':snapshot(release.job),'views':view_snapshot(release.job),'processingJob':release.job.name,'capturedAt':time.time(),'pending':release.pending_additions(self)}
  if not any(not release.reasons(r,review['reviews'],review['pending']) for r in release.rows):raise ValueError('Accept a whole image, its labels, and a C tile before exporting D. Images with new workspace annotations need processing first.')
  output=release.output.parent/('Reviewed D - '+release.bridge+' - '+time.strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(2))
  self.released_export={'status':'running','stage':'Snapshot reviews and prepare D','output':str(output)}
  owner=self
  def progress(value):
   owner.released_export=value
   atomic_json(release.job/'reviewed-D-export.json',value)
  def work():
   try:export(release,review,output,progress)
   except Exception as error:
    progress({'status':'failed','stage':'D export incomplete','output':str(output),'error':str(error)})
  threading.Thread(target=work,daemon=True,name='reviewed-D-export').start()
  return self.released_export
 def tile(self,index):
  if not self.dataset:raise ValueError('Open a dataset first.')
  if not 0<=index<len(self.tiles):raise ValueError('Tile index outside dataset.')
  if self.dataset_released:return self.release_review.tile(self,self.tiles[index],index,len(self.tiles))
  row=self.tiles[index];assets={}
  for key in ('image','mask','labels','visual'):
   if key not in row:continue
   path=(self.dataset/row[key]).resolve()
   if not within(path,self.dataset):raise ValueError('Dataset asset escapes selected folder.')
   assets[key]=self.asset(path)
  review_key=('dataset/'+self.dataset.relative_to(self.project.root).as_posix() if self.project and within(self.dataset,self.project.root) else 'external/'+str(self.dataset))+'/'+row['tile_id'];review=self.project.data.get('reviews',{}).get(review_key,'unreviewed') if self.project else 'unreviewed'
  if self.project:
   owner=next((p for p in self.dataset.parents if (p/'job.json').exists() and within(p,self.project.root/'jobs')),None)
   if owner:
    processing=self.processing_job(owner.name)
    review_key=f"{processing.name}/{row['camera_id']}/tiles/{row['x']}/{row['y']}"
    review=self.project.data.get('reviews',{}).get(review_key,review)
  from PIL import Image
  import numpy as np
  from mask_vectors import vector_layers
  with Image.open(self.dataset/row['mask']) as image:layers=vector_layers(np.asarray(image))
  label_rows=(self.dataset/row['labels']).read_text(encoding='utf-8').splitlines()
  return {'vectors':layers,'labelRows':label_rows,'row':row,'assets':assets,'index':index,'count':len(self.tiles),'review':review,'reviewKey':review_key}
STATE=State()
class LocalHTTPServer(ThreadingHTTPServer):
 def shutdown_request(self,request):
  if os.name=='nt':
   # Immediate Windows shutdown can truncate the tail of large responses.
   # Content-Length lets clients finish and close first; bound the wait for
   # clients that instead wait for our EOF. No worker blocks other requests.
   try:
    request.settimeout(2)
    request.recv(1)
   except OSError:pass
  super().shutdown_request(request)

class Handler(BaseHTTPRequestHandler):
 server_version='Labell3d/0.9.5'
 def log_message(self,*args):pass
 def allowed(self,mutation=SERVER_DEFAULT_MUTATION):
  host=self.headers.get('Host','');expected=f'127.0.0.1:{self.server.server_port}'
  if host not in (expected,f'localhost:{self.server.server_port}'):raise PermissionError('Invalid local host.')
  origin=self.headers.get('Origin')
  if origin and origin not in ('http://'+host,):raise PermissionError('Cross-origin requests are disabled.')
  if mutation and not secrets.compare_digest(self.headers.get('X-Labell3d',''),STATE.token):raise PermissionError('Invalid local session.')
 def reply(self,data,status=SERVER_DEFAULT_STATUS):
  value=json.dumps(data,ensure_ascii=False,allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',len(value));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(value)
 def do_GET(self):
  try:
   self.allowed();url=urllib.parse.urlparse(self.path);q=urllib.parse.parse_qs(url.query);arg=lambda k,d='':q.get(k,[d])[0]
   if url.path=='/api/session':return self.reply({'token':STATE.token,'version':'0.9.5','local':True,'implementation':STATE.implementation})
   if url.path=='/api/project':return self.reply(STATE.describe())
   if url.path=='/api/publication-export-status':return self.reply(getattr(STATE,'snapshot_export',{'status':'idle'}))
   if getattr(STATE.project,'publication',False) and url.path.startswith('/api/'):
    return self.reply(STATE.project.get(url.path,arg,STATE))
   if url.path=='/api/status':return self.reply(STATE.status())
   if url.path=='/api/released-review':return self.reply(STATE.release_summary())
   if url.path in ('/api/released-crops','/api/released-crop'):
    from released_review import active
    release=active(STATE)
    if release is None:raise ValueError('No committed C release is linked.')
    if url.path=='/api/released-crop':
     row=release.by_id.get(arg('tile'))
     if row is None:raise ValueError('Unknown C tile.')
     return self.reply(release.tile(STATE,row,release.rows.index(row),len(release.rows)))
    return self.reply({'tiles':[{'tileId':r['tile_id'],'numericId':r['numeric_id'],'camera':r['camera_id'],'split':r['split']} for r in release.rows if arg('group') in r['groups']]})
   if url.path=='/api/released-tile-index':
    if not STATE.dataset_released:raise ValueError('Open the released C tile queue first.')
    found=None;numeric=arg('id')
    if numeric:
     if not numeric.isdigit():raise ValueError('Enter the numeric tile ID.')
     found=next((i for i,r in enumerate(STATE.tiles) if int(r['numeric_id'])==int(numeric)),None)
    else:
     start=int(arg('after','-1'));reviews=STATE.project.data.get('reviews',{});count=len(STATE.tiles)
     found=next(((start+n)%count for n in range(1,count+1) if reviews.get(STATE.release_review.key(STATE.tiles[(start+n)%count]),'unreviewed')=='unreviewed'),None) if count else None
    return self.reply({'index':found})
   if url.path=='/api/view-editor':
    from view_review import prepare
    return self.reply(prepare(STATE,arg('job'),arg('group'),arg('camera')))
   if url.path=='/api/quality-policy':
    from quality_repair import active_revision
    from group_quality import active,source_exclusions
    job=STATE.processing_job(arg('job'));grouped=active(job);value=active_revision(job)
    from review_frames import schedule
    schedule(job)
    return self.reply({'policy':grouped['policy'] if grouped else value['policy'] if value else 'saved','summary':grouped['summary'] if grouped else value['summary'] if value else {},'sourceExclusions':source_exclusions(job)})
   if url.path=='/api/review-frame':
    from review_frames import frame
    return self.reply(frame(STATE.processing_job(arg('job')),arg('camera')))
   if url.path=='/api/revision-status':
    from review_revision import status
    return self.reply(status(STATE.processing_job(arg('job'))))
   if url.path=='/api/camera':return self.reply(STATE.camera(arg('job'),arg('camera')))
   if url.path=='/api/metrics':return self.reply(STATE.metrics(arg('job'),arg('source')))
   if url.path=='/api/groups':
    from review_groups import groups
    job=STATE.processing_job(arg('job'));result=dict(groups(job));result['workspaceSourceIds']=[l['id'] for l in read_json(job/'workspace.json').get('labels',[])]
    return self.reply(result)
   if url.path=='/api/group-views':
    from review_groups import group_views
    return self.reply(group_views(STATE.processing_job(arg('job')),arg('group')))
   if url.path=='/api/tile':return self.reply(STATE.tile(int(arg('index','0'))))
   if url.path=='/api/surface':
    from surfaces import surface_geometry
    return self.reply(surface_geometry(STATE.processing_job(arg('job')),arg('id')))
   if url.path=='/api/source':
    job=STATE.processing_job(arg('job'));items=self.surfaces(arg('job'))['items'];item=next((v for v in items if v['id']==arg('id')),None)
    if item is None:raise ValueError('Unknown source.')
    from project import camera_rows
    rows=camera_rows(job/'inputs/cameras.csv');row=next(r for r in rows if Path(r['#name']).stem==item['cameraId'])
    from annotation_reprojection.config import relocated_path
    return self.reply({'image':STATE.asset(relocated_path(row['labell3d_image_binding'])),'source':item['source']})
   if url.path=='/api/surfaces':return self.reply(self.surfaces(arg('job')))
   if url.path.startswith('/asset/'):
    if not secrets.compare_digest(arg('token'),STATE.token):raise PermissionError('Invalid asset session.')
    path=STATE.files.get(url.path.rsplit('/',1)[-1])
    if not path:raise ValueError('Asset is not linked in this project.')
    return self.send_file(path)
   rel=urllib.parse.unquote(url.path).lstrip('/') or 'index.html';path=(ROOT/rel).resolve()
   if not within(path,ROOT) or path.suffix.lower() not in ('.html','.js','.css','.svg','.txt') or any(p in ('engine','local','tests','releases') for p in Path(rel).parts):raise ValueError('Not found.')
   return self.send_file(path)
  except Exception as exc:self.reply({'error':str(exc)},403 if isinstance(exc,PermissionError) else 400)
 def send_file(self,path):
  path=Path(path);size=asset_stat(path).st_size;start,end=0,size-1;partial=False
  request=self.headers.get('Range','');match=re.fullmatch(r'bytes=(\d+)-(\d*)',request)
  if match:
   start=int(match[1]);end=min(int(match[2]) if match[2] else end,end);partial=True
   if start>end:raise ValueError('Invalid byte range.')
  self.send_response(206 if partial else 200);self.send_header('Content-Type',mimetypes.guess_type(path.name)[0] or 'application/octet-stream');self.send_header('Content-Length',max(0,end-start+1));self.send_header('Accept-Ranges','bytes');self.send_header('Cache-Control','no-cache');self.send_header('X-Content-Type-Options','nosniff')
  if partial:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
  self.end_headers()
  try:
   with asset_open(path,'rb') as f:
    f.seek(start);remaining=end-start+1
    while remaining>0:
     block=f.read(min(SERVER_PARAM_SEND_FILE_INTEGER_LIMIT*SERVER_PARAM_SEND_FILE_INTEGER_LIMIT,remaining))
     if not block:break
     self.wfile.write(block);remaining-=len(block)
  except (BrokenPipeError,ConnectionResetError):pass
 def do_POST(self):
  try:
   try:self.allowed(True)
   except PermissionError:
    # On Windows, closing with a small unread request body can replace the
    # intended 403 response with a TCP reset. Drain only bounded local requests.
    rejected_length=int(self.headers.get('Content-Length','0'))
    if 0<rejected_length<=SERVER_DO_POST_0_THRESHOLD:self.rfile.read(rejected_length)
    raise
   length=int(self.headers.get('Content-Length','0'))
   if not 0<length<=SERVER_DO_POST_0_THRESHOLD_3*SERVER_DO_POST_0_THRESHOLD_2*SERVER_DO_POST_0_THRESHOLD_2:raise ValueError('Request size outside limits.')
   data=json.loads(self.rfile.read(length));path=urllib.parse.urlparse(self.path).path
   if path=='/api/prediction-review':
    from launchers import open_prediction_review
    with STATE.lock:
     if getattr(STATE.project,'publication',False):raise ValueError('Choose a working project with a completed prediction run.')
     job=STATE.job(data.get('job',''));project=STATE.project
    return self.reply({'url':open_prediction_review(project,job)})
   with STATE.lock:
    if path=='/api/publication-export':return self.reply(STATE.publication_snapshot(data.get('job','')))
    if getattr(STATE.project,'publication',False) and path not in ('/api/create','/api/open','/api/close'):
     return self.reply(STATE.project.post(path,data,STATE))
    if path=='/api/benchmark-review-options':
     from labell3d.prediction_viewer.review_export import review_options
     return self.reply(review_options())
    if path=='/api/benchmark-export':
     from labell3d.prediction_viewer.review_export import export_prediction
     job=STATE.job(data.get('job',''))
     return self.reply(STATE.asset(export_prediction(STATE.project.root,job,data.get('reviewSettings'))))
    if path in ('/api/create','/api/open'):
     if getattr(STATE,'released_export',{}).get('status')=='running':raise ValueError('Wait for the D export before switching projects.')
     if STATE.process and STATE.process.poll() is None:raise ValueError('Wait for or cancel the active processing job.')
     previous=(STATE.project,STATE.files,STATE.dataset,STATE.tiles,STATE.active_job,STATE.release_review,STATE.dataset_released)
     try:
      candidate=Project.create(data['project'],data,data.get('name'),[{'from':data.get('remap_from',''),'to':data.get('remap_to','')}]) if path=='/api/create' else Project(data['project'])
      STATE.project=candidate;STATE.files={};STATE.dataset=None;STATE.tiles=[];STATE.active_job=None;STATE.release_review=None;STATE.dataset_released=False;description=STATE.describe()
     except Exception:
      STATE.project,STATE.files,STATE.dataset,STATE.tiles,STATE.active_job,STATE.release_review,STATE.dataset_released=previous
      if STATE.project:
       if STATE.project.relocations.exists():os.environ['LABELL3D_RELOCATIONS']=str(STATE.project.relocations)
       else:os.environ.pop('LABELL3D_RELOCATIONS',None)
      raise
     return self.reply(description)
    if path=='/api/close':
     if getattr(STATE,'released_export',{}).get('status')=='running':raise ValueError('Wait for the D export before closing the project.')
     if STATE.process and STATE.process.poll() is None:raise ValueError('Wait for or cancel the active processing job.')
     STATE.project=None;STATE.active_job=None;STATE.files={};STATE.dataset=None;STATE.tiles=[];STATE.release_review=None;STATE.dataset_released=False;return self.reply({'closed':True})
    if not STATE.project and path!='/api/dataset':raise ValueError('Open a project first.')
    if getattr(STATE,'released_export',{}).get('status')=='running' and path in ('/api/process','/api/resume','/api/quality-repair','/api/geometry-revision','/api/geometry-revision-undo','/api/view-correction','/api/view-correction-undo','/api/group-merge','/api/group-undo-merge','/api/assets','/api/remap'):
     raise ValueError('Wait for the reviewed D export before changing its geometry or inputs.')
    if path=='/api/released-dataset':
     from released_review import open_release
     return self.reply(open_release(STATE,data.get('path'),data.get('filters')))
    if path=='/api/export-reviewed-D':return self.reply(STATE.export_reviewed_release())
    if path=='/api/released-tile-preview':
     if not STATE.dataset_released:raise ValueError('Open the released C tile queue first.')
     index=int(data['index'])
     if not 0<=index<len(STATE.tiles):raise ValueError('Tile index outside dataset.')
     from final_datasets.reviewed import preview
     from review_revision import snapshot
     from view_review import snapshot as view_snapshot
     from mask_vectors import vector_layers
     from PIL import Image
     import numpy as np
     release=STATE.release_review;row=STATE.tiles[index]
     review={'reviews':dict(STATE.project.data.get('reviews',{})),'geometry':snapshot(release.job),'views':view_snapshot(release.job)}
     result=preview(release,review,row)
     if 'paths' in result:
      paths=result.pop('paths');result['assets']={name:STATE.asset(paths[key]) for name,key in [('image','images'),('mask','masks'),('labels','labels')]}
      with Image.open(paths['masks']) as image:result['vectors']=vector_layers(np.asarray(image))
      result['labelRows']=Path(paths['labels']).read_text().splitlines()
     return self.reply(result)
    if path=='/api/view-correction':
     from view_review import save
     return self.reply(save(STATE,data['job'],data['change']))
    if path=='/api/view-correction-undo':
     from view_review import undo
     return self.reply(undo(STATE,data['job'],data['group'],data['camera']))
    if path=='/api/assets':
     if data.get('project') and Path(data['project']).resolve()!=STATE.project.root:raise ValueError('Use Open or Create to change the project folder.')
     if STATE.process and STATE.process.poll() is None:raise ValueError('Wait for or cancel the active processing job.')
     STATE.project.update_assets(data);return self.reply(STATE.describe())
    if path=='/api/resolve':
     if STATE.process and STATE.process.poll() is None:raise ValueError('Wait for or cancel the active processing job.')
     if any((STATE.project.root/'jobs').glob('*/job.json')):raise ValueError('Use a new project for changed calibration after processing.')
     rows=[]
     for camera in data['cameras']:
      row={'#name':camera['id'],'imagePath':camera['path'],'width':camera['width'],'height':camera['height'],**dict(zip(('x','y','z'),camera['center']))}
      row.update({f'R{i//3}{i%3}':v for i,v in enumerate(camera['r'])});row.update({k:camera.get(k,0) for k in ('fx','fy','cx','cy','skew','k1','k2','k3','k4','t1','t2')});rows.append(row)
     if not rows:raise ValueError('No cameras supplied.')
     target=STATE.project.root/'imported-assets'/('cameras-'+secrets.token_hex(6)+'.csv');target.parent.mkdir(parents=True,exist_ok=True)
     with target.open('w',encoding='utf-8',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
     STATE.project.data['assets']['camera_csv']=str(target);STATE.project.save();return self.reply(STATE.describe())
    if path in ('/api/export-preview','/api/frame-preview'):
     from export_preview import preview_camera
     return self.reply(preview_camera(STATE,data['job'],data['camera'],data.get('variant',SERVER_PARAM_DO_POST_VARIANT),include_tiles=path=='/api/export-preview',tile_box=data.get('tileBox')))
    if path=='/api/group-merge':
     from review_groups import merge_groups
     return self.reply(merge_groups(STATE,data['job'],data['groups'],data.get('reviewer','')))
    if path=='/api/group-undo-merge':
     from review_groups import undo_merge
     return self.reply(undo_merge(STATE,data['job']))
    if path=='/api/group-suggestions':
     from review_groups import suggestions
     return self.reply(suggestions(STATE.processing_job(data['job']),data['policy']))
    if path=='/api/quality-preview':
     if data.get('thresholds'):raise ValueError('The saved run contains its recorded quality decisions.')
     return self.reply(STATE.camera(data['job'],data['camera']))
    if path=='/api/quality-repair':
     from quality_repair import repair
     if data.get('policy')=='physical-group-quality-v2':
      from group_quality import build
      job=STATE.processing_job(data['job']);result=build(job)
      from review_frames import schedule
      schedule(job)
      return self.reply(result)
     job=STATE.processing_job(data['job'])
     if (job/'group-quality.json').exists():atomic_json(job/'group-quality.json',{'policy':'saved'})
     return self.reply(repair(STATE.processing_job(data['job']),data.get('policy',SERVER_PARAM_DO_POST_POLICY)))
    if path=='/api/source-quality':
     from group_quality import source_exclusions
     from mapping_display import source_records
     job=STATE.processing_job(data['job']);rid=data['source'];status=data['status']
     if rid not in source_records(job) or status not in ('retained','ignored'):raise ValueError('Choose an existing original annotation and quality decision.')
     sources=source_exclusions(job);sources[rid]={'status':status,'reason':'manual_source_quality_review','updatedAt':time.time()}
     atomic_json(job/'source-quality.json',{'schema':'labell3d.source-quality-review.v1','sources':sources})
     atomic_json(job/'split/STALE.json',{'reason':'original_quality_review_changed'})
     from review_frames import schedule
     schedule(job)
     return self.reply({'source':rid,'status':status})
    if path=='/api/save':STATE.project.save_workspace(data['workspace']);STATE.project.save();return self.reply({'saved':True})
    if path=='/api/remap' and STATE.process and STATE.process.poll() is None:raise ValueError('Wait for or cancel the active processing job.')
    if path=='/api/remap':STATE.project.data['remapping']=[{'from':data['from'],'to':data['to']}];STATE.project.save();return self.reply(STATE.describe())
    if path=='/api/export-split':
     from split_preview import preview
     return self.reply(preview(STATE.project,STATE.processing_job(data['job']),data.get('settings')))
    if path=='/api/export-dataset':return self.reply(STATE.export(data['job'],data['options']))
    if path=='/api/process':return self.reply(STATE.start(data['options'],data['workspace']))
    if path=='/api/resume':
     if STATE.process and STATE.process.poll() is None:raise ValueError('A job is already running.')
     folder=STATE.job(data['job'])
     if (folder/'result.json').exists():raise ValueError('This run is complete. Start a new run to recompute.')
     return self.reply(STATE.launch(folder))
    if path=='/api/cancel':
     STATE.cancel()
     return self.reply(STATE.status())
    if path=='/api/dataset':
     target=data.get('path')
     if data.get('job'):
      result=read_json(STATE.job(data['job'])/'result.json');variant=data.get('variant');target=STATE.project.root/(result['datasets'][variant]['dataset'] if variant in result.get('datasets',{}) else result['dataset'])
     return self.reply(STATE.open_dataset(target))
    if path=='/api/group-review':
     from review_groups import review_group
     return self.reply(review_group(STATE,data['job'],data['group'],data['decision']))
    if path=='/api/label-review':
     from review_decisions import review_label
     return self.reply(review_label(STATE,data['job'],data['group'],data['camera'],data['decision']))
    if path=='/api/geometry-revision':
     from review_revision import start
     return self.reply(start(STATE,data['job'],data['change']))
    if path=='/api/geometry-revision-undo':
     from review_revision import undo
     return self.reply(undo(STATE,data['job'],data['group']))
    if path=='/api/reviews':
     if not isinstance(data['reviews'],dict) or any(not __import__('review_groups').valid_review(k,v) for k,v in data['reviews'].items()):raise ValueError('Invalid reviews.')
     STATE.project.data['reviews']=data['reviews'];STATE.project.save();return self.reply({'saved':True})
    if path=='/api/review':
     if data['decision'] not in ('unreviewed','accepted','needs-correction','rejected'):raise ValueError('Invalid review decision.')
     reviews=STATE.project.data['reviews'];value=data['decision']
     if value in ('accepted','rejected') and reviews.get(data['key'])==value:value='unreviewed'
     reviews[data['key']]=value;STATE.project.save();return self.reply({'saved':True,'decision':value,'reviews':reviews})
    if path=='/api/portable':
     if STATE.process and STATE.process.poll() is None:raise ValueError('Wait for processing to finish before saving a portable copy.')
     return self.reply({'folder':STATE.project.portable(data['destination'])})
    raise ValueError('Unknown action.')
  except Exception as exc:self.reply({'error':str(exc)},403 if isinstance(exc,PermissionError) else 400)
 def surfaces(self,identifier):
  job=STATE.processing_job(identifier);root=job/'processing/runs/surface/checkpoints/labell3d_clean_surface';manifest=root.parent/'labell3d_clean_surface.manifest.json'
  if not manifest.exists():return {'items':[]}
  units=read_json(manifest)['units'];items=[]
  for unit in units:
   path=root/unit['name']
   if sha(path)!=unit['sha256']:raise ValueError('Surface integrity check failed.')
   r=read_json(path)['payload'];items.append({'id':r['label']['region_id'],'cameraId':r['source_camera_id'],'source':r['label'],'status':r.get('filtered_status'), 'faceCount':len(r.get('accepted_face_ids',[])),'reasons':r.get('filtered_reason_codes',[])})
  return {'items':items}
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=0);parser.add_argument('--no-browser',action='store_true');parser.add_argument('--project');parser.add_argument('--new-service',action='store_true',help='Start updated service without closing or reusing an existing editing session');args=parser.parse_args()
 if args.project:
  STATE.project=Project(args.project);STATE.project.save()
  runtime=STATE.project.root/'local-service.json'
  if runtime.exists() and not args.new_service:
   try:
    previous=read_json(runtime)
    if previous.get('implementation')!=STATE.implementation:raise ValueError('Start current implementation; the existing editing session remains available.')
    parsed=urllib.parse.urlparse(previous['url'])
    if parsed.hostname!='127.0.0.1' or parsed.scheme!='http':raise ValueError('Not a local service')
    description=read_service_status(parsed.port,'/api/project',timeout=30)
    url=f'http://127.0.0.1:{parsed.port}/'
    if Path(description['project']['folder']).resolve()!=STATE.project.root:raise ValueError('Different project')
    if Path(description['project'].get('document',str(STATE.project.root/'project.labell3d.json'))).resolve()!=STATE.project.file:raise ValueError('Different project document')
   except Exception:pass
   else:
    print('Labell3d already open: '+url,flush=True)
    if not args.no_browser:webbrowser.open(url)
    raise SystemExit(0)
 STATE.adopt_worker()
 server=LocalHTTPServer(('127.0.0.1',args.port),Handler);url=f'http://127.0.0.1:{server.server_port}/';print('Labell3d ready: '+url,flush=True)
 if STATE.project:atomic_json(STATE.project.root/'local-service.json',{'url':url,'pid':os.getpid(),'startedAt':time.time(),'implementation':STATE.implementation})
 if not args.no_browser:webbrowser.open(url)
 def dispatch():
  while True:
   try:STATE.advance_queue()
   except Exception as error:print('Export queue: '+str(error),flush=True)
   time.sleep(5)
 threading.Thread(target=dispatch,daemon=True).start()
 try:server.serve_forever()
 except KeyboardInterrupt:pass
 finally:
  server.server_close()
  STATE.cancel()
