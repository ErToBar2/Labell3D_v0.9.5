"""Maintained stage implementation; called by both notebook and reviewer."""
from .common import *

# Module parameters. Explicit configuration overrides take precedence.
S01_INPUTS_DEFAULT_ORIGINALCLASS = 0
S01_INPUTS_DEFAULT_CLASSID = 1
S01_INPUTS_STAGE_SOURCE_LEN_POINTS_THRESHOLD = 6



def stage_source(project,job,options,workspace):
 inputs=job/'inputs';labels=inputs/'labels';images=inputs/'images';labels.mkdir(parents=True);images.mkdir()
 rows=camera_rows(project.data['assets']['camera_csv']);report=project.refresh()
 if report['missing'] or report['ambiguous']:raise ValueError(f"Resolve {len(report['missing'])} missing and {len(report['ambiguous'])} ambiguous camera images before processing.")
 for row in rows:
  cid=Path(str(row['#name']).replace('\\','/')).stem;row['labell3d_image_binding']=report['bindings'][cid]
 dimensions={Path(str(r['#name']).replace('\\','/')).stem:(int(r['width']),int(r['height'])) for r in rows}
 by_name={Path(str(r['#name']).replace('\\','/')).name.casefold():Path(str(r['#name']).replace('\\','/')).stem for r in rows};provenance=[];text_by_camera={}
 if options.get('source')=='originals':
  root=project.data['assets'].get('labels_root')
  if not root:raise ValueError('Set an original label directory in Project.')
  selected=int(options.get('originalClass',S01_INPUTS_DEFAULT_ORIGINALCLASS));seen={}
  for file in sorted(Path(root).rglob('*.txt')):
   cid=next((c for c in dimensions if c.casefold()==file.stem.casefold()),None)
   if cid is None:provenance.append({'file':str(file),'excluded':'no registered camera'});continue
   if cid in seen:raise ValueError(f'Ambiguous original label files for {cid}. Choose a dedicated label directory.')
   seen[cid]=file;lines=[]
   for n,line in enumerate(file.read_text(encoding='utf-8-sig').splitlines(),1):
    if not line.strip():continue
    fields=line.split()
    if int(fields[0])!=selected:continue
    points=[float(x) for x in fields[1:]]
    if len(points)<S01_INPUTS_STAGE_SOURCE_LEN_POINTS_THRESHOLD or len(points)%2 or not all(math.isfinite(x) and 0<=x<=1 for x in points):raise ValueError(f'Expected normalized YOLO polygon: {file}:{n}')
    lines.append('0 '+' '.join(fields[1:]))
   if lines:text_by_camera[cid]=lines
   provenance.append({'file':str(file),'sha256':sha(file),'selectedClass':selected,'polygons':len(lines)})
 else:
  selected=int(options.get('classId',S01_INPUTS_DEFAULT_CLASSID));cams={c['id']:c for c in workspace.get('cameras',[])}
  for i,label in enumerate(workspace.get('labels',[])):
   if label['classId']!=selected:continue
   source=label['source']
   if source['kind']=='2d':
    cam=cams[source['cameraId']];cid=next((key for key in dimensions if key.casefold()==Path(cam['id'].replace('\\','/')).stem.casefold()),None) or by_name.get(Path(cam['path'].replace('\\','/')).name.casefold())
    if cid is None:raise ValueError(f"Source camera is not in the project's CSV: {source['cameraId']}")
    points=source['points'];w,h=dimensions[cid]
   else:
    view=source.get('view');points=source.get('pixelPoints');preview=source.get('previewImage')
    if not view or not points or not preview:raise ValueError(f"Redraw legacy 3D polygon {label['id']} to record its frozen source view.")
    cid=f'L3D_SOURCE_{i:06d}';
    if cid in dimensions:raise ValueError('Reserved virtual source camera name already exists.')
    w,h=int(view['width']),int(view['height']);f=h/(2*math.tan(view['fov']/2));r=[view['right'],[-v for v in view['up']],view['forward']]
    path=images/(cid+'.png');path.write_bytes(base64.b64decode(preview.split(',',1)[1],validate=True))
    from PIL import Image
    with Image.open(path) as im:
     if im.size!=(w,h):im.resize((w,h)).save(path)
    row={'#name':cid+'.png','width':w,'height':h,**dict(zip(('x','y','z'),view['eye'])),'fx':f,'fy':f,'cx':w/2,'cy':h/2,**{k:0 for k in ('skew','k1','k2','k3','k4','t1','t2')},'imagePath':str(path),'labell3d_image_binding':str(path),'labell3d_virtual_source':'1'}
    row.update({f'R{a}{b}':r[a][b] for a in range(3) for b in range(3)});rows.append(row);dimensions[cid]=(w,h)
   if len(points)<3:raise ValueError('Invalid source polygon.')
   text_by_camera.setdefault(cid,[]).append('0 '+' '.join(f'{v:.12g}' for p in points for v in (p[0]/w,p[1]/h)))
   provenance.append({'labelId':label['id'],'sourceKind':source['kind'],'cameraId':cid,'datasetClass':selected,'processingClass':0,'stagedLine':len(text_by_camera[cid]),'associationProvenance':copy.deepcopy(label.get('associationProvenance',{}))})
 if not text_by_camera:raise ValueError('No polygons found for the selected class.')
 for cid,lines in text_by_camera.items():(labels/(cid+'.txt')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
 # Dataset constructor needs source-image identity; use real camera names in a
 # private staging folder, independent of the user's folder layout.
 for row in rows:
  cid=Path(str(row['#name']).replace('\\','/')).stem
  if cid not in text_by_camera:continue
  source=Path(row['labell3d_image_binding']);target=images/(cid+source.suffix.lower())
  if source.resolve()!=target.resolve():
   try:os.link(source,target)
   except OSError:shutil.copy2(source,target)
 csv_path=inputs/'cameras.csv';fields=list(dict.fromkeys(k for row in rows for k in row))
 with csv_path.open('w',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 atomic_json(inputs/'source-provenance.json',provenance)
 return labels,images,csv_path


