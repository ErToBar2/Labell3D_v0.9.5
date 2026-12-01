/* Label-file import and planning. No project state is changed until a plan is applied. */
function Labell3dImports(C,E,R){
 'use strict';
 const LIMIT=64*1024*1024,MAX_FILES=20000,copy=x=>JSON.parse(JSON.stringify(x));
 const path=x=>String(x||'').replace(/\\/g,'/').replace(/^\.\//,'').toLowerCase(),base=x=>path(x).split('/').pop(),stem=x=>base(x).replace(/\.[^.]+$/,'');
 const check=cancel=>{if(cancel())throw Error('Cancelled');},pause=()=>new Promise(r=>setTimeout(r,0));
 function calibrationEqual(a,b){
   if(a.width!==b.width||a.height!==b.height)return false;
   const values=c=>[...c.center,...c.r,...['fx','fy','cx','cy','skew','k1','k2','k3','k4','t1','t2'].map(k=>c[k]||0)],av=values(a),bv=values(b);
   return av.every((v,i)=>Math.abs(v-bv[i])<=1e-7*Math.max(1,Math.abs(v),Math.abs(bv[i])));
 }
 function matcher(cameras){
   const ids=new Map(cameras.map(c=>[c.id,c])),paths=new Map(),suffixes=new Map(),basenames=new Map(),stems=new Map();
   const append=(map,key,c)=>{if(!map.has(key))map.set(key,[]);if(!map.get(key).includes(c))map.get(key).push(c);};
   for(const c of cameras){const name=path(c.path),parts=name.split('/');append(paths,name,c);append(basenames,base(name),c);append(stems,stem(name),c);for(let i=1;i<parts.length-1;i++)append(suffixes,parts.slice(i).join('/'),c);}
   const unique=(list,reference)=>{if(list.length===1)return list[0];const error=Error(list.length?'Ambiguous image: '+reference+'. Use matching relative paths or a camera ID.':'No calibrated camera matches '+reference+'. Load the matching camera CSV first.');error.code='unmatched';throw error;};
   return ref=>{
     let c=ref.id?ids.get(String(ref.id)):null;const name=ref.path||ref.id||'',normalized=path(name);
     if(!c){let choices=paths.get(normalized)||suffixes.get(normalized)||[];
       if(!choices.length&&normalized.includes('/')){const parts=normalized.split('/');for(let i=1;i<parts.length-1;i++){const match=paths.get(parts.slice(i).join('/'));if(match){choices=match;break;}}}
       if(!choices.length)choices=basenames.get(base(name))||[];
       if(!choices.length&&ref.allowStem){
         choices=stems.get(stem(name))||[];
         if(choices.length>1){const parts=normalized.replace(/\.[^/.]+$/,'').split('/'),ranked=choices.map(camera=>{const other=path(camera.path).replace(/\.[^/.]+$/,'').split('/');let score=0;while(score<parts.length&&score<other.length&&parts.at(-1-score)===other.at(-1-score))score++;return {camera,score};}).sort((a,b)=>b.score-a.score);if(ranked[0].score>=2&&ranked[0].score>ranked[1].score)choices=[ranked[0].camera];}
       }c=unique(choices,name);
     }
     if(ref.width!==undefined&&(c.width!==Number(ref.width)||c.height!==Number(ref.height)))throw Error('Image dimensions differ from calibration: '+name);
     return c;
   };
 }
 function rebindLabels(labels,previous,next){
   const resolve=matcher(next),old=new Map(previous.map(c=>[c.id,c]));
   return labels.map(original=>{const label=copy(original);if(label.source.kind==='2d'){const camera=old.get(label.source.cameraId),matched=resolve({id:label.source.cameraId,path:camera?.path,width:camera?.width,height:camera?.height});label.source.cameraId=matched.id;label.source.points=polygon(label.source.points,matched);label.source.reviewed=false;label.world=[];}delete label.diagnostics;delete label.candidates;delete label.calculatedWith;delete label.measurement;delete label.damageGroup;delete label.source.review;label.projections=[];label.status='source';label.reviewed=false;delete label.jobId;return label;});
 }
 function matchImageFiles(cameras,files){
   const byName=new Map(),byPath=new Map();for(const file of files){const name=path(file.webkitRelativePath||file.name);byPath.set(name,file);const key=base(name);if(!byName.has(key))byName.set(key,[]);byName.get(key).push(file);}
   const matched=[],ambiguous=[];
   for(const camera of cameras){const name=path(camera.path);let file=byPath.get(name);if(!file){const candidates=byName.get(base(name))||[];if(candidates.length===1)file=candidates[0];else if(candidates.length>1){const parts=name.split('/');const ranked=candidates.map(file=>{const other=path(file.webkitRelativePath||file.name).split('/');let score=0;while(score<parts.length&&score<other.length&&parts.at(-1-score)===other.at(-1-score))score++;return {file,score};}).sort((a,b)=>b.score-a.score);if(ranked[0].score>=2&&ranked[0].score>ranked[1].score)file=ranked[0].file;else ambiguous.push(camera.id);}}if(file)matched.push([camera.id,file]);}
   return {matched,ambiguous};
 }
 async function unzip(bytes,cancel=()=>false){
   const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);let end=-1;
   for(let p=bytes.length-22;p>=Math.max(0,bytes.length-65557);p--)if(view.getUint32(p,true)===0x06054b50&&p+22+view.getUint16(p+20,true)===bytes.length){end=p;break;}
   if(end<0)throw Error('ZIP end record is missing.');
   const count=view.getUint16(end+10,true),size=view.getUint32(end+12,true),start=view.getUint32(end+16,true);
   if(view.getUint16(end+4,true)||view.getUint16(end+6,true)||count!==view.getUint16(end+8,true)||count===65535||start+size>end)throw Error('Multi-volume and ZIP64 archives are not supported.');
   if(count>MAX_FILES)throw Error('Archive has too many entries.');
   const decoder=new TextDecoder('utf-8',{fatal:true}),files=[],seen=new Set();let pos=start,total=0;
   for(let i=0;i<count;i++){
     check(cancel);if(pos+46>end||view.getUint32(pos,true)!==0x02014b50)throw Error('Invalid ZIP directory.');
     const flags=view.getUint16(pos+8,true),method=view.getUint16(pos+10,true),crc=view.getUint32(pos+16,true),compressed=view.getUint32(pos+20,true),length=view.getUint32(pos+24,true),nameSize=view.getUint16(pos+28,true),extra=view.getUint16(pos+30,true),comment=view.getUint16(pos+32,true),offset=view.getUint32(pos+42,true);
     if(pos+46+nameSize+extra+comment>start+size)throw Error('Truncated ZIP directory.');
     const name=decoder.decode(bytes.subarray(pos+46,pos+46+nameSize)).replace(/\\/g,'/');pos+=46+nameSize+extra+comment;
     if(name.startsWith('/')||/^[a-z]:/i.test(name)||name.split('/').includes('..'))throw Error('Unsafe path in ZIP.');
     if(!/\.(json|txt)$/i.test(name)||base(name)==='readme.txt')continue;
     if(seen.has(path(name)))throw Error('Duplicate archive path: '+name);seen.add(path(name));
     total+=length;if(total>LIMIT)throw Error('Uncompressed label files exceed 64 MB.');
     if(flags&1)throw Error('Encrypted ZIP files are not supported.');if(![0,8].includes(method))throw Error('Use a stored or DEFLATE ZIP archive.');
     if(offset+30>start||view.getUint32(offset,true)!==0x04034b50)throw Error('Invalid ZIP file header.');
     const begin=offset+30+view.getUint16(offset+26,true)+view.getUint16(offset+28,true);if(begin+compressed>start)throw Error('ZIP file data is truncated.');
     let data=bytes.subarray(begin,begin+compressed);
     if(method===8){
       let stream;try{stream=new Blob([data]).stream().pipeThrough(new DecompressionStream('deflate-raw'));}catch{throw Error('This browser cannot open compressed ZIPs. Extract the labels and select their JSON/TXT files.');}
       const reader=stream.getReader(),parts=[];let n=0;try{while(true){check(cancel);const result=await reader.read();if(result.done)break;n+=result.value.length;if(n>length||n>LIMIT)throw Error('ZIP decompressed size exceeds its declared limit.');parts.push(result.value);}}catch(error){await reader.cancel().catch(()=>{});throw error;}
       data=new Uint8Array(n);let k=0;for(const part of parts){data.set(part,k);k+=part.length;}
     }
     if(data.length!==length||E.crc32(data)!==crc)throw Error('ZIP checksum or size mismatch: '+name);
     files.push({name,text:decoder.decode(data)});if(i%32===0)await pause();
   }
   check(cancel);return files;
 }
 async function readFiles(files,progress=()=>{},cancel=()=>false){
   if(files.length>MAX_FILES)throw Error('Select at most 20,000 files.');let total=0;const entries=[];
   for(let i=0;i<files.length;i++){
     check(cancel);const item=files[i],file=item.file||item,name=item.name||file.name;
     if(!/\.(json|txt|zip)$/i.test(name)||base(name)==='readme.txt')continue;
     total+=file.size;if(total>LIMIT)throw Error('Selected label files exceed 64 MB.');
     const bytes=new Uint8Array(await file.arrayBuffer());check(cancel);
     if(/\.zip$/i.test(name)){const nested=await unzip(bytes,cancel);for(const entry of nested)entries.push({...entry,name:name+'/'+entry.name});}
     else entries.push({name,text:new TextDecoder('utf-8',{fatal:true}).decode(bytes).replace(/^\uFEFF/,'')});
     progress({percent:Math.round((i+1)/files.length*35),message:'Reading label files '+(i+1)+' / '+files.length});
   }
   if(!entries.length)throw Error('No JSON or TXT label files found.');
   if(entries.length>MAX_FILES||entries.reduce((n,e)=>n+new TextEncoder().encode(e.text).length,0)>LIMIT)throw Error('Expanded label selection exceeds the import limits.');
   check(cancel);return entries;
 }
 function polygon(points,camera){
   if(!Array.isArray(points))throw Error('Polygon vertices are missing.');
   points=points.map(p=>Array.isArray(p)?p.map(Number):p);
   if(points.length>3&&JSON.stringify(points[0])===JSON.stringify(points.at(-1)))points.pop();
   if(!C.validPolygon(points)||points.some(p=>p[0]<0||p[1]<0||p[0]>camera.width||p[1]>camera.height))throw Error('Invalid, crossing or out-of-frame polygon in '+camera.id);
   return points;
 }
 function signature(l){const round=p=>p.map(v=>Math.round(v*1e7)/1e7);return JSON.stringify([l.classId,l.source.kind,l.source.cameraId||'',(l.source.kind==='2d'?l.source.points:l.world).map(round)]);}
 async function plan(entries,context={},options={},progress=()=>{},cancel=()=>false){
   const replace=options.mode==='replace',classes=copy(context.classes||[]),cameras=(context.cameras||[]).map(C.prepareCamera),existing=replace?[]:copy(context.labels||[]),records=[],errors=[],warnings=[],formats=new Set();
   const reportError=(name,e)=>{if(e.message==='Cancelled')throw e;errors.push(name+': '+e.message);};
   let skipped=0,newCameras=0,sourceMesh=null;const docs=[];
   for(const entry of entries)if(/\.json$/i.test(entry.name)){try{docs.push({...entry,data:JSON.parse(entry.text.replace(/^\uFEFF/,''))});}catch(e){reportError(entry.name,Error('Invalid JSON: '+e.message));}}
   const native=docs.filter(e=>['labell3d.project.v1','labell3d.labels.v1'].includes(e.data?.schema));
   if(!cameras.length){for(const {data} of native)for(const raw of data.cameras||[]){try{const c=C.prepareCamera(raw),old=cameras.find(v=>v.id===c.id);if(old&&!calibrationEqual(old,c))throw Error('Conflicting imported calibration: '+c.id);if(!old){cameras.push(c);newCameras++;}}catch(e){reportError('Calibration',e);}}}
   const findCamera=matcher(cameras),palette=['#d75d64','#df984d','#398eb7','#b09a42','#5c9a81','#747fb5'];
   function classId(name,color,preferred){
     if(typeof name!=='string'||!name.trim())throw Error('Class name is missing.');name=name.trim();if(name.length>120)throw Error('Class name exceeds 120 characters.');
     const found=classes.filter(c=>c.name===name);if(found.length>1)throw Error('Ambiguous class name '+name+'. Rename duplicate workspace classes first.');if(found.length)return found[0].id;
     let id=Number(preferred);if(!Number.isSafeInteger(id)||id<1||classes.some(c=>c.id===id))id=Math.max(0,...classes.map(c=>c.id))+1;
     classes.push({id,name,color:/^#[0-9a-f]{6}$/i.test(color||'')?color:palette[(classes.length)%palette.length]});return id;
   }
   function accept(name,fn){try{check(cancel);fn();}catch(e){if(e.code==='unmatched'&&options.skipUnmatched){skipped++;warnings.push(name+': '+e.message);}else reportError(name,e);}}
   function sourceRecord({id,className,color,preferred,ref,points,normalized=false,reviewed=false,provenance='imported',group,damageId,info}){
     const camera=findCamera(ref),pixels=normalized?points.map(p=>[p[0]*camera.width,p[1]*camera.height]):points,category=classId(className,color,preferred);
     if(records.length>=100000)throw Error('Import exceeds 100,000 annotations.');
     const record={id:String(id),classId:category,source:{kind:'2d',cameraId:camera.id,points:polygon(pixels,camera),reviewed:!!reviewed,provenance},world:[],projections:[],status:'source',reviewed:!!reviewed,importInfo:info,importGroup:group};if(typeof damageId==='string'&&R)record.damageGroup={id:damageId,method:'imported-identity',geometryKey:R.groupGeometryKey(record)};records.push(record);
   }
   function related(list,name){
     if(!list.length)return null;const parts=path(name).split('/');
     const ranked=list.map(e=>{const other=path(e.name).split('/');let n=0;while(n<parts.length-1&&n<other.length-1&&parts[n]===other[n])n++;return {e,n};}).sort((a,b)=>b.n-a.n);
     if(ranked.length>1&&ranked[0].n===ranked[1].n)throw Error('Ambiguous class/manifest files for '+name+'. Import datasets separately.');return ranked[0].e;
   }
   const manifests=docs.filter(e=>e.data?.schema==='labell3d.export-manifest.v1'),classFiles=entries.filter(e=>base(e.name)==='classes.txt');
   for(let index=0;index<docs.length;index++){
     check(cancel);const {name,data}=docs[index];
     if(data?.schema==='labell3d.export-manifest.v1')continue;
     if(['labell3d.project.v1','labell3d.labels.v1'].includes(data?.schema)){
       formats.add('Labell3d');
       try{
         if(!Array.isArray(data.classes)||!Array.isArray(data.labels)||!Array.isArray(data.cameras))throw Error('Native labels need classes, labels and cameras arrays.');
         if(new Set(data.classes.map(c=>c.id)).size!==data.classes.length||new Set(data.cameras.map(c=>c.id)).size!==data.cameras.length)throw Error('Duplicate class or camera IDs in native file.');
         if(data.mesh?.sha256&&context.mesh?.sha256&&data.mesh.sha256!==context.mesh.sha256)throw Error('The source mesh fingerprint differs from this project. Open the matching project first.');
         if(!sourceMesh&&data.mesh)sourceMesh=copy(data.mesh);
         const inputClasses=new Map(data.classes.map(c=>[c.id,c])),inputCameras=new Map(data.cameras.map(c=>[c.id,C.prepareCamera(c)]));
         const resolve=id=>{const original=inputCameras.get(id),current=findCamera({id,path:original?.path,width:original?.width,height:original?.height});if(original&&!calibrationEqual(original,current))throw Error('Calibration differs for '+id+'. Use the matching CSV/project.');return current;};
         if(data.labels.length+records.length>100000)throw Error('Import exceeds 100,000 annotations.');
         for(const [recordIndex,raw] of data.labels.entries()){accept(name+' / '+raw.id,()=>{
           if(typeof raw.id!=='string'||!raw.id||!['2d','3d'].includes(raw.source?.kind)||!Array.isArray(raw.world)||!Array.isArray(raw.projections))throw Error('Invalid native annotation.');
           const sourceClass=inputClasses.get(raw.classId);if(!sourceClass)throw Error('Unknown annotation class.');
           const l=copy(raw);l.classId=classId(sourceClass.name,sourceClass.color,sourceClass.id);
           if(l.world.length&&(l.world.length<3||l.world.length>2000||l.world.some(p=>!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite))))throw Error('Invalid world polygon.');
           if(l.source.kind==='3d'&&l.world.length<3)throw Error('3D source geometry is missing.');
           const seen=new Set();if(l.source.kind==='2d'){const c=resolve(l.source.cameraId);l.source.cameraId=c.id;l.source.points=polygon(l.source.points,c);seen.add(c.id);}
           for(const p of [...l.projections,...(l.candidates||[]).filter(p=>!l.projections.some(q=>q===p))]){const c=resolve(p.cameraId);if(l.projections.includes(p)){if(seen.has(c.id))throw Error('Duplicate camera observation.');seen.add(c.id);}p.cameraId=c.id;p.points=polygon(p.points,c);}
           if(l.diagnostics){for(const p of l.diagnostics){const c=resolve(p.cameraId);p.cameraId=c.id;if(!C.validPolygon(p.points))throw Error('Invalid clipped-view diagnostic.');p.unprojectable=true;}}
           if(['queued','running'].includes(l.status))l.status='cancelled';if(!['source','complete','failed','cancelled'].includes(l.status))l.status=l.projections.length?'complete':'source';delete l.jobId;
           l.importInfo={format:'Labell3d',file:name,originalId:raw.id};records.push(l);
         });if(recordIndex%128===0){await pause();check(cancel);}}
       }catch(error){reportError(name,error);}
     }else if(Array.isArray(data?.images)&&Array.isArray(data?.annotations)&&Array.isArray(data?.categories)){
       formats.add('COCO');const cats=new Map(data.categories.map(c=>[String(c.id),c])),images=new Map(data.images.map(im=>[String(im.id),im]));
       if(cats.size!==data.categories.length||images.size!==data.images.length){reportError(name,Error('Duplicate COCO category/image IDs.'));continue;}
       for(const [aIndex,ann] of data.annotations.entries()){accept(name+' / annotation '+(ann.id??aIndex),()=>{
         const im=images.get(String(ann.image_id)),category=cats.get(String(ann.category_id));if(!im||!category)throw Error('Missing COCO image or category.');
         const mapping=(data.labell3d_image_mapping||[]).find(m=>m.cameraId===im.camera_id||m.imageFile===im.file_name);
         let parts=ann.segmentation;
         if(parts&&!Array.isArray(parts))throw Error('COCO raster/RLE masks are unsupported; export polygon segmentation.');
         if(!parts?.length){if(!Array.isArray(ann.bbox)||ann.bbox.length!==4||!ann.bbox.every(Number.isFinite)||ann.bbox[2]<=0||ann.bbox[3]<=0)throw Error('COCO annotation has no polygon or valid bounding box.');const [x,y,w,h]=ann.bbox;parts=[[x,y,x+w,y,x+w,y+h,x,y+h]];}
         if(typeof parts[0]==='number')parts=[parts];
         for(const [part,flat] of parts.entries()){
           if(!Array.isArray(flat)||flat.length<6||flat.length%2||!flat.every(Number.isFinite))throw Error('Invalid COCO polygon vertices.');
           sourceRecord({id:'COCO-'+(ann.labell3d_id||ann.id||aIndex)+'-'+part,className:category.name,preferred:category.id,color:category.color,ref:{id:im.camera_id||mapping?.cameraId,path:mapping?.sourcePath||im.labell3d_source_path||im.file_name,width:im.width,height:im.height},points:Array.from({length:flat.length/2},(_,i)=>flat.slice(i*2,i*2+2)),damageId:ann.labell3d_grouped?ann.damage_id:undefined,reviewed:ann.reviewed,provenance:ann.provenance||'imported',group:ann.labell3d_id?name+':'+ann.labell3d_id+':'+part:undefined,info:{format:'COCO',file:name,originalId:ann.id,part}});
         }
       });if(aIndex%128===0){await pause();check(cancel);}}
     }else if(Array.isArray(data?.shapes)&&data.imageWidth&&data.imageHeight){
       formats.add('LabelMe');let manifest;try{manifest=related(manifests,name)?.data;}catch(e){reportError(name,e);continue;}
       const mapping=manifest?.images?.find(m=>base(m.labelFile)===base(name));
       for(const [shapeIndex,shape] of data.shapes.entries()){accept(name+' / shape '+(shapeIndex+1),()=>{
         let points=shape.points;if(shape.shape_type==='rectangle'&&points?.length===2){const [a,b]=points;points=[[a[0],a[1]],[b[0],a[1]],[b[0],b[1]],[a[0],b[1]]];}else if(shape.shape_type&&shape.shape_type!=='polygon')throw Error('Only LabelMe polygons and rectangles are supported.');
         const m=manifest?.observations?.filter(o=>o.cameraId===mapping?.cameraId)?.[shapeIndex];
         sourceRecord({id:shape.labell3d_id||'LM-'+stem(name)+'-'+shapeIndex,className:shape.label,preferred:shape.labell3d_class_id,color:manifest?.classes?.find(c=>c.name===shape.label)?.color,ref:{id:mapping?.cameraId,path:mapping?.sourcePath||data.imagePath||stem(name),width:data.imageWidth,height:data.imageHeight},points,damageId:shape.flags?.labell3d_grouped?shape.labell3d_damage_id:undefined,reviewed:shape.flags?.labell3d_reviewed??m?.reviewed,provenance:shape.flags?.labell3d_projected?'projected':m?.provenance||'imported',group:shape.labell3d_id?(name.slice(0,name.lastIndexOf('/'))||'labelme')+':'+shape.labell3d_id:undefined,info:{format:'LabelMe',file:name,originalId:shape.labell3d_id,groupId:shape.group_id}});
       });if(shapeIndex%128===0){await pause();check(cancel);}}
     }else reportError(name,Error('Unrecognized JSON schema. Use native Labell3d, COCO or LabelMe polygons.'));
     progress({percent:35+Math.round((index+1)/Math.max(1,docs.length)*30),message:'Validating JSON labels'});await pause();
   }
   // Snapshot workspace order: classes created during this import must not shift YOLO indices.
   const yoloClasses=copy(context.classes||[]),inferredClasses=new Map();
   const txt=entries.filter(e=>/\.txt$/i.test(e.name)&&!['classes.txt','readme.txt'].includes(base(e.name)));
   for(const [fileIndex,{name,text}] of txt.entries()){
     check(cancel);formats.add('YOLO');let manifest,names,mapping;
     try{manifest=related(manifests,name)?.data;const classFile=related(classFiles,name);names=manifest?.classes?.map(c=>c.name)||classFile?.text.replace(/^\uFEFF/,'').split(/\r?\n/).map(v=>v.trim());while(names?.length&&!names.at(-1))names.pop();if((manifest||classFile)&&(!names?.length||names.some(n=>typeof n!=='string'||!n.trim())))throw Error('YOLO class metadata must contain one non-empty name per class.');mapping=manifest?.images?.find(m=>base(m.labelFile)===base(name));}catch(e){reportError(name,e);continue;}
     const lines=text.replace(/^\uFEFF/,'').split(/\r?\n/).filter(v=>v.trim()&&!v.trim().startsWith('#'));
     for(const [lineIndex,line] of lines.entries()){accept(name+' / line '+(lineIndex+1),()=>{
       const values=line.trim().split(/\s+/).map(Number),index=values.shift();if(!Number.isSafeInteger(index)||index<0||(names&&index>=names.length)||values.length<6||values.length%2||values.some(v=>!Number.isFinite(v)||v<0||v>1))throw Error('Expected class index and at least three normalized x/y pairs. Detection boxes and masks need conversion to polygons.');
       const category=names?{name:names[index],...manifest?.classes?.[index]}:yoloClasses[index]||{name:'YOLO class '+index};
       if(!names)inferredClasses.set(index,category.name);
       const m=manifest?.observations?.filter(o=>o.cameraId===mapping?.cameraId)?.[lineIndex];
       sourceRecord({id:m?.labelId||'YOLO-'+stem(name)+'-'+lineIndex,className:category.name,preferred:category.id,color:category.color,ref:{id:mapping?.cameraId,path:mapping?.sourcePath||name,width:mapping?.width,height:mapping?.height,allowStem:!mapping},points:Array.from({length:values.length/2},(_,i)=>values.slice(i*2,i*2+2)),normalized:true,damageId:m?.physicalGroup?m.damageId:undefined,reviewed:m?.reviewed,provenance:m?.provenance||'imported',group:m?.labelId?(related(manifests,name)?.name||'manifest')+':'+m.labelId:undefined,info:{format:'YOLO',file:name,line:lineIndex+1,originalId:m?.labelId,sourceClassIndex:index}});
     });if(lineIndex%128===0){await pause();check(cancel);}}
     progress({percent:65+Math.round((fileIndex+1)/Math.max(1,txt.length)*20),message:'Validating YOLO labels'});await pause();
   }
   if(inferredClasses.size)warnings.push('YOLO class metadata was not supplied. Using zero-based workspace class order; unknown indices get a numeric class name. Mapping: '+[...inferredClasses].sort((a,b)=>a[0]-b[0]).map(([index,name])=>index+' = '+name).join(', ')+'. Include classes.txt to use a different mapping.');
   if(records.length>100000)throw Error('Import exceeds 100,000 source annotations.');
   const groups=new Map(),combined=[];
   for(const record of records){check(cancel);const key=record.importGroup?record.importGroup+':'+record.classId:null,old=key&&groups.get(key);delete record.importGroup;
     if(old&&!([old.source,...old.projections].some(p=>p.cameraId===record.source.cameraId))){
       const observation={...record.source};delete observation.kind;
       if(record.source.provenance==='manual'&&old.source.provenance!=='manual'){const prior={...old.source};delete prior.kind;old.source=record.source;old.projections.push(prior);}else old.projections.push(observation);
       old.reviewed=old.reviewed&&record.reviewed;old.status='complete';
     }else{combined.push(record);if(key)groups.set(key,record);}
   }
   const ids=new Set(existing.map(l=>l.id)),signatures=new Set(existing.map(signature)),added=[],usedCameras=new Set();let duplicates=0,renamed=0;
   for(let i=0;i<combined.length;i++){
     check(cancel);const l=combined[i],sig=signature(l);if(signatures.has(sig)){duplicates++;continue;}
     const original=String(l.id).replace(/[\x00-\x1f]/g,'').slice(0,180)||'Imported';let id=original,n=2;while(ids.has(id))id=original+'-import-'+n++;if(id!==l.id)renamed++;l.id=id;ids.add(id);signatures.add(sig);added.push(l);
     if(l.source.kind==='2d')usedCameras.add(l.source.cameraId);for(const p of l.projections)usedCameras.add(p.cameraId);
     if(i%100===0){progress({percent:85+Math.round((i+1)/Math.max(1,combined.length)*15),message:'Resolving annotation identities'});await pause();}
   }
   if(!formats.size)errors.push('No supported label dataset found.');
   if(sourceMesh&&context.mesh&&!sourceMesh.sha256&&!context.mesh.sha256&&added.some(l=>l.world.length))warnings.push('Mesh fingerprints are unavailable; imported world geometry assumes the same coordinate frame.');
   check(cancel);return {ok:errors.length===0,labels:existing.concat(added),classes,cameras,addedIds:added.map(l=>l.id),sourceMesh,errors:errors.slice(0,100),errorCount:errors.length,warnings:warnings.slice(0,100),formats:[...formats],summary:{added:added.length,total:existing.length+added.length,duplicates,renamed,skipped,images:usedCameras.size,newClasses:classes.length-(context.classes?.length||0),newCameras,replaced:replace?(context.labels?.length||0):0}};
 }
 return {plan,readFiles,unzip,matcher,calibrationEqual,rebindLabels,matchImageFiles,signature};
}
if(typeof module!=='undefined'&&module.exports)module.exports=Labell3dImports(require('./core.js'),require('./exports.js'),require('./review.js'));
else globalThis.L3Import=Labell3dImports(L3,L3Export,L3Review);
