/* Optional loopback project service. The portable HTML remains usable without it. */
(()=>{'use strict';
const $=id=>globalThis.Labell3d?.element?.(id)||document.getElementById(id),app=()=>globalThis.Labell3d;
let token='',available=false,description=null,attaching=false,activeRun='',viewMode='auto',pollTimer=null,tileIndex=0,tileData=null,tileBitmap=null,maskBitmap=null,tileGeneration=0;
const cameraCache=new Map(),cameraPending=new Set();let reviewStage='projection',surfaces=[],tileView={zoom:1,x:0,y:0},tileDrag=null;
const cacheKey=c=>activeRun+'/'+cameraId(c);
async function api(path,data){const response=await fetch('/api/'+path,{method:data===undefined?'GET':'POST',headers:data===undefined?{}:{'Content-Type':'application/json','X-Labell3d':token},body:data===undefined?undefined:JSON.stringify(data)});const value=await response.json();if(!response.ok)throw Error(value.error||'Local project request failed');return value;}
const fieldData=form=>Object.fromEntries(new FormData(form));
function fail(id,error){$(id).textContent=error.message||String(error);app().toast(error.message||String(error));}
async function assetFile(a){const response=await fetch(a.url);if(!response.ok)throw Error('Cannot read '+a.name);const file=new File([await response.blob()],a.name,{lastModified:a.lastModified});Object.defineProperty(file,'webkitRelativePath',{value:(a.logicalPath||a.path).replace(/\\/g,'/')});return file;}
function requireLocal(){if(available)return true;$('local-status').textContent='Start Labell3d.bat for full projects and processing. This HTML file can save annotations as JSON.';$('local-dialog').showModal();return false;}
async function bindImages(d){const byStem=new Map(Object.entries(d.images).map(([k,v])=>[k.toLowerCase(),v]));const entries=[];for(const cam of app().state.cameras){const stem=cam.id.replace(/\\/g,'/').split('/').at(-1).replace(/\.[^.]+$/,'').toLowerCase(),a=byStem.get(stem);if(a)entries.push([cam.id,{name:a.name,size:a.size,lastModified:a.lastModified,localPath:a.path,localUrl:new URL(a.url,location.href).href}]);}await app().bindLocalImages(entries,d.report);}
function selectedRun(){return description?.runs?.find(run=>run.id===$('pipeline-run').value);}
function updateDatasetChoices(){
 const run=selectedRun(),select=$('pipeline-view-variant');select.innerHTML='';
 for(const [key,value] of Object.entries(run?.result?.datasets|| (run?.result?{dataset:{dataset:run.result.dataset}}:{}))){const o=document.createElement('option');o.value=key;o.textContent=key==='dataset'?'Current export':key;select.append(o);}
 $('pipeline-tiles').disabled=!!description?.project?.publication||select.options.length===0;
 $('pipeline-benchmark-review').hidden=$('pipeline-benchmark-export').hidden=!(run?.status==='complete'&&run.result?.prediction3d);
 if([...select.options].some(o=>o.value==='C'))select.value='C';
 const parent=run?.result?.parentJob||run?.id,prefix=parent+'/',reviews=L3Local.project?.reviews||{};
 const accepted=Object.entries(reviews).some(([key,value])=>key.startsWith(prefix)&&key.endsWith('/image')&&value==='accepted');
 const option=$('pipeline-variant').querySelector('option[value="D"]');option.disabled=!accepted;option.textContent=accepted?'D · manually accepted images':'D · after manual review (no accepted images yet)';
 if(!accepted&&$('pipeline-variant').value==='D')$('pipeline-variant').value='ABC';
 syncDatasetPolicy();
}
async function revise(change){
 const job=activeRun;try{await save();await api('geometry-revision',{job,change});$('revision-progress').textContent='Building corrected surface…';
 while(true){await new Promise(resolve=>setTimeout(resolve,1200));const status=await api('revision-status?job='+encodeURIComponent(job));$('revision-progress').textContent=status.stage||status.error||status.status;app().activity(status.stage||status.status,status.percent||0);if(status.status==='failed')throw Error(status.error);if(status.status==='complete'){await refresh();L3Local.invalidateExact();await L3GroupReview.attach(job);await L3GroupReview.select(change.group,{focusGroup:false});app().drawAll();$('revision-progress').textContent='Revision saved · '+status.views+' visible views recalculated';app().toast('Geometry revision saved. Review the changed labels before exporting D.');break;}}
 }catch(error){$('revision-progress').textContent=error.message;app().toast(error.message);}
}
function syncDatasetPolicy(){const form=$('pipeline-form'),choice=form.elements.datasetVariant.value;form.elements.quality.checked=!['A','B'].includes(choice);form.elements.rejectedPixels.value='ignore_255';form.elements.rejectedPixels.disabled=true;const reviewPolicy=$('review-rejected-labels');if(reviewPolicy){reviewPolicy.disabled=choice!=='D'||!!globalThis.L3ReleasedReview?.context;if(globalThis.L3ReleasedReview?.context)reviewPolicy.value='ignore_255';}}
function fillRuns(d){const select=$('pipeline-run'),previous=select.value||activeRun;select.innerHTML='';for(const run of d.runs||[]){const option=document.createElement('option');option.value=run.id;option.textContent=run.id+' · '+run.status;select.append(option);}if(previous&&[...select.options].some(o=>o.value===previous))select.value=previous;else{const completed=[...(d.runs||[])].reverse().find(r=>r.result);if(completed)select.value=completed.id;}updateDatasetChoices();}
// An empty run can mean either waiting for processing or deliberately editing
// originals. Preserve that intent instead of permanently disabling auto-open.
function openingReviewRun(d,saved){
 const complete=(d.runs||[]).filter(r=>r.status==='complete'&&r.result);
 if(saved?.mode==='editable')return null;
 const requested=complete.find(r=>r.id===(saved?.run||d.resumeReviewRun));
 if(requested)return requested;
 return !saved||saved.mode==='auto'?complete.at(-1)||null:null;
}
async function attach(d){
 attaching=true;
 try{
  exactCache.clear();exactPending.clear();frameCache.clear();framePending.clear();
  globalThis.L3GroupReview?.detach?.();cameraCache.clear();surfaces=[];activeRun='';
  const state=d.workspace||{schema:'labell3d.project.v1',name:d.project.name,classes:app().state.classes,labels:[],cameras:[],settings:{...app().state.settings},imageReviews:{},alignmentChecks:[]};
  viewMode=state.localView?.mode||(state.localView&&!state.localView.run?'editable':'auto');
  if(!await app().restoreProject(state))throw Error('Project opening was cancelled.');
  description=d;L3Local.project=d.project;
  if(!state.cameras?.length)await app().loadCameras(await assetFile(d.camera));
  await bindImages(d);
  if(d.model.length){app().activity('Loading model and textures',0);const files=[];for(const a of d.model)files.push(await assetFile(a));const obj=files.find(f=>/\.obj$/i.test(f.name));if(obj&&!await app().loadMesh(obj,files))throw Error('Model loading failed. Check the viewer message.');}
  app().setName(d.project.name);fillRuns(d);
  $('local-save').disabled=$('local-publication').disabled=false;const publication=!!d.project.publication;$('local-portable').disabled=$('local-update').disabled=publication;$('project-kind').textContent=publication?'PUBLICATION PROJECT':'LOCAL PROJECT';for(const button of $('pipeline-form').querySelectorAll?.('button[type=submit]')||[])button.disabled=publication;for(const id of ['quality-repair','quality-restore','pipeline-resume','pipeline-export','pipeline-cancel','pipeline-dataset'])$(id).disabled=publication;$('pipeline-folder').textContent=publication?'Download project JSON':'Download manifest';
  $('local-status').textContent=Object.keys(d.report.bindings).length+'/'+d.report.total+' images linked · '+d.report.excluded.length+' unregistered images excluded';
  const saved=state.localView;
  const run=openingReviewRun(d,saved);
  if(run){$('pipeline-run').value=run.id;updateDatasetChoices();await loadSurfaceList();reviewStage=saved?.stage||'projection';$('saved-run-indicator').hidden=!activeRun;}
  else $('saved-run-indicator').hidden=true;
  $('local-dialog').close();app().saved();app().resetHistory();app().queuePendingManual?.();app().drawAll();await globalThis.L3ReleasedReview?.attach();
 }finally{attaching=false;}
 app().recomputeStaleManual3D?.();
}
async function prepareSwitch(){if(L3Local.project){await save();return true;}return app().mayReplace();}
async function leaveProject(){if(!L3Local.project)return;await save();await api('close',{});description=null;exitReview();L3Local.project=null;$('local-save').disabled=$('local-publication').disabled=$('local-portable').disabled=$('local-update').disabled=true;}
function exitReview(){if(globalThis.L3Local?.publication)return app().toast('This document contains the saved publication labels.');viewMode='editable';globalThis.L3GroupReview?.detach?.();activeRun='';cameraCache.clear();exactCache.clear();exactPending.clear();frameCache.clear();framePending.clear();surfaces=[];app().state.scene.setSurfaceMesh([]);$('saved-run-indicator').hidden=true;app().drawAll();}

async function refresh(){description=await api('project');L3Local.project=description.project;fillRuns(description);return description;}
async function save(){await api('save',{workspace:app().projectData()});app().saved();}
async function remap(from,to){const d=await api('remap',{from,to});description=d;L3Local.project=d.project;await bindImages(d);app().toast(Object.keys(d.images).length+' images linked · '+d.report.excluded.length+' unregistered images excluded');}
async function poll(){clearTimeout(pollTimer);try{const status=await api('status');$('pipeline-status').textContent=status.stage||status.status;$('pipeline-log').textContent=status.log||'';const detail=status.detail;const progress=detail?.total?Math.round(detail.completed/detail.total*100):status.percent;app().activity((detail?.stage||status.stage||'Ready')+(detail?.eta_seconds>0?' · ~'+Math.ceil(detail.eta_seconds/60)+' min':''),Number.isFinite(progress)?progress:0);if(status.status==='running'){pollTimer=setTimeout(poll,1500);}else{if(status.error)$('pipeline-error').textContent=status.error;await refresh();if(status.job&&status.status==='complete')$('pipeline-run').value=status.job;}}catch(error){fail('pipeline-error',error);}}
function cameraId(camera){return camera.id.replace(/\\/g,'/').split('/').at(-1).replace(/\.[^.]+$/,'');}
function paintMask(ctx,mask,t,color,alpha){if(!mask)return;const m=L3Evidence.maskInfo(mask);if(!m.rw||!m.rh)return;ctx.save();ctx.fillStyle='rgba('+color.join(',')+','+(alpha/255)+')';let offset=0;const rect=(x,y,w,h)=>ctx.fillRect(t.x+(m.x+x)*t.scale,t.y+(m.y+y)*t.scale,w*t.scale,h*t.scale);for(let i=0;i<mask.counts.length;i++){const count=mask.counts[i];if(i%2&&count){let first=offset,last=offset+count,row=Math.floor(first/m.rw),column=first%m.rw;if(column){const n=Math.min(count,m.rw-column);rect(column,row,n,1);first+=n;row++;}const full=Math.floor((last-first)/m.rw);if(full){rect(0,row,m.rw,full);first+=full*m.rw;row+=full;}if(first<last)rect(0,row,last-first,1);}offset+=count;}ctx.restore();}
function visibleComponents(payload){return (payload?.candidates||[]).flatMap(c=>(c.components||[]).map(component=>({...component,region:c.region_id})));}
function drawImage(ctx,camera,t,options){if(!activeRun)return;const id=cameraId(camera),key=cacheKey(camera);if(cameraCache.has(key)||cameraPending.has(key))return;cameraPending.add(key);api('quality-preview',{job:activeRun,camera:id,thresholds:{}}).then(value=>{cameraCache.set(key,value);$('native-filter-preview').textContent=value.preview?.incompleteComponents?value.preview.incompleteComponents+' components need recalculation for this preview.':'Visible image preview updated.';while(cameraCache.size>8)cameraCache.delete(cameraCache.keys().next().value);app().drawAll();}).catch(error=>{cameraCache.set(key,{candidates:[]});app().toast(error.message);}).finally(()=>cameraPending.delete(key));}
// Compose one ROI overlay per visible camera. Removing accepted masks from the
// blackout prevents one rejected overlapping observation from hiding good data.
const drawRaw=drawImage;
const exactCache=new Map(),exactPending=new Map(),frameCache=new Map(),framePending=new Map();let exactGeneration=0,qualityPolicy='saved',sourceReviews={};
async function exportPreview(camera,variant='C',frameOnly=false,tileBox=null){
 const epoch=exactGeneration,job=activeRun,key=job+'/'+cameraId(camera)+'/'+variant+(frameOnly?'/frame':tileBox?'/tiles/'+JSON.stringify(tileBox):'');
 if(exactCache.has(key))return exactCache.get(key);
 if(exactPending.has(key))return exactPending.get(key);
 const task=api(frameOnly?'frame-preview':'export-preview',{job,camera:cameraId(camera),variant,tileBox}).then(data=>{if(job===activeRun&&epoch===exactGeneration)exactCache.set(key,data);return data;}).finally(()=>{if(exactPending.get(key)===task)exactPending.delete(key);});exactPending.set(key,task);return task;
}
function reviewFrame(camera){
 const job=activeRun,key=job+'/'+cameraId(camera),epoch=exactGeneration;
 if(frameCache.has(key))return Promise.resolve(frameCache.get(key));
 if(framePending.has(key))return framePending.get(key);
 const task=api('review-frame?job='+encodeURIComponent(job)+'&camera='+encodeURIComponent(cameraId(camera))).then(data=>{if(job===activeRun&&epoch===exactGeneration){frameCache.set(key,data);while(frameCache.size>128)frameCache.delete(frameCache.keys().next().value);}return data;}).finally(()=>{if(framePending.get(key)===task)framePending.delete(key);});framePending.set(key,task);return task;
}
function compositeImage(ctx,camera,t,options){
 if(!activeRun)return;const key=activeRun+'/'+cameraId(camera),data=frameCache.get(key);
 if(!data){if(!framePending.has(key))reviewFrame(camera).then(()=>app().drawAll()).catch(e=>{frameCache.set(key,{error:e.message});app().toast(e.message);});return;}
 if(data.error)return;
 L3GroupTools.drawMappings(ctx,data.mappings,t,{quality:options.quality,individual:app().displaySettings().showIndividualMapping,classes:app().state.classes,opacity:options.opacity??.2,active:globalThis.L3GroupReview?.activeId});
}

async function reviewRun(){
 const run=selectedRun();
 if(run?.result?.prediction3d){
  const button=$('pipeline-review'),caption=button.textContent;
  button.disabled=true;button.textContent='Preparing 3D review…';
  try{const review=await api('prediction-review',{job:run.id});window.location.assign(review.url);}
  finally{button.textContent=caption;button.disabled=false;}
  return;
 }
 reviewStage='projection';activeRun=$('pipeline-run').value;if(!activeRun)return;if(!description.runs.find(r=>r.id===activeRun)?.result)throw Error('This run has not finished.');$('saved-run-indicator').hidden=false;cameraCache.clear();await loadSurfaceList();app().state.scene.setSurfaceMesh([]);app().drawAll();$('pipeline-dialog').close();app().toast('All captured projections loaded. Q toggles quality; grey indicates ignored damage polygons.');}
function drawSurface(){}
async function loadSurfaceList(){
 if(selectedRun()?.result?.prediction3d){
  activeRun='';surfaces=[];
  $('pipeline-source').innerHTML='<option value="">All sources</option>';
  $('saved-run-indicator').hidden=true;
  globalThis.L3GroupReview?.detach?.();
  app().state.scene.setSurfaceMesh([]);app().state.scene.setEvidence([]);app().drawAll();
  return;
 }
 activeRun=$('pipeline-run').value;for(let i=0;i<10;i++){const parent=description?.runs?.find(r=>r.id===activeRun)?.result?.parentJob;if(!parent)break;activeRun=parent;}if(!activeRun)return;surfaces=(await api('surfaces?job='+encodeURIComponent(activeRun))).items;const select=$('pipeline-source');select.innerHTML='<option value="">All sources</option>';for(const item of surfaces){const o=document.createElement('option');o.value=item.id;o.textContent=item.cameraId+' · '+item.id.slice(-12)+' · '+item.status;select.append(o);}app().state.scene.setSurfaceMesh([]);app().state.scene.setEvidence([]);await globalThis.L3GroupReview?.attach?.(activeRun);const policy=await api('quality-policy?job='+encodeURIComponent(activeRun));qualityPolicy=policy.policy;sourceReviews=policy.sourceExclusions||{};$('quality-repair-status').textContent=L3Local.publication?'Recorded quality decisions. Reprocessing requires a working project.':policy.policy==='saved'?'Original saved quality is active.':policy.policy==='physical-group-quality-v2'?'Whole-group quality is active. Original annotations can be excluded in Review image.':'Foreground evidence repair is active.';}
async function showSurface(){if(!surfaces.length)await loadSurfaceList();$('saved-run-indicator').hidden=false;const id=$('pipeline-source').value||surfaces[0]?.id;if(id)await globalThis.L3GroupReview?.selectMember?.(id);$('pipeline-dialog').close();}
function qualityDetail(decision){
 const d=decision||{},m=d.geometry_metrics||d.metrics||{};return [d.status,...(d.reason_codes||[]).map(s=>s.replaceAll('_',' ')),Number.isFinite(m.logical_visible_pixels)?m.logical_visible_pixels+' pixels':'',Number.isFinite(m.transverse_width_p20_px)?'width '+m.transverse_width_p20_px.toFixed(1)+' px':'',Number.isFinite(m.whole_highlight_fraction)?'overexposed '+(100*m.whole_highlight_fraction).toFixed(1)+'%':''].filter(Boolean).join(' / ');
}
function addSourceQualityButton(rows,source){
 if(L3Local.publication||qualityPolicy!=='physical-group-quality-v2')return;
 const button=document.createElement('button'),ignored=sourceReviews[source.id]?.status==='ignored';button.textContent=ignored?'Retain original for training':'Ignore original for training';button.title='Applies to the whole group in this original image. Keeps the annotation editable.';
 button.onclick=async()=>{button.disabled=true;try{const status=ignored?'retained':'ignored';await api('source-quality',{job:activeRun,source:source.id,status});sourceReviews[source.id]={status};cameraCache.clear();L3Local.invalidateExact();await globalThis.L3GroupReview?.reloadQuality?.();app().drawAll();await showReview();}catch(error){app().toast(error.message);button.disabled=false;}};rows.lastElementChild.append(button);
}
async function showReview(){if(!activeRun)return;const camera=app().currentCamera();if(!camera)return;const data=await api('camera?job='+encodeURIComponent(activeRun)+'&camera='+encodeURIComponent(cameraId(camera)));const rows=$('native-review-rows');rows.innerHTML='';$('native-review-caption').textContent=cameraId(camera)+' · '+activeRun;const add=(title,key,detail)=>{const row=document.createElement('div');row.className='review-row';const text=document.createElement('div');const name=document.createElement('strong');name.textContent=title;text.append(name);const small=document.createElement('small');small.textContent=detail;text.append(small);row.append(text);const select=document.createElement('select');select.setAttribute('aria-label','Review '+title);for(const decision of ['unreviewed','accepted','needs-correction','rejected']){const option=document.createElement('option');option.value=decision;option.textContent=decision.replaceAll('-',' ');select.append(option);}select.value=L3Local.project.reviews[key]||'unreviewed';select.onchange=()=>{const decision=select.value;app().record('Review saved label',()=>{L3Local.project.reviews[key]=decision;});api('review',{key,decision}).then(result=>{L3Local.project.reviews=result.reviews;select.value=result.decision;}).catch(e=>app().toast(e.message));};row.append(select);rows.append(row);};add('Image',activeRun+'/'+cameraId(camera)+'/image','Review existing labels and check for missed damage.');for(const source of surfaces.filter(s=>s.cameraId===cameraId(camera))){add('Original '+source.id.slice(-8),activeRun+'/'+source.id+'/source',data.sourceBoundaryReviews?.[source.id]?.reason||'Original polygon');addSourceQualityButton(rows,source);add('Surface '+source.id.slice(-8),activeRun+'/'+source.id+'/surface',source.status+(source.reasons?.length?' · '+source.reasons.join(', '):''));}for(const candidate of data.candidates||[])for(const c of candidate.components||[])add(candidate.region_id.slice(-8)+' · component '+c.component_id,activeRun+'/'+cameraId(camera)+'/'+candidate.region_id+'/'+c.component_id,qualityDetail(c.decision)+((candidate.member_region_ids||[candidate.region_id]).map(r=>data.sourceBoundaryReviews?.[r]?.reason).filter(Boolean).map(t=>' / Source review: '+t).join('')));for(const row of (await api('groups?job='+encodeURIComponent(activeRun))).groups){const visible=row.sources.some(s=>s.cameraId===cameraId(camera))||(data.candidates||[]).some(c=>c.region_id===row.id||row.members.includes(c.region_id));if(!visible)continue;const box=document.createElement('div');box.className='review-row';const title=document.createElement('span');title.textContent='2D label · '+row.id;box.append(title);for(const decision of ['accepted','rejected']){const button=document.createElement('button');button.textContent=decision==='accepted'?'Accept label':'Reject label';button.onclick=async()=>{try{const result=await api('label-review',{job:activeRun,group:row.id,camera:cameraId(camera),decision});L3Local.project.reviews=result.reviews;L3Local.invalidateExact();app().drawAll();title.textContent='2D label · '+row.id+' · '+result.effective;}catch(e){app().toast(e.message);}};box.append(button);}rows.append(box);}if(!rows.children.length)rows.textContent='No saved labels in this image.';if(!$('native-review-dialog').open)$('native-review-dialog').show();}
async function showMetrics(){const data=await api('metrics?job='+encodeURIComponent($('pipeline-run').value)+'&source='+encodeURIComponent($('pipeline-source').value));$('metrics-status').textContent=data.publication?'Saved label geometry, classes and review state. Detailed processing metrics are separate.':data.exhaustive?'Every registered camera inventoried; all captured label footprints measured.':'Projection-stage metrics. Exhaustive image measurements are pending.';const list=$('metrics-files');list.replaceChildren();for(const file of data.files){const a=document.createElement('a');a.href=file.url;a.download=file.name;a.textContent=file.label;a.style.display='block';list.append(a);}$('metrics-summary').textContent=JSON.stringify({coverage:data.summary,selectedSurface:data.source},null,2);$('metrics-dialog').showModal();}
async function openTiles(data){const result=await api(data.released?'released-dataset':'dataset',data);tileIndex=0;$('tile-count').textContent=result.count+' tiles';if(!result.count){$('tile-dialog').close();app().toast('No tiles match this review queue.');return;}$('tile-dialog').showModal();await loadTile();}
async function loadTile(override){tileView={zoom:1,x:0,y:0};const generation=++tileGeneration;const data=override||await api('tile?index='+tileIndex);const blobs=await Promise.all([data.assets.image,data.assets.mask].map(async a=>(await fetch(a.url)).blob()));const bitmaps=await Promise.all(blobs.map(b=>createImageBitmap(b,{imageOrientation:'none'})));if(generation!==tileGeneration){bitmaps.forEach(b=>b.close());return;}tileBitmap?.close();maskBitmap?.close();[tileBitmap,maskBitmap]=bitmaps;tileData=data;$('tile-count').textContent=(tileIndex+1)+' / '+data.count;$('tile-decision').value=data.review;$('tile-prev').disabled=tileIndex===0;$('tile-next').disabled=tileIndex+1>=data.count;$('tile-caption').textContent=data.row.tile_id+' · '+data.row.foreground_pixels+' foreground · '+data.row.ignore_pixels+' ignore pixels · crop '+data.row.x+', '+data.row.y;globalThis.L3ReleasedReview?.tileLoaded(data);drawTile();}
function drawTile(){if(!tileBitmap)return;const canvas=$('tile-canvas'),w=canvas.clientWidth,h=canvas.clientHeight;canvas.width=w;canvas.height=h;const ctx=canvas.getContext('2d'),scale=Math.min(w/tileBitmap.width,h/tileBitmap.height)*tileView.zoom,x=(w-tileBitmap.width*scale)/2+tileView.x,y=(h-tileBitmap.height*scale)/2+tileView.y,t={x,y,scale};ctx.fillStyle='#222';ctx.fillRect(0,0,w,h);ctx.drawImage(tileBitmap,x,y,tileBitmap.width*scale,tileBitmap.height*scale);
 if($('tile-ignore').checked)L3GroupTools.drawRings(ctx,tileData.vectors?.ignore,t,{fill:'#88888860',stroke:'#000'});
 if($('tile-labels').checked)for(const row of tileData.labelRows||[]){const values=row.trim().split(/\s+/).map(Number),points=[];for(let i=1;i+1<values.length;i+=2)points.push([values[i]*tileBitmap.width,values[i+1]*tileBitmap.height]);const color=L3GroupTools.classColor(app().state.classes,values[0]+1);L3GroupTools.drawRings(ctx,[points],t,{fill:color+'40',stroke:color});}}

const L3Local=globalThis.L3Local={project:null,get openingProject(){return attaching;},get publication(){return !!description?.project?.publication;},poll,request:api,exportPreview,revise,get activeRun(){return activeRun;},openTiles,loadTile,showTile:loadTile,async reviewReleasedRun(job){$('pipeline-run').value=job;await reviewRun();},async gotoTile(index){tileIndex=index;await loadTile();},get tileData(){return tileData;},async releasedTiles(filters={}){await openTiles({released:true,filters});},async refreshRevision(job,group){await refresh();L3Local.invalidateExact();await L3GroupReview.attach(job);await L3GroupReview.select(group,{focusGroup:false});app().drawAll();$('revision-progress').textContent='Correction undone. Review changed views again.';},prefetchFrames(cameras){if(activeRun)for(const camera of cameras)reviewFrame(camera).catch(()=>{});},invalidateExact(){cameraCache.clear();exactGeneration++;exactCache.clear();exactPending.clear();frameCache.clear();framePending.clear();},
 async cameraPayload(camera){const key=cacheKey(camera);if(cameraCache.has(key))return cameraCache.get(key);const value=await api('quality-preview',{job:activeRun,camera:cameraId(camera),thresholds:{}});cameraCache.set(key,value);while(cameraCache.size>8)cameraCache.delete(cameraCache.keys().next().value);return value;},
 drawGroupCrop(item,ctx,members,isCurrent){exportPreview(item.camera,'C',true).then(data=>{if(!isCurrent())return;const scale=item.canvas.width/(item.box[2]-item.box[0]),t={x:-item.box[0]*scale,y:-item.box[1]*scale,scale};L3GroupTools.drawMappings(ctx,data.mappings,t,{classes:app().state.classes,individual:app().displaySettings().showIndividualMapping,quality:app().displaySettings().qualityFilter,opacity:app().displaySettings().opacity});}).catch(e=>app().toast(e.message));},
save,remap,showReview,exitReview,nextUnreviewed(){const cameras=app().state.cameras,current=cameras.findIndex(c=>c.id===app().currentCamera()?.id);for(let step=1;step<=cameras.length;step++){const camera=cameras[(current+step)%cameras.length];if(this.project.reviews[activeRun+'/'+cameraId(camera)+'/image']!=='accepted'){app().goCamera(camera.id);return;}}app().toast('Every registered image has a saved review.');},viewState(){return this.project?{run:activeRun,stage:reviewStage,mode:activeRun?'review':viewMode}:null;},tileKey(e){if(!$('tile-dialog').open)return false;const key=e.key.toLowerCase();if(key===app().state.settings.hotkeyPrevious&&!$('tile-prev').disabled)$('tile-prev').click();else if(key===app().state.settings.hotkeyNext&&!$('tile-next').disabled)$('tile-next').click();else if(key==='q'){$('tile-ignore').checked=!$('tile-ignore').checked;drawTile();}if(key!=='escape')e.preventDefault();return true;},get reviewActive(){return !!activeRun;},snapshot(){return this.project?{projectId:this.project.id,reviews:structuredClone(this.project.reviews||{}),remapping:structuredClone(this.project.remapping||[])}:null;},async restore(value){if(!this.project||value.projectId!==this.project.id)throw Error('History belongs to another project.');this.project.reviews=structuredClone(value.reviews);await api('reviews',{reviews:this.project.reviews});if(value.remapping&&JSON.stringify(value.remapping)!==JSON.stringify(this.project.remapping)){const rule=value.remapping[0]||{from:'',to:''};await remap(rule.from,rule.to);}if($('native-review-dialog').open)await showReview();if(tileData)$('tile-decision').value=this.project.reviews[tileData.reviewKey]||'unreviewed';},drawImage:compositeImage,drawSurface,async resolveCameras(cameras){if(!this.project||attaching)return;const d=await api('resolve',{cameras});description=d;await bindImages(d);}};
$('local-project').onclick=()=>{$('local-error').textContent='';if(L3Local.project){$('local-form').elements.project.value=L3Local.project.folder;$('local-form').elements.name.value=L3Local.project.name;const rule=L3Local.project.remapping?.[0]||{};$('local-form').elements.remap_from.value=rule.from||'';$('local-form').elements.remap_to.value=rule.to||'';for(const [key,value] of Object.entries(L3Local.project.assets))if($('local-form').elements[key])$('local-form').elements[key].value=value||'';}$('local-status').textContent=available?'Choose existing input files and a separate project folder.':'Start Labell3d.bat to use full projects.';$('local-dialog').showModal();};
$('local-form').onsubmit=async e=>{e.preventDefault();if(!requireLocal())return;try{$('local-create').disabled=true;if(!await prepareSwitch())return;await attach(await api('create',fieldData(e.target)));}catch(error){fail('local-error',error);}finally{$('local-create').disabled=false;}};
$('local-open').onclick=async()=>{if(!requireLocal())return;try{if(!await prepareSwitch())return;await attach(await api('open',{project:$('local-form').elements.project.value}));}catch(error){fail('local-error',error);}};
$('local-update').onclick=async()=>{try{await save();const fields=fieldData($('local-form'));const d=await api('assets',fields);await attach(d);if(fields.remap_from||fields.remap_to)await remap(fields.remap_from,fields.remap_to);}catch(e){fail('local-error',e);}};
$('local-save').onclick=()=>save().catch(e=>fail('local-error',e));
$('local-portable').onclick=async()=>{const destination=prompt('New folder for the complete portable project:');if(!destination)return;try{await save();app().activity('Copying and verifying all project data',0);const result=await api('portable',{destination});app().activity('Portable project saved',100);app().toast(result.folder);}catch(error){fail('local-error',error);}};
$('pipeline').onclick=()=>{if(!requireLocal())return;if(!L3Local.project)return $('local-project').click();const select=$('pipeline-class');select.innerHTML='';for(const c of app().state.classes){const o=document.createElement('option');o.value=c.id;o.textContent=c.name;select.append(o);}$('pipeline-dialog').show();refresh().catch(e=>fail('pipeline-error',e));};
$('pipeline-input-source').onchange=e=>{
 const visible=e.currentTarget.value==='prediction',label=$('pipeline-mask-folder');
 label.hidden=!visible;
 const input=label.querySelector('input');input.disabled=!visible;input.required=visible;
};
$('pipeline-form').onsubmit=async e=>{e.preventDefault();try{const options=fieldData(e.target);options.quality=e.target.elements.quality.checked;options.projectionOnly=e.target.elements.projectionOnly.checked;options.completeMetrics=e.target.elements.completeMetrics.checked;options.rejectedPixels=e.target.elements.rejectedPixels.value;options.classId=Number(options.classId);options.thresholds={};options.bridgeId=app().state.settings.structureId||L3Local.project.name;await api('process',{options,workspace:app().projectData()});$('pipeline-error').textContent='';poll();}catch(error){fail('pipeline-error',error);}};
$('pipeline-source-image').onclick=async()=>{try{if(!surfaces.length)await loadSurfaceList();const item=surfaces.find(x=>x.id===$('pipeline-source').value)||surfaces[0];if(!item)return;const camera=app().state.cameras.find(c=>cameraId(c)===item.cameraId);if(camera){$('saved-run-indicator').hidden=false;reviewStage='source';app().goCamera(camera.id);app().drawAll();}else{await previewSource(item);}$('pipeline-dialog').close();}catch(e){fail('pipeline-error',e);}};$('pipeline-surface').onclick=()=>showSurface().catch(e=>fail('pipeline-error',e));$('pipeline-run').onchange=()=>{updateDatasetChoices();surfaces=[];loadSurfaceList().catch(e=>fail('pipeline-error',e));};
$('pipeline-export').onclick=()=>globalThis.L3DatasetExport.open();

$('pipeline-benchmark-export').onclick=async e=>{
 const button=e.currentTarget;button.disabled=true;
 try{
  const file=await api('benchmark-export',{job:$('pipeline-run').value});
  const link=document.createElement('a');link.href=file.url;link.download=file.name;link.click();
 }catch(error){fail('pipeline-error',error);}
 finally{button.disabled=false;}
};

const reviewDialog=$('benchmark-review-dialog'),reviewForm=$('benchmark-review-form'),reviewStatus=$('benchmark-review-status');
$('pipeline-benchmark-review').onclick=async()=>{
 const job=$('pipeline-run').value;
 try{
  const choices=await api('benchmark-review-options',{});
  if(job!==$('pipeline-run').value)return;
  if(reviewForm.dataset.job!==job){
   for(const [key,values] of Object.entries(choices)){
    reviewForm.elements[key].replaceChildren(...values.map(value=>new Option(value||'Off',value)));
   }
   reviewForm.reset();reviewForm.dataset.job=job;
   $('benchmark-review-run').textContent=job;
  }
  reviewDialog.showModal();
 }catch(error){fail('pipeline-error',error);}
};
$('benchmark-review-close').onclick=()=>reviewDialog.close();
reviewForm.onreset=()=>{reviewStatus.textContent='';};
reviewForm.oninput=()=>{reviewStatus.textContent='';};
reviewForm.onsubmit=async event=>{
 event.preventDefault();
 const settings=Object.fromEntries([...new FormData(reviewForm)].map(([key,value])=>[key,Number(value)]));
 const ids=$('benchmark-excluded').value.split(/[,\s]+/).filter(Boolean);
 if(ids.some(id=>!/^(?:PRED3D-)?\d+$/i.test(id)||Number(id.replace(/^PRED3D-/i,''))<1)){
  reviewStatus.textContent='Enter group numbers such as 3, 18 or PRED3D-0003, PRED3D-0018.';return;
 }
 settings.excludedGroups=[...new Set(ids.map(id=>Number(id.replace(/^PRED3D-/i,''))-1))];
 const controls=reviewForm.querySelectorAll('input,button,select');
 controls.forEach(control=>control.disabled=true);
 reviewDialog.oncancel=e=>e.preventDefault();
 reviewStatus.textContent='Filtering saved groups and writing the reviewed ZIP…';
 try{
  const file=await api('benchmark-export',{job:reviewForm.dataset.job,reviewSettings:settings});
  const link=document.createElement('a');link.href=file.url;link.download=file.name;link.click();
  reviewStatus.textContent='Saved '+file.path;
 }catch(error){reviewStatus.textContent=error.message;}
 finally{controls.forEach(control=>control.disabled=false);reviewDialog.oncancel=null;}
};

function legacyExport(){const form=$('pipeline-form');if(form.elements.datasetVariant.value==='D'&&globalThis.L3ReleasedReview?.context)return L3ReleasedReview.exportD().catch(e=>fail('pipeline-error',e));api('export-dataset',{job:$('pipeline-run').value,options:{targets:form.elements.targets.value,quality:form.elements.quality.checked,rejectedPixels:form.elements.rejectedPixels.value,datasetVariant:form.elements.datasetVariant.value,reviewRejectedLabels:$('review-rejected-labels').value,queue:$('pipeline-queue').checked}}).then(async result=>{if(result.queued)app().toast('Export queued after the active job.');await refresh();poll();}).catch(e=>fail('pipeline-error',e));};
$('pipeline-variant').onchange=syncDatasetPolicy;syncDatasetPolicy();
async function repairQuality(policy){
 if(!activeRun)return app().toast('Open a completed saved run first.');
 const job=activeRun,status=$('quality-repair-status');$('quality-repair').disabled=$('quality-restore').disabled=true;status.textContent='Recomputing whole-group quality from saved projections...';
 try{const result=await api('quality-repair',{job,policy});if(job!==activeRun)return;cameraCache.clear();L3Local.invalidateExact();await globalThis.L3GroupReview?.reloadQuality?.();app().drawAll();qualityPolicy=policy;status.textContent=policy==='saved'?'Original quality restored.':result.cameraCount+' images updated. Saved geometry reused.';app().toast(status.textContent);}
 catch(error){status.textContent=error.message;app().toast(error.message);}
 finally{$('quality-repair').disabled=$('quality-restore').disabled=false;}
}
$('quality-repair').onclick=()=>repairQuality('physical-group-quality-v2');$('quality-restore').onclick=()=>repairQuality('saved');

const workspaceExport=$('export-labels').onclick;$('export-labels').onclick=e=>{if(activeRun||$('pipeline-run').value){L3DatasetExport.open();}else workspaceExport(e);};
$('pipeline-resume').onclick=()=>api('resume',{job:$('pipeline-run').value}).then(poll).catch(e=>fail('pipeline-error',e));
$('pipeline-cancel').onclick=()=>api('cancel',{}).then(poll).catch(e=>fail('pipeline-error',e));$('pipeline-review').onclick=()=>reviewRun().catch(e=>fail('pipeline-error',e));$('pipeline-tiles').onclick=()=>openTiles({job:$('pipeline-run').value,variant:$('pipeline-view-variant').value}).catch(e=>fail('pipeline-error',e));$('pipeline-dataset').onclick=()=>{const path=prompt('Exported dataset folder or dataset_manifest.json:');if(path)openTiles({path}).catch(e=>fail('pipeline-error',e));};$('pipeline-metrics').onclick=()=>showMetrics().catch(e=>fail('pipeline-error',e));$('pipeline-folder').onclick=async()=>{if(!L3Local.publication)return app().download('Labell3d-project-manifest.json',description);try{const file=await api('publication-download'),link=document.createElement('a');link.href=file.url;link.download='project-status.labell3d.json';link.click();}catch(error){fail('pipeline-error',error);}};
for(const [id,value] of [['tile-accept','accepted'],['tile-reject','rejected']])$(id).onclick=()=>{$('tile-decision').value=value;$('tile-decision').onchange();};
$('tile-prev').onclick=()=>{tileIndex--;loadTile().catch(e=>app().toast(e.message));};$('tile-next').onclick=()=>{tileIndex++;loadTile().catch(e=>app().toast(e.message));};$('tile-ignore').onchange=$('tile-labels').onchange=drawTile;$('tile-decision').onchange=()=>{const decision=$('tile-decision').value;app().record('Review training tile',()=>{L3Local.project.reviews[tileData.reviewKey]=decision;});api('review',{key:tileData.reviewKey,decision}).then(result=>{L3Local.project.reviews=result.reviews;$('tile-decision').value=result.decision;globalThis.L3ReleasedReview?.refresh();}).catch(e=>app().toast(e.message));};new ResizeObserver(drawTile).observe($('tile-canvas'));
$('tile-fit').onclick=()=>{tileView={zoom:1,x:0,y:0};drawTile();};
$('tile-canvas').onwheel=e=>{if(!tileBitmap)return;e.preventDefault();const c=e.currentTarget,r=c.getBoundingClientRect(),x=e.clientX-r.left-c.clientWidth/2,y=e.clientY-r.top-c.clientHeight/2,old=tileView.zoom;tileView.zoom=Math.max(.25,Math.min(32,old*Math.exp(-e.deltaY*.0015)));const ratio=tileView.zoom/old;tileView.x=x-(x-tileView.x)*ratio;tileView.y=y-(y-tileView.y)*ratio;drawTile();};
$('tile-canvas').onpointerdown=e=>{tileDrag={x:e.clientX,y:e.clientY};e.currentTarget.setPointerCapture(e.pointerId);};$('tile-canvas').onpointermove=e=>{if(!tileDrag)return;tileView.x+=e.clientX-tileDrag.x;tileView.y+=e.clientY-tileDrag.y;tileDrag={x:e.clientX,y:e.clientY};drawTile();};$('tile-canvas').onpointerup=$('tile-canvas').onpointercancel=()=>{tileDrag=null;};$('tile-canvas').ondblclick=()=>$('tile-fit').click();
let sourceBitmap=null,sourcePoints=[];
function drawSource(){if(!sourceBitmap)return;const canvas=$('source-preview-canvas');canvas.width=canvas.clientWidth;canvas.height=canvas.clientHeight;const ctx=canvas.getContext('2d'),scale=Math.min(canvas.width/sourceBitmap.width,canvas.height/sourceBitmap.height),x=(canvas.width-sourceBitmap.width*scale)/2,y=(canvas.height-sourceBitmap.height*scale)/2;ctx.fillStyle='#222';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.drawImage(sourceBitmap,x,y,sourceBitmap.width*scale,sourceBitmap.height*scale);ctx.beginPath();for(const [i,p] of sourcePoints.entries())i?ctx.lineTo(x+p[0]*scale,y+p[1]*scale):ctx.moveTo(x+p[0]*scale,y+p[1]*scale);ctx.closePath();ctx.setLineDash([5,4]);ctx.lineWidth=2;ctx.strokeStyle='#00a9df';ctx.stroke();}
async function previewSource(item){const data=await api('source?job='+encodeURIComponent(activeRun)+'&id='+encodeURIComponent(item.id));sourceBitmap?.close();sourceBitmap=await createImageBitmap(await (await fetch(data.image.url)).blob(),{imageOrientation:'none'});sourcePoints=data.source.pixel_vertices;$('source-preview-dialog').showModal();drawSource();}
new ResizeObserver(drawSource).observe($('source-preview-canvas'));
$('local-publication').onclick=async()=>{const button=$('local-publication');button.disabled=true;try{await save();let value=await api('publication-export',{job:activeRun||$('pipeline-run').value});while(value.status==='running'){app().activity(value.stage||'Exporting saved label state',value.total?100*value.completed/value.total:0);await new Promise(resolve=>setTimeout(resolve,1000));value=await api('publication-export-status');}if(value.status==='failed')throw Error(value.error);$('local-error').textContent='Saved project-status.labell3d.json beside the linked images and model.';app().activity('Publication project saved',100);}catch(error){fail('local-error',error);}finally{button.disabled=false;}};
$('saved-run-indicator').onclick=exitReview;
for(const [id,field] of [['load-mesh','mesh_obj'],['model-folder','mesh_obj'],['load-cameras','camera_csv'],['link-images','image_root']]){const original=$(id).onclick;$(id).onclick=e=>{if(!L3Local.project)return original(e);$('local-project').click();$('local-form').elements[field].focus();};}
for(const id of ['open-project','new-project','open-demo','load-evidence','restore-recovery']){const original=$(id).onclick;$(id).onclick=async e=>{try{await leaveProject();original(e);}catch(error){app().toast(error.message);}};}
for(const dialog of [$('local-dialog'),$('paths-dialog'),$('pipeline-dialog'),$('tile-dialog'),$('native-review-dialog'),$('source-preview-dialog'),$('metrics-dialog')])dialog.querySelector('.dialog-close').onclick=()=>dialog.close();
if(location.protocol==='http:'&&['127.0.0.1','localhost'].includes(location.hostname))api('session').then(async value=>{token=value.token;available=true;const d=await api('project');if(d.project){await attach(d);const form=$('local-form');form.elements.project.value=d.project.folder;for(const [key,value] of Object.entries(d.project.assets))if(form.elements[key])form.elements[key].value=value||'';await poll();}}).catch(e=>fail('local-error',e));
})();
