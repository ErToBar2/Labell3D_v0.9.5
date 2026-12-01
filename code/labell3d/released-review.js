/* Review the committed C release; draft corrections and D exports stay separate. */
(()=>{'use strict';
const $=id=>globalThis.Labell3d?.element?.(id)||document.getElementById(id),app=()=>globalThis.Labell3d,local=()=>globalThis.L3Local;
let context=null,filters={},pendingView=null,refreshTimer=null,pollTimer=null;
let cards=[],cardObserver=null,cardGeneration=0;
const stem=id=>String(id||'').replace(/\\/g,'/').split('/').at(-1).replace(/\.[^.]+$/,'');
function error(e){app().toast(e.message);$('released-export-status').textContent=e.message;}
async function refresh(){
 if(!local()?.project)return;
 const data=await local().request('released-review');context=data.release;
 $('released-review-panel').hidden=!context;
 if(!context)return;
 const t=context.tiles,accepted=t.accepted||0,rejected=t.rejected||0;
 $('released-summary').textContent=context.bridge+' · '+context.ready+' / '+context.total+' ready';
 const actual=context.actualTrainPercent==null?'':context.actualTrainPercent.toFixed(1)+'% train';
 $('released-policy').textContent=accepted+' accepted, '+rejected+' rejected. '+(context.wholeBridgeRole?'Whole bridge: '+context.wholeBridgeRole:'Target '+context.targetTrainPercent.toFixed(0)+'% train; C achieved '+actual)+' · '+context.naming+' '+context.splitPolicy;
 if(context.pendingWorkspaceAnnotations)$('released-policy').textContent+=' '+context.pendingWorkspaceAnnotations+' new/changed workspace annotations await processing; affected images cannot enter D yet.';
 $('released-export').disabled=!context.ready||data.export.status==='running';
 $('released-export-status').textContent=data.export.status==='idle'?'':(data.export.error||data.export.stage)+(data.export.total?' '+data.export.completed+'/'+data.export.total:'')+(data.export.status==='complete'?' · '+data.export.tiles+' tiles':'');
 clearTimeout(pollTimer);if(data.export.status==='running')pollTimer=setTimeout(()=>refresh().catch(error),1500);
}
function schedule(){clearTimeout(refreshTimer);refreshTimer=setTimeout(()=>refresh().catch(error),200);}
async function queue(extra={}){
 if(!context)return app().toast('No C release is linked to this bridge.');
 filters={...extra};$('released-filter').value=filters.decision||'all';$('released-split').value=filters.split||'all';
 await local().releasedTiles(filters);
}
function tileLoaded(data){
 $('released-tile-tools').hidden=!data.released;
 if(!data.released)return;
 $('released-tile-id').value=data.row.numeric_id;
 $('released-image-state').textContent='Whole image: '+data.imageDecision;
 const select=$('released-label'),previous=select.value;select.replaceChildren();
 for(const label of data.labels){const option=document.createElement('option');option.value=label.group;option.textContent=label.group+' · '+label.decision;select.append(option);}
 if([...select.options].some(o=>o.value===previous))select.value=previous;
 $('tile-caption').textContent='C tile '+data.row.numeric_id+' · '+data.row.split+' · '+data.row.tile_id+' · '+data.row.foreground_pixels+' foreground / '+data.row.ignore_pixels+' ignore pixels';
 $('released-tile-status').textContent=(data.previewOmitted?'D omits this tile after label/crop rules. ':data.preview?'Showing draft D pixels and labels. ':'Showing the committed C tile. ')+(data.blockers.length?'D still requires: '+data.blockers.map(v=>v.replaceAll('_',' ')).join(', ')+'.':'Review gates resolved; positive/crop rules are checked during D export.');
}
async function decide(kind,value){
 const data=local().tileData;if(!data?.released)return;
 let result;
 if(kind==='label')result=await local().request('label-review',{job:data.job,group:$('released-label').value,camera:data.row.camera_id,decision:value});
 else result=await local().request('review',{key:data.job+'/'+data.row.camera_id+'/image',decision:value});
 app().record('Review released '+kind,()=>{local().project.reviews=result.reviews;});local().invalidateExact();
 await local().loadTile();await refresh();
}
async function openImage(){
 const data=local().tileData;if(!data?.released)return;
 $('tile-dialog').close();
 if(local().activeRun!==data.job)await local().reviewReleasedRun(data.job);
 if($('released-label').value)await L3GroupReview.select($('released-label').value,{focusGroup:false});
 const camera=app().state.cameras.find(c=>stem(c.id)===data.row.camera_id);
 if(camera){app().goCamera(camera.id);app().frameDamageViews([{cameraId:camera.id,box:[[data.row.x,data.row.y],[data.row.x+data.row.width,data.row.y+data.row.height]]}]);}
}
async function editView(group,camera,job,tile=null){
 if(!group||!camera)return app().toast('Select a saved group and a visible image first.');
 if($('tile-dialog').open)await openImage();
 const value=await local().request('view-editor?job='+encodeURIComponent(job)+'&group='+encodeURIComponent(group)+'&camera='+encodeURIComponent(camera));
 pendingView={...value,job};const select=$('view-parts');select.replaceChildren();let best=0,score=-1;
 value.rings.forEach((ring,i)=>{const option=document.createElement('option');option.value=i;option.textContent=(value.roles?.[i]==='hole'?'Hole ':'Outer contour ')+(i+1)+' · '+ring.length+' vertices';select.append(option);
  if(tile){const xs=ring.map(p=>p[0]),ys=ring.map(p=>p[1]);const area=Math.max(0,Math.min(Math.max(...xs),tile.x+tile.width)-Math.max(Math.min(...xs),tile.x))*Math.max(0,Math.min(Math.max(...ys),tile.y+tile.height)-Math.max(Math.min(...ys),tile.y));if(area>score){score=area;best=i;}}
 });select.value=best;$('view-parts-dialog').showModal();
}
async function startView(){
 const data=pendingView;if(!data)return;const part=Number($('view-parts').value);$('view-parts-dialog').close();
 const classId=L3GroupReview.savedGroup?.classId||app().state.classes[0]?.id||1;
 await app().editSavedSource({id:'view:'+data.group+':'+part,cameraId:data.camera,classId,points:data.rings[part],
  viewChange:{kind:'view2d',group:data.group,camera:data.camera,part,base:data.base,job:data.job}},data.group);
}
async function saveView(change){
 const result=await local().request('view-correction',{job:change.job,change});
 local().project.reviews=result.reviews;local().invalidateExact();await L3GroupReview.refreshViews(change.group);app().drawAll();
 await refresh();app().toast('2D correction saved for this camera. Review the label, whole image and affected tiles again.');
}
async function undoView(){
 const group=L3GroupReview.activeId,camera=stem(app().currentCamera()?.id),job=local().activeRun;
 if(!group||!job)return app().toast('Select a saved group first.');
 const result=await local().request('view-correction-undo',{job,group,camera});local().project.reviews=result.reviews;
 local().invalidateExact();await L3GroupReview.refreshViews(group);app().drawAll();await refresh();app().toast('2D correction undone. Review this image and its tiles again.');
}
async function findTile(next=false){
 const data=local().tileData;if(!data?.released)return;
 const query=next?'after='+data.index:'id='+encodeURIComponent($('released-tile-id').value);
 const found=await local().request('released-tile-index?'+query);
 if(found.index==null)return app().toast('No matching tile in this queue.');
 await local().gotoTile(found.index);
}
async function preview(){
 const data=local().tileData;if(!data?.released)return;
 $('released-preview').disabled=true;$('released-tile-status').textContent='Rendering D with the final C crop/ignore/blackout rules…';
 try{const result=await local().request('released-tile-preview',{index:data.index});await local().showTile({...data,...result,preview:true});}
 finally{$('released-preview').disabled=false;}
}
async function exportD(){await local().save();await local().request('export-reviewed-D',{});await refresh();}
function clearGroupTiles(){cardGeneration++;cardObserver?.disconnect();for(const card of cards){card.bitmap?.close();card.resize?.disconnect();}cards=[];}
async function renderGroupTiles(group,views,isCurrent){
 const generation=cardGeneration,data=await local().request('released-crops?group='+encodeURIComponent(group.id));
 if(generation!==cardGeneration||!isCurrent())return;
 const cameras=new Set(views.map(v=>stem(v.cameraId))),tiles=data.tiles.filter(t=>cameras.has(t.camera));
 $('export-tile-count').textContent=tiles.length+' released C tiles';
 $('damage-crop-status').textContent=tiles.length+' committed C tiles for this damage in the selected views. Numeric IDs, split blackouts and labels are the actual released artifacts.';
 const grid=$('damage-crop-grid');
 const load=async figure=>{
  if(figure.dataset.loaded)return;figure.dataset.loaded='yes';
  try{
   const tile=await local().request('released-crop?tile='+encodeURIComponent(figure.tile.tileId));
   if(generation!==cardGeneration||!isCurrent())return;
   const response=await fetch(tile.assets.image.url);if(!response.ok)throw Error('Cannot read the released C tile.');
   const bitmap=await createImageBitmap(await response.blob(),{imageOrientation:'none'});
   if(generation!==cardGeneration||!isCurrent()){bitmap.close();return;}
   const canvas=document.createElement('canvas'),tools=document.createElement('div'),caption=document.createElement('figcaption'),mark=document.createElement('span');
   tools.className='tile-tools';mark.textContent=tile.review;tools.append(mark);
   const card={bitmap};cards.push(card);
   const draw=()=>{
    const w=canvas.clientWidth||320,h=canvas.clientHeight||240;canvas.width=w;canvas.height=h;
    const ctx=canvas.getContext('2d'),scale=Math.min(w/bitmap.width,h/bitmap.height),x=(w-bitmap.width*scale)/2,y=(h-bitmap.height*scale)/2,t={x,y,scale};
    ctx.fillStyle='#222';ctx.fillRect(0,0,w,h);ctx.drawImage(bitmap,x,y,bitmap.width*scale,bitmap.height*scale);
    L3GroupTools.drawRings(ctx,tile.vectors.ignore,t,{fill:'#88888860',stroke:'#000'});
    for(const line of tile.labelRows){const a=line.trim().split(/\s+/).map(Number);if(a[0]!==0)continue;const points=[];for(let i=1;i+1<a.length;i+=2)points.push([a[i]*bitmap.width,a[i+1]*bitmap.height]);const color=L3GroupTools.classColor(app().state.classes,1);L3GroupTools.drawRings(ctx,[points],t,{fill:color+'40',stroke:color});}
   };
   const review=document.createElement('button');review.textContent='Review / edit tile';review.onclick=async()=>{try{await queue({group:group.id});const found=await local().request('released-tile-index?id='+tile.row.numeric_id);if(found.index!=null)await local().gotoTile(found.index);}catch(e){error(e);}};tools.append(review);
   for(const decision of ['accepted','rejected']){
    const button=document.createElement('button');button.textContent=decision==='accepted'?'Accept tile':'Reject tile';
    button.onclick=async()=>{try{const result=await local().request('review',{key:tile.reviewKey,decision});app().record('Review released C tile',()=>{local().project.reviews=result.reviews;});mark.textContent=result.decision;await refresh();}catch(e){error(e);}};tools.append(button);
   }
   caption.textContent='C '+tile.row.numeric_id+' · '+tile.row.split+' · '+tile.row.camera_id+' · crop ('+tile.row.x+', '+tile.row.y+')';
   figure.replaceChildren(canvas,tools,caption);draw();card.resize=new ResizeObserver(draw);card.resize.observe(canvas);
  }catch(e){if(generation===cardGeneration&&isCurrent())figure.textContent=e.message;}
 };
 if(typeof IntersectionObserver!=='undefined')cardObserver=new IntersectionObserver(entries=>{for(const e of entries)if(e.isIntersecting){cardObserver.unobserve(e.target);load(e.target);}},{rootMargin:'400px'});
 for(const tile of tiles){const figure=document.createElement('figure');figure.tile=tile;figure.textContent='C '+tile.numericId+' · '+tile.split+' · loading…';grid.append(figure);if(cardObserver)cardObserver.observe(figure);else load(figure);}
}
async function attach(){await refresh();await globalThis.L3GroupReview?.reloadQuality?.();}
globalThis.L3ReleasedReview={attach,refresh:schedule,tileLoaded,saveView,exportD,clearGroupTiles,renderGroupTiles,get context(){return context;}};
for(const id of ['damage-accept','damage-reject','view-accept','view-reject','tile-accept','tile-reject','review-current'])$(id).addEventListener('click',schedule);
$('released-all').onclick=()=>queue().catch(error);
$('released-pending').onclick=()=>queue({decision:'unreviewed'}).catch(error);
$('released-group').onclick=()=>{const group=L3GroupReview.activeId;if(group)queue({group}).catch(error);};
$('released-export').onclick=()=>exportD().catch(error);
$('released-filter').onchange=$('released-split').onchange=()=>{filters={...filters,decision:$('released-filter').value,split:$('released-split').value};local().releasedTiles(filters).catch(error);};
$('released-jump').onclick=()=>findTile().catch(error);$('released-next').onclick=()=>findTile(true).catch(error);
$('released-tile-id').onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();findTile().catch(error);}};
$('released-open-image').onclick=()=>openImage().catch(error);
for(const [id,kind,value] of [['released-image-accept','image','accepted'],['released-image-reject','image','rejected'],['released-label-accept','label','accepted'],['released-label-reject','label','rejected']])$(id).onclick=()=>decide(kind,value).catch(error);
$('released-label-edit').onclick=()=>{const data=local().tileData;if(data)editView($('released-label').value,data.row.camera_id,data.job,data.row).catch(error);};
$('view-edit').onclick=()=>editView(L3GroupReview.activeId,stem(app().currentCamera()?.id),local().activeRun).catch(error);
$('view-undo').onclick=()=>undoView().catch(error);$('view-edit-start').onclick=()=>startView().catch(error);
$('view-parts-dialog').querySelector('.dialog-close').onclick=()=>$('view-parts-dialog').close();
$('released-preview').onclick=()=>preview().catch(error);
})();
