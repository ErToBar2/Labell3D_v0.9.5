/* Selected-annotation diagnostics, source-view inspection and recompute actions. */
(()=>{'use strict';
const app=()=>globalThis.Labell3d,$=id=>document.getElementById(id),physical=new Set(['visibility-unmeasured','boundary-occluded','interior-unmapped','interior-occluded','frame-clipped']);
const bar=document.createElement('div');bar.id='mapping-note';bar.className='mapping-note';bar.setAttribute('role','status');
const message=document.createElement('span');message.id='mapping-status';
const recompute=document.createElement('button');recompute.id='mapping-recompute';recompute.textContent='Recompute';
const settings=document.createElement('button');settings.id='mapping-settings';settings.textContent='Mapping / visibility settings';
const original=document.createElement('button');original.id='mapping-source-view';original.textContent='Source view';
bar.append(message,recompute,settings,original);$('damage-name').after(bar);
const menu=document.createElement('div');menu.id='annotation-context-menu';menu.className='annotation-context-menu';menu.setAttribute('role','menu');menu.hidden=true;document.body.append(menu);
let menuIds=[],anchor=null,diagnosticField='surfaceSampleSpacing';
function selection(){const g=globalThis.L3GroupReview?.currentGroup,all=app().state.labels;if(g?.editable)return all.filter(l=>g.members.includes(l.id));const selected=all.find(l=>l.id===app().state.selectedLabel);return selected?[selected]:[];}
function diagnose(labels){
 const issues=[],values=labels.flatMap(l=>l.candidates||[]),selected=labels.flatMap(l=>l.projections||[]),failures=values.filter(p=>(p.reasons||[]).some(r=>physical.has(r))),missing=labels.filter(l=>!l.surfacePatch?.vertices?.length),working=labels.some(l=>['queued','running'].includes(l.status));
 if(working)return {text:'Mapping and projection are running. You can keep annotating.',warning:false,field:'surfaceSampleSpacing'};
 const error=labels.find(l=>l.projectionError);if(error)issues.push('Mapping needs attention: '+error.projectionError);
 if(missing.length)issues.push('Mesh surface missing: attach the model and Recompute. Flat control polygons are not shown as mapped surfaces.');
 const uncertain=labels.find(l=>(l.surfacePatch?.warnings||[]).length);if(uncertain)issues.push('Check the source surface: '+Math.round(100*uncertain.surfacePatch.sourceCoverage)+'% of the authored outline is covered. Inspect Source view and Surface mapping settings.');
 if(failures.length){
  const boundary=Math.max(0,...values.map(p=>p.measuredBoundaryFraction??p.visibleFraction??0)),interior=Math.max(0,...values.map(p=>p.interiorVisibleFraction??0));
  issues.push((selected.length?'Some linked views fail':'No linked view passes')+' the current visibility checks. Dashed coloured outlines are visibility-limited (best boundary '+(boundary*100).toFixed(1)+'%, interior '+(interior*100).toFixed(1)+'%).');
 }
 const text=issues.length?issues.join(' '):labels.some(l=>l.source.kind==='3d')?'Mesh surface follows the saved 3D drawing view. Source view restores that viewpoint.':'Mesh surface follows the original camera polygon.';
 return {text,warning:issues.length>0,field:missing.length||uncertain?'surfaceSampleSpacing':failures.length?'minVisiblePercent':'surfaceSampleSpacing'};
}
function update(){
 const labels=selection();bar.hidden=!labels.length;const g=globalThis.L3GroupReview?.currentGroup;
 if(!labels.length)return;
 const d=diagnose(labels);diagnosticField=d.field;if(message.textContent!==d.text)message.textContent=d.text;bar.dataset.level=d.warning?'warning':'info';
 recompute.disabled=app().state.loading||labels.every(l=>['queued','running'].includes(l.status));
 original.disabled=!labels.some(l=>l.source?.view||l.source?.cameraId);recompute.title='Rebuild this damage group from its original annotation using current mapping and projection settings.';
 settings.title='Surface mapping: edge spacing and source tolerance. Annotation preview quality: visibility thresholds and target occlusion tolerance. These are independent of the quality display toggle.';
}
function recomputeIds(ids){const count=app().recomputeAnnotations(ids);if(count)app().toast(count+' annotation'+(count===1?'':'s')+' queued for recomputation.');hide();}
function sourceId(labels){return labels.find(l=>l.id===app().state.selectedLabel)?.id||labels[0]?.id;}
recompute.onclick=()=>recomputeIds(selection().map(l=>l.id));settings.onclick=()=>app().showMappingSettings(diagnosticField);original.onclick=()=>app().showAnnotationSourceView(sourceId(selection()));
function hide(){menu.hidden=true;menuIds=[];}
function button(text,action,disabled=false){const b=document.createElement('button');b.textContent=text;b.type='button';b.setAttribute('role','menuitem');b.disabled=disabled;b.onclick=()=>{hide();action();};menu.append(b);}
function open(event,id=null){
 event.preventDefault();if(id)app().selectDamageLabel(id);
 const labels=id?app().state.labels.filter(l=>l.id===id):selection();if(!labels.length){if(globalThis.L3GroupReview?.savedGroup){menu.replaceChildren();button('Open saved-run processing…',()=>{$('pipeline').click();});}else return;}
 else{
  menu.replaceChildren();menuIds=labels.map(l=>l.id);const ids=[...menuIds],d=diagnose(labels),title=document.createElement('div');title.className='context-title';title.textContent=labels.length===1?'Annotation actions':'Damage group actions';menu.append(title);
  button(labels.length===1?'Recompute annotation':'Recompute damage group',()=>recomputeIds(ids),app().state.loading||labels.every(l=>['queued','running'].includes(l.status)));
  button('Mapping / visibility settings…',()=>app().showMappingSettings(d.field));
  button('Show source view',()=>app().showAnnotationSourceView(sourceId(labels)),!labels.some(l=>l.source?.view||l.source?.cameraId));
 }
 menu.hidden=false;menu.style.left=Math.max(4,Math.min(event.clientX,innerWidth-menu.offsetWidth-8))+'px';menu.style.top=Math.max(4,Math.min(event.clientY,innerHeight-menu.offsetHeight-8))+'px';menu.querySelector('button:not(:disabled)')?.focus();
}
function context(event,kind,cell){
 if(anchor&&Math.hypot(event.clientX-anchor[0],event.clientY-anchor[1])>5)return;
 const canvas=kind==='3d'?$('model-canvas'):cell.canvas,rect=canvas.getBoundingClientRect(),point=[event.clientX-rect.left,event.clientY-rect.top],labels=app().state.labels;
 const matches=labels.slice().reverse().filter(l=>{
  let polygon;if(kind==='3d')polygon=(l.mappedBoundary||l.world||[]).map(p=>app().state.scene.project(p));
  else if(cell.camera){const obs=L3Review.observations(l).find(o=>o.cameraId===cell.camera.id);if(obs){const corners=app().imageTransformFor?.(cell);if(corners)polygon=obs.points.map(p=>[corners.x+p[0]*corners.scale,corners.y+p[1]*corners.scale]);}}
  return polygon?.length>=3&&polygon.every(Boolean)&&L3.pointInPolygon(polygon,point);
 });
 open(event,matches[0]?.id||app().state.selectedLabel);
}
document.addEventListener('pointerdown',e=>{if(e.button===2)anchor=[e.clientX,e.clientY];if(!menu.contains(e.target)&&e.button!==2)hide();},true);
document.addEventListener('pointermove',e=>{if(e.buttons===2&&anchor&&Math.hypot(e.clientX-anchor[0],e.clientY-anchor[1])>5)hide();},true);
document.addEventListener('keydown',e=>{if(e.key==='Escape')hide();});document.addEventListener('scroll',hide,true);window.addEventListener('blur',hide);
globalThis.L3AnnotationActions={update,open,context,diagnose,hide};update();
})();
