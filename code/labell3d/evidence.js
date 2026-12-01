/* Immutable pipeline evidence and separately versioned human decisions. */
function Labell3dEvidence(C,R){
 'use strict';
 const fingerprints=new WeakMap();
 const stages=['source','surface','projection'],decisions=['unreviewed','accepted','rejected','uncertain'];
 const copy=x=>JSON.parse(JSON.stringify(x)),fail=m=>{throw Error(m);};
 function maskInfo(m){
  if(!m||m.schema_version!=='approach3_binary_mask_roi_rle_v1'||m.order!=='row_major'||m.starts_with!==0||!Array.isArray(m.size)||m.size.length!==2||!Array.isArray(m.roi)||m.roi.length!==4||!Array.isArray(m.counts))fail('Unsupported evidence mask encoding.');
  const [h,w]=m.size,[x,y,rw,rh]=m.roi;
  if(![h,w,x,y,rw,rh].every(Number.isSafeInteger)||h<=0||w<=0||x<0||y<0||rw<0||rh<0||x+rw>w||y+rh>h||w*h>100000000||rw*rh>40000000)fail('Invalid mask dimensions or ROI (40 million ROI pixels maximum).');
  let total=0,area=0;for(let i=0;i<m.counts.length;i++){const n=m.counts[i];if(!Number.isSafeInteger(n)||n<0)fail('Invalid mask run.');total+=n;if(i%2)area+=n;}
  if(total!==rw*rh)fail('Mask runs do not cover the ROI exactly.');return {h,w,x,y,rw,rh,area};
 }
 function maskBounds(m){const s=maskInfo(m);if(!s.area)return [0,0,0,0];let offset=0,x0=s.rw,y0=s.rh,x1=0,y1=0;for(let i=0;i<m.counts.length;i++){const n=m.counts[i];if(i%2&&n){const a=offset,b=offset+n-1,ay=Math.floor(a/s.rw),by=Math.floor(b/s.rw);y0=Math.min(y0,ay);y1=Math.max(y1,by);x0=Math.min(x0,ay===by?a%s.rw:0);x1=Math.max(x1,ay===by?b%s.rw:s.rw-1);}offset+=n;}return [s.x+x0,s.y+y0,x1-x0+1,y1-y0+1];}
 function decode(m){const s=maskInfo(m),pixels=new Uint8Array(s.rw*s.rh);let offset=0;for(let i=0;i<m.counts.length;i++){if(i%2)pixels.fill(1,offset,offset+m.counts[i]);offset+=m.counts[i];}return {...s,pixels};}
 function cocoMask(m){
  const s=decode(m),counts=[];let value=0,run=0;
  const emit=(v,n)=>{if(!n)return;if(value===v)run+=n;else{counts.push(run);run=n;value=v;}};
  emit(0,s.x*s.h);for(let x=0;x<s.rw;x++){emit(0,s.y);for(let y=0;y<s.rh;y++)emit(s.pixels[y*s.rw+x],1);emit(0,s.h-s.y-s.rh);}emit(0,(s.w-s.x-s.rw)*s.h);counts.push(run);return {size:[s.h,s.w],counts};
 }
 function sourceIssues(item,camera){
  const points=[];for(const p of item.source.points)if(!points.length||Math.hypot(p[0]-points.at(-1)[0],p[1]-points.at(-1)[1])>1e-8)points.push(p);
  if(points.length>1&&Math.hypot(points[0][0]-points.at(-1)[0],points[0][1]-points.at(-1)[1])<=1e-8)points.pop();
  const issues=[];if(!C.validPolygon(points))issues.push('Crossing or degenerate original polygon');if(camera&&points.some(p=>p[0]<0||p[1]<0||p[0]>camera.width||p[1]>camera.height))issues.push('Source outside calibrated frame');if(item.provenance?.originalMatchesCheckpoint===false)issues.push('Original file differs from frozen checkpoint');return {issues,redundantVertices:item.source.points.length-points.length};
 }
 function validate(b){
  if(b?.schema!=='labell3d.evidence.v1'||typeof b.id!=='string'||!b.id||!Array.isArray(b.items)||!Array.isArray(b.cameras)||!b.provenance?.runIdentity)fail('Unsupported evidence bundle.');
  const cams=new Map();for(const c of b.cameras){C.prepareCamera(c);if(cams.has(c.id))fail('Duplicate evidence camera.');cams.set(c.id,c);}
  const ids=new Set(),targetIds=new Set();
  const checkMask=(mask,id)=>{const s=maskInfo(mask),c=cams.get(id);if(!c||c.width!==s.w||c.height!==s.h)fail('Mask dimensions do not match the evidence camera.');};
  for(const item of b.items){
   if(typeof item.id!=='string'||ids.has(item.id)||!Number.isInteger(item.classId)||item.classId<0)fail('Invalid or duplicate evidence source.');ids.add(item.id);
   const c=cams.get(item.source?.cameraId);if(!c||!Array.isArray(item.source.points)||item.source.points.length<3||item.source.points.length>2000||item.source.points.some(p=>!Array.isArray(p)||p.length!==2||!p.every(Number.isFinite)))fail('Invalid evidence source polygon.');
   if(item.surface?.mask)checkMask(item.surface.mask,c.id);
   for(const p of item.surface?.points||[])if(!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite))fail('Invalid surface sample.');
   if((item.surface?.points?.length||0)>100000)fail('Too many surface samples in one source.');
   if(!Array.isArray(item.targets))fail('Evidence targets must be an array.');
   for(const t of item.targets){if(typeof t.id!=='string'||targetIds.has(t.id))fail('Duplicate evidence observation.');targetIds.add(t.id);checkMask(t.mask,t.cameraId);}
  }
  return b;
 }
 function recordKey(item,stage,target){return item.id+'/'+stage+(stage==='projection'?'/'+target.id:'');}
 function fingerprint(b,item,stage,target){
  if(!fingerprints.has(b))fingerprints.set(b,new Map());const cache=fingerprints.get(b),key=recordKey(item,stage,target);if(!cache.has(key))cache.set(key,R.key([b.id,b.provenance,b.mesh,item.provenance,item.classId,item.source,stage==='source'?null:item.surface,stage==='projection'?target:null]));return cache.get(key);
 }
 function state(b,reviews,item,stage,target){
  if(!stages.includes(stage))fail('Unknown evidence stage.');
  const r=reviews[recordKey(item,stage,target)];if(!r||r.fingerprint!==fingerprint(b,item,stage,target))return 'unreviewed';
  if(r.decision==='accepted'&&stage!=='source'&&state(b,reviews,item,'source')!=='accepted')return 'unreviewed';
  if(r.decision==='accepted'&&stage==='projection'&&state(b,reviews,item,'surface')!=='accepted')return 'unreviewed';
  return decisions.includes(r.decision)?r.decision:'unreviewed';
 }
 function stamp(b,reviews,item,stage,target,decision,reviewer,note){
  if(!decisions.includes(decision))fail('Invalid review decision.');
  if(stage==='projection'&&!target)fail('Select a target observation.');
  if(decision==='accepted'){
   if(stage==='source'&&sourceIssues(item,b.cameras.find(c=>c.id===item.source.cameraId)).issues.length)fail('Resolve the original source integrity or polygon issue before accepting it.');
   if(stage!=='source'&&state(b,reviews,item,'source')!=='accepted')fail('Accept the original source before accepting downstream evidence.');
   if(stage==='surface'&&(!item.surface?.mask||!maskInfo(item.surface.mask).area||!item.surface?.points?.length))fail('No accepted surface evidence is available.');
   if(stage==='projection'&&state(b,reviews,item,'surface')!=='accepted')fail('Accept the 3D surface evidence before accepting its projections.');
   if(!String(reviewer||'').trim())fail('Enter a reviewer name in Settings.');
  }
  const result={...reviews},key=recordKey(item,stage,target);
  result[key]={policy:'labell3d.evidence-review.v1',fingerprint:fingerprint(b,item,stage,target),decision,reviewer:String(reviewer||'').trim(),note:String(note||'').slice(0,4000),at:new Date().toISOString()};
  // A new upstream decision requires a fresh downstream assessment, even after re-accepting.
  if(stage!=='projection')for(const k of Object.keys(result))if(k.startsWith(item.id+'/')&&k!==key&&(stage==='source'||k.startsWith(item.id+'/projection/')))delete result[k];
  return result;
 }
 function counts(b,reviews){const result={source:{},surface:{},projection:{}};for(const s of stages)for(const d of decisions)result[s][d]=0;for(const i of b.items){result.source[state(b,reviews,i,'source')]++;result.surface[state(b,reviews,i,'surface')]++;for(const t of i.targets)result.projection[state(b,reviews,i,'projection',t)]++;}return result;}
 function report(b,reviews){return {schema:'labell3d.evidence-review.v1',bundleId:b.id,provenance:b.provenance,createdAt:new Date().toISOString(),summary:counts(b,reviews),decisions:copy(reviews),scope:'Observation review only. No image completeness or training eligibility is implied.'};}
 function exportCoco(b,reviews,{acceptedOnly=false,includeReport=true}={}){
  const annotations=[],images=new Map(),cats=new Map(),camMap=new Map(b.cameras.map(c=>[c.id,c]));
  for(const item of b.items){cats.set(item.classId,{id:item.classId,name:item.className||'Class '+item.classId});for(const t of item.targets){const d=state(b,reviews,item,'projection',t);if(acceptedOnly&&d!=='accepted')continue;const s=maskInfo(t.mask),c=camMap.get(t.cameraId);images.set(c.id,{id:c.id,file_name:c.path,width:c.width,height:c.height});annotations.push({id:t.id,image_id:c.id,category_id:item.classId,segmentation:cocoMask(t.mask),area:s.area,bbox:maskBounds(t.mask),iscrowd:0,labell3d_source:item.id,labell3d_review:d,pipeline_status:t.pipelineStatus});}}
  return {info:{description:'Lossless projected-mask REVIEW export. Image completeness is not certified.',version:'0.9.5',labell3d:includeReport?report(b,reviews):undefined},images:[...images.values()],categories:[...cats.values()],annotations};
 }
 async function exportCocoAsync(b,reviews,progress=()=>{},cancelled=()=>false){
  const result={info:{description:'Lossless projected-mask REVIEW export. Image completeness is not certified.',version:'0.9.5',labell3d:report(b,reviews)},images:[],categories:[],annotations:[]},images=new Map(),categories=new Map();
  const total=b.items.reduce((n,i)=>n+i.targets.length,0);let done=0;
  for(const item of b.items)for(const target of item.targets){if(cancelled())throw Error('Cancelled');const part=exportCoco({...b,items:[{...item,targets:[target]}]},reviews,{includeReport:false});result.annotations.push(...part.annotations);for(const i of part.images)images.set(i.id,i);for(const c of part.categories)categories.set(c.id,c);done++;if(done%25===0){progress({percent:Math.round(done/Math.max(1,total)*100)});await new Promise(r=>setTimeout(r,0));}}
  result.images=[...images.values()];result.categories=[...categories.values()];progress({percent:100});return result;
 }
 return {maskInfo,maskBounds,decode,cocoMask,sourceIssues,validate,recordKey,fingerprint,state,stamp,counts,report,exportCoco,exportCocoAsync};
}
if(typeof module!=='undefined')module.exports=Labell3dEvidence(require('./core.js'),require('./review.js'));
else globalThis.L3Evidence=Labell3dEvidence(L3,L3Review);
