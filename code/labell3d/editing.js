/* Polygon editing transactions and hit tests shared by the UI, worker and tests. */
function Labell3dEditing(C){
 'use strict';const copy=x=>JSON.parse(JSON.stringify(x)),same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 class Session{
  constructor(label,{kind,cameraId=null,points=[],world=[],view=null,cell=0}){this.labelId=label.id;this.kind=kind;this.cameraId=cameraId;this.view=view;this.cell=cell;this.work={points:copy(points),world:copy(world),classId:label.classId};this.initial=copy(this.work);this.past=[];this.future=[];}
  snapshot(){return copy(this.work);}
  record(before){if(same(before,this.work))return false;this.past.push(before);if(this.past.length>70)this.past.shift();this.future=[];return true;}
  change(fn){const before=this.snapshot();fn(this.work);return this.record(before);}
  travel(direction){const from=direction==='undo'?this.past:this.future,to=direction==='undo'?this.future:this.past;if(!from.length)return false;to.push(this.snapshot());this.work=from.pop();return true;}
  descriptor(){return {...this.snapshot(),kind:this.kind,cameraId:this.cameraId,view:this.view,geometryChanged:!same(this.work.points,this.initial.points)||!same(this.work.world,this.initial.world)};}
 }
 function nearestVertex(points,p,radius=10){let hit=-1,distance=radius;points.forEach((q,i)=>{if(!q)return;const d=Math.hypot(p[0]-q[0],p[1]-q[1]);if(d<=distance){distance=d;hit=i;}});return hit;}
 function nearestEdge(points,p,radius=10){let hit=null;points.forEach((a,i)=>{const b=points[(i+1)%points.length];if(!a||!b)return;const dx=b[0]-a[0],dy=b[1]-a[1],length=dx*dx+dy*dy;if(!length)return;const t=Math.max(0,Math.min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/length)),point=[a[0]+dx*t,a[1]+dy*t],distance=Math.hypot(p[0]-point[0],p[1]-point[1]);if(distance<=radius&&(!hit||distance<hit.distance))hit={index:i,t,point,distance};});return hit;}
 function hitPolygon(points,p,radius=7){if(points.length<3||points.some(q=>!q))return false;if(nearestEdge(points,p,radius))return true;let inside=false;for(let i=0,j=points.length-1;i<points.length;j=i++){const a=points[i],b=points[j];if((a[1]>p[1])!==(b[1]>p[1])&&p[0]<(b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0])inside=!inside;}return inside;}
 function linkedCameras(label){return [...new Set([...(label.refreshCameraIds||[]),...(label.projections||[]).map(p=>p.cameraId),...(label.source.kind==='2d'?[label.source.cameraId]:[])])];}
 function prepare(label,change,mesh,cameras,classes){
  if(!classes.some(c=>c.id===change.classId))throw Error('Choose an existing annotation class.');
  if(!['2d','3d'].includes(change.kind))throw Error('Choose a 2D or 3D editing view.');
  if(!change.geometryChanged&&change.classId===label.classId)return {changed:false,label:copy(label)};
  const next=copy(label),refreshCameraIds=linkedCameras(label);
  if(change.geometryChanged){
   if(change.kind==='2d'){
    const camera=cameras.find(c=>c.id===change.cameraId);if(!camera)throw Error('Editing camera calibration is missing.');
    if(!C.validPolygon(change.points,1)||!C.inFrame(camera,change.points))throw Error('Keep at least three non-crossing vertices inside the image.');
    next.world=mesh?change.points.map(p=>{const ray=C.cameraRay(camera,p),hit=mesh.raycast(ray.origin,ray.direction);if(!hit)throw Error('A vertex misses the mesh. Move it onto a visible surface.');return hit.point;}):[];
    next.source={kind:'2d',cameraId:camera.id,points:copy(change.points),provenance:'manual',reviewed:false};
   }else{
    if(!mesh)throw Error('Load the OBJ before moving 3D vertices.');
    if(!C.validPolygon(change.points,1)||change.world.length!==change.points.length||change.world.some(p=>!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite)))throw Error('Keep at least three non-crossing vertices on the model.');
    next.world=copy(change.world);next.source={kind:'3d',view:copy(change.view),provenance:'manual',reviewed:false};
   }
   // Validate a geometric area independently of the current screen projection.
   if(next.world.length){const origin=next.world[0],normal=next.world.reduce((n,p,i)=>C.add(n,C.cross(C.sub(p,origin),C.sub(next.world[(i+1)%next.world.length],origin))),[0,0,0]);
   if(C.norm(normal)<1e-12)throw Error('The edited surface polygon is degenerate.');}
   for(const key of ['mappedBoundary','surfacePatch','diagnostics','candidates','calculatedWith','measurement','invalid','invalidReasons','eligible','rejected','jobId'])delete next[key];next.projections=[];next.status='source';
  }
  next.classId=change.classId;next.reviewed=false;next.source.reviewed=false;delete next.source.review;for(const p of [...next.projections,...(next.candidates||[]),...(next.diagnostics||[])]){p.reviewed=false;delete p.review;}
  next.refreshCameraIds=refreshCameraIds.filter(id=>id!==next.source.cameraId);next.editedAt=new Date().toISOString();next.editRevision=(label.editRevision||0)+1;
  return {changed:true,label:next,geometryChanged:!!change.geometryChanged};
 }
 function resetForMesh(label){const next=copy(label);if(next.source.kind==='2d')next.world=[];next.projections=[];next.status='source';next.reviewed=false;next.source.reviewed=false;delete next.source.review;
  for(const key of ['mappedBoundary','surfacePatch','diagnostics','candidates','calculatedWith','measurement','invalid','invalidReasons','eligible','rejected','jobId'])delete next[key];return next;}
 function deletionTargets(labels,id,entireGroup=false){const selected=labels.find(l=>l.id===id);if(!selected)return [];return entireGroup&&selected.damageGroup?labels.filter(l=>l.damageGroup?.id===selected.damageGroup.id):[selected];}
 return {Session,nearestVertex,nearestEdge,hitPolygon,linkedCameras,prepare,deletionTargets,resetForMesh};
}
if(typeof module!=='undefined'&&module.exports)module.exports=Labell3dEditing(require('./core.js'));else globalThis.L3Edit=Labell3dEditing(globalThis.L3);
