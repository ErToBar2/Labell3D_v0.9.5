/* Export ownership is a temporary visual layer. Source colors stay untouched. */
(()=>{'use strict';
const colors={train:[.08,.48,.82],valid:[.95,.40,.10],test:[.56,.30,.72]};
function clipPlane(points,eye,forward,near){
 const depth=p=>p.reduce((n,v,k)=>n+(v-eye[k])*forward[k],0),out=[];
 for(let i=0;i<points.length;i++){
  const a=points[i],b=points[(i+1)%points.length],za=depth(a),zb=depth(b);
  if(za>=near)out.push(a);
  if((za>=near)!==(zb>=near)){const t=(near-za)/(zb-za);out.push(a.map((v,k)=>v+t*(b[k]-v)));}
 }
 return out;
}
function estimate(points,settings={}){
 if(!points?.length)return null;
 const origin=[0,1,2].map(k=>points.reduce((n,p)=>n+p[k],0)/points.length);
 let xx=0,xy=0,yy=0;for(const p of points){const x=p[0]-origin[0],y=p[1]-origin[1];xx+=x*x;xy+=x*y;yy+=y*y;}
 const angle=.5*Math.atan2(2*xy,xx-yy),axis=[Math.cos(angle),Math.sin(angle),0];
 const values=points.map(p=>p.reduce((n,v,k)=>n+(v-origin[k])*axis[k],0)),min=Math.min(...values),max=Math.max(...values);
 const border=Number(settings.exportBorderPercent??-1),fraction=border>=0?border/100:1-Number(settings.exportTrainPercent??80)/100;
 const role=['train','valid','test'].includes(settings.exportBridgeRole)?settings.exportBridgeRole:null;
 return {origin,axis,cutoff:min+(max-min)*fraction,groups:{},wholeBridgeRole:role,planned:false,targetTrainPercent:Number(settings.exportTrainPercent??80)};
}
function role(plan,group){return plan?.wholeBridgeRole||plan?.groups?.[group.groupId||group.id]||null;}
if(typeof module!=='undefined'&&module.exports){module.exports={estimate,role,colors,clipPlane};return;}
const app=()=>globalThis.Labell3d,$=id=>app().element(id);
let enabled=false,plan=null,ticket=0,key='';
function geometry(){const scene=app().state.scene,data=scene.data;if(!data)return app().state.labels.flatMap(l=>l.world||[]);const step=Math.max(1,Math.floor(data.positions.length/3/2048)),stride=(data.positionStride||12)/4,points=[];for(let i=0;i<data.positions.length;i+=stride*step)points.push([0,1,2].map(k=>data.positions[i+k]+scene.origin[k]));return points;}
async function refresh(){
 if(!enabled)return;const current=++ticket,scene=app().state.scene,settings=app().state.settings;
 plan=estimate(geometry(),settings);scene.exportSplit=plan;app().drawAll();$('export-split-note').textContent='Planning…';
 const local=globalThis.L3Local,job=local?.activeRun||$('pipeline-run').value;
 if(local?.project&&job){try{const result=await local.request('export-split',{job,settings});if(current!==ticket||!enabled)return;plan=result;}catch(e){if(current!==ticket)return;$('show-export-split').title=e.message;}}
 if(current!==ticket||!enabled)return;
 scene.exportSplit=plan;$('export-split-note').textContent=plan?.wholeBridgeRole?'Whole bridge: '+plan.wholeBridgeRole:plan?.planned?'Planned · '+plan.targetTrainPercent+'% train target':'Geometry estimate';app().drawAll();
}
function apply(scene){
 const next=(globalThis.L3Local?.project?.folder||'')+'/'+(globalThis.L3Local?.activeRun||'')+'/'+(scene.data?.origin||[]).join(',');
 if(next!==key){key=next;if(enabled)queueMicrotask(refresh);}
 scene.exportSplit=enabled?plan:null;
}
function drawBorder(ctx,scene){
 const p=scene.exportSplit;if(!enabled||!p?.axis||p.wholeBridgeRole)return;
 const axis=p.axis,across=[-axis[1],axis[0],0],up=[0,0,1],centre=p.origin.map((v,k)=>v+axis[k]*p.cutoff),r=scene.radius*1.15;
 // A cross-section plane remains visible through the model during split preview.
 centre[2]=scene.origin[2];
 const world=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([a,b])=>centre.map((v,k)=>v+across[k]*r*a+up[k]*r*b)),basis=scene.basis();
 const corners=clipPlane(world,basis.eye,basis.forward,Math.max(scene.radius*.00011,.0000011)).map(p=>scene.project(p));
 if(corners.length<3||corners.some(p=>!p))return;
 ctx.save();ctx.beginPath();corners.forEach((v,i)=>i?ctx.lineTo(...v):ctx.moveTo(...v));ctx.closePath();ctx.fillStyle='rgba(255,255,255,.07)';ctx.fill();ctx.strokeStyle='#273c4d';ctx.lineWidth=2;ctx.setLineDash([7,5]);ctx.stroke();ctx.restore();
}
$('show-export-split').onchange=()=>{enabled=$('show-export-split').checked;$('export-split-legend').hidden=!enabled;if(enabled)refresh();else{ticket++;plan=null;app().state.scene.exportSplit=null;app().drawAll();}};
globalThis.L3ExportSplit={refresh,apply,drawBorder,get enabled(){return enabled;},colors};
})();
