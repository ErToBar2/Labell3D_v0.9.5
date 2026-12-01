/* Geometry used by group navigation, picking and linked-image framing. */
function Labell3dGroupTools(){
 const bounds=points=>{if(!points.length)return null;const lo=[...points[0]],hi=[...points[0]];for(const p of points)for(let k=0;k<p.length;k++){lo[k]=Math.min(lo[k],p[k]);hi[k]=Math.max(hi[k],p[k]);}return [lo,hi];};
 function fit(box,iw,ih,cw,ch,padding=1.35){const bw=Math.max(8,box[1][0]-box[0][0])*padding,bh=Math.max(8,box[1][1]-box[0][1])*padding,scale=Math.min(cw/bw,ch/bh),base=Math.min(cw/iw,ch/ih),zoom=Math.max(.2,Math.min(100,scale/base)),s=base*zoom;return {zoom,dx:(iw/2-(box[0][0]+box[1][0])/2)*s,dy:(ih/2-(box[0][1]+box[1][1])/2)*s};}
 function crop(box,iw,ih){const cx=(box[0][0]+box[1][0])/2,cy=(box[0][1]+box[1][1])/2,w=Math.max(96,(box[1][0]-box[0][0])*1.6),h=Math.max(96,(box[1][1]-box[0][1])*1.6);return [Math.max(0,Math.floor(cx-w/2)),Math.max(0,Math.floor(cy-h/2)),Math.min(iw,Math.ceil(cx+w/2)),Math.min(ih,Math.ceil(cy+h/2))];}
 const sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0),cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
 function rayTriangle(ray,a,b,c){const ab=sub(b,a),ac=sub(c,a),p=cross(ray.direction,ac),det=dot(ab,p);if(Math.abs(det)<1e-12)return null;const t=sub(ray.origin,a),u=dot(t,p)/det;if(u<0||u>1)return null;const q=cross(t,ab),v=dot(ray.direction,q)/det;if(v<0||u+v>1)return null;const d=dot(ac,q)/det;return d>0?d:null;}
 function pick(groups,ray,maximum=Infinity){let best=null,distance=maximum;for(const g of groups)for(let i=0;i<g.vertices.length;i+=9){const d=rayTriangle(ray,g.vertices.slice(i,i+3),g.vertices.slice(i+3,i+6),g.vertices.slice(i+6,i+9));if(d!==null&&d<distance){distance=d;best=g.id;}}return best;}
 function maskHit(mask,x,y){if(!mask)return false;const r=mask.roi||[0,0,mask.size[1],mask.size[0]],px=Math.floor(x)-r[0],py=Math.floor(y)-r[1];if(px<0||py<0||px>=r[2]||py>=r[3])return false;const at=py*r[2]+px;let offset=0;for(let i=0;i<mask.counts.length;i++){offset+=mask.counts[i];if(at<offset)return i%2===1;}return false;}
 function triangles(points){if(points.length<3)return [];let p=points.slice();if(p[0].every((v,k)=>v===p.at(-1)[k]))p.pop();const normal=p.reduce((n,a,i)=>{const b=p[(i+1)%p.length];return n.map((v,k)=>v+cross(sub(a,p[0]),sub(b,p[0]))[k]);},[0,0,0]),axis=normal.map(Math.abs).indexOf(Math.max(...normal.map(Math.abs))),axes=[0,1,2].filter(k=>k!==axis),xy=p.map(v=>axes.map(k=>v[k])),cr=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]),ids=p.map((_,i)=>i),out=[];if(xy.reduce((s,a,i)=>{const b=xy[(i+1)%xy.length];return s+a[0]*b[1]-a[1]*b[0];},0)<0)ids.reverse();let guard=p.length*p.length;while(ids.length>3&&guard-->0){let found=false;for(let i=0;i<ids.length;i++){const a=ids[(i+ids.length-1)%ids.length],b=ids[i],c=ids[(i+1)%ids.length];if(cr(xy[a],xy[b],xy[c])<=1e-12)continue;if(ids.some(j=>![a,b,c].includes(j)&&cr(xy[a],xy[b],xy[j])>=0&&cr(xy[b],xy[c],xy[j])>=0&&cr(xy[c],xy[a],xy[j])>=0))continue;out.push(...p[a],...p[b],...p[c]);ids.splice(i,1);found=true;break;}if(!found)return [];}if(ids.length===3)for(const i of ids)out.push(...p[i]);return out;}
 function drawRings(ctx,rings,t,{fill=null,stroke=null,width=1,dash=[]}={}){if(!rings?.length)return;ctx.save();ctx.beginPath();for(const ring of rings){ring.forEach((p,i)=>{const x=t.x+p[0]*t.scale,y=t.y+p[1]*t.scale;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.closePath();}if(fill){ctx.fillStyle=fill;ctx.fill('evenodd');}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.setLineDash?.(dash);ctx.stroke();}ctx.restore();}
 function gridTiles(tiles,box){return tiles.filter(t=>t.x<box[1][0]&&t.x+t.width>box[0][0]&&t.y<box[1][1]&&t.y+t.height>box[0][1]);}
 function exportedGroupTiles(tiles,box,groupId){return gridTiles(tiles,box).filter(t=>t.status==='would_export'&&(t.exportLabels||[]).some(row=>row.groupId===groupId&&row.rings?.some(r=>r.length>=3)));}

 // Pick a real triangle centroid closest to the area-weighted group centre.
 // Bounding-box centres can be in empty space or behind another bridge face.
 function surfacePivot(vertices){
  const samples=[];let area=0,centre=[0,0,0];
  for(let i=0;i+8<vertices.length;i+=9){const a=vertices.slice(i,i+3),b=vertices.slice(i+3,i+6),c=vertices.slice(i+6,i+9),n=cross(sub(b,a),sub(c,a)),w=Math.hypot(...n);if(!Number.isFinite(w)||w<=1e-15)continue;const point=a.map((v,k)=>(v+b[k]+c[k])/3);samples.push({point,normal:n.map(v=>v/w),area:w});area+=w;centre=centre.map((v,k)=>v+w*point[k]);}
  if(!samples.length)return null;centre=centre.map(v=>v/area);return samples.reduce((best,s)=>Math.hypot(...sub(s.point,centre))<Math.hypot(...sub(best.point,centre))?s:best);
 }
 // A non-planar control ring is not a surface. Never fill its chord through a wall.
 function labelSurface(label){
  const patch=label.surfacePatch,valid=/^labell3d\.surface-preview\.v[12]$/.test(patch?.policy||'')&&Array.isArray(patch.vertices)&&patch.vertices.length%9===0&&patch.vertices.every(Number.isFinite);
  const pending=!valid&&(label.world||[]).length>=3,vertices=valid?patch.vertices:[];
  let area=null;if(valid&&vertices.length){area=0;for(let i=0;i<vertices.length;i+=9)area+=Math.hypot(...cross(sub(vertices.slice(i+3,i+6),vertices.slice(i,i+3)),sub(vertices.slice(i+6,i+9),vertices.slice(i,i+3))))/2;}
  const ring=valid?(label.mappedBoundary||label.world||[]):[],outline=ring.length>=3?ring.flatMap((p,i)=>[...p,...ring[(i+1)%ring.length]]):[];
  return {vertices,pending,area,outline};
 }
 function sourceColor(id){let hash=0;for(const c of String(id))hash=(hash*31+c.charCodeAt(0))>>>0;const hue=hash%360,s=.68,l=.46,a=s*Math.min(l,1-l),f=n=>{const k=(n+hue/30)%12;return l-a*Math.max(-1,Math.min(k-3,9-k,1));};return '#'+[f(0),f(8),f(4)].map(v=>Math.round(v*255).toString(16).padStart(2,'0')).join('');}
 function classColor(classes,id){return classes?.find(c=>String(c.id)===String(id))?.color||'#398eb7';}
 function rgb(hex){return [1,3,5].map(i=>parseInt(hex.slice(i,i+2),16)/255);}
 const mappingCache=new WeakMap();
 function displayMappings(mappings){
  // Older running services can finish processing without a restart. Their
  // cached vectors contain enough provenance to apply the same display rules.
  if(!mappings||mappings.contours||!mappings.combined)return mappings;
  if(mappingCache.has(mappings))return mappingCache.get(mappings);
  const original=new Set((mappings.originals||[]).filter(r=>r.qualityStatus==='original').map(r=>r.groupId)),accepted=new Set(mappings.combined.filter(r=>r.qualityStatus!=='ignored').map(r=>r.groupId)),rejected=new Set((mappings.individuals||[]).filter(r=>r.qualityStatus==='ignored').map(r=>r.groupId));
  const combined=mappings.combined.filter(r=>r.qualityStatus!=='ignored'||!original.has(r.groupId)&&(!accepted.has(r.groupId)||rejected.has(r.groupId)));
  const contours=combined.filter(r=>!accepted.has(r.groupId)||r.qualityStatus!=='ignored');
  const value={...mappings,combined,contours,individuals:(mappings.individuals||[]).filter(r=>!original.has(r.groupId)),allCombined:(mappings.allCombined||combined).filter(r=>!original.has(r.groupId)).concat(combined.filter(r=>original.has(r.groupId)))};
  mappingCache.set(mappings,value);return value;
 }
 function drawMappings(ctx,mappings,t,{individual=false,classes=[],opacity=.2,active='',outlinesOnly=false,quality=true}={}){
  if(!mappings)return false;
  mappings=displayMappings(mappings);
  const rows=individual?[...(mappings.individuals||[]),...(mappings.originals||[])]:(!quality&&mappings.allCombined?mappings.allCombined:mappings.combined)||[];
  for(const row of rows){const ignored=quality&&row.qualityStatus==='ignored',color=ignored?'#000000':individual?sourceColor(row.id):classColor(classes,row.classId),selected=row.groupId===active;
   drawRings(ctx,row.rings,t,{fill:outlinesOnly?null:(ignored?'#888888':color)+Math.round(opacity*255).toString(16).padStart(2,'0'),stroke:!individual&&mappings.contours?null:color,width:selected?2.5:1,dash:individual&&row.kind==='projection'?[5,3]:[]});
  }
  if(!individual&&mappings.contours)for(const row of quality?mappings.contours:mappings.allCombined||mappings.contours){const selected=row.groupId===active,color=quality&&row.qualityStatus==='ignored'?'#000000':selected?sourceColor(row.groupId):classColor(classes,row.classId);drawRings(ctx,row.rings,t,{stroke:color,width:selected?2.5:1});}
  return true;
 }
 // Display-only contour extraction. Never weld or rewrite the input triangles.
 // Independently clipped faces can meet at T-junctions: AB on one face and
 // AM + MB on its neighbour. Whole-edge counts alone leave those seams visible.
 const boundaryCache=new WeakMap();
 function boundaryEdges(vertices){
  if(boundaryCache.has(vertices))return boundaryCache.get(vertices);
  const origin=vertices.slice(0,3),epsilon=1e-7,edges=new Map(),triangles=new Set();
  const key=p=>p.map((v,k)=>Math.round((v-origin[k])/epsilon)).join(',');
  for(let i=0;i+8<vertices.length;i+=9){
   const p=[0,3,6].map(k=>vertices.slice(i+k,i+k+3));if(!p.every(a=>a.every(Number.isFinite)))continue;
   const keys=p.map(key),triangle=keys.slice().sort().join('|');
   if(new Set(keys).size<3||triangles.has(triangle))continue;triangles.add(triangle);
   for(let k=0;k<3;k++){
    const a=p[k],b=p[(k+1)%3],ka=keys[k],kb=keys[(k+1)%3],id=ka<kb?ka+'|'+kb:kb+'|'+ka,prior=edges.get(id);
    if(prior){prior.count++;continue;}
    const delta=sub(b,a),length=Math.hypot(...delta);
    edges.set(id,{a,b,count:1,length,direction:delta.map(v=>v/length),lo:a.map((v,j)=>Math.min(v,b[j])-epsilon),hi:a.map((v,j)=>Math.max(v,b[j])+epsilon)});
   }
  }
  const pending=[...edges.values()].filter(e=>e.count===1&&e.length>epsilon);
  // A small AABB tree avoids comparing every unmatched edge with every other.
  function tree(items){
   if(!items.length)return null;
   const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
   for(const e of items)for(let k=0;k<3;k++){lo[k]=Math.min(lo[k],e.lo[k]);hi[k]=Math.max(hi[k],e.hi[k]);}
   if(items.length<=12)return {lo,hi,items};
   const span=sub(hi,lo),axis=span.indexOf(Math.max(...span));
   items.sort((a,b)=>(a.lo[axis]+a.hi[axis])-(b.lo[axis]+b.hi[axis]));const mid=items.length>>1;
   return {lo,hi,left:tree(items.slice(0,mid)),right:tree(items.slice(mid))};
  }
  const root=tree(pending.slice()),result=[];
  function overlaps(a,b){return a.lo.every((v,k)=>v<=b.hi[k]&&a.hi[k]>=b.lo[k]);}
  for(const edge of pending){
   const covered=[],stack=root?[root]:[];
   while(stack.length){
    const node=stack.pop();if(!overlaps(edge,node))continue;
    if(!node.items){stack.push(node.left,node.right);continue;}
    for(const other of node.items){
     if(other===edge||!overlaps(edge,other))continue;
     const first=sub(other.a,edge.a),second=sub(other.b,edge.a),start=dot(first,edge.direction),end=dot(second,edge.direction);
     // Both endpoints must lie on this 3D line. This preserves real gaps,
     // separate sheets, bends and edges that touch at just one point.
     if(Math.hypot(...cross(first,edge.direction))>epsilon||Math.hypot(...cross(second,edge.direction))>epsilon)continue;
     const low=Math.max(0,Math.min(start,end)),high=Math.min(edge.length,Math.max(start,end));
     if(high-low>epsilon)covered.push([low,high]);
    }
   }
   covered.sort((a,b)=>a[0]-b[0]);let cursor=0;
   const emit=(a,b)=>{if(b-a>epsilon)result.push(...edge.a.map((v,k)=>v+edge.direction[k]*a),...edge.a.map((v,k)=>v+edge.direction[k]*b));};
   for(const [low,high] of covered){if(low>cursor)emit(cursor,low);cursor=Math.max(cursor,high);}
   emit(cursor,edge.length);
  }
  boundaryCache.set(vertices,result);return result;
 }
 function pendingManual(label){return label.source?.kind==='3d'&&(!label.surfacePatch?.vertices?.length||label.status!=='complete');}
 return {displayMappings,exportedGroupTiles,pendingManual,boundaryEdges,labelSurface,surfacePivot,drawMappings,sourceColor,classColor,rgb,drawRings,gridTiles,bounds,fit,crop,rayTriangle,pick,maskHit,triangles};
}
if(typeof module!=='undefined'&&module.exports)module.exports=Labell3dGroupTools();else globalThis.L3GroupTools=Labell3dGroupTools();
