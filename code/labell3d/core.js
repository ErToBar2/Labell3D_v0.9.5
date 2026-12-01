/* Geometry and camera math are shared by the UI, worker and Node tests. No dependencies. */
function Labell3dCore() {
  'use strict';
  const add=(a,b)=>a.map((x,i)=>x+b[i]), sub=(a,b)=>a.map((x,i)=>x-b[i]), mul=(a,s)=>a.map(x=>x*s);
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0), cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const norm=a=>Math.hypot(...a), unit=a=>mul(a,1/(norm(a)||1));
  const mat=(r,p)=>[dot(r.slice(0,3),p),dot(r.slice(3,6),p),dot(r.slice(6,9),p)];
  const trans=r=>[r[0],r[3],r[6],r[1],r[4],r[7],r[2],r[5],r[8]];
  const area=p=>Math.abs(p.reduce((s,v,i)=>{const q=p[(i+1)%p.length];return s+v[0]*q[1]-q[0]*v[1];},0))/2;
  function validPolygon(p,minArea=1e-7){
    if(!Array.isArray(p)||p.length<3||p.length>2000||p.some(v=>v.length!==2||!v.every(Number.isFinite)))return false;
    const orientation=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
    for(let i=0;i<p.length;i++){
      const a=p[i],b=p[(i+1)%p.length];if(Math.hypot(a[0]-b[0],a[1]-b[1])<1e-8)return false;
      for(let j=i+1;j<p.length;j++){
        if(j===i+1||(i===0&&j===p.length-1))continue;
        const c=p[j],d=p[(j+1)%p.length];
        if(Math.max(a[0],b[0])+1e-10<Math.min(c[0],d[0])||Math.max(c[0],d[0])+1e-10<Math.min(a[0],b[0])||Math.max(a[1],b[1])+1e-10<Math.min(c[1],d[1])||Math.max(c[1],d[1])+1e-10<Math.min(a[1],b[1]))continue;
        if(orientation(a,b,c)*orientation(a,b,d)<=1e-12&&orientation(c,d,a)*orientation(c,d,b)<=1e-12)return false;
      }
    }
    return area(p)>minArea;
  }
  function csvRows(text){
    text=text.replace(/^\uFEFF/,'');const rows=[];let row=[],value='',quoted=false;
    for(let i=0;i<=text.length;i++){
      const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){value+='"';i++;}else quoted=!quoted;}
      else if(!quoted&&(c===','||c==='\n'||c===undefined)){row.push(value.trim());value='';if(c!==','){if(row.some(Boolean))rows.push(row);row=[];}}
      else if(c!=='\r'&&c!==undefined)value+=c;
    }
    if(quoted)throw Error('CSV contains an unclosed quote.');return rows;
  }
  function prepareCamera(c){
    c={...c,center:[...c.center],r:[...c.r]};
    for(const k of ['skew','k1','k2','k3','k4','t1','t2'])c[k]=Number(c[k]||0);
    if(!c.id||!Number.isInteger(c.width)||!Number.isInteger(c.height)||c.width<1||c.height<1||c.width>100000||c.height>100000||!(c.fx>0)||!(c.fy>0)||!Number.isFinite(c.cx)||!Number.isFinite(c.cy)||c.center.length!==3||c.r.length!==9||![...c.center,...c.r,c.fx,c.fy,...['skew','k1','k2','k3','k4','t1','t2'].map(k=>c[k])].every(Number.isFinite))throw Error('Invalid calibration for '+(c.id||'unnamed camera'));
    const rows=[c.r.slice(0,3),c.r.slice(3,6),c.r.slice(6,9)];
    if(rows.some(v=>Math.abs(norm(v)-1)>.005)||[dot(rows[0],rows[1]),dot(rows[0],rows[2]),dot(rows[1],rows[2])].some(v=>Math.abs(v)>.005)||Math.abs(dot(rows[0],cross(rows[1],rows[2]))-1)>.01)throw Error('Camera '+c.id+' has a non-orthonormal rotation. Expected world-to-camera R00…R22.');
    c.id=String(c.id);c.path=typeof c.path==='string'?c.path:c.id;c.invR=trans(c.r);c.invFx=1/c.fx;c.invFy=1/c.fy;c.forward=rows[2];return c;
  }
  function parseCameras(text){
    const rows=csvRows(text);if(rows.length<2)throw Error('Camera CSV has no data rows.');
    const headers=rows.shift().map(h=>h.replace(/^#/,'').replace(/[_\s]/g,'').toLowerCase());const seen=new Set();
    return rows.map((values,i)=>{
      const raw=Object.fromEntries(headers.map((h,j)=>[h,values[j]??'']));
      const get=(names,required=true,fallback=0)=>{for(const n of names)if(raw[n]!==undefined&&raw[n]!=='')return raw[n];if(required)throw Error('CSV row '+(i+2)+': missing '+names[0]);return fallback;};
      const n=(names,required=true,fallback=0)=>{const v=Number(get(names,required,fallback));if(!Number.isFinite(v))throw Error('CSV row '+(i+2)+': invalid '+names[0]);return v;};
      const id=String(get(['name','cameraid','id']));if(seen.has(id))throw Error('Duplicate camera ID: '+id);seen.add(id);
      const c={id,path:String(get(['imagepath','path','filename'],false,id)),width:n(['width']),height:n(['height']),center:['x','y','z'].map(k=>n([k])),r:Array.from({length:9},(_,j)=>n(['r'+Math.floor(j/3)+(j%3)])),fx:n(['fx']),fy:n(['fy']),cx:n(['cx']),cy:n(['cy'])};
      for(const k of ['skew','k1','k2','k3','k4','t1','t2'])c[k]=n([k],false,0);return prepareCamera(c);
    });
  }
  function distortion(c,x,y){
    const r=x*x+y*y,radial=1+c.k1*r+c.k2*r*r+c.k3*r*r*r+c.k4*r*r*r*r;
    const g=2*c.k1+4*c.k2*r+6*c.k3*r*r+8*c.k4*r*r*r,dx=g*x,dy=g*y;
    const j=[radial+x*dx+2*c.t1*y+6*c.t2*x,x*dy+2*c.t1*x+2*c.t2*y,y*dx+2*c.t1*x+2*c.t2*y,radial+y*dy+6*c.t1*y+2*c.t2*x];
    return {x:x*radial+2*c.t1*x*y+c.t2*(r+2*x*x),y:y*radial+c.t1*(r+2*y*y)+2*c.t2*x*y,j,det:j[0]*j[3]-j[1]*j[2]};
  }
  function project(c,p,inside=false){
    const q=mat(c.r,sub(p,c.center));if(q[2]<=1e-8)return null;
    const d=distortion(c,q[0]/q[2],q[1]/q[2]);if(!(d.det>1e-10))return null;
    const uv=[c.fx*d.x+c.skew*d.y+c.cx,c.fy*d.y+c.cy];
    if(!uv.every(Number.isFinite)||inside&&(uv[0]<0||uv[0]>=c.width||uv[1]<0||uv[1]>=c.height))return null;return uv;
  }
  function cameraRay(c,p){
    const yd=(p[1]-c.cy)*c.invFy,xd=(p[0]-c.cx-c.skew*yd)*c.invFx;let x=xd,y=yd;
    for(let i=0;i<40;i++){
      const d=distortion(c,x,y),ex=d.x-xd,ey=d.y-yd;if(!(d.det>1e-12))throw Error('Pixel lies outside the supported distortion domain.');
      if(Math.hypot(ex,ey)<1e-10)return {origin:c.center,direction:unit(mat(c.invR,[x,y,1]))};
      x-=(d.j[3]*ex-d.j[1]*ey)/d.det;y-=(-d.j[2]*ex+d.j[0]*ey)/d.det;
    }
    throw Error('Lens distortion inversion did not converge.');
  }
  function triangulateOBJ(ids,vertices,lineNo) {
    // Project onto the dominant face plane, then clip ears without filling concavities.
    ids=ids.filter((id,i)=>i===0||id!==ids[i-1]);if(ids[0]===ids.at(-1))ids.pop();
    if(ids.length<3)return [];
    const origin=vertices[ids[0]],local=ids.map(id=>sub(vertices[id],origin));let normal=[0,0,0];
    for(let i=0;i<local.length;i++)normal=add(normal,cross(local[i],local[(i+1)%local.length]));
    const axis=normal.map(Math.abs).indexOf(Math.max(...normal.map(Math.abs))),axes=[0,1,2].filter(k=>k!==axis);
    const scale=local.reduce((m,p)=>Math.max(m,Math.abs(p[axes[0]]),Math.abs(p[axes[1]])),0);if(!scale)return [];
    const points=local.map(p=>[p[axes[0]]/scale,p[axes[1]]/scale]),turn=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
    let ring=ids.map((_,i)=>i);const epsilon=1e-12;
    for(let i=0;ring.length>3&&i<ring.length;){const a=points[ring[(i+ring.length-1)%ring.length]],b=points[ring[i]],c=points[ring[(i+1)%ring.length]];
      if(Math.abs(turn(a,b,c))<=epsilon&&(b[0]-a[0])*(b[0]-c[0])+(b[1]-a[1])*(b[1]-c[1])<=epsilon){ring.splice(i,1);i=0;}else i++;}
    const signed=ring.reduce((sum,k,i)=>{const a=points[k],b=points[ring[(i+1)%ring.length]];return sum+a[0]*b[1]-b[0]*a[1];},0);
    if(Math.abs(signed)<=epsilon)throw Error('OBJ face is degenerate or self-intersecting on line '+lineNo);
    const sign=Math.sign(signed),out=[];
    if(ring.every((k,i)=>sign*turn(points[ring[(i+ring.length-1)%ring.length]],points[k],points[ring[(i+1)%ring.length]])>=-epsilon)){
      for(let i=1;i<ring.length-1;i++)out.push([ids[ring[0]],ids[ring[i]],ids[ring[i+1]]]);return out;
    }
    while(ring.length>3){let found=false;
      for(let i=0;i<ring.length;i++){
        const a=ring[(i+ring.length-1)%ring.length],b=ring[i],c=ring[(i+1)%ring.length];if(sign*turn(points[a],points[b],points[c])<=epsilon)continue;
        if(ring.some(k=>k!==a&&k!==b&&k!==c&&sign*turn(points[a],points[b],points[k])>=-epsilon&&sign*turn(points[b],points[c],points[k])>=-epsilon&&sign*turn(points[c],points[a],points[k])>=-epsilon))continue;
        out.push([ids[a],ids[b],ids[c]]);ring.splice(i,1);found=true;break;
      }
      if(!found)throw Error('OBJ face cannot be triangulated on line '+lineNo+'; check for crossing edges.');
    }
    out.push(ring.map(k=>ids[k]));return out;
  }
  function createOBJParser(){
    const vertices=[],vertexColors=[],textureVertices=[],chunks=[],uvChunks=[],colorChunks=[],materialLibraries=[],materialGroups=[];let missingUV=0,material='',hasUV=false,hasColors=false,buffer='',continued='',lineNo=0,polygonFaces=0,length=0,block=null,used=0;
    function triangle(a,b,c,uv,colors){if(norm(cross(sub(b,a),sub(c,a)))<=1e-14)return;
      if(!block||used===block.length){block=new Float64Array(9*65536);chunks.push(block);used=0;}
      const textured=!!uv,start=length/3,last=materialGroups.at(-1);
      if(last&&last.material===material&&last.hasUV===textured)last.count+=3;else materialGroups.push({start,count:3,material,hasUV:textured});
      if(uv){hasUV=true;const index=chunks.length-1,target=uvChunks[index]||(uvChunks[index]=new Float32Array(6*65536));let at=used/3*2;for(const point of uv)for(const value of point)target[at++]=value;}
      if(colors){hasColors=true;const index=chunks.length-1,target=colorChunks[index]||(colorChunks[index]=new Float32Array(9*65536).fill(.78));let at=used;for(const color of colors)for(const value of color||[.78,.8,.79])target[at++]=value;}
      for(const p of [a,b,c])for(const v of p)block[used++]=v;length+=9;
    }
    function line(raw){lineNo++;raw=continued+raw;continued='';if(/\\\s*$/.test(raw)){continued=raw.replace(/\\\s*$/,' ');return;}
      const parts=raw.split('#',1)[0].trim().split(/\s+/);
      if(parts[0]==='v'){
        const v=parts.slice(1,4).map(Number);if(parts.length===5){const w=Number(parts[4]);if(!Number.isFinite(w)||w===0)throw Error('Invalid homogeneous OBJ vertex on line '+lineNo);for(let k=0;k<3;k++)v[k]/=w;}
        if(v.length!==3||!v.every(Number.isFinite))throw Error('Invalid OBJ vertex on line '+lineNo);vertices.push(v);const color=parts.length>=7?parts.slice(-3).map(Number):null;vertexColors.push(color?.every(Number.isFinite)?color.map(v=>Math.max(0,Math.min(1,v/(color.some(x=>x>1)?255:1)))):null);
      }else if(parts[0]==='vt'){
        const uv=[Number(parts[1]),Number(parts[2]??0)];if(!uv.every(Number.isFinite))throw Error('Invalid OBJ texture coordinate on line '+lineNo);textureVertices.push(uv);
      }else if(parts[0]==='mtllib'){
        for(const token of raw.split('#',1)[0].trim().slice(6).trim().matchAll(/"([^"]*)"|'([^']*)'|(\S+)/g)){const name=token[1]??token[2]??token[3];if(!materialLibraries.includes(name))materialLibraries.push(name);}
      }else if(parts[0]==='usemtl')material=parts.slice(1).join(' ').replace(/^(["'])(.*)\1$/,'$2');
      else if(parts[0]==='f'){
        const refs=parts.slice(1).map(v=>{const fields=v.split('/'),n=Number(fields[0]),idx=n<0?vertices.length+n:n-1;if(!Number.isInteger(n)||n===0||idx<0||idx>=vertices.length)throw Error('Invalid OBJ face on line '+lineNo);let uv=null;if(fields[1]){const t=Number(fields[1]),at=t<0?textureVertices.length+t:t-1;if(!Number.isInteger(t)||t===0||at<0||at>=textureVertices.length)missingUV++;else uv=textureVertices[at];}return {id:idx,uv};}),ids=refs.map(r=>r.id);
        if(ids.length<3)throw Error('OBJ face has fewer than 3 vertices on line '+lineNo);
        const emit=face=>{const uv=face.map(id=>refs.find(r=>r.id===id).uv);triangle(...face.map(i=>vertices[i]),uv.every(Boolean)?uv:null,face.some(i=>vertexColors[i])?face.map(i=>vertexColors[i]):null);};
        if(ids.length===3)emit(ids);else{polygonFaces++;for(const face of triangulateOBJ(ids,vertices,lineNo))emit(face);}
      }
    }
    return {write(text,final=false){buffer+=text;let start=0,end;while((end=buffer.indexOf('\n',start))>=0){line(buffer.slice(start,end));start=end+1;}buffer=buffer.slice(start);if(final&&(buffer||continued)){line(buffer);buffer='';if(continued)throw Error('Incomplete OBJ line continuation.');}},finish(){
      if(!length)throw Error('OBJ contains no non-degenerate faces.');const positions=new Float64Array(length);let offset=0;for(const chunk of chunks){const count=Math.min(chunk.length,length-offset);positions.set(chunk.subarray(0,count),offset);offset+=count;}
      const texcoords=hasUV?new Float32Array(length/3*2):null;if(texcoords)for(let i=0;i<uvChunks.length;i++)if(uvChunks[i])texcoords.set(uvChunks[i].subarray(0,Math.min(uvChunks[i].length,texcoords.length-i*6*65536)),i*6*65536);
      const colors=hasColors?new Float32Array(length).fill(.78):null;if(colors)for(let i=0;i<colorChunks.length;i++)if(colorChunks[i])colors.set(colorChunks[i].subarray(0,Math.min(colorChunks[i].length,length-i*9*65536)),i*9*65536);
      return {positions,texcoords,colors,materialLibraries,materialGroups,textureWarnings:missingUV?[missingUV+' OBJ texture references are missing or invalid; those faces use material colors.']:[],vertexCount:vertices.length,polygonFaces};
    }};
  }
  function parseOBJ(text){const parser=createOBJParser();parser.write(text,true);return parser.finish();}
  function renderOBJ(parsed,geometry){
    const source=parsed.positions,count=source.length/9,minimum=geometry?.minimum?.slice()||[Infinity,Infinity,Infinity],maximum=geometry?.maximum?.slice()||[-Infinity,-Infinity,-Infinity];
    if(!geometry)for(let i=0;i<source.length;i++){const axis=i%3;minimum[axis]=Math.min(minimum[axis],source[i]);maximum[axis]=Math.max(maximum[axis],source[i]);}
    const origin=mul(add(minimum,maximum),.5),radius=norm(sub(maximum,minimum))*.5,positions=new Float32Array(source.length),normals=new Float32Array(source.length);
    for(let i=0;i<count;i++){const p=Array.from(source.subarray(i*9,i*9+9)),n=unit(cross(sub(p.slice(3,6),p.slice(0,3)),sub(p.slice(6,9),p.slice(0,3))));for(let j=0;j<9;j++){positions[i*9+j]=p[j]-origin[j%3];normals[i*9+j]=n[j%3];}}
    return {positions,normals,origin,minimum,maximum,radius,count,colors:parsed.colors||null,texcoords:parsed.texcoords||null,materialGroups:parsed.materialGroups||[],materialLibraries:parsed.materialLibraries||[],textureWarnings:parsed.textureWarnings||[]};
  }
  class Mesh {
    constructor(positions){
      this.positions=positions;this.count=positions.length/9;this.minimum=[Infinity,Infinity,Infinity];this.maximum=[-Infinity,-Infinity,-Infinity];
      this.bounds=new Float64Array(this.count*6);this.centers=new Float64Array(this.count*3);
      for(let i=0;i<this.count;i++)for(let k=0;k<3;k++){const min=Math.min(positions[i*9+k],positions[i*9+k+3],positions[i*9+k+6]),max=Math.max(positions[i*9+k],positions[i*9+k+3],positions[i*9+k+6]);this.bounds[i*6+k]=min;this.bounds[i*6+k+3]=max;this.centers[i*3+k]=(min+max)/2;this.minimum[k]=Math.min(this.minimum[k],min);this.maximum[k]=Math.max(this.maximum[k],max);}
      this.origin=mul(add(this.minimum,this.maximum),.5);this.radius=norm(sub(this.maximum,this.minimum))*.5;
      this.order=Array.from({length:this.count},(_,i)=>i);this.nodes=[];this.build(0,this.count);this.centers=null;this.bounds=null;
    }
    build(start,end){
      const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
      for(let n=start;n<end;n++){const t=this.order[n];for(let k=0;k<3;k++){min[k]=Math.min(min[k],this.bounds[t*6+k]);max[k]=Math.max(max[k],this.bounds[t*6+k+3]);}}
      const index=this.nodes.length,node={min,max,start,end,left:-1,right:-1};this.nodes.push(node);
      if(end-start>12){const ext=sub(max,min),axis=ext.indexOf(Math.max(...ext)),sorted=this.order.slice(start,end).sort((a,b)=>this.centers[a*3+axis]-this.centers[b*3+axis]);for(let i=0;i<sorted.length;i++)this.order[start+i]=sorted[i];const mid=(start+end)>>1;node.left=this.build(start,mid);node.right=this.build(mid,end);}
      return index;
    }
    raycast(origin,direction,maxDistance=Infinity){
      let closest=maxDistance,hit=null;const stack=[0],d=unit(direction),p=this.positions;
      while(stack.length){const node=this.nodes[stack.pop()];let low=0,high=closest,valid=true;
        for(let k=0;k<3;k++){if(Math.abs(d[k])<1e-14){if(origin[k]<node.min[k]-1e-10||origin[k]>node.max[k]+1e-10){valid=false;break;}}else{let a=(node.min[k]-origin[k])/d[k],b=(node.max[k]-origin[k])/d[k];if(a>b)[a,b]=[b,a];low=Math.max(low,a);high=Math.min(high,b);if(high<low){valid=false;break;}}}if(!valid)continue;
        if(node.left>=0){stack.push(node.left,node.right);continue;}
        for(let n=node.start;n<node.end;n++){
          const id=this.order[n],o=id*9,a=[p[o],p[o+1],p[o+2]],b=[p[o+3],p[o+4],p[o+5]],c=[p[o+6],p[o+7],p[o+8]],e1=sub(b,a),e2=sub(c,a),h=cross(d,e2),det=dot(e1,h);if(Math.abs(det)<1e-12)continue;
          const inv=1/det,s=sub(origin,a),u=dot(s,h)*inv;if(u<-1e-9||u>1+1e-9)continue;const q=cross(s,e1),v=dot(d,q)*inv;if(v<-1e-9||u+v>1+1e-9)continue;const t=dot(e2,q)*inv;if(t>1e-8&&t<closest){closest=t;hit={point:add(origin,mul(d,t)),distance:t,triangle:id,normal:unit(cross(e1,e2))};}
        }
      }return hit;
    }
    renderData(appearance={}){return renderOBJ({...appearance,positions:this.positions},this);}
  }
  let appearanceProvider=null;
  function setAppearanceProvider(provider){appearanceProvider=provider;}
  function filterSettings(raw={}) {
    const number=(key,fallback,min,max=Infinity)=>Number.isFinite(Number(raw[key]))?Math.min(max,Math.max(min,Number(raw[key]))):fallback;
    return {
      qualityFilter:raw.qualityFilter!==false,
      appearanceFilter:raw.appearanceFilter===true,
      minFootprintWidth:number('minFootprintWidth',0,0),
      minInteriorVisiblePercent:number('minInteriorVisiblePercent',0,0,100),
      minContrast:number('minContrast',.025,0,1),
      minSharpness:number('minSharpness',.02,0,1),
      maxExposureFraction:number('maxExposureFraction',.5,0,1),
      visibilityFilter:raw.visibilityFilter!==false,
      tolerance:number('tolerance',.012,.000001,1000),
      surfaceTolerance:number('surfaceTolerance',.00001,.0000001,1000),
      surfaceSampleSpacing:number('surfaceSampleSpacing',2,.25,16),
      minVisiblePercent:number('minVisiblePercent',100,0,100),
      minProjectionArea:number('minProjectionArea',.25,0),
      maxViewAngle:number('maxViewAngle',85,0,90),
      edgeMargin:number('edgeMargin',0,0),
      maxGsd:number('maxGsd',0,0)
    };
  }
  function inFrame(c,points,margin=0) {
    return points.every(p=>p&&p.every(Number.isFinite)&&p[0]>=margin&&p[1]>=margin&&p[0]<c.width-margin&&p[1]<c.height-margin);
  }
  // Exact local Jacobian of the Brown projection on a world-space tangent plane.
  function surfaceMetrics(c,point,normal) {
    const delta=sub(point,c.center),distance=norm(delta),q=mat(c.r,delta),n=unit(normal);
    if(q[2]<=1e-8||norm(n)<.5||distance<=1e-8)return null;
    const x=q[0]/q[2],y=q[1]/q[2],d=distortion(c,x,y);
    if(!(d.det>1e-10))return null;
    const axes=[[1,0,0],[0,1,0],[0,0,1]],axis=axes[n.map(Math.abs).indexOf(Math.min(...n.map(Math.abs)))];
    const u=unit(cross(n,axis)),v=cross(n,u);
    const derivative=t=>{
      const r=mat(c.r,t),dx=(r[0]-x*r[2])/q[2],dy=(r[1]-y*r[2])/q[2];
      const a=d.j[0]*dx+d.j[1]*dy,b=d.j[2]*dx+d.j[3]*dy;
      return [c.fx*a+c.skew*b,c.fy*b];
    };
    const du=derivative(u),dv=derivative(v),density=Math.abs(du[0]*dv[1]-du[1]*dv[0]);
    if(!Number.isFinite(density)||density<=1e-12)return null;
    const incidence=Math.min(1,Math.abs(dot(delta,n))/distance);
    return {gsd:1/Math.sqrt(density),viewAngle:Math.acos(incidence)*180/Math.PI,incidence,distance,pixel:project(c,point)};
  }
  function polygonGeometry(world) {
    if(!Array.isArray(world)||world.length<3||world.some(p=>!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite)))throw Error('A surface polygon needs at least three finite world vertices.');
    let normal=[0,0,0];const origin=world[0],samples=[];
    for(let i=0;i<world.length;i++){
      const a=world[i],b=world[(i+1)%world.length];normal=add(normal,cross(sub(a,origin),sub(b,origin)));
      for(let j=0;j<4;j++)samples.push(add(a,mul(sub(b,a),j/4)));
    }
    if(norm(normal)<1e-12)throw Error('Surface polygon is degenerate.');
    return {world,normal:unit(normal),center:mul(world.reduce((sum,p)=>add(sum,p),[0,0,0]),1/world.length),samples};
  }
  function resolveWorld(label,mesh,cameras) {
    if(label.world?.length&&(label.source.kind!=='2d'||!mesh))return label.world.map(p=>[...p]);
    if(!mesh)throw Error('Reattach the source OBJ to lift this 2D annotation.');
    const c=cameras.find(c=>c.id===label.source.cameraId);if(!c)throw Error('Source camera calibration is missing.');
    return label.source.points.map(p=>{const ray=cameraRay(c,p),hit=mesh.raycast(ray.origin,ray.direction);if(!hit)throw Error('A polygon vertex misses the mesh. Adjust the source polygon or camera alignment.');return hit.point;});
  }
  function pointVisible(mesh,c,point,tolerance) {
    const delta=sub(point,c.center),distance=norm(delta),hit=mesh.raycast(c.center,delta,distance+tolerance*2);
    return !!hit&&Math.abs(hit.distance-distance)<=tolerance;
  }
  function pointInPolygon(points,p){let inside=false;for(let i=0,j=points.length-1;i<points.length;j=i++){const a=points[i],b=points[j];if((a[1]>p[1])!==(b[1]>p[1])&&p[0]<(b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1])+a[0])inside=!inside;}return inside;}
  function sourceViewCamera(source){
    const v=source?.view;if(!v||![v.eye,v.right,v.up,v.forward].every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite))||!(v.width>0&&v.height>0&&v.fov>0&&v.fov<Math.PI))throw Error('The original 3D drawing view is missing. Edit this annotation in 3D to capture its source view again.');
    const f=v.height/(2*Math.tan(v.fov/2));return prepareCamera({id:'__3d_source__',width:Math.round(v.width),height:Math.round(v.height),center:v.eye,r:[...v.right,...v.up.map(x=>-x),...v.forward],fx:f,fy:f,cx:v.width/2,cy:v.height/2});
  }
  function sourceSurfacePatch(mesh,camera,outline,settings={}){
    // Clip actual mesh faces by the frozen pinhole drawing frustum. This display
    // patch is separate from the full processing pipeline's accepted source solid.
    if(!mesh.nodes||!mesh.positions)return null;
    const sourceOutline=outline;
    if(['k1','k2','k3','k4','t1','t2'].some(k=>camera[k])){
      const perimeter=outline.reduce((n,p,i)=>n+norm(sub(p,outline[(i+1)%outline.length])),0),step=Math.max(4,perimeter/128);
      outline=outline.flatMap((p,i)=>{const q=outline[(i+1)%outline.length],count=Math.max(1,Math.ceil(norm(sub(q,p))/step));return Array.from({length:count},(_,j)=>add(p,mul(sub(q,p),j/count)));});
    }
    const rays=outline.map(p=>cameraRay(camera,p).direction),normalized=rays.map(r=>[dot(r,camera.r.slice(0,3))/dot(r,camera.forward),dot(r,camera.r.slice(3,6))/dot(r,camera.forward),0]);
    const triangles=triangulateOBJ(outline.map((_,i)=>i),normalized,'source annotation'),vertices=[];
    const signed=(n,p)=>dot(n,sub(p,camera.center)),plane=(a,b,inside)=>{let n=unit(cross(a,b));if(dot(n,inside)<0)n=mul(n,-1);return n;};
    const xs=outline.map(p=>p[0]),ys=outline.map(p=>p[1]),box=[[Math.min(...xs),Math.min(...ys)],[Math.max(...xs),Math.min(...ys)],[Math.max(...xs),Math.max(...ys)],[Math.min(...xs),Math.max(...ys)]],br=box.map(p=>cameraRay(camera,p).direction),mid=unit(br.reduce((a,b)=>add(a,b),[0,0,0])),planes=br.map((a,i)=>plane(a,br[(i+1)%4],mid));planes.push(camera.forward);
    const clip=(poly,n)=>{const out=[];for(let i=0;i<poly.length;i++){const a=poly[i],b=poly[(i+1)%poly.length],da=signed(n,a),db=signed(n,b);if(da>=-1e-10)out.push(a);if((da>=0)!==(db>=0))out.push(add(a,mul(sub(b,a),da/(da-db))));}return out;};
    const tolerance=Math.max(filterSettings(settings).surfaceTolerance,mesh.radius*1e-8),visible=p=>pointVisible(mesh,camera,p,tolerance);
    const append=(a,b,c,depth=0)=>{
      const centre=mul(add(add(a,b),c),1/3),probes=[centre,...[a,b,c].map(p=>add(mul(p,.98),mul(centre,.02)))],hits=probes.map(visible);
      if(!hits.some(Boolean))return;
      if(hits.every(Boolean)){vertices.push(...a,...b,...c);return;}
      const pixels=[a,b,c].map(p=>project(camera,p)),span=pixels.every(Boolean)?Math.max(...pixels.map((p,i)=>norm(sub(p,pixels[(i+1)%3])))):Infinity;
      if(depth>=8||span<=1){if(hits[0])vertices.push(...a,...b,...c);return;}
      const ab=mul(add(a,b),.5),bc=mul(add(b,c),.5),ca=mul(add(c,a),.5);append(a,ab,ca,depth+1);append(ab,b,bc,depth+1);append(ca,bc,c,depth+1);append(ab,bc,ca,depth+1);
    };
    const stack=[0];while(stack.length){const node=mesh.nodes[stack.pop()];if(planes.some(n=>signed(n,n.map((v,k)=>v>=0?node.max[k]:node.min[k]))<0))continue;if(node.left>=0){stack.push(node.left,node.right);continue;}
      for(let index=node.start;index<node.end;index++){const offset=mesh.order[index]*9,face=[0,3,6].map(k=>Array.from(mesh.positions.slice(offset+k,offset+k+3)));
        for(const ids of triangles){const centre=unit(ids.reduce((a,i)=>add(a,rays[i]),[0,0,0])),cuts=ids.map((i,j)=>plane(rays[i],rays[ids[(j+1)%3]],centre));let poly=face;for(const n of [...cuts,camera.forward]){poly=clip(poly,n);if(poly.length<3)break;}
          for(let i=1;i+1<poly.length;i++){if(norm(cross(sub(poly[i],poly[0]),sub(poly[i+1],poly[0])))>1e-14)append(poly[0],poly[i],poly[i+1]);}
        }
      }
    }
    let surfaceArea=0;for(let i=0;i<vertices.length;i+=9){const a=vertices.slice(i,i+3),b=vertices.slice(i+3,i+6),c=vertices.slice(i+6,i+9);surfaceArea+=norm(cross(sub(b,a),sub(c,a)))/2;}
    let projectedArea=0;for(let i=0;i<vertices.length;i+=9){const p=[0,3,6].map(k=>project(camera,vertices.slice(i+k,i+k+3)));if(p.every(Boolean))projectedArea+=area(p);}
    const sourceArea=area(sourceOutline),sourceCoverage=sourceArea>0?projectedArea/sourceArea:0;
    return {policy:'labell3d.surface-preview.v2',vertices,surfaceArea,sourceCoverage,sourceAreaPixels:sourceArea,sourceTolerance:tolerance,
      warnings:sourceCoverage<.98?['incomplete-source-surface']:sourceCoverage>1.02?['overlapping-source-surfaces']:[],
      areaUnits:'mesh units squared',areaMethod:'sum of source-visible clipped mesh triangles; interactive preview, not accepted group union',visibility:'adaptive source-view triangle probes; one source pixel at occlusion boundaries',exportable:false};
  }
  function geometryForLabel(label,mesh,cameras,settings={}){
    const world=resolveWorld(label,mesh,cameras),geometry=polygonGeometry(world),manual3D=label.source.kind==='3d'&&label.source.view;
    const source=manual3D?sourceViewCamera(label.source):label.source.kind==='2d'&&mesh?cameras.find(c=>c.id===label.source.cameraId):null;
    if(manual3D&&!mesh)throw Error('Reattach the OBJ to map this 3D annotation onto its source surface.');
    if(source&&mesh){
      const points=manual3D?label.source.pixelPoints||world.map(p=>project(source,p)):label.source.points;
      if(!validPolygon(points,1e-7)||points.length!==world.length)throw Error('The saved drawing outline is inconsistent. Edit the polygon to rebuild its source view.');
      if(manual3D&&world.some((p,i)=>{const q=project(source,p);return !q||Math.hypot(q[0]-points[i][0],q[1]-points[i][1])>.5;}))throw Error('The saved 3D vertices do not match their drawing view. Edit the polygon before projecting it.');
      const perimeter=points.reduce((sum,a,i)=>sum+Math.hypot(...sub(points[(i+1)%points.length],a)),0),spacing=Math.max(filterSettings(settings).surfaceSampleSpacing,perimeter/1500),boundary=[],hits=[];
      for(let i=0;i<points.length;i++){const a=points[i],b=points[(i+1)%points.length],count=Math.max(1,Math.ceil(norm(sub(b,a))/spacing));for(let j=0;j<count;j++){
        const ray=cameraRay(source,add(a,mul(sub(b,a),j/count))),hit=mesh.raycast(ray.origin,ray.direction);
        if(!hit)throw Error('Part of the drawn boundary misses the mesh. Inspect the source view and mapping settings, or adjust the outline.');
        boundary.push(hit.point);hits.push(hit);
      }}
      geometry.world=boundary;geometry.samples=boundary;geometry.sourceCamera=source;geometry.sourcePoints=points;geometry.sourceSampleSpacingPx=spacing;
      geometry.surfacePatch=sourceSurfacePatch(mesh,source,points,settings);
      const centre=mul(boundary.reduce((sum,p)=>add(sum,p),[0,0,0]),1/boundary.length),nearest=hits.reduce((a,b)=>norm(sub(a.point,centre))<norm(sub(b.point,centre))?a:b);
      geometry.center=nearest.point;geometry.normal=nearest.normal;
    }
    geometry.interior=interiorSamples(geometry,label,cameras,mesh);
    if(geometry.unmappedInterior)throw Error('The drawn region includes unmapped mesh gaps. Inspect the source view or use full surface processing for its separate parts.');
    return {world,geometry};
  }
  function interiorSamples(geometry,label,cameras,mesh){
    const n=geometry.normal,axis=n.map(Math.abs).indexOf(Math.min(...n.map(Math.abs))),u=unit(cross(n,[[1,0,0],[0,1,0],[0,0,1]][axis])),v=cross(n,u),base=geometry.world[0];
    const source=geometry.sourceCamera||(label.source.kind==='2d'?cameras.find(c=>c.id===label.source.cameraId):null);
    const points=geometry.sourcePoints||(source?label.source.points:null)||geometry.world.map(p=>[dot(sub(p,base),u),dot(sub(p,base),v)]);
    const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]),min=[Math.min(...xs),Math.min(...ys)],max=[Math.max(...xs),Math.max(...ys)],out=[];
    for(let row=0;row<7;row++){const y=min[1]+(row+.5)/7*(max[1]-min[1]),intersections=[];
      for(let i=0;i<points.length;i++){const a=points[i],b=points[(i+1)%points.length];if((a[1]>y)!==(b[1]>y))intersections.push(a[0]+(y-a[1])*(b[0]-a[0])/(b[1]-a[1]));}
      intersections.sort((a,b)=>a-b);const intervals=[];for(let i=0;i+1<intersections.length;i+=2)intervals.push([intersections[i],intersections[i+1]]);const total=intervals.reduce((n,p)=>n+p[1]-p[0],0);if(total<=0)continue;
      for(let column=0;column<7;column++){let distance=total*(column+.5)/7,x=0;for(const interval of intervals){const length=interval[1]-interval[0];if(distance<=length){x=interval[0]+distance;break;}distance-=length;}const p=[x,y];
        if(source&&mesh){try{const ray=cameraRay(source,p),hit=mesh.raycast(ray.origin,ray.direction);if(hit)out.push(hit.point);else if(geometry.sourceCamera)geometry.unmappedInterior=(geometry.unmappedInterior||0)+1;}catch(error){if(geometry.sourceCamera)throw error;}}
        else out.push(add(base,add(mul(u,p[0]),mul(v,p[1]))));
      }
    }return out;
  }
  function footprintWidth(points){let width=Infinity;for(let i=0;i<points.length;i++){const a=points[i],b=points[(i+1)%points.length],d=[b[0]-a[0],b[1]-a[1]],length=Math.hypot(...d);if(length<1e-10)continue;const p=points.map(v=>(-d[1]*v[0]+d[0]*v[1])/length);width=Math.min(width,Math.max(...p)-Math.min(...p));}return Number.isFinite(width)?width:0;}
  function candidateReasons(candidate,raw={}) {
    const f=filterSettings(raw),m=candidate.metrics||{},reasons=[];
    if(candidate.qualityPending)return ['quality-pending'];
    if(f.visibilityFilter){if(!candidate.visibilityMeasured)reasons.push('visibility-unmeasured');else {if(candidate.visibleFraction+1e-12<f.minVisiblePercent/100)reasons.push('boundary-occluded');if((candidate.interiorVisibleFraction??0)+1e-12<f.minInteriorVisiblePercent/100)reasons.push(candidate.interiorVisibleFraction===null?'interior-unmapped':'interior-occluded');}}
    if(f.qualityFilter){if(candidate.area<f.minProjectionArea)reasons.push('area');if((m.width??Infinity)<f.minFootprintWidth)reasons.push('width');if(m.viewAngle>f.maxViewAngle+1e-8)reasons.push('view-angle');if(f.maxGsd&&m.gsd>f.maxGsd)reasons.push('gsd');if((m.edgeDistance??Infinity)<f.edgeMargin)reasons.push('edge-margin');
      if(f.appearanceFilter){if(!candidate.appearance)reasons.push('image-quality-unavailable');else {if(candidate.appearance.contrast<f.minContrast)reasons.push('contrast');if(candidate.appearance.sharpness<f.minSharpness)reasons.push('sharpness');if(candidate.appearance.exposureFraction>f.maxExposureFraction)reasons.push('exposure');}}
    }return reasons;
  }
  function measureTarget(c,geometry,mesh,filters,existingPoints=null) {
    const points=existingPoints||geometry.world.map(p=>project(c,p));
    if(!inFrame(c,points)||!validPolygon(points)){const finite=points.every(p=>p&&p.every(Number.isFinite)),valid=finite&&validPolygon(points),xs=finite?points.map(p=>p[0]):[],ys=finite?points.map(p=>p[1]):[],overlaps=valid&&Math.max(...xs)>0&&Math.min(...xs)<c.width&&Math.max(...ys)>0&&Math.min(...ys)<c.height;return {invalid:points.some(p=>!p)?'behind-camera-or-distortion':'frame-or-polygon',diagnostic:overlaps?{cameraId:c.id,points,provenance:'projected',reviewed:false,unprojectable:true,reasons:['frame-clipped'],area:area(points)}:null};}
    const metrics=surfaceMetrics(c,geometry.center,geometry.normal);if(!metrics)return {invalid:'degenerate-view'};
    let fraction=null,interior=null;
    // Cache both visibility measures even when a threshold is disabled, when the mesh is available.
    if(mesh){const tolerance=Math.max(filters.tolerance,mesh.radius*1e-7),visible=samples=>samples.filter(p=>inFrame(c,[project(c,p)])&&pointVisible(mesh,c,p,tolerance)).length;
      fraction=visible(geometry.samples)/geometry.samples.length;interior=geometry.interior?.length?visible(geometry.interior)/geometry.interior.length:null;
    }
    const candidate={cameraId:c.id,points:points.map(p=>[...p]),area:area(points),provenance:'projected',reviewed:false,metrics:{gsd:metrics.gsd,viewAngle:metrics.viewAngle,distance:metrics.distance,width:footprintWidth(points),edgeDistance:Math.min(...points.flatMap(p=>[p[0],p[1],c.width-p[0],c.height-p[1]]))},visibilityMeasured:!!mesh,visibilityChecked:filters.visibilityFilter,visibleFraction:filters.visibilityFilter?fraction:null,measuredBoundaryFraction:fraction,interiorVisibleFraction:interior};
    candidate.reasons=candidateReasons({...candidate,visibleFraction:fraction},filters);return candidate;
  }
  function evaluateTarget(c,geometry,mesh,filters,existingPoints=null){if(filters.visibilityFilter&&!mesh)throw Error('Reattach the OBJ to apply the visibility filter, or turn that filter off.');const p=measureTarget(c,geometry,mesh,filters,existingPoints);return !p.invalid&&!p.reasons.length?p:null;}
  function selectCandidates(all,settings={},refreshIds=[]){
    const filters=filterSettings(settings),candidates=all.map(p=>{const next={...p,visibilityChecked:filters.visibilityFilter,visibleFraction:filters.visibilityFilter?(p.measuredBoundaryFraction??p.visibleFraction):null};next.reasons=candidateReasons(next,filters);return next;}).sort(rankTargets),eligible=candidates.filter(p=>!p.reasons.length),best=settings.projectionCount==='all'?eligible:eligible.slice(0,Math.max(1,Number(settings.projectionCount)||4)),keep=new Set(best.map(p=>p.cameraId)),refresh=new Set(refreshIds);
    return {candidates,projections:eligible.filter(p=>keep.has(p.cameraId)||refresh.has(p.cameraId)),eligible:eligible.length,rejected:candidates.length-eligible.length};
  }
  function calculationSettings(settings){return {policy:'labell3d.geometric.v3',...filterSettings(settings),projectionCount:settings.projectionCount||'4'};}
  const rankTargets=(a,b)=>(a.metrics?.gsd??Infinity)-(b.metrics?.gsd??Infinity)||(b.area||0)-(a.area||0)||a.cameraId.localeCompare(b.cameraId);
  async function projectLabel(label,mesh,cameras,settings={},progress=()=>{},cancelled=()=>false) {
    if(cancelled())throw Error('Cancelled');
    progress({phase:'geometry',percent:0,message:'Resolving 3D surface'});
    const filters=filterSettings(settings),{world,geometry}=geometryForLabel(label,mesh,cameras,settings);
    if(filters.visibilityFilter&&!mesh)throw Error('Reattach the OBJ to apply the visibility filter, or turn that filter off.');
    const surface={world,surfacePatch:geometry.surfacePatch||null,mappedBoundary:geometry.sourceCamera?geometry.world:null};
    progress({phase:'geometry',...surface,percent:0});
    if(settings.interactivePreview){
      // Cheap pinhole footprints appear first. Visibility and quality are measured
      // asynchronously for N ranked views, without constructing export tiles.
      const quick=[];let tick=Date.now();
      const relaxed={...filters,visibilityFilter:false,qualityFilter:false,appearanceFilter:false};
      for(let i=0;i<cameras.length;i++){
        if(cancelled())throw Error('Cancelled');const c=cameras[i];
        if(c.id!==label.source.cameraId){const p=measureTarget(c,geometry,null,relaxed);if(!p.invalid)quick.push(p);}
        if(Date.now()-tick>=12){await new Promise(r=>setTimeout(r,0));tick=Date.now();}
      }
      quick.sort(rankTargets);
      const quota=settings.projectionCount==='all'?quick.length:Math.min(quick.length,Math.max(1,Number(settings.projectionCount)||4));
      const preview=p=>({...p,qualityPending:true,provisional:true,reasons:[]}),checked=[];
      progress({phase:'preview',...surface,projections:quick.slice(0,quota).map(preview),percent:5,message:'Checking projected views'});
      await new Promise(r=>setTimeout(r,0));
      let qualityChecked=0,invalid=0,lastPreview=Date.now();
      for(let i=0;i<quick.length&&qualityChecked<quota;i++){
        if(cancelled())throw Error('Cancelled');const c=cameras.find(c=>c.id===quick[i].cameraId);
        const p=measureTarget(c,geometry,mesh,filters);
        const physical=!p.invalid&&!candidateReasons(p,{...filters,appearanceFilter:false}).length;
        if(!p.invalid){
          if(physical){qualityChecked++;if(filters.appearanceFilter&&appearanceProvider)p.appearance=await appearanceProvider(p,c,cancelled);}
          p.interactiveChecked=true;checked.push(p);
        }else invalid++;
        if(physical||Date.now()-lastPreview>=40||i===quick.length-1){
          lastPreview=Date.now();const result=selectCandidates(checked,settings);
          const pending=quick.slice(i+1,i+1+quota-qualityChecked).map(preview);
          progress({phase:'quality',projections:[...result.projections,...pending],candidates:result.candidates,
            percent:Math.round(5+94*Math.max(qualityChecked/Math.max(1,quota),(i+1)/Math.max(1,quick.length))),tested:qualityChecked,total:quota,
            message:'Checked '+(i+1)+' candidate views · '+qualityChecked+' / '+quota+' visible previews'});
        }
        await new Promise(r=>setTimeout(r,0));
      }
      if(cancelled())throw Error('Cancelled');
      return {...surface,...selectCandidates(checked,settings),diagnostics:[],invalid,invalidReasons:{},
        calculatedWith:calculationSettings(settings),measurement:{tolerance:filters.tolerance,policy:'labell3d.geometric.v3',interactiveTargets:qualityChecked}};
    }
    const candidates=[],diagnostics=[],invalidReasons={};let rejected=0,lastProgress=0,lastYield=Date.now();
    for(let index=0;index<cameras.length;index++){
      if(cancelled())throw Error('Cancelled');const c=cameras[index];
      if(c.id!==label.source.cameraId){const candidate=measureTarget(c,geometry,mesh,filters);if(!candidate.invalid){if(filters.appearanceFilter&&appearanceProvider)candidate.appearance=await appearanceProvider(candidate,c, cancelled);candidates.push(candidate);}else{if(candidate.diagnostic)diagnostics.push(candidate.diagnostic);rejected++;invalidReasons[candidate.invalid]=(invalidReasons[candidate.invalid]||0)+1;}}
      if(index===0||index===cameras.length-1||Date.now()-lastProgress>=40){lastProgress=Date.now();progress({phase:'projection',percent:Math.round((index+1)/cameras.length*98),tested:index+1,total:cameras.length});}
      if(Date.now()-lastYield>=12){await new Promise(resolve=>setTimeout(resolve,0));lastYield=Date.now();}
    }
    if(cancelled())throw Error('Cancelled');
    progress({phase:'filtering',percent:99,message:'Applying quality filters'});
    const result=selectCandidates(candidates,settings,settings.refreshCameraIds||label.refreshCameraIds||[]);
    progress({phase:'complete',percent:100,tested:cameras.length,total:cameras.length,message:'Projection complete'});
    return {world,surfacePatch:geometry.surfacePatch||null,mappedBoundary:geometry.sourceCamera?geometry.world:null,...result,diagnostics,invalid:rejected,invalidReasons,calculatedWith:calculationSettings(settings),measurement:{tolerance:filters.tolerance,policy:'labell3d.geometric.v3'}};
  }
  async function prepareExport(labels,mesh,cameras,settings,options,progress=()=>{},cancelled=()=>false) {
    if(!['current','best','all','source'].includes(options.targetMode))throw Error('Choose a supported target-image selection.');
    const count=Number(options.targetCount);
    if(options.targetMode==='best'&&(!Number.isInteger(count)||count<1||count>99999))throw Error('Choose 1–99999 target images per annotation.');
    const filters=filterSettings({...settings,visibilityFilter:options.visibilityFilter}),byCamera=new Map(cameras.map(c=>[c.id,c]));
    const selected=labels.filter(l=>!options.reviewedOnly||l.reviewed),output=[];
    const summary={labels:selected.length,images:0,polygons:0,sourcePolygons:0,targets:0,originalTargets:0,addedTargets:0,removedTargets:0,shortfallLabels:0,unreviewedTargets:0};
    const used=new Set(),details=[];let lastYield=Date.now();summary.cachedWithoutMesh=0;
    for(let i=0;i<selected.length;i++){
      if(cancelled())throw Error('Cancelled');const old=selected[i],label=JSON.parse(JSON.stringify(old));
      const before=new Map((old.projections||[]).filter(p=>p.cameraId!==old.source.cameraId).map(p=>[p.cameraId,p]));
      let candidates=[],eligible=0;
      const report=p=>progress({percent:Math.round((i+(p.percent||0)/100)/Math.max(1,selected.length)*100),labelId:label.id,completed:i,total:selected.length});
      try{
        if(!mesh&&options.targetMode!=='source'&&(filters.visibilityFilter||!label.world?.length||options.targetMode==='current')){
          // Reuse measured pixel observations when no surface is attached. A manual
          // 2D source remains exportable even if it has never been lifted into 3D.
          const existing=options.targetMode==='current'?[...before.values()]:[...(label.candidates||[]),...before.values()];
          const unique=new Map();for(const p of existing)if(p.cameraId!==label.source.cameraId&&!unique.has(p.cameraId))unique.set(p.cameraId,p);
          const valid=[...unique.values()].filter(p=>{const c=byCamera.get(p.cameraId);if(!c)throw Error('Missing calibration for '+p.cameraId);return inFrame(c,p.points)&&validPolygon(p.points);});
          const result=selectCandidates(valid,{...filters,projectionCount:options.targetMode==='best'&&!label.damageGroup?String(count):'all'});
          candidates=result.projections;eligible=result.eligible;summary.cachedWithoutMesh++;
        }else if(options.targetMode==='best'||options.targetMode==='all'){
          if(!cameras.length)throw Error('Load camera calibration to search target images.');
          const result=await projectLabel(label,mesh,cameras,{...filters,projectionCount:options.targetMode==='all'||label.damageGroup?'all':String(count),refreshCameraIds:[]},report,cancelled);
          Object.assign(label,result);candidates=result.projections;eligible=result.eligible;
        }else if(options.targetMode==='current'&&before.size){
          const {world,geometry}=geometryForLabel(label,mesh,cameras,filters),measured=[];label.world=world;
          for(const [cameraId,prior] of before){
            if(cancelled())throw Error('Cancelled');const c=byCamera.get(cameraId);if(!c)throw Error('Missing calibration for '+cameraId);
            const candidate=measureTarget(c,geometry,mesh,filters,label.source.kind==='3d'?null:prior.points);if(!candidate.invalid){measured.push(candidate);if(filters.appearanceFilter)candidate.appearance=prior.appearance||(appearanceProvider?await appearanceProvider(candidate,c,cancelled):null);candidate.reasons=candidateReasons({...candidate,visibleFraction:candidate.measuredBoundaryFraction},filters);if(!candidate.reasons.length)candidates.push(candidate);}
            if(Date.now()-lastYield>=12){await new Promise(resolve=>setTimeout(resolve,0));lastYield=Date.now();}
          }
          candidates.sort(rankTargets);eligible=candidates.length;label.candidates=measured;label.diagnostics=[];label.mappedBoundary=geometry.sourceCamera?geometry.world:null;label.surfacePatch=geometry.surfacePatch||null;label.measurement={policy:'labell3d.geometric.v3',tolerance:filters.tolerance};label.calculatedWith=calculationSettings(filters);
        }
      }catch(error){if(error.message==='Cancelled')throw error;throw Error(label.id+': '+error.message);}
      for(const candidate of candidates){
        const prior=before.get(candidate.cameraId),same=prior&&prior.points.length===candidate.points.length&&prior.points.every((p,j)=>Math.hypot(p[0]-candidate.points[j][0],p[1]-candidate.points[j][1])<1e-5);
        candidate.reviewed=!!(same&&(old.reviewed||prior.reviewed));if(same&&prior.review)candidate.review=JSON.parse(JSON.stringify(prior.review));
      }
      label.source.reviewed=!!(old.reviewed||old.source.reviewed);
      label.reviewed=!!old.reviewed&&candidates.every(p=>p.reviewed);
      label.projections=candidates;label.status=candidates.length?'complete':'source';delete label.jobId;
      const after=new Set(candidates.map(p=>p.cameraId)),added=[...after].filter(id=>!before.has(id)).length,removed=[...before.keys()].filter(id=>!after.has(id)).length;
      summary.originalTargets+=before.size;summary.targets+=candidates.length;summary.addedTargets+=added;summary.removedTargets+=removed;summary.unreviewedTargets+=candidates.filter(p=>!p.reviewed).length;
      if(options.targetMode==='best'&&candidates.length<count)summary.shortfallLabels++;
      if(label.source.kind==='2d'){if(!byCamera.has(label.source.cameraId))throw Error(label.id+': source camera is missing.');summary.sourcePolygons++;used.add(label.source.cameraId);}
      for(const candidate of candidates)used.add(candidate.cameraId);
      details.push({labelId:label.id,originalTargets:before.size,exportTargets:candidates.length,eligible,added,removed});output.push(label);
      progress({percent:Math.round((i+1)/Math.max(1,selected.length)*100),labelId:label.id,completed:i+1,total:selected.length});
      if(Date.now()-lastYield>=12){await new Promise(resolve=>setTimeout(resolve,0));lastYield=Date.now();}
    }
    if(options.targetMode==='best'){
      const groups=new Map();for(const l of output){const id=l.damageGroup?.id||l.id;if(!groups.has(id))groups.set(id,[]);groups.get(id).push(l);}
      for(const members of groups.values()){if(!members.some(l=>l.damageGroup))continue;const sources=new Set(members.filter(l=>l.source.kind==='2d').map(l=>l.source.cameraId)),views=new Map();
        for(const l of members)for(const p of l.projections)if(!sources.has(p.cameraId)){const prior=views.get(p.cameraId);if(!prior||rankTargets(p,prior)<0)views.set(p.cameraId,p);}
        const keep=new Set([...views.values()].sort(rankTargets).slice(0,count).map(p=>p.cameraId));for(const id of sources)keep.add(id);for(const l of members)l.projections=l.projections.filter(p=>keep.has(p.cameraId));
      }
      summary.targets=summary.addedTargets=summary.removedTargets=summary.unreviewedTargets=summary.shortfallLabels=0;used.clear();
      for(const l of output){const old=selected.find(o=>o.id===l.id),before=new Set((old.projections||[]).map(p=>p.cameraId)),after=new Set(l.projections.map(p=>p.cameraId)),added=[...after].filter(id=>!before.has(id)).length,removed=[...before].filter(id=>!after.has(id)).length;
        summary.targets+=l.projections.length;summary.addedTargets+=added;summary.removedTargets+=removed;summary.unreviewedTargets+=l.projections.filter(p=>!p.reviewed).length;if(l.projections.length<count)summary.shortfallLabels++;if(l.source.kind==='2d')used.add(l.source.cameraId);for(const id of after)used.add(id);const detail=details.find(d=>d.labelId===l.id);Object.assign(detail,{exportTargets:l.projections.length,added,removed});l.reviewed=!!old.reviewed&&l.projections.every(p=>p.reviewed);
      }
    }
    if(cancelled())throw Error('Cancelled');summary.polygons=summary.sourcePolygons+summary.targets;summary.images=used.size;
    return {labels:output,summary,details,usedCameraIds:[...used],filters,options:{...options}};
  }
  function unfinished(label){return ['source','queued','running','failed','cancelled'].includes(label.status);}
  function dashedLabel(label,observation=null,settings={}){
    return unfinished(label)||!!(settings.dashUnreviewed&&(observation?.provenance==='projected'||!observation)&&!(observation?.reviewed??label.reviewed));
  }
  function imageObservation(label,camera,settings={}){
    if(label.source.kind==='2d'&&label.source.cameraId===camera.id)return {...label.source,dashed:dashedLabel(label,label.source,settings),provisional:false};
    const pending=(label.projections||[]).find(p=>p.cameraId===camera.id);
    if(['queued','running'].includes(label.status))return pending?{...pending,dashed:!!pending.qualityPending,provisional:!!pending.qualityPending}:null;
    if(unfinished(label)&&label.world?.length>=3){
      if(label.source.kind==='3d')return null; // Never paint unverified vertices through the bridge into arbitrary photographs.
      const points=label.world.map(p=>project(camera,p));
      if(inFrame(camera,points)&&validPolygon(points))return {cameraId:camera.id,points,provenance:'projected',reviewed:false,dashed:true,provisional:true};
      return null;
    }
    const observation=(label.projections||[]).find(p=>p.cameraId===camera.id);
    return observation?{...observation,dashed:dashedLabel(label,observation,settings),provisional:false}:null;
  }
  function demo(){
    const p=[];function box(x,y,z,w,d,h){const v=[[x,y,z],[x+w,y,z],[x+w,y+d,z],[x,y+d,z],[x,y,z+h],[x+w,y,z+h],[x+w,y+d,z+h],[x,y+d,z+h]];for(const f of [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])for(const i of f)p.push(...v[i]);}
    box(-9,-2.1,4,18,4.2,.8);box(-9,-2.2,4.8,18,.25,.55);box(-9,1.95,4.8,18,.25,.55);
    for(const x of [-5,0,5]){box(x-.65,-1,0,1.3,2,4);box(x-1.1,-1.4,3.5,2.2,2.8,.5);box(x-1,-1.4,-.3,2,2.8,.3);}
    const cameras=Array.from({length:8},(_,i)=>{const center=[-7+i*2,-13-(i%2)*2,5.2+(i%3)*.2],forward=unit(sub([0,0,2.5],center)),right=unit(cross(forward,[0,0,1])),down=cross(forward,right);return prepareCamera({id:'DEMO_'+String(i+1).padStart(3,'0'),path:'synthetic/demo_'+(i+1)+'.png',width:1440,height:960,center,r:[...right,...down,...forward],fx:1100,fy:1100,cx:720,cy:480});});
    return {positions:new Float64Array(p),cameras};
  }

  // Polygon union by split boundary segments. Preserve disconnected components;
  // refuse holes/ambiguous topology in polygon-only training formats.
  function unionPolygons(polygons){
    if(!polygons.length)return [];
    if(polygons.length===1)return [polygons[0].map(p=>[...p])];
    const signed=p=>p.reduce((s,a,i)=>s+a[0]*p[(i+1)%p.length][1]-a[1]*p[(i+1)%p.length][0],0)/2;
    const ps=polygons.map(p=>{if(!validPolygon(p))throw Error('Invalid grouped polygon.');return signed(p)<0?[...p].reverse():p;});
    const coordinates=ps.flat(),scale=Math.max(1,...coordinates.flat().map(Math.abs)),eps=scale*1e-9,offset=eps*8,segments=[];
    const sub2=(a,b)=>[a[0]-b[0],a[1]-b[1]],cross2=(a,b)=>a[0]*b[1]-a[1]*b[0],dot2=(a,b)=>a[0]*b[0]+a[1]*b[1];
    const inside=p=>ps.some(poly=>pointInPolygon(poly,p)),edges=ps.flatMap(p=>p.map((a,i)=>({a,b:p[(i+1)%p.length]})));
    if(edges.length>8000)throw Error('Grouped polygon boundary is too complex. Use native export or split the group.');
    for(const edge of edges){const {a,b}=edge,d=sub2(b,a),length=Math.hypot(...d),dd=dot2(d,d),ts=[0,1];if(length<eps)continue;
      for(const other of edges){if(other===edge)continue;const e=sub2(other.b,other.a),q=sub2(other.a,a),den=cross2(d,e);
        if(Math.abs(den)>eps*eps){const t=cross2(q,e)/den,u=cross2(q,d)/den;if(t>0&&t<1&&u>=-1e-9&&u<=1+1e-9)ts.push(t);}
        else if(Math.abs(cross2(q,d))/length<eps){for(const p of [other.a,other.b]){const t=dot2(sub2(p,a),d)/dd;if(t>0&&t<1)ts.push(t);}}
      }
      ts.sort((a,b)=>a-b);for(let i=0;i<ts.length-1;i++){if((ts[i+1]-ts[i])*length<eps)continue;const t=(ts[i]+ts[i+1])/2,mid=[a[0]+d[0]*t,a[1]+d[1]*t],n=[-d[1]/length*offset,d[0]/length*offset];if(inside([mid[0]+n[0],mid[1]+n[1]])&&!inside([mid[0]-n[0],mid[1]-n[1]]))segments.push([ts[i],ts[i+1]].map(t=>[a[0]+d[0]*t,a[1]+d[1]*t]));}
    }
    const id=p=>Math.round(p[0]/eps)+','+Math.round(p[1]/eps),unique=new Map();for(const s of segments)unique.set(id(s[0])+'>'+id(s[1]),s);const remaining=new Map(unique),out=[];
    while(remaining.size){const [startKey,first]=remaining.entries().next().value;remaining.delete(startKey);const loop=[first[0]],start=id(first[0]);let prior=first[0],current=first[1],guard=unique.size+1;
      while(id(current)!==start&&guard-->0){loop.push(current);const choices=[...remaining].filter(([,s])=>id(s[0])===id(current));if(!choices.length)throw Error('Grouped boundaries could not be joined reliably. Use native export or split the group.');
        const d=sub2(current,prior);choices.sort(([,x],[,y])=>{const turn=p=>{const v=sub2(p[1],current);return Math.atan2(cross2(d,v),dot2(d,v));};return turn(y)-turn(x);});const [k,next]=choices[0];remaining.delete(k);prior=current;current=next[1];
      }
      if(guard<=0)throw Error('Grouped polygon topology is ambiguous. Use native export.');
      let changed=true;while(changed&&loop.length>3){changed=false;for(let i=0;i<loop.length;i++){const a=loop[(i+loop.length-1)%loop.length],b=loop[i],c=loop[(i+1)%loop.length];if(Math.abs(cross2(sub2(b,a),sub2(c,b)))<=eps*Math.max(1,Math.hypot(...sub2(c,a)))){loop.splice(i,1);changed=true;break;}}}
      if(signed(loop)<-eps*eps)throw Error('This damage group contains a hole. Use native export; polygon formats cannot safely encode this hole.');
      if(!validPolygon(loop))throw Error('Grouped polygon is invalid. Use native export or split the group.');out.push(loop);
    }if(!out.length)throw Error('Grouped boundaries are below numerical precision. Use native export.');return out;
  }


  function coco(labels,cameras,classes){
    const ids=new Map(cameras.map((c,i)=>[c.id,i+1])),annotations=[];let id=1;
    for(const label of labels){const obs=[...(label.source.kind==='2d'&&label.source.exportExcluded!==true?[{cameraId:label.source.cameraId,points:label.source.points,provenance:label.source.provenance||'manual',reviewed:label.source.reviewed??label.reviewed}]:[]),...(label.projections||[])];for(const o of obs){if(!ids.has(o.cameraId)||!validPolygon(o.points))continue;const xs=o.points.map(p=>p[0]),ys=o.points.map(p=>p[1]),x=Math.min(...xs),y=Math.min(...ys);annotations.push({id:id++,image_id:ids.get(o.cameraId),category_id:label.classId,segmentation:[o.points.flat()],area:area(o.points),bbox:[x,y,Math.max(...xs)-x,Math.max(...ys)-y],iscrowd:0,labell3d_id:label.id,damage_id:label.damageGroup?.id||label.id,labell3d_grouped:!!label.damageGroup,provenance:o.provenance,reviewed:!!(o.reviewed??label.reviewed),visibility_checked:o.visibilityChecked??false});}}
    return {info:{description:'Labell3d polygon export; projected labels require review',version:'0.9.5'},images:cameras.map((c,i)=>({id:i+1,file_name:c.path.replace(/\\/g,'/').split('/').pop(),width:c.width,height:c.height,camera_id:c.id})),categories:classes.map(c=>({id:c.id,name:c.name,color:c.color,supercategory:'damage'})),annotations};
  }
  return {add,sub,mul,dot,cross,norm,unit,mat,trans,area,validPolygon,csvRows,prepareCamera,parseCameras,project,cameraRay,sourceViewCamera,geometryForLabel,parseOBJ,createOBJParser,renderOBJ,Mesh,filterSettings,setAppearanceProvider,inFrame,surfaceMetrics,candidateReasons,selectCandidates,calculationSettings,pointInPolygon,unionPolygons,projectLabel,prepareExport,unfinished,dashedLabel,imageObservation,demo,coco};
}
if(typeof module!=='undefined'&&module.exports)module.exports=Labell3dCore();
else globalThis.L3=Labell3dCore();
