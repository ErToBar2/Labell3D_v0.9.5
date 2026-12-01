/* Small demand-rendered WebGL viewer; all persistent geometry stays in world coordinates. */
class LabellScene {
  constructor(canvas,onDraw,isLocked){
    this.canvas=canvas;this.onDraw=onDraw;this.isLocked=isLocked;this.upAxis='z';this.target=[0,0,2];this.origin=[0,0,0];this.distance=22;this.radius=10;this.yaw=-1.08;this.pitch=.42;this.count=0;this.fov=Math.PI/4;
    const gl=this.gl=canvas.getContext('webgl',{antialias:true,alpha:false,powerPreference:'high-performance'});if(!gl)throw Error('WebGL is unavailable. Try a browser with hardware acceleration.');
    this.uintIndices=gl.getExtension('OES_element_index_uint');this.derivatives=gl.getExtension('OES_standard_derivatives');this.indexBuffer=gl.createBuffer();
    const shader=(type,src)=>{const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;};
    const program=this.program=gl.createProgram();
    gl.attachShader(program,shader(gl.VERTEX_SHADER,`attribute vec3 position;attribute vec3 normal;attribute vec2 texcoord;attribute vec3 vertexColor;
      uniform vec3 eye,right,up,forward;uniform vec4 lens;uniform float bias;
      varying float shade;varying vec3 surfacePosition;varying vec2 uv;varying vec3 vertexTint;
      void main(){surfacePosition=position;uv=texcoord;vertexTint=vertexColor;vec3 p=position-eye;float z=dot(p,forward);
      gl_Position=vec4(dot(p,right)*lens.x,dot(p,up)*lens.y,lens.z*z+lens.w,z);gl_PointSize=4.;gl_Position.z-=bias*gl_Position.w;
      shade=.53+.38*abs(dot(normalize(normal),normalize(vec3(-.35,-.7,1.))));}`));
    gl.attachShader(program,shader(gl.FRAGMENT_SHADER,(this.derivatives?'#extension GL_OES_standard_derivatives : enable\n':'')+`#ifdef GL_FRAGMENT_PRECISION_HIGH
      precision highp float;
      #else
      precision mediump float;
      #endif
      varying float shade;varying vec3 surfacePosition;varying vec2 uv;varying vec3 vertexTint;
      uniform vec3 color,splitAxis,splitOrigin;uniform float splitPaint,splitCutoff,splitRole;uniform float indexed,useTexture,useVertexColor,repeatTexture,alpha;uniform vec4 uvTransform;uniform sampler2D diffuse;
      void main(){float s=shade;`+(this.derivatives?'if(indexed>0.5){vec3 n=normalize(cross(dFdx(surfacePosition),dFdy(surfacePosition)));s=.53+.38*abs(dot(n,normalize(vec3(-.35,-.7,1.))));}':'')+`
      vec3 result=(useVertexColor>.5?vertexTint:color)*s;if(useTexture>.5){vec2 p=uv*uvTransform.xy+uvTransform.zw;if(repeatTexture>.5)p=fract(p);result=color*texture2D(diffuse,p).rgb;}
      if(splitPaint>.5){bool valid=splitRole>1.5||(splitRole<.5&&dot(surfacePosition-splitOrigin,splitAxis)<=splitCutoff);result=splitRole>2.5?vec3(.56,.30,.72):valid?vec3(.95,.40,.10):vec3(.08,.48,.82);}
      gl_FragColor=vec4(result,alpha);}`));
    gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
    this.locations=Object.fromEntries(['splitPaint','splitAxis','splitOrigin','splitCutoff','splitRole','eye','right','up','forward','lens','color','bias','indexed','useTexture','useVertexColor','repeatTexture','uvTransform','diffuse','alpha'].map(k=>[k,gl.getUniformLocation(program,k)]));this.position=gl.getAttribLocation(program,'position');this.normal=gl.getAttribLocation(program,'normal');this.texcoord=gl.getAttribLocation(program,'texcoord');this.vertexColor=gl.getAttribLocation(program,'vertexColor');this.colorBuffer=gl.createBuffer();this.posBuffer=gl.createBuffer();this.normalBuffer=gl.createBuffer();this.uvBuffer=gl.createBuffer();this.evidenceBuffer=gl.createBuffer();this.evidencePoints=[];this.surfaceBuffer=gl.createBuffer();this.surfaceVertices=[];this.damageGroups=[];this.damageBuffer=gl.createBuffer();this.cameraPose=null;
    this.materials=new Map();this.textures=new Map();this.textureGeneration=0;this.textureStatus='No mesh loaded.';this.textureWarnings=[];
    this.fallbackTexture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,this.fallbackTexture);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([255,255,255,255]));gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
    canvas.addEventListener('pointerdown',e=>{if(this.isLocked()||![0,1,2].includes(e.button)||e.ctrlKey||e.metaKey)return;canvas.focus();this.drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||e.button===1||e.button===2};canvas.setPointerCapture(e.pointerId);});
    canvas.addEventListener('pointermove',e=>{if(!this.drag||this.isLocked())return;const dx=e.clientX-this.drag.x,dy=e.clientY-this.drag.y;if(!dx&&!dy)return;this.leaveCamera();this.drag.x=e.clientX;this.drag.y=e.clientY;if(this.drag.pan){const b=this.basis(),s=this.distance*1.1/Math.max(1,canvas.clientHeight);this.target=L3.add(this.target,L3.add(L3.mul(b.right,-dx*s),L3.mul(b.up,dy*s)));}else{this.yaw-=dx*.008;this.pitch=Math.max(-1.48,Math.min(1.48,this.pitch+dy*.008));}this.draw();});
    const end=e=>{this.drag=null;if(canvas.hasPointerCapture(e.pointerId))canvas.releasePointerCapture(e.pointerId);};canvas.addEventListener('pointerup',end);canvas.addEventListener('pointercancel',end);
    canvas.addEventListener('wheel',e=>{e.preventDefault();if(this.isLocked())return;this.leaveCamera();this.distance=Math.max(this.radius*.0002,Math.min(this.radius*40,this.distance*Math.exp(e.deltaY*.001)));this.draw();},{passive:false});
    canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();this.lost=true;});canvas.addEventListener('webglcontextrestored',()=>location.reload());new ResizeObserver(()=>this.draw()).observe(canvas);
  }
  basis(){
    if(this.cameraPose)return this.cameraPose;
    const v=[Math.cos(this.yaw)*Math.cos(this.pitch),Math.sin(this.yaw)*Math.cos(this.pitch),Math.sin(this.pitch)],upAxis=this.upAxis==='y'?[0,1,0]:this.upAxis==='x'?[1,0,0]:[0,0,1];
    const offset=this.upAxis==='y'?[v[0],v[2],-v[1]]:this.upAxis==='x'?[v[2],v[0],v[1]]:v;
    const eye=L3.add(this.target,L3.mul(offset,this.distance)),forward=L3.unit(L3.sub(this.target,eye)),right=L3.unit(L3.cross(forward,upAxis)),up=L3.cross(right,forward);
    return {eye,forward,right,up};
  }
  setMesh(data,{preserveView=false}={}){
    
    this.clearTextures();
    this.data=data;this.origin=data.origin;this.radius=Math.max(data.radius,1e-5);this.count=data.count*3;const gl=this.gl;
    if(data.indices&&!this.uintIndices)throw Error('Prepared bridges require 32-bit WebGL indices. Enable hardware acceleration.');this.indexed=!!data.indices;gl.bindBuffer(gl.ARRAY_BUFFER,this.posBuffer);gl.bufferData(gl.ARRAY_BUFFER,data.positions,gl.STATIC_DRAW);if(data.indices){gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,this.indexBuffer);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,data.indices,gl.STATIC_DRAW);}else{gl.bindBuffer(gl.ARRAY_BUFFER,this.normalBuffer);gl.bufferData(gl.ARRAY_BUFFER,data.normals,gl.STATIC_DRAW);}
    gl.bindBuffer(gl.ARRAY_BUFFER,this.uvBuffer);gl.bufferData(gl.ARRAY_BUFFER,data.texcoords||new Float32Array(0),gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER,this.colorBuffer);gl.bufferData(gl.ARRAY_BUFFER,data.colors||new Float32Array(0),gl.STATIC_DRAW);
    this.reportTextures(data.colors?'OBJ vertex colours loaded; link the model folder for full textures.':data.texcoords?'Link the model folder to load materials and textures.':this.indexed?'Link the original model folder for textures.':'This OBJ has no texture coordinates.',data.textureWarnings||[]);
    this.setDamageGroups(this.damageGroups,this.activeDamage);this.setSurfaceMesh(this.surfaceVertices);this.setEvidence(this.evidencePoints);if(preserveView)this.draw();else this.fit();
  }
  clear(){this.damageGroups=[];this.surfaceVertices=[];this.clearTextures();this.count=0;this.data=null;this.reportTextures('No mesh loaded.');this.draw();}
  clearTextures(){this.textureGeneration++;for(const texture of new Set(this.textures.values()))this.gl.deleteTexture(texture);this.textures.clear();this.materials.clear();}
  reportTextures(status,warnings=[]){this.textureStatus=status;this.textureWarnings=warnings;this.onTextureStatus?.(status,warnings);}
  async loadMaterials(files,owner=''){
    this.clearTextures();const generation=this.textureGeneration,gl=this.gl;
    const result=await L3Materials.load(this.data?.materialLibraries,files,owner);if(generation!==this.textureGeneration)return;
    this.materials=result.materials;const warnings=[...new Set([...(this.data?.textureWarnings||[]),...result.warnings])],loaded=new Map(),used=new Set((this.data?.materialGroups||[]).filter(g=>g.hasUV).map(g=>g.material));
    const uniqueFiles=new Set([...used].map(name=>this.materials.get(name)?.file).filter(Boolean)),textureLimit=Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE),this.textureBudgetMB>0?Math.floor(Math.sqrt(this.textureBudgetMB*1048576/(4*Math.max(1,uniqueFiles.size)))):Infinity);
    for(const name of used){const material=this.materials.get(name);if(!material){warnings.push('No material definition for '+(name||'the unnamed OBJ surface'));continue;}if(!material.file)continue;
      if(loaded.has(material.file)){this.textures.set(name,loaded.get(material.file));continue;}
      this.reportTextures('Loading texture '+(loaded.size+1)+' / '+used.size+'…',warnings);
      const url=URL.createObjectURL(material.file),image=new Image();let texture;
      try{await new Promise((resolve,reject)=>{image.onload=resolve;image.onerror=()=>reject(Error('Cannot decode texture: '+material.file.name));image.src=url;});if(generation!==this.textureGeneration)return;
        texture=gl.createTexture();gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,texture);gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,true);
        gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
        let upload=image;const limit=textureLimit;if(image.naturalWidth>limit||image.naturalHeight>limit){const scale=limit/Math.max(image.naturalWidth,image.naturalHeight),resized=this.canvas.ownerDocument.createElement('canvas');resized.width=Math.max(1,Math.round(image.naturalWidth*scale));resized.height=Math.max(1,Math.round(image.naturalHeight*scale));resized.getContext('2d').drawImage(image,0,0,resized.width,resized.height);upload=resized;warnings.push(material.file.name+': display texture resized to '+resized.width+' × '+resized.height);}
        gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,upload);const error=gl.getError();if(error!==gl.NO_ERROR)throw Error('GPU could not upload '+material.file.name+' ('+image.naturalWidth+' × '+image.naturalHeight+'; GPU maximum dimension '+gl.getParameter(gl.MAX_TEXTURE_SIZE)+', error '+error+').');
        loaded.set(material.file,texture);this.textures.set(name,texture);texture=null;this.draw();
      }catch(error){if(texture)gl.deleteTexture(texture);warnings.push(error.message);}finally{image.onload=null;image.onerror=null;image.src='';URL.revokeObjectURL(url);}
    }
    if(generation!==this.textureGeneration)return;
    const status=loaded.size?loaded.size+' texture image'+(loaded.size===1?'':'s')+' loaded':this.data?.colors?'OBJ vertex colours loaded; link the model folder for full textures.':!this.data?.texcoords?'This OBJ has no texture coordinates.':this.materials.size?'Materials loaded; no diffuse texture image is available.':'Link the OBJ’s MTL file and texture images.';
    this.reportTextures(status+(warnings.length?' · '+warnings.length+' warning'+(warnings.length===1?'':'s')+': '+warnings[0]:''),warnings);this.draw();return {loaded:loaded.size,warnings};
  }
  fit(){this.cameraPose=null;this.target=[...this.origin];this.distance=this.radius*2.8;this.yaw=-1.08;this.pitch=.4;this.draw();}
  draw(){
    if(this.lost)return;const canvas=this.canvas,gl=this.gl,w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
    const ratio=Math.min(canvas.ownerDocument.defaultView.devicePixelRatio||1,2);if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);}
    gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(.902,.929,.949,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.useProgram(this.program);
    const b=this.basis(),near=Math.max(this.radius*.0001,.000001),far=Math.max(this.radius*100,this.distance*4),f=1/Math.tan(this.fov/2),l=this.locations;
    gl.uniform1f(l.splitPaint,0);const split=this.exportSplit;gl.uniform3fv(l.splitAxis,split?.axis||[1,0,0]);gl.uniform3fv(l.splitOrigin,L3.sub(split?.origin||this.origin,this.origin));gl.uniform1f(l.splitCutoff,split?.cutoff||0);gl.uniform1f(l.splitRole,0);
    gl.uniform3fv(l.eye,L3.sub(b.eye,this.origin));for(const k of ['right','up','forward'])gl.uniform3fv(l[k],b[k]);gl.uniform4f(l.lens,f/(w/h),f,(far+near)/(far-near),-2*far*near/(far-near));gl.uniform3f(l.color,.78,.8,.79);gl.uniform1f(l.bias,0);gl.uniform1f(l.alpha,1);gl.uniform1f(l.indexed,this.indexed?1:0);
    gl.bindBuffer(gl.ARRAY_BUFFER,this.posBuffer);gl.enableVertexAttribArray(this.position);gl.vertexAttribPointer(this.position,3,gl.FLOAT,false,this.data?.positionStride||0,0);if(this.indexed){gl.disableVertexAttribArray(this.normal);gl.vertexAttrib3f(this.normal,0,0,1);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,this.indexBuffer);}else{gl.bindBuffer(gl.ARRAY_BUFFER,this.normalBuffer);gl.enableVertexAttribArray(this.normal);gl.vertexAttribPointer(this.normal,3,gl.FLOAT,false,0,0);}
    if(this.data?.texcoords){gl.bindBuffer(gl.ARRAY_BUFFER,this.uvBuffer);gl.enableVertexAttribArray(this.texcoord);gl.vertexAttribPointer(this.texcoord,2,gl.FLOAT,false,0,0);}else{gl.disableVertexAttribArray(this.texcoord);gl.vertexAttrib2f(this.texcoord,0,0);}
    if(this.data?.colors){gl.bindBuffer(gl.ARRAY_BUFFER,this.colorBuffer);gl.enableVertexAttribArray(this.vertexColor);gl.vertexAttribPointer(this.vertexColor,3,gl.FLOAT,false,0,0);}else{gl.disableVertexAttribArray(this.vertexColor);gl.vertexAttrib3f(this.vertexColor,1,1,1);}
    gl.activeTexture(gl.TEXTURE0);gl.uniform1i(l.diffuse,0);
    const groups=this.data?.materialGroups?.length?this.data.materialGroups:[{start:0,count:this.count}];
    for(const group of groups){const material=this.materials.get(group.material),texture=group.hasUV&&this.textures.get(group.material);gl.uniform3fv(l.color,material?.color||[.78,.8,.79]);gl.uniform1f(l.useTexture,texture?1:0);gl.uniform1f(l.useVertexColor,!texture&&this.data?.colors?1:0);gl.uniform1f(l.repeatTexture,material?.clamp?0:1);gl.uniform4f(l.uvTransform,...(material?.scale||[1,1]),...(material?.offset||[0,0]));gl.bindTexture(gl.TEXTURE_2D,texture||this.fallbackTexture);if(group.count){if(this.indexed)gl.drawElements(gl.TRIANGLES,group.count,gl.UNSIGNED_INT,group.start*4);else gl.drawArrays(gl.TRIANGLES,group.start,group.count);}}
    gl.uniform1f(l.useVertexColor,0);gl.disableVertexAttribArray(this.vertexColor);gl.vertexAttrib3f(this.vertexColor,1,1,1);
    if(this.surfaceVertices.length&&this.showSurface!==false){gl.uniform1f(l.useTexture,0);gl.uniform1f(l.indexed,0);gl.uniform1f(l.splitPaint,split?1:0);gl.uniform1f(l.alpha,this.surfaceOpacity??.35);gl.uniform1f(l.bias,.000005);gl.uniform3f(l.color,0,.55,.78);gl.disableVertexAttribArray(this.texcoord);gl.vertexAttrib2f(this.texcoord,0,0);gl.disableVertexAttribArray(this.normal);gl.vertexAttrib3f(this.normal,0,0,1);gl.bindBuffer(gl.ARRAY_BUFFER,this.surfaceBuffer);gl.vertexAttribPointer(this.position,3,gl.FLOAT,false,0,0);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);if(this.damageOnTop||split)gl.disable(gl.DEPTH_TEST);gl.drawArrays(gl.TRIANGLES,0,this.surfaceVertices.length/3);gl.enable(gl.DEPTH_TEST);gl.depthMask(true);gl.disable(gl.BLEND);gl.uniform1f(l.alpha,1);gl.uniform1f(l.splitPaint,0);}
    if(this.damageGroups.length&&this.showSurface!==false){
      gl.uniform1f(l.useTexture,0);gl.uniform1f(l.indexed,0);gl.uniform1f(l.bias,.00001);gl.uniform1f(l.alpha,this.surfaceOpacity??.4);
      gl.disableVertexAttribArray(this.texcoord);gl.vertexAttrib2f(this.texcoord,0,0);gl.disableVertexAttribArray(this.normal);gl.vertexAttrib3f(this.normal,0,0,1);
      gl.bindBuffer(gl.ARRAY_BUFFER,this.damageBuffer);gl.vertexAttribPointer(this.position,3,gl.FLOAT,false,0,0);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);
      if(this.damageOnTop||split)gl.disable(gl.DEPTH_TEST);
      gl.uniform1f(l.splitPaint,split?1:0);
      for(const group of this.damageGroups){const role=split?.wholeBridgeRole||split?.groups?.[group.groupId||group.id];gl.uniform1f(l.splitRole,role==='test'?3:role==='valid'?2:role==='train'?1:0);gl.uniform3fv(l.color,group.color||[.05,.6,.9]);gl.uniform1f(l.alpha,(this.surfaceOpacity??.4)*((group.groupId||group.id)===this.activeDamage?1:.65));gl.drawArrays(gl.TRIANGLES,group.start,group.count);}
      gl.uniform1f(l.splitPaint,0);gl.bindBuffer(gl.ARRAY_BUFFER,this.damageOutlineBuffer);gl.vertexAttribPointer(this.position,3,gl.FLOAT,false,0,0);gl.uniform1f(l.alpha,1);gl.uniform1f(l.bias,.00002);
      for(const group of this.damageGroups)if((group.groupId||group.id)===this.activeDamage){gl.uniform3fv(l.color,group.outlineColor||group.color||[.05,.6,.9]);gl.drawArrays(gl.LINES,group.outlineStart,group.outlineCount);}
      gl.enable(gl.DEPTH_TEST);gl.depthMask(true);gl.disable(gl.BLEND);gl.uniform1f(l.alpha,1);
    }
    if(this.evidencePoints.length){gl.uniform1f(l.useTexture,0);gl.uniform1f(l.indexed,0);gl.disableVertexAttribArray(this.texcoord);gl.vertexAttrib2f(this.texcoord,0,0);gl.uniform1f(l.bias,.00001);gl.uniform3f(l.color,1,.38,.08);gl.disableVertexAttribArray(this.normal);gl.vertexAttrib3f(this.normal,0,0,1);gl.bindBuffer(gl.ARRAY_BUFFER,this.evidenceBuffer);gl.vertexAttribPointer(this.position,3,gl.FLOAT,false,0,0);gl.drawArrays(gl.POINTS,0,this.evidencePoints.length);}this.onDraw?.();
  }
  setEvidence(points){this.evidencePoints=points||[];if(!this.count&&points.length){const bounds=[0,1,2].map(k=>[Math.min(...points.map(p=>p[k])),Math.max(...points.map(p=>p[k]))]);this.origin=bounds.map(v=>(v[0]+v[1])/2);this.radius=Math.max(.05,Math.hypot(...bounds.map(v=>v[1]-v[0]))/2);this.target=[...this.origin];this.distance=this.radius*3;}const data=new Float32Array(this.evidencePoints.flatMap(p=>L3.sub(p,this.origin)));this.gl.bindBuffer(this.gl.ARRAY_BUFFER,this.evidenceBuffer);this.gl.bufferData(this.gl.ARRAY_BUFFER,data,this.gl.STATIC_DRAW);this.draw();}
  focusEvidence(){if(!this.evidencePoints.length)return;this.leaveCamera();const bounds=[0,1,2].map(k=>[Math.min(...this.evidencePoints.map(p=>p[k])),Math.max(...this.evidencePoints.map(p=>p[k]))]);this.target=bounds.map(v=>(v[0]+v[1])/2);this.distance=Math.max(this.radius*.015,Math.hypot(...bounds.map(v=>v[1]-v[0]))*2);this.draw();}
  project(p){const b=this.basis(),q=L3.sub(p,b.eye),z=L3.dot(q,b.forward);if(z<=this.radius*.0001)return null;const f=1/Math.tan(this.fov/2),w=this.canvas.clientWidth,h=this.canvas.clientHeight;return [w/2+L3.dot(q,b.right)/z*f*h/2,h/2-L3.dot(q,b.up)/z*f*h/2];}
  ray(x,y){const b=this.basis(),h=this.canvas.clientHeight,w=this.canvas.clientWidth,t=Math.tan(this.fov/2);return {origin:b.eye,direction:L3.unit(L3.add(b.forward,L3.add(L3.mul(b.right,(2*x-w)/h*t),L3.mul(b.up,(h-2*y)/h*t))))};}
  setSurfaceMesh(vertices){this.surfaceVertices=vertices||[];const data=new Float32Array(this.surfaceVertices.length);for(let i=0;i<data.length;i++)data[i]=this.surfaceVertices[i]-this.origin[i%3];this.gl.bindBuffer(this.gl.ARRAY_BUFFER,this.surfaceBuffer);this.gl.bufferData(this.gl.ARRAY_BUFFER,data,this.gl.STATIC_DRAW);this.draw();}
  setDamageGroups(groups,active){
    this.activeDamage=active;let offset=0,lineOffset=0;
    this.damageGroups=(groups||[]).map(g=>{const outline=g.outline||L3GroupTools.boundaryEdges(g.vertices),item={...g,start:offset,count:g.vertices.length/3,outline,outlineStart:lineOffset,outlineCount:outline.length/3};offset+=item.count;lineOffset+=item.outlineCount;return item;});
    const data=new Float32Array(offset*3),lines=new Float32Array(lineOffset*3);
    for(const g of this.damageGroups){for(let i=0;i<g.vertices.length;i++)data[g.start*3+i]=g.vertices[i]-this.origin[i%3];for(let i=0;i<g.outline.length;i++)lines[g.outlineStart*3+i]=g.outline[i]-this.origin[i%3];}
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER,this.damageBuffer);this.gl.bufferData(this.gl.ARRAY_BUFFER,data,this.gl.STATIC_DRAW);
    this.damageOutlineBuffer??=this.gl.createBuffer();this.gl.bindBuffer(this.gl.ARRAY_BUFFER,this.damageOutlineBuffer);this.gl.bufferData(this.gl.ARRAY_BUFFER,lines,this.gl.STATIC_DRAW);
  }
  useCamera(camera){
    const eye=[...camera.center],right=camera.r.slice(0,3),up=camera.r.slice(3,6).map(v=>-v),forward=camera.r.slice(6,9);
    this.distance=Math.max(this.radius*.02,L3.dot(L3.sub(this.origin,eye),forward));this.target=L3.add(eye,L3.mul(forward,this.distance));this.fov=2*Math.atan(camera.height/(2*camera.fy));this.cameraPose={eye,right,up,forward};this.drag=null;this.draw();
  }
  leaveCamera(){
    if(!this.cameraPose)return;const offset=L3.unit(L3.sub(this.cameraPose.eye,this.target)),v=this.upAxis==='y'?[offset[0],-offset[2],offset[1]]:this.upAxis==='x'?[offset[1],offset[2],offset[0]]:offset;
    this.yaw=Math.atan2(v[1],v[0]);this.pitch=Math.asin(Math.max(-1,Math.min(1,v[2])));this.cameraPose=null;
  }
  capture(){const surface=this.surfaceVertices,evidence=this.evidencePoints,damages=this.damageGroups,split=this.exportSplit;try{this.exportSplit=null;this.surfaceVertices=[];this.evidencePoints=[];this.damageGroups=[];this.draw();return this.canvas.toDataURL("image/png");}finally{this.surfaceVertices=surface;this.evidencePoints=evidence;this.damageGroups=damages;this.exportSplit=split;this.draw();}}
  snapshot(){return {...this.basis(),fov:this.fov,width:this.canvas.clientWidth,height:this.canvas.clientHeight};}
}
