/* Local OBJ/MTL companions. Resolution only uses files explicitly selected by the user. */
function LabellMaterials(){
 'use strict';
 const words=text=>Array.from(text.matchAll(/"([^"]*)"|'([^']*)'|(\S+)/g),m=>m[1]??m[2]??m[3]);
 const normalize=value=>{const out=[];for(const part of String(value||'').replace(/\\/g,'/').split('/')){if(!part||part==='.')continue;if(part==='..')out.pop();else out.push(part);}return out.join('/').toLowerCase();};
 const filePath=file=>file.webkitRelativePath||file.name;
 function resolve(files,reference,owner=''){
  const raw=String(reference).replace(/\\/g,'/'),relative=/^(?:[a-z]:|\/)/i.test(raw)?raw:String(owner).replace(/\\/g,'/').replace(/[^/]*$/,'')+raw,target=normalize(relative),exact=files.filter(f=>normalize(filePath(f))===target);
  if(exact.length===1)return exact[0];
  const parts=target.split('/'),ranked=files.map(file=>{const other=normalize(filePath(file)).split('/');let score=0;while(score<parts.length&&score<other.length&&parts.at(-1-score)===other.at(-1-score))score++;return {file,score};}).filter(v=>v.score>0).sort((a,b)=>b.score-a.score);
  if(!ranked.length)return null;
  if(ranked.length>1&&ranked[0].score===ranked[1].score)throw Error('Ambiguous material/texture file: '+reference+'. Link its folder with relative paths.');
  return ranked[0].file;
 }
 function parseMTL(text){
  const materials=new Map();let current=null;
  for(const raw of text.replace(/^\uFEFF/,'').replace(/\\\r?\n/g,' ').split(/\r?\n/)){
   const line=raw.trim();if(!line||line.startsWith('#'))continue;const match=/^(\S+)\s*(.*)$/.exec(line),key=match[1],value=match[2].replace(/\s+#.*$/,'').trim();
   if(key==='newmtl'){const name=words(value).join(' ');if(!name)throw Error('MTL material name is missing.');current={name,color:[1,1,1],scale:[1,1],offset:[0,0],clamp:false};materials.set(name,current);}
   else if(current&&key==='Kd'){const color=words(value).map(Number);if(color.length<3||!color.slice(0,3).every(Number.isFinite))throw Error('Invalid diffuse color for '+current.name);current.color=color.slice(0,3).map(v=>Math.max(0,Math.min(1,v)));}
   else if(current&&key==='map_Kd'){
    const tokens=words(value);let i=0;
    while(tokens[i]?.startsWith('-')){const option=tokens[i++];
     if(['-o','-s','-t'].includes(option)){const values=[];while(values.length<3&&i<tokens.length&&Number.isFinite(Number(tokens[i])))values.push(Number(tokens[i++]));if(!values.length)throw Error('Missing '+option+' values for '+current.name);if(option==='-o')current.offset=[values[0],values[1]??0];if(option==='-s')current.scale=[values[0],values[1]??1];}
     else if(option==='-clamp')current.clamp=tokens[i++]==='on';
     else if(option==='-mm')i+=2;
     else if(['-blendu','-blendv','-boost','-bm','-texres','-imfchan','-type','-cc'].includes(option))i++;
     else throw Error('Unsupported diffuse-map option '+option+' for '+current.name);
    }
    current.diffuse=tokens.slice(i).join(' ');if(!current.diffuse)throw Error('Diffuse texture filename is missing for '+current.name);
   }
  }return materials;
 }
 async function load(libraries,selected,owner){
  const files=Array.from(selected||[]),warnings=[],materials=new Map(),mtls=[];
  const refs=libraries||[];
  if(refs.length){for(const ref of refs){try{const file=resolve(files,ref,owner);if(file&&!mtls.includes(file))mtls.push(file);else if(!file)warnings.push('Missing material file: '+ref);}catch(e){warnings.push(e.message);}}}
  else mtls.push(...files.filter(f=>/\.mtl$/i.test(f.name)));
  for(const file of mtls){try{for(const [name,material] of parseMTL(await file.text())){
   if(materials.has(name)){warnings.push('Duplicate material name: '+name);continue;}
   if(material.diffuse){try{material.file=resolve(files,material.diffuse,filePath(file));if(!material.file)warnings.push('Missing texture: '+material.diffuse);}catch(e){warnings.push(e.message);}}
   materials.set(name,material);
  }}catch(e){warnings.push(file.name+': '+e.message);}}
  return {materials,warnings};
 }
 return {parseMTL,resolve,load,filePath};
}
if(typeof module==='object'&&module.exports)module.exports=LabellMaterials();
else globalThis.L3Materials=LabellMaterials();
