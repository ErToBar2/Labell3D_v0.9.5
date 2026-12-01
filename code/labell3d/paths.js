/* Explicit path remapping. Never choose between equally plausible files. */
function LabellPaths(){
 'use strict';
 const normalize=p=>String(p||'').replace(/\\/g,'/').replace(/\/+$/,'').toLowerCase();
 const filePath=f=>f.localPath||f.webkitRelativePath||f.name;
 const image=p=>/\.(jpe?g|png|webp|tiff?|bmp)$/i.test(p);
 function remap(path,rules=[]){
  const original=String(path||'').replace(/\\/g,'/'),key=normalize(original);
  const matches=rules.filter(r=>normalize(r.from)&&(key===normalize(r.from)||key.startsWith(normalize(r.from)+'/'))).sort((a,b)=>normalize(b.from).length-normalize(a.from).length);
  if(!matches.length)return original;
  const r=matches[0];return String(r.to||'').replace(/\\/g,'/').replace(/\/$/,'')+original.slice(normalize(r.from).length);
 }
 function match(cameras,files,rules=[]){
  files=files.filter(f=>image(filePath(f)));const names=new Map();
  for(const file of files){const key=normalize(filePath(file)).split('/').at(-1);if(!names.has(key))names.set(key,[]);names.get(key).push(file);}
  const matched=[],missing=[],ambiguous=[];
  for(const camera of cameras){const path=normalize(remap(camera.path,rules)),parts=path.split('/'),choices=names.get(parts.at(-1))||[];
   const ranked=choices.map(file=>{const other=normalize(filePath(file)).split('/');let score=0;while(score<parts.length&&score<other.length&&parts.at(-1-score)===other.at(-1-score))score++;return {file,score:normalize(filePath(file))===path?Number.MAX_SAFE_INTEGER:score};}).sort((a,b)=>b.score-a.score);
   if(!ranked.length)missing.push(camera.id);else if(ranked.length>1&&ranked[0].score===ranked[1].score)ambiguous.push(camera.id);else matched.push([camera.id,ranked[0].file]);
  }
  const used=new Set(matched.map(v=>v[1]));return {matched,missing,ambiguous,excluded:files.filter(f=>!used.has(f))};
 }
 return {normalize,remap,match,filePath};
}
if(typeof module==='object'&&module.exports)module.exports=LabellPaths();else globalThis.L3Paths=LabellPaths();
