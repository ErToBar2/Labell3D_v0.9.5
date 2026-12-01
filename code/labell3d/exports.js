/* Dependency-free label formats and ZIP storage. No image bytes are included. */
function Labell3dExports() {
  'use strict';
  const json=value=>JSON.stringify(value,null,2);
  function imageNames(cameras) {
    const used=new Set(),result=new Map();
    for(const c of cameras){
      const basename=String(c.path||c.id).replace(/\\/g,'/').split('/').pop(),match=basename.match(/^(.*)(\.[a-z0-9]{1,10})$/i);
      let stem=(match?match[1]:basename).replace(/[<>:"/\\|?*\x00-\x1f]/g,'_').replace(/^[. ]+|[. ]+$/g,'').slice(0,80)||'image';
      if(/^(con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\.|$)/i.test(stem))stem='_'+stem;
      const extension=match?match[2]:'';let name=stem,index=2;while(used.has(name.toLowerCase()))name=stem+'_'+index++;
      used.add(name.toLowerCase());result.set(c.id,{stem:name,file:name+extension});
    }
    return result;
  }
  function observations(data,core) {
    const cameras=new Map(data.cameras.map(c=>[c.id,c])),classes=new Map(data.classes.map(c=>[c.id,c])),output=[],groupIds=new Map([...new Set(data.labels.map(l=>l.damageGroup?.id||l.id))].map((id,i)=>[id,i+1]));
    for(const [labelIndex,l] of data.labels.entries()){
      if(!classes.has(l.classId))throw Error('Unknown class on '+l.id);
      const entries=[...(l.source.kind==='2d'&&l.source.exportExcluded!==true?[{...l.source,provenance:l.source.provenance||'manual',reviewed:l.source.reviewed??l.reviewed}]:[]),...(l.projections||[])],seen=new Set();
      for(const o of entries){
        if(seen.has(o.cameraId))throw Error('Duplicate image observation on '+l.id);seen.add(o.cameraId);
        const c=cameras.get(o.cameraId);if(!c)throw Error('Missing camera '+o.cameraId);
        if(!core.validPolygon(o.points)||o.points.some(p=>p[0]<0||p[1]<0||p[0]>c.width||p[1]>c.height))throw Error('Invalid or out-of-frame polygon on '+l.id+' / '+c.id);
        output.push({labelId:l.id,groupId:groupIds.get(l.damageGroup?.id||l.id),damageId:l.damageGroup?.id||l.id,physicalGroup:!!l.damageGroup,classId:l.classId,className:classes.get(l.classId).name,camera:c,points:o.points,provenance:o.provenance||'projected',reviewed:!!(o.reviewed??l.reviewed),review:o.review||null,visibilityChecked:!!o.visibilityChecked,visibleFraction:o.visibleFraction??null});
      }
    }
    return output;
  }
  const crcTable=Uint32Array.from({length:256},(_,i)=>{for(let j=0;j<8;j++)i=(i&1)?0xedb88320^(i>>>1):i>>>1;return i>>>0;});
  function crc32(bytes){let crc=0xffffffff;for(const b of bytes)crc=crcTable[(crc^b)&255]^(crc>>>8);return (crc^0xffffffff)>>>0;}
  function zip(entries,date=new Date()){
    if(entries.length>65535)throw Error('This export exceeds the ZIP file-count limit. Export smaller subsets.');
    const encoder=new TextEncoder(),names=new Set();let localSize=0,centralSize=0;
    const files=entries.map(([name,content])=>{
      if(/(^\/|\\|(^|\/)\.\.(\/|$))/.test(name)||names.has(name.toLowerCase()))throw Error('Unsafe or duplicate archive filename: '+name);names.add(name.toLowerCase());
      const filename=encoder.encode(name),bytes=typeof content==='string'?encoder.encode(content):content;
      if(filename.length>65535||!(bytes instanceof Uint8Array))throw Error('Invalid ZIP entry.');
      const file={filename,bytes,crc:crc32(bytes),offset:localSize};localSize+=30+filename.length+bytes.length;centralSize+=46+filename.length;return file;
    });
    const size=localSize+centralSize+22;if(size>256*1024*1024)throw Error('Label archive exceeds the 256 MB archive limit. Export fewer targets.');
    const bytes=new Uint8Array(size),view=new DataView(bytes.buffer);let cursor=0;
    const u16=v=>{view.setUint16(cursor,v,true);cursor+=2;},u32=v=>{view.setUint32(cursor,v,true);cursor+=4;},put=b=>{bytes.set(b,cursor);cursor+=b.length;};
    const d=Number.isFinite(date.getTime())?date:new Date('2000-01-01T00:00:00Z'),year=Math.min(2107,Math.max(1980,d.getUTCFullYear()));
    const time=(d.getUTCHours()<<11)|(d.getUTCMinutes()<<5)|(d.getUTCSeconds()>>1),day=((year-1980)<<9)|((d.getUTCMonth()+1)<<5)|d.getUTCDate();
    for(const f of files){u32(0x04034b50);u16(20);u16(0x800);u16(0);u16(time);u16(day);u32(f.crc);u32(f.bytes.length);u32(f.bytes.length);u16(f.filename.length);u16(0);put(f.filename);put(f.bytes);}
    for(const f of files){u32(0x02014b50);u16(20);u16(20);u16(0x800);u16(0);u16(time);u16(day);u32(f.crc);u32(f.bytes.length);u32(f.bytes.length);u16(f.filename.length);u16(0);u16(0);u16(0);u16(0);u32(0);u32(f.offset);put(f.filename);}
    u32(0x06054b50);u16(0);u16(0);u16(files.length);u16(files.length);u32(centralSize);u32(localSize);u16(0);return bytes;
  }
  function build(format,data,core){
    if(format==='native')return {name:'Labell3d-labels.json',mime:'application/json',data:json(data)};
    if(!['coco','yolo','labelme'].includes(format))throw Error('Choose a supported export format.');
    if(format==='labelme'&&new Set(data.classes.map(c=>c.name)).size!==data.classes.length)throw Error('LabelMe uses class names as categories. Rename duplicate classes before exporting.');
    let obs=observations(data,core);const negatives=data.export?.audit?.negativeCameraIds||[];if(!obs.length&&!negatives.length)throw Error('No 2D polygons selected. Add target images, or use native JSON to retain 3D annotations.');
    const ids=new Set([...obs.map(o=>o.camera.id),...negatives]),cameras=data.cameras.filter(c=>ids.has(c.id)),names=imageNames(cameras);
    const byCamera=new Map(cameras.map(c=>[c.id,c]));
    const images=cameras.map(c=>({cameraId:c.id,sourcePath:c.path,imageFile:names.get(c.id).file,width:c.width,height:c.height,confirmedNegative:negatives.includes(c.id)}));
    const imageById=new Map(images.map(im=>[im.cameraId,im]));
    if(format==='coco'){
      const out=core.coco(data.labels,cameras,data.classes);out.info.version='0.9.5';out.info.labell3d_export=data.export;out.info.labell3d_dataset=data.dataset;
      for(const im of out.images){im.file_name=names.get(im.camera_id).file;im.labell3d_source_path=byCamera.get(im.camera_id).path;}
      const groups=new Map();for(const ann of out.annotations){const k=ann.image_id+'|'+ann.damage_id+'|'+ann.category_id;if(!groups.has(k))groups.set(k,[]);groups.get(k).push(ann);}out.annotations=[...groups.values()].map(items=>{if(items.length===1)return items[0];const polygons=core.unionPolygons(items.flatMap(a=>a.segmentation.map(p=>Array.from({length:p.length/2},(_,i)=>p.slice(i*2,i*2+2))))),points=polygons.flat(),xs=points.map(p=>p[0]),ys=points.map(p=>p[1]),x=Math.min(...xs),y=Math.min(...ys);return {...items[0],segmentation:polygons.map(p=>p.flat()),area:polygons.reduce((n,p)=>n+core.area(p),0),bbox:[x,y,Math.max(...xs)-x,Math.max(...ys)-y],labell3d_source_ids:items.map(a=>a.labell3d_id),labell3d_id:items[0].damage_id,reviewed:items.every(a=>a.reviewed)};});if(data.export?.summary){data.export.summary.polygons=out.annotations.reduce((n,a)=>n+a.segmentation.length,0);data.export.summary.instances=out.annotations.length;}out.labell3d_review=data.imageReviews;out.labell3d_image_mapping=images;return {name:'Labell3d-coco.json',mime:'application/json',data:json(out)};
    }
    const regions=new Map();for(const o of obs){const k=o.camera.id+'|'+o.damageId+'|'+o.classId;if(!regions.has(k))regions.set(k,[]);regions.get(k).push(o);}obs=[...regions.values()].flatMap(items=>items.length===1?items:core.unionPolygons(items.map(o=>o.points)).map(points=>({...items[0],points,labelId:items[0].damageId,sourceLabelIds:items.map(o=>o.labelId),reviewed:items.every(o=>o.reviewed)})));
    if(format==='yolo'&&!data.export?.options?.allowMultipartYolo){const count=new Map();for(const o of obs){const k=o.camera.id+'|'+o.damageId;count.set(k,(count.get(k)||0)+1);}if([...count.values()].some(n=>n>1))throw Error('YOLO cannot encode disconnected components as one instance. Choose COCO/LabelMe/native, or explicitly allow separate YOLO components.');}
    const classIndices=new Map(data.classes.map((c,i)=>[c.id,i])),grouped=new Map(cameras.map(c=>[c.id,[]]));for(const o of obs)grouped.get(o.camera.id).push(o);
    if(data.export?.summary){data.export.summary.polygons=obs.length;data.export.summary.instances=format==='yolo'?obs.length:new Set(obs.map(o=>o.camera.id+'|'+o.damageId)).size;}
    const manifest={schema:'labell3d.export-manifest.v1',version:'0.9.5',format,dataset:data.dataset,export:data.export,classes:data.classes.map((c,i)=>({...c,yoloIndex:i})),images,observations:obs.map(o=>({labelId:o.labelId,damageId:o.damageId,physicalGroup:o.physicalGroup,sourceLabelIds:o.sourceLabelIds||[o.labelId],cameraId:o.camera.id,classId:o.classId,provenance:o.provenance,reviewed:o.reviewed,review:o.review,visibilityChecked:o.visibilityChecked,visibleFraction:o.visibleFraction}))};
    const entries=[];
    for(const c of cameras){const name=names.get(c.id),objects=grouped.get(c.id);
      if(format==='yolo'){
        const lines=objects.map(o=>[classIndices.get(o.classId),...o.points.flatMap(p=>[p[0]/c.width,p[1]/c.height]).map(v=>Number(v.toFixed(10)))].join(' '));
        const path='labels/'+name.stem+'.txt';entries.push([path,lines.length?lines.join('\n')+'\n':'']);imageById.get(c.id).labelFile=path;
      }else{
        const out={version:'4.0.0',flags:{labell3d_export:true},shapes:objects.map(o=>({label:o.className,points:o.points,group_id:o.groupId,shape_type:'polygon',flags:{labell3d_grouped:o.physicalGroup,labell3d_projected:o.provenance!=='manual',labell3d_reviewed:o.reviewed},labell3d_id:o.labelId,labell3d_class_id:o.classId,labell3d_damage_id:o.damageId})),imagePath:name.file,imageData:null,imageHeight:c.height,imageWidth:c.width};
        const path='annotations/'+name.stem+'.json';entries.push([path,json(out)]);imageById.get(c.id).labelFile=path;
      }
    }
    if(format==='yolo')entries.push(['classes.txt',data.classes.map(c=>c.name.replace(/[\r\n]/g,' ')).join('\n')+'\n']);
    entries.push(['labell3d-manifest.json',json(manifest)]);
    entries.push(['README.txt','Labell3d '+format+' polygon labels\n\nSource images are not included. Only selected images and explicitly confirmed negatives are listed. Unlisted images are not negative samples.\n'+(format==='yolo'?'Copy the original images to an images/ directory alongside labels/. Use the exact imageFile names in the manifest. Class indices are zero-based, in classes.txt order. Each text line is class followed by normalized x y vertices. Set up your train/validation split separately.\n':'Copy the original images next to the JSON files in annotations/. Use the exact imageFile names in the manifest. imageData is null; LabelMe reads imagePath.\n')+'Filename collisions are resolved in the manifest. Original paths, label identities, review state, and filter settings are retained there.\nNewly generated target views require review. Visibility uses sampled boundaries and does not clip occluded regions. Native Labell3d JSON retains full 3D geometry.\n']);
    return {name:'Labell3d-'+format+'.zip',mime:'application/zip',data:zip(entries,new Date(data.savedAt))};
  }
  return {build,imageNames,observations,zip,crc32};
}
if(typeof module!=='undefined'&&module.exports)module.exports=Labell3dExports();
else globalThis.L3Export=Labell3dExports();
