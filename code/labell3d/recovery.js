/* Two-generation recovery. Transactions commit both generations together. */
function Labell3dRecovery(env=globalThis){
 let opening=null,tail=Promise.resolve();
 function open(){if(!env.indexedDB)return Promise.reject(Error('IndexedDB unavailable'));if(opening)return opening;opening=new Promise((resolve,reject)=>{const req=env.indexedDB.open('labell3d-recovery',1);req.onupgradeneeded=()=>req.result.createObjectStore('snapshots');req.onerror=()=>{opening=null;reject(req.error);};req.onblocked=()=>{opening=null;reject(Error('Recovery database is blocked by another open version.'));};req.onsuccess=()=>{const db=req.result;db.onversionchange=()=>{db.close();opening=null;};resolve(db);};});return opening;}
 async function write(data){
  const db=await open();await new Promise((resolve,reject)=>{const tx=db.transaction('snapshots','readwrite'),store=tx.objectStore('snapshots'),req=store.get('latest');req.onsuccess=()=>{if(req.result)store.put(req.result,'previous');store.put(data,'latest');};tx.oncomplete=resolve;tx.onerror=()=>reject(tx.error||Error('Recovery write failed'));tx.onabort=()=>reject(tx.error||Error('Recovery write aborted'));});return {backend:'IndexedDB'};
 }
 function save(data){const copy=JSON.parse(JSON.stringify(data));const task=tail.catch(()=>{}).then(async()=>{try{return await write(copy);}catch(error){if(!env.localStorage)throw error;env.localStorage.setItem('labell3d.recovery',JSON.stringify(copy));return {backend:'localStorage',limited:true};}});tail=task;return task;}
 async function load(generation='latest'){
  await tail.catch(()=>{});let value;try{const db=await open();value=await new Promise((resolve,reject)=>{const tx=db.transaction('snapshots','readonly'),req=tx.objectStore('snapshots').get(generation);req.onsuccess=()=>resolve(req.result);req.onerror=()=>reject(req.error);});}catch{}
  // Legacy/fallback storage can be newer than a retained database snapshot.
  if(generation==='latest'){let old;try{old=JSON.parse(env.localStorage?.getItem('labell3d.recovery')||'null');}catch{}if(old&&(!value||String(old.savedAt)>String(value.savedAt)))value=old;}
  return value||null;
 }
 return {save,load};
}
if(typeof module!=='undefined')module.exports=Labell3dRecovery;else globalThis.L3Recovery=Labell3dRecovery();
