/* Document history and projection reconciliation; independent of browser/UI APIs. */
(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.L3History=api;})(typeof globalThis!=='undefined'?globalThis:this,function(){
'use strict';
const copy=value=>JSON.parse(JSON.stringify(value));
class Timeline{
 constructor(limit=70){this.limit=limit;this.past=[];this.future=[];this.busy=false;}
 peek(direction='undo'){return (direction==='undo'?this.past:this.future).at(-1)||null;}
 record(state,action){if(this.busy)throw Error('Wait for undo/redo to finish.');this.past.push({state,action:{name:'Edit project',...action}});if(this.past.length>this.limit)this.past.shift();this.future=[];}
 async travel(direction,{capture,restore,confirm=()=>true}){
  if(this.busy)return false;const source=direction==='undo'?this.past:this.future,destination=direction==='undo'?this.future:this.past,entry=source.at(-1);if(!entry)return false;
  this.busy=true;
  try{
   if(direction==='undo'&&entry.action.reprojection&&!await confirm(entry.action))return false;
   const current=capture();await restore(entry.state);source.pop();destination.push({state:current,action:entry.action});return entry.action;
  }finally{this.busy=false;}
 }
 settle(jobId,patch){for(const entry of [...this.past,...this.future])settleProjection(entry.state,jobId,patch);}
}
function settleProjection(state,jobId,patch){
 const label=state.labels.find(l=>l.jobId===jobId&&['queued','running'].includes(l.status));if(!label)return false;
 Object.assign(label,copy(patch));state.pending=(state.pending||[]).filter(job=>job.id!==jobId);return true;
}
function shortcut(e){if(!(e.ctrlKey||e.metaKey)||e.altKey||e.repeat)return null;const key=String(e.key).toLowerCase();if(key==='z')return e.shiftKey?'redo':'undo';if(key==='y')return 'redo';return null;}
function appendVertex(d,point,world){d.points.push(point);if(world)d.world.push(world);d.redoPoints=[];}
function undoVertex(d){if(!d.points.length)return false;(d.redoPoints??=[]).push({point:d.points.pop(),world:d.world.pop()});return true;}
function redoVertex(d){const item=d.redoPoints?.pop();if(!item)return false;d.points.push(item.point);if(item.world)d.world.push(item.world);return true;}
return {Timeline,settleProjection,shortcut,appendVertex,undoVertex,redoVertex};
});
