/* Explicit delivery choices; geometry and quality remain recorded in saved runs. */
(()=>{'use strict';
const app=()=>globalThis.Labell3d,local=()=>globalThis.L3Local,$=id=>app().element(id);
function controls(){const f=$('dataset-export-form');$('dataset-c-policy').hidden=f.elements.stage.value!=='C';}
async function open(){
 if(!local()?.project){app().toast('Open a local project and process its annotations before exporting a dataset.');return;}
 const job=local().activeRun||$('pipeline-run').value;if(!job){$('pipeline').click();app().toast('Process annotations first, then export the saved run.');return;}
 $('dataset-export-form').reset();$('dataset-export-job').value=job;$('dataset-export-error').textContent='';controls();$('dataset-export-dialog').showModal();
}
$('dataset-export-form').onchange=controls;
$('dataset-export-form').onsubmit=async e=>{
 e.preventDefault();const f=e.target,button=$('dataset-export-submit');button.disabled=true;$('dataset-export-error').textContent='';
 try{
  const options={exportDialog:true,stage:f.elements.stage.value,status:f.elements.status.value,split:f.elements.split.value,
   format:f.elements.format.value,insufficientQuality:f.elements.insufficientQuality.value,queue:f.elements.queue.checked,
   settings:{...app().state.settings},tiling:{mode:'current'}};
  await local().save();const result=await local().request('export-dataset',{job:$('dataset-export-job').value,options});
  $('dataset-export-dialog').close();app().toast(result.queued?'Dataset export queued.':'Dataset export started.');local().poll();
 }catch(error){$('dataset-export-error').textContent=error.message;}finally{button.disabled=false;}
};
$('dataset-export-dialog').querySelector('.dialog-close').onclick=()=>$('dataset-export-dialog').close();
$('dataset-export-open').onclick=open;
globalThis.L3DatasetExport={open};
})();
