let meta=null,a=null;
const constructors={'<f4':Float32Array,'<f8':Float64Array,'<u4':Uint32Array,'<u2':Uint16Array,'|u1':Uint8Array};
function rows(name,state){const d=meta.arrays[name],n=meta.groups;return a[name].subarray(state*n,(state+1)*n)}
function calculate(config){
 const state=config.state||0,G=meta.groups,area=rows('groupArea',state),views=rows('groupViews',state),best=rows('groupConfidence',state),mapped=rows('groupMapped',state),angle=rows('groupAngle',state);
 const groups=new Uint8Array(G);let retained=0;
 for(let i=0;i<G;i++){groups[i]=Number(area[i]+1e-12>=(config.minArea||0)&&views[i]>=(config.minViews||1)&&best[i]+1e-7>=(config.minBestConfidence||0)&&mapped[i]+1e-7>=(config.minMapped||0)&&angle[i]+1e-5>=(config.minAngle||0));retained+=groups[i]}
 for(const i of config.excludedGroups||[]){if(groups[i]){groups[i]=0;retained--}}
 const lo=a.atomOffsets[state],hi=a.atomOffsets[state+1],covered=new Uint8Array(hi-lo);let pa=0,tp=0;
 for(let atom=lo;atom<hi;atom++){for(let k=a.ownerOffsets[atom];k<a.ownerOffsets[atom+1];k++){if(groups[a.ownerGroups[k]]){covered[atom-lo]=1;pa+=a.atomArea[atom];tp+=a.atomTP[atom];break}}}
 const gtTP=new Float64Array(a.gtArea.length);for(let k=a.gtOffsets[state];k<a.gtOffsets[state+1];k++)if(covered[a.gtAtoms[k]-lo])gtTP[a.gtIds[k]]+=a.gtWeights[k];
 const confidence=meta.confidence[state%meta.confidence.length],pixels=meta.pixels[Math.floor(state/meta.confidence.length)],observations=new Uint8Array(meta.observations);let observationCount=0;
 for(let i=0;i<observations.length;i++){observations[i]=Number(a.obsNonempty[i]&&a.obsPixels[i]>=pixels&&a.obsConfidence[i]+1e-7>=confidence&&groups[a.obsGroup[i]]);observationCount+=observations[i]}
 const ga=meta.baseline.gt_area_m2;
 return{state,groups,observations,tp_area_m2:tp,fp_area_m2:pa-tp,fn_area_m2:ga-tp,prediction_area_m2:pa,gt_area_m2:ga,
   precision:pa?tp/pa:0,recall:ga?tp/ga:0,iou:(ga+pa-tp)?tp/(ga+pa-tp):0,dice:(ga+pa)?2*tp/(ga+pa):0,gtTP,gtCoverage:Array.from(gtTP,(x,i)=>x/a.gtArea[i]),retained_groups:retained,retained_observations:observationCount};
}
self.onmessage=event=>{const m=event.data;if(m.type==='init'){meta=m.meta;a={};for(const [name,d]of Object.entries(meta.arrays))a[name]=new constructors[d.dtype](m.buffer,d.offset,d.length);self.postMessage({type:'ready'});return}
 if(m.type==='calculate'){const start=performance.now(),result=calculate(m.config);self.postMessage({type:'result',sequence:m.sequence,elapsedMs:performance.now()-start,result},[result.groups.buffer,result.observations.buffer,result.gtTP.buffer]);}};
