"""Shared numerical model for the browser sliders and exploratory search."""
from pathlib import Path
import numpy as np
from project import read_json as read


class FilterModel:
    def __init__(self,root):
        folder=Path(root)/'analysis/exploration_v3';self.meta=read(folder/'filter-cache.json');self.arrays={}
        for name,d in self.meta['arrays'].items():
            self.arrays[name]=np.memmap(folder/Path(self.meta.get('binary','filter-cache.bin')).name,mode='r',dtype=d['dtype'],offset=d['offset'],shape=tuple(d['shape']))
        self.G=self.meta['groups'];self.ga=self.meta['baseline']['gt_area_m2'];self.gt_area=np.asarray(self.arrays['gtArea'])

    def state(self,pixels=None,confidence=0):
        if pixels is None:
            pixels = self.meta['baseline_settings']['minPixels']
        return self.meta['pixels'].index(pixels)*len(self.meta['confidence'])+self.meta['confidence'].index(confidence)

    def groups(self,state,config):
        a=self.arrays
        keep = ((a['groupArea'][state]+1e-12>=config.get('minArea',0)) & (a['groupViews'][state]>=config.get('minViews',1))
          & (a['groupConfidence'][state]+1e-7>=config.get('minBestConfidence',0))
          & (a['groupAngle'][state]+1e-5>=config.get('minAngle',0)) & (a['groupMapped'][state]+1e-7>=config.get('minMapped',0)))
        keep[config.get('excludedGroups', [])] = False
        return keep

    def observations(self,state,groups):
        p,q=divmod(state,len(self.meta['confidence']));a=self.arrays
        return (a['obsNonempty'].astype(bool)&(a['obsPixels']>=self.meta['pixels'][p])&(a['obsConfidence']+1e-7>=self.meta['confidence'][q])&groups[a['obsGroup']])

    def atoms(self,state,groups):
        a=self.arrays;lo,hi=map(int,a['atomOffsets'][state:state+2]);start,end=map(int,a['ownerOffsets'][[lo,hi]])
        owners=a['ownerGroups'][start:end];offsets=a['ownerOffsets'][lo:hi]-start
        return np.logical_or.reduceat(groups[owners],offsets.astype(int))

    def evaluate(self,state=0,config=None,details=True):
        config=config or {};groups=self.groups(state,config);covered=self.atoms(state,groups);a=self.arrays
        lo,hi=map(int,a['atomOffsets'][state:state+2]);tp=float(a['atomTP'][lo:hi][covered].sum());pa=float(a['atomArea'][lo:hi][covered].sum())
        ga=self.ga;fp=pa-tp;fn=ga-tp
        result=dict(state=int(state),tp_area_m2=tp,fp_area_m2=fp,fn_area_m2=fn,prediction_area_m2=pa,gt_area_m2=ga,
            precision=tp/pa if pa else 0.,recall=tp/ga if ga else 0.,iou=tp/(ga+pa-tp) if ga+pa>tp else 0.,dice=2*tp/(ga+pa) if ga+pa else 0.,
            retained_groups=int(groups.sum()))
        gl,gh=map(int,a['gtOffsets'][state:state+2]);atom=a['gtAtoms'][gl:gh].astype(np.int64)-lo
        gt_tp=np.bincount(a['gtIds'][gl:gh],weights=a['gtWeights'][gl:gh]*covered[atom],minlength=len(self.gt_area))
        result.update(gt_tp=gt_tp.tolist(),gt_coverage=(gt_tp/self.gt_area).tolist())
        if details:result.update(group_mask=groups,observation_mask=self.observations(state,groups))
        return result

    def matrix(self,state,configs):
        """Batch a threshold grid using singleton atoms and overlap corrections."""
        a=self.arrays;n=len(configs);lo,hi=map(int,a['atomOffsets'][state:state+2]);G=self.G
        minimum=lambda name,default:np.array([c.get(name,default) for c in configs])[:,None]
        alive=((a['groupArea'][state][None,:]+1e-12>=minimum('minArea',0))&(a['groupViews'][state][None,:]>=minimum('minViews',1))
            &(a['groupConfidence'][state][None,:]+1e-7>=minimum('minBestConfidence',0))
            &(a['groupAngle'][state][None,:]+1e-5>=minimum('minAngle',0))&(a['groupMapped'][state][None,:]+1e-7>=minimum('minMapped',0)))
        area=np.asarray(a['atomArea'][lo:hi]);tpweights=np.asarray(a['atomTP'][lo:hi])
        # Every state's first G atoms have the singleton owner with that ID.
        pa=alive@area[:G];tp=alive@tpweights[:G]
        extra=[]
        for atom in range(lo+G,hi):
            start,end=map(int,a['ownerOffsets'][atom:atom+2]);active=np.any(alive[:,a['ownerGroups'][start:end]],axis=1);extra.append(active)
            pa+=active*a['atomArea'][atom];tp+=active*a['atomTP'][atom]
        gt_tp=np.zeros((n,len(self.gt_area)),np.float64);gl,gh=map(int,a['gtOffsets'][state:state+2])
        for k in range(gl,gh):
            atom=int(a['gtAtoms'][k])-lo;active=alive[:,atom] if atom<G else extra[atom-G]
            gt_tp[:,int(a['gtIds'][k])]+=active*float(a['gtWeights'][k])
        return pa,tp,gt_tp,alive.sum(1)
