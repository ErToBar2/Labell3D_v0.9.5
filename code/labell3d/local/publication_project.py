"""A single saved-state document with linked assets; no processing-job access."""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path, PurePosixPath
import json
from publication_codec import SCHEMA, unpack, expand_payload, save


class PublicationProject:
    publication = True

    def __init__(self, file):
        self.file = Path(file).expanduser().resolve()
        self.root = self.file.parent
        self.relocations = self.root/'asset-relocations.json'
        self.document = json.loads(self.file.read_text(encoding='utf-8-sig'))
        if self.document.get('schema') != SCHEMA:
            raise ValueError('Choose a Labell3d publication project JSON.')
        layout = self.document.get('assetLayout', 'flat.v1')
        if layout not in ('flat.v1', 'numbered-bridge.v1'):
            raise ValueError('Unsupported publication asset layout.')
        if layout == 'numbered-bridge.v1' and self.root.name != '5_projection':
            raise ValueError('A numbered bridge snapshot must be inside 5_projection.')
        self.asset_root = self.root.parent if layout == 'numbered-bridge.v1' else self.root
        self.run = self.document['run']['id']
        self._geometry = None
        self._frames = OrderedDict()
        self._payloads = OrderedDict()
        self._dirty = False
        self.data = {'schema':SCHEMA, 'id':self.document['id'], 'name':self.document['name'],
            'document':str(self.file), 'publication':True, 'reviews':deepcopy(self.document.get('reviews',{})),
            'assets':{'image_root':str(self.asset_root/('1_images' if layout == 'numbered-bridge.v1' else 'images')), 'mesh_obj':next((str(p) for p in self.companions() if p.suffix.lower()=='.obj'), None)},
            'remapping':[], 'datasets':[], 'runs':[]}
        self._saved_reviews = deepcopy(self.data['reviews'])
        self.refresh()

    def linked(self, relative):
        name = PurePosixPath(str(relative).replace('\\','/'))
        if name.is_absolute() or '..' in name.parts or any(':' in part for part in name.parts):
            raise ValueError('Publication assets must use paths relative to the JSON.')
        path = self.asset_root/Path(*name.parts)
        if not path.resolve().is_relative_to(self.asset_root.resolve()):
            raise ValueError('Publication assets must stay inside the bridge asset root.')
        return path

    def companions(self):
        return [self.linked(name) for name in self.document['assets'].get('model',[])]

    def refresh(self):
        bindings, missing = {}, []
        for camera,name in self.document['assets']['images'].items():
            path = self.linked(name)
            if path.is_file(): bindings[camera] = str(path)
            else: missing.append(camera)
        self.report = {'bindings':bindings, 'missing':missing, 'ambiguous':[], 'excluded':[],
                       'total':len(self.document['assets']['images'])}
        return self.report

    def workspace(self):
        result = deepcopy(self.document['workspace'])
        result.setdefault('settings',{}).update(autoProject=False,reviewUIVersion=5)
        result['localView'] = {'run':self.run,'stage':'projection','mode':'review'}
        return result

    def save_workspace(self, value):
        if value.get('schema') != 'labell3d.project.v1':
            raise ValueError('Unsupported annotation state.')
        # Geometry and calibration belong to the immutable exported state. Save
        # display preferences and native review notes without replacing them.
        for key in ('settings','imageReviews','alignmentChecks','view','localView'):
            if key in value:self.document['workspace'][key]=deepcopy(value[key])
        self.document['workspace'].setdefault('settings',{}).update(autoProject=False,reviewUIVersion=5)
        self._dirty = True

    def save(self):
        if self._dirty or self.data['reviews'] != self._saved_reviews:
            self.document['reviews'] = deepcopy(self.data['reviews'])
            save(self.file,self.document)
            self._saved_reviews = deepcopy(self.data['reviews'])
            self._dirty = False

    def write_launcher(self):
        from launchers import write_project_launchers
        write_project_launchers(self.root)

    @property
    def geometry(self):
        if self._geometry is None:
            self._geometry = unpack(self.document['geometry'])
            self.groups = {row['id']:row for row in self._geometry['groups']}
            self.sources = {row['id']:row for row in self._geometry['sources']}
            self.owner = {rid:row['id'] for row in self.groups.values() for rid in row['members']}
        return self._geometry

    def payload(self, camera):
        if camera not in self.document['assets']['images']:
            raise ValueError('Unknown calibrated camera.')
        if camera not in self._payloads:
            block = self.document['frames'].get(camera)
            value = expand_payload(unpack(block)) if block else {'camera_id':camera,'candidates':[],'group_quality':[]}
            value.update(job=self.run,classId=self.document['run']['result']['sourceClass'],
                         sourceBoundaryReviews=self.document.get('sourceBoundaryReviews',{}))
            self._payloads[camera] = value
            while len(self._payloads)>8: self._payloads.popitem(last=False)
        self._payloads.move_to_end(camera)
        return self._payloads[camera]

    def frame(self, camera):
        """Decode saved masks into display outlines; no camera projection or quality evaluation."""
        if camera in self._frames:
            self._frames.move_to_end(camera)
            return self._frames[camera]
        from mapping_display import from_mask, serialize_mappings
        from shapely.geometry import Polygon
        self.geometry
        payload = self.payload(camera)
        layers = {'combined':[], 'individuals':[], 'originals':[], 'legacyCombined':False}
        for source in self.sources.values():
            if source['cameraId'] != camera: continue
            rid = source['id']; gid = self.owner[rid]
            ignored = (self.document['quality']['sourceExclusions'].get(rid,{}).get('status') == 'ignored'
                       or any(row['id']==gid and row['status']=='ignored' for row in payload.get('group_quality',[])))
            layers['originals'].append({'id':rid,'groupId':gid,'classId':self.groups[gid]['classId'],
                'kind':'original','qualityStatus':'ignored' if ignored else 'original','sourceIds':[rid],
                'region':Polygon(source['source']['pixel_vertices'])})
        for row in payload.get('group_quality',[]):
            if not row.get('mask_rle'):continue
            layers['combined'].append({'id':row['id'],'groupId':row['id'],
                'classId':self.groups[row['id']]['classId'],'kind':'group','sourceIds':row['members'],
                'qualityStatus':row['status'],'region':from_mask(row['mask_rle'],normalize=False)})
        for row in payload.get('individual_candidates',payload.get('candidates',[])):
            rid = row['region_id']; gid = self.owner.get(rid,rid)
            if gid not in self.groups:continue
            for component in row.get('components',[]):
                mask = component.get('physical_mask_rle') or component.get('mask_rle')
                status = component.get('decision',{}).get('status','unresolved')
                if not mask or status == 'source_observation_not_duplicate_target':continue
                layers['individuals'].append({'id':rid,'groupId':gid,'classId':self.groups[gid]['classId'],
                    'kind':'projection','sourceIds':[rid],'qualityStatus':'accepted' if status=='accepted' else 'ignored',
                    'region':from_mask(mask,normalize=False)})
        present = {row['groupId'] for row in layers['combined']}
        layers['combined'].extend({**row,'qualityStatus':'accepted' if row['qualityStatus']=='original' else 'ignored'}
                                  for row in layers['originals'] if row['groupId'] not in present)
        result = {'schema':'labell3d.review-frame.v2','cameraId':camera,'publication':True,
            'mappings':serialize_mappings(layers),
            'groupQuality':[{k:v for k,v in row.items() if k!='mask_rle'} for row in payload.get('group_quality',[])],
            'note':'Saved label geometry and recorded quality decisions. Rendering does not reproject labels.'}
        self._frames[camera] = result
        while len(self._frames)>16:self._frames.popitem(last=False)
        return result

    def describe(self, state):
        self.refresh()
        return {'project':{'folder':str(self.root),**self.data}, 'workspace':self.workspace(),
            'resumeReviewRun':self.run, 'report':self.report, 'camera':None,
            'model':[{**state.asset(path),'logicalPath':str(path)} for path in self.companions()],
            'images':{cid:state.asset(path) for cid,path in self.report['bindings'].items()},
            'runs':[self.document['run']], 'publication':self.document['counts']}

    def get(self, path, arg, state):
        if path=='/api/status':return {'status':'idle','stage':'Saved publication project','percent':100}
        if path=='/api/released-review':return {'release':None,'export':{'status':'idle'}}
        if path=='/api/groups':return {'groups':self.geometry['groups'],'workspaceSourceIds':self.geometry['workspaceSourceIds']}
        if path=='/api/group-views':return {'id':arg('group'),'views':self.geometry['views'][arg('group')]}
        if path=='/api/surfaces':return {'items':self.geometry['sources']}
        if path=='/api/source':
            self.geometry;source=self.sources[arg('id')]
            return {'source':source['source'],'image':state.asset(self.linked(self.document['assets']['images'][source['cameraId']]))}
        if path=='/api/surface':
            for group in self.geometry['groups']:
                for source in group['individualMappings']:
                    if source['id']==arg('id'):return {'vertices':source['vertices']}
            raise ValueError('Unknown saved source surface.')
        if path=='/api/camera':return self.payload(arg('camera'))
        if path=='/api/review-frame':return self.frame(arg('camera'))
        if path=='/api/quality-policy':return self.document['quality']
        if path=='/api/revision-status':return {'status':'idle'}
        if path=='/api/metrics':return {'publication':True,'exhaustive':False,
            'summary':{'counts':self.document['counts'],'provenance':self.document['provenance']},
            'source':None,'files':[{'label':'Publication project JSON',**state.asset(self.file)}]}
        if path=='/api/publication-download':return state.asset(self.file)
        raise ValueError('This action requires a working processing project.')

    def post(self, path, data, state):
        if path=='/api/save':self.save_workspace(data['workspace']);self.save();return {'saved':True}
        reviews=self.data['reviews']
        choices=('unreviewed','accepted','needs-correction','rejected')
        if path=='/api/reviews':
            if not isinstance(data['reviews'],dict) or any(v not in choices for v in data['reviews'].values()):raise ValueError('Invalid reviews.')
            self.data['reviews']=data['reviews'];self.save();return {'saved':True}
        if path in ('/api/review','/api/group-review','/api/label-review'):
            decision=data['decision']
            if decision not in choices:raise ValueError('Invalid review decision.')
            if path=='/api/group-review':
                self.geometry
                if data['group'] not in self.groups:raise ValueError('Unknown group.')
                key=self.run+'/groups/'+data['group']
            elif path=='/api/label-review':
                views=self.geometry['views'].get(data['group'],[])
                if data['camera'] not in {v['cameraId'] for v in views}:raise ValueError('This group is not visible in the selected image.')
                key=self.run+'/'+data['camera']+'/labels/'+data['group']
            else:key=data['key']
            if not key.startswith(self.run+'/'):raise ValueError('Review belongs to a different project.')
            from review_decisions import effective
            current=effective(reviews,self.run,data['group'],data['camera']) if path=='/api/label-review' else reviews.get(key)
            if decision in ('accepted','rejected') and current==decision:decision='unreviewed'
            reviews[key]=decision;self.save()
            return {'saved':True,'reviews':reviews,'decision':decision,
                    'effective':effective(reviews,self.run,data.get('group',''),data.get('camera'))}
        if path=='/api/quality-preview':return self.payload(data['camera'])
        if path=='/api/frame-preview':return self.frame(data['camera'])
        raise ValueError('Publication projects contain saved labels. Reprocessing and training exports require the working pipeline project.')
