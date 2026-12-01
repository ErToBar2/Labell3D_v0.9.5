"""Keep producer region IDs distinct from connected-component labels."""
import gzip,json
from pathlib import Path


def producer_ids(regions):
    result={}
    for row in regions:
        parent=int(row['region_id']);producer=int(row.get('producer_region_id',parent))
        if parent in result or producer in result.values():raise ValueError('Prediction lineage must be one-to-one')
        result[parent]=producer
    return result


def read_producer_ids(path):
    path=Path(path);opener=gzip.open if path.suffix=='.gz' else open;result={}
    with opener(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row.get('record_type')!='prediction':continue
            cid=row.get('image_id',row.get('source_camera_id'))
            result[cid]=producer_ids(row.get('confidence_regions',row.get('regions',[])))
    return result
