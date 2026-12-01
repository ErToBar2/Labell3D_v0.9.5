"""Lossless, independently readable geometry blocks inside one JSON document."""
import base64
import hashlib
import json
import os
from pathlib import Path
import zlib

SCHEMA = 'labell3d.publication-project.v1'
FILENAME = 'project-status.labell3d.json'


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def pack(value):
    raw = encoded(value)
    return {'encoding': 'zlib+base64', 'bytes': len(raw),
            'sha256': hashlib.sha256(raw).hexdigest(),
            'data': base64.b64encode(zlib.compress(raw, 6)).decode('ascii')}


def unpack(block):
    if block.get('encoding') != 'zlib+base64':
        raise ValueError('Unsupported publication geometry encoding.')
    raw = zlib.decompress(base64.b64decode(block['data'], validate=True))
    if len(raw) != block['bytes'] or hashlib.sha256(raw).hexdigest() != block['sha256']:
        raise ValueError('Saved publication geometry checksum failed.')
    return json.loads(raw)


def save(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.writing')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(document, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def compact_payload(payload):
    """Keep exact label geometry and decisions; share identical masks per camera."""
    masks, lookup = [], {}
    def mask_ref(value):
        if value is None:
            return None
        key = hashlib.sha256(encoded(value)).digest()
        if key not in lookup:
            lookup[key] = len(masks)
            masks.append(value)
        return {'$mask': lookup[key]}
    result = {key: payload[key] for key in ('camera_id', 'camera_status',
        'groupQualityPolicy', 'labelMaskPolicy', 'unresolved_meaningful_components') if key in payload}
    for name in ('candidates', 'individual_candidates'):
        rows = []
        for source in payload.get(name, []):
            row = {key: source[key] for key in ('region_id', 'member_region_ids',
                'capture_status', 'logical_visible_pixels') if key in source}
            row['components'] = []
            for component in source.get('components', []):
                item = {key: component[key] for key in ('component_id', 'decision',
                    'logical_fragment_group_pixels') if key in component}
                for key in ('mask_rle', 'physical_mask_rle'):
                    if component.get(key) is not None:
                        item[key] = mask_ref(component[key])
                row['components'].append(item)
            rows.append(row)
        result[name] = rows
    result['group_quality'] = []
    for row in payload.get('group_quality', []):
        result['group_quality'].append({**{k:v for k,v in row.items() if k != 'mask_rle'},
                                        'mask_rle': mask_ref(row.get('mask_rle'))})
    return {'masks': masks, 'payload': result}


def expand_payload(value):
    masks = value['masks']
    def expand(item):
        if isinstance(item, dict):
            if set(item) == {'$mask'}:
                return masks[item['$mask']]
            return {key:expand(child) for key,child in item.items()}
        if isinstance(item, list):
            return [expand(child) for child in item]
        return item
    return expand(value['payload'])
