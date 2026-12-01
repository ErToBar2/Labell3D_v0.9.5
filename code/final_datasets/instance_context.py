"""Recover exact group ownership from frozen export decisions, without reprojecting."""
from collections import defaultdict
import numpy as np
from .contract import fragment
from .clean_labels import rasterize
from .instance_semantics import Instance, SemanticConflict


def relations(grouping, aliases):
    result = []
    for edge in grouping.get('relations', []):
        a, b = aliases[edge['first_region_id']], aliases[edge['second_region_id']]
        if a != b:
            result.append(dict(first=a, second=b,
                **{key: float(edge.get(key, 0) or 0) for key in
                   ('core_overlap_area_m2', 'overlap_area_m2', 'contact_length_m')},
                status=edge['status'], reason_codes=edge.get('reason_codes', [])))
    return result


def group_rows(baseline, rows):
    """Legacy decisions record each group's serialized row count before dedup."""
    result = defaultdict(list)
    offset = 0
    for decision in baseline['decisions']:
        count = sum(item['polygons'] for item in decision['vectorization'])
        result[decision['group']].extend(rows[offset:offset+count])
        offset += count
    if offset != len(rows):
        raise SemanticConflict('B row provenance ambiguous after deduplication')
    return result


def instances(observations, plan, role, tile, b_rows, c_rows, authored):
    shape = tile['height'], tile['width']
    known = defaultdict(lambda: np.zeros(shape, bool))
    for item in observations:
        if plan['groups'][item.group]['role'] != role:
            continue
        part = fragment(item, tile['x'], tile['y'], shape)
        if part is not None and part.any():
            known[item.group] |= part
    positives = {line for line in c_rows if line.startswith('0 ')}
    mapped = {gid for gid, lines in b_rows.items() if positives.intersection(lines)}
    if mapped != set(tile['groups']) or positives - {line for rows in b_rows.values() for line in rows}:
        raise SemanticConflict('C row ownership differs from committed group decisions')
    return [Instance(gid, known[gid], rasterize(b_rows.get(gid, []), shape),
                     rasterize([line for line in b_rows.get(gid, []) if line in positives], shape),
                     gid in authored) for gid in sorted(set(known) | set(b_rows))]
