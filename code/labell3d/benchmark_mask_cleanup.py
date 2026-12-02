"""The paper’s bounded prediction cleanup for native benchmark masks."""

import cv2
import numpy as np


PIXEL_PROBABILITY_THRESHOLD = 0.5
MIN_REGION_PIXELS = 50
MAX_HOLE_PIXELS = 50
MAX_REGION_GROWTH_FRACTION = 0.05
FOREGROUND_CONNECTIVITY = 8
BACKGROUND_CONNECTIVITY = 4
MIN_REGION_MEAN_CONFIDENCE = None
INTEGER_AREA_EPSILON = 1e-9
PARAMETERS = (
    'PIXEL_PROBABILITY_THRESHOLD',
    'MIN_REGION_PIXELS',
    'MAX_HOLE_PIXELS',
    'MAX_REGION_GROWTH_FRACTION',
    'FOREGROUND_CONNECTIVITY',
    'BACKGROUND_CONNECTIVITY',
    'MIN_REGION_MEAN_CONFIDENCE',
    'INTEGER_AREA_EPSILON',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clean_mask(probability, c, coverage=None):
    require(probability.ndim == 2 and probability.size and np.isfinite(probability).all(), 'Expected a finite nonempty probability image')
    require(probability.min() >= 0 and probability.max() <= 1, 'Probabilities outside [0,1]')
    if coverage is None:
        coverage = np.ones(probability.shape, bool)
    require(coverage.dtype == bool and coverage.shape == probability.shape, 'Invalid coverage mask')
    raw = (probability >= c['PIXEL_PROBABILITY_THRESHOLD']) & coverage
    n, labels, statistics, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=c['FOREGROUND_CONNECTIVITY'])
    kept = statistics[:,cv2.CC_STAT_AREA] >= c['MIN_REGION_PIXELS']; kept[0] = False
    clean = kept[labels]
    small_pixels = int(raw.sum() - statistics[kept,cv2.CC_STAT_AREA].sum())
    regions = []; rejected_pixels = rejected_regions = 0
    for label in np.flatnonzero(kept):
        x,y,w,h,area = map(int,statistics[label]); sl = np.s_[y:y+h,x:x+w]
        local = labels[sl] == label
        proposed = fill = 0
        if c['MAX_HOLE_PIXELS']:
            # A one-cell frame identifies the exterior; this is topology, not dilation.
            padded = np.pad(local.astype(np.uint8),1)
            hn,holes,hs,_ = cv2.connectedComponentsWithStats(1-padded,connectivity=c['BACKGROUND_CONNECTIVITY'])
            outside = holes[0,0]; eligible = []
            for hid in range(1,hn):
                count = int(hs[hid,cv2.CC_STAT_AREA])
                if hid == outside or count > c['MAX_HOLE_PIXELS']:
                    continue
                hm = holes[1:-1,1:-1] == hid
                if np.any(raw[sl][hm]) or not coverage[sl][hm].all():
                    continue
                eligible.append((hid,count))
            proposed = sum(count for _,count in eligible)
            fill = proposed if proposed <= int(np.floor(c['MAX_REGION_GROWTH_FRACTION']*area+c['INTEGER_AREA_EPSILON'])) else 0
            if fill:
                take = np.isin(holes[1:-1,1:-1],[hid for hid,_ in eligible])
                local |= take; clean[sl] |= take; labels[sl][take] = label
        confidence = float(probability[sl][local].mean(dtype=np.float64))
        if c['MIN_REGION_MEAN_CONFIDENCE'] is not None and confidence < c['MIN_REGION_MEAN_CONFIDENCE']:
            clean[sl][local] = False
            rejected_pixels += area; rejected_regions += 1
            continue
        require(fill <= c['MAX_REGION_GROWTH_FRACTION']*area+c['INTEGER_AREA_EPSILON'], 'Hole-fill growth exceeded its bound')
        regions.append(dict(region_id=int(label),area_pixels=area+fill,raw_area_pixels=area,
            filled_hole_pixels=fill,growth_blocked_pixels=proposed if proposed and not fill else 0,
            mean_confidence=confidence,bbox_xyxy=[x,y,x+w,y+h]))
    labels[~clean] = 0
    require(np.all(coverage[clean]), 'Cleanup entered uncovered pixels')
    stats = dict(raw_regions=n-1,kept_regions=len(regions),raw_foreground_pixels=int(raw.sum()),
        clean_foreground_pixels=int(clean.sum()),removed_small_pixels=small_pixels,
        removed_confidence_pixels=rejected_pixels,rejected_confidence_regions=rejected_regions,
        filled_hole_pixels=sum(r['filled_hole_pixels'] for r in regions),
        growth_blocked_pixels=sum(r['growth_blocked_pixels'] for r in regions),
        max_region_growth=max((r['filled_hole_pixels']/r['raw_area_pixels'] for r in regions),default=0))
    require(stats['clean_foreground_pixels'] == stats['raw_foreground_pixels']-small_pixels-rejected_pixels+stats['filled_hole_pixels'], 'Cleanup accounting differs')
    return raw,clean,labels,regions,stats
