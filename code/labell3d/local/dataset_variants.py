"""Paper dataset stages, independent of projection recomputation."""
from __future__ import annotations
VARIANTS = {
 'A': ('A-original', 'Original labels only'),
 'B': ('B-all-projected', 'Original labels + all geometrically visible projections'),
 'C': ('C-quality-filtered', 'Original labels + quality-filtered projections'),
 'D': ('D-reviewed', 'Quality-filtered labels on manually accepted images'),
}
def selected_variants(options):
 value=options.get('datasetVariant')
 if value is None:return [None]
 if value=='ABC':return ['A','B','C']
 if value not in VARIANTS:raise ValueError('Choose A, B, C, D, or the A+B+C set.')
 return [value]
def reviewed_cameras(reviews,processing_id):
 prefix=processing_id+'/'
 accepted={key[len(prefix):-len('/image')] for key,value in reviews.items() if key.startswith(prefix) and key.endswith('/image') and value=='accepted'}
 return sorted(camera for camera in accepted if not any(key.startswith(prefix+camera+'/') and '/group/' not in key and value=='needs-correction' for key,value in reviews.items()))
def require_reviewed_export(options,processing_id):
 if 'D' not in selected_variants(options):return
 snapshot=options.get('reviewSnapshot',{})
 if snapshot.get('processingJob')!=processing_id:raise ValueError('D requires a review snapshot tied to this processing run.')
 if not reviewed_cameras(snapshot.get('reviews',{}),processing_id):raise ValueError('D is unavailable: accept at least one whole image after manual review and resolve its correction flags.')
