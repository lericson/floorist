import logging

import numpy as np

from .. import stats
from .basic import split_segments, subdivide_segments
from .dedupe import dedupe
from .intersect import split_intersections

log = logging.getLogger(__name__)


@stats.measure_func
def polylines_to_cleaned_segments(polylines, *, trunc_dist=None, max_seg_len=None):

    raise ValueError('this ride is closed for maintenance')

    segs = split_segments(polylines)
    if segs.shape[0] == 0:
        return segs

    log.debug('input: %s, %s', segs.ptp(axis=(0, 1)), segs.mean(axis=(0, 1)))

    if trunc_dist:
        segs = np.round(segs/trunc_dist)*trunc_dist
        log.debug('truncate: %s, %s', segs.ptp(axis=(0, 1)), segs.mean(axis=(0, 1)))

    segs = dedupe(segs)
    log.debug('dedupe: %s, %s', segs.ptp(axis=(0, 1)), segs.mean(axis=(0, 1)))

    segs = split_intersections(segs)
    log.debug('split_intersection: %s, %s', segs.ptp(axis=(0, 1)), segs.mean(axis=(0, 1)))

    if max_seg_len:
        segs = subdivide_segments(segs, max_length=max_seg_len)
        segs = split_segments(segs)
        log.debug('subdivide: %s, %s', segs.ptp(axis=(0, 1)), segs.mean(axis=(0, 1)))

    return segs
