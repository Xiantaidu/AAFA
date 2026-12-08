"""Candidate local solvers; inference evidence only, no label-based decisions."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np
from scipy.ndimage import uniform_filter1d
from .alignment_research import pin_intervals, query
from .block_alignment import _local_dtw


@dataclass(frozen=True)
class Candidate:
    name: str
    interior_pins: bool = False
    linear_blend: float = .2
    linear_prior_weight: float = 1.
    baseline_prior_weight: float = 0.
    baseline_prior_scale: float = .12
    pin_content: float = .90
    pin_position: float = .85


CANDIDATES = [
    Candidate('v1'),
    Candidate('interior_pins', interior_pins=True),
    Candidate('no_linear_blend', linear_blend=0.),
    Candidate('light_linear_blend', linear_blend=.05),
    Candidate('pins_no_blend', interior_pins=True, linear_blend=0.),
    Candidate('pins_light_blend', interior_pins=True, linear_blend=.05),
    Candidate('acoustic_path', linear_blend=0., linear_prior_weight=0.),
    Candidate('pins_acoustic_path', interior_pins=True, linear_blend=0., linear_prior_weight=0.),
    Candidate('trusted_baseline', linear_blend=0., linear_prior_weight=.5, baseline_prior_weight=.5),
    Candidate('pins_trusted_baseline', interior_pins=True, linear_blend=0., linear_prior_weight=.5, baseline_prior_weight=.5),
    Candidate('trusted_baseline_light', linear_blend=.05, baseline_prior_weight=.25),
    Candidate('pins_trusted_baseline_light', interior_pins=True, linear_blend=.05, baseline_prior_weight=.25),
]


def candidate_intervals(info, settings, candidate):
    """Split broad uncertain spans at high-scoring direct interior measurements."""
    intervals = pin_intervals(info, settings)
    if not candidate.interior_pins:
        return intervals
    t = np.asarray(info['times'], float)
    b = np.asarray(info['predicted'], float)
    content = np.asarray(info['content_score'], float)
    position = np.asarray(info['position_score'], float)
    good = (np.asarray(info['direct'], bool) & np.isfinite(b) & np.isfinite(content)
            & (content >= candidate.pin_content) & (position >= candidate.pin_position))
    output = []
    for interval in intervals:
        left, right = interval['endpoint_indices']
        # A singleton is useful only if both subpaths can still satisfy the
        # duration and stretch bounds; no interpolation may manufacture a pin.
        choices = [i for i in range(left+1, right) if good[i]]
        pins = [left]
        for i in choices:
            previous = pins[-1]
            da, db = t[i]-t[previous], b[i]-b[previous]
            if min(da, db) < settings.minimum_span_seconds:
                continue
            if not 1/settings.maximum_stretch <= db/da <= settings.maximum_stretch:
                continue
            taila, tailb = t[right]-t[i], b[right]-b[i]
            if min(taila, tailb) < settings.minimum_span_seconds:
                continue
            if not 1/settings.maximum_stretch <= tailb/taila <= settings.maximum_stretch:
                continue
            pins.append(i)
        pins.append(right)
        for i, j in zip(pins, pins[1:]):
            output.append(dict(spans=[float(t[i]),float(t[j]),float(b[i]),float(b[j])],
                endpoint_indices=[int(i),int(j)],
                endpoint_content=[float(content[i]),float(content[j])],
                endpoint_position=[float(position[i]),float(position[j])]))
    return output


def candidate_path(z, at, bt, spans, prior, base, info, candidate, maximum_stretch=4.):
    """Compare the same acoustic evidence under explicit path regularizers."""
    a0,a1,b0,b1 = spans
    z = np.asarray(z,np.float32)
    at,bt = np.asarray(at,float),np.asarray(bt,float)
    linear_at = b0+(at-a0)*(b1-b0)/(a1-a0)
    guided = z.copy()
    if prior is not None:
        guided += prior
    scale = max(.4,.15*(b1-b0))
    guided -= candidate.linear_prior_weight*((bt[None,:]-linear_at[:,None])/scale)**2
    if candidate.baseline_prior_weight:
        old = query(base,at)
        ids = np.clip(np.searchsorted(info['times'],at),0,len(info['times'])-1)
        # Confidence affects only a soft preference around an existing mapping.
        # It cannot authorize a new endpoint or a missing correspondence.
        content = np.nan_to_num(np.asarray(info['content_score'],float)[ids])
        position = np.asarray(info['position_score'],float)[ids]
        reliability = content*position*np.isfinite(old)
        old = np.where(np.isfinite(old),old,linear_at)
        penalty = np.minimum(((bt[None,:]-old[:,None])/candidate.baseline_prior_scale)**2,16.)
        guided -= candidate.baseline_prior_weight*reliability[:,None]*penalty
    path = _local_dtw(guided)
    buckets = [[] for _ in at]
    for i,j in path:
        buckets[i].append(j)
    raw = np.array([np.median(bt[js]) for js in buckets])
    raw = uniform_filter1d(raw,size=min(5,len(raw)),mode='nearest')
    ta = np.r_[a0,np.arange(a0+.06,a1-.025,.06),a1]
    linear = b0+(ta-a0)*(b1-b0)/(a1-a0)
    desired = (1-candidate.linear_blend)*np.interp(ta,at,raw)+candidate.linear_blend*linear
    sb = [b0]
    for i in range(1,len(ta)-1):
        dt,remaining = ta[i]-ta[i-1],a1-ta[i]
        lo = max(sb[-1]+dt/maximum_stretch,b1-maximum_stretch*remaining)
        hi = min(sb[-1]+dt*maximum_stretch,b1-remaining/maximum_stretch)
        if lo>hi+1e-7:
            raise ValueError('Infeasible local stretch')
        sb.append(float(np.clip(desired[i],lo,hi)))
    sb.append(b1)
    slope = np.diff(sb)/np.diff(ta)
    if not (np.all(slope>=1/maximum_stretch-1e-7) and np.all(slope<=maximum_stretch+1e-7)):
        raise AssertionError('Candidate violates stretch constraint')
    return ta.tolist(),sb
