"""Estimate an ordered path between reliable neighbouring acoustic matches.

Only inference mappings are produced. These estimates are never training labels
or direct acoustic evidence, and the original accepted regions are unchanged.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math
import numpy as np
import torch

from .block_alignment import refine_anchors
from .gap_recovery import crop
from .phone_types import boundary_pair_prior

VERSION = 'anchored-context-bridge-v1'


@dataclass(frozen=True)
class BridgeSettings:
    minimum_gap_seconds: float = .12
    maximum_gap_seconds: float = 6.
    context_seconds: float = .75
    anchor_window_seconds: float = .20
    minimum_anchor_seconds: float = .08
    minimum_anchor_score: float = .60
    minimum_activity_fraction: float = .15
    maximum_stretch: float = 4.
    timing_prior_weight: float = 1.5
    timing_prior_scale_seconds: float = .35

    def validate(self):
        if any(not math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Bridge settings must be finite')
        if not (0 < self.minimum_gap_seconds < self.maximum_gap_seconds <= 16
                and 0 < self.minimum_anchor_seconds <= self.anchor_window_seconds <= self.context_seconds
                and 0 < self.minimum_anchor_score < 1
                and 0 <= self.minimum_activity_fraction <= 1
                and self.maximum_stretch >= 1
                and self.timing_prior_weight >= 0
                and self.timing_prior_scale_seconds > 0):
            raise ValueError('Invalid bridge settings')


def anchored_path(evidence, teacher_times, student_times, spans, settings=BridgeSettings(), prior=None):
    """Use weak acoustic detail inside fixed endpoints, allowing local tempo drift."""
    settings.validate()
    z = np.asarray(evidence, dtype=np.float32)
    at, bt = np.asarray(teacher_times, float), np.asarray(student_times, float)
    a0, a1, b0, b1 = map(float, spans)
    if (z.shape != (len(at), len(bt)) or min(z.shape, default=0) < 2
            or not np.isfinite(z).all() or not np.isfinite(at).all() or not np.isfinite(bt).all()
            or not np.isfinite(spans).all() or a1 <= a0 or b1 <= b0
            or np.any(np.diff(at) <= 0) or np.any(np.diff(bt) <= 0)
            or at[0] < a0 or at[-1] > a1 or bt[0] < b0 or bt[-1] > b1):
        raise ValueError('Invalid anchored scores or time axes')
    expected = b0 + (at - a0) * (b1 - b0) / (a1 - a0)
    scale = max(settings.timing_prior_scale_seconds, .15 * (b1 - b0))
    guided = z.copy()
    if prior is not None:
        prior = np.asarray(prior, np.float32)
        if prior.shape != z.shape or not np.isfinite(prior).all() or np.any(prior < 0):
            raise ValueError('Invalid boundary prior')
        guided += prior
    guided -= settings.timing_prior_weight * ((bt[None, :] - expected[:, None]) / scale) ** 2
    ta, sb, _, _ = refine_anchors(guided, at, bt, spans, settings.maximum_stretch)
    ta, sb = np.asarray(ta), np.asarray(sb)
    stretch = np.diff(sb) / np.diff(ta)
    if (np.any(np.diff(ta) <= 0) or np.any(np.diff(sb) <= 0)
            or np.any(stretch < 1 / settings.maximum_stretch - 1e-7)
            or np.any(stretch > settings.maximum_stretch + 1e-7)
            or not np.allclose([ta[0], ta[-1], sb[0], sb[-1]], spans, atol=1e-10)):
        raise AssertionError('Anchored path violated endpoints or stretch constraints')
    return ta.tolist(), sb.tolist()


def _activity(track, start, end):
    times, energy = np.asarray(track['t']), np.asarray(track['energy'])
    selected = (times >= start) & (times < end)
    threshold = max(1e-6, float(energy.max(initial=0)) * .01)
    return float(np.mean(energy[selected] >= threshold)) if selected.any() else 0.


def _anchor_score(region, which, at, bt, evidence, settings):
    if which == 'left':
        lo, hi = max(region['teacher_start'], region['teacher_end'] - settings.anchor_window_seconds), region['teacher_end']
    else:
        lo, hi = region['teacher_start'], min(region['teacher_end'], region['teacher_start'] + settings.anchor_window_seconds)
    selected = (at >= lo) & (at <= hi)
    for gap in region.get('bridged_gaps', []):
        selected &= ~((at >= gap['teacher_start']) & (at <= gap['teacher_end']))
    indices = np.flatnonzero(selected)
    step = float(np.median(np.diff(at))) if len(at) > 1 else .02
    if len(indices) * step < settings.minimum_anchor_seconds - 1e-7:
        return None
    values = []
    for i in indices:
        mapped = np.interp(at[i], region['teacher_anchors'], region['student_anchors'])
        values.append(float(np.interp(mapped, bt, evidence[i])))
    return float(np.median(1 / (1 + np.exp(-np.clip(values, -30, 30)))))


@torch.no_grad()
def bridge(rt, teacher, student, plan, worker, settings=BridgeSettings()):
    settings.validate()
    original = copy.deepcopy(plan)
    ordered = sorted(plan['regions'], key=lambda r: r['teacher_start'])
    additions, audit = [], []
    weight = float(rt.boundary_guidance_weight)
    for index, (left, right) in enumerate(zip(ordered, ordered[1:])):
        if any(r.get('mode') != 'acoustic_fallback' or r.get('unsupported', False) for r in (left, right)):
            continue
        spans = [float(left['teacher_end']), float(right['teacher_start']),
                 float(left['student_end']), float(right['student_start'])]
        a0, a1, b0, b1 = spans
        if a1 - a0 < settings.minimum_gap_seconds:
            continue
        record = dict(gap_index=index, teacher_start=a0, teacher_end=a1, student_start=b0, student_end=b1, accepted=False)
        audit.append(record)
        if b1 - b0 < settings.minimum_gap_seconds:
            record['reason'] = 'insufficient student material between anchors'
            continue
        if max(a1 - a0, b1 - b0) > settings.maximum_gap_seconds:
            record['reason'] = 'context span limit exceeded'
            continue
        ratio = (b1 - b0) / (a1 - a0)
        if not 1 / settings.maximum_stretch <= ratio <= settings.maximum_stretch:
            record['reason'] = 'endpoint duration ratio exceeds stretch limit'
            continue
        record['activity'] = [_activity(teacher, a0, a1), _activity(student, b0, b1)]
        if min(record['activity']) < settings.minimum_activity_fraction:
            record['reason'] = 'insufficient audio activity'
            continue
        ac = (max(0., a0 - settings.context_seconds), min(teacher['duration'], a1 + settings.context_seconds))
        bc = (max(0., b0 - settings.context_seconds), min(student['duration'], b1 + settings.context_seconds))
        fa, fb = crop(teacher, *ac), crop(student, *bc)
        if fa is None or fb is None:
            record['reason'] = 'no feature frames'
            continue
        z = rt.model(fa, fb)[0].cpu().numpy()
        at, bt = fa.t + ac[0], fb.t + bc[0]
        anchor_scores = [_anchor_score(region, side, at, bt, z, settings)
                         for region, side in ((left, 'left'), (right, 'right'))]
        record['endpoint_acoustic_scores'] = anchor_scores
        if any(score is None or score < settings.minimum_anchor_score for score in anchor_scores):
            record['reason'] = 'endpoint evidence is not strong enough'
            continue
        ia, ib = np.flatnonzero((at > a0) & (at < a1)), np.flatnonzero((bt > b0) & (bt < b1))
        if min(len(ia), len(ib)) < 2:
            record['reason'] = 'too few interior frames'
            continue
        prior = None
        if weight > 0:
            la, lb = rt.model.phone_boundary_pair_logits(fa, fb)
            prior = boundary_pair_prior(la.sigmoid().cpu().numpy(), lb.sigmoid().cpu().numpy(), weight)[np.ix_(ia, ib)]
        interior = z[np.ix_(ia, ib)]
        ta, sb = anchored_path(interior, at[ia], bt[ib], spans, settings, prior)
        local_scores = [float(np.interp(np.interp(t, ta, sb), bt[ib], interior[i])) for i, t in enumerate(at[ia])]
        record.update(accepted=True, reason='context estimate between verified endpoints',
            interior_direct_support_fraction=float(np.mean(np.asarray(local_scores) >= -.7)),
            estimated_seconds=a1 - a0)
        estimated = dict(teacher_start=a0, teacher_end=a1, student_start=b0, student_end=b1,
            fill_type='anchored_context_estimate')
        additions.append(dict(teacher_start=a0, teacher_end=a1, student_start=b0, student_end=b1,
            teacher_anchors=ta, student_anchors=sb, mode='acoustic_fallback', status='unresolved',
            unsupported=False, quality=float(min(anchor_scores) * .7), stretch_ratio=1 / ratio,
            anchor_strategy=VERSION, context_gap_index=index, evidence_type='context_estimate',
            reason='reliable endpoints and ordered local tempo path; interior may be acoustically uncertain',
            bridged_gaps=[estimated], bridged_teacher_seconds=a1 - a0))
    combined = sorted([*copy.deepcopy(plan['regions']), *additions], key=lambda r: r['teacher_start'])
    for left, right in zip(combined, combined[1:]):
        if left['teacher_end'] > right['teacher_start'] + 1e-7 or left['student_end'] > right['student_start'] + .02:
            raise ValueError('Context estimate creates overlap or reverses order')
    diagnostics = dict(plan.get('aafa_alignment', {}), context_bridge=dict(version=VERSION,
        settings=asdict(settings), boundary_guidance_weight=weight, audit=audit, added_regions=len(additions),
        estimated_teacher_seconds=sum(r['teacher_end'] - r['teacher_start'] for r in additions),
        preserves_original_regions=True))
    result = worker.make_plan(plan['teacher_duration'], plan['student_duration'], combined, diagnostics)
    result['provenance'] = copy.deepcopy(plan.get('provenance', {}))
    result['warnings'].append('Context-bridge spans are estimated timing, not directly matched phonemes or training targets.')
    assert plan == original
    return result
