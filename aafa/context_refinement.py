"""Acoustic-only context refinement for normal, ordered singing.

The two scores select fixed endpoints. Interior mappings are inference estimates,
including when they replace an existing match; they are never training targets.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import math

import numpy as np
import torch

from .alignment_research import (ResearchSettings, confidence, direct_mask,
                                 pin_intervals, query, replace_interval)
from .context_bridge import BridgeSettings, anchored_path
from .gap_recovery import crop
from .phone_types import boundary_pair_prior

VERSION = 'acoustic-context-refinement-v1'


@dataclass(frozen=True)
class ContextSettings:
    grid_seconds: float = .10
    content_anchor_minimum: float = .75
    position_anchor_minimum: float = .72
    position_scale_seconds: float = .08
    maximum_span_seconds: float = 6.
    minimum_span_seconds: float = .3
    context_seconds: float = .75
    maximum_stretch: float = 4.
    minimum_activity_fraction: float = .15
    timing_prior_weight: float = 1.
    timing_prior_scale_seconds: float = .4

    def research_settings(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Context settings must be finite')
        if not (0 < self.grid_seconds <= self.minimum_span_seconds
                < self.maximum_span_seconds <= 16
                and 0 < self.content_anchor_minimum <= 1
                and 0 < self.position_anchor_minimum <= 1
                and self.position_scale_seconds > 0
                and self.context_seconds > 0
                and self.maximum_stretch >= 1
                and 0 <= self.minimum_activity_fraction <= 1
                and self.timing_prior_weight >= 0
                and self.timing_prior_scale_seconds > 0):
            raise ValueError('Invalid context settings')
        return ResearchSettings(**asdict(self))


def json_value(value):
    """Represent missing measurements as JSON null, never as a fabricated score."""
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def validate_plan(plan):
    durations = [plan['teacher_duration'], plan['student_duration']]
    if not np.isfinite(durations).all() or min(durations) <= 0:
        raise ValueError('Invalid recording durations')
    previous = None
    for region in plan['regions']:
        a, b = (np.asarray(region[key], float) for key in ('teacher_anchors', 'student_anchors'))
        spans = [region[key] for key in ('teacher_start', 'teacher_end', 'student_start', 'student_end')]
        if (a.ndim != 1 or b.shape != a.shape or len(a) < 2
                or not np.isfinite(a).all() or not np.isfinite(b).all()
                or np.any(np.diff(a) <= 0) or np.any(np.diff(b) <= 0)
                or not np.allclose([a[0], a[-1], b[0], b[-1]], spans, rtol=0, atol=1e-7)
                or a[0] < 0 or b[0] < 0
                or a[-1] > durations[0] + 1e-6 or b[-1] > durations[1] + 1e-6):
            raise ValueError('Invalid region time mapping')
        if previous and (previous[0] > a[0] + 1e-7 or previous[1] > b[0] + 1e-7):
            raise ValueError('Regions overlap or reverse order')
        previous = (a[-1], b[-1])


def _confidence_arrays(info, base):
    keys = ('times', 'predicted', 'content_score', 'position_score', 'direct')
    result = dict(info)
    for key in keys:
        result[key] = np.asarray(info[key], bool if key == 'direct' else float)
    times = result['times']
    if (times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or any(result[key].shape != times.shape for key in keys)
            or (len(times) and (times[0] < 0 or times[-1] > base['teacher_duration']))):
        raise ValueError('Invalid confidence measurement axes')
    if not np.allclose(result['predicted'], query(base, times), rtol=0, atol=1e-7, equal_nan=True):
        raise ValueError('Confidence measurements describe another baseline')
    for key in ('content_score', 'position_score'):
        values = result[key]
        if np.any(np.isfinite(values) & ((values < 0) | (values > 1))):
            raise ValueError('Confidence scores must be in [0, 1] or missing')
    # An earlier estimate cannot be promoted to direct evidence by its score.
    direct = direct_mask(base, times)
    for region in base['regions']:
        if region.get('evidence_type') in ('context_estimate', 'locally_revised_estimate'):
            direct &= ~((times >= region['teacher_start']) & (times <= region['teacher_end']))
    result['direct'] = result['direct'] & direct
    return result


def mapping_changes(base, final, times):
    before, after = query(base, times), query(final, times)
    common = np.isfinite(before) & np.isfinite(after)
    changed = common & (abs(after - before) > .005)
    return dict(measured_probes=len(times), changed_existing_probes=int(changed.sum()),
                added_probes=int((~np.isfinite(before) & np.isfinite(after)).sum()),
                lost_probes=int((np.isfinite(before) & ~np.isfinite(after)).sum()),
                maximum_change_ms=float(abs(after[common] - before[common]).max() * 1000) if common.any() else None,
                probe_teacher_times=np.asarray(times).tolist(), baseline_student_times=json_value(before),
                final_student_times=json_value(after),
                note='Movement and coverage diagnostics; no timing reference or accuracy is inferred.')


@torch.no_grad()
def refine_context(rt, teacher, student, base, alternate, reverse, worker,
                   settings=ContextSettings(), *, measurements=None):
    research = settings.research_settings()
    for plan in (base, alternate, reverse):
        validate_plan(plan)
    weight = float(rt.boundary_guidance_weight)
    if not math.isfinite(weight) or not 0 <= weight <= 2:
        raise ValueError('Invalid boundary guidance weight')
    checkpoint_hash = base.get('aafa_alignment', {}).get('checkpoint_sha256')
    inputs = base.get('provenance', {}).get('input_sha256')
    for index, plan in enumerate((base, alternate, reverse)):
        metadata = plan.get('aafa_alignment', {})
        if checkpoint_hash is not None and metadata.get('checkpoint_sha256') != checkpoint_hash:
            raise ValueError('Hypotheses use different checkpoints')
        if 'boundary_guidance_weight' in metadata and metadata['boundary_guidance_weight'] != weight:
            raise ValueError('Hypotheses use different boundary guidance weights')
        expected = inputs if index != 2 or inputs is None else {
            'teacher': inputs['student'], 'student': inputs['teacher']}
        if expected is not None and plan.get('provenance', {}).get('input_sha256') != expected:
            raise ValueError('Hypotheses use different recording identities')
    for track, duration in ((teacher, base['teacher_duration']), (student, base['student_duration'])):
        if abs(track['duration'] - duration) > 1e-6:
            raise ValueError('Feature and baseline durations differ')
    if (abs(alternate['teacher_duration'] - base['teacher_duration']) > 1e-6
            or abs(alternate['student_duration'] - base['student_duration']) > 1e-6
            or abs(reverse['teacher_duration'] - base['student_duration']) > 1e-6
            or abs(reverse['student_duration'] - base['teacher_duration']) > 1e-6):
        raise ValueError('Alternate or reverse hypotheses use different clocks')
    info = _confidence_arrays(measurements if measurements is not None else
        confidence(rt, teacher, student, base, alternate, reverse, research), base)
    result = copy.deepcopy(base)
    audit = []
    path_settings = BridgeSettings(timing_prior_weight=settings.timing_prior_weight,
        timing_prior_scale_seconds=settings.timing_prior_scale_seconds, maximum_stretch=settings.maximum_stretch)
    for interval in pin_intervals(info, research):
        a0, a1, b0, b1 = interval['spans']
        record = dict(interval, accepted=False)
        audit.append(record)
        activity = []
        for track, lo, hi in ((teacher, a0, a1), (student, b0, b1)):
            sel = (track['t'] >= lo) & (track['t'] <= hi)
            activity.append(float(np.mean(track['energy'][sel] >=
                max(1e-6, float(track['energy'].max()) * .01))) if sel.any() else 0.)
        record['activity'] = activity
        if min(activity) < settings.minimum_activity_fraction:
            record['reason'] = 'insufficient activity'
            continue
        ac = (max(0., a0 - settings.context_seconds), min(teacher['duration'], a1 + settings.context_seconds))
        bc = (max(0., b0 - settings.context_seconds), min(student['duration'], b1 + settings.context_seconds))
        fa, fb = crop(teacher, *ac), crop(student, *bc)
        if fa is None or fb is None:
            record['reason'] = 'no feature frames'
            continue
        full = rt.model(fa, fb)[0].cpu().numpy()
        at, bt = fa.t + ac[0], fb.t + bc[0]
        ia, ib = np.flatnonzero((at > a0) & (at < a1)), np.flatnonzero((bt > b0) & (bt < b1))
        if min(len(ia), len(ib)) < 2:
            record['reason'] = 'too few interior frames'
            continue
        prior = None
        if weight > 0:
            la, lb = rt.model.phone_boundary_pair_logits(fa, fb)
            prior = boundary_pair_prior(la.sigmoid().cpu().numpy(), lb.sigmoid().cpu().numpy(), weight)[np.ix_(ia, ib)]
        try:
            ta, sb = anchored_path(full[np.ix_(ia, ib)], at[ia], bt[ib],
                                   interval['spans'], path_settings, prior)
        except ValueError as error:
            record['reason'] = 'invalid local evidence: ' + str(error)
            continue
        estimated = dict(teacher_start=a0, teacher_end=a1, student_start=b0, student_end=b1,
                         fill_type='locally_revised_estimate')
        region = dict(teacher_start=a0, teacher_end=a1, student_start=b0, student_end=b1,
            teacher_anchors=ta, student_anchors=sb, mode='acoustic_fallback', status='unresolved',
            unsupported=False, quality=min(interval['endpoint_content']) * .7,
            stretch_ratio=(a1-a0)/(b1-b0), anchor_strategy=VERSION, evidence_type='locally_revised_estimate',
            reason='Reliable endpoints fixed; interior low/medium-confidence mappings may move',
            bridged_gaps=[estimated], bridged_teacher_seconds=a1-a0)
        proposed = replace_interval(result, region, worker)
        validate_plan(proposed)
        if not np.allclose(query(proposed, [a0, a1]), [b0, b1], rtol=0, atol=1e-8):
            raise AssertionError('Context refinement moved a fixed endpoint')
        result = proposed
        record.update(accepted=True, reason='fixed endpoints with acoustic and boundary guided interior',
                      teacher_anchors=ta, student_anchors=sb)
    # Checking every original and final knot plus gap midpoints verifies the
    # complete piecewise-linear path outside accepted intervals.
    knots = sorted({v for plan in (base, result) for r in plan['regions'] for v in r['teacher_anchors']})
    points = np.asarray(sorted(knots + [(a+b)/2 for a,b in zip(knots, knots[1:])]))
    outside = np.ones(len(points), bool)
    for item in audit:
        if item['accepted']:
            outside &= ~((points > item['spans'][0]) & (points < item['spans'][1]))
    if not np.allclose(query(base, points[outside]), query(result, points[outside]),
                       rtol=0, atol=1e-8, equal_nan=True):
        raise AssertionError('Context refinement changed a mapping outside selected intervals')
    changes = mapping_changes(base, result, info['times'])
    result['policy'].update(alignment=VERSION,
        missing_material='Only bounded active interiors may be estimated; unbounded gaps remain unmapped')
    result['aafa_alignment']['context_refinement'] = dict(version=VERSION, method='acoustic',
        settings=asdict(settings), boundary_guidance_weight=weight,
        proposed_intervals=len(audit), accepted_intervals=sum(item['accepted'] for item in audit),
        estimated_teacher_seconds=sum(item['spans'][1]-item['spans'][0] for item in audit if item['accepted']),
        confidence_is_calibrated=False, endpoints_preserved=True, outside_path_preserved=True, audit=audit,
        **{key: changes[key] for key in ('changed_existing_probes', 'added_probes', 'lost_probes', 'maximum_change_ms')})
    result['warnings'].append('Context interiors are estimated timing, including revised existing matches; '
                              'the two confidence scores are not accuracy probabilities or training supervision.')
    return result, info, changes
