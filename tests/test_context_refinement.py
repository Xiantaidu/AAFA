import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aafa.alignment_research import query, revise
from aafa.context_refinement import ContextSettings, json_value, refine_context, validate_plan
from alignment_fixtures import region, track, worker


def fixture():
    r = region(0., 4., 0., 4.)
    r.update(teacher_anchors=[0., 1., 2., 3., 4.], student_anchors=[0., 1., 2.3, 3., 4.])
    p = worker.make_plan(4., 4., [r], {})
    tr = track(4.)
    tr['energy'] = np.ones(len(tr['t']))
    times = np.arange(.05, 4., .1)
    reliable = (times < .55) | (times > 3.45)
    info = dict(times=times, predicted=query(p, times),
        content_score=np.where(reliable, .95, .3), position_score=np.where(reliable, .95, .3),
        direct=np.ones(len(times), bool))

    class Model:
        def __call__(self, a, b):
            return (torch.tensor(8. - 100. * abs(a.t[:, None] - b.t[None, :])),)

    return p, tr, info, SimpleNamespace(model=Model(), boundary_guidance_weight=0.)


def test_integrated_acoustic_path_matches_prototype_and_labels_revised_evidence():
    p, tr, info, rt = fixture()
    original = copy.deepcopy(p)
    expected = revise(rt, tr, tr, p, info, worker)[0]['acoustic']
    final, scores, changes = refine_context(rt, tr, tr, p, p, p, worker, measurements=info)
    probes = np.arange(.001, 4., .003)
    assert p == original
    assert np.allclose(query(final, probes), query(expected, probes), atol=1e-10)
    assert abs(query(final, [2.])[0] - 2.) < .04
    assert changes['changed_existing_probes'] > 0
    assert final['metrics']['supported_duration'] < p['metrics']['supported_duration']
    estimate = next(r for r in final['regions'] if r.get('evidence_type') == 'locally_revised_estimate')
    assert estimate['bridged_teacher_seconds'] == pytest.approx(estimate['teacher_end'] - estimate['teacher_start'])
    assert final['aafa_alignment']['context_refinement']['outside_path_preserved']
    assert final['aafa_alignment']['context_refinement']['confidence_is_calibrated'] is False
    validate_plan(final)


@pytest.mark.parametrize('field', ['content_score', 'position_score'])
def test_one_high_score_alone_cannot_authorize_fixed_endpoints(field):
    p, tr, info, rt = fixture()
    info[field][:] = .1
    final, _, _ = refine_context(rt, tr, tr, p, p, p, worker, measurements=info)
    assert final['regions'] == p['regions']
    assert final['aafa_alignment']['context_refinement']['accepted_intervals'] == 0


def test_estimated_region_is_not_reused_as_a_direct_endpoint():
    p, tr, info, rt = fixture()
    p['regions'][0]['evidence_type'] = 'context_estimate'
    final, scores, _ = refine_context(rt, tr, tr, p, p, p, worker, measurements=info)
    assert not scores['direct'].any()
    assert final['regions'] == p['regions']


def test_silence_does_not_create_a_timing_estimate():
    p, tr, info, rt = fixture()
    silent = dict(tr, energy=np.zeros(len(tr['t'])))
    final, _, _ = refine_context(rt, tr, silent, p, p, p, worker, measurements=info)
    assert final['regions'] == p['regions']
    assert final['aafa_alignment']['context_refinement']['audit'][0]['reason'] == 'insufficient activity'


def test_confidence_for_another_path_or_another_clock_is_rejected():
    p, tr, info, rt = fixture()
    wrong = dict(info, predicted=info['predicted'] + .2)
    with pytest.raises(ValueError, match='another baseline'):
        refine_context(rt, tr, tr, p, p, p, worker, measurements=wrong)
    reverse = dict(p, student_duration=5.)
    with pytest.raises(ValueError, match='different clocks'):
        refine_context(rt, tr, tr, p, p, reverse, worker, measurements=info)


def test_invalid_settings_and_nonmonotone_regions_fail_before_inference():
    with pytest.raises(ValueError):
        ContextSettings(maximum_stretch=float('nan')).research_settings()
    with pytest.raises(ValueError):
        ContextSettings(position_anchor_minimum=0).research_settings()
    p, *_ = fixture()
    p['regions'][0]['student_anchors'][2] = .5
    with pytest.raises(ValueError):
        validate_plan(p)
    assert json_value(np.array([np.nan, np.inf, .4])) == [None, None, .4]


def test_hypotheses_with_other_recording_identity_are_rejected():
    p, tr, info, rt = fixture()
    p['provenance'] = dict(input_sha256={'teacher': 'recording-a', 'student': 'recording-b'})
    wrong = copy.deepcopy(p)
    wrong['provenance']['input_sha256']['student'] = 'recording-c'
    with pytest.raises(ValueError, match='recording identities'):
        refine_context(rt, tr, tr, p, wrong, p, worker, measurements=info)
