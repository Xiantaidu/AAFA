import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from aafa.context_bridge import BridgeSettings, anchored_path, bridge
from alignment_fixtures import region, track, worker


def test_weak_interior_keeps_endpoints_and_strict_order():
    t = np.arange(.01, 3., .02)
    a, b = anchored_path(np.full((len(t), len(t)), -9.), t, t, [0., 3., 0., 3.])
    assert [a[0], a[-1], b[0], b[-1]] == [0., 3., 0., 3.]
    assert np.all(np.diff(a) > 0) and np.all(np.diff(b) > 0)
    assert max(abs(np.array(a) - b)) < .04


def test_local_tempo_can_depart_from_uniform_interpolation():
    t = np.arange(.01, 2., .02)
    desired = np.interp(t, [0., .5, 1.5, 2.], [0., .8, 1.6, 2.])
    z = 8. - 80. * abs(desired[:, None] - t[None, :])
    a, b = anchored_path(z, t, t, [0., 2., 0., 2.])
    error = np.mean(abs(np.interp(t, a, b) - desired))
    assert error < np.mean(abs(t - desired)) * .6
    assert np.all(np.diff(b) / np.diff(a) <= 4. + 1e-7)
    assert np.all(np.diff(b) / np.diff(a) >= .25 - 1e-7)


class Model:
    def __call__(self, a, b):
        z = 5. - 100. * abs(a.t[:, None] - b.t[None, :])
        # Fixture crop begins at 0.25 seconds; middle material has weak evidence.
        z[(a.t + .25 >= 1.) & (a.t + .25 <= 4.)] = -9.
        return (torch.from_numpy(z),)


def fixture():
    p = {'teacher_duration': 5., 'student_duration': 5., 'aafa_alignment': {},
         'regions': [region(0., 1., 0., 1.), region(4., 5., 4., 5.)]}
    tr = track(5.)
    tr['energy'] = np.ones(len(tr['t']))
    return p, tr


def test_weak_middle_is_estimated_without_rewriting_direct_regions():
    p, tr = fixture()
    old = copy.deepcopy(p)
    rt = SimpleNamespace(model=Model(), boundary_guidance_weight=0.)
    result = bridge(rt, tr, tr, p, worker)
    assert p == old
    assert all(r in result['regions'] for r in old['regions'])
    extra = [r for r in result['regions'] if r.get('evidence_type') == 'context_estimate']
    assert len(extra) == 1 and extra[0]['bridged_teacher_seconds'] == 3.
    assert result['metrics']['mapped_duration'] == 5.
    assert result['metrics']['supported_duration'] == 2.
    assert result['aafa_alignment']['context_bridge']['audit'][0]['interior_direct_support_fraction'] == 0


def test_no_student_material_or_no_activity_is_not_bridged():
    p, tr = fixture()
    rt = SimpleNamespace(model=Model(), boundary_guidance_weight=0.)
    silent = dict(tr, energy=np.zeros(len(tr['t'])))
    assert bridge(rt, tr, silent, p, worker)['regions'] == p['regions']
    p['regions'][1] = region(4., 5., 1.02, 2.02)
    assert bridge(rt, tr, tr, p, worker)['regions'] == p['regions']


def test_unreliable_endpoints_do_not_authorize_context_estimate():
    p, tr = fixture()
    rt = SimpleNamespace(model=lambda a, b: (torch.full((len(a.t), len(b.t)), -9.),), boundary_guidance_weight=0.)
    result = bridge(rt, tr, tr, p, worker)
    assert result['regions'] == p['regions']
    assert result['aafa_alignment']['context_bridge']['audit'][0]['reason'] == 'endpoint evidence is not strong enough'


def test_invalid_time_axes_and_parameters_fail():
    with pytest.raises(ValueError):
        BridgeSettings(timing_prior_scale_seconds=0.).validate()
    with pytest.raises(ValueError):
        anchored_path(np.zeros((2, 2)), [0., 0.], [0., 1.], [0., 1., 0., 1.])
    with pytest.raises(ValueError):
        anchored_path(np.zeros((2, 2)), [.1, .9], [.1, .9], [0., 1., 0., 1.], prior=np.full((2, 2), np.nan))
