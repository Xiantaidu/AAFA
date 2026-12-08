import numpy as np
import pytest

from aafa.alignment_research import ResearchSettings
from aafa.context_bridge import BridgeSettings, anchored_path
from aafa.context_candidates import Candidate, candidate_intervals, candidate_path


def info_fixture():
    t=np.arange(.05,4.,.1)
    reliable=(t<.55)|(t>3.45)
    content=np.where(reliable,.96,.2)
    position=np.where(reliable,.96,.2)
    middle=int(np.argmin(abs(t-2.05)))
    content[middle]=position[middle]=.98
    return dict(times=t,predicted=t,content_score=content,position_score=position,
                direct=np.ones(len(t),bool)),middle


def test_isolated_internal_pin_splits_span_only_with_both_scores_and_direct_evidence():
    info,middle=info_fixture()
    old=candidate_intervals(info,ResearchSettings(),Candidate('v1'))
    new=candidate_intervals(info,ResearchSettings(),Candidate('pins',interior_pins=True))
    assert len(old)==1 and len(new)==2
    assert new[0]['spans'][1]==new[1]['spans'][0]==info['times'][middle]
    info['direct'][middle]=False
    assert len(candidate_intervals(info,ResearchSettings(),Candidate('pins',interior_pins=True)))==1
    info['direct'][middle]=True
    info['position_score'][middle]=.1
    assert len(candidate_intervals(info,ResearchSettings(),Candidate('pins',interior_pins=True)))==1


def test_v1_candidate_reproduces_frozen_solver_exactly():
    at=np.arange(.01,2.,.02);bt=np.arange(.01,2.4,.02)
    desired=np.interp(at,[0,.5,1.5,2],[0,.8,1.8,2.4])
    z=7.-60.*abs(desired[:,None]-bt[None,:]);prior=np.zeros_like(z)
    spans=[0,2,0,2.4]
    expected=anchored_path(z,at,bt,spans,BridgeSettings(timing_prior_weight=1.,timing_prior_scale_seconds=.4),prior)
    actual=candidate_path(z,at,bt,spans,prior,{}, {},Candidate('v1'))
    assert np.array_equal(actual[0],expected[0])
    assert np.array_equal(actual[1],expected[1])


def test_removing_linear_blend_keeps_fixed_endpoints_and_can_follow_nonlinear_timing():
    t=np.arange(.01,2.,.02)
    desired=np.interp(t,[0,.5,1.5,2],[0,.8,1.6,2])
    z=9.-100.*abs(desired[:,None]-t[None,:])
    ta,sb=candidate_path(z,t,t,[0,2,0,2],None,{}, {},Candidate('free',linear_blend=0.,linear_prior_weight=0.))
    assert [ta[0],ta[-1],sb[0],sb[-1]]==[0,2,0,2]
    slope=np.diff(sb)/np.diff(ta)
    assert np.all(slope>=.25-1e-7) and np.all(slope<=4.+1e-7)
    assert np.mean(abs(np.interp(t,ta,sb)-desired)) < .04
