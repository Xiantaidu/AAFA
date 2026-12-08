import numpy as np
import pytest

from aafa.block_alignment import BlockSettings, _sequence_dp
from aafa.block_context import ContextSettings, groups, _pool_candidates, refine_and_reselect


def block_groups(labels):
    blocks = [dict(start=float(i), end=float(i+1), start_confidence=.9, end_confidence=.9) for i in labels]
    times = np.arange(.01, max(labels)+1, .02)
    return blocks, times, groups(blocks, times, BlockSettings(maximum_group=1))


def test_trained_evidence_can_match_sustained_block_without_descriptor_gate():
    _, times, g = block_groups([0])
    shape = (1,1,1,1)
    reward = np.full(shape, -1e10, np.float32)
    pooled, support = np.zeros(shape,np.float32), np.zeros(shape,np.float32)
    winner = np.full(shape,-1,np.int32)
    _pool_candidates(np.full((len(times),len(times)),2.,np.float32),0,0,g,g,0,1,
        reward,pooled,support,winner,0,4.,-.35,.6,.035)
    assert reward.item()>0 and support.item()==1 and winner.item()==0
    path,_ = _sequence_dp(reward)
    assert path==[(0,0,1,1)]


def test_missing_middle_block_stays_unmatched_with_learned_scores():
    _,a,ga=block_groups([0,1,2])
    _,b,gb=block_groups([0,1])
    z=np.full((len(a),len(b)),-3.,np.float32)
    z[:50,:50]=2
    z[100:,50:]=2
    shape=(1,1,3,2)
    r=np.full(shape,-1e10,np.float32)
    pooled,support=np.zeros(shape,np.float32),np.zeros(shape,np.float32)
    winner=np.full(shape,-1,np.int32)
    _pool_candidates(z,0,0,ga,gb,0,3,r,pooled,support,winner,0,4.,-.35,.6,.035)
    path,_=_sequence_dp(r)
    assert path==[(0,0,1,1),(2,1,1,1)]


def test_context_parameters_reject_unbounded_windows():
    with pytest.raises(ValueError):
        ContextSettings(window_seconds=1000).validate()
    with pytest.raises(ValueError):
        ContextSettings(minimum_bidirectional_support=2).validate()


def test_block_scores_preserve_sparse_but_complete_correspondence():
    _,times,g=block_groups([0])
    z=np.full((len(times),len(times)),-4.,np.float32)
    np.fill_diagonal(z,2.)
    shape=(1,1,1,1)
    r=np.full(shape,-1e10,np.float32)
    pooled,support=np.zeros(shape,np.float32),np.zeros(shape,np.float32)
    winner=np.full(shape,-1,np.int32)
    _pool_candidates(z,0,0,g,g,0,1,r,pooled,support,winner,0,4.,0.,.75,.06)
    assert r.item()>0 and support.item()==1.


def test_failed_local_refinement_reopens_block_correspondence():
    rewards=np.full((1,1,2,2),-1e10,np.float32)
    rewards[0,0,0,0]=10
    rewards[0,0,1,1]=1
    rewards[0,0,0,1]=6
    def evaluate(i,j,a,b):
        return {'indices':(i,j,a,b),'accepted':(i,j)!=(0,0)}
    pairs,score,rejected,rounds=refine_and_reselect(rewards,evaluate)
    assert [p['indices'] for p in pairs]==[(0,1,1,1)]
    assert rejected==[(0,0,1,1)] and rounds==2 and score==6
