import copy
import numpy as np
import pytest
from aafa.alignment_research import position_consistency,query,pin_intervals,music_prior,replace_interval
from alignment_fixtures import region,worker

def test_position_consistency_checks_missing_and_disagreement():
    s,d,n=position_consistency([[1.,1.,1.],[1.,1.4,1.],[1.,np.nan,np.nan],[1.,1.,np.nan]])
    assert s[0]==1 and s[1]<.01 and s[2]==0 and s[3]==pytest.approx(2/3)
    assert list(n)==[3,3,1,2]

def test_reverse_query_preserves_clock_direction():
    p={'regions':[region(2.,4.,5.,9.)]}
    assert query(p,[3.])[0]==7
    assert query(p,[7.],inverse=True)[0]==3

def test_only_reliable_double_probes_anchor_uncertain_interval():
    t=np.arange(.05,3.,.1);good=(t<.55)|(t>2.45)
    info=dict(times=t,predicted=t,content_score=np.where(good,.9,.4),position_score=np.where(good,.9,.3),direct=np.ones(len(t),bool))
    spans=pin_intervals(info)
    assert len(spans)==1 and spans[0]['spans'][0]==pytest.approx(.45)
    assert spans[0]['spans'][1]==pytest.approx(2.55)
    info['direct'][:]=False
    assert pin_intervals(info)==[]

def test_melody_prior_is_transposition_invariant_and_unvoiced_is_ignored():
    pitch=np.r_[60.,61.,64.,67.,65.,62.,60.,63.]
    a=dict(midi=pitch,voiced=np.ones(len(pitch),bool),rhythm=np.linspace(-1,1,len(pitch)),onset=np.zeros(len(pitch)))
    p,_=music_prior(a,a)
    q,_=music_prior(a,dict(a,midi=pitch+7))
    assert np.allclose(p,q)
    unvoiced=dict(a,voiced=np.zeros(len(pitch),bool))
    r,details=music_prior(a,unvoiced);rhythm,_=music_prior(a,unvoiced,melody=False)
    assert np.array_equal(r,rhythm) and details['melody_reliability']==0

def test_local_revision_moves_interior_but_preserves_pins_and_outside():
    r=region(0.,4.,0.,4.);r['teacher_anchors']=[0.,1.,2.,3.,4.];r['student_anchors']=[0.,1.,2.3,3.,4.]
    p={'regions':[r],'teacher_duration':4.,'student_duration':4.,'aafa_alignment':{}}
    old=copy.deepcopy(p);proposal=region(1.,3.,1.,3.)
    result=replace_interval(p,proposal,worker)
    assert p==old and query(result,[2.])[0]==2. and query(p,[2.])[0]==2.3
    assert np.array_equal(query(p,[.01,.5,1.,3.,3.5,3.99]),query(result,[.01,.5,1.,3.,3.5,3.99]))

def test_replacement_keeps_tiny_outside_fragments():
    p={'regions':[region(0.,1.,0.,1.)],'teacher_duration':1.,'student_duration':1.,'aafa_alignment':{}}
    result=replace_interval(p,region(.01,.99,.01,.99),worker)
    assert query(result,[.005,.995]).tolist()==[.005,.995]

def test_reversed_replacement_is_rejected():
    p={'regions':[region(0.,4.,0.,4.)],'teacher_duration':4.,'student_duration':4.,'aafa_alignment':{}}
    with pytest.raises(ValueError):replace_interval(p,region(1.,3.,.5,3.),worker)
