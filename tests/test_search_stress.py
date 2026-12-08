import numpy as np
from aafa.search_stress import prefix_student,warp_student,repeat_phrase
from aafa.search_stress import cached_extraction
from types import SimpleNamespace
import pytest


def test_prefix_preserves_sample_and_reference_identity():
    a=np.arange(10,dtype=np.float32);b=a.copy();ref=np.array([[.2,.3],[.6,.8]])
    aa,bb,r,meta=prefix_student(a,b,ref,10,.4)
    np.testing.assert_array_equal(bb[4:],b)
    np.testing.assert_allclose(r[:,1],ref[:,1]+.4)
    np.testing.assert_array_equal(ref,[[.2,.3],[.6,.8]])
    assert meta['reject_b']==[[0,.4]]


def test_warp_records_mapping_knots_and_preserves_monotonic_order():
    x=np.arange(90,dtype=np.float32)
    _,y,r,m=warp_student(x,x,[[.1,.1],[3,3],[6,6],[8.9,8.9]],10)
    np.testing.assert_allclose(r[:,1],np.interp([1,30,60,89],m['source_sample_knots'],m['student_sample_knots'])/10)
    assert len(y)==m['student_sample_knots'][-1] and np.all(np.diff(r[:,1])>0)


def test_repeat_retains_two_positions_instead_of_collapsing_equal_content():
    x=np.arange(50,dtype=np.float32)
    ref=[[.5,.5],[1.2,1.2],[1.8,1.8],[3.,3.]]
    a,b,r,m=repeat_phrase(x,x,ref,10,[1,2],[1,2])
    assert len(a)==len(b)==60
    np.testing.assert_array_equal(a[10:20],a[20:30])
    np.testing.assert_allclose(r,[[.5,.5],[1.2,1.2],[1.8,1.8],[2.2,2.2],[2.8,2.8],[4.,4.]])
    assert m['anchor_occurrence_ids']==[-1,0,0,1,1,-1]


def test_cached_extractor_restored_between_cases_and_on_error():
    original=lambda *args: 'real extraction'
    worker=SimpleNamespace(extract_tiled_cvec=original)
    a,b=np.zeros(10),np.zeros(20)
    tracks=[dict(x='a',t=[],duration=1.),dict(x='b',t=[],duration=2.)]
    with cached_extraction(worker,a,b,tracks):
        assert worker.extract_tiled_cvec(None,b,10)[0]=='b'
        with pytest.raises(ValueError):worker.extract_tiled_cvec(None,a.copy(),10)
    assert worker.extract_tiled_cvec is original
    with pytest.raises(RuntimeError):
        with cached_extraction(worker,a,b,tracks):raise RuntimeError('interrupted')
    assert worker.extract_tiled_cvec is original
