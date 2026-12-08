import copy
import numpy as np
import torch
from types import SimpleNamespace

from aafa.bridge_validation import subtract_spans,cut_region,audit_bridges
from alignment_fixtures import region,track,worker


def fixture():
    r=region(0,3,0,3)
    r['teacher_anchors']=[0.,1.,2.,3.]
    r['student_anchors']=[0.,1.,2.,3.]
    r['bridged_gaps']=[{'teacher_start':1.,'teacher_end':2.,'student_start':1.,'student_end':2.,'fill_type':'window_gap'}]
    return r


def test_cut_removes_only_audited_bridge():
    r=fixture();before=copy.deepcopy(r)
    pieces=cut_region(r,[(1.,2.)])
    assert r==before
    assert [(p['teacher_start'],p['teacher_end']) for p in pieces]==[(0.,1.),(2.,3.)]
    assert all(p['bridged_gaps']==[] for p in pieces)


def test_overlapping_exclusions_do_not_duplicate_or_invent_spans():
    assert subtract_spans(0,4,[(.5,2),(1,3)])==[(0.,.5),(3,4.)]
    assert subtract_spans(0,4,[(-1,5)])==[]


def test_acoustic_bridge_audit_rejects_low_support_and_preserves_direct_content():
    rt=SimpleNamespace(model=lambda a,b:(torch.full((len(a.t),len(b.t)),-3.),))
    source={'teacher_duration':3.,'student_duration':3.,'regions':[fixture()],'aafa_alignment':{}}
    result=audit_bridges(rt,track(3),track(3),source,worker)
    assert [(r['teacher_start'],r['teacher_end']) for r in result['regions']]==[(0.,1.),(2.,3.)]
    assert result['aafa_alignment']['bridge_audit']['removed_teacher_seconds']==1


def test_supported_long_vowel_bridge_is_kept():
    rt=SimpleNamespace(model=lambda a,b:(torch.full((len(a.t),len(b.t)),2.),))
    source={'teacher_duration':3.,'student_duration':3.,'regions':[fixture()],'aafa_alignment':{}}
    result=audit_bridges(rt,track(3),track(3),source,worker)
    assert result['regions']==source['regions']
