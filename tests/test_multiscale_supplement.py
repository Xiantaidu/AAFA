import copy
import pytest
from alignment_fixtures import region,worker
from aafa.multiscale_supplement import supplement


def test_keeps_primary_and_never_uses_interpolated_secondary_evidence():
    primary={'teacher_duration':5.,'student_duration':5.,'regions':[region(0,1,0,1),region(4,5,4,5)],'aafa_alignment':{}}
    secondary={'teacher_duration':5.,'student_duration':5.,'regions':[region(.5,4.5,.5,4.5)],'aafa_alignment':{}}
    secondary['regions'][0]['bridged_gaps']=[{'teacher_start':2.,'teacher_end':3.,'student_start':2.,'student_end':3.}]
    original=copy.deepcopy(primary)
    result=supplement(primary,secondary,worker)
    assert primary==original and all(r in result['regions'] for r in primary['regions'])
    additions=[r for r in result['regions'] if 'multiscale_gap_index'in r]
    assert len(additions)==2 and all(r['teacher_end']<=2 or r['teacher_start']>=3 for r in additions)


def test_no_source_gap_means_no_fill_and_wrong_source_is_rejected():
    p={'teacher_duration':5.,'student_duration':5.,'regions':[region(0,1,0,2),region(4,5,2.02,3.02)],'aafa_alignment':{}}
    s={'teacher_duration':5.,'student_duration':5.,'regions':[region(1,4,3,5)],'aafa_alignment':{}}
    assert supplement(p,s,worker)['regions']==p['regions']
    s['teacher_duration']=6.
    with pytest.raises(ValueError):supplement(p,s,worker)


def test_terminal_missing_phrase_can_use_independent_direct_evidence():
    p={'teacher_duration':5.,'student_duration':5.,'regions':[region(2,5,2,5)],'aafa_alignment':{}}
    s={'teacher_duration':5.,'student_duration':5.,'regions':[region(0,5,0,5)],'aafa_alignment':{}}
    result=supplement(p,s,worker)
    assert len(result['regions'])==2
    assert result['regions'][0]['teacher_start']<.01 and result['regions'][0]['teacher_end']<=2
