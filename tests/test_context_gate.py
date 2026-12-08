import numpy as np
from aafa.context_gate import paired_evidence_gain


def test_paired_evidence_uses_same_observed_rows_for_old_and_new_path():
    t=np.arange(.1,1.,.1)
    base={'regions':[dict(teacher_anchors=[0.,1.],student_anchors=[0.,1.]) ]}
    z=4.-40.*abs(t[:,None]-(t[None,:]-.1))
    anchors=([0.,.1,.8,1.],[0.,.2,.9,1.])
    gain=paired_evidence_gain(z,t,t,base,[0.,1.,0.,1.],anchors)
    assert gain['rows']==len(t)
    assert gain['mean_gain']>0 and gain['positive_fraction']>.5


def test_missing_base_correspondence_cannot_manufacture_an_acoustic_gain():
    t=np.arange(.1,1.,.1)
    gain=paired_evidence_gain(np.ones((len(t),len(t))),t,t,{'regions':[]},
        [0.,1.,0.,1.],([0.,1.],[0.,1.]))
    assert gain['rows']==0 and gain['mean_gain'] is None
