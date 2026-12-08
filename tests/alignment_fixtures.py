from copy import deepcopy
from types import SimpleNamespace
import numpy as np


def region(a,b,c,d):
    return {'mode':'acoustic_fallback','teacher_start':a,'teacher_end':b,'student_start':c,'student_end':d,
            'teacher_anchors':[a,b],'student_anchors':[c,d],'quality':.8,'stretch_ratio':(b-a)/(d-c),
            'unsupported':False,'bridged_gaps':[]}


def plan(source_gap=1):
    return {'teacher_duration':8.,'student_duration':3.+source_gap,
            'regions':[region(0,1,0,1),region(6,8,1+source_gap,3+source_gap)],'aafa_alignment':{}}


def track(duration):
    t=np.arange(.01,duration,.02)
    return {'t':t,'x':np.zeros((len(t),3),np.float32),'duration':duration}


class _TestAlignmentContract:
    """Tiny plan helpers for unit tests; no external renderer or worker is loaded."""

    @staticmethod
    def make_plan(teacher_duration, student_duration, regions, diagnostics):
        regions = deepcopy(regions)
        mapped = sum(r['teacher_end'] - r['teacher_start'] for r in regions)
        bridged = sum(r.get('bridged_teacher_seconds', 0.0) for r in regions)
        return {
            'teacher_duration': teacher_duration,
            'student_duration': student_duration,
            'regions': regions,
            'aafa_alignment': deepcopy(diagnostics),
            'metrics': {'mapped_duration': mapped, 'supported_duration': mapped - bridged},
            'policy': {},
            'warnings': [],
            'provenance': {},
        }

    @classmethod
    def make_regions(cls, nodes, **_kwargs):
        regions = []
        for node in nodes:
            points = np.asarray(node['option']['points'], dtype=float)
            if len(points) < 2:
                continue
            item = region(points[0, 0], points[-1, 0], points[0, 1], points[-1, 1])
            item['teacher_anchors'] = points[:, 0].tolist()
            item['student_anchors'] = points[:, 1].tolist()
            regions.append(item)
        return regions


worker = _TestAlignmentContract()
