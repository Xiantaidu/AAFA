"""Recover bounded gaps without changing accepted alignment or inventing audio.

This post-pass searches only source audio between neighboring accepted regions.
Silent passage length is not used as an inter-region tempo constraint. Each
added match must pass the original reciprocal affine evidence check, and the
original accepted regions are retained byte-for-byte.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace
import numpy as np

from .features import Feat
from .robust_model import Encoded

VERSION = 'bounded-gap-recovery-v1'


def bounded_gaps(plan, minimum_seconds=.12):
    regions = sorted((r for r in plan['regions'] if r.get('mode')=='acoustic_fallback'
                      and not r.get('unsupported',False)), key=lambda r:r['teacher_start'])
    gaps=[]
    for left,right in zip(regions,regions[1:]):
        a0,a1=float(left['teacher_end']),float(right['teacher_start'])
        b0,b1=float(left['student_end']),float(right['student_start'])
        if a1-a0>=minimum_seconds:
            gaps.append({'teacher_start':a0,'teacher_end':a1,'student_start':b0,'student_end':b1,
                         'searchable':b1-b0>=minimum_seconds})
    return gaps


def crop(track,start,end):
    selected=(track['t']>=start)&(track['t']<end)
    if not selected.any():
        return None
    return Feat(track['x'][selected],track['t'][selected]-start,end-start,(0.,end-start))


def recover(rt,teacher,student,plan,worker,*,context_seconds=1.25,
            minimum_evidence_seconds=.12,maximum_gap_seconds=16.,minimum_confidence=.35):
    original=copy.deepcopy(plan)
    gaps=bounded_gaps(plan)
    additions=[]
    audit=[]
    for index,gap in enumerate(gaps):
        a0,a1,b0,b1=(gap[k] for k in ('teacher_start','teacher_end','student_start','student_end'))
        record={**gap,'new_regions':0,'added_seconds':0.}
        if not gap['searchable']:
            record['reason']='insufficient source audio between accepted neighbors'
            audit.append(record)
            continue
        if max(a1-a0,b1-b0)>maximum_gap_seconds:
            record['reason']='bounded search limit exceeded'
            audit.append(record)
            continue
        ac=(max(0.,a0-context_seconds),min(teacher['duration'],a1+context_seconds))
        bc=(max(0.,b0-context_seconds),min(student['duration'],b1+context_seconds))
        fa,fb=crop(teacher,*ac),crop(student,*bc)
        if fa is None or fb is None:
            record['reason']='no feature frames'
            audit.append(record)
            continue
        ax,bx=rt.align(Encoded(fa),Encoded(fb))
        at=ax.t+ac[0]
        bt=ax.source+bc[0]
        accepted=(ax.status==1)&np.isfinite(bt)&(at>a0+.005)&(at<a1-.005)&(bt>b0+.005)&(bt<b1-.005)
        accepted &= ax.evidence>=minimum_confidence
        direct=[(float(a),float(b),float(q)) for a,b,q in zip(at[accepted],bt[accepted],ax.evidence[accepted])]
        seconds=len(direct)*.02
        record['direct_seconds']=seconds
        if seconds<minimum_evidence_seconds:
            record['reason']='insufficient reciprocal acoustic evidence'
            audit.append(record)
            continue
        # No low-confidence fill, activity bridging, or continuity rejoin here.
        # Only consecutive accepted frame evidence creates additions.
        node={'window_index':index,'option':{'points':direct,'fill_points':[]}}
        regions=worker.make_regions([node],max_stretch=4.,max_bridged_gap_seconds=0.)
        for region in regions:
            if not (a0<=region['teacher_start']<region['teacher_end']<=a1
                    and b0<=region['student_start']<region['student_end']<=b1):
                raise ValueError('Recovered region escaped its accepted neighbors')
            region['anchor_strategy']=VERSION
            region['recovery_gap_index']=index
        additions.extend(regions)
        record.update(new_regions=len(regions),added_seconds=sum(r['teacher_end']-r['teacher_start'] for r in regions),
                      reason='accepted' if regions else 'no sufficiently long monotone region')
        audit.append(record)
    regions=sorted([*copy.deepcopy(plan['regions']),*additions],key=lambda r:r['teacher_start'])
    diagnostics={**plan.get('aafa_alignment',{}),'gap_recovery':{'version':VERSION,
        'searched_gaps':sum(r['searchable'] for r in audit),'new_regions':len(additions),
        'added_teacher_seconds':sum(r['teacher_end']-r['teacher_start'] for r in additions),
        'context_seconds':context_seconds,'minimum_evidence_seconds':minimum_evidence_seconds,
        'minimum_confidence':minimum_confidence,'audit':audit,'preserves_original_regions':True}}
    result=worker.make_plan(plan['teacher_duration'],plan['student_duration'],regions,diagnostics)
    result['provenance']=copy.deepcopy(plan.get('provenance',{}))
    result['warnings'].append('Bounded gap recovery is acoustic correspondence evidence, not manually verified accuracy.')
    if plan!=original:
        raise AssertionError('Recovery modified its input plan')
    return result
