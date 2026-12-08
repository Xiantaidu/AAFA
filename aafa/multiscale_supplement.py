"""Preserve a primary alignment and add bounded direct evidence from another scale."""
from __future__ import annotations
import copy
import numpy as np
from .gap_recovery import bounded_gaps
from .bridge_validation import cut_region

VERSION='bounded-multiscale-supplement-v1'


def supplement(primary,secondary,worker,*,minimum_seconds=.10):
    original=copy.deepcopy(primary)
    if abs(primary['teacher_duration']-secondary['teacher_duration'])>1e-6 or abs(primary['student_duration']-secondary['student_duration'])>1e-6:
        raise ValueError('Alignment clocks differ')
    direct=[]
    for r in secondary['regions']:
        if r.get('mode')!='acoustic_fallback' or r.get('unsupported',False):continue
        spans=[(g['teacher_start'],g['teacher_end']) for g in r.get('bridged_gaps',[])]
        direct.extend(cut_region(r,spans) if spans else [copy.deepcopy(r)])
    additions=[];audit=[]
    gaps=bounded_gaps(primary)
    existing=sorted((r for r in primary['regions'] if r.get('mode')=='acoustic_fallback'),key=lambda r:r['teacher_start'])
    if existing:
        first,last=existing[0],existing[-1]
        for a0,a1,b0,b1 in ((0.,first['teacher_start'],0.,first['student_start']),
                (last['teacher_end'],primary['teacher_duration'],last['student_end'],primary['student_duration'])):
            if a1-a0>=.12 and b1-b0>=.12:
                gaps.append({'teacher_start':a0,'teacher_end':a1,'student_start':b0,'student_end':b1,
                             'searchable':True,'terminal':True})
    for index,gap in enumerate(gaps):
        if not gap['searchable']:continue
        a0,a1,b0,b1=[gap[k] for k in ('teacher_start','teacher_end','student_start','student_end')]
        selected=[]
        for r in direct:
            at=np.asarray(r['teacher_anchors']);bt=np.asarray(r['student_anchors'])
            if bt[0]>=b1-.005 or bt[-1]<=b0+.005:continue
            lo=max(a0+.005,float(at[0]),float(np.interp(b0+.005,bt,at)))
            hi=min(a1-.005,float(at[-1]),float(np.interp(b1-.005,bt,at)))
            if hi-lo<minimum_seconds:continue
            piece=cut_region(r,[(r['teacher_start'],lo),(hi,r['teacher_end'])])
            for added in piece:
                if added['teacher_end']-added['teacher_start']<minimum_seconds:continue
                if added['student_start']<b0 or added['student_end']>b1:raise ValueError('Source bound escaped')
                slopes=np.diff(added['student_anchors'])/np.diff(added['teacher_anchors'])
                if np.any((slopes<.25)|(slopes>4.)):continue
                added.update(anchor_strategy=VERSION,multiscale_gap_index=index,
                             evidence_source='secondary scale direct evidence; interpolated spans excluded')
                selected.append(added)
        selected.sort(key=lambda r:r['teacher_start'])
        previous_a,previous_b=a0,b0
        for region in selected:
            if region['teacher_start']<previous_a or region['student_start']<previous_b:continue
            additions.append(region);previous_a=region['teacher_end'];previous_b=region['student_end']
        audit.append({**gap,'accepted_regions':sum(r.get('multiscale_gap_index')==index for r in additions)})
    combined=sorted([*copy.deepcopy(primary['regions']),*additions],key=lambda r:r['teacher_start'])
    diagnostics={**primary.get('aafa_alignment',{}),'multiscale_supplement':{'version':VERSION,
        'preserves_primary_regions':True,'interpolated_secondary_spans_allowed':False,'minimum_seconds':minimum_seconds,
        'added_regions':len(additions),'added_teacher_seconds':sum(r['teacher_end']-r['teacher_start'] for r in additions),'audit':audit}}
    result=worker.make_plan(primary['teacher_duration'],primary['student_duration'],combined,diagnostics)
    result['provenance']=copy.deepcopy(primary.get('provenance',{}))
    if primary!=original:raise AssertionError('Input primary map mutated')
    return result
