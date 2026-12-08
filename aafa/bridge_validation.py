"""Acoustic audit of interpolated alignment spans; keeps directly scored spans."""
from __future__ import annotations
import copy
import numpy as np
import torch
from .gap_recovery import crop

VERSION='acoustic-bridge-audit-v1'


def subtract_spans(start,end,excluded):
    spans=[(float(start),float(end))]
    for lo,hi in sorted(excluded):
        next_spans=[]
        for a,b in spans:
            if hi<=a or lo>=b:next_spans.append((a,b));continue
            if lo>a:next_spans.append((a,min(lo,b)))
            if hi<b:next_spans.append((max(hi,a),b))
        spans=next_spans
    return spans


def cut_region(region,excluded):
    output=[]
    at=np.array(region['teacher_anchors']);bt=np.array(region['student_anchors'])
    for lo,hi in subtract_spans(region['teacher_start'],region['teacher_end'],excluded):
        if hi-lo<.04:continue
        anchors=np.r_[lo,at[(at>lo)&(at<hi)],hi]
        source=np.interp(anchors,at,bt)
        if np.any(np.diff(source)<=0):continue
        piece=copy.deepcopy(region)
        piece.update(teacher_start=float(lo),teacher_end=float(hi),student_start=float(source[0]),student_end=float(source[-1]),
                     teacher_anchors=anchors.tolist(),student_anchors=source.tolist(),
                     stretch_ratio=float((hi-lo)/(source[-1]-source[0])))
        retained=[]
        for gap in region.get('bridged_gaps',[]):
            a,b=max(lo,gap['teacher_start']),min(hi,gap['teacher_end'])
            if b>a:
                retained.append({**gap,'teacher_start':float(a),'teacher_end':float(b),
                    'student_start':float(np.interp(a,at,bt)),'student_end':float(np.interp(b,at,bt))})
        piece['bridged_gaps']=retained
        piece['bridged_teacher_seconds']=sum(g['teacher_end']-g['teacher_start'] for g in retained)
        output.append(piece)
    return output


@torch.no_grad()
def audit_bridges(rt,teacher,student,plan,worker,*,minimum_span=.3,minimum_supported_fraction=.65):
    regions=[];audits=[]
    for region in plan['regions']:
        excluded=[]
        for gap in region.get('bridged_gaps',[]):
            a0,a1=gap['teacher_start'],gap['teacher_end']
            if a1-a0<minimum_span:continue
            b0,b1=np.interp([a0,a1],region['teacher_anchors'],region['student_anchors'])
            ac=(max(0.,a0-1.25),min(teacher['duration'],a1+1.25))
            bc=(max(0.,b0-1.25),min(student['duration'],b1+1.25))
            fa,fb=crop(teacher,*ac),crop(student,*bc)
            if fa is None or fb is None:continue
            z=rt.model(fa,fb)[0].cpu().numpy()
            at=fa.t+ac[0];bt=fb.t+bc[0]
            index=np.flatnonzero((at>=a0)&(at<a1))
            values=[]
            for i in index:
                target=np.interp(at[i],region['teacher_anchors'],region['student_anchors'])
                mask=abs(bt-target)<=.06
                if mask.any():values.append(float(z[i,mask].max()))
            if not values:continue
            fraction=float(np.mean(np.array(values)>=-.7))
            keep=fraction>=minimum_supported_fraction
            audits.append({'teacher_start':a0,'teacher_end':a1,'student_start':float(b0),'student_end':float(b1),
                'fill_type':gap.get('fill_type'),'supported_fraction':fraction,'kept':keep})
            if not keep:excluded.append((a0,a1))
        regions.extend(cut_region(region,excluded) if excluded else [copy.deepcopy(region)])
    diagnostics={**plan['aafa_alignment'],'bridge_audit':{'version':VERSION,'minimum_span':minimum_span,
        'minimum_supported_fraction':minimum_supported_fraction,'audit':audits,
        'removed_teacher_seconds':sum(a['teacher_end']-a['teacher_start'] for a in audits if not a['kept'])}}
    result=worker.make_plan(plan['teacher_duration'],plan['student_duration'],regions,diagnostics)
    result['provenance']=copy.deepcopy(plan.get('provenance',{}))
    return result
