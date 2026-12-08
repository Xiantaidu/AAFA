"""Conservative interval gate based on paired acoustic path evidence."""
from __future__ import annotations
import copy
import numpy as np
from .alignment_research import ResearchSettings,query,replace_interval
from .context_candidates import Candidate,candidate_intervals,candidate_path
from .context_refinement import validate_plan


def paired_evidence_gain(z,teacher_times,student_times,base,spans,anchors):
    """Compare both mappings on exactly the same teacher rows and student frames."""
    a0,a1,_,_=spans
    at=np.asarray(teacher_times,float);bt=np.asarray(student_times,float);z=np.asarray(z,float)
    old=query(base,at)
    local=(at>a0)&(at<a1)&np.isfinite(old)
    if local.sum()<2:return dict(rows=int(local.sum()),mean_gain=None,positive_fraction=None)
    old=old[local]
    rows=np.flatnonzero(local)
    old_scores=np.asarray([np.interp(old_value,bt,z[i]) for i,old_value in zip(rows,old)])
    new=np.interp(at[local],anchors[0],anchors[1])
    new_scores=np.asarray([np.interp(new_value,bt,z[i]) for i,new_value in zip(rows,new)])
    delta=new_scores-old_scores
    return dict(rows=int(len(delta)),mean_gain=float(np.mean(delta)),
                median_gain=float(np.median(delta)),positive_fraction=float(np.mean(delta>0)),
                baseline_mean=float(np.mean(old_scores)),candidate_mean=float(np.mean(new_scores)),
                mean_gain_per_row=float(np.mean(delta)))


def gated_plan(rt,tracks,base,info,worker,evidence_fn,*,minimum_gain=.0,minimum_positive_fraction=.5):
    """Keep an original interval whenever the selected local path lacks a margin."""
    if minimum_positive_fraction<0 or minimum_positive_fraction>1 or not np.isfinite(minimum_gain):
        raise ValueError('Invalid evidence gate')
    candidate=Candidate('no_linear_blend',linear_blend=0.)
    result=copy.deepcopy(base);audit=[]
    for interval in candidate_intervals(info,ResearchSettings(),candidate):
        spans=interval['spans'];data=evidence_fn(spans)
        if data is None or min(data['activity'])<.15:continue
        ta,sb=candidate_path(data['z'],data['at'],data['bt'],spans,data['prior'],base,info,candidate)
        gain=paired_evidence_gain(data['z'],data['at'],data['bt'],base,spans,(ta,sb))
        record=dict(spans=spans,confidence=interval,evidence_gain=gain,accepted=False)
        audit.append(record)
        if gain['mean_gain'] is None or gain['mean_gain']<minimum_gain or gain['positive_fraction']<minimum_positive_fraction:
            record['reason']='candidate lacks paired acoustic evidence margin; baseline retained'
            continue
        a0,a1,b0,b1=spans
        gap=dict(teacher_start=a0,teacher_end=a1,student_start=b0,student_end=b1,fill_type='locally_revised_estimate')
        region=dict(teacher_start=a0,teacher_end=a1,student_start=b0,student_end=b1,
            teacher_anchors=ta,student_anchors=sb,mode='acoustic_fallback',status='unresolved',unsupported=False,
            quality=min(interval['endpoint_content'])*.7,stretch_ratio=(a1-a0)/(b1-b0),
            anchor_strategy='paired-acoustic-evidence-gate-v1',evidence_type='locally_revised_estimate',
            bridged_gaps=[gap],bridged_teacher_seconds=a1-a0)
        result=replace_interval(result,region,worker)
        record.update(accepted=True,reason='candidate passed paired acoustic score gate')
    validate_plan(result)
    result['aafa_alignment']['context_gate']=dict(version='paired-acoustic-evidence-gate-v1',
        minimum_gain=minimum_gain,minimum_positive_fraction=minimum_positive_fraction,
        boundary_guidance_weight=float(rt.boundary_guidance_weight),method='acoustic',audit=audit,
        proposed_intervals=len(audit),accepted_intervals=sum(a['accepted'] for a in audit),
        confidence_is_calibrated=False)
    return result
