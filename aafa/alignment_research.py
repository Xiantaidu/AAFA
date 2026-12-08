"""Experimental positional confidence and locally revisable singing alignment.

No reference timestamps enter inference. Confidence scores are diagnostics, not
calibrated probabilities, and estimated regions must never become training labels.
"""
from __future__ import annotations
import copy
from dataclasses import asdict, dataclass
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import median_filter, gaussian_filter1d
from .features import SR
from .gap_recovery import crop
from .context_bridge import BridgeSettings,anchored_path
from .phone_types import boundary_pair_prior

VERSION='four-ideas-local-research-v1'

@dataclass(frozen=True)
class ResearchSettings:
    grid_seconds:float=.10
    content_anchor_minimum:float=.75
    position_anchor_minimum:float=.72
    position_scale_seconds:float=.08
    maximum_span_seconds:float=6.
    minimum_span_seconds:float=.3
    context_seconds:float=.75
    maximum_stretch:float=4.
    minimum_activity_fraction:float=.15
    timing_prior_weight:float=1.
    timing_prior_scale_seconds:float=.4
    rhythm_weight:float=1.0
    melody_weight:float=.65

def query(plan,times,inverse=False):
    times=np.asarray(times,float);out=np.full(times.shape,np.nan)
    for region in plan.get('regions',[]):
        if region.get('unsupported'):continue
        a=np.asarray(region['student_anchors' if inverse else 'teacher_anchors'],float)
        b=np.asarray(region['teacher_anchors' if inverse else 'student_anchors'],float)
        if len(a)<2:continue
        selected=np.isnan(out)&(times>=a[0])&(times<=a[-1])
        out[selected]=np.interp(times[selected],a,b)
    return out

def direct_mask(plan,times):
    times=np.asarray(times,float);direct=np.zeros(len(times),bool)
    for r in plan.get('regions',[]):
        if r.get('unsupported'):continue
        own=(times>=r['teacher_start'])&(times<=r['teacher_end'])
        for gap in r.get('bridged_gaps',[]):own&=~((times>=gap['teacher_start'])&(times<=gap['teacher_end']))
        direct|=own
    return direct

def position_consistency(predictions,scale=.08):
    values=np.asarray(predictions,float)
    if values.ndim!=2 or values.shape[1]!=3 or scale<=0:raise ValueError('Expected three position hypotheses')
    finite=np.isfinite(values);count=finite.sum(axis=1)
    spread=np.full(len(values),np.inf);score=np.zeros(len(values))
    eligible=count>=2
    for i in np.flatnonzero(eligible):spread[i]=np.ptp(values[i,finite[i]])
    score[eligible]=(count[eligible]/3)*np.exp(-spread[eligible]/scale)
    return score,spread,count

@torch.no_grad()
def confidence(rt,teacher,student,base,alternate,reverse,settings=ResearchSettings()):
    times=np.arange(settings.grid_seconds/2,teacher['duration'],settings.grid_seconds)
    predicted=query(base,times)
    alt=query(alternate,times);rev=query(reverse,times,inverse=True)
    position,spread,count=position_consistency(np.stack([predicted,alt,rev],axis=1),settings.position_scale_seconds)
    content=np.full(len(times),np.nan)
    # Score current correspondence in local contexts without reading any labels.
    for start in np.arange(0,teacher['duration'],6.):
        owned=(times>=start)&(times<start+6)&np.isfinite(predicted)
        ids=np.flatnonzero(owned)
        if not len(ids):continue
        ac=(max(0.,start-.75),min(teacher['duration'],start+6.75))
        bc=(max(0.,float(predicted[ids].min())-.75),min(student['duration'],float(predicted[ids].max())+.75))
        if bc[1]-bc[0]>18:continue
        a,b=crop(teacher,*ac),crop(student,*bc)
        if a is None or b is None:continue
        z=rt.model(a,b)[0].cpu().numpy();at=a.t+ac[0];bt=b.t+bc[0]
        for i in ids:
            j=int(np.argmin(abs(at-times[i])))
            em=float(np.interp(predicted[i],bt,z[j]))
            content[i]=1/(1+np.exp(-np.clip(em,-30,30)))
    return dict(times=times,predicted=predicted,alternate=alt,reverse=rev,
        content_score=content,position_score=position,position_spread_seconds=spread,
        hypothesis_count=count,direct=direct_mask(base,times),
        description='Content is local acoustic similarity; position is window/direction agreement, not a calibrated probability.')

def pin_intervals(info,settings=ResearchSettings()):
    t,b=info['times'],info['predicted']
    good=(np.isfinite(b)&np.isfinite(info['content_score'])
          &(info['content_score']>=settings.content_anchor_minimum)
          &(info['position_score']>=settings.position_anchor_minimum)&info['direct'])
    # Two consecutive reliable probes are required; pin the last reliable point
    # before and first after an uncertain run, not arbitrary target labels.
    edges=np.diff(np.pad(good.astype(int),(1,1)))
    runs=[(lo,hi) for lo,hi in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)) if hi-lo>=2]
    intervals=[]
    for left,right in zip(runs,runs[1:]):
        i,j=left[1]-1,right[0]
        span=[float(t[i]),float(t[j]),float(b[i]),float(b[j])]
        da,db=span[1]-span[0],span[3]-span[2]
        if (settings.minimum_span_seconds<=da<=settings.maximum_span_seconds
            and settings.minimum_span_seconds<=db<=settings.maximum_span_seconds
            and 1/settings.maximum_stretch<=db/da<=settings.maximum_stretch):
            intervals.append(dict(spans=span,endpoint_indices=[int(i),int(j)],
                endpoint_content=[float(info['content_score'][i]),float(info['content_score'][j])],
                endpoint_position=[float(info['position_score'][i]),float(info['position_score'][j])]))
    return intervals

def _robust_scale(values):
    values=np.asarray(values,float)
    scale=max(float(np.percentile(values,90)-np.percentile(values,10)),.05)
    return np.clip((values-np.median(values))/scale,-2,2)

def music_track(wave,rate,times,transcriber):
    times=np.asarray(times,float)
    from .block_alignment import frame_energy
    energy=frame_energy(wave,rate,times)
    log_energy=gaussian_filter1d(np.log(np.maximum(energy,1e-6)),1)
    onset=np.maximum(np.gradient(log_energy),0)
    onset=onset/max(float(np.percentile(onset,95)),.05)
    pitch=transcriber.infer(wave,rate)
    pt=np.arange(len(pitch.midi_pitch))*pitch.time_step_seconds
    midi=np.interp(times,pt,pitch.midi_pitch)
    voiced=np.interp(times,pt,np.asarray(pitch.voiced_mask,float))>.5
    voiced&=energy>=max(1e-6,float(energy.max(initial=0))*.01)
    return dict(times=times,energy=energy,rhythm=_robust_scale(log_energy),onset=np.clip(onset,0,3),
                midi=median_filter(midi,size=5),voiced=voiced,
                pitch_method='RMVPE; centered contours; no absolute pitch equality requirement')

def music_prior(a,b,settings=ResearchSettings(),melody=True):
    rhythm=(.6*np.exp(-abs(a['rhythm'][:,None]-b['rhythm'][None,:]))
            +.4*np.exp(-abs(a['onset'][:,None]-b['onset'][None,:])))-.5
    pitch=np.zeros_like(rhythm);reliability=0.
    if melody and a['voiced'].sum()>=5 and b['voiced'].sum()>=5:
        pa=a['midi']-np.median(a['midi'][a['voiced']]);pb=b['midi']-np.median(b['midi'][b['voiced']])
        # Constant-pitch stretches have little positional information.
        variation=min(float(np.std(pa[a['voiced']])),float(np.std(pb[b['voiced']])))
        reliability=min(1.,variation/1.5)*min(float(np.mean(a['voiced'])),float(np.mean(b['voiced'])))
        valid=a['voiced'][:,None]&b['voiced'][None,:]
        pitch=np.where(valid,2*np.exp(-abs(pa[:,None]-pb[None,:])/2.5)-1,0.)*reliability
    return settings.rhythm_weight*rhythm+settings.melody_weight*pitch,dict(melody_reliability=reliability)

def slice_music(music,times):
    ids=np.clip(np.searchsorted(music['times'],times),0,len(music['times'])-1)
    return {key:np.asarray(music[key])[ids] for key in ('rhythm','onset','midi','voiced')}

def replace_interval(plan,new_region,worker):
    a0,a1=new_region['teacher_start'],new_region['teacher_end']
    regions=[]
    for r in plan['regions']:
        if r['teacher_end']<=a0 or r['teacher_start']>=a1:regions.append(copy.deepcopy(r))
        else:
            for lo,hi in ((r['teacher_start'],min(a0,r['teacher_end'])),(max(a1,r['teacher_start']),r['teacher_end'])):
                if hi-lo<=1e-8:continue
                at=np.asarray(r['teacher_anchors']);bt=np.asarray(r['student_anchors'])
                ta=np.r_[lo,at[(at>lo)&(at<hi)],hi];sb=np.interp(ta,at,bt)
                if np.any(np.diff(sb)<=0):raise ValueError('Original mapping is not strictly monotone')
                part=copy.deepcopy(r);gaps=[]
                for g in r.get('bridged_gaps',[]):
                    g0,g1=max(lo,g['teacher_start']),min(hi,g['teacher_end'])
                    if g1>g0:gaps.append(dict(g,teacher_start=g0,teacher_end=g1,
                        student_start=float(np.interp(g0,at,bt)),student_end=float(np.interp(g1,at,bt))))
                part.update(teacher_start=float(lo),teacher_end=float(hi),student_start=float(sb[0]),student_end=float(sb[-1]),
                    teacher_anchors=ta.tolist(),student_anchors=sb.tolist(),stretch_ratio=float((hi-lo)/(sb[-1]-sb[0])),
                    bridged_gaps=gaps,bridged_teacher_seconds=sum(g['teacher_end']-g['teacher_start'] for g in gaps))
                regions.append(part)
    regions.append(new_region);regions.sort(key=lambda r:r['teacher_start'])
    for left,right in zip(regions,regions[1:]):
        if left['teacher_end']>right['teacher_start']+1e-7 or left['student_end']>right['student_start']+1e-7:
            raise ValueError('Replacement violates monotonicity')
    result=worker.make_plan(plan['teacher_duration'],plan['student_duration'],regions,copy.deepcopy(plan['aafa_alignment']))
    result['provenance']=copy.deepcopy(plan.get('provenance',{}))
    return result

@torch.no_grad()
def revise(rt,teacher,student,base,info,worker,music=None,settings=ResearchSettings()):
    variants=('acoustic','rhythm','melody','adaptive')
    plans={name:copy.deepcopy(base) for name in variants};audit=[]
    path_settings=BridgeSettings(timing_prior_weight=settings.timing_prior_weight,
        timing_prior_scale_seconds=settings.timing_prior_scale_seconds,maximum_stretch=settings.maximum_stretch)
    for interval in pin_intervals(info,settings):
        a0,a1,b0,b1=interval['spans'];record=dict(interval)
        activity=[]
        for tr,lo,hi in ((teacher,a0,a1),(student,b0,b1)):
            sel=(tr['t']>=lo)&(tr['t']<=hi)
            activity.append(float(np.mean(tr['energy'][sel]>=max(1e-6,float(tr['energy'].max())*.01))) if sel.any() else 0.)
        record['activity']=activity
        if min(activity)<settings.minimum_activity_fraction:
            record['rejected']='insufficient activity';audit.append(record);continue
        ac=(max(0.,a0-settings.context_seconds),min(teacher['duration'],a1+settings.context_seconds))
        bc=(max(0.,b0-settings.context_seconds),min(student['duration'],b1+settings.context_seconds))
        fa,fb=crop(teacher,*ac),crop(student,*bc)
        if fa is None or fb is None:continue
        full=rt.model(fa,fb)[0].cpu().numpy();at=fa.t+ac[0];bt=fb.t+bc[0]
        ia=np.flatnonzero((at>a0)&(at<a1));ib=np.flatnonzero((bt>b0)&(bt<b1))
        if min(len(ia),len(ib))<2:continue
        z=full[np.ix_(ia,ib)];prior=None
        if rt.boundary_guidance_weight>0:
            la,lb=rt.model.phone_boundary_pair_logits(fa,fb)
            prior=boundary_pair_prior(la.sigmoid().cpu().numpy(),lb.sigmoid().cpu().numpy(),rt.boundary_guidance_weight)[np.ix_(ia,ib)]
        extras={name:np.zeros_like(z) for name in variants}
        if music:
            ma,mb=slice_music(music[0],at[ia]),slice_music(music[1],bt[ib])
            extras['rhythm'],_=music_prior(ma,mb,settings,melody=False)
            extras['melody'],details=music_prior(ma,mb,settings,melody=True)
            old=query(base,at[ia]);expected=np.interp(at[ia],[a0,a1],[b0,b1]);old=np.where(np.isfinite(old),old,expected)
            acoustic=np.array([np.interp(v,bt[ib],z[i]) for i,v in enumerate(old)])
            certainty=1/(1+np.exp(-np.clip(acoustic,-30,30)))
            gate=np.clip((.85-certainty)/.6,0,1)[:,None]
            extras['adaptive']=extras['melody']*gate
            record.update(details,adaptive_gate_mean=float(gate.mean()))
        record['methods']={}
        for name in variants:
            ta,sb=anchored_path(z+extras[name],at[ia],bt[ib],[a0,a1,b0,b1],path_settings,prior)
            estimated=dict(teacher_start=a0,teacher_end=a1,student_start=b0,student_end=b1,fill_type='locally_revised_estimate')
            region=dict(teacher_start=a0,teacher_end=a1,student_start=b0,student_end=b1,teacher_anchors=ta,student_anchors=sb,
                mode='acoustic_fallback',status='unresolved',unsupported=False,quality=min(interval['endpoint_content'])*.7,
                stretch_ratio=(a1-a0)/(b1-b0),anchor_strategy=VERSION,evidence_type='locally_revised_estimate',
                reason='Reliable endpoints fixed; interior existing low/medium-confidence mapping may move',
                bridged_gaps=[estimated],bridged_teacher_seconds=a1-a0)
            proposed=replace_interval(plans[name],region,worker)
            # Verify exact endpoint preservation and unchanged outside interval.
            assert np.allclose(query(proposed,[a0,a1]),[b0,b1],atol=1e-8)
            plans[name]=proposed
            record['methods'][name]=dict(teacher_anchors=ta,student_anchors=sb)
        audit.append(record)
    for name,plan in plans.items():
        plan['aafa_alignment']['research_revision']=dict(version=VERSION,method=name,settings=asdict(settings),
            boundary_guidance_weight=rt.boundary_guidance_weight,intervals=len([a for a in audit if 'methods'in a]),
            audit=audit,confidence_is_calibrated=False)
        plan['warnings'].append('Experimental local re-alignment can change accepted interior positions; confidence is not accuracy.')
    return plans,audit
