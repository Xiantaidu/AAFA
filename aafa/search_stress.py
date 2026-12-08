"""Known transforms for alignment stress tests, preserving occurrence identity."""
from __future__ import annotations
import numpy as np
from contextlib import contextmanager


@contextmanager
def cached_extraction(worker,teacher_wave,student_wave,tracks):
    original=worker.extract_tiled_cvec
    def extracted(runtime,wave,rate,**kwargs):
        if wave is teacher_wave:tr=tracks[0]
        elif wave is student_wave:tr=tracks[1]
        else:raise ValueError('Unexpected waveform in cached alignment')
        if abs(len(wave)/rate-float(tr['duration']))>1/rate:
            raise ValueError('Cached feature duration differs from waveform')
        return tr['x'],tr['t'],tr['duration']
    worker.extract_tiled_cvec=extracted
    try:yield
    finally:worker.extract_tiled_cvec=original


def prefix_student(teacher,student,anchors,sr,seconds=.8):
    count=round(seconds*sr)
    reference=np.asarray(anchors,float).copy()
    reference[:,1]+=count/sr
    return teacher.copy(),np.pad(student,(count,0)),reference,{
        'kind':'prefix','student_prefix_samples':count,'reject_a':[],'reject_b':[[0,count/sr]]}


def warp_student(teacher,student,anchors,sr):
    n=len(student)
    source=np.array([0,n//3,2*n//3,n],float)
    target=np.r_[0,np.cumsum(np.rint(np.diff(source)*[.78,1.31,.92]))]
    positions=np.interp(np.arange(int(target[-1])),target,source)
    warped=np.interp(positions,np.arange(n),student).astype(np.float32)
    reference=np.asarray(anchors,float).copy()
    reference[:,1]=np.interp(reference[:,1]*sr,source,target)/sr
    return teacher.copy(),warped,reference,{'kind':'warp','pitch_preserved':False,
        'source_sample_knots':source.tolist(),'student_sample_knots':target.tolist(),'reject_a':[],'reject_b':[]}


def repeat_phrase(teacher,student,anchors,sr,teacher_span,student_span):
    """Duplicate one occurrence on both sides; keep distinct occurrence IDs."""
    reference=np.asarray(anchors,float)
    a0,a1=[round(v*sr) for v in teacher_span]
    b0,b1=[round(v*sr) for v in student_span]
    if not(0<=a0<a1<=len(teacher) and 0<=b0<b1<=len(student)):
        raise ValueError('Invalid repeated phrase span')
    a=np.r_[teacher[:a1],teacher[a0:a1],teacher[a1:]]
    b=np.r_[student[:b1],student[b0:b1],student[b1:]]
    result=[];occurrence=[]
    for x,y in reference:
        inside_a=a0<=x*sr<a1
        inside_b=b0<=y*sr<b1
        if inside_a!=inside_b:raise ValueError('Reference crosses phrase identity')
        if inside_a:
            result.extend(((x,y),(x+(a1-a0)/sr,y+(b1-b0)/sr)))
            occurrence.extend((0,1))
        else:
            result.append((x+((a1-a0)/sr if x*sr>=a1 else 0),
                           y+((b1-b0)/sr if y*sr>=b1 else 0)))
            occurrence.append(-1)
    order=np.argsort(np.asarray(result)[:,0],kind='stable')
    return a,b,np.asarray(result)[order],{'kind':'repeat_phrase',
        'teacher_source_samples':[a0,a1],'student_source_samples':[b0,b1],
        'anchor_occurrence_ids':np.asarray(occurrence)[order].tolist(),'reject_a':[],'reject_b':[]}
