"""Frozen Chinese phone-type head on existing Japanese teacher-labelled audio.

No parameter search or fine-tuning. SP is a teacher event label, not manually
verified breath/silence; classifying it is an applicability diagnostic only.
"""
from __future__ import annotations

# Support both direct CLI use and imports from the scripts package.
if __package__:
    from ._bootstrap import ROOT
else:
    from _bootstrap import ROOT

import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib,json,os
from pathlib import Path
import sys,time
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(name,'2')
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import textgrid
from aafa.inference_cli import runtime
from aafa.phone_types import phone_type,frame_targets,CLASSES


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')


def metrics(matrix):
    m=np.asarray(matrix,np.int64);tp=m.diagonal();support=m.sum(axis=1);pred=m.sum(axis=0)
    recall=np.divide(tp,support,out=np.zeros(2,float),where=support>0)
    precision=np.divide(tp,pred,out=np.zeros(2,float),where=pred>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(2,float),where=precision+recall>0)
    return dict(classes=list(CLASSES),confusion_true_by_predicted=m.tolist(),labelled_frames=int(m.sum()),
        precision=dict(zip(CLASSES,map(float,precision))),recall=dict(zip(CLASSES,map(float,recall))),
        f1=dict(zip(CLASSES,map(float,f1))),balanced_accuracy=float(recall[support>0].mean()),
        macro_f1=float(f1[support>0].mean()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True,help='held-out Japanese recording manifest')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/run/best.pt')
    p.add_argument('--exclude-recording-id',action='append',default=[],
                   help='recording ID to exclude from this audit; may be repeated')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    manifest=a.manifest.resolve(strict=True)
    checkpoint=a.checkpoint.resolve(strict=True)
    rows=[json.loads(l) for l in manifest.read_text(encoding='utf-8').splitlines() if l.strip()]
    grouped=defaultdict(list)
    excluded_ids=set(a.exclude_recording_id)
    for row in rows:
        # Exclusions are supplied by the evaluator and are not embedded in source.
        if str(row['id']) in excluded_ids:continue
        if 1.<=row['duration']<=20. and Path(row['audio']).is_file() and Path(row['textgrid']).is_file():
            grouped[row['song']].append(row)
    rank=lambda x:hashlib.sha256(('phone-generalization-audit-20261207:'+x).encode()).hexdigest()
    sources=sorted(grouped,key=rank)[:64]
    selected=[min(grouped[s],key=lambda r:rank(r['id'])) for s in sources]
    assert len(selected)==64
    records=[]
    for row in selected:
        records.append(dict(id=row['id'],recording_group=row['song'],audio=row['audio'],textgrid=row['textgrid'],
            duration=row['duration'],audio_sha256=sha(row['audio']),textgrid_sha256=sha(row['textgrid'])))
    protocol=dict(version='phone-type-japanese-transfer-audit-v1',created_at=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),checkpoint_epoch=5,side='student',
        source_manifest=str(manifest),source_manifest_sha256=sha(manifest),selected_recordings=len(selected),
        selection='One deterministic SHA256-ranked slice per source recording-group; 64 source groups; no metric-based selection.',
        label_source='Existing Japanese TIFA TextGrids, not manually checked phonetic ground truth.',
        core_metric='Known phoneme interiors, 10ms margin, argmax no rejection; includes Japanese N and cl.',
        sensitivity='Also report exclusion of N/cl, which have language/granularity differences.',
        event_metric='SP interior classification and fraction with max softmax>=.9; diagnostic, not independently checked silence false-positive rate.',
        no_training=True,no_parameter_selection=True,
        limitations=['Source-group IDs describe recordings; independent canonical song/singer grouping not established.',
            'Raw recordings may have occurred in older Japanese AAFA backbone training; current phone-type head supervision is zh.',
            'Japanese TIFA teacher agreement is not manual accuracy and cannot establish open-language generalization.',
            'No AP events encountered should be reported as no breath benchmark, not zero breath error.'],
        code_sha256={str(f):sha(f) for f in (Path(__file__),ROOT/'aafa/phone_types.py',ROOT/'aafa/robust_model.py',ROOT/'aafa/features.py')})
    write(out/'protocol.json',protocol);write(out/'manifest.json',records)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.45)
    rt=runtime(checkpoint,'cuda');assert rt.model.phone_type_head is not None
    total=np.zeros((2,2),np.int64);sensitive=np.zeros_like(total);phone_stats=defaultdict(lambda:Counter())
    event_stats=defaultdict(lambda:Counter());results=[];started=time.perf_counter()
    with torch.no_grad():
        for index,row in enumerate(records):
            features=rt.teacher(dict(path=Path(row['audio'])))
            prob=rt.model.phone_type_logits(features,'student').softmax(-1).cpu().numpy();pred=prob.argmax(axis=1)
            tg=textgrid.TextGrid.fromFile(row['textgrid']);tier=tg.getFirst('phones');assert tier is not None
            matrix=np.zeros((2,2),np.int64);matrix_ex=np.zeros_like(matrix);events={}
            for it in tier:
                selected=(features.t>=it.minTime+.01)&(features.t<it.maxTime-.01)
                if not selected.any():continue
                label=it.mark.strip();category=phone_type(label,'ja')
                if category>=0:
                    np.add.at(matrix,(np.full(selected.sum(),category),pred[selected]),1)
                    if label not in ('N','cl'):np.add.at(matrix_ex,(np.full(selected.sum(),category),pred[selected]),1)
                    phone_stats[label].update(frames=int(selected.sum()),correct=int((pred[selected]==category).sum()))
                elif label in ('SP','AP'):
                    count=dict(frames=int(selected.sum()),predicted_vowel=int((pred[selected]==0).sum()),
                        predicted_consonant=int((pred[selected]==1).sum()),
                        high_confidence_vc=int((prob[selected].max(axis=1)>=.9).sum()))
                    event_stats[label].update(count)
                    if label not in events:events[label]=Counter()
                    events[label].update(count)
            assert sha(row['audio'])==row['audio_sha256'] and sha(row['textgrid'])==row['textgrid_sha256']
            total+=matrix;sensitive+=matrix_ex
            result=dict(id=row['id'],metrics=metrics(matrix),excluding_N_cl=metrics(matrix_ex),events=events)
            results.append(result)
            if (index+1)%8==0:print(json.dumps(dict(completed=index+1,total=len(records),elapsed=round(time.perf_counter()-started,1))),flush=True)
    assert sha(checkpoint)==protocol['checkpoint_sha256']
    report=dict(status='complete',cases=len(results),total_duration_seconds=sum(r['duration'] for r in records),
        teacher_agreement=metrics(total),excluding_N_cl=metrics(sensitive),
        per_recording_macro_balanced_accuracy=float(np.mean([r['metrics']['balanced_accuracy'] for r in results])),
        per_phone={k:dict(v,recall=v['correct']/v['frames']) for k,v in sorted(phone_stats.items())},
        teacher_event_diagnostics={k:dict(v,high_confidence_fraction=v['high_confidence_vc']/v['frames']) for k,v in event_stats.items()},
        breath_benchmark_available=event_stats.get('AP',{}).get('frames',0)>0,
        rows=results,protocol_sha256=sha(out/'protocol.json'),elapsed_seconds=time.perf_counter()-started)
    for file,digest in protocol['code_sha256'].items():assert sha(file)==digest
    write(out/'results.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('rows','per_phone')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
