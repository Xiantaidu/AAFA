"""Create a reproducible hour of AAFA V/C TextGrids with separate TIFA references.

No training. Reference tiers never enter prediction. Original files are read only.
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
import csv,hashlib,json,math,os,re,shutil,time,zipfile
from pathlib import Path
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(name,'2')
import numpy as np
import soundfile as sf
import textgrid
import torch
from aafa.inference_cli import runtime
from aafa.phone_types import CLASSES,phone_type

SEED='aafa-phone-review-one-hour-20261207-v1'
DEFAULT_SOURCE=Path(os.environ.get('AAFA_SLICED_AUDIO_DIR',ROOT/'dataset'/'sliced'))


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    temp.replace(path)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def rank(identity):return hashlib.sha256((SEED+':'+identity).encode()).hexdigest()


def runs(edges,labels):
    if len(edges)!=len(labels)+1 or not np.all(np.diff(edges)>0):raise ValueError('Invalid frame edges')
    start=0;result=[]
    for i in range(1,len(labels)+1):
        if i==len(labels) or labels[i]!=labels[start]:
            result.append([float(edges[start]),float(edges[i]),str(labels[start])]);start=i
    return result


def normalized_reference(path,duration):
    """Cover complete clock, preserving source events and unlabelled gaps."""
    if path is None:return None,None
    tg=textgrid.TextGrid.fromFile(str(path));tier=tg.getFirst('phones')
    if tier is None:raise ValueError('Missing phones tier: '+str(path))
    if abs(tg.maxTime-duration)>.08:raise ValueError('Reference/audio duration differs')
    phones=[];cursor=0.
    for item in tier:
        lo,hi=max(0.,float(item.minTime)),min(duration,float(item.maxTime))
        if hi<=lo:continue
        if lo<cursor-1e-7:raise ValueError('Overlapping reference phones')
        lo=max(cursor,lo)
        if lo>cursor:phones.append([cursor,lo,'unknown_unlabelled'])
        label=item.mark.strip() or 'unknown_unlabelled'
        phones.append([lo,hi,label]);cursor=hi
    if cursor<duration:phones.append([cursor,duration,'unknown_unlabelled'])
    vc=[]
    for lo,hi,label in phones:
        category=phone_type(label,'ja')
        mapped=CLASSES[category] if category>=0 else (label if label in ('SP','AP','EP','GS') else 'unknown_unlabelled')
        if vc and mapped==vc[-1][2] and abs(vc[-1][1]-lo)<1e-8:vc[-1][1]=hi
        else:vc.append([lo,hi,mapped])
    return phones,vc


def measure(probabilities,times,phones):
    matrix=np.zeros((2,2),np.int64);events=defaultdict(Counter);label_stats=defaultdict(Counter)
    if phones is None:return dict(matrix=matrix.tolist(),events={},per_phone={})
    prediction=probabilities.argmax(axis=1)
    for lo,hi,label in phones:
        selected=(times>=lo+.01)&(times<hi-.01)
        if not selected.any():continue
        category=phone_type(label,'ja')
        if category>=0:
            np.add.at(matrix,(np.full(selected.sum(),category),prediction[selected]),1)
            label_stats[label].update(frames=int(selected.sum()),correct=int((prediction[selected]==category).sum()))
        elif label in ('SP','AP'):
            events[label].update(frames=int(selected.sum()),predicted_vowel=int((prediction[selected]==0).sum()),
                predicted_consonant=int((prediction[selected]==1).sum()),
                high_confidence_vc=int((probabilities[selected].max(axis=1)>=.9).sum()))
    return dict(matrix=matrix.tolist(),events={k:dict(v) for k,v in events.items()},
                per_phone={k:dict(v) for k,v in label_stats.items()})


def scores(matrix):
    m=np.asarray(matrix,np.int64);n=m.sum();tp=m.diagonal();supports=m.sum(axis=1);pred=m.sum(axis=0)
    recall=np.divide(tp,supports,out=np.zeros(2,float),where=supports>0)
    precision=np.divide(tp,pred,out=np.zeros(2,float),where=pred>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(2,float),where=precision+recall>0)
    return dict(classes=list(CLASSES),labelled_frames=int(n),confusion_true_by_predicted=m.tolist(),
        accuracy=float(tp.sum()/n) if n else None,
        precision=dict(zip(CLASSES,map(float,precision))),recall=dict(zip(CLASSES,map(float,recall))),
        f1=dict(zip(CLASSES,map(float,f1))),balanced_accuracy=float(recall[supports>0].mean()) if n else None)


def prepare(out,source,hours):
    sample_file=out/'manifest.json'
    if sample_file.exists():return read(sample_file)
    # Enumerate names first, without selecting according to alignment labels or scores.
    import subprocess
    listed=subprocess.run(['rg','--files',str(source/'slices'),'-g','*.flac','-g','*.wav'],
        check=True,capture_output=True,text=True,encoding='utf-8').stdout.splitlines()
    groups=defaultdict(list)
    for filename in listed:
        path=Path(filename);relative=path.relative_to(source/'slices')
        match=re.search(r'_dur([0-9.]+)s$',path.stem)
        if match and not 1.<=float(match.group(1))<=20.:continue
        groups[relative.parts[0]].append(path)
    prior=ROOT/'outputs/phone_generalization_audit_v1_20261207/manifest.json'
    excluded={r['recording_group'] for r in read(prior)} if prior.exists() else set()
    chosen=[];elapsed=0.;seen_audio=set();seen_source=set();rejected=[]
    for group in sorted(groups,key=rank):
        if group in excluded:continue
        metadata=source/'jsons'/(group+'.json')
        data=read(metadata) if metadata.exists() else {}
        original=data.get('source',{})
        source_key=original.get('md5') or group
        if source_key in seen_source:continue
        selected=None
        for file in sorted(groups[group],key=lambda p:rank(p.name)):
            try:
                info=sf.info(file)
                if not 1.<=info.duration<=20.:continue
                digest=sha(file)
                if digest in seen_audio:continue
                stem=re.sub(r'_dur[0-9.]+s$','',file.stem)
                reference=source.parent/'annotations'/group/(stem+'.TextGrid')
                # Keep references only when their clock is compatible. A missing
                # or invalid teacher grid never excludes an audio sample.
                ref_error=None
                if reference.exists():
                    try:normalized_reference(reference,info.duration)
                    except Exception as error:ref_error=repr(error);reference=None
                else:reference=None
                index=len(chosen)+1;identifier=f'{index:04d}_{rank(group+"/"+file.name)[:10]}'
                chunk_match=re.search(r'_chunk([0-9]+)_off([0-9.]+)s',stem)
                selected=dict(id=identifier,index=index,source_group=group,audio=str(file.resolve()),
                    audio_sha256=digest,audio_frames=info.frames,sample_rate=info.samplerate,channels=info.channels,
                    duration=info.duration,original_recording=original,
                    source_metadata=str(metadata) if metadata.exists() else None,
                    source_metadata_sha256=sha(metadata) if metadata.exists() else None,
                    original_offset_seconds=float(chunk_match.group(2)) if chunk_match else None,
                    reference=str(reference) if reference else None,reference_sha256=sha(reference) if reference else None,
                    reference_problem=ref_error,
                    clip_basename=identifier+file.suffix.lower())
                seen_source.add(source_key);seen_audio.add(digest)
                break
            except Exception as error:rejected.append(dict(audio=str(file),error=repr(error)))
        if selected is not None:
            chosen.append(selected);elapsed+=selected['duration']
        if elapsed>=hours*3600:break
    if elapsed<hours*3600:raise RuntimeError('Not enough valid unique recording groups')
    write(sample_file,chosen)
    write(out/'selection.json',dict(seed=SEED,source=str(source),target_hours=hours,actual_seconds=elapsed,
        clips=len(chosen),source_groups=len({x['source_group'] for x in chosen}),
        policy='SHA256-seeded group order and slice order, one slice per original source MD5/group; all eligible slices, no teacher-score screening; complete clips until target duration reached.',
        excluded_previous_audit_groups=sorted(excluded),prior_audit_manifest_sha256=sha(prior) if prior.exists() else None,
        with_reference=sum(x['reference'] is not None for x in chosen),candidates=len(listed),rejected_files=rejected,
        source_groups_are_not_verified_distinct_songs_or_singers=True))
    print('SELECTED '+json.dumps(dict(clips=len(chosen),seconds=elapsed,with_reference=sum(x['reference'] is not None for x in chosen))),flush=True)
    return chosen


@torch.no_grad()
def predict(rt,audio,duration):
    starts=[0.]
    while starts[-1]+10.<duration:starts.append(starts[-1]+8.)
    times=[];values=[]
    for i,start in enumerate(starts):
        end=min(duration,start+10.)
        lo=0. if i==0 else (starts[i-1]+start+10.)/2
        hi=duration if i+1==len(starts) else (start+10.+starts[i+1])/2
        features=rt.teacher(dict(path=audio,crop=(start,end)))
        t=features.t+start;owned=(t>=lo)&(t<hi)
        probs=rt.model.phone_type_logits(features,'student').softmax(-1).cpu().numpy()
        times.extend(t[owned]);values.extend(probs[owned])
    t=np.asarray(times,float);p=np.asarray(values,float)
    if len(t)<2 or not np.all(np.diff(t)>0) or not np.isfinite(p).all():raise ValueError('Invalid predictions')
    return t,p


def export_one(rt,row,out,protocol_hash):
    folder=out/'clips';folder.mkdir(exist_ok=True)
    audio=Path(row['audio']);basename=row['id'];destination=folder/row['clip_basename']
    if destination.exists():assert sha(destination)==row['audio_sha256']
    else:shutil.copyfile(audio,destination)
    duration=row['duration'];times,prob=predict(rt,audio,duration)
    edges=np.r_[0.,(times[:-1]+times[1:])/2,duration]
    raw=np.asarray(CLASSES)[prob.argmax(axis=1)]
    wave,sr=sf.read(audio,dtype='float32',always_2d=True)
    if not np.isfinite(wave).all():raise ValueError('Nonfinite audio')
    power=np.mean(wave.astype(np.float64)**2,axis=1);cumulative=np.r_[0.,np.cumsum(power)]
    left=np.maximum(0,np.rint((times-.02)*sr).astype(int));right=np.minimum(len(wave),np.rint((times+.02)*sr).astype(int))
    rms=np.sqrt((cumulative[right]-cumulative[left])/np.maximum(1,right-left))
    energy_floor=max(1e-5,float(np.percentile(rms,95))*.01)
    review=raw.astype(object).copy();review[prob.max(axis=1)<.6]='unknown_low_confidence';review[rms<energy_floor]='unknown_low_energy'
    phones,reference=normalized_reference(row['reference'],duration)
    tiers=dict(AAFA_raw_vc=runs(edges,raw),AAFA_review_vc=runs(edges,review))
    if reference is not None:tiers.update(TIFA_vc_reference=reference,TIFA_phones_reference=phones)
    # Empty annotation tier is for human corrections only; no automatic approval.
    tiers['human_review']=[[0.,duration,'']]
    tg=textgrid.TextGrid(minTime=0.,maxTime=duration)
    for name,items in tiers.items():
        tier=textgrid.IntervalTier(name=name,minTime=0.,maxTime=duration)
        for lo,hi,label in items:tier.add(lo,hi,label)
        tg.append(tier)
    grid=folder/(basename+'.TextGrid');tg.write(str(grid))
    check=textgrid.TextGrid.fromFile(str(grid))
    assert abs(check.maxTime-duration)<1e-5 and len(check.tiers)==len(tiers)
    for tier in check:
        assert abs(tier[0].minTime)<1e-7 and abs(tier[-1].maxTime-duration)<1e-5
        for i,interval in enumerate(tier):
            assert interval.maxTime>interval.minTime
            if i:assert abs(interval.minTime-tier[i-1].maxTime)<1e-6
    csv_path=folder/(basename+'.scores.csv')
    with csv_path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['time_seconds','p_vowel','p_consonant','rms_40ms','review_label'])
        w.writerows(zip(times,prob[:,0],prob[:,1],rms,review))
    metrics=measure(prob,times,phones)
    unknown=float(np.diff(edges)[np.char.startswith(review.astype(str),'unknown')].sum())
    assert sha(audio)==row['audio_sha256'] and sha(destination)==row['audio_sha256']
    if row['reference']:assert sha(row['reference'])==row['reference_sha256']
    record=dict(id=basename,duration=duration,source_group=row['source_group'],reference_available=phones is not None,
        audio='clips/'+destination.name,textgrid='clips/'+grid.name,scores_csv='clips/'+csv_path.name,
        protocol_sha256=protocol_hash,audio_sha256=row['audio_sha256'],textgrid_sha256=sha(grid),scores_sha256=sha(csv_path),
        reference_sha256=row['reference_sha256'],interval_counts={k:len(v) for k,v in tiers.items()},
        review_unknown_seconds=unknown,review_energy_floor=energy_floor,metrics=metrics,
        uncalibrated_score=True,human_confirmed=False)
    write(folder/(basename+'.result.json'),record)
    # Compact bars and waveform for the local review page; not training labels.
    block=max(1,math.ceil(len(wave)/1000));mono=np.mean(wave,axis=1);envelope=[]
    for i in range(0,len(mono),block):
        segment=mono[i:i+block];envelope.append([float(segment.min()),float(segment.max())])
    write(folder/(basename+'.view.json'),dict(duration=duration,tiers=tiers,envelope=envelope))
    return record


def aggregate(rows):
    matrix=np.zeros((2,2),np.int64);per_phone=defaultdict(Counter);events=defaultdict(Counter)
    for row in rows:
        matrix+=np.asarray(row['metrics']['matrix'])
        for k,v in row['metrics']['per_phone'].items():per_phone[k].update(v)
        for k,v in row['metrics']['events'].items():events[k].update(v)
    return dict(status='complete',clips=len(rows),total_seconds=sum(x['duration'] for x in rows),
        clips_with_tifa_reference=sum(x['reference_available'] for x in rows),
        reference_seconds=sum(x['duration'] for x in rows if x['reference_available']),
        teacher_agreement=scores(matrix),
        review_unknown_seconds=sum(x['review_unknown_seconds'] for x in rows),
        per_phone={k:dict(v,recall=v['correct']/v['frames']) for k,v in sorted(per_phone.items())},
        event_diagnostics={k:dict(v,high_confidence_fraction=v['high_confidence_vc']/v['frames']) for k,v in events.items()},
        interpretation='TIFA teacher agreement, not manually verified phonetic accuracy; SP/AP events keep their teacher meaning; missing references excluded from metrics, not from review package.')


def finish(out,rows):
    summary=aggregate(rows);write(out/'summary.json',summary)
    manifest={r['id']:r for r in read(out/'manifest.json')}
    reviews=[]
    for row in rows:
        metric=scores(row['metrics']['matrix']);source=manifest[row['id']]
        reviews.append(dict(row,id=row['id'],source=source['audio'],name=source['source_group'],
            offset=source['original_offset_seconds'],teacher_agreement=metric))
    # Normal sample order remains fixed; optional disagreement sorting is user controlled.
    write(out/'review_index.json',reviews)
    views={row['id']:read(out/'clips'/(row['id']+'.view.json')) for row in rows}
    (out/'review_data.js').write_text('const AAFA_REVIEW_INDEX='+json.dumps(reviews,ensure_ascii=False)+';\n'
        +'const AAFA_REVIEW_VIEWS='+json.dumps(views,ensure_ascii=False)+';\n',encoding='utf-8')
    shutil.copyfile(Path(__file__),out/'export_script.py')
    (out/'README.txt').write_text('AAFA vowel/consonant prediction review — 1 hour\n\n'
        'Open review.html to select clips, listen, view intervals and download TextGrids.\n'
        'In clips/, each audio and same-basename TextGrid form a Praat pair. All times are slice-relative.\n'
        'AAFA_raw_vc: unchanged two-class predictions, including non-phonation. NOT reliable speech detection.\n'
        'AAFA_review_vc: same predictions; max probability <0.60 or low channel RMS becomes unknown. Heuristic only.\n'
        'TIFA_vc_reference and TIFA_phones_reference: existing TIFA reference in distinct tiers, never inference input.\n'
        'human_review: blank for manual notes; no clip is pre-approved.\n'
        'SP/AP keep original teacher labels; no claim that these are manually verified silence/breath.\n'
        'Frame hop about20ms; boundaries placed at adjacent frame-center midpoints, no exact phone-boundary claim.\n'
        'One source recording per group/MD5; groups do not establish independent song or singer identities.\n'
        'Do not use these predictions as TIFA training annotations. No model was trained by this run.\n',encoding='utf-8')
    report=out/'review.html'
    report.write_text(REVIEW_HTML.replace('__SUMMARY__',json.dumps(summary,ensure_ascii=False).replace('</','<\\/')),
                      encoding='utf-8')
    # Complete portable review package, preserving original audio encodings.
    archive=out/'vowel_consonant_1hour_review.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path!=archive and path.suffix not in ('.tmp', '.zip'):
                z.write(path,path.relative_to(out))
    write(out/'delivery.json',dict(status='complete',archive=str(archive),archive_sha256=sha(archive),
        archive_bytes=archive.stat().st_size,textgrids=len(rows),copied_audio=len(rows),summary_sha256=sha(out/'summary.json')))
    print('COMPLETE '+json.dumps({k:v for k,v in summary.items() if k!='per_phone'},ensure_ascii=False),flush=True)


REVIEW_HTML='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AAFA 一小时元音／辅音预测复核</title><style>body{font:16px/1.6 "Microsoft YaHei",sans-serif;color:#21312a;background:#f6f8f6;margin:0}main{max-width:1180px;margin:auto;padding:25px 20px}h1{font-size:28px}.card{background:white;border:1px solid #dce6df;padding:16px;border-radius:10px;margin:16px 0}.note{color:#56685d}audio{width:100%}select,input{box-sizing:border-box;max-width:100%;padding:9px;font:inherit}select{width:100%}a{color:#235d83}canvas{width:100%;height:285px;background:#fff;touch-action:manipulation}button{padding:7px 12px;margin:4px;cursor:pointer}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:8px;border-bottom:1px solid #dce6df;text-align:left}#source{overflow-wrap:anywhere}.badge{display:inline-block;padding:3px 8px;background:#e9f2ec;margin-right:5px}#links a{margin-right:15px}.legend span{margin-right:15px}textarea{width:100%;box-sizing:border-box;height:70px}.controls{display:flex;flex-wrap:wrap;gap:10px}</style>
<main><p class="note">当前第5轮 AAFA 中文元辅音头 · 日语迁移诊断 · 无训练</p><h1>约1小时元音／辅音预测与 TIFA 对照</h1>
<div id="summary" class="card"></div><p class="note">这是待人工复核的模型预测。原始二分类会把静音／气息也硬分成元音或辅音；复核层的unknown只是固定阈值启发，不代表它已会识别非发音。TIFA对照是教师标注，不是人工真值；图层严格区分。</p>
<div class="card"><div class="controls"><input id="search" placeholder="搜索来源名或编号"><label><input id="sort" type="checkbox">按 TIFA 分歧从大到小排</label><span id="count"></span></div>
<select id="select" aria-label="选择音频"></select><p id="source"></p><audio id="player" controls preload="metadata"></audio>
<div class="legend"><span style="color:#268a59">■ vowel 元音</span><span style="color:#c16b2b">■ consonant 辅音</span><span style="color:#7a8590">■ unknown / SP / AP</span></div>
<canvas id="plot" aria-label="波形与分层标签，点击跳转试听"></canvas><p class="note">点击图中时间位置试听；鼠标移入显示标签及时间。</p><div id="hover"></div><p id="links"></p>
<details><summary>当前片段逐区间表</summary><div id="intervals" class="scroll"></div></details>
<label>人工备注（初始为空，只保存在本机浏览器）<textarea id="note"></textarea></label><button id="export">导出本机复核备注 JSON</button></div>
<p><a href="manifest.json">固定抽样清单</a> · <a href="selection.json">抽样规则</a> · <a href="summary.json">指标统计</a> · <a href="protocol.json">模型与处理配置</a> · <a href="README.txt">图层说明</a></p>
<p class="note">TIFA指标只计已知发音内部，10ms边缘不计；未参考片段保持在试听包中。约20ms特征网格，图上边界不是人工测量。所有结果不得自动写回训练标签。</p></main>
<script src="review_data.js"></script><script>const summary=__SUMMARY__;let index=[],current=null,view=null,filtered=[];const $=s=>document.getElementById(s),p=$('player'),can=$('plot');
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=x=>x===null?'—':(x*100).toFixed(2)+'%';const m=summary.teacher_agreement;
$('summary').innerHTML='<b>'+summary.clips+'条 · '+(summary.total_seconds/60).toFixed(2)+'分钟</b>，其中 '+summary.clips_with_tifa_reference+'条有原 TIFA 对照。<br>已知音素内部 TIFA 一致度：元音召回 '+pct(m.recall.vowel)+'，辅音召回 '+pct(m.recall.consonant)+'，辅音精度 '+pct(m.precision.consonant)+'。这些分数不含非发音区间。';
function color(s){return s==='vowel'?'#50ad79':s==='consonant'?'#df9a59':s==='SP'?'#c3ccd4':s==='AP'?'#bba2cd':'#d8dde1'}
function draw(){if(!view)return;const w=can.clientWidth,dpr=devicePixelRatio||1;can.width=w*dpr;can.height=285*dpr;const c=can.getContext('2d');c.scale(dpr,dpr);c.clearRect(0,0,w,285);const left=w<550?82:145,right=w-10,span=right-left;const y0=25,amp=22;let peak=Math.max(.01,...view.envelope.flat().map(Math.abs));c.strokeStyle='#385d49';c.beginPath();view.envelope.forEach((v,i)=>{let x=left+span*i/view.envelope.length;c.moveTo(x,y0-v[0]/peak*amp);c.lineTo(x,y0-v[1]/peak*amp)});c.stroke();c.font='11px sans-serif';c.fillStyle='#33483a';c.fillText('波形',2,27);const names=Object.keys(view.tiers).filter(x=>x!=='human_review');names.forEach((name,i)=>{let y=66+i*43;c.fillStyle='#253a2d';c.fillText(name.replace('_reference','').replace('AAFA_','').replace('TIFA_','TIFA '),2,y+16);view.tiers[name].forEach(r=>{let x=left+span*r[0]/view.duration,ww=span*(r[1]-r[0])/view.duration;c.fillStyle=name==='TIFA_phones_reference'?'#e7eee9':color(r[2]);c.fillRect(x,y,Math.max(.4,ww),27);if(ww>19){c.fillStyle='#23392c';c.fillText(r[2],x+2,y+17,ww-2)}})});c.fillStyle='#344b3d';for(let i=0;i<6;i++){let x=left+span*i/5;c.fillText((view.duration*i/5).toFixed(2)+'s',Math.min(w-43,x),263)}const x=left+span*p.currentTime/view.duration;c.strokeStyle='#b73532';c.beginPath();c.moveTo(x,0);c.lineTo(x,244);c.stroke();can.dataset.left=left;can.dataset.right=right;}
async function select(id){current=index.find(x=>x.id===id);if(!current)return;p.pause();$('note').value=localStorage.getItem('aafa-review-'+id)||'';view=null;$('source').textContent=current.name+' | '+current.duration.toFixed(2)+'秒 | 原始切片 '+current.source+(current.offset===null?'':' | 源录音偏移 '+current.offset+'秒');$('links').innerHTML='<a href="'+esc(current.textgrid)+'">TextGrid</a><a href="'+esc(current.audio)+'">原音频</a><a href="'+esc(current.scores_csv)+'">逐帧分数CSV</a>';p.src=current.audio;view=AAFA_REVIEW_VIEWS[id];draw();let rows='';for(const name of Object.keys(view.tiers)){if(name==='human_review')continue;for(const r of view.tiers[name])rows+='<tr><td>'+esc(name)+'</td><td>'+r[0].toFixed(4)+'</td><td>'+r[1].toFixed(4)+'</td><td>'+esc(r[2])+'</td></tr>'}$('intervals').innerHTML='<table><tr><th>层</th><th>起点</th><th>终点</th><th>标记</th></tr>'+rows+'</table>';}
function filter(){const q=$('search').value.toLowerCase();filtered=index.filter(x=>(x.id+' '+x.name).toLowerCase().includes(q));if($('sort').checked)filtered.sort((a,b)=>(a.teacher_agreement.balanced_accuracy??2)-(b.teacher_agreement.balanced_accuracy??2));$('count').textContent=filtered.length+'条';$('select').innerHTML=filtered.map(x=>'<option value="'+esc(x.id)+'">'+esc(x.id+' · '+x.name+' · '+x.duration.toFixed(2)+'s')+'</option>').join('');if(filtered.length){if(current&&filtered.some(x=>x.id===current.id))$('select').value=current.id;else select(filtered[0].id)}}
$('select').onchange=()=>select($('select').value);$('search').oninput=filter;$('sort').onchange=filter;
p.addEventListener('timeupdate',draw);window.addEventListener('resize',draw);can.onclick=e=>{if(!view)return;let x=e.clientX-can.getBoundingClientRect().left;p.currentTime=Math.max(0,Math.min(1,(x-Number(can.dataset.left))/(Number(can.dataset.right)-Number(can.dataset.left))))*view.duration;p.play().catch(()=>{})};can.onmousemove=e=>{if(!view)return;const t=(e.clientX-can.getBoundingClientRect().left-Number(can.dataset.left))/(Number(can.dataset.right)-Number(can.dataset.left))*view.duration;if(t<0||t>view.duration)return;$('hover').textContent=t.toFixed(3)+'秒 · '+Object.entries(view.tiers).filter(([n])=>n!=='human_review').map(([n,rs])=>n+': '+(rs.find(r=>r[0]<=t&&r[1]>t)?.[2]||'')).join(' | ')};
$('note').oninput=()=>{if(current)localStorage.setItem('aafa-review-'+current.id,$('note').value)};$('export').onclick=()=>{let notes=index.map(x=>({id:x.id,source:x.source,note:localStorage.getItem('aafa-review-'+x.id)||''})).filter(x=>x.note);let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({notes,human_confirmed:false},null,2)],{type:'application/json'}));a.download='human_review_notes.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
index=AAFA_REVIEW_INDEX;filter();</script></html>'''


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--hours',type=float,default=1.);a=p.parse_args()
    if not math.isfinite(a.hours) or not 0<a.hours<=8:p.error('hours must be in (0,8]')
    out=a.output.resolve();out.mkdir(exist_ok=True,parents=True)
    selected=prepare(out,a.source.resolve(),a.hours)
    checkpoint=ROOT/'outputs/run/best.pt'
    config=dict(version='phone-one-hour-review-v1',checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
        epoch=5,side='student',classes=list(CLASSES),window_seconds=10.,window_step_seconds=8.,
        overlap_ownership='midpoint, count every frame once',main_prediction='raw conditional two-class argmax, no smoothing',
        review_layer='max probability<0.6 or channel RMS < max(1e-5, 1% percentile95 RMS): unknown; same rules for every clip',
        frame_boundary='adjacent frame center midpoint; no invented phonetic boundaries',
        reference='Existing TIFA phones, never input to inference; missing references remain unscored',
        sampling_manifest_sha256=sha(out/'manifest.json'),no_training=True,
        code_sha256={str(f):sha(f) for f in (Path(__file__),ROOT/'aafa/robust_model.py',ROOT/'aafa/features.py',ROOT/'aafa/phone_types.py')})
    if (out/'protocol.json').exists():assert read(out/'protocol.json')==config,'Resume configuration changed'
    else:write(out/'protocol.json',config)
    started=time.perf_counter();write(out/'progress.json',dict(status='running',completed=0,total=len(selected)))
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.5)
    rt=runtime(checkpoint,'cuda');assert rt.model.phone_type_head is not None
    rows=[]
    for index,row in enumerate(selected):
        result=out/'clips'/(row['id']+'.result.json')
        if result.exists():
            item=read(result);assert item['protocol_sha256']==sha(out/'protocol.json')
        else:item=export_one(rt,row,out,sha(out/'protocol.json'))
        rows.append(item)
        if (index+1)%10==0 or index+1==len(selected):
            progress=dict(status='running',completed=index+1,total=len(selected),processed_seconds=sum(x['duration'] for x in rows),
                elapsed_seconds=time.perf_counter()-started)
            write(out/'progress.json',progress);print(json.dumps(progress),flush=True)
    for file,digest in config['code_sha256'].items():assert sha(file)==digest,file
    assert sha(checkpoint)==config['checkpoint_sha256']
    write(out/'progress.json',dict(status='complete',completed=len(rows),total=len(selected),elapsed_seconds=time.perf_counter()-started))
    finish(out,rows)


if __name__=='__main__':main()
