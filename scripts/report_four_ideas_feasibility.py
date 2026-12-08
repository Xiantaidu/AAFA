"""Summarize ablations, discriminate confidence, and freeze selection before confirmation."""
from __future__ import annotations

# Support both direct CLI use and imports from the scripts package.
if __package__:
    from ._bootstrap import ROOT
else:
    from _bootstrap import ROOT

import argparse,json,hashlib
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone
import numpy as np
from scipy.stats import rankdata

METHODS=['baseline','bridge','acoustic','rhythm','melody','adaptive']
LABELS=dict(baseline='原对齐',bridge='仅补空缺',acoustic='局部声学重对齐',rhythm='加节奏',melody='加节奏与旋律',adaptive='按声学分调节辅助')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')

def average_by_song(rows,func):
    values=defaultdict(list)
    for row in rows:
        value=func(row)
        if value is not None:values[row['song']].append(value)
    return float(np.mean([np.mean(v) for v in values.values()])) if values else None

def aggregate(rows):
    result={}
    for method in METHODS:
        result[method]={}
        for variant in ['all']+sorted({r['variant'] for r in rows}):
            group=[r for r in rows if variant=='all' or r['variant']==variant]
            scored=[r for r in group if method in r['scores']]
            if not scored:continue
            total_correct=sum(r['scores'][method]['originally_correct'] for r in scored)
            report={key:average_by_song(scored,lambda r:r['scores'][method].get(key))
                    for key in ('hit20','hit30','hit50','coverage','mae_ms')}
            for part in ('middle','outside'):
                report[part]={key:average_by_song(scored,lambda r:r['scores'][method][part].get(key))
                              for key in ('hit20','hit30','hit50','coverage')}
            report.update({key:sum(r['scores'][method][key] for r in scored) for key in
                ('harmed_originally_correct','originally_correct','recovered_errors_or_missing','moved_existing_anchors',
                 'repaired_previously_mapped_wrong','new_mapped_anchors')})
            report['harm_fraction']=report['harmed_originally_correct']/total_correct if total_correct else None
            result[method][variant]=report
    return result

def auc(labels,values):
    labels=np.asarray(labels,bool);values=np.asarray(values,float);valid=np.isfinite(values)
    labels,values=labels[valid],values[valid]
    positives=int(labels.sum());negatives=len(labels)-positives
    if not positives or not negatives:return None
    ranks=rankdata(values)
    return float((ranks[labels].sum()-positives*(positives+1)/2)/(positives*negatives))

def confidence_report(rows):
    probes=[p for r in rows for p in r['scores'].get('confidence_probes',[])]
    result={}
    for part in ('all','affected'):
        chosen=[p for p in probes if part=='all' or p['middle']]
        if not chosen:continue
        content=np.array([p['content'] if p['content'] is not None else np.nan for p in chosen])
        position=np.array([p['position'] for p in chosen]);good=np.array([p['correct50'] for p in chosen])
        bins={'content_high':content>=.75,'position_high':position>=.72,
              'both_high':(content>=.75)&(position>=.72),
              'content_low_position_high':(content<.6)&(position>=.72),
              'content_low_position_low':(content<.6)&(position<.72),
              'content_high_position_low':(content>=.75)&(position<.72)}
        result[part]=dict(scored_mapped_anchors=len(chosen),baseline_precision=float(good.mean()),
            content_auc=auc(good,content),position_auc=auc(good,position),
            combined_auc=auc(good,np.nan_to_num(content)*position),
            groups={key:dict(anchors=int(mask.sum()),fraction=float(mask.mean()),
                            precision50=float(good[mask].mean()) if mask.any() else None,
                            false_confident=int((mask&~good).sum())) for key,mask in bins.items()})
    result['interpretation']='AUROC/precision are pooled descriptive diagnostics, not cross-validated calibration or human label accuracy.'
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--freeze',action='store_true')
    args=p.parse_args();out=args.output.resolve()
    controlled=read(out/'controlled_all_results.json');assert controlled['status']=='complete' and controlled['cases']==57
    self_dev=read(out/'self_development_results.json');assert self_dev['status']=='complete' and self_dev['cases']==16
    development=aggregate(controlled['rows']);self_summary=aggregate(self_dev['rows'])
    eligibility={}
    for method in METHODS:
        clean=development[method]['clean'];all_=development[method]['all']
        reasons=[]
        if clean['hit50']<development['baseline']['clean']['hit50']-.001-1e-12:reasons.append('clean hit50 regression over 0.1pp')
        if all_['harm_fraction']>.01+1e-12:reasons.append('over 1 percent of originally correct anchors harmed')
        eligibility[method]=dict(eligible=not reasons,reasons=reasons)
    eligible=[m for m in METHODS if eligibility[m]['eligible']]
    selected=max(eligible,key=lambda m:(development[m]['all']['hit50'],development[m]['all']['middle']['hit30'],-METHODS.index(m)))
    decision=dict(created_at=datetime.now(timezone.utc).isoformat(),selected_method=selected,
        protocol_sha256=sha(out/'protocol.json'),controlled_results_sha256=sha(out/'controlled_all_results.json'),
        self_development_results_sha256=sha(out/'self_development_results.json'),eligibility=eligibility,
        criterion='Frozen protocol: clean hit50 drop <=0.1pp; harmed fraction<=1%; maximize equal-song/condition overall hit50 then affected hit30.',
        note='Experimental feasibility selection, not production deployment; no real cross-singer timing gold.')
    if args.freeze:
        file=out/'selection.json'
        if file.exists():assert read(file)['selected_method']==selected
        else:write(file,decision)
    confidence=confidence_report(controlled['rows'])
    report=dict(controlled=development,self_development=self_summary,confidence=confidence,
        self_confidence=confidence_report(self_dev['rows']),selection=decision,methods=LABELS)
    for name,expected in (('self_confirmation',12),('real_development',8),('real_confirmation',6)):
        file=out/(name+'_results.json')
        if file.exists():
            cohort=read(file);assert cohort['status']=='complete' and cohort['cases']==expected
            report[name]=dict(cases=expected,summary=aggregate(cohort['rows']),confidence=confidence_report(cohort['rows']))
    write(out/'analysis.json',report)
    for method in METHODS:
        r=development[method]['all']
        print(json.dumps(dict(method=method,hit50=r['hit50'],affected_hit50=r['middle']['hit50'],
            moved_existing=r['moved_existing_anchors'],repaired_existing=r['repaired_previously_mapped_wrong'],
            harmed=r['harmed_originally_correct'],harm_fraction=r['harm_fraction'],**eligibility[method]),ensure_ascii=False))
    print('SELECTED',selected)
    print('CONFIDENCE',json.dumps(confidence,ensure_ascii=False))

if __name__=='__main__':main()
