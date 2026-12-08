"""Collect completed candidate experiments without ranking by coverage alone."""

# Support both direct CLI use and imports from the scripts package.
if __package__:
    from ._bootstrap import ROOT
else:
    from _bootstrap import ROOT

from pathlib import Path
import json

def main():
    directories=sorted((ROOT/'outputs').glob('alignment_search_devA*20261207'))
    comparisons=[];pending=[]
    for folder in directories:
        path=folder/'summary.json'
        if not path.exists():
            cases=folder/'cases.json'
            pending.append({'directory':str(folder),'completed_cases':len(json.loads(cases.read_text()))//2 if cases.exists() else 0})
            continue
        data=json.loads(path.read_text(encoding='utf-8'))
        for method in ('baseline','bounded_recovery'):
            row={'directory':str(folder),'method':method,'boundary_weight':data['boundary_weight'],
                 'window':data['settings']['window_seconds'],'step':data['settings']['window_step_seconds'],
                 'checkpoint_sha256':data['checkpoint_sha256'],'songs':data['songs']}
            for condition,values in data['summary'].items():row[condition]=values[method]
            comparisons.append(row)
    if comparisons:
        assert len({r['checkpoint_sha256'] for r in comparisons})==1
        assert len({tuple(r['songs']) for r in comparisons})==1
    result={'comparisons':comparisons,'pending':pending,
            'policy':'Select coverage/teacher-hit improvements subject to controlled missing/extra-material false-fill; no test selection.'}
    output=ROOT/'outputs/alignment_search_v1_20261206/development_comparison.json'
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
