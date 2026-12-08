"""Read-only L3 inspection policy + replay of fixed-scene pilot reports.
No object identity binding, motion, or live scene selection. Expected labels only score results.
"""
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
VALUES = {'YES', 'NO', 'UNKNOWN'}


def visible_checks(v, keys):
    if not isinstance(v, dict) or v.get('target_visible') != 'YES':
        return None
    c = v.get('checks')
    if not isinstance(c, dict) or set(c) != set(keys) or any(not isinstance(x,str) or x not in VALUES for x in c.values()):
        return None
    return c


def assess(kind, *, body=None, cap=None, comparison=None, depth=None):
    """Returns observed-scope status, never grants motion. Does not accept expected labels."""
    defects = []
    status = 'UNKNOWN'
    criterion = 'UNKNOWN'
    if kind == 'vita500':
        checks = visible_checks(body, ('no_cap','missing_label','label_damage','shape_damage','stain'))
        # Dedicated cap observation supersedes the broad image's no_cap field.
        cap_status = 'UNKNOWN'
        if isinstance(cap, dict):
            if cap.get('orange_cap') == 'YES' and cap.get('open_mouth') == 'NO': cap_status = 'CAP_PRESENT'
            if cap.get('orange_cap') == 'NO' and cap.get('open_mouth') == 'YES': cap_status = 'CAP_MISSING'
        if cap_status == 'CAP_MISSING': defects.append('no_cap')
        if checks:
            defects.extend(k for k in ('missing_label','label_damage','shape_damage','stain') if checks[k]=='YES')
        if defects: status = 'DEFECT'
        elif checks and cap_status=='CAP_PRESENT' and all(checks[k]=='NO' for k in ('missing_label','label_damage','shape_damage','stain')) and checks['no_cap']!='YES': status='NORMAL'
        criterion=status
    elif kind in ('paper_cup','wood_cube'):
        keys = ('shape_deformation','tear_or_hole','stain') if kind=='paper_cup' else ('localized_stain','artificial_mark','shape_damage')
        checks=visible_checks(body if kind=='paper_cup' else comparison, keys)
        if checks:
            defects=[k for k in keys if checks[k]=='YES']
            status='DEFECT' if defects else ('NORMAL' if all(checks[k]=='NO' for k in keys) else 'UNKNOWN')
        criterion=status
    elif kind=='pingpong':
        # Geometry result is valid only for its registered visible region. No full normal claim.
        if isinstance(depth,dict):
            if depth.get('visible_shape')=='DENT_DETECTED':
                criterion='DENT_DETECTED'; status='DEFECT'; defects=['dent']
            elif depth.get('visible_shape')=='NO_DENT_IN_VIEW': criterion='NO_DENT_IN_VIEW'
    else:
        raise ValueError('Unsupported class: '+str(kind))
    return {'class':kind,'observed_quality':status,'criterion':criterion,'defects':defects,
            'autonomous_quality':'UNKNOWN','motion_authorized':False}


def read(path, case=None):
    p=BASE/path
    v=json.loads(p.read_text(encoding='utf-8-sig'))
    if isinstance(v,list):
        found=[r for r in v if isinstance(r,dict) and r.get('case')==case]
        if len(found)!=1: raise ValueError(f'Expected exactly one {case} in {p}')
        v=found[0]
    if not isinstance(v,dict) or (case is not None and v.get('case')!=case): raise ValueError(f'Wrong case in {p}')
    if v.get('motion_authorized') is not False or v.get('error'): raise ValueError(f'Invalid pilot result: {p}')
    return v


def self_test():
    def v(keys,**kw): return {'target_visible':'YES','checks':dict.fromkeys(keys,'NO')|kw}
    bkeys=('no_cap','missing_label','label_damage','shape_damage','stain')
    b=v(bkeys); present={'orange_cap':'YES','open_mouth':'NO'}; missing={'orange_cap':'NO','open_mouth':'YES'}
    tests=[(assess('vita500',body=b,cap=present)['observed_quality'],'NORMAL'),
           (assess('vita500',body=b,cap=missing)['observed_quality'],'DEFECT'),
           (assess('vita500',body=b)['observed_quality'],'UNKNOWN'),
           (assess('vita500',body=v(bkeys,missing_label='YES',label_damage='UNKNOWN'))['observed_quality'],'DEFECT'),
           (assess('vita500',body=v(bkeys,no_cap='YES'),cap=present)['observed_quality'],'UNKNOWN'),
           (assess('paper_cup',body=v(('shape_deformation','tear_or_hole','stain'),shape_deformation='YES'))['observed_quality'],'DEFECT'),
           (assess('wood_cube',comparison=v(('localized_stain','artificial_mark','shape_damage'),artificial_mark='YES'))['observed_quality'],'DEFECT'),
           (assess('pingpong',depth={'visible_shape':'NO_DENT_IN_VIEW'})['observed_quality'],'UNKNOWN'),
           (assess('pingpong',depth={'visible_shape':'DENT_DETECTED'})['observed_quality'],'DEFECT'),
           (assess('wood_cube',comparison={'target_visible':'NO'})['observed_quality'],'UNKNOWN')]
    for a,b in tests: assert a==b,(a,b)
    assert all(assess(k)['motion_authorized'] is False for k in ('vita500','paper_cup','wood_cube','pingpong'))
    print(f'{len(tests)} policy tests + motion invariant passed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test: self_test(); return 0
    out=BASE/'quality_gate_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    rows=[]
    def run(case,kind,expected,files,fn):
        try: r=fn()
        except Exception as e: r=assess(kind); r['error']=str(e)
        r.update(case=case,expected_criterion_for_evaluation_only=expected,criterion_match=r['criterion']==expected,
                 evidence_files=[str(x) for x in files],scope='fixed-scene pilot replay; not autonomous')
        rows.append(r); print('[RESULT]',json.dumps(r,ensure_ascii=False),flush=True)
    def report(folder,case): return read(folder+'/report.json',case)
    n='closeup_runs/20261126_122939_normal'; d='closeup_runs/20261126_123000_no_cap'
    nc='cap_runs/20261126_123405_032879_normal'; dc='cap_runs/20261126_123418_358651_no_cap'
    for case,a,b,expected in [('normal',n,nc,'NORMAL'),('no_cap',d,dc,'DEFECT')]:
        run(case,'vita500',expected,[a+'/report.json',b+'/report.json'],lambda a=a,b=b,case=case:assess('vita500',body=report(a,case).get('vlm'),cap=report(b,case).get('vlm')))
    label='closeup_runs/20261125_175816_missing_label/closeup.png'
    def label_check():
        from l3_quality_probe import inspect_crop
        print('[VLM] missing_label: one request on saved image',flush=True)
        raw,parsed,_,_,elapsed=inspect_crop(BASE/label,'vita500',os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435'))
        (out/'label_raw.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
        r=assess('vita500',body=parsed);r.update(vlm=parsed,vlm_s=round(elapsed,3));return r
    run('missing_label','vita500','DEFECT',[label],label_check)
    for case,folder,expected in [('normal_cup','remaining_quality_runs/20261126_123820_819010_normal_cup','NORMAL'),('dented_cup','remaining_quality_runs/20261126_123833_415683_dented_cup','DEFECT')]:
        run(case,'paper_cup',expected,[folder+'/report.json'],lambda folder=folder,case=case:assess('paper_cup',body=report(folder,case).get('vlm')))
    cube='cube_compare_runs/20261126_125137_799895/report.json'
    for case,expected in [('normal_cube','NORMAL'),('stained_cube','DEFECT')]:
        run(case,'wood_cube',expected,[cube],lambda case=case:assess('wood_cube',comparison=read(cube,case).get('vlm')))
    ball='ball_depth_runs/20261126_125534_594887/report.json'
    for case,expected in [('normal_test','NO_DENT_IN_VIEW'),('dented_test','DENT_DETECTED')]:
        run(case,'pingpong',expected,[ball],lambda case=case:assess('pingpong',depth=read(ball,case)))
    summary={'scope':'fixed-scene replay; one new label request; no motion; normal self-controls included','matched_criteria':sum(r['criterion_match'] for r in rows),'total':len(rows),'errors':sum('error' in r for r in rows),'results':rows}
    (out/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[SUMMARY]',json.dumps({k:v for k,v in summary.items() if k!='results'},ensure_ascii=False),flush=True);print('[SAVED]',out,flush=True)
    return int(summary['errors']>0)

