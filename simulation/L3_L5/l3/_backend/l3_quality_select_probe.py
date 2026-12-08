"""Read-only L3 single-command selection on a saved mixed-scene quality report.
Limited Korean grammar for vita500 only. Not an execution plan or live tracker.
"""
import argparse
import json
import math
import re
from pathlib import Path
from datetime import datetime
from l3_quality_gate_v1 import assess

BASE = Path(__file__).resolve().parent
DEFAULT = 'mixed_quality_runs/20261126_145943_454048/report.json'
PATTERN = re.compile(r'(?:(정상(?:품)?|불량(?:품)?)\s*)?(?:비타\s*500|vita500)\s*(?:한\s*병|한\s*개|하나|1\s*(?:병|개))?\s*(?:을|를)?\s*(왼쪽|좌측|오른쪽|우측)\s*(?:박스|상자)(?:에|로|으로)\s*(?:옮겨|넣어|보내|이동해)\s*(?:줘|주세요|주십시오)?[.!]?')


def parse(command):
    m = PATTERN.fullmatch(command.strip().lower())
    if not m:
        return None
    quality, box = m.groups()
    return {'class':'vita500','quantity':1,'quality_filter':('ANY' if not quality else 'NORMAL' if quality.startswith('정상') else 'DEFECT'), 'box':'left' if box in ('왼쪽','좌측') else 'right'}


def validate(report):
    if not isinstance(report,dict) or report.get('motion_authorized') is not False or report.get('errors') != 0:
        raise ValueError('Report not a successful read-only observation')
    rows=report.get('objects')
    if not isinstance(rows,list) or len(rows)!=2:
        raise ValueError('Expected two bottle observations')
    source=report.get('source_run')
    if not isinstance(source,str) or not source:
        raise ValueError('Missing source run')
    ids=set(); result=[]
    for o in rows:
        oid=o.get('object_id'); b=o.get('bbox_xyxy'); c=o.get('confidence')
        if (not isinstance(oid,str) or not re.fullmatch(r'vita500_[12]',oid) or oid in ids or o.get('class')!='vita500' or o.get('frame_id')!='overview' or o.get('source_run')!=source or o.get('clipped') is not False or o.get('motion_authorized') is not False or o.get('graspable') is not False or o.get('autonomous_quality')!='UNKNOWN'):
            raise ValueError('Invalid identity or observation scope')
        if not isinstance(c,(float,int)) or isinstance(c,bool) or not math.isfinite(c) or not .5<=c<=1 or not isinstance(b,list) or len(b)!=4 or not all(type(x) in (int,float) and math.isfinite(x) for x in b) or not (0<=b[0]<b[2]<=640 and 0<=b[1]<b[3]<=480):
            raise ValueError('Invalid confidence or bbox')
        if o.get('body_error') or o.get('cap_error'):
            raise ValueError('Inspection error')
        v=assess('vita500',body=o.get('body_vlm'),cap=o.get('cap_vlm'))
        if o.get('quality')!=v['observed_quality'] or o.get('observed_quality')!=v['observed_quality'] or o.get('defects')!=v['defects']:
            raise ValueError('Inconsistent evidence and reported quality')
        ids.add(oid); result.append({'object_id':oid,'quality':v['observed_quality'],'defects':v['defects'],'bbox_xyxy':b})
    a,b=[o['bbox_xyxy'] for o in result]
    if min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1]):
        raise ValueError('Ambiguous overlapping observations')
    return result


def select(command,report):
    intent=parse(command)
    base={'command':command,'intent':intent,'selected_object_id':None,'scope':'saved overview; observed quality only; no persistent ID or live pose','motion_authorized':False,'executable':False}
    if not intent:return {**base,'status':'UNSUPPORTED','reason':'Only explicit single-bottle move commands with left/right box supported'}
    try: rows=validate(report)
    except (ValueError,TypeError,AttributeError) as e:return {**base,'status':'INVALID_EVIDENCE','reason':str(e)}
    q=intent['quality_filter']
    candidates=[o for o in rows if o['quality']==q] if q!='ANY' else rows
    if len(candidates)==1 and q!='ANY':
        o=candidates[0];return {**base,'status':'SELECTED_FOR_PREVIEW','selected_object_id':o['object_id'],'observed_quality':o['quality'],'defects':o['defects'],'reason':'Unique matching observed quality; live identity, grasp and safety validation still required'}
    if q!='ANY' and not candidates and any(o['quality']=='UNKNOWN' for o in rows):
        return {**base,'status':'NEEDS_REOBSERVATION','reason':'No confirmed match; at least one object quality unknown'}
    return {**base,'status':'CLARIFY','reason':'No confirmed unique match or multiple possible objects'}

COMMANDS=['불량 비타500 한 병을 오른쪽 박스로 옮겨줘','정상 비타500 한 병을 왼쪽 박스로 옮겨줘','비타500 한 병을 오른쪽 박스로 옮겨줘']


def self_test():
    from copy import deepcopy
    def obj(i,unknown=False,defect=False):
        checks=dict.fromkeys(('no_cap','missing_label','label_damage','shape_damage','stain'),'NO')
        if unknown: checks['label_damage']='UNKNOWN'
        body={'target_visible':'YES','checks':checks};cap={'orange_cap':'NO' if defect else 'YES','open_mouth':'YES' if defect else 'NO'}
        v=assess('vita500',body=body,cap=cap)
        return dict(v,object_id=f'vita500_{i}',frame_id='overview',source_run='fixture',bbox_xyxy=[100*i,20,100*i+60,200],confidence=.9,clipped=False,graspable=False,body_vlm=body,cap_vlm=cap,quality=v['observed_quality'])
    r={'source_run':'fixture','objects':[obj(1,unknown=True),obj(2,defect=True)],'errors':0,'motion_authorized':False}
    checks=[]
    def ck(cmd,rep,status,oid=None):
        out=select(cmd,rep);assert (out['status'],out['selected_object_id'],out['motion_authorized'],out['executable'])==(status,oid,False,False),out;checks.append(1)
    ck(COMMANDS[0],r,'SELECTED_FOR_PREVIEW','vita500_2');ck(COMMANDS[1],r,'NEEDS_REOBSERVATION');ck(COMMANDS[2],r,'CLARIFY')
    ck('불량 비타500 두 병을 오른쪽 박스로 옮겨줘',r,'UNSUPPORTED');ck('불량 비타500 한 병을 폐기 구역으로 옮겨줘',r,'UNSUPPORTED');ck(COMMANDS[0]+' 그리고 정상도 옮겨줘',r,'UNSUPPORTED')
    good=deepcopy(r);good['objects'][0]=obj(1);ck(COMMANDS[1],good,'SELECTED_FOR_PREVIEW','vita500_1')
    bad=deepcopy(r);bad['objects'][0]['quality']='NORMAL';ck(COMMANDS[0],bad,'INVALID_EVIDENCE')
    bad=deepcopy(r);bad['objects'][0]['object_id']='vita500_2';ck(COMMANDS[0],bad,'INVALID_EVIDENCE')
    bad=deepcopy(r);bad['objects'][1]['frame_id']='wrist';ck(COMMANDS[0],bad,'INVALID_EVIDENCE')
    bad=deepcopy(r);bad['motion_authorized']=True;ck(COMMANDS[0],bad,'INVALID_EVIDENCE')
    bad=deepcopy(r);bad['objects'][0]['bbox_xyxy']=[190,20,260,200];ck(COMMANDS[0],bad,'INVALID_EVIDENCE')
    bad=deepcopy(r);bad['objects'][0]=obj(1,defect=True);ck(COMMANDS[0],bad,'CLARIFY')
    print(f'{len(checks)} selection tests passed; all motion denied')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',default=DEFAULT);p.add_argument('--command');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return 0
    src=BASE/a.report
    report=json.loads(src.read_text(encoding='utf-8-sig'))
    rows=[select(c,report) for c in ([a.command] if a.command is not None else COMMANDS)]
    out=BASE/'l3_selection_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    for r in rows:print('[RESULT]',json.dumps(r,ensure_ascii=False),flush=True)
    (out/'report.json').write_text(json.dumps({'source_report':str(src),'results':rows,'motion_authorized':False},ensure_ascii=False,indent=2),encoding='utf-8')
    print('[SAVED]',out);return int(any(r['status']=='INVALID_EVIDENCE' for r in rows))

