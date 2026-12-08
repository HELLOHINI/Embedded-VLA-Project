"""L3 cup language replay on explicit V3 observation reports. No motion.
V3: explicit quality/subtype semantics, bounded re-query; original parser and selection preserved.
"""
import argparse, json, hashlib, math, re, os, urllib.request
from urllib.parse import urlsplit
from datetime import datetime
from pathlib import Path
import l3_cup_db_workcell_probe_v3 as cup
BASE=Path(__file__).resolve().parent
CASES=[('찌그러진 종이컵을 오른쪽 박스로 옮겨줘','DEFECT','red'),('정상 종이컵을 왼쪽 박스로 옮겨줘','NORMAL','blue'),('불량 종이컵을 왼쪽 박스로 옮겨줘','DEFECT','blue'),('정상 종이컵을 오른쪽 박스로 옮겨줘','NORMAL','red'),('종이컵을 오른쪽 박스로 옮겨줘',None,None),('불량 종이컵 두 개를 오른쪽 박스로 옮겨줘',None,None)]

def finite(v,n):return isinstance(v,list) and len(v)==n and all(type(x) in (int,float) and math.isfinite(x) for x in v)

def adapt(report):
    if report.get('status')!='CUP_WORKCELL_PAIR_READY' or report.get('fixture_evaluation_pass') is not True or report.get('motion_authorized') is not False or report.get('hardware_motion_authorized') is not False:raise ValueError('Successful V3 read-only report required')
    rows=report.get('objects');out=[]
    if not isinstance(rows,list) or len(rows)!=2:raise ValueError('Exactly two observations required')
    for r in rows:
        oid=r.get('object_id');xy=r.get('observed_center_xy_mm');xyz=r.get('surface_xyz_mm')
        if not isinstance(oid,str) or not re.fullmatch(r'obj_\d+',oid) or not finite(xy,2) or not finite(xyz,3) or math.dist(xy,xyz[:2])>12:raise ValueError('Invalid object ID or coordinates')
        if r.get('motion_authorized') is not False or r.get('type_verified') is not True or r.get('fused_type')!='paper_cup':raise ValueError('Unverified observation')
        ev=r.get('inspection_views',[]);close=r.get('closeup_yolo',[])
        if not cup.type_gate(r.get('overview_names',[]),close,ev):raise ValueError('Type evidence rejected')
        state=cup.quality_gate(cup.state(ev),r.get('rim_evidence',[]))
        if state not in ('NORMAL_VISIBLE','DEFECT_VISIBLE') or state!=r.get('state'):raise ValueError('Quality evidence rejected')
        quality='NORMAL' if state=='NORMAL_VISIBLE' else 'DEFECT'
        out.append(dict(object_id=oid,**{'class':'paper_cup'},class_verified=True,observed_quality=quality,quality=quality,observed_defects=[] if quality=='NORMAL' else ['shape_deformation'],observed_center_xy_mm=xy,surface_xyz_mm=xyz,motion_authorized=False))
    if len({r['object_id'] for r in out})!=2 or sorted(r['quality'] for r in out)!=['DEFECT','NORMAL'] or math.dist(*(r['observed_center_xy_mm'] for r in out))<95:raise ValueError('Ambiguous pair')
    return out

def evaluate(result,rows,quality,box):
    if result.get('motion_authorized') is not False or result.get('hardware_motion_authorized') is not False or result.get('executable') is not False:return False
    if not result.get('intent') or result.get('llm_intent')!=result['intent']:return False
    selected=result.get('selected')
    if quality is None:return result.get('status')=='CLARIFY' and selected==[]
    if result.get('status')!='SELECTED_FOR_PREVIEW' or not isinstance(selected,list) or len(selected)!=1:return False
    s=selected[0];r=next(r for r in rows if r['quality']==quality)
    return s.get('destination_box')==box and all(s.get(k)==r[k] for k in ('object_id','class','observed_quality','observed_defects','observed_center_xy_mm','surface_xyz_mm'))

def self_test():
    import copy
    def row(i,defect):
        ev=[dict(view=j,vlm=dict(target_visible='YES',object_type='paper_cup',shape_deformation='YES' if defect else 'NO')) for j in (1,2,3)]
        return dict(object_id=f'obj_{i:02}',observed_center_xy_mm=[225,55 if defect else -55],surface_xyz_mm=[225,55 if defect else -55,80],motion_authorized=False,type_verified=True,fused_type='paper_cup',inspection_views=ev,closeup_yolo=[['defect'],['defect'],['paper_cup']] if defect else [['paper_cup']]*3,overview_names=[['vita500']],rim_evidence=[dict(rim_status='DEFORMATION_CANDIDATE' if defect else 'NO_DEFORMATION_IN_VIEW')]*2,state='DEFECT_VISIBLE' if defect else 'NORMAL_VISIBLE')
    rep=dict(status='CUP_WORKCELL_PAIR_READY',fixture_evaluation_pass=True,motion_authorized=False,hardware_motion_authorized=False,objects=[row(1,True),row(2,False)])
    rows=adapt(rep);assert rows[0]['observed_quality']=='DEFECT';n=1
    for field,value in [('status','BLOCKED'),('motion_authorized',True),('fixture_evaluation_pass',False)]:
        bad=copy.deepcopy(rep);bad[field]=value
        try:adapt(bad)
        except ValueError:n+=1
        else:raise AssertionError(field)
    for field,value in [('state','NORMAL_VISIBLE'),('closeup_yolo',[['defect']]*3),('type_verified',False),('rim_evidence',[]),('object_id','obj_02'),('surface_xyz_mm',[0,0,0])]:
        bad=copy.deepcopy(rep);bad['objects'][0][field]=value
        try:adapt(bad)
        except ValueError:n+=1
        else:raise AssertionError(field)
    intent=dict(class_filter='paper_cup',quality_filter='DEFECT',defect_filter='shape_deformation',quantity=1,box='right')
    result=dict(status='SELECTED_FOR_PREVIEW',intent=intent,llm_intent=intent,selected=[dict(rows[0],destination_box='red')],motion_authorized=False,hardware_motion_authorized=False,executable=False)
    assert evaluate(result,rows,'DEFECT','red');n+=1
    assert not evaluate(result,rows,'NORMAL','red');n+=1
    assert not evaluate(result,rows,'DEFECT','blue');n+=1
    assert not evaluate(dict(result,llm_intent=None),rows,'DEFECT','red');n+=1
    assert not evaluate(dict(result,executable=True),rows,'DEFECT','red');n+=1
    assert evaluate(dict(result,status='CLARIFY',selected=[]),rows,None,None);n+=1
    assert not evaluate(dict(result,status='CLARIFY',selected=[]),rows,'DEFECT','red');n+=1
    # Reordering and renaming IDs must not change the quality/coordinate relation.
    bad=copy.deepcopy(rep);bad['objects'].reverse();bad['objects'][0]['object_id']='obj_10';bad['objects'][1]['object_id']='obj_20';assert adapt(bad)[0]['quality']=='NORMAL';n+=1
    print(f'[SELF TEST] {n} adapter/decision checks passed; no LLM, MuJoCo or motion')


# Defect category and explicit defect subtype are different fields. Never infer a
# subtype from the observed object or from the set of supported defect classes.
SYSTEM_PROMPT = """한국어 로봇 이동 명령을 JSON으로만 해석한다. 명령에 적힌 내용만 추출한다.
class_filter: 비타500=vita500, 종이컵=paper_cup, 큐브=wood_cube, 탁구공=pingpong, 종류 미지정=ANY.
quality_filter는 명령문의 명시적인 품질 조건이다. 불량/불량품 또는 명시적 결함=DEFECT, 정상/정상품=NORMAL, 품질 조건이 없으면 반드시 ANY. 품질 미지정은 정상품을 뜻하지 않는다. 물체 이름만 있으면 정상인지 불량인지 추정하지 않는다.
예: '탁구공을 왼쪽 박스로 옮겨줘' => {"class_filter":"pingpong","quality_filter":"ANY","defect_filter":"none","quantity":1,"box":"left"}.
예: '정상 종이컵을 오른쪽 박스로 옮겨줘' => {"class_filter":"paper_cup","quality_filter":"NORMAL","defect_filter":"none","quantity":1,"box":"right"}.
예: '종이컵 두 개를 왼쪽 박스로 옮겨줘' => {"class_filter":"paper_cup","quality_filter":"ANY","defect_filter":"none","quantity":2,"box":"left"}.
defect_filter는 사용자가 직접 명시한 불량 세부 유형이다. '불량'이라는 단어 자체는 세부 유형이 아니다. 불량 종류를 말하지 않았다면 품질이 DEFECT여도 반드시 문자열 none이다. normal 또는 ANY에도 세부 유형이 없으면 none이다.
명시된 경우만: 비타500 뚜껑 없음=no_cap, 비타500 라벨 없음=missing_label, 찌그러진 종이컵=shape_deformation, 찌그러진 탁구공=dent, 얼룩 큐브=mark. 명시된 세부 유형이 있으면 quality_filter=DEFECT. no_cap과 missing_label은 비타500에만 해당한다. 종이컵에 라벨이 없다고 추측하지 않는다.
예시: '불량 비타500을 오른쪽 박스로 옮겨줘'는 quality_filter=DEFECT, defect_filter=none. '불량 원목 큐브 한 개를 왼쪽 박스로 옮겨줘'도 defect_filter=none. '뚜껑 없는 비타500을 오른쪽 박스로 옮겨줘'만 no_cap. '찌그러진 종이컵'은 shape_deformation. '불량 종이컵'은 DEFECT와 none을 동시에 사용한다.
quantity: 명시된 숫자 및 한/두/세 등은 해당 정수, 전부/모두/전체/다는 0, 수량 미지정은 반드시 1. 왼쪽/좌측=left, 오른쪽/우측=right.
명령은 독립적이다. 객체 ID, 좌표, 실제 불량 종류, 보이는 물체의 개수를 추측하지 않는다. 반드시 스키마의 다섯 필드만 반환한다."""

def request_v3(command, model, *, quantity_reminder=False, subtype_reminder=False, quality_reminder=False):
    import l3_integrated_command_v2 as bridge
    url=os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435').rstrip('/')
    p=urlsplit(url)
    if p.scheme!='http' or p.hostname not in ('127.0.0.1','localhost','::1') or not p.port or p.path or p.query or p.fragment or p.username or p.password:
        raise ValueError('Loopback Ollama URL required')
    prompt=SYSTEM_PROMPT
    if quantity_reminder:prompt+='\n재검토: 명시된 수량이 없으므로 1이다. 전체로 확대하지 않는다.'
    if subtype_reminder:prompt+='\n재검토: 세부 불량 유형이 원문에 직접 명시되었는지 확인한다. 불량 여부만 명시된 경우 defect_filter는 none이다. 나머지 필드도 원문만 보고 독립적으로 확인한다.'
    if quality_reminder:prompt+='\n재검토: 품질 조건은 원문에서만 추출한다. 정상, 불량 또는 구체적인 결함이 명시되어 있지 않으면 quality_filter=ANY이다. 품질 미지정을 NORMAL이나 DEFECT로 추정하지 않는다. 나머지 필드도 원문만 확인한다.'
    payload={'model':model,'messages':[{'role':'system','content':prompt},{'role':'user','content':command}],'format':bridge.SCHEMA,'stream':False,'options':{'temperature':0,'num_ctx':4096,'num_predict':512},'keep_alive':'5m'}
    req=urllib.request.Request(url+'/api/chat',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=90) as response:raw=json.loads(response.read())
    if raw.get('done') is not True or raw.get('done_reason')=='length' or raw.get('error'):raise ValueError('Incomplete LLM response')
    return json.loads(raw['message']['content'])

def plan_v3(command, rows, request=request_v3):
    import l3_integrated_command_v2 as bridge
    first=bridge.plan(command,rows,'ollama',request=request)
    expected=first.get('intent');actual=first.get('llm_intent')
    # Only one retry total. The original bridge handles implicit quantity;
    # these two guards handle isolated invented constraints, not conflicts in
    # multiple fields. Neither path modifies a returned LLM intent.
    if not (first.get('status')=='CLARIFY' and len(first.get('llm_attempts',[]))==1
            and isinstance(expected,dict) and isinstance(actual,dict)
            and type(actual.get('quantity')) is int):
        return first
    if (expected['quality_filter']=='DEFECT' and expected['defect_filter']=='none'
            and actual.get('defect_filter') in ('no_cap','missing_label','shape_deformation','dent','mark')
            and actual==dict(expected,defect_filter=actual['defect_filter'])):
        reason='UNSPECIFIED_DEFECT_SUBTYPE_INVENTED'; reminder='subtype_reminder'
    elif (expected['quality_filter']=='ANY' and expected['defect_filter']=='none'
            and actual.get('quality_filter') in ('NORMAL','DEFECT')
            and actual==dict(expected,quality_filter=actual['quality_filter'])):
        reason='UNSPECIFIED_QUALITY_INVENTED'; reminder='quality_reminder'
    else:
        return first
    def retry(c,m,**kw):
        if kw.get('quantity_reminder'):raise ValueError('Language retry budget exhausted')
        return request(c,m,**{reminder:True})
    second=bridge.plan(command,rows,'ollama',request=retry)
    second['llm_retry_reason']=reason
    second['llm_attempts']=first['llm_attempts']+second.get('llm_attempts',[])
    return second

def language_self_test():
    import l3_integrated_command_v2 as bridge
    rows=[dict(object_id=f'obj_{i:02}',**{'class':'paper_cup'},observed_quality=q,quality=q,observed_defects=d,observed_center_xy_mm=[225,y],surface_xyz_mm=[225,y,80]) for i,(q,d,y) in enumerate([('DEFECT',['shape_deformation'],55),('NORMAL',[],-55)],1)]
    checks=0
    for cmd,q,box in CASES:
        result=plan_v3(cmd,rows,request=lambda c,m,**kw:bridge.parse(c))
        assert evaluate(result,rows,q,box),result
        checks+=1
    for cmd,q,box in (CASES[2],CASES[5]):
        calls=[]
        def recovered(c,m,**kw):
            calls.append(kw.get('subtype_reminder',False))
            return bridge.parse(c) if kw.get('subtype_reminder') else dict(bridge.parse(c),defect_filter='missing_label')
        result=plan_v3(cmd,rows,request=recovered)
        assert evaluate(result,rows,q,box) and calls==[False,True] and len(result['llm_attempts'])==2
        checks+=1
    cmd=CASES[2][0]
    for change in ({'defect_filter':'missing_label'},{'box':'right','defect_filter':'missing_label'},{'quantity':False},{'class_filter':'vita500'}):
        result=plan_v3(cmd,rows,request=lambda c,m,**kw:dict(bridge.parse(c),**change))
        assert result['status']=='CLARIFY' and result['selected']==[] and not result['executable']
        assert len(result['llm_attempts'])==(2 if change=={'defect_filter':'missing_label'} else 1)
        checks+=1
    result=plan_v3(CASES[0][0],rows,request=lambda c,m,**kw:dict(bridge.parse(c),defect_filter='none'))
    assert result['status']=='CLARIFY' and len(result['llm_attempts'])==1 and not result['selected'];checks+=1
    def timeout(c,m,**kw):
        if kw.get('subtype_reminder'):raise TimeoutError('mock')
        return dict(bridge.parse(c),defect_filter='missing_label')
    result=plan_v3(cmd,rows,request=timeout)
    assert result['status']=='BLOCKED' and not result['selected'];checks+=1
    # Test both invented quality values, persistent disagreement, multi-field
    # conflict, an explicit quality mismatch, malformed output and timeout.
    cmd=CASES[4][0]
    for invented in ('NORMAL','DEFECT'):
        calls=[]
        def recover_quality(c,m,**kw):
            calls.append(kw.get('quality_reminder',False))
            return bridge.parse(c) if kw.get('quality_reminder') else dict(bridge.parse(c),quality_filter=invented)
        result=plan_v3(cmd,rows,request=recover_quality)
        assert evaluate(result,rows,None,None) and result['reason'].startswith('대상이 ')
        assert calls==[False,True] and len(result['llm_attempts'])==2 and result['llm_retry_reason']=='UNSPECIFIED_QUALITY_INVENTED';checks+=1
    for change,n in [({'quality_filter':'NORMAL'},2),({'quality_filter':'DEFECT'},2),({'quality_filter':'NORMAL','box':'left'},1),({'quality_filter':'DEFECT','defect_filter':'shape_deformation'},1),({'quality_filter':'NORMAL','quantity':False},1),({'quality_filter':'NORMAL','extra':True},1)]:
        result=plan_v3(cmd,rows,request=lambda c,m,**kw:dict(bridge.parse(c),**change))
        assert result['status']=='CLARIFY' and not result['selected'] and len(result['llm_attempts'])==n and not result['executable'];checks+=1
    result=plan_v3(CASES[1][0],rows,request=lambda c,m,**kw:dict(bridge.parse(c),quality_filter='ANY'))
    assert result['status']=='CLARIFY' and len(result['llm_attempts'])==1 and not result['selected'];checks+=1
    def timeout_quality(c,m,**kw):
        if kw.get('quality_reminder'):raise TimeoutError('mock')
        return dict(bridge.parse(c),quality_filter='NORMAL')
    result=plan_v3(cmd,rows,request=timeout_quality)
    assert result['status']=='BLOCKED' and not result['selected'] and len(result['llm_attempts'])==1;checks+=1
    # No second network retry even if the first retry introduces a quantity mismatch.
    calls=[]
    def new_mismatch(c,m,**kw):
        calls.append(dict(kw))
        return dict(bridge.parse(c),quantity=0) if kw.get('quality_reminder') else dict(bridge.parse(c),quality_filter='NORMAL')
    result=plan_v3(cmd,rows,request=new_mismatch)
    assert result['status']=='BLOCKED' and not result['selected'] and len(calls)==2 and len(result['llm_attempts'])==2;checks+=1
    print(f'[SELF TEST] {checks} language guard/retry checks passed; mocked LLM only')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--report',type=Path,action='append');a=p.parse_args()
    if a.self_test:self_test();language_self_test();return 0
    if not a.report or len(a.report)!=2:p.error('Supply both explicit --report paths')
    import l3_integrated_command_v2 as bridge
    out=BASE/'cup_db_command_probe_v3_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    summary=dict(status='BLOCKED',scope='saved observation replay; no live pose or motion; independent commands; reordered anonymous IDs',motion_authorized=False,hardware_motion_authorized=False,results=[])
    try:
        sources=[]
        for path in a.report:
            raw=path.read_bytes();report=json.loads(raw.decode('utf-8-sig'));rows=adapt(report);sources.append((path,raw,report,rows))
        if {r[2].get('swap') for r in sources}!={False,True}:raise ValueError('One original and one swapped report required')
        for path,raw,report,rows in sources:
            # Relabel observations independently of the expected cup quality.
            if report['swap']:
                rows=[dict(r,object_id=f'obj_{10+i:02}') for i,r in enumerate(reversed(rows))]
            for cmd,quality,box in CASES:
                result=plan_v3(cmd,rows);passed=evaluate(result,rows,quality,box)
                if quality is None:passed=passed and result.get('reason','').startswith('대상이 ' if cmd==CASES[4][0] else '요청 수량에 맞는 대상 부족:')
                record=dict(source=str(path),source_sha256=hashlib.sha256(raw).hexdigest(),swap=report['swap'],expected_quality=quality,expected_box=box,pass_test=passed,result=result)
                summary['results'].append(record);print('[COMMAND RESULT]',json.dumps(record,ensure_ascii=False),flush=True)
        summary['passed']=sum(r['pass_test'] for r in summary['results']);summary['total']=len(summary['results']);summary['status']='CUP_COMMAND_REPLAY_READY' if summary['passed']==12 else 'CUP_COMMAND_REPLAY_REVIEW'
    except Exception as e:summary['error']=f'{type(e).__name__}: {e}';print('[BLOCKED]',summary['error'],flush=True)
    finally:
        (out/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8');print('[RESULT]',json.dumps({k:v for k,v in summary.items() if k!='results'},ensure_ascii=False));print('[SAVED]',out)
    return 0 if summary['status']=='CUP_COMMAND_REPLAY_READY' else 1
