"""Integrated L3 command bridge: saved quality evidence -> deterministic selection preview.
No live pose, motor access or physical path. Optional Ollama intent cross-check with one bounded implicit-quantity retry.
"""
import argparse, json, math, os, re, urllib.request, hashlib
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit

BASE=Path(__file__).resolve().parent
CLASSES={'비타500':'vita500','비타 500':'vita500','vita500':'vita500','종이컵':'paper_cup','종이 컵':'paper_cup','paper_cup':'paper_cup','원목 큐브':'wood_cube','큐브':'wood_cube','wood_cube':'wood_cube','탁구공':'pingpong','핑퐁볼':'pingpong','pingpong':'pingpong','물체':'ANY','제품':'ANY','불량품':'ANY','정상품':'ANY'}
DEFECTS={'뚜껑 없는':('vita500','no_cap'),'뚜껑이 없는':('vita500','no_cap'),'라벨 없는':('vita500','missing_label'),'라벨이 없는':('vita500','missing_label'),'찌그러진':(None,'shape'),'얼룩 있는':('wood_cube','mark'),'얼룩이 있는':('wood_cube','mark'),'함몰된':('pingpong','dent')}
VALID_DEF={'vita500':{'no_cap','missing_label'},'paper_cup':{'shape_deformation','tear_or_hole','stain'},'wood_cube':{'artificial_mark','localized_stain','shape_damage'},'pingpong':{'dent'}}
BOX={'왼쪽':'left','좌측':'left','오른쪽':'right','우측':'right'}
DEST={'left':'blue','right':'red'}
Q={'한':1,'하나':1,'두':2,'둘':2,'세':3,'셋':3,'네':4,'넷':4,'다섯':5,'여섯':6,'모두':0,'전부':0,'전체':0,'다':0}

def choices(d):return '|'.join(re.escape(x) for x in sorted(d,key=len,reverse=True))
PAT=re.compile(r'(?:(?P<quality>정상품|불량품|정상|불량)\s+)?(?:(?P<defect>'+choices(DEFECTS)+r')\s+)?(?P<kind>'+choices(CLASSES)+r')\s*(?P<before>을|를|은|는)?\s*(?:(?P<count>\d+|'+choices(Q)+r')\s*(?:개|병|장|컵)?\s*(?:을|를|은|는)?)?\s*(?P<box>'+choices(BOX)+r')\s*(?:박스|상자)\s*(?:에|로|으로)\s*(?:옮겨|넣어|보내|이동해|분류해)\s*(?:줘|주세요|주십시오)?[.!?]?')

def parse(command):
    if not isinstance(command,str) or len(command)>300:return None
    m=PAT.fullmatch(command.strip().lower())
    if not m:return None
    g=m.groupdict();kind=CLASSES[g['kind']];q=g['quality'];d=g['defect'];quantity=g['count'];quality='NORMAL' if q and q.startswith('정상') else 'DEFECT' if q and q.startswith('불량') else 'ANY';defect='none'
    if g['kind'] in ('불량품','정상품'):
        implied='DEFECT' if g['kind']=='불량품' else 'NORMAL'
        if quality not in ('ANY',implied):return None
        quality=implied
    if d:
        cls,defect=DEFECTS[d]
        if quality=='NORMAL' or (cls and kind!=cls):return None
        if defect=='shape':
            defect={'paper_cup':'shape_deformation','pingpong':'dent'}.get(kind)
            if defect is None:return None
        quality='DEFECT'
    n=1 if quantity is None else int(quantity) if quantity.isdigit() else Q[quantity]
    if n<0 or n>6 or (quantity is not None and quantity.isdigit() and n==0):return None
    return dict(class_filter=kind,quality_filter=quality,defect_filter=defect,quantity=n,box=BOX[g['box']])


def finite_vec(v,n):return isinstance(v,list) and len(v)==n and all(type(x) in (int,float) and math.isfinite(x) for x in v)

def validate(report):
    if not isinstance(report,dict) or report.get('status')!='MIXED_QUALITY_READY' or report.get('motion_authorized') is not False or report.get('hardware_motion_authorized') is not False:raise ValueError('Successful read-only V3 quality report required')
    rows=report.get('objects');ids=set();counts={k:0 for k in ('NORMAL','DEFECT','UNKNOWN')}
    if not isinstance(rows,list) or len(rows)!=6:raise ValueError('Expected six distinct observations in current development fixture')
    for r in rows:
        if not isinstance(r,dict):raise ValueError('Invalid row')
        oid=r.get('object_id');kind=r.get('class');q=r.get('observed_quality');ds=r.get('observed_defects');c=r.get('confidence')
        if not isinstance(oid,str) or not re.fullmatch(r'obj_\d+',oid) or oid in ids or kind not in VALID_DEF or r.get('class_verified') is not True or r.get('motion_authorized') is not False:raise ValueError('Invalid or duplicate identity')
        if type(c) not in (int,float) or not math.isfinite(c) or not .5<=c<=1 or not finite_vec(r.get('surface_xyz_mm'),3) or not finite_vec(r.get('observed_center_xy_mm'),2):raise ValueError('Invalid observation coordinates/confidence')
        if math.dist(r['surface_xyz_mm'][:2],r['observed_center_xy_mm'])>12:raise ValueError('Inconsistent observed coordinates')
        if q not in counts or r.get('quality')!=q or not isinstance(ds,list) or any(not isinstance(d,str) or d not in VALID_DEF[kind] for d in ds) or len(set(ds))!=len(ds) or (q=='DEFECT')!=bool(ds):raise ValueError('Inconsistent quality evidence')
        ids.add(oid);counts[q]+=1
    if report.get('quality_counts')!=counts or counts['UNKNOWN'] or report.get('observed_defects')!={r['object_id']:r['observed_defects'] for r in rows if r['observed_quality']=='DEFECT'}:raise ValueError('Inconsistent quality summary')
    if any(math.dist(a['observed_center_xy_mm'],b['observed_center_xy_mm'])<25 for i,a in enumerate(rows) for b in rows[i+1:]):raise ValueError('Ambiguous nearby objects')
    return rows


def select(intent,rows):
    def matches(r):
        c,q,d=intent['class_filter'],intent['quality_filter'],intent['defect_filter']
        if c!='ANY' and r['class']!=c:return False
        if q!='ANY' and r['observed_quality']!=q:return False
        if d=='mark':return bool({'artificial_mark','localized_stain'} & set(r['observed_defects']))
        return d=='none' or d in r['observed_defects']
    candidates=sorted([r for r in rows if matches(r)],key=lambda r:r['object_id'])
    n=intent['quantity'] or len(candidates)
    # Do not choose an arbitrary one when several match; require specificity or all.
    if not candidates or n>len(candidates):return 'CLARIFY',[],f'요청 수량에 맞는 대상 부족: {len(candidates)}개'
    if n<len(candidates):return 'CLARIFY',[],f'대상이 {len(candidates)}개입니다. 불량 종류를 구체화하거나 전부를 지정하세요.'
    return 'SELECTED_FOR_PREVIEW',[dict(object_id=r['object_id'],**{'class':r['class']},observed_quality=r['observed_quality'],observed_defects=r['observed_defects'],observed_center_xy_mm=r['observed_center_xy_mm'],surface_xyz_mm=r['surface_xyz_mm'],box=intent['box'],destination_box=DEST[intent['box']]) for r in candidates],'저장된 관측 기반 대상 선택. 실제 이동 순서와 파지 경로는 미검증.'

SCHEMA={'type':'object','additionalProperties':False,'properties':{'class_filter':{'type':'string','enum':['ANY',*VALID_DEF]},'quality_filter':{'type':'string','enum':['ANY','NORMAL','DEFECT']},'defect_filter':{'type':'string','enum':['none','no_cap','missing_label','shape_deformation','dent','mark']},'quantity':{'type':'integer','minimum':0,'maximum':6},'box':{'type':'string','enum':['left','right']}},'required':['class_filter','quality_filter','defect_filter','quantity','box']}

def llm_intent(command,model,*,quantity_reminder=False):
    url=os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435').rstrip('/');p=urlsplit(url)
    if p.scheme!='http' or p.hostname not in ('127.0.0.1','localhost','::1') or not p.port or p.path or p.query or p.fragment or p.username or p.password:raise ValueError('Loopback Ollama URL required')
    prompt='''한국어 로봇 이동 명령을 JSON으로만 해석한다. class_filter: 비타500=vita500, 종이컵=paper_cup, 큐브=wood_cube, 탁구공=pingpong, 종류 미지정=ANY. quality_filter: 불량=DEFECT, 정상=NORMAL, 미지정=ANY. defect_filter: 뚜껑 없음=no_cap, 라벨 없음=missing_label, 찌그러진 컵=shape_deformation, 찌그러진 탁구공=dent, 얼룩 큐브=mark, 미지정=none. 특정 불량 종류가 명시되면 quality_filter=DEFECT. quantity: 전부/모두/전체=0, 미지정=1. 왼쪽=left, 오른쪽=right. 객체를 선택하거나 좌표를 추정하지 않는다.'''
    prompt += "\n수량 규약(필수): 0은 사용자가 전부/모두/전체/다를 명시했을 때만 허용한다. 수량 표현이 없으면 대상의 종류, 정상 여부, 복수 가능성과 무관하게 반드시 1이다. 명령은 독립적이며 앞선 명령의 수량을 이어받지 않는다. 예: '정상 비타500을 왼쪽 박스로 옮겨줘' -> quantity=1. '정상 비타500 전부를 왼쪽 박스로 옮겨줘' -> quantity=0. '불량 비타500 두 병을 왼쪽 박스로 옮겨줘' -> quantity=2."
    if quantity_reminder:
        prompt += "\n재검토 요청: 이 문장에는 명시적인 수량 표현이 없다. 전체 이동으로 확대 해석하지 말고 quantity=1로 해석해야 한다. 다른 필드도 원문을 기준으로 독립적으로 확인하라."
    payload={'model':model,'messages':[{'role':'system','content':prompt},{'role':'user','content':command}], 'format':SCHEMA,'stream':False,'options':{'temperature':0,'num_ctx':4096,'num_predict':512},'keep_alive':'5m'}
    req=urllib.request.Request(url+'/api/chat',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=90) as r:raw=json.loads(r.read())
    if raw.get('done') is not True or raw.get('done_reason')=='length' or raw.get('error'):raise ValueError('Incomplete LLM response')
    return json.loads(raw['message']['content'])


def implicit_quantity_retry(command,intent,actual):
    m=PAT.fullmatch(command.strip().lower())
    return bool(m and m.group('count') is None and intent['quantity']==1
                and isinstance(actual,dict) and type(actual.get('quantity')) is int
                and actual==dict(intent,quantity=0))


def plan(command,rows,mode='rule',model='qwen3-vl:8b-instruct',request=llm_intent):
    intent=parse(command);r=dict(command=command,intent=intent,mode=mode,selected=[],motion_authorized=False,hardware_motion_authorized=False,executable=False)
    if intent is None:return dict(r,status='UNSUPPORTED',reason='단일 목적지의 명시적 이동 문장만 지원')
    if mode=='ollama':
        r['llm_attempts']=[]
        try:
            actual=request(command,model);r['llm_attempts'].append(actual);r['llm_intent']=actual
            # Retry only the specific implicit singular vs all mismatch. Never rewrite LLM output.
            if implicit_quantity_retry(command,intent,actual):
                r['llm_retry_reason']='IMPLICIT_QUANTITY_ALL_MISMATCH'
                actual=request(command,model,quantity_reminder=True)
                r['llm_attempts'].append(actual);r['llm_intent']=actual
        except Exception as e:return dict(r,status='BLOCKED',reason=f'LLM error: {type(e).__name__}: {e}')
        if not isinstance(actual,dict) or type(actual.get('quantity')) is not int or actual!=intent:return dict(r,status='CLARIFY',reason='LLM과 제한된 문법 해석 불일치')
    status,selected,reason=select(intent,rows);return dict(r,status=status,selected=selected,reason=reason)

COMMANDS=['뚜껑 없는 비타500 한 병을 오른쪽 박스로 옮겨줘','라벨 없는 비타500 한 병을 오른쪽 박스로 옮겨줘','찌그러진 종이컵을 오른쪽 박스로 옮겨줘','얼룩 있는 원목 큐브를 오른쪽 박스로 옮겨줘','찌그러진 탁구공을 오른쪽 박스로 옮겨줘','정상 비타500을 왼쪽 박스로 옮겨줘','불량품 전부를 오른쪽 박스로 옮겨줘','불량 비타500 한 병을 오른쪽 박스로 옮겨줘']

def self_test():
    from copy import deepcopy
    data=[('paper_cup','DEFECT',['shape_deformation']),('pingpong','DEFECT',['dent']),('wood_cube','DEFECT',['artificial_mark','localized_stain']),('vita500','NORMAL',[]),('vita500','DEFECT',['no_cap']),('vita500','DEFECT',['missing_label'])]
    rows=[dict(object_id=f'obj_{i:02}',**{'class':c},observed_quality=q,quality=q,observed_defects=d,class_verified=True,motion_authorized=False,confidence=.9,surface_xyz_mm=[i*60,0,30],observed_center_xy_mm=[i*60,0]) for i,(c,q,d) in enumerate(data,1)]
    report=dict(status='MIXED_QUALITY_READY',objects=rows,motion_authorized=False,hardware_motion_authorized=False,quality_counts={'NORMAL':1,'DEFECT':5,'UNKNOWN':0},observed_defects={r['object_id']:r['observed_defects'] for r in rows if r['observed_quality']=='DEFECT'})
    rows=validate(report); checks=1
    def ck(cmd,ids,status='SELECTED_FOR_PREVIEW',**kw):
        nonlocal checks
        r=plan(cmd,rows,**kw);assert r['status']==status and [x['object_id'] for x in r['selected']]==ids and not r['motion_authorized'] and not r['executable'],r;checks+=1
    for cmd,i in zip(COMMANDS,[5,6,1,3,2,4]):ck(cmd,[f'obj_{i:02}'])
    ck(COMMANDS[6],['obj_01','obj_02','obj_03','obj_05','obj_06']);ck(COMMANDS[7],[],'CLARIFY')
    ck('불량 비타500 두 병을 왼쪽 상자로 보내줘',['obj_05','obj_06']);ck('정상 종이컵을 오른쪽 박스로 옮겨줘',[],'CLARIFY')
    ck('불량 비타500 세 병을 오른쪽 박스로 옮겨줘',[],'CLARIFY');ck('비타500을 오른쪽 박스로 옮겨줘',[],'CLARIFY')
    for cmd in ['불량품을 가운데 박스로 옮겨줘','비타500을 던져줘','탁구공을 오른쪽 박스로 옮겨줘 그리고 큐브도','정상 뚜껑 없는 비타500을 오른쪽 박스로 옮겨줘','불량품 0개를 오른쪽 박스로 옮겨줘']:ck(cmd,[],'UNSUPPORTED')
    ck(COMMANDS[0],['obj_05'],mode='ollama',request=lambda c,m:parse(c));ck(COMMANDS[0],[],'CLARIFY',mode='ollama',request=lambda c,m:dict(parse(c),box='left'))
    for field,value in [('motion_authorized',True),('quality_counts',{}),('status','BLOCKED')]:
        bad=deepcopy(report);bad[field]=value
        try:validate(bad)
        except ValueError:checks+=1
        else:raise AssertionError(field)
    bad=deepcopy(report);bad['objects'][0]['object_id']='obj_02'
    try:validate(bad)
    except ValueError:checks+=1
    else:raise AssertionError('duplicate')
    calls=[]
    def corrected(c,m,*,quantity_reminder=False):
        calls.append(quantity_reminder)
        return parse(c) if quantity_reminder else dict(parse(c),quantity=0)
    ck(COMMANDS[5],['obj_04'],mode='ollama',request=corrected)
    assert calls==[False,True];checks+=1
    r=plan(COMMANDS[5],rows,mode='ollama',request=lambda c,m,**kw:dict(parse(c),quantity=0))
    assert r['status']=='CLARIFY' and len(r['llm_attempts'])==2 and not r['selected'];checks+=1
    for cmd,change in [(COMMANDS[0],{'quantity':0}), (COMMANDS[6],{'quantity':1}), (COMMANDS[5],{'quantity':0,'box':'right'}), (COMMANDS[5],{'quantity':False}), (COMMANDS[5],{'quantity':0,'unexpected':True})]:
        r=plan(cmd,rows,mode='ollama',request=lambda c,m,**kw:dict(parse(c),**change))
        assert r['status']=='CLARIFY' and len(r['llm_attempts'])==1 and not r['selected'];checks+=1
    def fail_retry(c,m,*,quantity_reminder=False):
        if quantity_reminder:raise TimeoutError('mock')
        return dict(parse(c),quantity=0)
    ck(COMMANDS[5],[],'BLOCKED',mode='ollama',request=fail_retry)
    r=plan(COMMANDS[5],rows,mode='ollama',request=lambda c,m,**kw:parse(c))
    assert r['status']=='SELECTED_FOR_PREVIEW' and len(r['llm_attempts'])==1;checks+=1
    print(f'{checks} command and report guard checks passed; mocked LLM only; no motion')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path);p.add_argument('--command');p.add_argument('--mode',choices=['rule','ollama'],default='rule');p.add_argument('--model',default='qwen3-vl:8b-instruct');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return 0
    try:
        src=a.report or max((BASE/'l3_integrated_quality_v3_runs').glob('*/report.json'),key=lambda x:x.parent.name)
        raw=src.read_bytes();rows=validate(json.loads(raw.decode('utf-8-sig')))
    except (ValueError,OSError,TypeError,KeyError) as e:print('[BLOCKED]',str(e));return 1
    results=[plan(c,rows,a.mode,a.model) for c in ([a.command] if a.command is not None else COMMANDS)]
    for r in results:print('[COMMAND RESULT]',json.dumps(r,ensure_ascii=False),flush=True)
    out=BASE/'l3_integrated_command_v2_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps(dict(scope='saved quality replay; no motion; each command independent; no capacity or path verification',source_report=str(src),source_sha256=hashlib.sha256(raw).hexdigest(),results=results,motion_authorized=False,hardware_motion_authorized=False),ensure_ascii=False,indent=2),encoding='utf-8');print('[SAVED]',out)
    return 0 if not any(r['status']=='BLOCKED' for r in results) else 1

