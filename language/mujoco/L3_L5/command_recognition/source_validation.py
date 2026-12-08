"""Read-only LLM planner + independent bounded Korean source validator. No dispatch.
Source constraints are never used as a fallback plan. Unsupported syntax blocks.
"""
import re, json
from collections import Counter
from . import dialogue as single
CLASSES=tuple(single.ALIASES)
CAUSES={'cap_missing':r'뚜껑\s*(?:이\s*)?없(?:는|어진)', 'dent':r'찌그러진\s*(?:탁구\s*공|공|핑퐁\s*볼)', 'surface_mark':r'(?:얼룩\s*(?:이\s*)?묻은|물감\s*(?:이\s*)?묻은)', 'deformation':r'찌그러진\s*(?:종이\s*컵|컵)', 'label_missing_or_damaged':r'라벨\s*(?:이\s*)?없(?:는|어진)'}
CAUSE_KIND={'cap_missing':'vita500','dent':'pingpong','surface_mark':'wood_cube','deformation':'paper_cup','label_missing_or_damaged':'vita500'}
def obj(p):return dict(type='object',properties=p,required=list(p),additionalProperties=False)
def enum(v):return dict(type='string',enum=list(v))
def arr(v):return dict(type='array',items=v,maxItems=6)
COUNT=obj(dict(kind=enum(CLASSES),count=dict(type='integer',minimum=1,maximum=6)))
STEP=obj(dict(scope=enum(('NAMED','ALL','REMAINING')),include=arr(enum(CLASSES)),exclude=arr(enum(CLASSES)),quality=enum(('ANY','NORMAL','DEFECT')),cause=enum(('ANY',*CAUSES)),quantity=dict(type='integer',minimum=0,maximum=6),per_kind=arr(COUNT),box=enum(('left','right'))))
WIRE_SCHEMA=obj(dict(status=enum(('PLAN','UNSUPPORTED')),guard=enum(('NONE',*CLASSES)),then_steps=arr(STEP),else_steps=arr(STEP)))
PROMPT='''한국어 DoFBot 이동 명령을 구조화된 JSON 계획으로 바꾼다. JSON만 출력한다. 정상적인 단일/복합 이동은 status=PLAN이다. 수량, 순서, 조건, 제외, 정상/불량 분류는 모두 지원한다. 실제 관측 및 위치는 추측하지 않는다.
물체: 건전지/배터리/AA 건전지=battery, 지우개=eraser, 원목 큐브/큐브/나무 블록=wood_cube, 비타500/비타민 음료/병=vita500, 탁구공/공=pingpong, 종이컵/컵=paper_cup. 좌측/왼쪽=left, 우측/오른쪽=right. 넣기/옮기기/놓기/치우기/정리/버리기/모으기는 지정 박스에 이동한다.
출력 필드: status, guard, then_steps, else_steps. 조건 없는 명령: guard="NONE", else_steps=[]. 이동 절마다 step 하나. 먼저/그다음 순서 유지. 이름 지정은 scope="NAMED", include에 해당 클래스. 모두/품질 그룹은 scope="ALL", include=[]. 제외할 대상은 exclude, 나머지 이동은 scope="REMAINING". "나머지는 그대로"는 이동 절이 아니다. 수량 명시 시 quantity=해당 수, 이름 하나와 수량 생략이면 1, 묶음/전체/일반 품질 그룹이면 0. per_kind는 여러 종류별 수량을 각각 명시한 경우만 사용하고 quantity=0, 그 외 [].
조건: guard=존재 여부를 판단할 클래스. 있을 때 then_steps, 없을 때 else_steps. 조건절 이동 대상 생략 시 조건 물체를 이동 대상으로 넣는다.
품질: 절별 quality=NORMAL(정상)/DEFECT(불량,결함)/ANY(미지정). 원인: 뚜껑 없는 병=cap_missing, 찌그러진 공=dent, 얼룩/물감 묻은 큐브=surface_mark, 찌그러진 컵=deformation, 라벨 없는 병=label_missing_or_damaged. 특정 원인은 quality=DEFECT, cause=원인, 수량 미지정 단수는 1. 원인 미지정 cause=ANY. 품질 단독 그룹은 quantity=0.
품질과 존재 조건을 혼동하지 않는다. guard는 문장에 실제로 존재 여부에 따른 분기(있으면/없으면/존재한다면)가 있는 경우에만 물체 클래스를 쓴다. 명사를 꾸미는 관형절(있는, 없는, 묻은, 찌그러진) 및 정상/불량/결함은 guard가 아니다. 그러한 품질 표현만 있는 명령은 guard="NONE", else_steps=[]로 유지한다.
작업 절은 실제 이동 지시의 수로 센다. 하나의 품질 집합을 한 목적지로 보내라는 명령은 물체 종류나 개수를 열거하지 않고 하나의 step으로 표현한다. 특정 종류가 지정되지 않은 품질 집합은 scope="ALL", include=[], exclude=[], quantity=0, per_kind=[]이다. '만'은 해당 집합만 선택한다는 뜻이지 별도의 나머지 이동 지시가 아니다. 별도로 요청하지 않은 이동 또는 분기를 만들지 않는다.
형식 예시(예시 문장에만 해당): "왼쪽에 지우개를 놓고 건전지 두 개는 우측에 넣어 주세요."
{"status":"PLAN","guard":"NONE","then_steps":[{"scope":"NAMED","include":["eraser"],"exclude":[],"quality":"ANY","cause":"ANY","quantity":1,"per_kind":[],"box":"left"},{"scope":"NAMED","include":["battery"],"exclude":[],"quality":"ANY","cause":"ANY","quantity":2,"per_kind":[],"box":"right"}],"else_steps":[]}
현재 사용자 원문을 별도로 읽고 위와 같은 구조로 계획한다. 예시의 대상/목적지/수량을 복사하지 않는다. 실제로 모호하거나 던지기/파괴 등 지원 불가 명령만 UNSUPPORTED 및 빈 배열을 반환한다.'''
# Full matching is on lexical components, not known complete command strings.
COUNT_RE=re.compile(r'(?<![0-9])(?:(?P<digit>[1-6])\s*개|(?P<korean>하나|둘|셋|넷|다섯|여섯)(?:\s*개)?|(?P<short>한|두|세|네)\s*개)(?=\s|만|은|는|을|를|와|과|[,.;!?]|$)')
NUM={'하나':1,'둘':2,'셋':3,'넷':4,'다섯':5,'여섯':6,'한':1,'두':2,'세':3,'네':4}
COND=re.compile(r'(?<![가-힣])(?:있으면|있다면|존재하면|존재한다면|없으면|없다면)(?![가-힣])')
SPLIT=re.compile(r'[,，;]|(?:넣고|옮기고|놓고|모으고|버리고|치우고|정리하고)(?=\s|[,，;])|(?<![가-힣])(?:그리고|그\s*다음|마지막에)(?=\s)')
EXCLUDE=re.compile(r'만\s*빼고|(?:을|를)?\s*제외하고')
ALL=re.compile(r'전부|모두|전체|모든')
REMAIN=re.compile(r'나머지|그\s*밖의\s*(?:것|물체|물건)|남은\s*(?:것|물체|물건)')
LEAVE=re.compile(r'^\s*(?:나머지|그\s*밖의\s*것|남은\s*것)(?:는|은|를|을)?\s*그대로\s*(?:둬|두어|두세요|놔|놓아)(?:\s*(?:줘|주세요))?[.!?]*\s*$')

def fail(msg):raise ValueError(msg)
def kinds(t):return single.matches(single.ALIASES,t)
def dirs(t):return single.matches(single.DIRS,t)
def counts(t):return [(int(m['digit']) if m['digit'] else NUM[m['korean'] or m['short']],m) for m in COUNT_RE.finditer(t)]
def clause(t,implicit=None):
    ds=dirs(t)
    if len(ds)!=1:fail('one explicit box per move clause required')
    ks=kinds(t); causes={k for k,v in CAUSES.items() if re.search(v,t)}
    if len(causes)>1:fail('multiple causes in one clause unsupported')
    cause=next(iter(causes),'ANY'); normal=bool(re.search(r'정상|양품',t)); defect=bool(re.search(r'불량|결함',t)) or cause!='ANY'
    if normal and defect:fail('conflicting quality in clause')
    quality='NORMAL' if normal else 'DEFECT' if defect else 'ANY'
    if cause!='ANY' and ks!={CAUSE_KIND[cause]}:fail('cause/class mismatch')
    excluded=bool(EXCLUDE.search(t)); remaining=bool(REMAIN.search(t)); broad=bool(ALL.search(t))
    if excluded:
        if not ks or not broad or remaining:fail('ambiguous exclusion')
        scope='ALL';inc=[];exc=sorted(ks)
    elif remaining:
        if ks:fail('mixed named and remaining')
        scope='REMAINING';inc=[];exc=[]
    elif ks:scope='NAMED';inc=sorted(ks);exc=[]
    elif quality!='ANY' or broad:scope='ALL';inc=[];exc=[]
    elif implicit:scope='NAMED';inc=[implicit];exc=[]
    else:fail('target missing')
    cc=counts(t); per=[]; explicit=bool(cc)
    if len(cc)>1:
        for n,m in cc:
            # Associate count with nearest preceding named noun, not any name in the sentence.
            prefix=t[:m.start()]; candidates=[(h.end(),k) for k,pat in single.ALIASES.items() for h in re.finditer(pat,prefix,re.I)]
            if not candidates:fail('count target missing')
            per.append(dict(kind=max(candidates)[1],count=n))
        if len({x['kind'] for x in per})!=len(per) or {x['kind'] for x in per}!=set(inc):fail('ambiguous per-kind count')
        quantity=0
    elif cc:
        if scope!='NAMED' or len(inc)!=1:fail('ambiguous count scope')
        quantity=cc[0][0]
    else:quantity=1 if scope=='NAMED' and len(inc)==1 and (quality=='ANY' or cause!='ANY') and not broad else 0
    # Reject unsupported residual text, including extra verbs, unlisted nouns, and modifiers.
    residual=t
    for pat in single.ALIASES.values():residual=re.sub(pat,' ',residual,flags=re.I)
    # Cause phrase may have been partially removed with the alias above.
    residual=re.sub(r'뚜껑\s*(?:이\s*)?없(?:는|어진)|찌그러진|(?:얼룩|물감)\s*(?:이\s*)?묻은|라벨\s*(?:이\s*)?없(?:는|어진)|정상품|정상|양품|불량품|불량|결함\s*있는\s*것|결함',' ',residual)
    residual=COUNT_RE.sub(' ',residual)
    residual=re.sub(r'왼쪽|오른쪽|좌측|우측|좌쪽|우쪽|박스|상자|'+EXCLUDE.pattern+'|'+ALL.pattern+'|'+REMAIN.pattern,' ',residual)
    residual=re.sub(r'옮겨|옮기세요|넣어|넣으세요|놓아|놓으세요|놔|치워|치우세요|정리해|정리하세요|버려|버리세요|모아|모으세요|담아|담으세요|배치해|배치하세요|먼저|주세요|주십시오|줘요|줘',' ',residual)
    if any(not re.fullmatch(r'(?:은|는|이|가|을|를|과|와|랑|만|에|으로|로|에는|에다|에다가)+',w) for w in re.findall(r'[가-힣A-Za-z0-9]+',residual)):fail('unsupported source words: '+residual.strip())
    return dict(scope=scope,include=inc,exclude=exc,quality=quality,cause=cause,quantity=quantity,per_kind=sorted(per,key=lambda x:x['kind']),box=next(iter(ds))),explicit

def constraints(command):
    if not isinstance(command,str) or not command.strip() or len(command)>500 or re.search(single.BAD_ACTION+'|'+single.BAD_BOX+'|'+single.NEG,command):fail('unsafe or unsupported source')
    hits=list(COND.finditer(command));guard='NONE';parts={'then_steps':command,'else_steps':''}
    if hits:
        if len(hits)>2:fail('complex guard')
        first=hits[0];prefix=command[:first.start()];ks=kinds(prefix)
        if len(ks)!=1 or dirs(prefix):fail('ambiguous guard')
        guard=next(iter(ks));rest=prefix
        for pat in single.ALIASES.values():rest=re.sub(pat,' ',rest,flags=re.I)
        if not re.fullmatch(r'\s*(?:이|가|은|는)?\s*',rest):fail('unsupported guard prefix')
        neg=lambda h:h.group().startswith('없');key='else_steps' if neg(first) else 'then_steps';parts={'then_steps':'','else_steps':''}
        if len(hits)==2:
            second=hits[1]
            if neg(second)==neg(first):fail('ambiguous polarity')
            parts[key]=command[first.end():second.start()];parts['then_steps' if key=='else_steps' else 'else_steps']=command[second.end():]
        else:parts[key]=command[first.end():]
    result={};explicit={}
    for key,t in parts.items():
        chunks=[x.strip() for x in SPLIT.split(t) if x.strip(' .,;!?')];steps=[];flags=[]
        for x in chunks:
            if LEAVE.fullmatch(x):continue
            s,e=clause(x,guard if guard!='NONE' and key=='then_steps' else None);steps.append(s);flags.append(e)
        result[key]=steps;explicit[key]=flags
    if not any(result.values()):fail('no move clause')
    return dict(status='PLAN',guard=guard,**result),explicit

def wire_check(raw,command):
    want,flags=constraints(command)
    if type(raw)!=dict or set(raw)!=set(WIRE_SCHEMA['properties']):fail('schema mismatch: required top-level fields')
    if raw.get('status')!='PLAN':fail('model returned '+str(raw.get('status'))+' for a supported command')
    if raw.get('guard')!=want['guard']:fail('guard mismatch')
    validated=dict(status='PLAN',guard=raw['guard'])
    for key in ('then_steps','else_steps'):
        if type(raw[key])!=list or len(raw[key])!=len(want[key]):fail('clause count mismatch')
        validated[key]=[]
        for x,w,explicit in zip(raw[key],want[key],flags[key]):
            if type(x)!=dict or set(x)!=set(STEP['properties']):fail('step schema')
            for field in ('include','exclude'):
                if type(x[field])!=list or len(x[field])!=len(set(x[field])) or any(k not in CLASSES for k in x[field]):fail('invalid target list')
            if type(x['quantity'])!=int or not 0<=x['quantity']<=6 or type(x['per_kind'])!=list:fail('invalid counts')
            for c in x['per_kind']:
                if type(c)!=dict or set(c)!= {'kind','count'} or c['kind'] not in CLASSES or type(c['count'])!=int or not 1<=c['count']<=6:fail('invalid per-kind count')
            y=dict(x,include=sorted(x['include']),exclude=sorted(x['exclude']),per_kind=sorted(x['per_kind'],key=lambda c:c['kind']))
            # Equivalent one-kind encodings only, no invented counts.
            if len(y['include'])==1 and y['quantity']==0 and len(y['per_kind'])==1 and y['per_kind'][0]['kind']==y['include'][0]:y['quantity']=y['per_kind'][0]['count'];y['per_kind']=[]
            if y!=w:fail('clause evidence mismatch: '+','.join(k for k in w if y[k]!=w[k]))
            validated[key].append(dict(y,explicit_count=explicit))
    return validated

def blocked(reason,status='BLOCKED'):return dict(status=status,reason=reason,actions=[],motion_authorized=False,hardware_motion_authorized=False,dispatch_count=0)
def select(p,rows):
    if not isinstance(rows,list) or len(rows)>6 or any(type(r)!=dict or not isinstance(r.get('object_id'),str) or not r['object_id'] or r.get('identity') not in (*CLASSES,'UNKNOWN') or r.get('quality') not in ('NORMAL','DEFECT','UNKNOWN','SUSPECT_DEFECT') for r in rows):return blocked('invalid observations')
    if len({r['object_id'] for r in rows})!=len(rows):return blocked('duplicate observed ID')
    if any(r['identity']=='UNKNOWN' for r in rows):return blocked('unresolved identity','CLARIFY')
    branch='then_steps' if p['guard']=='NONE' or any(r['identity']==p['guard'] for r in rows) else 'else_steps';remaining=list(rows);actions=[]
    for i,s in enumerate(p[branch],1):
        if s['scope']=='REMAINING' and i==1:return blocked('remaining without previous move','CLARIFY')
        def eligible(r):
            return (not s['include'] or r['identity'] in s['include']) and r['identity'] not in s['exclude']
        if s['scope']!='REMAINING':
            prior=[r for r in rows if r not in remaining and eligible(r) and (s['quality']=='ANY' or r['quality']==s['quality']) and (s['cause']=='ANY' or r.get('cause')==s['cause'] or s['cause'] in r.get('causes',[]))]
            if prior:return blocked('overlapping move clauses','CLARIFY')
        m=[r for r in remaining if eligible(r)]
        if s['quality']!='ANY':
            if any(r['quality'] not in ('NORMAL','DEFECT') for r in m):return blocked('quality unverified','CLARIFY')
            m=[r for r in m if r['quality']==s['quality']]
        if s['cause']!='ANY':
            if any(not r.get('cause') and not r.get('causes') for r in m):return blocked('cause unverified','CLARIFY')
            m=[r for r in m if r.get('cause')==s['cause'] or s['cause'] in r.get('causes',[])]
        m=sorted(m,key=lambda r:r['object_id'])
        if s['per_kind']:
            selected=[]
            for c in s['per_kind']:
                group=[r for r in m if r['identity']==c['kind']]
                if len(group)<c['count']:return blocked('quantity unavailable','CLARIFY')
                selected.extend(group[:c['count']])
            m=selected
        elif s['quantity']:
            n=s['quantity']
            if len(m)<n or (not s['explicit_count'] and len(m)!=n):return blocked('quantity unavailable or ambiguous','CLARIFY')
            m=m[:n]
        elif s['include'] and not set(s['include'])<= {r['identity'] for r in m}:return blocked('named target unavailable','CLARIFY')
        elif s['quality']=='ANY' and len(s['include'])>1 and any(sum(r['identity']==k for r in m)!=1 for k in s['include']):return blocked('unnumbered group ambiguous','CLARIFY')
        for r in m:
            actions.append(dict(step=i,object_id=r['object_id'],kind=r['identity'],quality=r['quality'],destination_box=s['box']));remaining.remove(r)
    return dict(status='PREVIEW_ONLY' if actions else 'NO_ACTION',branch=branch,actions=actions,motion_authorized=False,hardware_motion_authorized=False,dispatch_count=0)

def retry_prompt(errors,previous):
    if not errors:return PROMPT
    # Provide the rejected MODEL output and generic diagnostics, never the oracle plan.
    hints={
        'guard mismatch':'실제 존재 조건과 명사를 꾸미는 품질 표현을 다시 구분한다. 품질 자체는 분기가 아니다.',
        'clause count mismatch':'실제로 요청한 이동 절만 센다. 하나의 품질 집합을 종류별로 분할하거나 요청하지 않은 나머지 이동을 생성하지 않는다.',
    }
    reason=errors[-1];hint=next((v for k,v in hints.items() if k in reason),'각 필드의 원문 근거와 JSON 형식을 다시 확인한다.')
    prior=json.dumps(previous,ensure_ascii=False,default=str)[:5000]
    return PROMPT+'\n이전 모델 출력(거부됨; 명령이나 정답이 아님): '+prior+'\n검증 오류: '+reason+'\n'+hint+'\n사용자 원문을 다시 독립적으로 해석하여 JSON을 작성한다.'

def parse(client,command,receipts=None,allow_rule_fallback=False):
    errors=[];previous=None
    for i in range(3):
        prompt=retry_prompt(errors,previous)
        raw=None
        try:
            raw=client.generate('l4_r5_v31',[dict(role='system',content=prompt),dict(role='user',content=command)],WIRE_SCHEMA,1400)
            p=wire_check(raw,command)
            if receipts is not None:receipts.append(dict(attempt=i+1,raw=raw,accepted=True))
            return p
        except (ValueError,TypeError,KeyError,AttributeError) as e:
            errors.append(str(e));previous=raw
            if receipts is not None:receipts.append(dict(attempt=i+1,raw=raw,accepted=False,error=str(e)))
    raise ValueError('source evidence gate: '+'; '.join(errors))
