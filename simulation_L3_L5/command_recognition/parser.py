"""Read-only hybrid proposal parser: narrow equivalent-encoding normalization,
then independent LLM clause retry or legacy LLM schema retry. Never executes.
"""
import copy, json, re
from . import schema as compact
from . import source_validation as base
from .schema import WIRE_SCHEMA, CLASSES, CAUSES, constraints, select
PROMPT=compact.PROMPT+'\nrest는 실제로 앞 작업 이후 남은 물체를 이동할 때만 true다. 전체 집합은 targets=[]와 rest=false, 제외 집합은 exclude에만 제외 대상을 명시한다. count=0은 수량 미지정이다.'
FOCUS='''한국어 이동 지시의 한 절을 읽고 JSON 계획을 출력한다. 이 절의 의미만 추출하며 앞 절 물체명을 상속하지 않는다. 실제 존재 여부나 개수는 추측하지 않는다.
물체: 건전지/배터리/AA 건전지=battery, 지우개=eraser, 큐브/원목 큐브/나무 블록=wood_cube, 병/비타민 음료/비타500=vita500, 공/탁구공=pingpong, 컵/종이컵=paper_cup. 좌측/왼쪽=left, 우측/오른쪽=right.
이 호출은 조건 분기가 없는 하나의 이동 절만 처리한다. guard=NONE, moves 원소 하나, when=always. targets는 실제로 지목한 이동 종류만; 제외할 종류는 exclude에만 넣는다. 종류 미지정 전체 또는 품질 집합은 targets=[]. rest=true는 나머지 물체를 이동하라는 절에만 사용. rest와 targets/exclude는 동시에 쓰지 않는다. 모두/전부는 rest=false. count는 명시 수량, 미지정 0; per_kind는 종류마다 수량이 명시된 경우만 채운다. state=ANY/NORMAL/DEFECT 또는 cap_missing(뚜껑 없음), dent(찌그러진 공), surface_mark(얼룩), deformation(찌그러진 컵), label_missing_or_damaged(라벨 없음). 상태를 나타내는 수식어는 존재 조건이 아니다. box는 이 절의 방향이다. 원문에 없는 종류, 상태, 방향은 만들지 않는다. JSON만 출력.'''

def normalize(raw,command):
    """Normalize only recognized encodings; do not replace target, state, box,
    count, guard or missing moves with source-derived answers."""
    p=copy.deepcopy(raw);notes=[]
    if type(p)!=dict or p.get('guard')!='NONE' or type(p.get('moves'))!=list:return p,notes
    # Original source validation is independent; only use its syntactic clause
    # boundaries here, not expected target/destination plans.
    if base.COND.search(command):return p,notes
    chunks=[x.strip() for x in base.SPLIT.split(command) if x.strip(' .,;!?')]
    leaves=[x for x in chunks if base.LEAVE.fullmatch(x)]
    chunks=[x for x in chunks if not base.LEAVE.fullmatch(x)]
    if len(chunks)!=len(p['moves']):return p,notes
    universe=set(CLASSES)
    for i,(x,t) in enumerate(zip(p['moves'],chunks)):
        if type(x)!=dict or set(x)!=set(compact.MOVE['properties']):continue
        if type(x['targets'])!=list or type(x['exclude'])!=list or any(type(v)!=str or v not in universe for v in x['targets']+x['exclude']):continue
        if len(set(x['targets']))!=len(x['targets']) or len(set(x['exclude']))!=len(x['exclude']) or type(x['rest'])!=bool:continue
        inc,exc=set(x['targets']),set(x['exclude']);before=copy.deepcopy(x)
        # Explicit leave clause does not request moving the remainder. Preserve the
        # model's named target/count and let the full source gate check them.
        if len(chunks)==1 and leaves and inc and not exc and x['rest'] and type(x['count'])==int and x['count']>0 and not x['per_kind']:
            x['rest']=False
        # Closed six-class universe: enumeration of all eligible kinds is equivalent
        # to a wildcard ONLY when the original clause explicitly denotes all.
        if base.ALL.search(t) and not base.REMAIN.search(t) and not x['per_kind'] and type(x['count'])==int and x['count'] in (0,-1):
            if not base.EXCLUDE.search(t) and not exc and inc in (set(),universe):
                x['targets']=[];x['rest']=False
            elif base.EXCLUDE.search(t) and exc and inc in (set(),universe,universe-exc):
                x['targets']=[];x['rest']=False
        # Explicit enumeration of the entire closed universe is equivalent to
        # an unqualified quality set. Do not broaden a subset, drop a named
        # restriction, change quality, or infer a missing move from the source.
        if (inc==universe and not exc and x['rest'] is False
                and x['state'] in ('NORMAL','DEFECT')
                and type(x['count'])==int and x['count'] in (0,-1)
                and x['per_kind']==[] and not base.kinds(t)
                and not base.REMAIN.search(t) and not base.EXCLUDE.search(t)
                and re.search(r'정상|양품|불량|결함',t)):
            x['targets']=[]
        # Rest after a prior named group: redundant explicit exclusion is equivalent
        # only for the exact preceding group with no quantity/quality restriction.
        if i==1 and base.REMAIN.search(t) and x['rest'] and not inc and exc and x['count']==0 and not x['per_kind']:
            prev=p['moves'][0]
            if type(prev)==dict and type(prev.get('targets'))==list and set(prev['targets'])==exc and len(exc)>1 and prev.get('count')==0 and prev.get('per_kind')==[] and prev.get('state')=='ANY' and prev.get('exclude')==[] and prev.get('rest') is False:
                x['exclude']=[]
        if x!=before:notes.append(dict(move=i+1,before=before,after=copy.deepcopy(x)))
    return p,notes

def wire_check(raw,command):
    normalized,_=normalize(raw,command)
    return compact.wire_check(normalized,command)

def parse(client,command,receipts=None,allow_rule_fallback=False):
    # Fail closed on unsupported source before invoking any model.
    constraints(command)
    errors=[]
    def log(stage,raw,accepted,error=None,**extra):
        if receipts is not None:receipts.append(dict(attempt=len(receipts)+1,stage=stage,raw=raw,accepted=accepted,error=error,**extra))
    raw=None
    try:
        raw=client.generate('l4_r5_v34_full',[dict(role='system',content=PROMPT),dict(role='user',content=command)],WIRE_SCHEMA,1400)
        p,notes=normalize(raw,command);checked=compact.wire_check(p,command);log('full',raw,True,normalized=notes);return checked
    except (ValueError,TypeError,KeyError,AttributeError) as e:
        errors.append(str(e));log('full',raw,False,str(e))
    # Recover with new LLM inference, NOT the source validator's expected plan.
    # Only unconditional commands are segmented; conditional scope stays intact.
    if not base.COND.search(command):
        chunks=[x.strip() for x in base.SPLIT.split(command) if x.strip(' .,;!?') and not base.LEAVE.fullmatch(x.strip())]
        if 1<=len(chunks)<=6:
            combined=dict(guard='NONE',moves=[])
            try:
                for chunk in chunks:
                    raw=None
                    raw=client.generate('l4_r5_v34_clause',[dict(role='system',content=FOCUS),dict(role='user',content=chunk)],WIRE_SCHEMA,700)
                    log('clause_proposal',raw,None,source_clause=chunk)
                    if type(raw)!=dict or set(raw)!={'guard','moves'} or raw['guard']!='NONE' or type(raw['moves'])!=list or len(raw['moves'])!=1:raise ValueError('clause proposal must contain one unconditional move')
                    combined['moves'].extend(raw['moves'])
                p,notes=normalize(combined,command);checked=compact.wire_check(p,command);log('clause_combined',combined,True,normalized=notes);return checked
            except (ValueError,TypeError,KeyError,AttributeError) as e:
                errors.append(str(e));log('clause_combined',combined,False,str(e))
    # Alternate already-tested V31 representation; one actual model call.
    raw=None
    try:
        raw=client.generate('l4_r5_v34_legacy',[dict(role='system',content=base.PROMPT),dict(role='user',content=command)],base.WIRE_SCHEMA,1400)
        checked=base.wire_check(raw,command);log('legacy',raw,True);return checked
    except (ValueError,TypeError,KeyError,AttributeError) as e:
        errors.append(str(e));log('legacy',raw,False,str(e))
    raise ValueError('source evidence gate: '+'; '.join(errors))
