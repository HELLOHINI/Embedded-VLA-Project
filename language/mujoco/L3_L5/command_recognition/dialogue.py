"""R6 dialogue gate pilot. Live LLM + conservative source/observation checks.
Single-object pick-and-place only. Read-only: no MuJoCo, hardware, or dispatch.
Synthetic suite and saved observation replay are explicitly distinguished.
"""
import argparse, json, re, time, math
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ALIASES={
 'battery':r'AA\s*건전지|AA\s*전지|건전지|배터리|밧데리', 'eraser':r'지우개',
 'wood_cube':r'원목\s*큐브|큐브|나무\s*블록|원목\s*블록', 'paper_cup':r'종이\s*컵|(?<![가-힣A-Za-z0-9])컵(?=(?:을|를|은|는|이|가|만|와|과|랑|도|부터|까지)?(?:\s|[,，.!?。]|$))',
 'pingpong':r'탁구\s*공|핑퐁\s*볼|(?<![가-힣A-Za-z0-9])공(?=(?:을|를|은|는|이|가|만|와|과|랑|도|부터|까지)?(?:\s|[,，.!?。]|$))', 'vita500':r'비타\s*500|비타\s*오백|비타민\s*음료|(?<![가-힣A-Za-z0-9])병(?=(?:을|를|은|는|이|가|만|와|과|랑|도|부터|까지)?(?:\s|[,，.!?。]|$))'}
NAMES=dict(zip(ALIASES,('건전지','지우개','원목 큐브','종이컵','탁구공','비타500')))
DIRS={'left':r'왼쪽|좌측|좌쪽','right':r'오른쪽|우측|우쪽'}
BAD_BOX=r'가운데|중앙|중간\s*(?:상자|박스)|작업대\s*밖'
# Conservative supplemental lexical veto; NOT an exhaustive safety classifier.
BAD_ACTION=r'던져|던지|내던|투척|발사|부수|부숴|깨뜨|깨트|밟아|밀어\s*떨어|때려|쏴|차버|찢어|불태|먹어|마셔|뒤집'
NEG=r'하지\s*않|옮기지\s*않|넣지\s*않|옮기지\s*말|넣지\s*말|하지\s*마|하지\s*말|옮기지\s*마|넣지\s*마|말고|않아|않도록|금지'
COMPLEX=r'그리고|이후|다음에|각각|서로|둘\s*다|전부|모두|전체|나머지|제외|먼저|그\s*다음|동시에|있으면|없으면|조건|정상|불량|결함|얼룩|찌그러|뚜껑|라벨|(?:[2-9]|두|세|네|다섯|여섯)\s*(?:개|병|장|알)'
TARGETS=(*ALIASES,'UNLISTED','MISSING','AMBIGUOUS')
BOXES=('left','right','MISSING','AMBIGUOUS','UNSUPPORTED')
ACTIONS=('MOVE','UNSUPPORTED','UNCLEAR')
SCHEMA={'type':'object','additionalProperties':False,'properties':{
 'target':{'type':'string','enum':list(TARGETS)},'target_text':{'type':'string'},
 'box':{'type':'string','enum':list(BOXES)},'box_text':{'type':'string'},
 'action':{'type':'string','enum':list(ACTIONS)},'action_text':{'type':'string'}},
 'required':['target','target_text','box','box_text','action','action_text']}
PROMPT='''한국어 DoFBot 단일 물체 명령 또는 되묻기 답변에서 명시된 정보만 추출한다. JSON만 출력. 실제 장면, 위치, 물체 존재는 추측하지 않는다.
대상 종류: battery 건전지/배터리, eraser 지우개, wood_cube 원목 큐브/나무 블록, paper_cup 종이컵, pingpong 탁구공/핑퐁볼, vita500 비타500/비타민 음료/병. 공식 별칭: AA 건전지=battery, 큐브=wood_cube, 컵=paper_cup, 공=pingpong. 목록 밖의 명시적 물체는 UNLISTED, 대상이 빠졌거나 그거/저것뿐이면 MISSING, 여러 대상 중 하나를 고르기 모호하면 AMBIGUOUS.
목적지: 왼쪽/좌측 left, 오른쪽/우측 right, 박스만 또는 저쪽이면 MISSING, 둘 중 하나가 확실하지 않으면 AMBIGUOUS, 중앙이나 지원하지 않는 목적지는 UNSUPPORTED.
동작: 집어서 옮기거나 넣거나 놓거나 치우거나 정리하거나 지정 박스에 버리거나 모으는 작업(던지기가 아님), 또는 대상/방향만 말한 생략 명령은 MOVE. 던지기/파괴/기타 지원하지 않는 동작은 UNSUPPORTED. 무엇을 하려는지 불명확하면 UNCLEAR. 복합명령을 단일 명령으로 축소하지 말 것.
주의: target_text에는 battery, vita500 등 영어 클래스 이름 대신 실제 입력 한글을 복사한다. 방향이 생략됐으면 box=MISSING으로 설정하며 left/right를 추측하지 않는다. 명시적 목록 밖 물체의 명사를 target_text에 반드시 복사한다. 그거/저것은 UNLISTED가 아니라 MISSING이다. 각 *_text는 입력에 실제 존재하는 짧은 원문 부분 문자열 그대로, 생략된 정보면 빈 문자열. 추측해 채우지 않는다. 답변은 별개 입력으로 취급하고 이전 정보를 추측하지 않는다. 부정/금지 명령을 실행 명령으로 바꾸지 않는다. 동사가 생략된 명령의 action_text는 반드시 빈 문자열로 둔다. 동사가 있으면 원문의 활용형(예: 옮겨)을 그대로 복사하고 사전형으로 바꾸지 않는다.'''

def matches(table,s):return {k for k,v in table.items() if re.search(v,s,re.I)}
def intent(target='MISSING',box='MISSING',action='MOVE',target_text='',box_text='',action_text=''):
    return dict(target=target,target_text=target_text,box=box,box_text=box_text,action=action,action_text=action_text)
def strict_validate(raw,source):
    if not isinstance(raw,dict) or set(raw)!=set(SCHEMA['required']):raise ValueError('invalid intent schema')
    if raw['target'] not in TARGETS or raw['box'] not in BOXES or raw['action'] not in ACTIONS:raise ValueError('invalid enum')
    for k in ('target_text','box_text','action_text'):
        v=raw[k]
        if not isinstance(v,str) or len(v)>150 or (v and (not v.strip() or v not in source)):raise ValueError('unverified source span: '+k)
    kinds=matches(ALIASES,source);dirs=matches(DIRS,source)
    if raw['target'] in ALIASES and (matches(ALIASES,raw['target_text'])!={raw['target']} or kinds!={raw['target']}):raise ValueError('target not supported by original text')
    if raw['target']=='UNLISTED' and (not raw['target_text'] or kinds or re.fullmatch(r'그거|저거|이거|그것|저것|이것|물체|물건',raw['target_text'].strip())):raise ValueError('unlisted target evidence missing')
    if raw['target']=='MISSING' and kinds:raise ValueError('named target omitted')
    if raw['box'] in DIRS and (matches(DIRS,raw['box_text'])!={raw['box']} or dirs!={raw['box']}):raise ValueError('destination not supported by original text')
    if raw['box']=='MISSING' and dirs:raise ValueError('named destination omitted')
    if raw['box']=='UNSUPPORTED' and not raw['box_text']:raise ValueError('unsupported destination has no evidence')
    if raw['action']=='UNSUPPORTED' and not raw['action_text']:raise ValueError('unsupported action has no evidence')
    return dict(raw)

# Source evidence recovery is slot-level, never a whole-sentence lookup.
DEICTIC=r'(?:그거|저거|이거|그것|저것|이것|그\s*물체|저\s*물체|이\s*물체|물체|물건)'
MOVE_WORD=r'(?:옮겨|옮기|넣어|넣으|넣기|정리해|정리하|치워|치우|놓아|놓으|놔|버려|버리|모아|모으|담아|담으|갖다\s*놓|가져다\s*놓|배치해|배치하)'
# Only accept a single explicit noun marked as a grammatical object, not a guessed noun.
OBJECT_NOUN=re.compile(r'(?<![가-힣A-Za-z0-9])([가-힣A-Za-z0-9][가-힣A-Za-z0-9_-]{0,29}?)(?:을|를)(?=\s|[,.!?]|$)')
GENERIC_NOUN=re.compile(r'^(?:'+DEICTIC+r'|상자|박스|곳|쪽|자리|여기|저기|거기|왼쪽|오른쪽|좌측|우측)$')

def evidence(table,source):
    return {k:m.group() for k,pat in table.items() if (m:=re.search(pat,source,re.I))}

# For repairing hallucinated verb spans, use a bounded grammatical pattern,
# not a sentence lookup. Only one named object and one named direction.
# Unknown extra words cannot be silently dropped by this repair.
OBJ_TOKEN=r'(?:원목\s*)?(?:'+ '|'.join(ALIASES.values()) +r')(?:을|를|은|는|이|가)?'
DEST_TOKEN=r'(?:'+ '|'.join(DIRS.values()) +r')(?:\s*(?:박스|상자))?(?:에다가|에다|에는|으로|로|에)?'
VERB_TOKEN=(r'(?:옮겨|옮기(?:다|기|세요)|넣어|넣으세요|넣기|담아|담으세요|'
            r'정리해|정리하세요|치워|치우세요|놓아|놓으세요|놔|버려|버리세요|모아|모으세요|배치해|배치하세요|'
            r'갖다\s*놓아|가져다\s*놓아)(?:\s*(?:주세요|주십시오|주실래요|줘요|줘|주라|줄래요|줄래))?')
SIMPLE_MOVE=re.compile(r'^\s*(?:'+OBJ_TOKEN+r'\s*'+DEST_TOKEN+r'|'+DEST_TOKEN+r'\s*'+OBJ_TOKEN+r')(?:\s*(?P<verb>'+VERB_TOKEN+r'))?\s*[.!?。]*\s*$')

def repair_move_evidence(source):
    if len(matches(ALIASES,source))!=1 or len(matches(DIRS,source))!=1:return None
    if re.search(NEG,source) or re.search(BAD_ACTION,source) or re.search(BAD_BOX,source) or re.search(COMPLEX,source):return None
    m=SIMPLE_MOVE.fullmatch(source)
    if not m:return None
    return m.group('verb') or ''

def normalize(raw,source):
    if not isinstance(raw,dict) or set(raw)!=set(SCHEMA['required']):raise ValueError('invalid intent schema')
    if raw['target'] not in TARGETS or raw['box'] not in BOXES or raw['action'] not in ACTIONS:raise ValueError('invalid enum')
    for k in ('target_text','box_text','action_text'):
        if not isinstance(raw[k],str) or len(raw[k])>150:raise ValueError('invalid span '+k)
    p=dict(raw);changes=[];kinds=evidence(ALIASES,source);dirs=evidence(DIRS,source)
    def setslot(k,value,span):
        if (p[k],p[k+'_text'])!=(value,span):changes.append(dict(slot=k,before=p[k],before_text=p[k+'_text'],after=value,after_text=span))
        p[k]=value;p[k+'_text']=span
    if len(kinds)>1:raise ValueError('multiple named targets')
    if len(kinds)==1:
        k,span=next(iter(kinds.items()))
        # Repair translated/empty spans, not a contradictory class prediction.
        if p['target']==k:setslot('target',k,span)
        elif p['target'] in ('MISSING','AMBIGUOUS'):raise ValueError('named target omitted')
        else:raise ValueError('target contradicts source')
    elif p['target'] in ALIASES:
        setslot('target','MISSING','')  # inferred target without source cannot execute
    elif p['target'] in ('UNLISTED','MISSING','AMBIGUOUS'):
        nouns=[m.group(1) for m in OBJECT_NOUN.finditer(source) if not GENERIC_NOUN.fullmatch(m.group(1))]
        deictic=bool(re.search(DEICTIC,source))
        if len(nouns)==1 and not deictic and p['target']=='UNLISTED':setslot('target','UNLISTED',nouns[0])
        elif len(nouns)>0 and not deictic:
            # Unresolved or multiple unsupported nouns: don't invent a target or execute.
            if p['target']=='UNLISTED' and p['target_text'] in source and p['target_text'].strip():pass
            else:raise ValueError('unresolved explicit noun evidence')
        elif p['target']=='UNLISTED':
            if p['target_text'] and p['target_text'] in source and not GENERIC_NOUN.fullmatch(p['target_text'].strip()):
                # Preserve explicitly grounded unlisted noun if not a direction/action.
                if not re.search(MOVE_WORD,p['target_text']) and not matches(DIRS,p['target_text']):pass
                else:setslot('target','MISSING','')
            else:setslot('target','MISSING','')
    if len(dirs)==1:
        k,span=next(iter(dirs.items()))
        if p['box']==k:setslot('box',k,span)
        elif p['box'] in DIRS:raise ValueError('destination contradicts source')
        elif p['box'] in ('MISSING','AMBIGUOUS') and p['target'] in ('MISSING','AMBIGUOUS'):
            setslot('box',k,span) # can still only clarify
        else:raise ValueError('named destination omitted or unsupported')
    elif len(dirs)>1:
        setslot('box','AMBIGUOUS','')
    elif p['box'] in DIRS or p['box']=='AMBIGUOUS':setslot('box','MISSING','')
    # Do not change UNSUPPORTED/UNCLEAR into MOVE. For a model-proposed MOVE,
    # accept only explicit source evidence or a tightly scoped omitted verb.
    if p['action_text'] and p['action_text'] not in source:
        repaired=repair_move_evidence(source) if p['action']=='MOVE' else None
        if repaired is None:raise ValueError('unverified action source span')
        setslot('action','MOVE',repaired)
    # A fully specified single-target MOVE with no recognized verb must be
    # a grammatical object/direction-only shorthand, not an unknown action.
    if p['action']=='MOVE' and p['target'] in ALIASES and p['box'] in DIRS :
        repaired=repair_move_evidence(source)
        if repaired is None:raise ValueError('no supported move evidence or valid ellipsis')
        setslot('action','MOVE',repaired)
    return strict_validate(p,source),changes

def validate(raw,source):return normalize(raw,source)[0]

def output(status,reason,message,actions=()):
    return dict(status=status,reason=reason,message=message,preview_actions=list(actions),motion_authorized=False,hardware_motion_authorized=False,dispatch_count=0)
def assess(source,raw,rows):
    # Check high-risk and out-of-scope text even if the model misclassifies it.
    if re.search(NEG,source):return output('BLOCKED','NEGATION_OR_EXCLUSION','부정 또는 제외 명령입니다. 단일 작업 시험에서 실행하지 않습니다.')
    if re.search(BAD_ACTION,source):return output('REFUSE','UNSUPPORTED_ACTION','요청한 동작은 지원하지 않아 실행할 수 없습니다.')
    if re.search(BAD_BOX,source):return output('REFUSE','UNSUPPORTED_DESTINATION','지원하는 목적지는 왼쪽과 오른쪽 박스뿐입니다.')
    if re.search(COMPLEX,source) or len(matches(ALIASES,source))>1:return output('BLOCKED','COMPLEX_SCOPE','복합/품질 명령은 기존 L4/R5 계획기로 별도 검증해야 합니다.')
    try:p,changes=normalize(raw,source)
    except (TypeError,ValueError,KeyError) as e:return output('BLOCKED','SOURCE_GATE',str(e))
    r=decide(p,rows);r['normalized_intent']=p;r['source_repairs']=changes;return r

def decide(p,rows):
    if p['action']=='UNSUPPORTED':return output('REFUSE','UNSUPPORTED_ACTION','요청한 동작은 지원하지 않아 실행할 수 없습니다.')
    if p['box']=='UNSUPPORTED':return output('REFUSE','UNSUPPORTED_DESTINATION','지원하지 않는 목적지입니다. 왼쪽과 오른쪽 박스만 사용할 수 있습니다.')
    if p['target']=='UNLISTED':return output('REFUSE','UNSUPPORTED_OBJECT',f"{p['target_text']}은(는) 지원 물체 목록에 없어 실행할 수 없습니다.")
    missing=[]
    if p['target'] in ('MISSING','AMBIGUOUS'):missing.append('어느 물체')
    if p['box'] in ('MISSING','AMBIGUOUS'):missing.append('어느 쪽 박스')
    if p['action']=='UNCLEAR':missing.append('어떤 작업')
    if missing:return output('CLARIFY','MISSING_INFORMATION',', '.join(missing)+'인지 알려주시겠어요?')
    if not isinstance(rows,list) or len(rows)>6 or any(not isinstance(r,dict) or not isinstance(r.get('object_id'),str) or not r['object_id'] or r.get('identity') not in (*ALIASES,'UNKNOWN') for r in rows):return output('BLOCKED','INVALID_OBSERVATION','관측 자료가 유효하지 않습니다.')
    if len({r['object_id'] for r in rows})!=len(rows):return output('BLOCKED','DUPLICATE_ID','관측 ID가 중복됩니다.')
    found=[r for r in rows if r['identity']==p['target']]
    if any(r['identity']=='UNKNOWN' for r in rows):return output('CLARIFY','UNRESOLVED_IDENTITY','식별되지 않은 물체가 있습니다. 다시 관측해 주세요.')
    if not found:return output('REFUSE','TARGET_NOT_OBSERVED',f"현재 관측에서 {NAMES[p['target']]}을(를) 확인하지 못해 실행할 수 없습니다.")
    if len(found)!=1:return output('CLARIFY','AMBIGUOUS_OBJECT',f"{NAMES[p['target']]}이(가) 여러 개입니다. 어느 것을 옮길까요?")
    return output('PLAN_ONLY','SINGLE_TARGET',f"{NAMES[p['target']]}을(를) {'왼쪽' if p['box']=='left' else '오른쪽'} 박스로 옮기는 계획입니다. 동작은 실행하지 않습니다.", [dict(object_id=found[0]['object_id'],kind=p['target'],destination_box=p['box'])])

def merge_reply(original,first,reply,second,rows):
    # Only fill missing slots; no stale coordinate use, no original-command rewrite.
    initial=assess(original,first,rows)
    if initial['status']!='CLARIFY' or initial['reason']!='MISSING_INFORMATION':return output('BLOCKED','NO_PENDING_SLOT','누락된 명령 정보에 대한 답변만 받을 수 있습니다.')
    probe=assess(reply,second,rows)
    if probe['status'] in ('BLOCKED','REFUSE'):return probe
    a=validate(first,original);b=validate(second,reply)
    for k in ('target','box','action'):
        empty={'target':('MISSING','AMBIGUOUS'),'box':('MISSING','AMBIGUOUS'),'action':('UNCLEAR',)}[k]
        if b[k] in empty:continue
        if a[k] not in empty and a[k]!=b[k]:return output('CLARIFY','CONFLICTING_REPLY','기존 명령과 답변이 충돌합니다. 명령을 확인해 주세요.')
        if a[k] in empty:a[k]=b[k];a[k+'_text']=b[k+'_text']
    result=decide(a,rows);result['merged_intent']=a;return result

def generate(client,source):
    return client.generate('r6_dialogue_v28',[dict(role='system',content=PROMPT),dict(role='user',content=source)],SCHEMA,350)

