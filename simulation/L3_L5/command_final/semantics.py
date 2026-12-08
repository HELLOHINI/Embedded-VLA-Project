"""Compositional, full-consumption source grammar and strict semantic equivalence.
No command-answer lookup. No camera or simulator dependency. Unsupported scope fails closed.
"""
import re, json
from . import vocabulary as v
from command_recognition.dialogue import BAD_ACTION, BAD_BOX, NEG

class SourceError(ValueError):
    def __init__(self,message,status='REFUSE'):super().__init__(message);self.status=status

def fail(message,status='REFUSE'):raise SourceError(message,status)
def selector(kind='ANY',quality='ANY',cause='ANY',count=0):return dict(kind=kind,quality=quality,cause=cause,count=count)
def move(targets,box,exclude=(),remaining=False,total=0):return dict(targets=list(targets),exclude=list(exclude),remaining=remaining,total=total,box=box)
def plan(guard=None,then=(),otherwise=()):return dict(guard=guard,then_steps=list(then),else_steps=list(otherwise))

LEX=[]
def add(tag,value,pattern):LEX.append((re.compile(pattern,re.I),tag,value))
for table,tag in [(v.ALIASES,'KIND'),(v.CAUSES,'CAUSE'),(v.DIRECTIONS,'BOX')]:
    for key,aliases in table.items():
        for alias in aliases:add(tag,key,v.word_pattern(alias))
for tag,val,aliases in [('QUALITY','NORMAL',v.NORMAL),('QUALITY','DEFECT',v.DEFECT),('DENT','DENT',('찌그러진',)),('ALL',None,('전부','모두','전체','모든','다')),('REST',None,('나머지','그 밖의 것','그 밖의 물체','그 밖의 물건','남은 것','남은 물체','남은 물건')),('EXCLUDE',None,('제외하고','빼고','제외한')),('IN',None,('중에서','중')),('AND',None,('이랑','랑','와','과','및','·')),('SEQ',None,('그리고','그 다음','그다음','마지막에','이후','다음에')),('FIRST',None,('먼저','우선')),('PART',None,('도','으로는','에다가','에는','으로','로는','에다','은','는','이','가','을','를','만','로','에')),('PLACE',None,('상자 안','박스 안','상자','박스')),('DEICTIC',None,('그거','저거','이거','그것','저것','이것','그 물체','저 물체','이 물체','저쪽','그쪽')),('HELD',None,('잡고 있는 물체','들고 있는 물체','쥐고 있는 물체')),('PICK',None,('집어','잡아','집으세요','잡으세요')),('PREPICK',None,('집어서','잡아서'))]:
    for a in aliases:add(tag,val,v.word_pattern(a))
add('GENERIC',None,r'물체|물건')
add('SOFT',None,r'좀')
add('PRIORITY',None,r'부터')
add('COND','present',r'있으면|있다면|존재하면|존재한다면')
add('COND','absent',r'없으면|없다면')
add('SEP',None,r'[,，;]')
add('END',None,r'[.!?。！？]+')
add('CONNECT',None,r'넣고|옮기고|놓고|모으고|버리고|치우고|정리하고|담고|보내고')
add('VERB',None,r'(?:이동시켜|이동시키세요|이동해|이동하세요|옮겨|옮기세요|넣어|넣으세요|놓아|놓으세요|놔|치워|치우세요|정리해|정리하세요|버려|버리세요|모아|모으세요|담아|담으세요|보내|분류해|배치해|배치하세요)(?:\s*(?:주시면\s*돼요|주시겠어요|달라고|주십시오|주세요|주실래요|줘요|줄래요|줄래|주라|줘|요))?')
add('POLITE',None,r'주십시오|주세요|줘요|줘|요')
add('COUNT',None,r'(?:[0-9]+|한|두|세|네|다섯|여섯)\s*(?:개|종)|하나|둘|셋|넷')
add('LEAVE',None,r'그대로\s*(?:둬|두어|두세요|놔|놓아)(?:\s*(?:줘|주세요))?')
# Explicit unsupported objects are not silently treated as missing target.
UNLISTED_OBJECTS = r'드라이버|나사|볼펜|렌치|가위|망치|칼'
add('UNLISTED', None, UNLISTED_OBJECTS)

def tokenize(text):
    if not isinstance(text,str) or not text.strip() or len(text)>500:fail('빈 명령 또는 길이 제한 초과')
    if re.search(BAD_ACTION+'|'+BAD_BOX+'|'+NEG,text):fail('지원하지 않는 동작 또는 목적지입니다.')
    out=[];p=0
    while p<len(text):
        if text[p].isspace():p+=1;continue
        matches=[(m.end(),tag,val,m.group()) for pat,tag,val in LEX if (m:=pat.match(text,p))]
        if not matches:fail('지원하지 않는 표현: '+text[p:p+28])
        end,tag,val,raw=max(matches,key=lambda x:x[0]);p=end
        if tag=='COUNT':
            n=re.sub(r'\s*(개|종)$','',raw).strip();val=int(n) if n.isdecimal() else v.NUM[n]
            if not 1<=val<=6:fail('현재 지원하는 수량 범위를 벗어났습니다.')
        if tag=='PART':val=raw
        out.append((tag,val))
    if any(t[0]=='UNLISTED' for t in out):fail('지원하지 않는 물품입니다.')
    while out and out[-1][0]=='END':out.pop()
    if any(t[0]=='END' for t in out):fail('여러 문장 또는 중간 문장부호는 별도 명령으로 입력해 주세요.')
    return out

def strip_parts(ts):
    # Only terminal particles are removed; no arbitrary residual word deletion.
    while ts and ts[-1][0]=='PART':ts=ts[:-1]
    return ts

def split_groups(ts):
    groups=[[]]
    for token in ts:
        if token[0]=='AND':groups.append([])
        else:groups[-1].append(token)
    if any(not x for x in groups):fail('묶음 대상이 불명확합니다.','CLARIFY')
    return groups

def parse_target(ts):
    ts=strip_parts(ts); count=0
    if ts and ts[-1][0]=='COUNT':count=ts[-1][1];ts=strip_parts(ts[:-1])
    if not ts:fail('어떤 물체를 옮길까요?','CLARIFY')
    kind=quality=cause='ANY'
    if ts[0][0]=='QUALITY':quality=ts.pop(0)[1]
    if ts and ts[0][0]=='CAUSE':cause=ts.pop(0)[1];quality='DEFECT' if quality!='NORMAL' else fail('정상과 불량 원인이 충돌합니다.')
    dent=False
    if ts and ts[0][0]=='DENT':dent=True;ts=ts[1:];quality='DEFECT' if quality!='NORMAL' else fail('정상과 변형 조건이 충돌합니다.')
    if ts and ts[0][0]=='KIND':kind=ts[0][1];ts=ts[1:]
    elif ts==[('GENERIC',None)] and quality!='ANY' and cause=='ANY' and not dent:ts=[]
    if ts:fail('대상 수식 범위가 불명확합니다.','CLARIFY')
    if dent:
        if kind not in ('pingpong','paper_cup'):fail('찌그러진 물체 종류를 명시해 주세요.','CLARIFY')
        cause='dent' if kind=='pingpong' else 'deformation'
    if cause!='ANY' and v.CAUSE_KIND[cause]!=kind:fail('불량 원인과 물품 종류가 일치하지 않습니다.')
    if kind==quality==cause=='ANY':fail('어떤 물체를 옮길까요?','CLARIFY')
    return selector(kind,quality,cause,count)

def targets(ts):return [parse_target(list(x)) for x in split_groups(ts)]

def noun_set(ts, implicit=None):
    ts=list(ts); remaining=False;total=0
    # Global cardinality precedes ALL (e.g. 세 개 전부). It is not a per-kind count.
    if len(ts)>=2 and ts[0][0]=='COUNT' and ts[1][0]=='ALL':total=ts.pop(0)[1]
    allflag=any(t[0]=='ALL' for t in ts);ts=[t for t in ts if t[0]!='ALL']
    if ts and ts[0][0]=='REST':remaining=True;ts=strip_parts(ts[1:]);ts=[t for t in ts if t[0]!='ALL']
    # Generic nouns are licensed only by explicit universal/remaining scope.
    if (allflag or remaining) and strip_parts(ts)==[('GENERIC',None)]:ts=[]
    if not ts or (len(ts)==1 and ts[0][0]=='PART'):
        if remaining or allflag:return [selector()],remaining,total
        if implicit is not None:return [dict(implicit)],False,0
        fail('어떤 물체를 옮길까요?','CLARIFY')
    result=targets(ts)
    if allflag:
        # Explicit ALL uses count=0; kind scope remains named, not expanded.
        if any(s['count'] for s in result):fail('전체와 개별 수량의 결합이 모호합니다.','CLARIFY')
    else:
        # Bare single family = one unique object; quality groups are sets.
        if all(s['kind']!='ANY' and s['quality']=='ANY' and s['count']==0 for s in result):
            # count=0 is a unique-family selection in resolver unless total/all flag.
            pass
    if allflag and any(s['kind']!='ANY' and s['count']==0 for s in result):
        # -1 denotes all matching members, distinguished from implicit singular.
        for s in result:
            if s['kind']!='ANY':s['count']=-1
    return result,remaining,total

def clause(ts,implicit=None,has_prior=False):
    ts=list(ts)
    if has_prior and any(t[0] in ('FIRST','PRIORITY') for t in ts):
        fail('앞선 작업과 먼저/부터의 순서가 충돌합니다.','CLARIFY')
    while ts and ts[0][0] in ('FIRST','SEQ'):ts.pop(0)
    while ts and ts[-1][0] in ('VERB','CONNECT','POLITE'):ts.pop()
    # Courtesy adverb has no task semantics; allow once at clause boundaries
    # or between a complete nominal phrase and destination.
    soft=[i for i,t in enumerate(ts) if t[0]=='SOFT']
    if len(soft)>1:fail('요청 표현이 모호합니다.','CLARIFY')
    if soft:
        k=soft[0]
        if k not in (0,len(ts)-1) and ts[k+1][0]!='BOX':fail('요청 표현 위치가 모호합니다.','CLARIFY')
        ts.pop(k)
    priority=[i for i,t in enumerate(ts) if t[0] in ('FIRST','PRIORITY')]
    if priority:
        k=priority[0]
        if len(priority)!=1 or k==0 or k+1>=len(ts) or ts[k+1][0]!='BOX':fail('우선 이동 범위가 모호합니다.','CLARIFY')
        # Priority on a single named/quality selection is already satisfied by clause order.
        chosen,rest,total=noun_set(ts[:k])
        if len(chosen)!=1 or rest or total or (chosen[0]['kind']==chosen[0]['quality']=='ANY'):fail('우선 이동 대상을 하나의 종류 또는 품질로 지정해 주세요.','CLARIFY')
        ts.pop(k)
    if any(t[0] in ('VERB','CONNECT','SEQ','FIRST','PICK','HELD','DEICTIC','LEAVE','COND') for t in ts):
        if any(t[0]=='DEICTIC' for t in ts):fail('어떤 물체와 어느 상자를 지정할까요?','CLARIFY')
        fail('이동 절이 명확하지 않습니다.','CLARIFY')
    sides=[i for i,t in enumerate(ts) if t[0]=='BOX']
    if len(sides)!=1:fail('왼쪽과 오른쪽 중 어느 상자로 옮길까요?','CLARIFY')
    i=sides[0];box=ts[i][1];j=i+1
    if j<len(ts) and ts[j][0]=='PLACE':j+=1
    if j<len(ts) and ts[j][0]=='PART' and ts[j][1] in ('에','에는','에다','에다가','로','으로','로는','으로는','은','는'):j+=1
    # Destination may occur first or last, never in the middle of a target list.
    if i and j<len(ts):fail('목적지의 적용 범위를 명확히 해 주세요.','CLARIFY')
    ts=ts[:i]+ts[j:]
    if ts and ts[-1][0]=='PREPICK':ts.pop()
    ex=[i for i,t in enumerate(ts) if t[0]=='EXCLUDE']
    if ex:
        if len(ex)!=1:fail('제외 범위가 모호합니다.','CLARIFY')
        a,b=ts[:ex[0]],ts[ex[0]+1:];inside=[i for i,t in enumerate(a) if t[0]=='IN']
        if inside:
            if len(inside)!=1:fail('제외 범위가 모호합니다.','CLARIFY')
            inc,rest,total=noun_set(a[:inside[0]])
            exc=targets(a[inside[0]+1:])
            if b:
                # The trailing quantifier must not introduce a second, different scope.
                tail,tail_rest,tail_total=noun_set(b)
                if tail!=[selector()] or tail_total:fail('제외 뒤 대상이 모호합니다.','CLARIFY')
                rest=rest or (has_prior and tail_rest)
        else:
            exc=targets(a)
            # Exclusion from the whole field, not implicitly from remaining.
            if not b or all(t[0] in ('ALL','PART','REST') for t in b):
                inc,rest,total=[selector()],has_prior and any(t[0]=='REST' for t in b),0
            else:
                inc,rest,total=noun_set(b)
                if not has_prior and rest:rest=False
        if any(s['count'] for s in exc):fail('제외 수량은 지원하지 않습니다.')
        return move(inc,box,exc,rest,total)
    inc,rest,total=noun_set(ts,implicit)
    return move(inc,box,remaining=rest,total=total)

def chunks(ts):
    result=[];cur=[]
    for t in ts:
        if t[0] in ('SEP','CONNECT','SEQ') :
            if cur:result.append(cur);cur=[]
        else:cur.append(t)
    if cur:result.append(cur)
    return result

def branch(ts,implicit=None):
    groups=chunks(ts);out=[]
    for i,g in enumerate(groups):
        if g and g[0][0]=='REST' and g[-1][0]=='LEAVE' and len(strip_parts(g[:-1]))==1:
            if i!=len(groups)-1 or not out:fail('나머지 유지 범위가 모호합니다.','CLARIFY')
            continue
        # Generic priority suffix: all-field move, followed by one named priority target.
        if g and g[-1][0]=='FIRST' and not any(t[0]=='BOX' for t in g):
            if i!=len(groups)-1 or len(out)!=1 or out[0]['targets']!=[selector()] or out[0]['exclude'] or out[0]['remaining']:fail('먼저 이동할 대상의 범위가 모호합니다.','CLARIFY')
            first=targets(g[:-1]); original=out.pop()
            if any(x['kind']=='ANY' or x['count'] or (x['quality']!='ANY' and x['cause']=='ANY') for x in first) or (original['total'] and original['total']<=len(first)):fail('우선 이동 대상 또는 전체 수량이 모호합니다.','CLARIFY')
            out.extend([move(first,original['box']),move([selector()],original['box'],remaining=True,total=max(0,original['total']-len(first)))]);continue
        out.append(clause(g,implicit,has_prior=bool(out)))
    return out

def compile_source(text):
    ts=tokenize(text)
    if not ts:fail('명령이 비어 있습니다.','CLARIFY')
    cond=[i for i,t in enumerate(ts) if t[0]=='COND']
    if not cond:
        out=branch(ts)
        if not out:fail('이동 명령을 확인해 주세요.','CLARIFY')
        if len(out)>6:fail('이동 절은 최대 6개입니다.')
        return plan(then=out)
    if len(cond)>2:fail('중첩 조건문은 지원하지 않습니다.')
    first=cond[0];g=targets(ts[:first]);
    if len(g)!=1 or g[0]['count'] or g[0]['kind']=='ANY':fail('조건을 판단할 물체를 하나 지정해 주세요.','CLARIFY')
    guard=g[0];pos=ts[first][1];a=ts[first+1:];b=[]
    if len(cond)==2:
        second=cond[1]
        if ts[second][1]==pos:fail('조건 분기가 중복됩니다.','CLARIFY')
        a=ts[first+1:second];b=ts[second+1:]
    p=branch(a,guard if pos=='present' else None);q=branch(b,guard if pos=='absent' else None)
    if not p or (len(cond)==2 and not q):fail('조건에 해당하는 이동 작업을 지정해 주세요.','CLARIFY')
    if len(p)+len(q)>6:fail('이동 절은 최대 6개입니다.')
    return plan(guard,p if pos=='present' else q,q if pos=='present' else p)

# Use schema and evidence equality, not an LLM confidence score. Full plan validated before selection.
def obj(p):return dict(type='object',properties=p,required=list(p),additionalProperties=False)
def enum(xs):return dict(type='string',enum=list(xs))
SELECTOR=obj(dict(kind=enum(('ANY',*v.ALIASES)),quality=enum(('ANY','NORMAL','DEFECT')),cause=enum(('ANY',*v.CAUSE_KIND)),count=dict(type='integer',minimum=-1,maximum=6)))
MOVE=obj(dict(targets=dict(type='array',items=SELECTOR,minItems=1,maxItems=6),exclude=dict(type='array',items=SELECTOR,maxItems=6),remaining=dict(type='boolean'),total=dict(type='integer',minimum=0,maximum=6),box=enum(('left','right'))))
SCHEMA=obj(dict(guard=dict(anyOf=[SELECTOR,dict(type='null')]),then_steps=dict(type='array',items=MOVE,maxItems=6),else_steps=dict(type='array',items=MOVE,maxItems=6)))

def canonical(p):
    def sel(s):
        if type(s)!=dict or set(s)!=set(SELECTOR['required']) or s['kind'] not in ('ANY',*v.ALIASES) or s['quality'] not in ('ANY','NORMAL','DEFECT') or s['cause'] not in ('ANY',*v.CAUSE_KIND) or type(s['count'])!=int or not -1<=s['count']<=6:fail('invalid selector')
        if s['cause']!='ANY' and (s['quality']!='DEFECT' or v.CAUSE_KIND[s['cause']]!=s['kind']):fail('invalid cause')
        return {k:s[k] for k in SELECTOR['required']}
    if type(p)!=dict or set(p)!=set(SCHEMA['required']):fail('invalid plan schema')
    g=None if p['guard'] is None else sel(p['guard'])
    if g and (g['kind']=='ANY' or g['count']):fail('invalid guard')
    result=plan(g)
    for key in ('then_steps','else_steps'):
        if type(p[key])!=list or len(p[key])>6:fail('invalid step list')
        for m in p[key]:
            if type(m)!=dict or set(m)!=set(MOVE['required']) or m['box'] not in ('left','right') or type(m['remaining'])!=bool or type(m['total'])!=int or not 0<=m['total']<=6:fail('invalid move')
            a={}
            for k in ('targets','exclude'):
                if type(m[k])!=list or len(m[k])>6 or (k=='targets' and not m[k]):fail('invalid selector list')
                a[k]=sorted([sel(s) for s in m[k]],key=lambda s:tuple(s.values()))
                if len({tuple(s.values()) for s in a[k]})!=len(a[k]):fail('duplicate selector')
            result[key].append(dict(m,**a))
    return result

def verify(source,proposal):
    expected=canonical(compile_source(source));actual=canonical(proposal)
    if expected!=actual:fail('원문 의미 불일치: 조건/대상/품질/제외/수량/순서/목적지 확인 필요','BLOCKED')
    return actual
