"""Compact semantic proposal -> V31 independent source gate. Read-only, no fallback.
No scene, test labels or source-derived expected plan is supplied to the model.
"""
import json
from . import source_validation as base
from .source_validation import CLASSES, CAUSES, obj, enum, arr, fail, constraints, select

# Scope is redundant with the target list/rest marker; quality and cause share a field.
MOVE=obj(dict(when=enum(('always','present','absent')),targets=arr(enum(CLASSES)),exclude=arr(enum(CLASSES)),rest=dict(type='boolean'),state=enum(('ANY','NORMAL','DEFECT',*CAUSES)),count=dict(type='integer',minimum=-1,maximum=6),per_kind=arr(base.COUNT),box=enum(('left','right'))))
WIRE_SCHEMA=obj(dict(guard=enum(('NONE',*CLASSES)),moves=dict(type='array',items=MOVE,minItems=1,maxItems=6)))
PROMPT='''한국어 로봇 이동 명령을 JSON으로 의미 분석한다. 좌/우 박스만 사용. 장면이나 실제 물체 수를 추측하지 않는다. 사용자 원문은 별도 메시지다.
물체: 건전지/배터리/AA 건전지=battery, 지우개=eraser, 원목 큐브/큐브/나무 블록=wood_cube, 비타500/비타민 음료/병=vita500, 탁구공/공=pingpong, 종이컵/컵=paper_cup. 왼쪽/좌측=left, 오른쪽/우측=right.
출력 guard와 moves. 실제 이동 지시마다 moves 원소를 작성한다. 빈 moves 금지. 넣어/옮겨/놓아/치워/정리해/버려/모아는 박스로 이동한다. 순서 유지.
각 move: when=always(일반), present(guard 물체가 있을 때), absent(없을 때). guard는 실제 있으면/없으면 조건의 물체 클래스, 조건 없으면 NONE. 품질을 나타내는 있는/없는/묻은 등은 조건 분기가 아니다.
targets는 그 이동 지시에서 선택하라고 한 종류 목록. 여러 종류를 같은 절에서 지정하면 한 목록에 모두 포함. 전체 또는 종류를 지정하지 않은 품질 집합은 targets=[]. 빼라고 한 종류는 exclude에만 넣고 targets에는 넣지 않는다. 앞 작업 후 나머지를 다른 곳에 보내는 지시만 rest=true. 나머지를 그대로 두라는 말은 이동이 아니다. 제외 후 모두 이동은 rest=false. 조건절의 생략된 이동 대상은 guard 물체.
state는 ANY(품질 언급 없음), NORMAL(정상), DEFECT(불량/결함), 또는 특정 결함: cap_missing(뚜껑 없음), dent(찌그러진 공), surface_mark(얼룩/물감 묻은 큐브), deformation(찌그러진 컵), label_missing_or_damaged(라벨 없음). 한 절에 종류를 언급하지 않은 불량/정상은 모든 종류에 적용. 앞 절의 종류를 임의로 물려받지 않는다.
count는 원문에 해당 절의 숫자가 명시되면 그 수, 수량을 말하지 않으면 0, 명시적으로 모두/전부라면 -1. 여러 종류별 개수를 각각 말한 경우에만 per_kind에 {kind,count}를 작성하고 count=0; 나머지는 []. box는 해당 절의 목적지. 각 필드를 채운다. 전체/품질 집합을 이동하는 경우도 이동 지시가 하나면 moves 하나를 출력한다.
형식 예시: "왼쪽에 지우개 두 개를 놓고 오른쪽에 컵과 공을 정리해."
{"guard":"NONE","moves":[{"when":"always","targets":["eraser"],"exclude":[],"rest":false,"state":"ANY","count":2,"per_kind":[],"box":"left"},{"when":"always","targets":["paper_cup","pingpong"],"exclude":[],"rest":false,"state":"ANY","count":0,"per_kind":[],"box":"right"}]}
형식 예시: "양품을 좌측으로 모아."
{"guard":"NONE","moves":[{"when":"always","targets":[],"exclude":[],"rest":false,"state":"NORMAL","count":0,"per_kind":[],"box":"left"}]}
현재 명령은 예시와 독립적으로 해석한다. 예시의 값은 복사하지 않는다.'''

def wire_check(raw,command):
    if type(raw)!=dict or set(raw)!={'guard','moves'} or raw['guard'] not in ('NONE',*CLASSES):fail('compact schema/guard')
    if type(raw['moves'])!=list or not 1<=len(raw['moves'])<=6:fail('compact moves must contain 1..6 proposals')
    plan=dict(status='PLAN',guard=raw['guard'],then_steps=[],else_steps=[])
    for i,x in enumerate(raw['moves'],1):
        if type(x)!=dict or set(x)!=set(MOVE['properties']):fail(f'move {i}: compact step schema')
        for k in ('targets','exclude'):
            v=x[k]
            if type(v)!=list or len(v)>6 or any(type(t)!=str or t not in CLASSES for t in v) or len(v)!=len(set(v)):fail(f'move {i}: invalid {k}')
        if set(x['targets'])&set(x['exclude']):fail(f'move {i}: target/exclude overlap')
        if type(x['rest'])!=bool or (x['rest'] and (x['targets'] or x['exclude'])):fail(f'move {i}: invalid rest')
        if x['state'] not in ('ANY','NORMAL','DEFECT',*CAUSES) or x['box'] not in ('left','right'):fail(f'move {i}: state/box')
        if type(x['count'])!=int or not -1<=x['count']<=6 or type(x['per_kind'])!=list or len(x['per_kind'])>6:fail(f'move {i}: counts')
        if x['per_kind'] and x['count']!=0:fail(f'move {i}: conflicting counts')
        for c in x['per_kind']:
            if type(c)!=dict or set(c)!={'kind','count'} or c['kind'] not in x['targets'] or type(c['count'])!=int or not 1<=c['count']<=6:fail(f'move {i}: per-kind count')
        if len({c['kind'] for c in x['per_kind']})!=len(x['per_kind']):fail(f'move {i}: duplicate per-kind count')
        if raw['guard']=='NONE':
            if x['when']!='always':fail(f'move {i}: unexpected branch')
            branch='then_steps'
        else:
            if x['when'] not in ('present','absent'):fail(f'move {i}: missing conditional branch')
            branch='then_steps' if x['when']=='present' else 'else_steps'
        scope='REMAINING' if x['rest'] else 'NAMED' if x['targets'] else 'ALL'
        cause=x['state'] if x['state'] in CAUSES else 'ANY'
        quality='DEFECT' if cause!='ANY' else x['state']
        quantity=x['count'] if x['count']>0 else 0
        # Internal default for one named kind, not a number copied from the source oracle.
        if x['count']==0 and not x['per_kind'] and scope=='NAMED' and len(x['targets'])==1 and (quality=='ANY' or cause!='ANY'):quantity=1
        plan[branch].append(dict(scope=scope,include=x['targets'],exclude=x['exclude'],quality=quality,cause=cause,quantity=quantity,per_kind=x['per_kind'],box=x['box']))
    # V31 checks all original clause fields, source vocabulary, order, guard, and explicit counts.
    checked=base.wire_check(plan,command)
    # Prevent omitted explicit one from being silently treated as explicit quantity 1.
    offsets={'then_steps':0,'else_steps':0}
    for x in raw['moves']:
        branch='else_steps' if x['when']=='absent' else 'then_steps'; i=offsets[branch]; offsets[branch]+=1
        if checked[branch][i]['explicit_count'] and x['count']<=0 and not x['per_kind']:fail('explicit count omitted by model')
    return checked

def parse(client,command,receipts=None,allow_rule_fallback=False):
    errors=[];previous=None
    for i in range(3):
        prompt=PROMPT
        if errors:prompt+='\n이전 모델 출력(거부): '+json.dumps(previous,ensure_ascii=False,default=str)[:4000]+'\n오류: '+errors[-1]+'\n원문을 재해석하라. 다른 이동 대상/수량/품질/방향을 추측하지 말고 누락된 이동 지시를 모두 포함한다.'
        raw=None
        try:
            raw=client.generate('l4_r5_v32',[dict(role='system',content=prompt),dict(role='user',content=command)],WIRE_SCHEMA,1400)
            p=wire_check(raw,command)
            if receipts is not None:receipts.append(dict(attempt=i+1,raw=raw,accepted=True))
            return p
        except (ValueError,TypeError,KeyError,AttributeError) as e:
            errors.append(str(e));previous=raw
            if receipts is not None:receipts.append(dict(attempt=i+1,raw=raw,accepted=False,error=str(e)))
    raise ValueError('source evidence gate: '+'; '.join(errors))
