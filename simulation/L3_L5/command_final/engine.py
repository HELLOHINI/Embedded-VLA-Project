"""Hybrid command-only engine. Every candidate is checked against the source.
Complex commands use live structured LLM output by default; offline grammar is explicit.
No motion API, no simulation state, no answer replay in production.
"""
import copy,json,math,os,queue,re,threading,time
from urllib.request import Request, build_opener, ProxyHandler
from . import semantics as s, vocabulary as v
from command_recognition import dialogue, source_validation as legacy, schema as compact, parser as v34

class BudgetError(RuntimeError):pass
class Ollama:
    def __init__(self,endpoint='http://127.0.0.1:11434',model='qwen3:4b-instruct',num_gpu=None):
        self.endpoint=endpoint.rstrip('/').removesuffix('/api/chat');self.model=model;self.num_gpu=num_gpu
    def generate(self,tag,messages,schema,budget,timeout):
        options=dict(temperature=0,num_predict=budget,num_ctx=4096)
        if self.num_gpu is not None:options['num_gpu']=self.num_gpu
        payload=dict(model=self.model,messages=messages,format=schema,stream=False,think=False,options=options)
        req=Request(self.endpoint+'/api/chat',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        with build_opener(ProxyHandler({})).open(req,timeout=timeout) as response:
            body=json.load(response)
        if body.get('done') is not True or body.get('done_reason')=='length':raise ValueError('incomplete LLM response')
        out=json.loads(body['message']['content'])
        if type(out)!=dict:raise ValueError('invalid LLM object')
        return out

class Budget:
    def __init__(self,client,seconds,calls):
        self.client=client;self.end=time.monotonic()+seconds;self.max_calls=calls;self.receipts=[];self.calls=0
    def check(self):
        if time.monotonic()>=self.end:raise BudgetError('명령 분석 시간 초과')
    def generate(self,tag,messages,schema,budget):
        self.check()
        if self.calls>=self.max_calls:raise BudgetError('LLM 호출 한도 도달')
        self.calls+=1;start=time.monotonic();remaining=self.end-start;q=queue.Queue(maxsize=1)
        # An HTTP read timeout alone is not a whole-request deadline. A late result
        # stays in this private queue and cannot reach the motion queue.
        def worker():
            try:q.put((True,self.client.generate(tag,messages,schema,budget,timeout=max(.001,remaining))))
            except Exception as e:q.put((False,e))
        threading.Thread(target=worker,daemon=True).start()
        rec=dict(tag=tag,accepted=False)
        try:
            try:ok,result=q.get(timeout=max(0,self.end-time.monotonic()))
            except queue.Empty:raise BudgetError('명령 분석 시간 초과')
            self.check()
            if not ok:raise result
            rec['raw']=result;return result
        except Exception as e:rec['error']=str(e);raise
        finally:rec['seconds']=round(time.monotonic()-start,4);self.receipts.append(rec)

PROMPT='''한국어 DoFBot 상자 이동 명령을 JSON으로 해석한다. 입력 원문은 수정하지 않는다. 원문에 없는 작업, 조건, 물체, 목적지를 만들지 않는다. 출력은 스키마의 JSON만. 실제 물체 개수, 좌표, 관측 상태는 추측하지 않는다.
객체 종류와 품질, 결함 원인은 별도 필드이다. selector는 kind, quality, cause, count. kind=ANY는 전체 종류, quality=ANY는 품질 무관, NORMAL/DEFECT는 명시된 품질. cause=ANY는 원인 무관. count=0은 수량 미지정(이름만 지정하면 유일한 물체, 품질 그룹은 해당 그룹 전부), 양수는 명시 수량, -1은 명시적으로 이름을 지정한 종류 전부. 대상 여러 종류는 targets 배열의 별도 selector로 표현. 정상과 불량을 모두 지정하면 NORMAL 및 DEFECT selector 두 개, ANY 하나로 합치지 않는다. 결함 원인은 반드시 해당 kind 및 DEFECT와 함께 표현.
move는 targets, exclude, remaining, total, box. exclude는 제외할 selector(수량 0). remaining=true는 이전 이동에서 선택되지 않은 대상만. total=0은 전체 수량 미지정, 양수는 명시된 전체 개수. 각 이동 절은 순서대로 별도 move. 여러 명사가 같은 목적지의 한 절을 이루면 하나의 move에 targets를 넣는다. '그대로 둬'는 이동 작업이 아니다. 목적지 left/right.
조건이 없으면 guard=null, else_steps=[]. 조건이 있으면 guard는 존재 확인용 selector(count=0), then_steps는 존재할 때의 작업, else_steps는 없을 때의 작업. 조건 물체와 옮길 물체가 다를 수 있다. '없는 병' 같은 품질 수식어를 존재 조건으로 해석하지 않는다.
지원 별칭: '''+json.dumps(v.ALIASES,ensure_ascii=False)+'''\n방향: '''+json.dumps(v.DIRECTIONS,ensure_ascii=False)+'''\n결함 원인: '''+json.dumps(v.CAUSES,ensure_ascii=False)+'''\n찌그러진 탁구공=dent, 찌그러진 컵=deformation.\n예시: '큐브를 오른쪽에 옮겨' -> {"guard":null,"then_steps":[{"targets":[{"kind":"wood_cube","quality":"ANY","cause":"ANY","count":0}],"exclude":[],"remaining":false,"total":0,"box":"right"}],"else_steps":[]}. 예시를 복사하지 말고 현재 원문을 해석한다.'''

def result(status,reason='',actions=(),**kw):return dict(status=status,reason=reason,actions=list(actions),motion_authorized=False,hardware_motion_authorized=False,dispatch_count=0,**kw)

def validate_rows(rows):
    if type(rows)!=list or len(rows)>6:raise s.SourceError('관측 자료는 최대 6개입니다.','BLOCKED')
    seen=set()
    for r in rows:
        if type(r)!=dict or not isinstance(r.get('object_id'),str) or not r['object_id'] or r['object_id'] in seen or r.get('identity') not in (*v.ALIASES,'UNKNOWN') or r.get('quality') not in ('NORMAL','DEFECT','UNKNOWN','SUSPECT_DEFECT'):raise s.SourceError('잘못되거나 중복된 관측 ID','BLOCKED')
        seen.add(r['object_id'])
        if r.get('cause') not in (None,'','ANY') and (r['quality']!='DEFECT' or v.CAUSE_KIND.get(r['cause'])!=r['identity']):raise s.SourceError('물품 종류와 불량 원인 불일치','BLOCKED')
    if any(r['identity']=='UNKNOWN' for r in rows):raise s.SourceError('식별되지 않은 물체를 다시 관측해 주세요.','CLARIFY')
    return rows

def matching(sel,rows):
    candidates=[r for r in rows if sel['kind']=='ANY' or r['identity']==sel['kind']]
    if sel['quality']!='ANY':
        if any(r['quality'] not in ('NORMAL','DEFECT') for r in candidates):raise s.SourceError('quality unverified','CLARIFY')
        candidates=[r for r in candidates if r['quality']==sel['quality']]
    if sel['cause']!='ANY':
        if any(r.get('cause') in (None,'','ANY') for r in candidates):raise s.SourceError('cause unverified','CLARIFY')
        candidates=[r for r in candidates if r.get('cause')==sel['cause']]
    return candidates

def resolve(p,rows):
    rows=validate_rows(rows);used=set();actions=[]
    branch='then_steps' if p['guard'] is None or matching(p['guard'],rows) else 'else_steps'
    for i,m in enumerate(p[branch],1):
        if m['remaining'] and i==1:raise s.SourceError('나머지의 기준 작업이 없습니다.','CLARIFY')
        pool=[r for r in rows if not m['remaining'] or r['object_id'] not in used]
        # First filter by inclusion then exclusion to avoid asking about irrelevant objects.
        picked=[]
        for target in m['targets']:
            narrowed=pool
            for x in m['exclude']:
                if x['quality']=='ANY' and x['cause']=='ANY':
                    narrowed=[r for r in narrowed if x['kind']!='ANY' and r['identity']!=x['kind']]
            eligible=matching(target,narrowed)
            for x in m['exclude']:
                if x['quality']=='ANY' and x['cause']=='ANY':continue
                omit={r['object_id'] for r in matching(x,eligible)};eligible=[r for r in eligible if r['object_id'] not in omit]
            n=target['count'];explicit_named=target['kind']!='ANY'
            if not eligible and explicit_named:
                raise s.SourceError('요청한 대상이 현재 관측에 없습니다.','REFUSE' if n in (0,-1) else 'CLARIFY')
            if n>0:
                if len(eligible)<n:raise s.SourceError('요청 수량이 부족합니다.','CLARIFY')
                eligible=eligible[:n]
            elif n==0 and explicit_named and (target['quality']=='ANY' or target['cause']!='ANY') and len(eligible)>1:
                raise s.SourceError('같은 종류의 물체가 여러 개입니다. 어느 물체인지 알려 주세요.','CLARIFY')
            for r in eligible:
                if r['object_id'] in used or any(z['object_id']==r['object_id'] for z in picked):raise s.SourceError('중복 이동 또는 상충 목적지','CLARIFY')
                picked.append(r)
        if m['total'] and len(picked)!=m['total']:raise s.SourceError('명시된 전체 수량과 관측 수량이 다릅니다.','CLARIFY')
        for r in picked:
            used.add(r['object_id']);actions.append(dict(step=i,object_id=r['object_id'],kind=r['identity'],quality=r['quality'],destination_box=m['box']))
    return result('PREVIEW_ONLY' if actions else 'NO_ACTION',actions=actions,branch=branch)

def simple(p):
    if p['guard'] is not None or len(p['then_steps'])!=1:return False
    m=p['then_steps'][0]
    return (not m['exclude'] and not m['remaining'] and not m['total'] and len(m['targets'])==1 and m['targets'][0]['kind']!='ANY' and m['targets'][0]['quality']=='ANY' and m['targets'][0]['count']==0)

def legacy_plan(raw,source):
    # Translate only already-validated V34 plans, then independently check against new grammar.
    p=v34.wire_check(raw,source);out=s.plan(None if p['guard']=='NONE' else s.selector(p['guard']))
    for key in ('then_steps','else_steps'):
        for m in p[key]:
            counts={c['kind']:c['count'] for c in m['per_kind']}
            sels=[]
            for kind in m['include'] or ['ANY']:
                n=counts.get(kind,m['quantity'] if m['explicit_count'] else 0)
                sels.append(s.selector(kind,m['quality'],m['cause'],n))
            out[key].append(s.move(sels,m['box'],[s.selector(k) for k in m['exclude']],m['scope']=='REMAINING'))
    return s.verify(source,out)

class CommandRecognizer:
    def __init__(self,endpoint='http://127.0.0.1:11434',model='qwen3:4b-instruct',deadline=15,max_calls=3,mode='hybrid',num_gpu=None,client=None):
        if type(max_calls)!=int or not 1<=max_calls<=3 or not math.isfinite(deadline) or not 0<deadline<=180:raise ValueError('invalid time/call budget')
        if mode not in ('hybrid','llm','offline'):raise ValueError('invalid mode')
        self.mode=mode;self.deadline=deadline;self.max_calls=max_calls;self.client=client or Ollama(endpoint,model,num_gpu)
    def analyze(self,command,observations):
        start=time.monotonic();budget=Budget(self.client,self.deadline,self.max_calls);route='SOURCE';trace={}
        try:
            validate_rows(observations);expected=s.compile_source(command)
            # Source grammar is a real fast path only when explicitly enabled, not a fallback from LLM failure.
            if self.mode=='offline' or (self.mode=='hybrid' and simple(expected)):
                route='OFFLINE_GRAMMAR' if self.mode=='offline' else 'RULE_FAST';p=s.verify(command,expected)
            else:
                route='LLM';p=None;errors=[]
                # Preserve literal source clauses only for a two-clause unconditional
                # command where splitting is independently proven semantics-preserving.
                pieces=[]
                if expected['guard'] is None and len(expected['then_steps'])==2 and self.max_calls==3:
                    candidates=[z.strip() for z in legacy.SPLIT.split(command) if z.strip(' .,;!?') and not legacy.LEAVE.fullmatch(z.strip())]
                    if len(candidates)==2:
                        try:
                            combined=s.plan(then=[s.compile_source(z)['then_steps'][0] for z in candidates])
                            if all(len(s.compile_source(z)['then_steps'])==1 for z in candidates) and s.canonical(combined)==s.canonical(expected):pieces=candidates
                        except (ValueError,IndexError,TypeError):pass
                while budget.calls<budget.max_calls:
                    try:
                        i=budget.calls
                        if i==1 and pieces:
                            # No source-derived expected answer is sent to the model.
                            combined=s.plan()
                            for piece in pieces:
                                raw=budget.generate('clause',[dict(role='system',content=PROMPT),dict(role='user',content=piece)],s.SCHEMA,700)
                                part=s.verify(piece,raw)
                                if part['guard'] is not None or part['else_steps'] or len(part['then_steps'])!=1:raise ValueError('clause shape')
                                combined['then_steps'].extend(part['then_steps'])
                            p=s.verify(command,combined)
                            for rec in budget.receipts[-2:]:rec['accepted']=True
                            break
                        elif i==1:
                            raw=budget.generate('v34_alternate',[dict(role='system',content=v34.PROMPT),dict(role='user',content=command)],v34.WIRE_SCHEMA,1400)
                            p=legacy_plan(raw,command)
                        else:
                            prompt=PROMPT if not errors else PROMPT+'\n이전 출력은 검증 실패. 원문을 다시 분석하라. 오류: '+errors[-1][:300]
                            raw=budget.generate('full' if i==0 else 'retry',[dict(role='system',content=prompt),dict(role='user',content=command)],s.SCHEMA,1400)
                            p=s.verify(command,raw)
                        budget.receipts[-1]['accepted']=True;break
                    except BudgetError:raise
                    except (ValueError,TypeError,KeyError,AttributeError) as e:
                        errors.append(str(e))
                        if budget.receipts:budget.receipts[-1]['validation_error']=str(e)
                if p is None:raise s.SourceError('LLM 원문 검증 실패: '+'; '.join(errors),'BLOCKED')
            budget.check();trace['plan']=p;r=resolve(p,observations);budget.check()
            if simple(expected) and r['status']=='PREVIEW_ONLY':r['status']='PLAN_ONLY'
        except s.SourceError as e:r=result(e.status,str(e))
        except BudgetError as e:r=result('BLOCKED',str(e))
        except Exception as e:r=result('BLOCKED',f'{type(e).__name__}: {e}')
        if time.monotonic()>=budget.end:r=result('BLOCKED','명령 분석 시간 초과')
        r.update(route=route,llm_calls=budget.calls,receipts=budget.receipts,seconds=round(time.monotonic()-start,4),trace=trace)
        return r
    def reply(self,original,answer,fresh_observations):
        # Only fill a missing direction or object, never overwrite a complete slot.
        try:
            a=s.tokenize(original);b=s.tokenize(answer)
            if any(t[0] in ('COND','EXCLUDE','REST','SEQ','CONNECT','AND') for t in a+b):raise s.SourceError('복합 명령은 전체를 다시 입력해 주세요.','CLARIFY')
            kinds=lambda ts:{t[1] for t in ts if t[0]=='KIND'};sides=lambda ts:{t[1] for t in ts if t[0]=='BOX'}
            if len(kinds(a))>1 or len(sides(a))>1 or (kinds(a) and kinds(b) and kinds(a)!=kinds(b)) or (sides(a) and sides(b) and sides(a)!=sides(b)):raise s.SourceError('기존 명령과 답변이 충돌합니다.','CLARIFY')
            if not kinds(a) and kinds(b) and sides(a) and not sides(b):
                # Use original and reply as separate evidence; replace only explicit deictic slot.
                if any(t[0] in ('QUALITY','CAUSE','DENT') for t in a):raise s.SourceError('품질 조건을 포함해 다시 말해 주세요.','CLARIFY')
                if not all(t[0] in ('KIND','QUALITY','CAUSE','DENT','PART') for t in b):raise s.SourceError('물체 이름만 답해 주세요.','CLARIFY')
                side=next(iter(sides(a)));m=s.clause(b+[('BOX',side)])
            elif kinds(a) and not sides(a) and sides(b) and not kinds(b):
                if not all(t[0] in ('BOX','PLACE','PART') for t in b):raise s.SourceError('박스 방향만 답해 주세요.','CLARIFY')
                if any(t[0] not in ('KIND','QUALITY','CAUSE','DENT','PART','PLACE','VERB','POLITE','COUNT') for t in a):raise s.SourceError('원래 명령을 확인해 주세요.','CLARIFY')
                stripped=[t for t in a if t[0] not in ('PLACE','VERB','POLITE')]
                # A dangling destination particle after unspecified box is removed by target parser.
                m=s.clause(stripped+[('BOX',next(iter(sides(b))))])
            elif kinds(a) and sides(a) and kinds(b)==kinds(a) and not sides(b):
                orig=s.compile_source(original)
                if orig['guard'] or len(orig['then_steps'])!=1:raise s.SourceError('복합 명령은 전체를 다시 말해 주세요.','CLARIFY')
                old=orig['then_steps'][0];oldsel=old['targets']
                if len(oldsel)!=1 or old['exclude'] or old['remaining'] or old['total'] or oldsel[0]['count'] or oldsel[0]['quality']!='ANY' or oldsel[0]['cause']!='ANY':raise s.SourceError('기존 명령의 조건은 변경할 수 없습니다.','CLARIFY')
                newsel=s.targets(b)
                if len(newsel)!=1 or newsel[0]['count'] or newsel[0]['quality']=='ANY':raise s.SourceError('정상 또는 구체적인 불량품을 지정해 주세요.','CLARIFY')
                m=s.move(newsel,old['box'])
            else:raise s.SourceError('누락된 물체 또는 박스만 답해 주세요.','CLARIFY')
            r=resolve(s.plan(then=[m]),fresh_observations)
            if r['status']=='PREVIEW_ONLY':r['status']='PLAN_ONLY'
            r.update(route='SLOT_FILL',llm_calls=0,seconds=0,trace={'original':original,'reply':answer,'plan':s.plan(then=[m])});return r
        except s.SourceError as e:return result(e.status,str(e),route='SLOT_FILL',llm_calls=0,seconds=0)

def simulator_rows(names):
    # Explicitly diagnostic: these are scene body labels, NOT camera recognition.
    return [dict(object_id=n,identity=v.BODY_KIND[n],quality='DEFECT' if n in v.BODY_CAUSE else 'NORMAL',**({'cause':v.BODY_CAUSE[n]} if n in v.BODY_CAUSE else {})) for n in names]
