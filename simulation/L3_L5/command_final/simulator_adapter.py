"""Boundary adapter for the original simulator. No motor calls or scene-truth reads.
The caller provides a scene snapshot. Simulator labels are diagnostic, not real vision.
"""
import json,os,re
from .engine import CommandRecognizer,simulator_rows,resolve,result
from . import semantics as s
import scene_language as language

BOX={'left':'blue','right':'red'}
# Direct simulator administration commands are NOT model-generated plans.
# These are complete operation grammars, not task-answer lookup tables.
SUFFIX=r'\s*(?:줘|주세요|주십시오|요)?\s*[.!?]*'
CONTROL=(('reset',r'(?:다시\s*배치해|초기화해)'),('quit',r'(?:시뮬레이션(?:을)?\s*종료해)'),('look',r'(?:(?:LOOK|카메라)\s*자세(?:로)?\s*돌아가)'),('auto sort',r'(?:L2\s*자동\s*분류해|전부\s*정해진\s*규칙대로\s*자동\s*분류해)'),('put down',r'(?:(?:잡고\s*있는\s*물체(?:를)?\s*)?(?:그대로\s*)?내려놓아|내려놔)'))

def make_recognizer(model,endpoint):
    gpu=os.environ.get('DOFBOT_NUM_GPU','')
    return CommandRecognizer(endpoint=os.environ.get('DOFBOT_OLLAMA_URL',endpoint),model=os.environ.get('DOFBOT_MODEL',model),deadline=float(os.environ.get('DOFBOT_COMMAND_DEADLINE','15')),max_calls=int(os.environ.get('DOFBOT_MAX_LLM_CALLS','3')),mode=os.environ.get('DOFBOT_COMMAND_MODE','hybrid'),num_gpu=int(gpu) if gpu else None)

def special(text,rows,held):
    for command,pattern in CONTROL:
        if re.fullmatch(r'\s*'+pattern+SUFFIX,text,re.I):
            if command=='put down' and held is None:raise language.Clarification('현재 잡고 있는 물체가 없습니다.')
            if command=='look' and held is not None:raise language.Clarification('먼저 잡고 있는 물체를 놓아 주세요.')
            return language.QUIT if command=='quit' else command
    # Pick-only and explicitly held-object placement are preserved as strict UI controls.
    try:ts=s.tokenize(text)
    except s.SourceError:return None
    if ts and ts[-1][0]=='POLITE':ts=ts[:-1]
    if ts and ts[-1][0]=='PICK':
        if held is not None:raise language.Clarification('먼저 잡고 있는 물체를 놓아 주세요.')
        try:
            x=s.targets(ts[:-1]);
            if len(x)!=1 or x[0]['kind']=='ANY' or x[0]['count'] not in (0,1):raise s.SourceError('집을 물체를 하나 지정하세요.','CLARIFY')
            found=resolve(s.plan(then=[s.move(x,'left')]),rows)['actions']
            if len(found)!=1:raise s.SourceError('집을 물체를 하나 지정하세요.','CLARIFY')
            return language.ScenePlan((('pick',found[0]['object_id'],'none'),),())
        except s.SourceError as e:
            if e.status=='CLARIFY':raise language.Clarification(str(e)) from e
            raise ValueError(str(e)) from e
    if any(t[0]=='HELD' for t in ts):
        if held is None:raise language.Clarification('현재 잡고 있는 물체가 없습니다.')
        kind=next((r['identity'] for r in rows if r['object_id']==held),None)
        if kind is None:raise ValueError('잡은 물체를 확인할 수 없습니다.')
        try:
            p=s.clause([('KIND',kind) if t[0]=='HELD' else t for t in ts]);
            if p['targets']!=[s.selector(kind)] or p['exclude'] or p['remaining'] or p['total']:raise ValueError('잡고 있는 물체 한 개만 지정해 주세요.')
            return language.ScenePlan((('sort',held,BOX[p['box']]),),())
        except s.SourceError as e:raise language.Clarification(str(e)) from e
    return None

def convert(r,names,held):
    if r['status']=='CLARIFY':raise language.Clarification(r.get('reason') or '명령을 확인해 주세요.')
    if r['status'] not in ('PLAN_ONLY','PREVIEW_ONLY','NO_ACTION'):raise ValueError(r.get('reason') or '명령이 차단되었습니다.')
    actions=r['actions'];ids=[a['object_id'] for a in actions]
    if len(ids)!=len(set(ids)) or any(n not in names for n in ids):raise ValueError('관측 객체 ID가 변경되었거나 중복됩니다.')
    if held is not None and ids and ids[0]!=held:raise language.Clarification('먼저 잡고 있는 물체를 어디에 놓을지 알려 주세요.')
    if not actions:return None
    return language.ScenePlan(tuple(('sort',a['object_id'],BOX[a['destination_box']]) for a in actions),())

def translate_command(text,scene,clarification=(),*,recognizer,allow_controls=True):
    if scene is None:raise ValueError('최신 장면 관측이 없어 실행할 수 없습니다.')
    names,held=scene;names=tuple(names)
    rows=simulator_rows(names)
    if held is not None and held not in names:raise ValueError('잡고 있는 물체가 관측 목록에 없습니다.')
    if allow_controls and not clarification:
        command=special(text,rows,held)
        if command is not None:return command,dict(status='UI_CONTROL',route='EXPLICIT_CONTROL',llm_calls=0)
    if clarification:
        # Prior original is preserved; questions themselves are not evidence.
        r=recognizer.reply(clarification[0][0],text,rows)
    else:r=recognizer.analyze(text,rows)
    return convert(r,names,held),r
