"""Two-cube L3 language + simulator path preflight. No hardware.
One target per fresh run. The canonical planner body is configured for the test
fixture; the language/quality selection is independent and checked before planning.
Default: preflight only. --execute: simulator-only after strict preflight.
Original modules are not edited. The V5 planner adapter is version checked.
"""
import argparse
import copy
import datetime
import inspect
import json
import math
import sys
import tempfile
import textwrap
from pathlib import Path
from l3_pink_cube_pair_v1 import classify

BASE=Path(__file__).resolve().parent
COMMANDS={'defect':'얼룩 있는 원목 큐브를 오른쪽 박스로 옮겨줘','normal':'정상 원목 큐브를 왼쪽 박스로 옮겨줘'}
PATCHES=(
    ("'class':'vita500' if n.startswith('vita500') else n", "'class':'wood_cube'"),
    ("if len(obstacle)!=5:raise ValueError('Five protected bodies required')", "if len(obstacle)!=1:raise ValueError('One protected body required')"),
    ("all five actual simulated collision bodies; target fitted from fresh depth; simulator-only", "one protected actual simulated collision body; target fitted from fresh depth; simulator-only"),
    ("Six-object ", "Two-cube "),
)

def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)

def finite(v,n):return isinstance(v,list) and len(v)==n and all(type(x) in (float,int) and math.isfinite(x) for x in v)

def scoped_rows(rows):
    if len(rows)!=2 or len({r.get('object_id') for r in rows})!=2:raise ValueError('Two unique observations required')
    out=[]
    for r in rows:
        state=classify(r)
        if state=='UNKNOWN' or not r.get('object_id') or r.get('motion_authorized') is not False:raise ValueError('Unverified pair quality')
        c=r.get('confidence')
        if type(c) not in (int,float) or not math.isfinite(c) or not .5<=c<=1:raise ValueError('Invalid YOLO confidence')
        xy=r.get('observed_center_xy_mm');xyz=r.get('surface_xyz_mm')
        if not finite(xy,2) or not finite(xyz,3) or math.dist(xy,xyz[:2])>12:raise ValueError('Invalid target coordinates')
        q='NORMAL' if state=='NORMAL_VISIBLE' else 'DEFECT'
        defects=[] if q=='NORMAL' else sorted({k for e in r['inspection_views'] for k in ('localized_stain','artificial_mark') if e['vlm']['checks'][k]=='YES'})
        out.append(dict(r,quality=q,observed_quality=q,observed_defects=defects,pair_surface_state=state,quality_scope='three visible views only; not full surface certification'))
    if sorted(r['observed_quality'] for r in out)!=['DEFECT','NORMAL']:raise ValueError('Distinct normal and marked cubes required')
    if math.dist(*(r['observed_center_xy_mm'] for r in out))<25:raise ValueError('Ambiguous nearby observations')
    return out

def bind_pair(rows,bodies,tolerance=10.):
    if len(rows)!=2 or set(bodies)!={'wood_cube','wood_cube_b'} or len({r['object_id'] for r in rows})!=2:raise ValueError('Two unique bodies required')
    mapping={}
    for r in rows:
        hits=[(n,math.dist(r['observed_center_xy_mm'],b['xy'])) for n,b in bodies.items() if b['class']==r['class'] and math.dist(r['observed_center_xy_mm'],b['xy'])<=tolerance]
        if len(hits)!=1:raise ValueError('Missing or ambiguous body binding: '+r['object_id'])
        n,d=hits[0];mapping[r['object_id']]=dict(body=n,xy_error_mm=round(d,3))
    if len({v['body'] for v in mapping.values()})!=2:raise ValueError('Non-bijective binding')
    return mapping

def adapt_source(source):
    for old,new in PATCHES:
        if source.count(old)!=1:raise RuntimeError('Unsupported V5 planner version; missing or repeated patch: '+old)
        source=source.replace(old,new,1)
    return source

def adapter(v5):
    # Keep every original V5 motion/physics/placement check except the exact
    # fixture cardinality and class-name mapping. No edits on disk.
    source=adapt_source(textwrap.dedent(inspect.getsource(v5.execute_other)))
    env=dict(vars(v5),bind_all=bind_pair)
    exec(compile(source,'<pair_v5_adapter>','exec'),env)
    return env['execute_other']

def select_target(decision,rows,target):
    wanted='DEFECT' if target=='defect' else 'NORMAL'; dest='red' if target=='defect' else 'blue'; filt='mark' if target=='defect' else 'none'
    intent=decision.get('intent')
    expected=dict(class_filter='wood_cube',quality_filter=wanted,defect_filter=filt,quantity=1,box='right' if target=='defect' else 'left')
    selected=decision.get('selected',[])
    if decision.get('status')!='SELECTED_FOR_PREVIEW' or intent!=expected or decision.get('llm_intent')!=intent or len(selected)!=1:raise ValueError('LLM selection gate failed')
    s=selected[0];match=[r for r in rows if r['object_id']==s.get('object_id')]
    if len(match)!=1 or s.get('class')!='wood_cube' or s.get('observed_quality')!=wanted or match[0]['observed_quality']!=wanted or s.get('destination_box')!=dest:raise ValueError('Target/quality/box mismatch')
    for key in ('observed_center_xy_mm','surface_xyz_mm','observed_defects'):
        if s.get(key)!=match[0].get(key):raise ValueError('Selected evidence mismatch: '+key)
    if decision.get('motion_authorized') is not False or decision.get('hardware_motion_authorized') is not False:raise ValueError('Unexpected authorization')
    return s

def rename_pair(world):
    # Normal-case fixture only: give the normal body the canonical L2 planner
    # name. All selection and validation still use fresh evidence, not names.
    a=world.find("body[@name='wood_cube']");b=world.find("body[@name='wood_cube_b']")
    if a is None or b is None:raise ValueError('Missing cube bodies')
    for body,old,new in ((a,'wood_cube','wood_cube_b'),(b,'wood_cube_b','wood_cube')):
        for elem in body.iter():
            name=elem.get('name','')
            if name==old or name.startswith(old+'_'):elem.set('name',new+name[len(old):])
    if a.get('name')!='wood_cube_b' or b.get('name')!='wood_cube':raise ValueError('Rename failed')

def self_test():
    def row(i,mark,xy):
        return dict(object_id=f'obj_{i:02}',**{'class':'wood_cube'},class_verified=True,confidence=.9,observed_center_xy_mm=xy,surface_xyz_mm=[*xy,31.],motion_authorized=False,inspection_views=[dict(view=j,vlm=dict(target_visible='YES',checks=dict(localized_stain='NO',artificial_mark='YES' if mark else 'NO',shape_damage='NO'))) for j in (1,2,3)])
    a,b=row(1,True,[225,55]),row(2,False,[225,-55]); rows=scoped_rows([a,b]);assert [r['observed_quality'] for r in rows]==['DEFECT','NORMAL']
    assert scoped_rows([b,a])[0]['observed_quality']=='NORMAL'
    bodies={'wood_cube':dict(xy=[225,55],**{'class':'wood_cube'}),'wood_cube_b':dict(xy=[225,-55],**{'class':'wood_cube'})}
    assert bind_pair(rows,bodies)['obj_01']['body']=='wood_cube'
    intent=dict(class_filter='wood_cube',quality_filter='DEFECT',defect_filter='mark',quantity=1,box='right');s=dict(rows[0],destination_box='red');d=dict(intent=intent,llm_intent=intent,selected=[s],status='SELECTED_FOR_PREVIEW',motion_authorized=False,hardware_motion_authorized=False)
    assert select_target(d,rows,'defect')==s
    for f in (lambda:scoped_rows([a,a]),lambda:scoped_rows([a,dict(b,inspection_views=[])]),lambda:bind_pair(rows,dict(bodies,wood_cube_b=bodies['wood_cube'])),lambda:select_target(dict(d,llm_intent=None),rows,'defect'),lambda:select_target(d,rows,'normal'),lambda:adapt_source('wrong version')):
        try:f()
        except (ValueError,RuntimeError):pass
        else:raise AssertionError('Unsafe case accepted')
    import xml.etree.ElementTree as ET
    w=ET.fromstring('<worldbody><body name="wood_cube"><freejoint name="wood_cube_free"/><geom name="wood_cube"/></body><body name="wood_cube_b"><freejoint name="wood_cube_b_free"/><geom name="wood_cube_b"/></body></worldbody>');rename_pair(w);assert w[0][0].get('name')=='wood_cube_b_free' and w[1][1].get('name')=='wood_cube'
    print('[SELF TEST] 11 synthetic checks passed; no simulator or network')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',choices=COMMANDS,default='defect');p.add_argument('--swap',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--self-test',action='store_true');p.add_argument('--command');p.add_argument('--max-candidates',type=int,default=48);p.add_argument('--max-drop-candidates',type=int,default=48);p.add_argument('--cube-reference',type=Path,default=BASE/'remaining_quality_runs/20261126_124155_021912_normal_cube/closeup.png');p.add_argument('--ball-reference',type=Path,default=BASE/'ball_depth_runs/20261126_125534_594887/reference');args=p.parse_args()
    if args.self_test:self_test();return 0
    if not 1<=args.max_candidates<=100 or not 1<=args.max_drop_candidates<=100:p.error('Candidate budget 1..100')
    import l3_integrated_quality_v3 as q
    import l3_integrated_execution_v5 as v5
    import l3_pink_cube_integrated_probe as probe
    import l3_pink_cube_quality_probe_v2 as pink
    import numpy as np,cv2
    command=args.command or COMMANDS[args.target]
    runner=adapter(v5)
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim,scene_objects as scene,mujoco
    from vision import YoloSensor
    out=BASE/'l3_pink_cube_pair_execution_runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(status='BLOCKED',scope='two-cube simulator only; three visible views; canonical-body fixture for L2 planner; no hardware',motion_authorized=False,hardware_motion_authorized=False,swap=args.swap,target_test=args.target,simulation_motion_started=False)
    def save(name,rgb):
        ok,buf=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('PNG encode failed')
        (out/name).write_bytes(buf.tobytes())
    def persist():(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    original=sim.add_scene_objects;old=(q.v1.LAYOUT,q.v1.EXPECTED,q.CUBE_PROMPT,sim.FIXED_POSES,sim.run_simulation,sys.argv[:]);side=-.055 if args.swap else .055
    layout={'wood_cube':(.225,side if args.target=='defect' else -side,0),'wood_cube_b':(.225,-side if args.target=='defect' else side,0)}
    with tempfile.TemporaryDirectory(prefix='pink_pair_execution_') as tmp:
        folder=Path(tmp)
        def base_builder(scene,original,assets,world,top,texture):
            original(assets,world,top,'wood_cube');body=world.find("body[@name='wood_cube']")
            if body is None:raise ValueError('Original cube missing')
            normal=copy.deepcopy(body)
            for e in normal.iter():
                n=e.get('name')
                if n:
                    if not n.startswith('wood_cube'):raise ValueError('Unexpected cube name '+n)
                    e.set('name','wood_cube_b'+n[len('wood_cube'):])
            world.append(normal);scene._box_print(assets,body,'mixed_cube_skin',(.01506,.015,.01506),())
        def build(assets,world,top,selection):
            probe.replace_cube(base_builder,scene,original,assets,world,top,None,folder)
            if args.target=='normal':rename_pair(world)
            q.add_quality_camera(world)
        def run(model,data,arm,safety,viewer,commands):
            sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml');sensor.decode=lambda raw,scale,left,top,w,h,detail=False:q.v1.raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
            empty=mujoco.MjData(model);empty.qpos[:]=data.qpos
            for name in layout:empty.joint(name+'_free').qpos[2]=sim.FLOOR_Z-1
            mujoco.mj_forward(model,empty);renderer=viewer.renderer;paper=model.geom('paper');views={};report['view_observations']=views
            def depth_render(state,cam):
                renderer.update_scene(state,camera=cam);renderer.enable_depth_rendering()
                try:return renderer.render().copy()
                finally:renderer.disable_depth_rendering()
            for name in q.VIEWS:
                cam='l3_obs_'+name;renderer.update_scene(data,camera=cam);rgb=renderer.render().copy();depth=depth_render(data,cam);bg=depth_render(empty,cam);c=data.camera(cam)
                rows,boxes=q.inspect_view(rgb,depth,bg,c.xpos.copy(),c.xmat.copy(),float(model.camera(cam).fovy[0]),paper.pos.copy(),paper.size.copy(),sensor,name,out,save);views[name]=rows
                emit('[VIEW]',dict(view=name,components=len(rows),verified=sum(r['class_verified'] for r in rows)))
            fused,obs=q.fuse(views);report.update(obs,objects=fused);persist();emit('[OBSERVATION RESULT]',obs)
            if obs['status']!='MIXED_OBSERVATION_READY':raise ValueError('Incomplete pair observation')
            summary=q.quality_all(fused,model,data,viewer,sensor,paper,out,save,depth_render,args);report['legacy_quality_summary']=summary;persist()
            rows=scoped_rows(fused);report['objects']=rows;report['quality_counts']={'NORMAL':1,'DEFECT':1,'UNKNOWN':0};report['normal_scope']='three visible views only';persist()
            decision=v5.command.plan(command,rows,'ollama');report['command_result']=decision;persist();emit('[COMMAND RESULT]',decision)
            selected=select_target(decision,rows,args.target)
            # Fixture verification after independent selection. Do not proceed if
            # observed classification differs from the known evaluation fixture.
            for r in rows:
                expected=[225.,side*1000 if r['observed_quality']=='DEFECT' else -side*1000]
                if math.dist(r['observed_center_xy_mm'],expected)>10:raise ValueError('Fixture evaluation mismatch')
            report['fixture_evaluation_pass']=True
            emit('[PAIR PATH GATE]',dict(selected=selected,execute=args.execute,hardware=False))
            runner(model,data,arm,safety,viewer,commands,scene,paper,report,selected,views,out,save,emit,args)
        try:
            q.v1.LAYOUT=layout;q.v1.EXPECTED={'wood_cube':2};q.CUBE_PROMPT=pink.CUBE_PROMPT;sim.add_scene_objects=build;sim.FIXED_POSES=layout;sim.run_simulation=run;sys.argv=[old[-1][0]]
            print('[PAIR EXECUTION] '+('SIM ONLY' if args.execute else 'PREFLIGHT ONLY')+' target='+args.target+' swap='+str(args.swap),flush=True);sim.main()
        except (Exception,KeyboardInterrupt) as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
        finally:
            q.v1.LAYOUT,q.v1.EXPECTED,q.CUBE_PROMPT,sim.FIXED_POSES,sim.run_simulation,sys.argv=old;sim.add_scene_objects=original
            persist();emit('[RESULT]',{k:v for k,v in report.items() if k not in ('objects','view_observations','candidate_trials','drop_trials','live_stages','drop_stages')});print('[SAVED]',out,flush=True)
    return 0 if report['status'] in ('FULL_PATH_PREVIEW_READY','SIM_PICK_PLACE_SUCCESS') else 1

if __name__=='__main__':raise SystemExit(main())
