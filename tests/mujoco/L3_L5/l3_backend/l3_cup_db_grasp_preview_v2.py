"""DB V3 cup pair: fresh settled-clone observation and full path preflight only.
No live execution switch. Original files are not modified. V5 adapter is version checked.
"""
import argparse,copy,inspect,json,math,os,sys,textwrap
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from l3_cup_db_workcell_probe_v3 import (COMMANDS, state, evidence_type, evidence_names,
    type_gate,quality_gate,isolated_yolo_boxes,select)
BASE=Path(__file__).resolve().parent

PATCHES=(
 ("'class':'vita500' if n.startswith('vita500') else n", "'class':'paper_cup'"),
 ("if len(obstacle)!=5:raise ValueError('Five protected bodies required')", "if len(obstacle)!=1:raise ValueError('One protected body required')"),
 ("all five actual simulated collision bodies; target fitted from fresh depth; simulator-only", "one protected simulated collision body; target fitted from fresh depth; simulator-only"),
 ("Six-object ", "Two-cup "),
 (" and r.get('class_verified') and r.get('class')==kind", " and not r.get('rejection')"),
 ("angle=angles[-1] if angles[-1]>pose[5] else 0.", "grip_stage0=next(s for s,_,_ in path if s in GRIP_CHECKS or s in GRIP_CHECKS.values());angle=angles[-1] if 'cup wall' in grip_stage0 or angles[-1]>pose[5] else 0."),
 ("if not args.execute:return", "if args.execute:raise ValueError('Live execution is forbidden in this probe')\n    return"),
)

def adapt_source(src):
    for old,new in PATCHES:
        if src.count(old)!=1:raise ValueError('Unsupported V5 version: '+old)
        src=src.replace(old,new,1)
    return src

def bind_pair(rows,bodies):
    if len(rows)!=2 or len({r['object_id'] for r in rows})!=2 or set(bodies)!={'paper_cup','paper_cup_b'}:raise ValueError('Expected two unique cups')
    mapping={}
    for r in rows:
        if r.get('class')!='paper_cup':raise ValueError('Wrong object class')
        hits=[(n,math.dist(r['observed_center_xy_mm'],b['xy'])) for n,b in bodies.items() if b['class']=='paper_cup' and math.dist(r['observed_center_xy_mm'],b['xy'])<=10]
        if len(hits)!=1:raise ValueError('Ambiguous simulator binding')
        n,d=hits[0];mapping[r['object_id']]=dict(body=n,xy_error_mm=round(d,3))
    if len({x['body'] for x in mapping.values()})!=2:raise ValueError('Non-bijective binding')
    return mapping

def planner_adapter(v5,layout):
    # The view links were independently accepted by the V3 depth association;
    # coarse YOLO classes are diagnostic, so use those linked side clouds.
    env=dict(vars(v5),v1=SimpleNamespace(LAYOUT=layout),bind_all=bind_pair)
    exec(compile(adapt_source(textwrap.dedent(inspect.getsource(v5.execute_other))),'<cup_v5_preflight_adapter>','exec'),env)
    return env['execute_other']

def rename_pair(world):
    a=world.find("body[@name='paper_cup']");b=world.find("body[@name='paper_cup_b']")
    if a is None or b is None:raise ValueError('Missing cup bodies')
    for body,old,new in ((a,'paper_cup','paper_cup_b'),(b,'paper_cup_b','paper_cup')):
        for e in body.iter():
            n=e.get('name','')
            if n==old or n.startswith(old+'_'):e.set('name',new+n[len(old):])
    # Mesh assets are not renamed; each geom keeps its mesh reference.

def select_target(decision,rows,target,language):
    quality='DEFECT' if target=='defect' else 'NORMAL';box='red' if target=='defect' else 'blue'
    if not language.evaluate(decision,rows,quality,box):raise ValueError('LLM selection gate failed')
    expected=dict(class_filter='paper_cup',quality_filter=quality,defect_filter='shape_deformation' if target=='defect' else 'none',quantity=1,box='right' if target=='defect' else 'left')
    if decision['intent']!=expected:raise ValueError('Unexpected command intent')
    return decision['selected'][0]

def settle_clone(model,data,arm,live,report,emit):
    import mujoco,numpy as np
    state=mujoco.MjData(model);spec=mujoco.mjtState.mjSTATE_INTEGRATION
    buf=np.empty(mujoco.mj_stateSize(model,spec));mujoco.mj_getState(model,data,buf,spec);mujoco.mj_setState(model,state,buf,spec);mujoco.mj_forward(model,state)
    names=('paper_cup','paper_cup_b');bids={n:model.body(n).id for n in names};starts={n:state.body(n).xpos.copy() for n in names};pose=state.qpos[arm.addresses].copy()
    if any(bool(state.eq_active[i]) and int(model.eq_type[i])==int(mujoco.mjtEq.mjEQ_WELD) and any(bid in (int(model.eq_obj1id[i]),int(model.eq_obj2id[i])) for bid in bids.values()) for i in range(model.neq)):raise ValueError('Unexpected initial cup weld')
    dt=float(model.opt.timestep);steps=math.ceil(1.8/dt)
    if not 1<=steps<=10000:raise ValueError('Invalid timestep')
    for i in range(steps):
        if i%max(1,round(.15/dt))==0:live()
        arm.set_pose(state,pose,np.zeros_like(pose));mujoco.mj_step(model,state)
    arm.set_pose(state,pose,np.zeros_like(pose));mujoco.mj_forward(model,state)
    if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Invalid settled state')
    paper=model.geom('paper');top=float(paper.pos[2]+paper.size[2]);records=[]
    for n,bid in bids.items():
        ids=np.where(model.geom_bodyid==bid)[0];active=[int(i) for i in ids if model.geom_contype[i] or model.geom_conaffinity[i]]
        b=state.body(n);v=state.joint(n+'_free').qvel;support=0;unexpected=[]
        for c in state.contact:
            if c.efc_address<0:continue
            g,h=int(c.geom1),int(c.geom2);u,z=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
            if bid not in (u,z):continue
            other=h if u==bid else g
            if other==paper.id or (int(model.geom_bodyid[other])==0 and abs(float(c.pos[2])-top)<.003):support+=1
            else:unexpected.append(model.geom(other).name)
        r=dict(body=n,xy_drift_mm=float(np.linalg.norm(b.xpos[:2]-starts[n][:2])*1000),tilt_deg=math.degrees(math.acos(float(np.clip(b.xmat.reshape(3,3)[2,2],-1,1)))),speed_mm_s=float(np.linalg.norm(v[:3])*1000),angular_speed_rad_s=float(np.linalg.norm(v[3:])),support_contacts=support,unexpected_contacts=unexpected,collision_geoms=len(active),mass_g=float(model.body_mass[bid])*1000)
        records.append(r);emit('[SETTLED CLONE]',r)
        if not (len(active)==360 and all(model.geom_group[i]==5 for i in active) and abs(r['mass_g']-3)<.001 and support>0 and not unexpected and r['xy_drift_mm']<3 and r['tilt_deg']<3 and r['speed_mm_s']<5 and r['angular_speed_rad_s']<.2):raise ValueError('Settled clone gate failed')
    report['settled_clone']=records
    return state

def self_test():
    import xml.etree.ElementTree as ET
    w=ET.fromstring('<worldbody><body name="paper_cup"><freejoint name="paper_cup_free"/><geom name="paper_cup_defect_wall" mesh="d"/></body><body name="paper_cup_b"><freejoint name="paper_cup_b_free"/><geom name="paper_cup_b_normal_wall" mesh="n"/></body></worldbody>')
    rename_pair(w);assert w[0].get('name')=='paper_cup_b' and w[1].get('name')=='paper_cup';assert w[1][0].get('name')=='paper_cup_free' and w[1][1].get('mesh')=='n'
    rows=[dict(object_id='obj_01',**{'class':'paper_cup'},observed_center_xy_mm=[225,55]),dict(object_id='obj_02',**{'class':'paper_cup'},observed_center_xy_mm=[225,-55])];bodies={'paper_cup':dict(xy=[225,55],**{'class':'paper_cup'}),'paper_cup_b':dict(xy=[225,-55],**{'class':'paper_cup'})}
    assert bind_pair(rows,bodies)['obj_01']['body']=='paper_cup'
    for a,b in (([rows[0],rows[0]],bodies),(rows,dict(bodies,paper_cup_b=bodies['paper_cup'])),(rows[:1],bodies)):
        try:bind_pair(a,b)
        except ValueError:pass
        else:raise AssertionError('Unsafe binding accepted')
    try:adapt_source('wrong version')
    except ValueError:pass
    else:raise AssertionError('Unexpected source version accepted')
    print('[SELF TEST] 7 rename/binding/version checks passed; no robot or inference')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--swap',action='store_true');p.add_argument('--target',choices=('defect','normal'),default='defect');p.add_argument('--max-candidates',type=int,default=48);p.add_argument('--max-drop-candidates',type=int,default=48);a=p.parse_args();a.execute=False
    if not (1<=a.max_candidates<=100 and 1<=a.max_drop_candidates<=100):p.error('Candidate budgets must be 1..100')
    if a.self_test:
        self_test()
        from l3_cup_db_pad_diagnostic_v2 import self_test as mask_test
        mask_test();return 0
    import numpy as np,cv2,mujoco
    import l3_integrated_quality_v3 as q
    import l3_integrated_scene_v2 as obs
    import l3_cup_db_fusion_probe_v1 as fusion
    import l3_cup_db_pad_diagnostic_v2 as maskfix
    import l3_cup_db_collision_probe_v1 as collision
    import l3_cup_db_command_probe_v3 as language
    import l3_integrated_execution_v5 as v5
    src=BASE/'cup_db_preview_v3_runs'
    for n in ('normal.obj','defect.obj','normal_rim.obj','defect_rim.obj','cup_print.png'):
        if not (src/n).is_file():raise FileNotFoundError(src/n)
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim
    from vision import YoloSensor
    from queue import Empty
    out=BASE/'cup_db_grasp_preview_v2_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(status='BLOCKED',scope='fresh settled cloned-state V3 cup pair; real convex collision pieces with restored workcell masks; full simulator path preflight only; canonical target slot; no live arm motion or hardware',swap=a.swap,target_test=a.target,motion_authorized=False,hardware_motion_authorized=False,simulation_motion_started=False)
    side=-.055 if a.swap else .055
    layout={'paper_cup':(.225,side if a.target=='defect' else -side,20),'paper_cup_b':(.225,-side if a.target=='defect' else side,20)}
    parts={k:collision.pieces(src,k)[0] for k in ('normal','defect')}
    runner=planner_adapter(v5,layout)
    original=sim.add_scene_objects;old=(sim.FIXED_POSES,sim.run_simulation,q.v1.EXPECTED,sys.argv[:])
    def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)
    def save(name,rgb):
        ok,buf=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('PNG encode failed')
        (out/name).write_bytes(buf.tobytes())
    def build(assets,world,top,selection):
        maskfix.corrected_build(original,assets,world,top,src,parts)
        if a.target=='normal':rename_pair(world)
        q.add_quality_camera(world)
    def run(model,data,arm,safety,viewer,commands):
        def live():
            if not viewer.is_running():raise RuntimeError('Viewer closed')
            while True:
                try:c=commands.get_nowait()
                except Empty:break
                if c is None or isinstance(c,str) and c in ('quit','reset'):raise RuntimeError('User stopped')
        report['compiled_mask_validation']=maskfix.validate_masks(model);emit('[CORRECTED MASKS]',report['compiled_mask_validation'])
        data=settle_clone(model,data,arm,live,report,emit)
        sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml');sensor.decode=lambda raw,scale,left,top,w,h,detail=False:q.v1.raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        empty=mujoco.MjData(model);empty.qpos[:]=data.qpos
        for n in layout:empty.joint(n+'_free').qpos[2]=sim.FLOOR_Z-1
        mujoco.mj_forward(model,empty)
        renderer=viewer.renderer;paper=model.geom('paper');top=float(paper.pos[2]+paper.size[2]);opt=mujoco.MjvOption();opt.geomgroup[5]=0
        def capture(s,cam,depth=False):
            renderer.update_scene(s,camera=cam,scene_option=opt)
            if not depth:return renderer.render().copy()
            renderer.enable_depth_rendering()
            try:return renderer.render().copy()
            finally:renderer.disable_depth_rendering()
        views={};report['views']=views;report['raw_view_boxes']={}
        for name in q.VIEWS:
            live();cam='l3_obs_'+name;rgb=capture(data,cam);depth=capture(data,cam,True);bg=capture(empty,cam,True);c=data.camera(cam)
            rows,boxes=q.inspect_view(rgb,depth,bg,c.xpos.copy(),c.xmat.copy(),float(model.camera(cam).fovy[0]),paper.pos.copy(),paper.size.copy(),sensor,name,out,save)
            # Cross-class evidence refers to the same depth component; preserve all raw boxes.
            for r in rows:
                e=[*r.get('full_evidence',[]),*r.get('crop_evidence',[])];kind=evidence_type(e);r['type_evidence']=kind
                if not r['rejection'] and kind=='paper_cup':
                    r.update(class_verified=True,confidence=max(b['confidence'] for b in e if b['name']=='paper_cup'));r['class']='paper_cup'
                else:r.update(class_verified=False);r['class']=None
            views[name]=rows;report['raw_view_boxes'][name]=boxes;emit('[VIEW]',dict(view=name,raw_boxes=boxes,objects=[dict(id=r['view_id'],evidence=r['type_evidence'],names=evidence_names(r.get('full_evidence',[])+r.get('crop_evidence',[])),xy=r['observed_center_xy_mm'],height_mm=r['height_mm'],rejection=r['rejection']) for r in rows]))
        fused,result=obs.fuse(views);report['observation']=result;report['objects']=fused;emit('[OBSERVATION]',result)
        if len(fused)!=2 or result.get('association_issues') or len({r['object_id'] for r in fused})!=2:raise ValueError('Incomplete or ambiguous depth association')
        if any(len(v)!=2 or any(r['rejection'] for r in v) for v in views.values()) or any(len(r['views'])!=len(views) for r in fused):raise ValueError('Incomplete depth coverage across views')
        if math.dist(*(r['observed_center_xy_mm'] for r in fused))<95:raise ValueError('Cups too close for isolated crops')
        url=os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435');cam='l3_quality_target';camid=model.camera(cam).id
        def target(r,offset):
            live();x,y=np.asarray(r['observed_center_xy_mm'])/1000;pos,rot=q.view_pose([x,y,top+r['height_mm']/2000],offset)
            model.cam_pos[camid]=pos;quat=np.zeros(4);mujoco.mju_mat2Quat(quat,np.ascontiguousarray(rot.reshape(-1)));model.cam_quat[camid]=quat;mujoco.mj_forward(model,data)
            rgb=capture(data,cam);d=capture(data,cam,True);c=data.camera(cam);xyz=obs.world_points(d,c.xpos.copy(),c.xmat.copy(),float(model.cam_fovy[camid]));return rgb,d,xyz
        for r in fused:
            oid=r['object_id'];matched=[v for vs in views.values() for v in vs if v['view_id'] in r['views']]
            overview=[evidence_names(v.get('full_evidence',[])+v.get('crop_evidence',[])) for v in matched];r['overview_names']=overview
            closeups=[];r['closeup_yolo']=closeups
            emit('[TYPE RECOVERY]',dict(object_id=oid,overview_names=overview,action='inspect depth-isolated closeups'))
            evidence=[];r['inspection_views']=evidence
            for i,offset in enumerate(((-.105,.07,.18),(-.105,-.07,.18),(.10,0,.18)),1):
                tag=f'{oid}_quality_view{i}'
                try:
                    rgb,d,xyz=target(r,offset);save(tag+'_frame.png',rgb);np.save(out/(tag+'_depth.npy'),d,allow_pickle=False)
                    crop,meta=q.isolated_crop(rgb,xyz,r['observed_center_xy_mm'],top,r['height_mm'],.047);save(tag+'.png',crop)
                    cb=isolated_yolo_boxes(sensor,crop);closeups.append(evidence_names(cb));emit('[CLOSEUP YOLO]',dict(object_id=oid,view=i,boxes=cb))
                    v,_,elapsed=q.request_vlm(out/(tag+'.png'),url,fusion.PROMPT,fusion.SCHEMA,fusion.validate,out,tag);evidence.append(dict(view=i,vlm=v,vlm_s=elapsed,**meta))
                except Exception as e:evidence.append(dict(view=i,error=f'{type(e).__name__}: {e}'))
                emit('[QUALITY VIEW]',dict(object_id=oid,**evidence[-1]))
            r['visual_state']=state(evidence);r['state']=r['visual_state'];r['type_verified']=type_gate(overview,closeups,evidence)
            r['overview_conflicts']=sorted({n for group in overview for n in group}-{'paper_cup','defect'})
            emit('[TYPE FUSION]',dict(object_id=oid,overview_conflicts=r['overview_conflicts'],closeup_names=closeups,verified=r['type_verified'],policy='three depth-isolated YOLO views; at least one explicit cup; three agreeing VLM types; overview diagnostic only'))
            if not r['type_verified']:r['state']='UNKNOWN'
            r['fused_type']='paper_cup' if r['type_verified'] else 'UNKNOWN';r['rim_evidence']=[]
            for i,offset in enumerate(((.006,0,.22),(-.006,0,.22)),1):
                try:
                    rgb,d,xyz=target(r,offset);save(f'{oid}_rim{i}.png',rgb);m=q.cup_rim_geometry(xyz,r['observed_center_xy_mm'],top)
                except Exception as e:m=dict(rim_status='UNKNOWN',error=str(e))
                r['rim_evidence'].append(m);emit('[RIM DIAGNOSTIC]',dict(object_id=oid,view=i,**{k:v for k,v in m.items() if k!='rim_points_mm'}))
            r['state']=quality_gate(r['state'],r['rim_evidence'])
            emit('[PAIR QUALITY]',dict(object_id=oid,state=r['state'],visual_state=r['visual_state'],type=r['fused_type'],rim_votes=[e.get('rim_status') for e in r['rim_evidence']],overview_names=overview,closeup_names=closeups,xy=r['observed_center_xy_mm']))
        chosen=select(fused);correct=False
        if chosen:correct=all(math.dist(chosen[k]['observed_center_xy_mm'],[225.,side*1000 if k=='DEFECT_VISIBLE' else -side*1000])<20 for k in chosen)
        report.update(status='CUP_WORKCELL_PAIR_READY' if chosen and correct else 'CUP_WORKCELL_PAIR_REVIEW',selections=chosen,fixture_evaluation_pass=correct)
        if not correct:raise ValueError('Fresh pair quality/fixture gate failed')
        rows=language.adapt(report)
        # Keep the actual observed component links and inspection evidence for V5.
        report['objects']=[dict(r,**{k:v for k,v in next(x for x in fused if x['object_id']==r['object_id']).items() if k not in r}) for r in rows]
        cmd=COMMANDS['DEFECT_VISIBLE' if a.target=='defect' else 'NORMAL_VISIBLE']
        decision=language.plan_v3(cmd,rows);report['command_result']=decision;emit('[COMMAND RESULT]',decision)
        selected=select_target(decision,rows,a.target,language)
        import scene_objects as scene
        emit('[PREFLIGHT GATE]',dict(selected=selected,execute=False,hardware=False))
        runner(model,data,arm,safety,viewer,commands,scene,paper,report,selected,views,out,save,emit,a)
    try:
        sim.add_scene_objects=build;sim.FIXED_POSES=layout;q.v1.EXPECTED={'paper_cup':2};sim.run_simulation=run;sys.argv=[sys.argv[0]];sim.main()
    except (Exception,KeyboardInterrupt) as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
    finally:
        sim.add_scene_objects=original;sim.FIXED_POSES,sim.run_simulation,q.v1.EXPECTED,sys.argv=old
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');emit('[RESULT]',{k:v for k,v in report.items() if k not in ('views','objects')});print('[SAVED]',out,flush=True)
    return 0 if report['status']=='FULL_PATH_PREVIEW_READY' else 1

