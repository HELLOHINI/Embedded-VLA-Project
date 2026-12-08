"""L3 fixed two-cup fixture: fresh RGB-D/YOLO/VLM + command + assisted placement.
Normal-left and defect-right only. No hardware, no arbitrary layout, no pure grasp claim.
Existing V7/V12 backends are reused unchanged; camera/binding hook runs before motion.
"""
import argparse, json, math, os, sys
from pathlib import Path
from datetime import datetime
BASE=Path(__file__).resolve().parent
ROUTES={
 'normal': ('l3_cup_db_rim_placement_probe_v12', 'cup_db_rim_lift_probe_v5_runs/20261127_024742_583317/report.json', 'cup_db_rim_placement_probe_v11_runs/20261127_025000_667473/report.json'),
 'defect': ('l3_cup_db_rim_placement_probe_v7', 'cup_db_rim_lift_probe_v4_runs/20261127_015900_772622/report.json', 'cup_db_rim_placement_probe_v5_runs/20261127_021824_960802/report.json'),
}

def backend_hint(intent):
    # This is only a fixture naming choice. No motion until fresh observation,
    # independent LLM agreement, and bijective binding all pass.
    return 'normal' if intent and intent.get('quality_filter')=='NORMAL' else 'defect'

def validate_selection(decision, rows, mapping, hint):
    if decision.get('status')!='SELECTED_FOR_PREVIEW':return decision.get('status','BLOCKED'),None
    if any(decision.get(k) is not False for k in ('motion_authorized','hardware_motion_authorized','executable')):raise ValueError('Unsafe decision flags')
    if not decision.get('intent') or decision['intent']!=decision.get('llm_intent'):raise ValueError('Intent disagreement')
    sel=decision.get('selected',[])
    if len(sel)!=1:return 'UNSUPPORTED_ROUTE',None
    item=sel[0];matches=[r for r in rows if r['object_id']==item.get('object_id')]
    if len(matches)!=1:raise ValueError('Selected identity not unique')
    row=matches[0]
    for k in ('class','observed_quality','observed_defects','observed_center_xy_mm','surface_xyz_mm'):
        if row[k]!=item.get(k):raise ValueError('Selected observation mismatch: '+k)
    expected='NORMAL' if hint=='normal' else 'DEFECT';dest='blue' if hint=='normal' else 'red'
    if item['class']!='paper_cup' or item['observed_quality']!=expected or item.get('destination_box')!=dest:return 'UNSUPPORTED_ROUTE',None
    binding=mapping.get(item['object_id'],{})
    if binding.get('body')!='paper_cup' or not 0<=binding.get('xy_error_mm',float('inf'))<=10:raise ValueError('Selected body does not match verified fixture route')
    return 'READY',dict(item,binding=binding)

def self_test():
    a=dict(object_id='obj_02',**{'class':'paper_cup'},observed_quality='NORMAL',observed_defects=[],observed_center_xy_mm=[225,-55],surface_xyz_mm=[225,-55,80])
    b=dict(a,object_id='obj_01',observed_quality='DEFECT',observed_defects=['shape_deformation'],observed_center_xy_mm=[225,55],surface_xyz_mm=[225,55,80])
    i=dict(quality_filter='NORMAL');d=dict(status='SELECTED_FOR_PREVIEW',intent=i,llm_intent=i,selected=[dict(a,destination_box='blue')],motion_authorized=False,hardware_motion_authorized=False,executable=False)
    m={'obj_02':dict(body='paper_cup',xy_error_mm=.4),'obj_01':dict(body='paper_cup_b',xy_error_mm=.5)}
    assert backend_hint(i)=='normal' and backend_hint(None)=='defect'
    assert validate_selection(d,[a,b],m,'normal')[0]=='READY'
    assert validate_selection(dict(d,status='CLARIFY',selected=[]),[a,b],m,'normal')[0]=='CLARIFY'
    assert validate_selection(dict(d,selected=[dict(a,destination_box='red')]),[a,b],m,'normal')[0]=='UNSUPPORTED_ROUTE'
    assert validate_selection(dict(d,selected=[a,b]),[a,b],m,'normal')[0]=='UNSUPPORTED_ROUTE'
    for bad,bind in [(dict(d,llm_intent={}),m),(dict(d,executable=True),m),(d,dict(m,obj_02=dict(body='paper_cup_b',xy_error_mm=0))),(d,dict(m,obj_02=dict(body='paper_cup',xy_error_mm=11))),(dict(d,selected=[dict(a,observed_center_xy_mm=[0,0],destination_box='blue')]),m)]:
        try:validate_selection(bad,[a,b],bind,'normal')
        except ValueError:pass
        else:raise AssertionError('Unsafe selection accepted')
    print('[SELF TEST] 10 selection/route gate checks passed (synthetic only)')

def observe(model,data,renderer,layout,root,report,out,emit):
    import numpy as np,cv2,mujoco
    import dofbot_sim as sim
    import l3_integrated_quality_v3 as q
    import l3_integrated_scene_v2 as obs
    import l3_cup_db_fusion_probe_v1 as fusion
    from vision import YoloSensor
    from l3_cup_db_workcell_probe_v3 import state,evidence_type,evidence_names,type_gate,quality_gate,isolated_yolo_boxes,select
    def live():pass
    def save(name,rgb):
        ok,buf=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('PNG encode failed')
        (out/name).write_bytes(buf.tobytes())
    sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml');sensor.decode=lambda raw,scale,left,top,w,h,detail=False:q.v1.raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
    empty=mujoco.MjData(model);empty.qpos[:]=data.qpos
    for n in layout:empty.joint(n+'_free').qpos[2]=sim.FLOOR_Z-1
    mujoco.mj_forward(model,empty)
    paper=model.geom('paper');top=float(paper.pos[2]+paper.size[2]);opt=mujoco.MjvOption();opt.geomgroup[5]=0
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
    chosen=select(fused)
    # Fixture check is independent of detection: never assign quality by coordinates.
    correct=bool(chosen and all(math.dist(chosen[k]['observed_center_xy_mm'],[225.,55. if k=='DEFECT_VISIBLE' else -55.])<20 for k in chosen))
    report.update(status='CUP_WORKCELL_PAIR_READY' if correct else 'CUP_WORKCELL_PAIR_REVIEW',selections=chosen,fixture_evaluation_pass=correct)
    if not correct:raise ValueError('Fresh pair quality/fixture gate failed')
    return fused

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--command');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return 0
    if not a.command:p.error('--command required')
    import importlib
    import numpy as np,mujoco
    import l3_integrated_command_v2 as bridge
    import l3_cup_db_command_probe_v3 as language
    import l3_integrated_quality_v3 as q
    import l3_cup_db_pad_diagnostic_v2 as masks
    import l3_cup_db_grasp_preview_v2 as grasp
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim
    intent=bridge.parse(a.command);hint=backend_hint(intent)
    module,lift,placement=ROUTES[hint];engine=importlib.import_module(module)
    out=BASE/'l3_cup_db_integrated_v1_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(status='BLOCKED',command=a.command,scope='fresh perception in same settled fixture before assisted clone motion; two fixed routes only',backend_hint=hint,motion_authorized=False,hardware_motion_authorized=False,unassisted_lift_validated=False)
    engine_report={};obs_report=dict(status='BLOCKED',motion_authorized=False,hardware_motion_authorized=False)
    report['observation_report']=obs_report
    original_build=masks.corrected_build;original_settle=grasp.settle_clone;original_expected=q.v1.EXPECTED;original_argv=sys.argv[:]
    def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)
    def build(*args,**kwargs):
        original_build(*args,**kwargs);q.add_quality_camera(args[2])
    # corrected_build(original, assets, world, top, src, parts)
    def gate(model,data,arm,live,inner,inner_emit):
        engine_report.update(ref=inner)
        state=original_settle(model,data,arm,live,inner,inner_emit)
        before_q=state.qpos.copy();before_v=state.qvel.copy();before_eq=state.eq_active.copy()
        layout=sim.FIXED_POSES
        if set(layout)!={'paper_cup','paper_cup_b'}:raise ValueError('Unexpected fixture layout')
        bodies={n:dict(xy=(state.body(n).xpos[:2]*1000).tolist(),**{'class':'paper_cup'}) for n in layout}
        for n,b in bodies.items():
            if math.dist(b['xy'],[1000*v for v in layout[n][:2]])>3:raise ValueError('Fixture position changed')
        # Render in the actual settled model used for subsequent motion.
        with mujoco.Renderer(model,height=480,width=640) as renderer:
            observe(model,state,renderer,layout,root,obs_report,out,emit)
        if not (np.array_equal(before_q,state.qpos) and np.array_equal(before_v,state.qvel) and np.array_equal(before_eq,state.eq_active)):raise ValueError('Observation altered physics state')
        rows=language.adapt(obs_report);binding=grasp.bind_pair(rows,bodies);report['binding']=binding;emit('[FRESH BODY BINDING]',binding)
        decision=language.plan_v3(a.command,rows);report['command_result']=decision;emit('[COMMAND RESULT]',decision)
        status,selected=validate_selection(decision,rows,binding,hint);report['selection_status']=status
        if status!='READY':raise ValueError('No supported motion: '+status)
        report['selected']=selected;report['fresh_gate_passed']=True;emit('[INTEGRATED GATE READY]',selected)
        return state
    try:
        masks.corrected_build=build;grasp.settle_clone=gate;q.v1.EXPECTED={'paper_cup':2}
        sys.argv=[module+'.py','--target',hint,'--assisted-report',str(BASE/lift),'--placement-report',str(BASE/placement)]
        rc=engine.main();r=engine_report.get('ref',{});report['motion_report']=r
        if rc==0 and report.get('fresh_gate_passed') is True and r.get('status')=='CUP_RIM_ASSISTED_PLACEMENT_READY' and r.get('clone_motion_tested') is True and engine.final_gate(r['final']) and r.get('destination_box')==report['selected']['destination_box']:
            report['status']='L3_CUP_INTEGRATED_SIM_READY'
        elif report.get('selection_status') in ('CLARIFY','UNSUPPORTED','UNSUPPORTED_ROUTE') and not r.get('clone_motion_tested'):
            report['status']='L3_CUP_NO_MOTION_'+report['selection_status']
        else:report['error']=r.get('error') or 'Integrated execution did not pass'
    except (Exception,KeyboardInterrupt) as e:report['error']=f'{type(e).__name__}: {e}'
    finally:
        masks.corrected_build=original_build;grasp.settle_clone=original_settle;q.v1.EXPECTED=original_expected;sys.argv=original_argv
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    r=report.get('motion_report',{});emit('[INTEGRATED RESULT]',dict(status=report['status'],command=a.command,selected=report.get('selected'),fresh_gate_passed=report.get('fresh_gate_passed',False),final=r.get('final'),carry_summary=r.get('carry_summary'),clone_motion_tested=r.get('clone_motion_tested',False),assisted_weld_used=r.get('assisted_weld_used',False),hardware_motion_authorized=False,unassisted_lift_validated=False,error=report.get('error')));print('[SAVED]',out,flush=True)
    return 0 if report['status']=='L3_CUP_INTEGRATED_SIM_READY' or report['status'].startswith('L3_CUP_NO_MOTION_') else 1

if __name__=='__main__':raise SystemExit(main())
