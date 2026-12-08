"""Simulation-only ball inspection and pick/place. --execute explicitly enables simulated motion.
Fresh RGB-D and aligned virtual close-up determine quality; simulator truth is used only for body binding and physics verification.
Dented visual mesh retains spherical collision geometry. No hardware or VLM.
V3: sphere-specific exact tray containment, including natural resting contact near an inner wall.
Keep contact, release, floor, velocity and protected-object gates. No original L2 source edits.
"""
import argparse
import copy
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from queue import Empty
import numpy as np
import cv2
from l3_ball_depth_probe import compare_depth, self_test as depth_self_test
from l3_defect_variants_preview import dented_ball
from l3_quality_probe import raw_decode
from l3_ball_mixed_probe_v2 import aligned_compare, self_test as alignment_self_test
from l3_command_demo_v4 import bind_unique, verify_placement, placement_self_test, tilt_deg
from l3_wrist_identity_probe import match_xy

BASE = Path(__file__).resolve().parent
PATTERN = re.compile(r'불량(?:품)?\s*(?:탁구공|핑퐁볼)\s*(?:한\s*개|하나|1\s*개)?\s*(?:을|를)?\s*(왼쪽|좌측|오른쪽|우측)\s*(?:박스|상자)(?:에|로|으로)\s*(?:옮겨|넣어|보내|이동해)\s*(?:줘|주세요|주십시오)?[.!]?')


def parse_command(text):
    m = PATTERN.fullmatch(text.strip())
    return dict(class_name='pingpong', quantity=1, quality_filter='DEFECT', box='left' if m[1] in ('왼쪽','좌측') else 'right') if m else None


def overlap(a, b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def valid_box(b, w, h):
    a = b.get('bbox', [])
    c = b.get('confidence', 0)
    return (b.get('name')=='pingpong' and len(a)==4 and np.isfinite([*a,c]).all()
            and .5<=c<=1 and 2<a[0]<a[2]<w-2 and 2<a[1]<a[3]<h-2
            and min(a[2]-a[0],a[3]-a[1])>=24)


def wrist_boxes(boxes,w,h):
    balls = [b for b in boxes if b.get('name')=='pingpong']
    if len(balls)!=2 or not all(valid_box(b,w,h) for b in balls):
        raise ValueError('Expected two distinct, uncut and confident pingpong detections')
    if overlap(balls[0]['bbox'],balls[1]['bbox']):
        raise ValueError('Overlapping ball detections')
    return sorted(balls,key=lambda b:b['bbox'][0])


def closeup_box(boxes,w,h):
    # The camera is aimed at the observed centre, not a fixture body name.
    central=[]
    for b in boxes:
        if not valid_box(b,w,h): continue
        a=b['bbox']; cx=(a[0]+a[2])/2; cy=(a[1]+a[3])/2
        if abs(cx-w/2)<=.12*w and abs(cy-h/2)<=.12*h: central.append(b)
    if len(central)!=1: return None
    target=central[0]
    if any(b is not target and b.get('name')=='pingpong' and overlap(b['bbox'],target['bbox']) for b in boxes):return None
    return target


def choose(rows):
    if len(rows)!=2 or len({r['object_id'] for r in rows})!=2:return None
    if not all(r.get('class_verified') for r in rows):return None
    if sorted(r.get('visible_shape','UNKNOWN') for r in rows)!=['DENT_DETECTED','NO_DENT_IN_VIEW']:return None
    return next(r['object_id'] for r in rows if r['visible_shape']=='DENT_DETECTED')


def pair_balls(scene,original,assets,world,top,selection):
    original(assets,world,top,'pingpong')
    first=world.find("body[@name='pingpong']")
    if first is None:raise ValueError('Original ball missing')
    second=copy.deepcopy(first)
    for e in second.iter():
        if 'name' in e.attrib:e.set('name',e.get('name').replace('pingpong','pingpong_b',1))
    world.append(second)
    dented_ball(scene,assets,first)


def sphere_template():
    # Known product nominal diameter 40 mm; no scene pose or defect data.
    t,p=np.meshgrid(np.linspace(0,np.pi,49),np.linspace(0,2*np.pi,96,endpoint=False),indexing='ij')
    return .020*np.stack((np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)),axis=-1).reshape(-1,3)


def load_reference(folder):
    meta=json.loads((folder/'capture.json').read_text(encoding='utf-8'))
    if meta.get('case')!='normal_ball' or any(meta.get(k)!=v for k,v in [('distance_m',.14),('azimuth_deg',145.),('elevation_deg',-70.)]):
        raise ValueError('Reference must be normal ball at the previously validated camera geometry')
    d=np.load(folder/'depth_m.npy',allow_pickle=False)
    b=(meta.get('selected_box') or {})
    if d.ndim!=2 or not valid_box(b,d.shape[1],d.shape[0]):raise ValueError('Invalid reference depth or detection')
    return d,b['bbox']


def self_test():
    assert parse_command('불량 탁구공 한 개를 오른쪽 박스로 옮겨줘')['box']=='right'
    assert parse_command('불량 핑퐁볼 하나를 좌측 상자에 넣어주세요')['box']=='left'
    assert parse_command('불량 탁구공 두 개를 오른쪽 박스로 옮겨줘') is None
    assert parse_command('정상 탁구공을 오른쪽 박스로 옮겨줘') is None
    a=dict(name='pingpong',confidence=.9,bbox=[80,90,160,170]);b=dict(name='pingpong',confidence=.95,bbox=[400,90,480,170]);c=dict(name='pingpong',confidence=.95,bbox=[260,180,380,300])
    assert wrist_boxes([b,a],640,480)==[a,b]
    for bad in ([a],[a,a],[a,dict(b,bbox=[0,90,80,170])]):
        try:wrist_boxes(bad,640,480)
        except ValueError:pass
        else:raise AssertionError('Ambiguous or clipped accepted')
    assert closeup_box([a,c],640,480)==c
    assert closeup_box([c,c.copy()],640,480) is None
    assert closeup_box([a,b],640,480) is None
    rows=[dict(object_id='a',class_verified=True,visible_shape='DENT_DETECTED'),dict(object_id='b',class_verified=True,visible_shape='NO_DENT_IN_VIEW')]
    assert choose(rows)=='a'
    assert choose(rows[::-1])=='a'
    assert choose([rows[0],dict(rows[1],visible_shape='UNKNOWN')]) is None
    assert choose([rows[0],dict(rows[1],class_verified=False)]) is None
    assert np.allclose(np.linalg.norm(sphere_template(),axis=1),.020)
    print('16 command, detection, selection and sphere-template checks passed; no motion')
    depth_self_test()


def ball_lift_gate(lift,shift,contact,held):
    if not (math.isfinite(lift) and math.isfinite(shift) and lift>=30 and 0<=shift<=5 and contact and held):
        raise ValueError('Ball lift gate failed')


MAX_LINEAR_SPEED = .020
MAX_ANGULAR_SPEED = .30


def needs_settling(speed, angular):
    if not all(math.isfinite(x) and x >= 0 for x in (speed, angular)):
        raise ValueError('Invalid ball velocity')
    return speed > MAX_LINEAR_SPEED or angular > MAX_ANGULAR_SPEED


def verify_ball_placement(metrics, shift_mm):
    # Keep the inherited geometry and stability thresholds; explain every failure.
    flags = ('inside_destination_box_xy', 'on_box_floor', 'box_base_contact', 'detached', 'clear_of_arm')
    speed, angular = metrics['settled_speed_m_s'], metrics['settled_angular_rad_s']
    try:
        verify_placement(*(metrics[k] for k in flags), shift_mm, speed, angular)
    except ValueError as exc:
        failures = [k for k in flags if not metrics[k]]
        if not math.isfinite(shift_mm) or not 0 <= shift_mm <= 5: failures.append('other_ball_shift_mm')
        if not math.isfinite(speed) or not 0 <= speed <= MAX_LINEAR_SPEED: failures.append('linear_speed')
        if not math.isfinite(angular) or not 0 <= angular <= MAX_ANGULAR_SPEED: failures.append('angular_speed')
        raise ValueError('Ball placement gate failed: ' + ', '.join(failures)) from exc


def settling_tests():
    assert not needs_settling(.020, .30)
    assert needs_settling(.021, .1)
    assert needs_settling(.01, .31)
    for a,b in [(float('nan'),0),(0,-1)]:
        try:needs_settling(a,b)
        except ValueError:pass
        else:raise AssertionError('Invalid velocity accepted')
    m=dict(inside_destination_box_xy=True,on_box_floor=True,box_base_contact=True,detached=True,clear_of_arm=True,settled_speed_m_s=.005,settled_angular_rad_s=.1)
    verify_ball_placement(m, .4)
    for change,shift,expected in [({'settled_angular_rad_s':.31},0,'angular_speed'),({'settled_speed_m_s':.021},0,'linear_speed'),({},5.01,'other_ball_shift_mm'),({'box_base_contact':False},0,'box_base_contact')]:
        try:verify_ball_placement(dict(m,**change),shift)
        except ValueError as e:assert expected in str(e)
        else:raise AssertionError('Invalid placement accepted')
    print('10 ball settling and diagnostic checks passed; no motion')


def execution_tests():
    ball_lift_gate(35,.4,True,True)
    for v in [(29,0,True,True),(35,5.1,True,True),(35,0,False,True),(35,0,True,False),(float('nan'),0,True,True)]:
        try:ball_lift_gate(*v)
        except ValueError:pass
        else:raise AssertionError('Unsafe lift accepted')
    for side in (-55,55):
        b=bind_unique({'a':[225,side],'b':[225,-side]},{'pingpong':[225,side],'pingpong_b':[225,-side]})
        assert b['a']['body']=='pingpong' and b['b']['body']=='pingpong_b'
    first=[{'object_id':'a','surface_xyz_mm':[225,55,40]},{'object_id':'b','surface_xyz_mm':[225,-55,40]}]
    second=[{'object_id':'d','surface_xyz_mm':[226,-55,40]},{'object_id':'c','surface_xyz_mm':[224,55,40]}]
    assert match_xy(first,second)[0]['second_id']=='c'
    assert match_xy(first,[dict(second[0]),dict(second[1],surface_xyz_mm=[245,55,40])]) is None
    placement_self_test()
    print('10 ball execution helper checks passed; no motion')


def sphere_tray_geometry(center_local, radius, half_size, floor_z, rim_z):
    """Analytic extent of a sphere in tray-local metres. No arbitrary wall gap."""
    c=np.asarray(center_local,dtype=float); half=np.asarray(half_size,dtype=float)
    if c.shape!=(3,) or half.shape!=(2,) or not np.isfinite(np.r_[c,half,radius,floor_z,rim_z]).all() or radius<=0 or np.any(half<=0) or rim_z<=floor_z:
        raise ValueError('Invalid sphere or box geometry')
    clearance=half-np.abs(c[:2])-radius
    floor_gap=float(c[2]-radius-floor_z)
    inside=bool(np.all(clearance>=-1e-9) and c[2]<=rim_z)
    return dict(inside_destination_box_xy=inside, on_box_floor=bool(inside and abs(floor_gap)<=.007),
                wall_clearance_mm=(clearance*1000).round(3).tolist(),
                sphere_center_box_mm=(c*1000).round(3).tolist(), sphere_radius_mm=round(radius*1000,3),
                box_inner_half_size_mm=(half*1000).round(3).tolist(), floor_gap_mm=round(floor_gap*1000,3))


def ball_geometry_tests():
    # Original red tray: center (30,-215) mm, half interior 71 mm.
    def check(x,y,z=.023926):
        return sphere_tray_geometry([x-.030,y+.215,z],.020,[.071,.071],.004,.040)
    a=check(.032533,-.165266)
    assert a['inside_destination_box_xy'] and a['on_box_floor']
    assert a['wall_clearance_mm']==[48.467,1.266]
    assert check(.032524,-.164380)['inside_destination_box_xy']
    assert check(.030,-.164)['inside_destination_box_xy']  # tangent to inner wall
    assert not check(.030,-.1639)['inside_destination_box_xy']
    assert not check(.0811,-.215)['inside_destination_box_xy']
    assert not check(.030,-.215,.060)['inside_destination_box_xy']
    assert not check(.030,-.215,.035)['on_box_floor']
    assert not check(.030,-.215,.010)['on_box_floor']
    try: sphere_tray_geometry([0,0,.024],float('nan'),[.071,.071],.004,.040)
    except ValueError: pass
    else: raise AssertionError('Nonfinite geometry accepted')
    print('9 sphere tray geometry checks passed; no motion')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true');p.add_argument('--swap',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--max-candidates',type=int,default=120);p.add_argument('--max-drop-candidates',type=int,default=24);p.add_argument('--extra-settle-seconds',type=float,default=6.0,help='Additional bounded settling time after the original 1.2 s')
    p.add_argument('--command',default='불량 탁구공 한 개를 오른쪽 박스로 옮겨줘')
    p.add_argument('--reference',type=Path,default=BASE/'ball_depth_runs/20261126_125534_594887/reference')
    args=p.parse_args()
    if args.self_test:alignment_self_test();execution_tests();settling_tests();ball_geometry_tests();return 0
    if not math.isfinite(args.extra_settle_seconds) or not 0<=args.extra_settle_seconds<=12:p.error("Extra settling time must be 0..12 seconds")
    if not 1<=args.max_candidates<=300 or not 1<=args.max_drop_candidates<=300:p.error("Candidate budgets must be 1..300")
    intent=parse_command(args.command)
    if intent is None:p.error('Only a single defective pingpong ball and left/right box supported')
    intent['class']=intent.pop('class_name')
    ref,refbox=load_reference(args.reference)
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import mujoco
    import dofbot_sim as sim, scene_objects as scene
    import object_pick as l2_pick
    from vision import YoloSensor,locate_on_mat
    from camera_pose import fit_pose
    from object_pick import ObjectPlanner, GRIP_CHECKS, motion_pose, FRAME_INTERVAL, both_pads_touch, plan_box_drop, _on_box_floor
    out=BASE/'ball_pick_place_v3_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(scope='two-ball fixture; stationary wrist RGB-D and observation-directed virtual close-up; visible depth; simulator-only pose binding and physical verification; no hardware',intent=intent,status='BLOCKED',motion_authorized=False,hardware_motion_authorized=False,evaluation_layout_only={'swap':args.swap},reference=str(args.reference))
    def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)
    def save(name,rgb):
        if not cv2.imwrite(str(out/name),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):raise ValueError('Image save failed')
    def stop(viewer,commands):
        if not viewer.is_running():raise RuntimeError('Viewer closed')
        while True:
            try:cmd=commands.get_nowait()
            except Empty:break
            if cmd is None or isinstance(cmd,str) and cmd in ('quit','reset'):raise RuntimeError('User stopped')
    original=sim.add_scene_objects
    sim.add_scene_objects=lambda assets,world,paper_top,selection:pair_balls(scene,original,assets,world,paper_top,selection)
    side=.055 if args.swap else -.055
    sim.FIXED_POSES={'pingpong':(.225,side,0),'pingpong_b':(.225,-side,0)}
    def run(model,data,arm,safety,viewer,commands):
        stop(viewer,commands)
        sensor=YoloSensor(root/'models/best.onnx',root/'models/data.yaml')
        sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        rgb,depth,pos,rot,fovy,paper,size,_=viewer._capture_rgbd()
        save('wrist.png',rgb);np.save(out/'wrist_depth.npy',depth,allow_pickle=False)
        boxes=sensor.detect(rgb)['boxes'];report['raw_boxes']=boxes;emit('[YOLO]',boxes)
        h,w=rgb.shape[:2];rows=[];report['objects']=rows;top=float(paper[2]+size[2]);annotated=rgb.copy()
        for i,b in enumerate(wrist_boxes(boxes,w,h),1):
            obs=locate_on_mat(b['bbox'],depth,pos,rot,fovy,paper,size,homography=None)
            if obs is None or len(obs.points)<100 or not np.isfinite(obs.points).all():raise ValueError('Insufficient ball depth')
            origin,quat,error=fit_pose('pingpong',obs,sphere_template(),top)
            if not np.isfinite(origin).all() or not np.isfinite(error) or error>.008 or np.linalg.norm(origin[:2]-obs.center[:2])>.012:raise ValueError('Unreliable sphere-centre fit')
            r=dict(object_id=f'ball_{i}',class_verified=True,confidence=b['confidence'],bbox_xyxy=b['bbox'],surface_xyz_mm=(obs.center*1000).round(3).tolist(),fitted_center_mm=(origin*1000).round(3).tolist(),fit_error_mm=round(error*1000,3),observed_quality='UNKNOWN',motion_authorized=False)
            rows.append(r);emit('[OBSERVE]',r)
            x,y,X,Y=map(round,b['bbox']);cv2.rectangle(annotated,(x,y),(X,Y),(0,255,0),2);cv2.putText(annotated,r['object_id'],(x,max(15,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
        save('wrist_ids.png',annotated)
        if math.dist(rows[0]['fitted_center_mm'][:2],rows[1]['fitted_center_mm'][:2])<70:raise ValueError('Ambiguous ball separation')
        for r in rows:
            stop(viewer,commands)
            cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE
            x,y=np.array(r['fitted_center_mm'][:2])/1000
            cam.lookat[:]=[x,y,top+.020];cam.distance=.14;cam.azimuth=145.;cam.elevation=-70.
            renderer=viewer.renderer;renderer.update_scene(data,camera=cam);close=renderer.render().copy()
            renderer.enable_depth_rendering()
            try:d=renderer.render().copy()
            finally:renderer.disable_depth_rendering()
            name=r['object_id'];save(name+'_closeup.png',close);np.save(out/(name+'_depth.npy'),d,allow_pickle=False)
            found=sensor.detect(close)['boxes'];r['closeup_boxes']=found
            b=closeup_box(found,close.shape[1],close.shape[0]);r['closeup_selected_box']=b
            metrics,diff=aligned_compare(ref,d,refbox,b['bbox'] if b else None)
            r.update(metrics);r['observed_quality']='DEFECT' if metrics['visible_shape']=='DENT_DETECTED' else 'UNKNOWN'
            if diff is not None:
                np.save(out/(name+'_residual_mm.npy'),diff,allow_pickle=False)
                heat=cv2.applyColorMap(np.uint8(np.clip(np.nan_to_num(diff,nan=0),0,10)*25.5),cv2.COLORMAP_TURBO)
                cv2.imwrite(str(out/(name+'_residual.png')),heat)
            emit('[DEPTH QUALITY]',r)
        chosen=choose(rows)
        if chosen is None:raise ValueError('No unique confirmed visible dent; reobserve')
        r=next(r for r in rows if r['object_id']==chosen)
        report.update(status='BALL_SELECTED_FOR_PREVIEW',selected_object_id=chosen,observed_defect='dent',surface_xyz_mm=r['surface_xyz_mm'],fitted_center_mm=r['fitted_center_mm'],destination_box={'left':'blue','right':'red'}[intent['box']])
        if not args.execute:return
        destination_box=report['destination_box']
        def persist(): (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        def check_stop():stop(viewer,commands)
        check_stop();rgb2,depth2,pos2,rot2,fovy2,paper2,size2,_=viewer._capture_rgbd()
        save('reobserve.png',rgb2);np.save(out/'reobserve_depth.npy',depth2,allow_pickle=False)
        second=[];views={}
        for i,b in enumerate(wrist_boxes(sensor.detect(rgb2)['boxes'],rgb2.shape[1],rgb2.shape[0]),1):
            v=locate_on_mat(b['bbox'],depth2,pos2,rot2,fovy2,paper2,size2,homography=None)
            if v is None or len(v.points)<100 or not np.isfinite(v.points).all():raise ValueError('Insufficient new ball depth')
            oid=f'b_ball_{i}';second.append(dict(object_id=oid,**{'class':'pingpong'},surface_xyz_mm=(1000*v.center).round(3).tolist(),bbox_xyxy=b['bbox']));views[oid]=v
        matches=match_xy(rows,second)
        if matches is None:raise ValueError('Ball association failed')
        pairs={m['first_id']:m['second_id'] for m in matches};target=pairs[chosen];other=next(x for x in views if x!=target)
        report.update(reobserved=second,matches=matches,selected_reobserved_id=target,status='PLANNING_PICK');emit('[ASSOCIATION]',matches);persist()
        start=data.qpos[arm.addresses].copy();geometry=mujoco.MjData(model);arm.set_pose(geometry,start,np.zeros_like(start));paper=model.geom('paper');top=float(paper.pos[2]+paper.size[2])
        for i,name in enumerate(('pingpong','pingpong_b')):geometry.joint(name+'_free').qpos[:]=[3+.25*i,0,.2,1,0,0,0]
        mujoco.mj_forward(model,geometry);fitted={}
        # Simulator-only known geometry templates; never use fixture name to choose the defect.
        for oid,slot in ((target,'pingpong'),(other,'pingpong_b')):
            joint=geometry.joint(slot+'_free');template=sphere_template()
            origin,quat,error=fit_pose('pingpong',views[oid],template,top)
            if not np.isfinite(np.r_[origin,quat,error]).all() or error>.008:raise ValueError('Ball pose fit failed')
            joint.qpos[:]=np.r_[origin,quat];mujoco.mj_forward(model,geometry)
            fitted[oid]={'position_mm':(origin*1000).round(3).tolist(),'fit_error_mm':round(float(error*1000),3)}
        binding=bind_unique({k:v['position_mm'][:2] for k,v in fitted.items()},{n:(data.body(n).xpos[:2]*1000).tolist() for n in ('pingpong','pingpong_b')})
        report.update(fitted=fitted,binding=binding);emit('[FIT]',fitted);emit('[BINDING]',binding);persist()
        if binding[target]['body']!='pingpong' or binding[other]['body']!='pingpong_b':raise ValueError('Selected object not supported by canonical ball planning slot')
        body=model.body('pingpong').id;obstacle=model.body('pingpong_b').id;other_initial=data.xpos[obstacle].copy()
        report.update(candidate_trials=[],drop_trials=[],simulation_motion_started=False)
        def run_path(planner,state,body,obstacle,start,path,live,trace):
            origin=state.xpos[body].copy();other_origin=state.xpos[obstacle].copy()
            pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
            grip=None;contact_confirmed=False;obstacles={obstacle}|planner.box_ids
            def upright():return float(state.xmat[body].reshape(3,3)[2,2])
            def guard(carrying):
                if np.linalg.norm(state.xpos[obstacle]-other_origin)>.005:raise ValueError('Other ball moved more than 5 mm')
                if not np.isfinite(state.qpos).all():raise ValueError('Invalid physics state')
                for c in state.contact:
                    if c.efc_address<0:continue
                    u,v=(int(model.geom_bodyid[g]) for g in (c.geom1,c.geom2))
                    if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles) or ((u==body and v==obstacle) or (v==body and u==obstacle)) or (carrying and ((u==body and v in planner.box_ids) or (v==body and u in planner.box_ids))):raise ValueError('Unexpected obstacle contact')
            for stage,q,duration in path:
                check_stop()
                if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError("Unsafe motion path: "+stage)
                row={'stage':stage,'start_axis_z':upright(),'min_axis_z':upright()};trace.append(row)
                if live:print('[MOVE]',stage,flush=True)
                count=max(1,round(duration/dt));first=pose.copy()
                for i in range(count):
                    if live and i%frame_steps==0:check_stop();frame_started=time.monotonic()
                    following,_=motion_pose(first,q,duration,(i+1)*dt)
                    vel=(following-pose)/dt;arm.set_pose(state,pose,vel);mujoco.mj_step(model,state);pose=following
                    if (i+1)%frame_steps==0 or i+1==count:
                        arm.set_pose(state,pose,vel);mujoco.mj_forward(model,state)
                        axis=upright();row['min_axis_z']=min(row['min_axis_z'],axis);row['last_axis_z']=axis;row['last_tilt_deg']=round(tilt_deg(axis),3)
                        guard(grip is not None)
                        if grip is not None and not planner.holding(state,body):raise ValueError("Grip lost during lift")
                        if live:
                            viewer.draw(stage,pose);time.sleep(max(0,FRAME_INTERVAL-(time.monotonic()-frame_started)))
                arm.set_pose(state,q,np.zeros_like(q));pose=q.copy();mujoco.mj_forward(model,state);guard(grip is not None)
                axis=upright();row['end_axis_z']=axis;row['end_tilt_deg']=round(tilt_deg(axis),3);row['min_axis_z']=min(row['min_axis_z'],axis)
                if stage in GRIP_CHECKS or stage in GRIP_CHECKS.values():
                    if not both_pads_touch(model,state,body):raise ValueError('Both pad contacts not confirmed')
                    planner.confirm_grip(state,body,stage);contact_confirmed=True;grip=planner.upright_grip_reference(state,body)
                    row['assisted_weld_active']=bool(planner.retained(state,body))
                elif grip is not None:
                    if not planner.holding(state,body):raise ValueError("Grip lost during lift")
                if live:emit('[STAGE]',row);persist()
            lift=float((state.xpos[body,2]-origin[2])*1000);shift=float(np.linalg.norm(state.xpos[obstacle]-other_origin)*1000);held=bool(planner.holding(state,body));axis=upright()
            metrics={'lift_mm':round(lift,3),'other_ball_shift_mm':round(shift,3),'both_pads_confirmed':contact_confirmed,'held':held,'upright_axis_z':axis,'tilt_deg':round(tilt_deg(axis),3),'assisted_weld_active':bool(planner.retained(state,body))}
            if live:report.update(metrics);persist()
            ball_lift_gate(lift,shift,contact_confirmed,held)
            return metrics

        def observed_ball_geometry(state,name,box):
            # Geometry of the existing collision sphere, not the visual dent mesh.
            bid=model.body(name).id; gid=model.geom(name).id
            if int(model.geom_bodyid[gid])!=bid or model.geom_type[gid]!=mujoco.mjtGeom.mjGEOM_SPHERE or not model.geom_contype[gid]:
                raise ValueError('Expected original collidable sphere')
            tray=state.body(f'{box}_box')
            local=tray.xmat.reshape(3,3).T @ (state.geom_xpos[gid]-tray.xpos)
            return sphere_tray_geometry(local,float(model.geom_size[gid,0]),scene.box_inner_half_size(model,box),2*scene.BASE_HALF_THICKNESS,scene.HEIGHT)

        def run_drop(planner,state,body,obstacle,start,path,live,trace,other_initial):
            # Planning and execution use the identical loop, including extra settling.
            pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
            name=model.body(body).name;box=destination_box;base_geom=model.geom(f'{box}_box_base').id
            obstacles={obstacle}|planner.box_ids
            if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('No verified held ball')
            released=False
            def upright():return float(state.xmat[body].reshape(3,3)[2,2])
            def shift_mm():return float(np.linalg.norm(state.xpos[obstacle]-other_initial)*1000)
            def contacts():
                return [(int(c.geom1),int(c.geom2)) for c in state.contact if c.efc_address>=0]
            def guard():
                if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Invalid placement physics')
                if shift_mm()>5:raise ValueError('Other ball moved more than 5 mm')
                if not released:
                    if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('Grip lost during transfer')
                for g,h in contacts():
                    u,v=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                    if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles):raise ValueError('Arm collided with obstacle')
                    if (u==body and v==obstacle) or (v==body and u==obstacle):raise ValueError('Target collided with other ball')
                    if not released and ((u==body and v in planner.box_ids) or (v==body and u in planner.box_ids)):raise ValueError('Carried ball collided with box before release')
            guard()
            if sum(stage=='Releasing into box' for stage,_,_ in path)!=1:raise ValueError('Exactly one release stage required')
            full=[*path,('Extra settling verification',path[-1][1].copy(),1.2)]
            # Continue physics with the arm stationary, only if velocity remains high.
            # Appending is bounded by extra_settle_seconds; no damping or velocity reset.
            added_settle=0.0
            for stage,q,duration in full:
                check_stop()
                if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError('Unsafe placement path stage '+stage)
                row={'stage':stage,'start_axis_z':upright(),'min_axis_z':upright()};trace.append(row)
                if live:print('[DROP MOVE]',stage,flush=True)
                if stage=='Releasing into box':
                    guard();planner.release(state,body);released=True
                count=max(1,round(duration/dt));first=pose.copy()
                for i in range(count):
                    if live and i%frame_steps==0:check_stop();frame_started=time.monotonic()
                    following,_=motion_pose(first,q,duration,(i+1)*dt)
                    vel=(following-pose)/dt;arm.set_pose(state,pose,vel);mujoco.mj_step(model,state);pose=following
                    if (i+1)%frame_steps==0 or i+1==count:
                        arm.set_pose(state,pose,vel);mujoco.mj_forward(model,state)
                        axis=upright();row['min_axis_z']=min(row['min_axis_z'],axis);row['last_tilt_deg']=round(tilt_deg(axis),3)
                        guard()
                        if live:viewer.draw(stage,pose);time.sleep(max(0,FRAME_INTERVAL-(time.monotonic()-frame_started)))
                arm.set_pose(state,q,np.zeros_like(q));pose=q.copy();mujoco.mj_forward(model,state);guard()
                row.update(end_axis_z=upright(),end_tilt_deg=round(tilt_deg(upright()),3),released=released)
                if stage in ('Extra settling verification','Adaptive ball settling'):
                    v=state.joint(name+'_free').qvel
                    linear=float(np.linalg.norm(v[:3])); angular=float(np.linalg.norm(v[3:]))
                    row.update(settled_speed_m_s=linear,settled_angular_rad_s=angular,extra_settle_s=added_settle)
                    remaining=args.extra_settle_seconds-added_settle
                    if needs_settling(linear,angular) and remaining>1e-8:
                        chunk=min(.5,remaining);added_settle+=chunk
                        full.append(('Adaptive ball settling',q.copy(),chunk))
                if live:emit('[DROP STAGE]',row);persist()
            geometry=observed_ball_geometry(state,name,box)
            inside=geometry['inside_destination_box_xy'];on_floor=geometry['on_box_floor']
            base_contact=any((g==base_geom and int(model.geom_bodyid[h])==body) or (h==base_geom and int(model.geom_bodyid[g])==body) for g,h in contacts())
            arm_contact=any((int(model.geom_bodyid[g])==body and int(model.geom_bodyid[h]) in planner.arm_bodies) or (int(model.geom_bodyid[h])==body and int(model.geom_bodyid[g]) in planner.arm_bodies) for g,h in contacts())
            detached=bool(released and not planner.retained(state,body) and not planner.holding(state,body))
            velocity=state.joint(name+'_free').qvel
            speed=float(np.linalg.norm(velocity[:3]));angular=float(np.linalg.norm(velocity[3:]))
            metrics={'destination_box':box,'inside_destination_box_xy':inside,'on_box_floor':on_floor,'box_base_contact':base_contact,'detached':detached,'clear_of_arm':not arm_contact,'other_ball_shift_mm':round(shift_mm(),3),'settled_speed_m_s':speed,'settled_angular_rad_s':angular,'final_tilt_deg':round(tilt_deg(upright()),3),'body_xyz_mm':(state.xpos[body]*1000).round(3).tolist()}
            metrics.update(geometry)
            metrics['adaptive_settle_s']=round(added_settle,3)
            trace[-1]['placement_metrics']=metrics
            if live:report['placement_metrics']=metrics;persist()
            verify_ball_placement(metrics,shift_mm())
            return metrics


        class BallPlanner(ObjectPlanner):
            def __init__(self,*a):
                super().__init__(*a);self.pick_count=0;self.drop_count=0
            def predict(self,source,body_id,pose,path,destination=None,protected=()):
                if body_id!=body or protected:raise ValueError('Unsupported planning target or occupied box')
                if destination is not None and destination!=destination_box:raise ValueError('Wrong destination')
                drop=destination is not None
                key='drop_trials' if drop else 'candidate_trials'
                if drop:
                    self.drop_count+=1;number=self.drop_count;budget=args.max_drop_candidates
                else:
                    self.pick_count+=1;number=self.pick_count;budget=args.max_candidates
                if number>budget:raise RuntimeError('Bounded candidate search exhausted: '+key)
                self.blocked_approach=None;self.rejection=('strict ball trial','')
                eq=model.eq_data.copy();entry={'candidate':number,'scene':'live' if source is data else 'planning','stages':[]};passed=False
                try:
                    mujoco.mj_getState(model,source,self.state,self.state_spec);mujoco.mj_setState(model,self.trial,self.state,self.state_spec);mujoco.mj_forward(model,self.trial)
                    if drop:entry['metrics']=run_drop(self,self.trial,body,obstacle,pose,path,False,entry['stages'],source.xpos[obstacle].copy() if source is not data else other_initial)
                    else:entry['metrics']=run_path(self,self.trial,body,obstacle,pose,path,False,entry['stages'])
                    passed=True;entry['passed']=True;return True
                except ValueError as exc:
                    entry['error']=str(exc);self.rejection=('strict ball trial',str(exc));return False
                finally:
                    # On success preserve trial state and weld data for L2 placement preview.
                    if not passed:model.eq_data[:]=eq
                    report[key].append(entry);persist();emit('[DROP TRIAL]' if drop else '[PICK TRIAL]',{'candidate':number,'passed':passed,'scene':entry['scene'],'error':entry.get('error'),'metrics':entry.get('metrics') or (entry['stages'][-1].get('placement_metrics') if entry['stages'] else None)})
        planner=BallPlanner(model,arm,safety)
        if any(data.eq_active[list(planner.constraints.values())]):raise ValueError('Unexpected active grip')
        eq=model.eq_data.copy()
        try:
            print('[PLAN] Ball-specific grip search',flush=True)
            path,_,release=planner.plan(geometry,'pingpong',start,destination=destination_box)
            model.eq_data[:]=eq
            if not planner.predict(data,body,start,path):raise ValueError('Fresh live-state pick trial rejected: '+str(planner.rejection))
        finally:model.eq_data[:]=eq
        report.update(status='PICK_IN_PROGRESS',simulation_motion_started=True,live_stages=[],path=[{'stage':s,'joint_deg':np.rad2deg(q).round(3).tolist(),'duration_s':float(t)} for s,q,t in path]);persist()
        metrics=run_path(planner,data,body,obstacle,start,path,True,report['live_stages']);report.update(pick_status='SIM_PICK_SUCCESS',lift_metrics=metrics);emit('[LIFT RESULT]',metrics);persist()
        pose=path[-1][1].copy();grip_stage=next(s for s,_,_ in path if s in GRIP_CHECKS or s in GRIP_CHECKS.values());cup_wall=False
        if not planner.retained(data,body):planner.retain(data,body)
        report['transfer_assisted_weld_active']=bool(planner.retained(data,body));persist()
        opening=[q[5] for stage,q,_ in release if stage=='Opening gripper'][-1]
        release_angle=opening if opening>pose[5] else 0.
        report.update(status='PLANNING_PLACEMENT',drop_stages=[],grip_stage=grip_stage);persist()
        eq=model.eq_data.copy()
        # L2 performs a second, bottle-style margin check AFTER predict().
        # Scope the replacement to this specific ball and destination and restore it.
        original_floor_check=l2_pick._on_box_floor
        def ball_floor_check(m,d,n,b,margin=0.):
            if m is model and n=='pingpong' and b==destination_box:
                return observed_ball_geometry(d,n,b)['on_box_floor']
            return original_floor_check(m,d,n,b,margin=margin)
        l2_pick._on_box_floor=ball_floor_check
        try:drop=plan_box_drop(planner,data,'pingpong',destination_box,pose,release_angle,cup_wall=cup_wall)
        finally:
            l2_pick._on_box_floor=original_floor_check
            model.eq_data[:]=eq
        report.update(status='PLACEMENT_IN_PROGRESS',drop_path=[{'stage':s,'joint_deg':np.rad2deg(q).round(3).tolist(),'duration_s':float(t)} for s,q,t in drop]);persist()
        metrics=run_drop(planner,data,body,obstacle,pose,drop,True,report['drop_stages'],other_initial)
        report.update(status='SIM_PICK_PLACE_SUCCESS',placement_metrics=metrics);emit('[PLACEMENT RESULT]',{'status':report['status'],**metrics});persist()
        cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.13,-.08 if destination_box=='red' else .08,.08];cam.distance=.66;cam.azimuth=180;cam.elevation=-30
        viewer.renderer.update_scene(data,camera=cam);save('placement_overview.png',viewer.renderer.render().copy())
        viewer.draw('SIM BALL PICK PLACE SUCCESS',drop[-1][1]);time.sleep(1)
    sim.run_simulation=run;sys.argv=[sys.argv[0]]
    try:sim.main()
    except KeyboardInterrupt:report.update(status='STOPPED',error='User interrupted simulation');emit('[STOPPED]',report['error'])
    except Exception as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
    finally:
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');emit('[RESULT]',{k:v for k,v in report.items() if k not in ('objects','raw_boxes','candidate_trials','drop_trials','live_stages','drop_stages','path','drop_path','reobserved')});print('[SAVED]',out,flush=True)
    return 0 if report['status'] in ('BALL_SELECTED_FOR_PREVIEW','SIM_PICK_PLACE_SUCCESS') else 1

