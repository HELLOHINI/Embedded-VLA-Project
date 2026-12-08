"""L3 cup pick/place pilot, simulation only; requires explicit --execute."""
import argparse, json, math, os, sys, re, time
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET
from l3_defect_variants_preview import deform_cup_ring
from l3_quality_probe import inspect_crop, raw_decode, validate_and_decide
from l3_command_demo_v4 import bind_unique, verify_placement, placement_self_test, tilt_deg
from l3_wrist_identity_probe import match_xy

PATTERN = re.compile(r'불량(?:품)?\s*(?:미니\s*)?종이컵\s*(?:한\s*개|하나|1\s*개)?\s*(?:을|를)?\s*(왼쪽|좌측|오른쪽|우측)\s*(?:박스|상자)(?:에|로|으로)\s*(?:옮겨|넣어|보내|이동해)\s*(?:줘|주세요|주십시오)?[.!]?')

def parse_command(text):
    m=PATTERN.fullmatch(text.strip())
    if not m: return None
    return {'class':'paper_cup','quantity':1,'quality_filter':'DEFECT','box':'left' if m[1] in ('왼쪽','좌측') else 'right'}

def pair_cups(scene, original, assets, world, paper_top, selection, swap=False):
    original(assets,world,paper_top,'paper_cup')
    first=world.find("body[@name='paper_cup']")
    if first is None: raise ValueError('Original cup missing')
    # Rebuild just the deformed cup with a unique mesh namespace. Reuse material assets.
    if swap:
        for g in list(first.findall('geom')): first.remove(g)
        # Existing normal cup meshes remain in assets. New geometry names need distinct prefix.
        body=first; prefix='cup_deformed'
        second=ET.SubElement(world,'body',name='paper_cup_b',pos=first.get('pos'))
        ET.SubElement(second,'freejoint',name='paper_cup_b_free')
        scene._cup(assets,second,'paper_cup_b')
    else:
        body=ET.SubElement(world,'body',name='paper_cup_b',pos=first.get('pos'))
        ET.SubElement(body,'freejoint',name='paper_cup_b_free'); prefix='paper_cup_b'
    ring=scene._ring
    try:
        scene._ring=lambda r,h,n:deform_cup_ring(ring,r,h,n)
        scene._cup(assets,body,prefix)
    finally:
        scene._ring=ring

def canonical_cup_names(assets,world):
    # Exchange identifiers of the two generated cup bodies AND cup meshes.
    # Do not rename material/texture references or unrelated assets.
    def rename(value):
        if value == 'paper_cup_b' or value.startswith('paper_cup_b_'):
            return 'paper_cup'+value[len('paper_cup_b'):]
        if value == 'paper_cup' or value.startswith('paper_cup_'):
            return 'paper_cup_b'+value[len('paper_cup'):]
        return value
    bodies=[world.find("body[@name='paper_cup']"),world.find("body[@name='paper_cup_b']")]
    if any(b is None for b in bodies): raise ValueError('Missing cup bodies')
    for b in bodies:
        for elem in b.iter():
            for key in ('name','mesh'):
                if key in elem.attrib: elem.set(key,rename(elem.get(key)))
    for elem in assets.findall('mesh'):
        elem.set('name',rename(elem.get('name','')))


def cup_lift_gate(lift,shift,contact,held):
    if not (math.isfinite(lift) and math.isfinite(shift) and lift>=30 and 0<=shift<=5 and contact and held):
        raise ValueError('Cup lift gate failed')


def execution_tests():
    cup_lift_gate(35,.4,True,True)
    for v in [(29,0,True,True),(35,5.1,True,True),(35,0,False,True),(35,0,True,False),(float('nan'),0,True,True)]:
        try:cup_lift_gate(*v)
        except ValueError:pass
        else:raise AssertionError('Unsafe lift accepted')
    a=ET.fromstring('<asset><mesh name="paper_cup_rim_0"/><mesh name="paper_cup_b_rim_0"/><material name="paper_cup_leaves"/></asset>')
    w=ET.fromstring('<worldbody><body name="paper_cup"><freejoint name="paper_cup_free"/><geom name="paper_cup_rim_0" mesh="paper_cup_rim_0"/></body><body name="paper_cup_b"><freejoint name="paper_cup_b_free"/><geom name="paper_cup_b_rim_0" mesh="paper_cup_b_rim_0"/></body></worldbody>')
    canonical_cup_names(a,w)
    assert w[1].get('name')=='paper_cup' and w[1][0].get('name')=='paper_cup_free' and w[1][1].get('mesh')=='paper_cup_rim_0'
    assert a[1].get('name')=='paper_cup_rim_0' and a[2].get('name')=='paper_cup_leaves'
    assert bind_unique({'a':[225,-55],'b':[225,55]},{'paper_cup':[225,-55],'paper_cup_b':[225,55]})['a']['body']=='paper_cup'
    assert match_xy([{'object_id':'a','surface_xyz_mm':[225,-55,75]},{'object_id':'b','surface_xyz_mm':[225,55,75]}],[{'object_id':'d','surface_xyz_mm':[225,55,75]},{'object_id':'c','surface_xyz_mm':[225,-55,75]}])[0]['second_id']=='c'
    placement_self_test()
    print('10 cup execution helper checks passed; no motion')


def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def regions(boxes,w,h):
    rows=sorted([x for x in boxes if x['name']=='paper_cup'],key=lambda r:r['bbox'][0])
    if len(rows)!=2: raise ValueError('Expected two distinct YOLO cup detections')
    out=[]
    for i,r in enumerate(rows,1):
        a=r['bbox']; c=r['confidence']
        if len(a)!=4 or not all(math.isfinite(v) for v in [*a,c]) or not .5<=c<=1 or not (2<a[0]<a[2]<w-2 and 2<a[1]<a[3]<h-2) or min(a[2]-a[0],a[3]-a[1])<24: raise ValueError('Low-confidence, small or clipped cup')
        p=max(3,round(.08*max(a[2]-a[0],a[3]-a[1])))
        roi=[max(0,math.floor(a[0])-p),max(0,math.floor(a[1])-p),min(w,math.ceil(a[2])+p),min(h,math.ceil(a[3])+p)]
        if intersection(roi,rows[1 if i==1 else 0]['bbox']): raise ValueError('Cup crop overlaps another cup')
        out.append({'object_id':f'cup_{i}','class':'paper_cup','bbox_xyxy':a,'roi_xyxy':roi,'confidence':c,'quality':'UNKNOWN','motion_authorized':False})
    return out

def choose(rows):
    if len(rows)!=2 or len({r['object_id'] for r in rows})!=2: raise ValueError('Two distinct cups required')
    # Shape is the supported defect in this pilot. VLM other subtypes are recorded, not accepted as shape evidence.
    states=[]
    for r in rows:
        v=r['vlm']; validate_and_decide('paper_cup',v)
        states.append(v['checks']['shape_deformation'] if v['target_visible']=='YES' else 'UNKNOWN')
    if sorted(states)!=['NO','YES']: return None
    return rows[states.index('YES')]['object_id']

def self_test():
    assert parse_command('불량 종이컵 한 개를 오른쪽 박스로 옮겨줘')['box']=='right'
    assert parse_command('불량 미니종이컵 하나를 좌측 상자에 넣어주세요')['box']=='left'
    assert parse_command('불량 종이컵 두 개를 오른쪽 박스로 옮겨줘') is None
    assert parse_command('정상 종이컵을 오른쪽 박스로 옮겨줘') is None
    a={'name':'paper_cup','bbox':[50,60,110,150],'confidence':.9}; b={'name':'paper_cup','bbox':[200,60,260,150],'confidence':.9}
    assert len(regions([b,a],640,480))==2
    for bad in [[a],[a,a],[a,dict(b,bbox=[0,60,60,150])],[a,dict(b,confidence=.4)]]:
        try: regions(bad,640,480)
        except ValueError: pass
        else: raise AssertionError('Invalid box accepted')
    def row(i,s,vis='YES'):
        return {'object_id':str(i),'vlm':{'target_visible':vis,'checks':{'shape_deformation':s,'tear_or_hole':'NO','stain':'NO'},'reason':'test'}}
    assert choose([row(1,'NO'),row(2,'YES')])=='2'
    assert choose([row(2,'YES'),row(1,'NO')])=='2'
    for bad in [[row(1,'NO'),row(2,'NO')],[row(1,'YES'),row(2,'YES')],[row(1,'YES'),row(2,'UNKNOWN')],[row(1,'YES','NO'),row(2,'NO')]]: assert choose(bad) is None
    print('15 command, crop and shape selection checks passed; no motion')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--max-candidates',type=int,default=120);p.add_argument('--max-drop-candidates',type=int,default=120);p.add_argument('--swap',action='store_true');p.add_argument('--command',default='불량 종이컵 한 개를 오른쪽 박스로 옮겨줘');args=p.parse_args()
    if args.self_test: self_test();execution_tests();return 0
    if not 1<=args.max_candidates<=300 or not 1<=args.max_drop_candidates<=300: p.error("Candidate budgets must be 1..300")
    intent=parse_command(args.command)
    if not intent: p.error('Only a single defective cup and left/right box are supported')
    base=Path(__file__).resolve().parent;root=base.parents[1];sys.path.insert(0,str(root))
    import cv2, numpy as np, mujoco
    import dofbot_sim as sim, scene_objects as scene
    from vision import YoloSensor, locate_on_mat
    from object_pick import ObjectPlanner, GRIP_CHECKS, motion_pose, FRAME_INTERVAL, both_pads_touch, plan_box_drop, _on_box_floor
    from camera_pose import fit_pose
    from queue import Empty
    out=base/'cup_pick_place_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report={'scope':'two-cup fixture; fresh stationary wrist RGB-D; simulator-only pose binding and physical verification; no hardware','intent':intent,'status':'BLOCKED','motion_authorized':False,'hardware_motion_authorized':False,'evaluation_layout_only':{'swap':args.swap}}
    def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)
    def save(name,rgb):
        if not cv2.imwrite(str(out/name),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):raise ValueError('Image save failed')
    original=sim.add_scene_objects
    def fixture(assets,world,paper_top,selection):
        pair_cups(scene,original,assets,world,paper_top,selection,False)
        canonical_cup_names(assets,world)
    sim.add_scene_objects=fixture
    side=.055 if args.swap else -.055
    sim.FIXED_POSES={'paper_cup':(.225,side,20),'paper_cup_b':(.225,-side,20)}
    def run(model,data,arm,safety,viewer,commands):
        sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml');sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        def check_stop():
            if not viewer.is_running(): raise RuntimeError('Viewer closed')
            while True:
                try:cmd=commands.get_nowait()
                except Empty:break
                if cmd is None or (isinstance(cmd,str) and cmd in ('quit','reset')):raise RuntimeError('User stopped simulation')
        check_stop();rgb,depth,pos,rot,fovy,paper,size,_=viewer._capture_rgbd();save('wrist.png',rgb);np.save(out/'wrist_depth.npy',depth)
        boxes=sensor.detect(rgb)['boxes'];report['raw_boxes']=boxes;emit('[YOLO]',boxes)
        h,w=rgb.shape[:2];rows=regions(boxes,w,h);report['objects']=rows
        annotated=rgb.copy()
        for row in rows:
            v=locate_on_mat(row['bbox_xyxy'],depth,pos,rot,fovy,paper,size,homography=None)
            if v is None or len(v.points)<100 or not np.isfinite(v.points).all():raise ValueError('Insufficient cup depth')
            row['surface_xyz_mm']=(1000*v.center).round(3).tolist();row['depth_sample_count']=len(v.points)
            x0,y0,x1,y1=map(round,row['bbox_xyxy']);cv2.rectangle(annotated,(x0,y0),(x1,y1),(0,255,0),2);cv2.putText(annotated,row['object_id'],(x0,max(15,y0-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
        save('wrist_ids.png',annotated);emit('[OBSERVE]',rows)
        if math.dist(rows[0]['surface_xyz_mm'][:2],rows[1]['surface_xyz_mm'][:2])<65:raise ValueError('Ambiguous cup positions')
        for row in rows:
            check_stop();x0,y0,x1,y1=row['roi_xyxy'];crop=rgb[y0:y1,x0:x1];scale=max(1.,256/min(crop.shape[:2]));crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC);fn=row['object_id']+'.png';save(fn,crop)
            print('[INSPECT]',row['object_id'],flush=True)
            raw,parsed,quality,defects,elapsed=inspect_crop(out/fn,'paper_cup',os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435'))
            (out/(row['object_id']+'_raw.json')).write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
            row.update(vlm=parsed,observed_quality=quality,observed_defects=defects,vlm_s=round(elapsed,3));emit('[QUALITY]',row)
        chosen=choose(rows)
        if chosen is None:raise ValueError('No unique confirmed visible shape defect; reobserve')
        r=next(r for r in rows if r['object_id']==chosen)
        report.update(status='CUP_SELECTED_FOR_PREVIEW',selected_object_id=chosen,surface_xyz_mm=r['surface_xyz_mm'],observed_defect='shape_deformation',destination_box={'left':'blue','right':'red'}[intent['box']])
        destination_box=report['destination_box']
        if not args.execute:return
        def persist(): (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        check_stop();rgb2,depth2,pos2,rot2,fovy2,paper2,size2,_=viewer._capture_rgbd()
        save('reobserve.png',rgb2);np.save(out/'reobserve_depth.npy',depth2)
        second=regions(sensor.detect(rgb2)['boxes'],rgb2.shape[1],rgb2.shape[0]);views={}
        for obj in second:
            obj['object_id']='b_'+obj['object_id']
            v=locate_on_mat(obj['bbox_xyxy'],depth2,pos2,rot2,fovy2,paper2,size2,homography=None)
            if v is None or len(v.points)<100 or not np.isfinite(v.points).all():raise ValueError('Insufficient new cup depth')
            obj['surface_xyz_mm']=(1000*v.center).round(3).tolist();views[obj['object_id']]=v
        matches=match_xy(rows,second)
        if matches is None:raise ValueError('Cup association failed')
        pairs={m['first_id']:m['second_id'] for m in matches};target=pairs[chosen];other=next(x for x in views if x!=target)
        report.update(reobserved=second,matches=matches,selected_reobserved_id=target,status='PLANNING_PICK');emit('[ASSOCIATION]',matches);persist()
        start=data.qpos[arm.addresses].copy();geometry=mujoco.MjData(model);arm.set_pose(geometry,start,np.zeros_like(start));paper=model.geom('paper');top=float(paper.pos[2]+paper.size[2])
        for i,name in enumerate(('paper_cup','paper_cup_b')):geometry.joint(name+'_free').qpos[:]=[3+.25*i,0,.2,1,0,0,0]
        mujoco.mj_forward(model,geometry);fitted={}
        # Simulator-only known geometry templates; never use fixture name to choose the defect.
        for oid,slot in ((target,'paper_cup'),(other,'paper_cup_b')):
            joint=geometry.joint(slot+'_free');template=scene.collision_points(model,geometry,slot,surface_step=.004)-joint.qpos[:3]
            origin,quat,error=fit_pose('paper_cup',views[oid],template,top)
            if not np.isfinite(np.r_[origin,quat,error]).all() or error>.012:raise ValueError('Cup pose fit failed')
            joint.qpos[:]=np.r_[origin,quat];mujoco.mj_forward(model,geometry)
            if geometry.body(slot).xmat.reshape(3,3)[2,2]<.8:raise ValueError('Only upright initial cups supported')
            fitted[oid]={'position_mm':(origin*1000).round(3).tolist(),'fit_error_mm':round(float(error*1000),3)}
        binding=bind_unique({k:v['position_mm'][:2] for k,v in fitted.items()},{n:(data.body(n).xpos[:2]*1000).tolist() for n in ('paper_cup','paper_cup_b')})
        report.update(fitted=fitted,binding=binding);emit('[FIT]',fitted);emit('[BINDING]',binding);persist()
        if binding[target]['body']!='paper_cup' or binding[other]['body']!='paper_cup_b':raise ValueError('Selected object not supported by canonical cup planning slot')
        body=model.body('paper_cup').id;obstacle=model.body('paper_cup_b').id;other_initial=data.xpos[obstacle].copy()
        report.update(candidate_trials=[],drop_trials=[],simulation_motion_started=False)
        def run_path(planner,state,body,obstacle,start,path,live,trace):
            origin=state.xpos[body].copy();other_origin=state.xpos[obstacle].copy()
            pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
            grip=None;contact_confirmed=False;obstacles={obstacle}|planner.box_ids
            def upright():return float(state.xmat[body].reshape(3,3)[2,2])
            def guard(carrying):
                if np.linalg.norm(state.xpos[obstacle]-other_origin)>.005:raise ValueError('Other cup moved more than 5 mm')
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
            metrics={'lift_mm':round(lift,3),'other_cup_shift_mm':round(shift,3),'both_pads_confirmed':contact_confirmed,'held':held,'upright_axis_z':axis,'tilt_deg':round(tilt_deg(axis),3),'assisted_weld_active':bool(planner.retained(state,body))}
            if live:report.update(metrics);persist()
            cup_lift_gate(lift,shift,contact_confirmed,held)
            return metrics

        def run_drop(planner,state,body,obstacle,start,path,live,trace,other_initial):
            # Planning and execution use the identical loop, including extra settling.
            pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
            name=model.body(body).name;box=destination_box;base_geom=model.geom(f'{box}_box_base').id
            obstacles={obstacle}|planner.box_ids
            if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('No verified held cup')
            released=False
            def upright():return float(state.xmat[body].reshape(3,3)[2,2])
            def shift_mm():return float(np.linalg.norm(state.xpos[obstacle]-other_initial)*1000)
            def contacts():
                return [(int(c.geom1),int(c.geom2)) for c in state.contact if c.efc_address>=0]
            def guard():
                if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Invalid placement physics')
                if shift_mm()>5:raise ValueError('Other cup moved more than 5 mm')
                if not released:
                    if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('Grip lost during transfer')
                for g,h in contacts():
                    u,v=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                    if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles):raise ValueError('Arm collided with obstacle')
                    if (u==body and v==obstacle) or (v==body and u==obstacle):raise ValueError('Target collided with other cup')
                    if not released and ((u==body and v in planner.box_ids) or (v==body and u in planner.box_ids)):raise ValueError('Carried cup collided with box before release')
            guard()
            if sum(stage=='Releasing into box' for stage,_,_ in path)!=1:raise ValueError('Exactly one release stage required')
            full=[*path,('Extra settling verification',path[-1][1].copy(),1.2)]
            for stage,q,duration in full:
                check_stop()
                if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError('Unsafe placement path stage '+stage)
                if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError("Unsafe motion path: "+stage)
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
                if live:emit('[DROP STAGE]',row);persist()
            points=scene.collision_points(model,state,name);floor=float(state.body(f'{box}_box').xpos[2]+2*scene.BASE_HALF_THICKNESS)
            # L2 box test checks XY containment; a tall bottle can protrude above the rim.
            inside=bool(scene.inside_box(model,state,name,box,margin=.007))
            on_floor=bool(_on_box_floor(model,state,name,box) and abs(float(points[:,2].min())-floor)<=.007)
            base_contact=any((g==base_geom and int(model.geom_bodyid[h])==body) or (h==base_geom and int(model.geom_bodyid[g])==body) for g,h in contacts())
            arm_contact=any((int(model.geom_bodyid[g])==body and int(model.geom_bodyid[h]) in planner.arm_bodies) or (int(model.geom_bodyid[h])==body and int(model.geom_bodyid[g]) in planner.arm_bodies) for g,h in contacts())
            detached=bool(released and not planner.retained(state,body) and not planner.holding(state,body))
            velocity=state.joint(name+'_free').qvel
            speed=float(np.linalg.norm(velocity[:3]));angular=float(np.linalg.norm(velocity[3:]))
            metrics={'destination_box':box,'inside_destination_box_xy':inside,'on_box_floor':on_floor,'box_base_contact':base_contact,'detached':detached,'clear_of_arm':not arm_contact,'other_cup_shift_mm':round(shift_mm(),3),'settled_speed_m_s':speed,'settled_angular_rad_s':angular,'final_tilt_deg':round(tilt_deg(upright()),3),'body_xyz_mm':(state.xpos[body]*1000).round(3).tolist()}
            if live:report['placement_metrics']=metrics;persist()
            verify_placement(inside,on_floor,base_contact,detached,not arm_contact,shift_mm(),speed,angular)
            return metrics


        class CupPlanner(ObjectPlanner):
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
                self.blocked_approach=None;self.rejection=('strict cup trial','')
                eq=model.eq_data.copy();entry={'candidate':number,'scene':'live' if source is data else 'planning','stages':[]};passed=False
                try:
                    mujoco.mj_getState(model,source,self.state,self.state_spec);mujoco.mj_setState(model,self.trial,self.state,self.state_spec);mujoco.mj_forward(model,self.trial)
                    if drop:entry['metrics']=run_drop(self,self.trial,body,obstacle,pose,path,False,entry['stages'],source.xpos[obstacle].copy() if source is not data else other_initial)
                    else:entry['metrics']=run_path(self,self.trial,body,obstacle,pose,path,False,entry['stages'])
                    passed=True;entry['passed']=True;return True
                except ValueError as exc:
                    entry['error']=str(exc);self.rejection=('strict cup trial',str(exc));return False
                finally:
                    # On success preserve trial state and weld data for L2's cup-wall placement preview.
                    if not passed:model.eq_data[:]=eq
                    report[key].append(entry);persist();emit('[DROP TRIAL]' if drop else '[PICK TRIAL]',{'candidate':number,'passed':passed,'scene':entry['scene'],'error':entry.get('error')})
        planner=CupPlanner(model,arm,safety)
        if any(data.eq_active[list(planner.constraints.values())]):raise ValueError('Unexpected active grip')
        eq=model.eq_data.copy()
        try:
            print('[PLAN] Cup-specific grip search',flush=True)
            path,_,release=planner.plan(geometry,'paper_cup',start,destination=destination_box)
            model.eq_data[:]=eq
            if not planner.predict(data,body,start,path):raise ValueError('Fresh live-state pick trial rejected: '+str(planner.rejection))
        finally:model.eq_data[:]=eq
        report.update(status='PICK_IN_PROGRESS',simulation_motion_started=True,live_stages=[],path=[{'stage':s,'joint_deg':np.rad2deg(q).round(3).tolist(),'duration_s':float(t)} for s,q,t in path]);persist()
        metrics=run_path(planner,data,body,obstacle,start,path,True,report['live_stages']);report.update(pick_status='SIM_PICK_SUCCESS',lift_metrics=metrics);emit('[LIFT RESULT]',metrics);persist()
        pose=path[-1][1].copy();grip_stage=next(s for s,_,_ in path if s in GRIP_CHECKS or s in GRIP_CHECKS.values());cup_wall='cup wall' in grip_stage
        if not planner.retained(data,body):planner.retain(data,body)
        opening=[q[5] for stage,q,_ in release if stage=='Opening gripper'][-1]
        release_angle=opening if cup_wall or opening>pose[5] else 0.
        report.update(status='PLANNING_PLACEMENT',drop_stages=[],grip_stage=grip_stage);persist()
        eq=model.eq_data.copy()
        try:drop=plan_box_drop(planner,data,'paper_cup',destination_box,pose,release_angle,cup_wall=cup_wall)
        finally:model.eq_data[:]=eq
        report.update(status='PLACEMENT_IN_PROGRESS',drop_path=[{'stage':s,'joint_deg':np.rad2deg(q).round(3).tolist(),'duration_s':float(t)} for s,q,t in drop]);persist()
        metrics=run_drop(planner,data,body,obstacle,pose,drop,True,report['drop_stages'],other_initial)
        report.update(status='SIM_PICK_PLACE_SUCCESS',placement_metrics=metrics);emit('[PLACEMENT RESULT]',{'status':report['status'],**metrics});persist()
        cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.13,-.08 if destination_box=='red' else .08,.08];cam.distance=.66;cam.azimuth=180;cam.elevation=-30
        viewer.renderer.update_scene(data,camera=cam);save('placement_overview.png',viewer.renderer.render().copy())
        viewer.draw('SIM CUP PICK PLACE SUCCESS',drop[-1][1]);time.sleep(1)

    sim.run_simulation=run;sys.argv=[sys.argv[0]]
    try:sim.main()
    except Exception as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}')
    finally:
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');emit('[RESULT]',{k:v for k,v in report.items() if k not in ('objects','raw_boxes')});print('[SAVED]',out,flush=True)
    return 0 if report['status'] in ('CUP_SELECTED_FOR_PREVIEW','SIM_PICK_PLACE_SUCCESS') else 1

