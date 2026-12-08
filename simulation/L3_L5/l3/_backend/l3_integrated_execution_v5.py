"""Integrated execution V5: elevated, retracted carry routes and single-target dispatch for bottle, cube, cup and ball.
Fresh observation, quality and language, full preflight, simulator-only. No hardware.
Bottle path unchanged (V3); other classes use original L2 class-specific planning and strict shared checks.
"""
from l3_integrated_execution_v3 import (argparse,json,sys,tempfile,datetime,Path,cv2,np,v1,BASE,VIEWS,inspect_view,fuse,add_quality_camera,quality_all,quality_self_test,rim_self_test,obs2,command,tilt_deg,verify_placement,bind_all,max_shift,execute_bottle,execution_self_test,outer_search_self_test,single_target as bottle_target)
from l3_cube_pick_place_v2 import cube_lift_gate
from l3_cup_pick_place_v1 import cup_lift_gate
from l3_ball_pick_place_v3 import ball_lift_gate,sphere_template,sphere_tray_geometry,needs_settling,verify_ball_placement,ball_geometry_tests
import math,time
from queue import Empty
DEFAULT_COMMAND='얼룩 있는 원목 큐브를 오른쪽 박스로 옮겨줘'
CLASS_FILTERS={'wood_cube':('mark',{'artificial_mark','localized_stain'}),'paper_cup':('shape_deformation',{'shape_deformation'}),'pingpong':('dent',{'dent'})}
LIFT_GATES={'wood_cube':cube_lift_gate,'paper_cup':cup_lift_gate,'pingpong':ball_lift_gate}

def single_target(decision):
    s=decision.get('selected',[]);intent=decision.get('intent') or {}
    if len(s)!=1 or decision.get('status')!='SELECTED_FOR_PREVIEW' or intent.get('quantity')!=1:
        raise ValueError('Exactly one explicit target required')
    r=s[0];kind=r.get('class')
    if kind=='vita500':return bottle_target(decision)
    if kind not in CLASS_FILTERS or intent.get('class_filter')!=kind:raise ValueError('Unsupported class')
    filt,allowed=CLASS_FILTERS[kind]
    if intent.get('quality_filter')!='DEFECT' or r.get('observed_quality')!='DEFECT' or intent.get('defect_filter')!=filt or not (allowed & set(r.get('observed_defects',[]))):raise ValueError('Explicit observed defect required')
    if r.get('destination_box') not in ('red','blue') or r.get('destination_box')!=command.DEST.get(intent.get('box')):raise ValueError('Destination mismatch')
    return r

def new_tests():
    for kind,(filt,allowed) in CLASS_FILTERS.items():
        r=dict(object_id='obj_01',**{'class':kind},observed_quality='DEFECT',observed_defects=sorted(allowed),destination_box='red')
        d=dict(status='SELECTED_FOR_PREVIEW',selected=[r],intent=dict(class_filter=kind,quality_filter='DEFECT',defect_filter=filt,quantity=1,box='right'))
        assert single_target(d)==r
        for bad in (dict(d,selected=[]),dict(d,selected=[r,r]),dict(d,intent=dict(d['intent'],quantity=0)),dict(d,intent=dict(d['intent'],box='left')),dict(d,selected=[dict(r,observed_defects=[])]),dict(d,status='CLARIFY'),dict(d,intent=dict(d['intent'],defect_filter='none'))):
            try:single_target(bad)
            except ValueError:pass
            else:raise AssertionError('Unsafe selection')
        LIFT_GATES[kind](35,.3,True,True)
        try:LIFT_GATES[kind](35,5.1,True,True)
        except ValueError:pass
        else:raise AssertionError('Unsafe lift')
    print('30 new class dispatch and lift guard checks passed; synthetic only')

# Each route is (radial factor, pad rise in metres). Deliberately vary both
# before exhausting the physics budget on different release poses.
CARRY_ROUTES=((.82,.065),(.68,.085),(1.,.055),(.72,.055),(.9,.09))

def carry_route(planner,start,path,variant):
    """Replace the original transfer prefix, never its release/settling suffix.
    Rise/retract with the same jaw angle, then rotate J1 at the elevated pose.
    Actual carried-object collisions and grip are checked by run_drop.
    """
    idx=next((i for i,(name,_,_) in enumerate(path) if name.startswith('Moving to ')),None)
    if idx is None:raise ValueError('Missing transfer stage')
    suffix=list(path[idx:]);over=suffix[0][1]
    if variant is None:return list(path)
    factor,rise=variant
    center,rot=planner.pad_fk(start);center=center.copy();rot=rot.copy()
    lateral=np.r_[rot[:2,1],0.];norm=np.linalg.norm(lateral)
    if norm<.1:raise ValueError('Carry lateral axis unavailable')
    lateral/=norm
    pitch=np.arctan2(rot[:,2]@np.array([lateral[1],-lateral[0],0.]),-rot[2,2])
    target=np.r_[center[:2]*factor,center[2]+rise]
    # Try preserving full orientation; fall back to normal transit IK.
    try:raised=planner.solve(target,lateral,pitch,start[5],start,transit=True,reach=True,orientation=rot)
    except ValueError:raised=planner.solve(target,lateral,pitch,start[5],start,transit=True)
    raised=np.asarray(raised).copy();raised[5]=start[5]
    turned=raised.copy();turned[0]=over[0]
    def leg(stage,a,b,minimum):
        return (stage,b.copy(),max(minimum,float(np.max(np.abs(np.rad2deg(b-a))))/45.))
    return [leg('Raising and retracting carried object',start,raised,.8),leg('Turning above obstacles',raised,turned,.8),*suffix]

def carry_tests():
    class Fake:
        def pad_fk(self,start):return np.array([.17,0,.08]),np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,-1.]])
        def solve(self,xyz,lateral,pitch,angle,seed,**kwargs):
            self.target=xyz.copy();return np.array([.1,.3,.8,.5,.1,angle])
    f=Fake();start=np.array([0.,.4,.5,.6,0.,1.]);over=start.copy();over[0]=-1.2;opened=over.copy();opened[5]=0.
    path=[('Lifting before transfer',start.copy(),.6),('Moving to Right box',over,1.2),('Releasing into box',opened,.4),('Settling in box',opened,.8)]
    for factor,rise in CARRY_ROUTES:
        got=carry_route(f,start,path,(factor,rise))
        assert np.allclose(f.target,[.17*factor,0,.08+rise])
        assert [x[0] for x in got]==['Raising and retracting carried object','Turning above obstacles','Moving to Right box','Releasing into box','Settling in box']
        assert got[0][1][5]==got[1][1][5]==start[5] and got[1][1][0]==over[0]
        assert got[-2][1] is opened and len(path)==4
    assert carry_route(f,start,path,None)==path
    try:carry_route(f,start,path[2:],CARRY_ROUTES[0])
    except ValueError:pass
    else:raise AssertionError('Missing transfer accepted')
    print('22 carry-route construction checks passed; synthetic only')

def execute_other(model,data,arm,safety,viewer,commands,scene,paper,report,selected,views,out,save,emit,args):
    import mujoco
    from vision import DepthObservation
    from camera_pose import fit_pose
    from object_pick import ObjectPlanner,GRIP_CHECKS,UPRIGHT_LIFT_CHECK,motion_pose,FRAME_INTERVAL,both_pads_touch,plan_box_drop,_on_box_floor
    def persist():(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    def check_stop():
        if not viewer.is_running():raise RuntimeError('Viewer closed')
        while True:
            try:c=commands.get_nowait()
            except Empty:break
            if c is None or (isinstance(c,str) and c in ('quit','reset')):raise RuntimeError('User stopped simulation')
    destination_box=selected['destination_box'];target=selected['object_id']
    report.update(status='PLANNING',execute_requested=args.execute,candidate_trials=[],drop_trials=[],live_stages=[],drop_stages=[],simulation_motion_started=False)
    bodyxy={n:dict(xy=(data.body(n).xpos[:2]*1000).tolist(),**{'class':'vita500' if n.startswith('vita500') else n}) for n in v1.LAYOUT}
    binding=bind_all(report['objects'],bodyxy);report['binding']=binding;emit('[BINDING]',binding)
    body_name=binding[target]['body']
    kind=selected['class']
    if kind not in CLASS_FILTERS or body_name!=kind:raise ValueError('Selected class/body mismatch')
    body=model.body(body_name).id
    obstacle={model.body(n).id for n in v1.LAYOUT if n!=body_name}
    if len(obstacle)!=5:raise ValueError('Five protected bodies required')
    report['selected_body']=body_name
    other_initial={i:data.xpos[i].copy() for i in obstacle}
    # Fresh top-component cloud from the current run.
    cam='l3_obs_top';c=data.camera(cam);depth=np.load(out/'top_depth.npy',allow_pickle=False);bg=np.load(out/'top_background_depth.npy',allow_pickle=False)
    xyz=obs2.world_points(depth,c.xpos.copy(),c.xmat.copy(),float(model.camera(cam).fovy[0]));mask,above=obs2.foreground(depth,bg,xyz,paper.pos.copy(),paper.size.copy());_,labels=obs2.proposals(xyz,mask,above)
    row=next(r for r in report['objects'] if r['object_id']==target);anchor=next(r for r in views['top'] if r['view_id'] in row['views']);pts=xyz[labels==anchor['component']]
    if len(pts)<100 or not np.isfinite(pts).all():raise ValueError('Insufficient target depth')
    clouds=[pts[::max(1,len(pts)//500)]]
    for view_name in ('side_l','side_r'):
        matches=[r for r in views[view_name] if r['view_id'] in row['views'] and r.get('class_verified') and r.get('class')==kind]
        if len(matches)!=1:continue
        cam='l3_obs_'+view_name;c=data.camera(cam);d=np.load(out/(view_name+'_depth.npy'),allow_pickle=False);b=np.load(out/(view_name+'_background_depth.npy'),allow_pickle=False)
        xyz=obs2.world_points(d,c.xpos.copy(),c.xmat.copy(),float(model.camera(cam).fovy[0]));mask,above=obs2.foreground(d,b,xyz,paper.pos.copy(),paper.size.copy());_,labels=obs2.proposals(xyz,mask,above)
        q=xyz[labels==matches[0]['component']]
        if len(q)>=100 and np.isfinite(q).all():clouds.append(q[::max(1,len(q)//500)])
    pts=np.concatenate(clouds);report['fit_view_count']=len(clouds)
    # Simulator collision-shape template for the bound body, not its actual world pose.
    template_state=mujoco.MjData(model);j=template_state.joint(body_name+'_free');j.qpos[:]=[3,0,.2,1,0,0,0];mujoco.mj_forward(model,template_state)
    template=sphere_template() if kind=='pingpong' else scene.collision_points(model,template_state,body_name,surface_step=.004)-j.qpos[:3]
    top=float(paper.pos[2]+paper.size[2]);origin,quat,error=fit_pose(kind,DepthObservation(np.asarray(row['surface_xyz_mm'])/1000,pts),template,top)
    if not np.isfinite(np.r_[origin,quat,error]).all() or error>.012 or np.linalg.norm(origin[:2]-np.asarray(row['observed_center_xy_mm'])/1000)>.012:raise ValueError('Target pose fit gate failed')
    if np.linalg.norm(origin[:2]-data.xpos[body,:2])>.010:raise ValueError('Simulator pose association mismatch')
    report['target_fit']=dict(position_mm=(origin*1000).round(3).tolist(),fit_error_mm=round(float(error*1000),3));emit('[FIT]',report['target_fit'])
    def clone(source):
        state=mujoco.MjData(model);spec=mujoco.mjtState.mjSTATE_INTEGRATION;buf=np.empty(mujoco.mj_stateSize(model,spec));mujoco.mj_getState(model,source,buf,spec);mujoco.mj_setState(model,state,buf,spec);mujoco.mj_forward(model,state);return state
    geometry=clone(data);geometry.joint(body_name+'_free').qpos[:]=np.r_[origin,quat];mujoco.mj_forward(model,geometry)
    if kind!='pingpong' and geometry.xmat[body].reshape(3,3)[2,2]<.8:raise ValueError('Upright target required')
    # Other five poses remain simulator collision-state truth; not a real perception-only planner.
    report['obstacle_scope']='all five actual simulated collision bodies; target fitted from fresh depth; simulator-only'
    def run_path(planner,state,body,obstacle,start,path,live,trace):
        origin=state.xpos[body].copy();other_origin=other_initial
        pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
        grip=None;contact_confirmed=False;obstacles=obstacle|planner.box_ids
        def upright():return float(state.xmat[body].reshape(3,3)[2,2])
        def guard(carrying):
            if max_shift(state,other_origin)>5:raise ValueError('Protected object moved more than 5 mm')
            if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Invalid physics state')
            for c in state.contact:
                if c.efc_address<0:continue
                u,v=(int(model.geom_bodyid[g]) for g in (c.geom1,c.geom2))
                if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles) or ((u==body and v in obstacle) or (v==body and u in obstacle)) or (carrying and ((u==body and v in planner.box_ids) or (v==body and u in planner.box_ids))):
                    other=v if v in obstacles else u
                    planner.rejection=('충돌 예측',model.body(other).name)
                    if stage in ('Approaching object','Avoiding obstacle'):planner.blocked_approach=leg
                    raise ValueError(f'Obstacle contact: {model.body(u).name} / {model.body(v).name} at {stage}')
        for leg,(stage,q,duration) in enumerate(path):
            check_stop()
            if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError("Unsafe motion path: "+stage)
            row={'stage':stage,'start_axis_z':upright(),'min_axis_z':upright(),'leg_index':leg,'target_joint_deg':np.rad2deg(q).round(3).tolist()};trace.append(row)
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
        lift=float((state.xpos[body,2]-origin[2])*1000);shift=max_shift(state,other_origin);held=bool(planner.holding(state,body));axis=upright()
        metrics={'lift_mm':round(lift,3),'max_other_object_shift_mm':round(shift,3),'both_pads_confirmed':contact_confirmed,'held':held,'upright_axis_z':axis,'tilt_deg':round(tilt_deg(axis),3),'assisted_weld_active':bool(planner.retained(state,body))}
        metrics['protected_shift_mm']={model.body(i).name:round(float(np.linalg.norm(state.xpos[i]-p)*1000),3) for i,p in other_origin.items()}
        if live:report.update(metrics);persist()
        LIFT_GATES[kind](lift,shift,contact_confirmed,held)
        return metrics

    def run_drop(planner,state,body,obstacle,start,path,live,trace):
        # Planning and execution use the identical loop, including extra settling.
        pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
        name=model.body(body).name;box=destination_box;base_geom=model.geom(f'{box}_box_base').id
        obstacles=obstacle|planner.box_ids
        if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('No verified held object')
        released=False
        def upright():return float(state.xmat[body].reshape(3,3)[2,2])
        def shift_mm():return max_shift(state,other_initial)
        def contacts():
            return [(int(c.geom1),int(c.geom2)) for c in state.contact if c.efc_address>=0]
        def guard():
            if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Invalid placement physics')
            if shift_mm()>5:
                shifts={model.body(i).name:round(float(np.linalg.norm(state.xpos[i]-p)*1000),3) for i,p in other_initial.items()}
                raise ValueError('Protected object moved more than 5 mm: '+str(shifts))
            if not released:
                if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('Grip lost during transfer')
            for g,h in contacts():
                u,v=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles):raise ValueError(f'Arm collided with obstacle: {model.body(u).name} / {model.body(v).name}')
                if (u==body and v in obstacle) or (v==body and u in obstacle):raise ValueError(f'Target collided with protected object: {model.body(u).name} / {model.body(v).name}')
                if not released and ((u==body and v in planner.box_ids) or (v==body and u in planner.box_ids)):raise ValueError('Carried object collided with box before release')
        guard()
        if sum(stage=='Releasing into box' for stage,_,_ in path)!=1:raise ValueError('Exactly one release stage required')
        full=[*path,('Extra settling verification',path[-1][1].copy(),1.2)];added_settle=0.
        for stage,q,duration in full:
            check_stop()
            if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError('Unsafe placement path stage '+stage)
            row={'stage':stage,'start_axis_z':upright(),'min_axis_z':upright(),'target_joint_deg':np.rad2deg(q).round(3).tolist()};trace.append(row)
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
            if kind=='pingpong' and stage in ('Extra settling verification','Adaptive ball settling'):
                velocity=state.joint(name+'_free').qvel
                if needs_settling(float(np.linalg.norm(velocity[:3])),float(np.linalg.norm(velocity[3:]))) and added_settle<3.:
                    added_settle+=.5;full.append(('Adaptive ball settling',q.copy(),.5))
            if live:emit('[DROP STAGE]',row);persist()
        points=scene.collision_points(model,state,name);floor=float(state.body(f'{box}_box').xpos[2]+2*scene.BASE_HALF_THICKNESS)
        # L2 box test checks XY containment; a tall bottle can protrude above the rim.
        inside=bool(scene.inside_box(model,state,name,box,margin=.007))
        on_floor=bool(_on_box_floor(model,state,name,box) and abs(float(points[:,2].min())-floor)<=.007)
        ball_geometry={}
        if kind=='pingpong':
            gid=model.geom(name).id
            if int(model.geom_bodyid[gid])!=body or model.geom_type[gid]!=mujoco.mjtGeom.mjGEOM_SPHERE or not model.geom_contype[gid]:raise ValueError('Expected original collidable sphere')
            tray=state.body(f'{box}_box');local=tray.xmat.reshape(3,3).T @ (state.geom_xpos[gid]-tray.xpos)
            ball_geometry=sphere_tray_geometry(local,float(model.geom_size[gid,0]),scene.box_inner_half_size(model,box),2*scene.BASE_HALF_THICKNESS,scene.HEIGHT)
            inside=ball_geometry['inside_destination_box_xy'];on_floor=ball_geometry['on_box_floor']
        base_contact=any((g==base_geom and int(model.geom_bodyid[h])==body) or (h==base_geom and int(model.geom_bodyid[g])==body) for g,h in contacts())
        arm_contact=any((int(model.geom_bodyid[g])==body and int(model.geom_bodyid[h]) in planner.arm_bodies) or (int(model.geom_bodyid[h])==body and int(model.geom_bodyid[g]) in planner.arm_bodies) for g,h in contacts())
        detached=bool(released and not planner.retained(state,body) and not planner.holding(state,body))
        velocity=state.joint(name+'_free').qvel
        speed=float(np.linalg.norm(velocity[:3]));angular=float(np.linalg.norm(velocity[3:]))
        metrics={'destination_box':box,'inside_destination_box_xy':inside,'on_box_floor':on_floor,'box_base_contact':base_contact,'detached':detached,'clear_of_arm':not arm_contact,'max_other_object_shift_mm':round(shift_mm(),3),'settled_speed_m_s':speed,'settled_angular_rad_s':angular,'final_tilt_deg':round(tilt_deg(upright()),3),'body_xyz_mm':(state.xpos[body]*1000).round(3).tolist()}
        metrics['protected_shift_mm']={model.body(i).name:round(float(np.linalg.norm(state.xpos[i]-p)*1000),3) for i,p in other_initial.items()}
        if kind=='pingpong':metrics.update(ball_geometry,adaptive_settle_s=round(added_settle,3))
        if live:report['placement_metrics']=metrics;persist()
        if kind=='pingpong':verify_ball_placement(metrics,shift_mm())
        else:verify_placement(inside,on_floor,base_contact,detached,not arm_contact,shift_mm(),speed,angular)
        return metrics

    class CommonPlanner(ObjectPlanner):
        def __init__(self,*a):
            super().__init__(*a);self.pick_count=0;self.drop_count=0;self.carry_requests=0
        def predict(self,source,body_id,start,path,destination=None,protected=()):
            if destination is None:
                return self.strict_predict(source,body_id,start,path,destination,protected)
            # Each release candidate tries diverse elevated routes first. Rotate
            # the order on subsequent candidates to avoid spending the budget
            # on identical prefixes. Direct path is still a fallback.
            self.carry_requests+=1
            offset=(self.carry_requests-1)%len(CARRY_ROUTES)
            variants=(*CARRY_ROUTES[offset:],*CARRY_ROUTES[:offset],None)
            for variant in variants:
                check_stop()
                if self.drop_count>=args.max_drop_candidates:raise RuntimeError('Bounded candidate search exhausted: drop_trials')
                try:
                    proposed=carry_route(self,start,path,variant)
                    poses=[start,*(q for _,q,_ in proposed)]
                    if any(not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) for q in poses):raise ValueError('Joint limit')
                    if any(safety.check_path(a,b) for a,b in zip(poses,poses[1:])):raise ValueError('Floor/path safety')
                except ValueError as exc:
                    emit('[CARRY FILTER]',dict(route=variant,error=str(exc)));continue
                emit('[CARRY CANDIDATE]',dict(route=variant,release_candidate=self.carry_requests,trial=self.drop_count+1))
                if self.strict_predict(source,body_id,start,proposed,destination,protected):
                    # L2 returns this very list, so the preflighted route, not
                    # the original unmodified route, is executed and recorded.
                    path[:]=proposed
                    report['carry_route']=dict(radial_factor=variant[0],rise_mm=variant[1]*1000) if variant else dict(route='original')
                    return True
            return False

        def strict_predict(self,source,body_id,start,path,destination=None,protected=()):
            if body_id!=body or protected:raise ValueError('Unsupported target or occupied destination')
            is_drop=destination is not None
            if is_drop and destination!=destination_box:raise ValueError('Wrong destination')
            if is_drop:
                self.drop_count+=1;number=self.drop_count;budget=args.max_drop_candidates;key='drop_trials'
            else:
                self.pick_count+=1;number=self.pick_count;budget=args.max_candidates;key='candidate_trials'
                self.blocked_approach=None
            if number>budget:raise RuntimeError('Bounded candidate search exhausted: '+key)
            self.rejection=('strict trial','');eq=model.eq_data.copy();entry=dict(candidate=number,trials=[]);passed=False
            try:
                sources=[('held',source)] if is_drop else ([('fitted',source),('live',data)] if source is not data else [('live',data)])
                for label,state in sources:
                    check_stop();model.eq_data[:]=eq
                    mujoco.mj_getState(model,state,self.state,self.state_spec);mujoco.mj_setState(model,self.trial,self.state,self.state_spec);mujoco.mj_forward(model,self.trial)
                    trace=[];trial=dict(scene=label,stages=trace);entry['trials'].append(trial)
                    try:
                        trial['metrics']=(run_drop if is_drop else run_path)(self,self.trial,body,obstacle,start,path,False,trace)
                    except ValueError as exc:
                        trial['error']=str(exc)
                        if self.rejection[0]!='충돌 예측':self.rejection=('strict trial',str(exc))
                        return False
                entry['metrics']=entry['trials'][-1]['metrics'];entry['passed']=True;passed=True;return True
            finally:
                if not passed or is_drop:model.eq_data[:]=eq
                report[key].append(entry);persist()
                last=entry['trials'][-1] if entry['trials'] else {}
                emit(('[DROP TRIAL PASS]' if is_drop else '[STRICT TRIAL PASS]') if passed else ('[DROP TRIAL REJECT]' if is_drop else '[STRICT TRIAL REJECT]'),dict(candidate=number,scene=last.get('scene'),error=last.get('error'),last_stage=last.get('stages',[None])[-1] if last.get('stages') else None,metrics=entry.get('metrics')))
    planner=CommonPlanner(model,arm,safety);start=data.qpos[arm.addresses].copy()
    if any(data.eq_active[list(planner.constraints.values())]):raise ValueError('Unexpected existing grip')
    eq=model.eq_data.copy();serialize=lambda path:[dict(stage=s,joint_deg=np.rad2deg(q).round(3).tolist(),duration_s=float(t)) for s,q,t in path]
    try:
        print('[PLAN] Six-object '+kind+' grasp search',flush=True)
        path,_,release=planner.plan(geometry,body_name,start,destination=destination_box)
        model.eq_data[:]=eq
        held=clone(data);metrics=run_path(planner,held,body,obstacle,start,path,False,[])
        if not planner.retained(held,body):planner.retain(held,body)
        pose=path[-1][1].copy();angles=[q[5] for s,q,_ in release if s=='Opening gripper']
        if not angles:raise ValueError('Missing opening angle')
        angle=angles[-1] if angles[-1]>pose[5] else 0.
        print('[DROP PLAN] Preflight on predicted held state',flush=True)
        grip_stage=next(s for s,_,_ in path if s in GRIP_CHECKS or s in GRIP_CHECKS.values())
        drop=plan_box_drop(planner,held,body_name,destination_box,pose,angle,cup_wall='cup wall' in grip_stage)
        report.update(status='FULL_PATH_PREVIEW_READY',path=serialize(path),drop_path=serialize(drop),preview_lift=metrics,preview_placement=report['drop_trials'][-1].get('metrics'));persist();emit('[PREVIEW PASS]',dict(pick_stages=len(path),drop_stages=len(drop),execute=args.execute))
    finally:model.eq_data[:]=eq
    if not args.execute:return
    check_stop();report.update(status='PICK_IN_PROGRESS',simulation_motion_started=True);persist()
    metrics=run_path(planner,data,body,obstacle,start,path,True,report['live_stages']);report['lift_metrics']=metrics;emit('[LIFT RESULT]',metrics)
    if not planner.retained(data,body):planner.retain(data,body)
    report['transfer_assisted_weld_active']=bool(planner.retained(data,body));report['status']='PLACEMENT_IN_PROGRESS';persist()
    # Revalidate exact selected drop path against actual held state, then execute.
    eq_hold=model.eq_data.copy()
    try:
        predicted=clone(data);run_drop(planner,predicted,body,obstacle,pose,drop,False,[])
    finally:model.eq_data[:]=eq_hold
    metrics=run_drop(planner,data,body,obstacle,pose,drop,True,report['drop_stages']);report.update(status='SIM_PICK_PLACE_SUCCESS',placement_metrics=metrics);persist();emit('[PLACEMENT RESULT]',dict(status=report['status'],**metrics))
    cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.13,-.08 if destination_box=='red' else .08,.08];cam.distance=.66;cam.azimuth=180;cam.elevation=-30;viewer.renderer.update_scene(data,camera=cam);save('placement_overview.png',viewer.renderer.render().copy())
    deadline=time.monotonic()+2
    while time.monotonic()<deadline and viewer.is_running():viewer.draw('SIM PICK PLACE SUCCESS',drop[-1][1]);time.sleep(.05)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--cube-reference',type=Path,default=BASE/'remaining_quality_runs/20261126_124155_021912_normal_cube/closeup.png');p.add_argument('--ball-reference',type=Path,default=BASE/'ball_depth_runs/20261126_125534_594887/reference');p.add_argument('--execute',action='store_true');p.add_argument('--mode',choices=['rule','ollama'],default='ollama');p.add_argument('--command',default=DEFAULT_COMMAND);p.add_argument('--max-candidates',type=int,default=48);p.add_argument('--max-drop-candidates',type=int,default=48);args=p.parse_args()
    if not 1<=args.max_candidates<=100 or not 1<=args.max_drop_candidates<=100:p.error('Candidate budget must be 1..100')
    if args.self_test:quality_self_test();rim_self_test();command.self_test();execution_self_test();outer_search_self_test();new_tests();ball_geometry_tests();carry_tests();return 0
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim,scene_objects as scene,mujoco
    from vision import YoloSensor
    out=BASE/'l3_integrated_execution_v5_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(scope='six-object simulator fixture; fresh quality and language; single observed object (bottle, cube, cup, ball); simulator collision-state adapter; no hardware',status='BLOCKED',motion_authorized=False,hardware_motion_authorized=False)
    def emit(tag,v):print(tag,json.dumps(v,ensure_ascii=False),flush=True)
    def save(name,rgb):
        ok,encoded=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('PNG encoding failed')
        (out/name).write_bytes(encoded.tobytes())
    original=sim.add_scene_objects
    with tempfile.TemporaryDirectory() as tmp:
        texture=Path(tmp)/'cube.png';texture.write_bytes(v1.texture_bytes())
        def build(assets,world,top,selection):
            v1.build_scene(scene,original,assets,world,top,texture);add_quality_camera(world)
            # L2 cup wall planner locates rim geoms by the canonical body prefix.
            for g in world.find("body[@name='paper_cup']").findall('geom'):
                name=g.get('name','')
                if name.startswith('mixed_cup'):g.set('name','paper_cup'+name[len('mixed_cup'):])
        sim.add_scene_objects=build;sim.FIXED_POSES=dict(v1.LAYOUT)
        def run(model,data,arm,safety,viewer,commands):
            sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
            sensor.decode=lambda raw,scale,left,top,w,h,detail=False:v1.raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
            # Empty calibration snapshot: remove all loose objects from a COPY, as L2's sheet calibration does.
            # No actual object pose/ID read for classification or matching.
            empty=mujoco.MjData(model);empty.qpos[:]=data.qpos
            for name in v1.LAYOUT:empty.joint(name+'_free').qpos[2]=sim.FLOOR_Z-1
            mujoco.mj_forward(model,empty)
            renderer=viewer.renderer;paper=model.geom('paper');views={};report['view_observations']=views;report['view_yolo']={}
            def depth_render(state,cam):
                renderer.update_scene(state,camera=cam);renderer.enable_depth_rendering()
                try:return renderer.render().copy()
                finally:renderer.disable_depth_rendering()
            for name in VIEWS:
                cam='l3_obs_'+name;renderer.update_scene(data,camera=cam);rgb=renderer.render().copy()
                depth=depth_render(data,cam);bg=depth_render(empty,cam);c=data.camera(cam)
                rows,boxes=inspect_view(rgb,depth,bg,c.xpos.copy(),c.xmat.copy(),float(model.camera(cam).fovy[0]),paper.pos.copy(),paper.size.copy(),sensor,name,out,save)
                views[name]=rows;report['view_yolo'][name]=boxes
                emit('[VIEW]',dict(view=name,components=len(rows),verified=sum(r['class_verified'] for r in rows),objects=[{k:r[k] for k in ('view_id','class','rejection','observed_center_xy_mm','height_mm')} for r in rows]))
            fused,result=fuse(views);report['objects']=fused;report.update(result)
            for r in fused:emit('[FUSED OBJECT]',r)
            emit('[OBSERVATION RESULT]',result)
            if result['status']=='MIXED_OBSERVATION_READY':
                result=quality_all(fused,model,data,viewer,sensor,paper,out,save,depth_render,args);report.update(result)
            if result['status']=='MIXED_QUALITY_READY':
                rows=command.validate(report);decision=command.plan(args.command,rows,args.mode)
                report['command_result']=decision;emit('[COMMAND RESULT]',decision)
                if decision['status']!='SELECTED_FOR_PREVIEW':report['status']=decision['status'];return
                selected=single_target(decision)
                runner=execute_bottle if selected['class']=='vita500' else execute_other
                runner(model,data,arm,safety,viewer,commands,scene,paper,report,selected,views,out,save,emit,args)
            emit('[RESULT]',{k:v for k,v in report.items() if k not in ('objects','view_observations','view_yolo','candidate_trials','drop_trials','live_stages','drop_stages')})
        sim.run_simulation=run;sys.argv=[sys.argv[0]]
        try:sim.main()
        except (Exception,KeyboardInterrupt) as exc:report.update(status='BLOCKED',error=f'{type(exc).__name__}: {exc}');emit('[BLOCKED]',report['error'])
        finally:
            (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('[SAVED]',out,flush=True)
    return 0 if report['status'] in ('SIM_PICK_PLACE_SUCCESS','FULL_PATH_PREVIEW_READY') else 1

