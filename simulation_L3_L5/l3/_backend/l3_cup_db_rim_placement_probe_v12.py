"""V12: replay validated V11 routes, open jaw under assisted retention, then release.
Fixed fixture, clone only. Not a physical grasp validation. No hardware or LLM.
"""
import argparse,json,math,sys
from collections import Counter
from datetime import datetime
from pathlib import Path
BASE=Path(__file__).resolve().parent


def load_lift(r,target):
    if not (r.get('status')=='CUP_RIM_ASSISTED_LIFT_READY' and r.get('target')==target
            and r.get('assisted_weld_used') is True and r.get('unassisted_lift_validated') is False
            and r.get('clone_motion_tested') is True and r.get('error') is None
            and r.get('motion_authorized') is False and r.get('hardware_motion_authorized') is False):
        raise ValueError('Expected successful assisted lift report for same target')
    e=r.get('accepted_trial',{});pre=e.get('pre_weld_contact',{});final=e.get('final',{})
    if not (e.get('passed') is True and pre.get('both_pads') is True and pre.get('wall_pinch') is True
            and pre.get('weld_active') is False and final.get('target_weld') is True
            and final.get('other_weld') is False and final.get('support_contacts')==0
            and final.get('lift_mm',0)>=35):raise ValueError('Missing contact/lift evidence')
    rows=e.get('trace',[]);phases=[x.get('phase') for x in rows]
    n=phases.count('approach');m=phases.count('lift')
    if not (n>=1 and m>=1 and phases==['approach']*n+['closing','check_grip']+['lift']*m):raise ValueError('Unexpected stage sequence')
    for x in rows:
        q=x.get('actual_joint_deg');d=x.get('duration_s');last=x.get('last',{})
        if not (isinstance(q,list) and len(q)==6 and all(type(v) in (float,int) and math.isfinite(v) for v in q)
                and type(d) in (float,int) and math.isfinite(d) and 0<d<=10
                and last.get('nonpad')==[] and last.get('obstacle_contacts')==[]
                and 0<=last.get('max_pad_penetration_mm',float('inf'))<=2):raise ValueError('Invalid replay stage')
    return rows


def final_gate(m):
    return (m['inside_xy'] and m['base_contacts']>0 and m['support_contacts']==0
            and abs(m['bottom_gap_mm'])<=3 and m['tilt_deg']<=15
            and m['speed_mm_s']<=5 and m['angular_speed_rad_s']<=.15
            and not m['weld_active'] and not any(m['pad_hits'].values())
            and not m['nonpad'] and not m['obstacle_contacts'] and m['other_shift_mm']<=5)


# V6 assisted carry contract: actual relative motion, not contact presence alone.
MAX_REL_MM = 3.0
MAX_REL_DEG = 6.0

def retention_error(p0, r0, p, r):
    import numpy as np
    delta = r0.T @ r
    return float(np.linalg.norm(p-p0)*1000), math.degrees(math.acos(float(np.clip((np.trace(delta)-1)/2,-1,1))))

def assisted_retention_ok(m):
    return (m.get('target_weld') is True and m.get('other_weld') is False
            and 0 <= m.get('relative_shift_mm',float('inf')) <= MAX_REL_MM
            and 0 <= m.get('relative_rotation_deg',float('inf')) <= MAX_REL_DEG)

def carry_weld_profile(dt, torque, timeconst):
    # Positive solref time constant must exceed two physics steps.
    if not (0 < dt <= .02 and .04 <= torque <= .24 and .008 <= timeconst <= .018):
        raise ValueError('Invalid assisted weld calibration')
    return [max(timeconst, 4*dt), 1.0], torque

def v7_self_test():
    assert carry_weld_profile(.002,.12,.012)==([.012,1.0],.12)
    assert carry_weld_profile(.003,.24,.008)==([.012,1.0],.24)
    for dt,t,c in [(0,.12,.012),(.002,0,.012),(.002,.3,.012),(.002,.12,.001)]:
        try:carry_weld_profile(dt,t,c)
        except ValueError:pass
        else:raise AssertionError('Invalid calibration accepted')
    print('[SELF TEST] 6 V7 calibration parameter checks passed; synthetic only')

def load_routes(r,target):
    if not (r.get('target')==target and r.get('status') in ('CUP_RIM_ASSISTED_PLACEMENT_REVIEW','CUP_RIM_ASSISTED_PLACEMENT_READY')
            and r.get('destination_box')==('red' if target=='defect' else 'blue')
            and r.get('assisted_weld_used') is True and r.get('unassisted_lift_validated') is False
            and r.get('hardware_motion_authorized') is False and r.get('motion_authorized') is False):
        raise ValueError('Expected same-target V5 assisted placement report')
    out=[]
    allowed={'Carrying cup','Moving to destination box','Lowering into destination box'}
    for row in r.get('drop_candidates',[]):
        path=row.get('path',[]);labels=[x.get('label') for x in path]
        if not (len(path)>=3 and labels[-2:]==['Releasing into box','Settling in box']
                and 'Moving to destination box' in labels[:-2] and all(l in allowed for l in labels[:-2])):continue
        for x in path:
            q=x.get('joint_deg');d=x.get('duration_s')
            if not (isinstance(q,list) and len(q)==6 and all(type(v) in (float,int) and math.isfinite(v) for v in q)
                    and type(d) in (float,int) and math.isfinite(d) and 0<d<=10):raise ValueError('Malformed saved path')
        out.append(row)
    if not out:raise ValueError('No saved V5 routes')
    # First try paths that did not collide in V5, then previously colliding paths.
    return sorted(out,key=lambda row:('collision' in str(row.get('error','')).lower(), row.get('index',0)))

def v6_self_test():
    import numpy as np
    m=dict(target_weld=True,other_weld=False,relative_shift_mm=1.,relative_rotation_deg=2.,both_pads=False)
    assert assisted_retention_ok(m)
    for k,v in [('target_weld',False),('other_weld',True),('relative_shift_mm',3.01),('relative_rotation_deg',6.01),('relative_shift_mm',float('nan'))]:
        assert not assisted_retention_ok(dict(m,**{k:v}))
    e=retention_error(np.zeros(3),np.eye(3),np.array([.001,0,0]),np.eye(3));assert np.allclose(e,[1,0])
    a=math.radians(5);R=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
    assert np.allclose(retention_error(np.zeros(3),np.eye(3),np.zeros(3),R),[0,5])
    path=[dict(label=l,joint_deg=[0]*6,duration_s=.4) for l in ('Moving to destination box','Releasing into box','Settling in box')]
    row=dict(index=1,path=path,error='Assisted retention or endpoint wall pinch lost')
    r=dict(target='defect',status='CUP_RIM_ASSISTED_PLACEMENT_REVIEW',destination_box='red',assisted_weld_used=True,unassisted_lift_validated=False,hardware_motion_authorized=False,motion_authorized=False,drop_candidates=[row])
    assert load_routes(r,'defect')==[row]
    for bad in (dict(r,target='normal'),dict(r,hardware_motion_authorized=True),dict(r,drop_candidates=[dict(row,path=path[:-1])])):
        try:load_routes(bad,'defect')
        except ValueError:pass
        else:raise AssertionError('Invalid V5 report accepted')
    print('[SELF TEST] 12 V6 retention/replay checks passed; synthetic only')

def self_test():
    row=dict(inside_xy=True,base_contacts=2,support_contacts=0,bottom_gap_mm=0,tilt_deg=3,speed_mm_s=.01,angular_speed_rad_s=.01,weld_active=False,pad_hits={'R':0,'L':0},nonpad=[],obstacle_contacts=[],other_shift_mm=.2)
    assert final_gate(row)
    for k,v in [('inside_xy',False),('base_contacts',0),('support_contacts',1),('bottom_gap_mm',4),('tilt_deg',16),('speed_mm_s',6),('angular_speed_rad_s',.2),('weld_active',True),('pad_hits',{'R':1,'L':0}),('nonpad',['wrist']),('obstacle_contacts',['wall']),('other_shift_mm',6)]:assert not final_gate(dict(row,**{k:v}))
    last=dict(nonpad=[],obstacle_contacts=[],max_pad_penetration_mm=.8)
    stages=[dict(phase=s,actual_joint_deg=[0]*6,duration_s=.4,last=last) for s in ('approach','closing','check_grip','lift')]
    r=dict(status='CUP_RIM_ASSISTED_LIFT_READY',target='defect',assisted_weld_used=True,unassisted_lift_validated=False,clone_motion_tested=True,error=None,motion_authorized=False,hardware_motion_authorized=False,accepted_trial=dict(passed=True,pre_weld_contact=dict(both_pads=True,wall_pinch=True,weld_active=False),final=dict(target_weld=True,other_weld=False,support_contacts=0,lift_mm=45),trace=stages))
    assert load_lift(r,'defect')==stages
    for bad in (dict(r,target='normal'),dict(r,hardware_motion_authorized=True),dict(r,assisted_weld_used=False),dict(r,accepted_trial=dict(r['accepted_trial'],trace=stages[:-1]))):
        try:load_lift(bad,'defect')
        except ValueError:pass
        else:raise AssertionError('Invalid replay accepted')
    print('[SELF TEST] 13 placement gates + 5 replay checks passed; no MuJoCo execution')



def connect_search(start,goal,lower,upper,edge,rng,budget=500,step=.12,progress=None):
    """Bidirectional bounded search in radians. edge must check whole segment."""
    import numpy as np
    trees=[([start.copy()],[-1]),([goal.copy()],[-1])]
    def branch(tree,i):
        nodes,parents=tree;out=[]
        while i>=0:out.append(nodes[i]);i=parents[i]
        return out[::-1]
    def extend(tree,target):
        nodes,parents=tree;arr=np.asarray(nodes)
        i=int(np.argmin(np.linalg.norm(arr-target,axis=1)));q=nodes[i]
        delta=target-q;d=float(np.linalg.norm(delta))
        if d<1e-8:return i,True
        nxt=q+delta*min(1.,step/d)
        if not edge(q,nxt):return None,False
        nodes.append(nxt);parents.append(i)
        return len(nodes)-1,d<=step
    if edge(start,goal):return [goal.copy()]
    for k in range(budget):
        side=k%2;ta,tb=trees[side],trees[1-side]
        u=float(rng.random())
        if u<.24:target=tb[0][int(rng.integers(len(tb[0])))].copy()
        elif u<.72:
            # Bias toward the corridor between endpoint poses; also vary elbow/wrist.
            f=float(rng.random());target=(1-f)*start+f*goal+rng.normal(0,.26,len(start))
        else:target=rng.uniform(lower,upper)
        target=np.clip(target,lower,upper)
        ia,_=extend(ta,target)
        if ia is not None:
            for _ in range(36):
                ib,done=extend(tb,ta[0][ia])
                if ib is None:break
                if done:
                    a,b=branch(ta,ia),branch(tb,ib)
                    if side:a,b=b,a
                    return a[1:]+b[-2::-1]
        if progress and (k+1)%100==0:progress(k+1,[len(t[0]) for t in trees])
    return None


def route_self_test():
    import numpy as np
    a=np.array([-.8,0.]);b=np.array([.8,0.]);lo=np.array([-1.,-1.]);hi=-lo
    def e(p,q):return all(not(abs(x[0])<.22 and abs(x[1])<.4) for x in np.linspace(p,q,81))
    path=connect_search(a,b,lo,hi,e,np.random.default_rng(21),budget=800,step=.12)
    assert path is not None and np.allclose(path[-1],b)
    assert all(e(p,q) for p,q in zip([a]+path[:-1],path))
    assert connect_search(a,b,lo,hi,lambda p,q:False,np.random.default_rng(1),budget=10) is None
    print('[SELF TEST] 3 route search checks passed (synthetic geometry only)')

def transition_tilt_ok(values):
    return (len(values)>1 and all(math.isfinite(x) and 0<=x<=25 for x in values)
            and values[-1]<=21 and max(values)<=values[0]+.01
            and all(b<=a+.02 for a,b in zip(values,values[1:])))

def v8_self_test():
    assert transition_tilt_ok([24.744,23,21,19])
    for bad in ([24.744,25.01,19],[24.744,23,22],[24.744,24,24.5,19],[24.744,23,float('nan')]):assert not transition_tilt_ok(bad)
    print('[SELF TEST] 5 upright transition checks passed; synthetic only')


def release_region_reasons(m):
    reasons=[]
    if not m['inside_xy']:reasons.append('footprint')
    if not 3.5<=m['bottom_gap_mm']<=18:reasons.append('bottom_gap')
    if not 0<=m['tilt_deg']<=14.5:reasons.append('tilt')
    return reasons

def region_preferences(half):
    # Fractions of the usable half-width; keep a conservative allowance for
    # the cup diameter and collision margins. Actual geometry is checked later.
    x=max(0.,float(half[0])-.043);y=max(0.,float(half[1])-.043)
    return [(fx*x,fy*y) for fx,fy in ((0,.95),(.5,.95),(-.5,.95),(.85,.8),(-.85,.8),
            (0,.65),(.6,.65),(-.6,.65),(0,.35),(.8,.35),(-.8,.35),(0,0),(.6,0),(-.6,0),(0,-.5))]

def v9_self_test():
    base=dict(inside_xy=True,bottom_gap_mm=12.,tilt_deg=9.)
    assert not release_region_reasons(base)
    assert release_region_reasons(dict(base,inside_xy=False))==['footprint']
    assert release_region_reasons(dict(base,bottom_gap_mm=19))==['bottom_gap']
    assert release_region_reasons(dict(base,tilt_deg=14.6))==['tilt']
    assert release_region_reasons(dict(base,inside_xy=False,bottom_gap_mm=3,tilt_deg=15))==['footprint','bottom_gap','tilt']
    pts=region_preferences([.091,.096]);assert max(y for x,y in pts)>.045
    assert all(abs(x)<=.048 and abs(y)<=.053 for x,y in pts)
    assert all(x==y==0 for x,y in region_preferences([.03,.03]))
    assert not release_region_reasons(dict(base,bottom_gap_mm=4.832,tilt_deg=14.044))
    assert release_region_reasons(dict(base,bottom_gap_mm=3.49))==['bottom_gap']
    assert release_region_reasons(dict(base,tilt_deg=14.51))==['tilt']
    print('[SELF TEST] 11 release region/diagnostic checks passed; synthetic only')


def clear_release_gate(m):
    return (assisted_retention_ok(m) and m['inside_xy'] and not m['nonpad']
            and not m['obstacle_contacts'] and not m['destination_contacts']
            and m['support_contacts']==0 and not any(m['pad_hits'].values())
            and 0<=m['tilt_deg']<=15 and 2<=m['bottom_gap_mm']<=20
            and 0<=m['speed_mm_s']<=5 and 0<=m['angular_speed_rad_s']<=.15
            and m['other_shift_mm']<=5)

def v12_self_test():
    m=dict(target_weld=True,other_weld=False,relative_shift_mm=.1,relative_rotation_deg=1,
           inside_xy=True,nonpad=[],obstacle_contacts=[],destination_contacts=[],support_contacts=0,
           pad_hits={'R':0,'L':0},tilt_deg=5,bottom_gap_mm=5,speed_mm_s=.1,angular_speed_rad_s=.01,other_shift_mm=0)
    assert clear_release_gate(m)
    for k,v in [('target_weld',False),('other_weld',True),('inside_xy',False),('pad_hits',{'R':1,'L':0}),('nonpad',['arm']),('obstacle_contacts',['wall']),('destination_contacts',['base']),('support_contacts',1),('tilt_deg',15.01),('bottom_gap_mm',1.99),('speed_mm_s',5.01),('angular_speed_rad_s',.151),('relative_rotation_deg',6.01),('other_shift_mm',5.01)]:
        assert not clear_release_gate(dict(m,**{k:v}))
    print('[SELF TEST] 15 V12 clear-before-release gate checks passed; synthetic only')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true');p.add_argument('--target',choices=('normal',),default='normal');p.add_argument('--assisted-report',type=Path);p.add_argument('--max-drop-candidates',type=int,default=5);p.add_argument('--route-budget',type=int,default=1000)
    p.add_argument('--placement-report',type=Path);a=p.parse_args();a.assisted=True
    if a.self_test:self_test();v6_self_test();v7_self_test();route_self_test();v8_self_test();v9_self_test();v12_self_test();return 0
    if a.assisted_report is None or a.placement_report is None:p.error('--assisted-report and --placement-report required')
    if not 1<=a.max_drop_candidates<=80:p.error('--max-drop-candidates must be 1..80')
    source=json.loads(a.assisted_report.read_text(encoding='utf-8-sig'));replay=load_lift(source,a.target)
    box='blue'
    saved=json.loads(a.placement_report.read_text(encoding='utf-8-sig'))
    if Path(saved.get('source','')).resolve()!=a.assisted_report.resolve():raise ValueError('Saved route lift source mismatch')
    routes=load_routes(saved,a.target)
    routes=[r for r in routes if r.get('carry_summary',{}).get('both_pad_fraction')==1.0 and r.get('carry_summary',{}).get('samples',0)>0 and (str(r.get('error','')).startswith('Settled gate ') or str(r.get('error',''))=='Cup tilt exceeds 25 degrees') and r.get('trace') and r['trace'][-1].get('phase') in ('release','settle')]
    if not routes:raise ValueError('No V11 route with completed physical carry and release attempt')
    routes.sort(key=lambda r:(-r['goal']['footprint_margin_mm'],-r['weld_profile']['torquescale'],r['index']))
    if not 100<=a.route_budget<=3000:p.error('--route-budget must be 100..3000')
    import numpy as np,mujoco
    import l3_cup_db_pad_diagnostic_v2 as masks
    import l3_cup_db_collision_probe_v1 as collision
    import l3_cup_db_grasp_preview_v2 as grasp
    from l3_cup_db_rim_grasp_probe_v1 import repair_rim_names
    sys.path.insert(0,str(BASE.parents[1]))
    import dofbot_sim as sim
    from robot_arm import ArmKinematics,FloorSafety
    from object_pick import ObjectPlanner,both_pads_touch,plan_box_drop,_box_floor
    from scene_objects import collision_points,box_inner_half_size,HEIGHT
    from scipy.optimize import least_squares,minimize
    out=BASE/'cup_db_rim_placement_probe_v12_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(status='BLOCKED',target=a.target,scope='headless normal fixture; V11 route replay; simulator-only assisted jaw opening before release; no fresh perception, GUI or hardware', assisted_requested=a.assisted, assisted_weld_used=False, unassisted_lift_validated=False,source=str(a.assisted_report),destination_box=box,motion_authorized=False,hardware_motion_authorized=False,simulation_motion_started=False,clone_motion_tested=False,trials=[])
    report.update(goal_source='saved V11 paths; fresh FK and exact collision recheck',placement_source=str(a.placement_report),release_policy='open while welded, verify both pads clear and cup stationary, then detach; no pose or velocity edits',planning_release_limits=dict(gap_mm=[3.5,18],tilt_deg=14.5,margin_mm=3),physical_release_limits=dict(gap_mm=[2,20],tilt_deg=15,margin_mm=2))
    report.update(carry_contact_policy="pre-weld and final lift physical pinch required; intermediate assisted lift contact losses recorded; carry bounded wrist-relative retention; no physical-grasp credit",relative_limits=dict(mm=MAX_REL_MM,deg=MAX_REL_DEG))
    def emit(tag,r):print(tag,json.dumps(r,ensure_ascii=False),flush=True)
    def save():(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    original=sim.add_scene_objects;old=sim.FIXED_POSES
    try:
        src=BASE/'cup_db_preview_v3_runs';parts={k:collision.pieces(src,k)[0] for k in ('defect','normal')}
        side=.055 if a.target=='defect' else -.055
        def build(assets,world,top,selection):
            masks.corrected_build(original,assets,world,top,src,parts)
            if a.target=='normal':grasp.rename_pair(world)
            emit('[RIM NAME FIX]',repair_rim_names(world))
        sim.add_scene_objects=build;sim.FIXED_POSES={'paper_cup':(.225,side,20),'paper_cup_b':(.225,-side,20)}
        model,root=sim.load_model();data=mujoco.MjData(model);arm=ArmKinematics(model,root);safety=FloorSafety(model,arm.addresses,arm.followers)
        start=np.clip(sim.LOOK_POSE,arm.lower,arm.upper);arm.set_pose(data,start,np.zeros_like(start));sim.set_fixed_poses(model,data,sim.FIXED_POSES)
        emit('[MASKS]',masks.validate_masks(model));data=grasp.settle_clone(model,data,arm,lambda:None,report,emit)
        planner=ObjectPlanner(model,arm,safety);bid=model.body('paper_cup').id;other=model.body('paper_cup_b').id;origin=data.xpos[bid].copy();other_origin=data.xpos[other].copy()
        pads=set(planner.pads);obstacles={other}|planner.box_ids
        dest=model.body(f"{box}_box").id;base_geom=model.geom(f"{box}_box_base").id
        silent=False;retention_ref=None
        spec=mujoco.mjtState.mjSTATE_INTEGRATION;buf=np.empty(mujoco.mj_stateSize(model,spec));mujoco.mj_getState(model,data,buf,spec)
        state=mujoco.MjData(model);probe=mujoco.MjData(model);dt=float(model.opt.timestep);initial_eq=model.eq_data.copy()
        if not 0<dt<=.02:raise ValueError('Unexpected physics timestep')
        def reset(s):mujoco.mj_setState(model,s,buf,spec);mujoco.mj_forward(model,s)
        def relative_pose(s):
            w=s.xmat[planner.wrist].reshape(3,3)
            return w.T@(s.xpos[bid]-s.xpos[planner.wrist]), w.T@s.xmat[bid].reshape(3,3)
        def metrics(s):
            hit={model.geom(i).name:0 for i in pads};nonpad=[];bad=[];depth=[];support=0
            per_depth={model.geom(i).name:0. for i in pads};per_force=per_depth.copy();destination_hits=[];base_hits=0
            for ci,c in enumerate(s.contact):
                if c.efc_address<0:continue
                g,h=int(c.geom1),int(c.geom2);u,v=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles):bad.append([model.geom(g).name,model.geom(h).name])
                if bid in (u,v):
                    opposing=h if u==bid else g;opposing_body=int(model.geom_bodyid[opposing])
                    if opposing_body==dest:
                        destination_hits.append(model.geom(opposing).name);base_hits+=int(opposing==base_geom)
                    elif opposing_body in obstacles:bad.append([model.geom(g).name,model.geom(h).name])
                if bid not in (u,v):continue
                robot=h if u==bid else g;rb=int(model.geom_bodyid[robot])
                if rb in planner.arm_bodies:
                    if robot in pads:
                        name=model.geom(robot).name;hit[name]+=1;d=max(0.,-float(c.dist)*1000);depth.append(d);per_depth[name]=max(per_depth[name],d)
                        force=np.zeros(6);mujoco.mj_contactForce(model,s,ci,force);per_force[name]+=max(0.,float(force[0]))
                    else:nonpad.append(model.geom(robot).name)
                elif rb==0:support+=1
            m=dict(destination_contacts=destination_hits,base_contacts=base_hits,both_pads=bool(both_pads_touch(model,s,bid)),wall_pinch=bool(planner.cup_wall_contact(s,bid)),pad_hits=hit,pad_depth_mm=per_depth,pad_normal_force_N=per_force,max_pad_penetration_mm=max(depth,default=0.),nonpad=sorted(set(nonpad)),obstacle_contacts=bad,support_contacts=support,other_shift_mm=float(np.linalg.norm(s.xpos[other]-other_origin)*1000),target_shift_mm=float(np.linalg.norm(s.xpos[bid]-origin)*1000),lift_mm=float((s.xpos[bid,2]-origin[2])*1000),tilt_deg=math.degrees(math.acos(float(np.clip(s.xmat[bid].reshape(3,3)[2,2],-1,1)))),weld_active=bool(planner.retained(s,bid) or planner.retained(s,other)),target_weld=bool(planner.retained(s,bid)),other_weld=bool(planner.retained(s,other)))
            if retention_ref is not None:
                dp,dr=retention_error(*retention_ref,*relative_pose(s));m.update(relative_shift_mm=dp,relative_rotation_deg=dr)
            return m
        def guard(m,phase):
            if m['nonpad'] or m['obstacle_contacts']:raise ValueError('Non-pad/obstacle collision')
            if m['other_weld'] or m['other_shift_mm']>5 or m['max_pad_penetration_mm']>2:raise ValueError('Weld, obstacle shift or penetration gate')
            if m['target_weld'] != (phase in ('lift','carry','assisted_open')):raise ValueError('Unexpected retention state')
            if m['tilt_deg']>25:raise ValueError('Cup tilt exceeds 25 degrees')
            if phase in ('carry','assisted_open') and not assisted_retention_ok(m):raise ValueError('Assisted wrist-relative retention gate')
            if phase not in ('release','settle','retreat') and m['destination_contacts']:raise ValueError('Premature destination contact')
            if phase in ('lift','carry','assisted_open') and m['support_contacts'] and phase in ('carry','assisted_open'):raise ValueError('World support while carrying')
            if phase=='approach' and (sum(m['pad_hits'].values()) or m['target_shift_mm']>2):raise ValueError('Premature cup contact or displacement')
            if phase=='retreat' and sum(m['pad_hits'].values()):raise ValueError('Cup recontact during retreat')
        def qcheck(q):
            if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8):raise ValueError('Joint limit')
        def move(pose,q,seconds,phase,trace):
            q=q.copy();qcheck(q)
            if safety.check_path(pose,q):raise ValueError('Floor path gate')
            row=dict(phase=phase,target_joint_deg=np.rad2deg(q).round(6).tolist(),duration_s=seconds);trace.append(row);report['clone_motion_tested']=True
            n=max(1,math.ceil(seconds/dt));prev=pose.copy();lost=0;nominal_deg=math.degrees(q[5]);jaw_deg=math.degrees(pose[5]);m=metrics(state)
            feedback=False
            row['feedback_enabled']=feedback;row['min_pad_normal_force_N']=None;row['max_jaw_deg']=jaw_deg
            for i in range(n):
                f=(i+1)/n
                if phase in ('carry','assisted_open'):f=f*f*(3-2*f)
                nextq=pose+f*(q-pose)
                vel=(nextq-prev)/dt
                arm.set_pose(state,prev,vel);mujoco.mj_step(model,state);arm.set_pose(state,nextq,vel);mujoco.mj_forward(model,state);prev=nextq
                if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Nonfinite physics')
                m=metrics(state)
                if phase=='carry':
                    row['carry_samples']=row.get('carry_samples',0)+1
                    row['both_pad_samples']=row.get('both_pad_samples',0)+int(m['both_pads'])
                    row['wall_pinch_samples']=row.get('wall_pinch_samples',0)+int(m['wall_pinch'])
                    row['peak_relative_shift_mm']=max(row.get('peak_relative_shift_mm',0.),m['relative_shift_mm'])
                    row['peak_relative_rotation_deg']=max(row.get('peak_relative_rotation_deg',0.),m['relative_rotation_deg'])
                row['last']=m;row['peak_penetration_mm']=max(row.get('peak_penetration_mm',0.),m['max_pad_penetration_mm']);guard(m,phase)
                if phase=='assisted_open' and m['tilt_deg']>15:raise ValueError('Assisted opening tilt gate')
                row['max_jaw_deg']=max(row['max_jaw_deg'],math.degrees(nextq[5]))
                weakest=min(m['pad_normal_force_N'].values())
                row['min_pad_normal_force_N']=weakest if row['min_pad_normal_force_N'] is None else min(row['min_pad_normal_force_N'],weakest)
                if phase=='lift' and not a.assisted:
                    lost=0 if m['both_pads'] else lost+1
                    if lost*dt>.04:raise ValueError('Both-pad grip lost during lift')
            q=prev.copy() if feedback else q
            arm.set_pose(state,q,np.zeros_like(q));mujoco.mj_forward(model,state);m=metrics(state);row['actual_joint_deg']=np.rad2deg(q).round(6).tolist();row['last']=m;row['peak_penetration_mm']=max(row.get('peak_penetration_mm',0.),m['max_pad_penetration_mm']);guard(m,phase)
            if (phase=='check_grip' or (phase=='lift' and not a.assisted)) and not (m['both_pads'] and m['wall_pinch']):raise ValueError('Wall pinch not maintained at endpoint')
            if phase=='lift' and a.assisted and not m['target_weld']:raise ValueError('Assisted lift retention lost')
            if not silent:emit('[STAGE]',row);save()
            return q.copy()
        # Replay every successful assisted-lift stage with fresh physical checks. No pose teleport of cup.
        reset(state);pose=start.copy();lift_trace=[];report['lift_trace']=lift_trace
        for row in replay:
            phase=row['phase']
            if phase=='lift' and not planner.retained(state,bid):
                pre=metrics(state);guard(pre,'check_grip')
                if not(pre['both_pads'] and pre['wall_pinch']):raise ValueError('Fresh physical pinch missing')
                planner.retain(state,bid);mujoco.mj_forward(model,state)
                report['pre_weld_contact']=pre;report['assisted_weld_used']=True;emit('[ASSISTED WELD ENABLED]',pre)
            pose=move(pose,np.deg2rad(row['actual_joint_deg']),row['duration_s'],phase,lift_trace)
        lift=metrics(state);report['lift_final']=lift
        if not (lift['lift_mm']>=35 and lift['support_contacts']==0 and lift['target_weld'] and lift['both_pads'] and lift['wall_pinch']):raise ValueError('Lift replay gate failed')
        report['intermediate_lift_contact_losses']=sum(r['phase']=='lift' and not r['last']['both_pads'] for r in lift_trace)
        emit('[LIFT REPLAY READY]',lift);save()
        # Re-anchor only once, at a freshly verified physical pinch, to the
        # exact lifted pose used by the saved route's FK model. No qpos edits.
        eqid=planner.constraints[bid]
        old_weld=dict(eq_data=model.eq_data[eqid].copy().tolist(),solref=model.eq_solref[eqid].copy().tolist())
        if not (lift['both_pads'] and lift['wall_pinch'] and lift['target_weld'] and not lift['other_weld']):
            raise ValueError('Cannot calibrate without confirmed lift pinch')
        retention_ref=relative_pose(state)
        before_qpos=state.qpos.copy()
        planner.retain(state,bid)
        mujoco.mj_forward(model,state)
        if not np.array_equal(before_qpos,state.qpos):raise ValueError('Calibration must not move cup or arm')
        if not assisted_retention_ok(metrics(state)):raise ValueError('Calibration retention gate')
        report['weld_calibration']=dict(original=old_weld,reanchored_eq_data=model.eq_data[eqid].copy().tolist(),scope='target weld only, once after lift, no qpos change',relative_limits=dict(mm=MAX_REL_MM,deg=MAX_REL_DEG))
        emit('[WELD REFERENCE READY]',report['weld_calibration']);save()
        def configure_weld(torque,timeconst):
            solref,scale=carry_weld_profile(dt,torque,timeconst)
            model.eq_solref[eqid]=solref
            model.eq_data[eqid,10]=scale
            return dict(solref=solref,torquescale=scale)
        lift_pose=pose.copy();lift_state=state
        snapshot=np.empty_like(buf);mujoco.mj_getState(model,lift_state,snapshot,spec)
        def placement_metrics(s):
            m=metrics(s);pts=collision_points(model,s,'paper_cup');c=s.xpos[dest,:2]
            vel=np.zeros(6);mujoco.mj_objectVelocity(model,s,mujoco.mjtObj.mjOBJ_BODY,bid,vel,0)
            m.update(inside_xy=bool(np.all(np.abs(pts[:,:2]-c)<=box_inner_half_size(model,box)-.002)),bottom_gap_mm=float((pts[:,2].min()-_box_floor(s,box))*1000),speed_mm_s=float(np.linalg.norm(vel[3:])*1000),angular_speed_rad_s=float(np.linalg.norm(vel[:3])),xyz_mm=(s.xpos[bid]*1000).round(3).tolist())
            return m
        def restore(s,snap):mujoco.mj_setState(model,s,snap,spec);mujoco.mj_forward(model,s)
        def run_drop(path,trace):
            p=lift_pose.copy();opened=False;over=None
            # Start immediately with the checked upright transition when near tilt limit.
            if not path or path[0][0]!='Stabilizing cup':p=move(p,p.copy(),.35,'carry',trace)
            for label,q,seconds in path:
                if label.startswith('Moving to '):over=q.copy()
                if label=='Releasing into box':
                    # Do not release outside the box footprint or without retention.
                    p=move(p,p.copy(),.35,'carry',trace)
                    m=placement_metrics(state)
                    if not(assisted_retention_ok(m) and m['inside_xy'] and m['target_weld'] and not m['obstacle_contacts'] and m['tilt_deg']<=15 and 2<=m['bottom_gap_mm']<=20):raise ValueError('Release position gate')
                    report['last_release_precheck']=m
                    trace.append(dict(phase='release_precheck',last=m))
                    p=move(p,q,seconds,'assisted_open',trace)
                    p=move(p,p.copy(),.45,'assisted_open',trace)
                    clear=placement_metrics(state)
                    trace.append(dict(phase='clear_release_precheck',last=clear))
                    if not clear_release_gate(clear):raise ValueError('Clear-before-release gate '+json.dumps(clear,ensure_ascii=False))
                    report['last_clear_release_precheck']=clear
                    if not silent:emit('[CLEAR BEFORE RELEASE]',clear)
                    before=state.qpos.copy();vel_before=state.qvel.copy()
                    planner.release(state,bid);mujoco.mj_forward(model,state);opened=True
                    if not np.array_equal(before,state.qpos) or not np.array_equal(vel_before,state.qvel):raise ValueError('Detach must not edit pose or velocity')
                    p=move(p,p.copy(),.35,'release',trace)
                else:
                    p=move(p,q,seconds,'settle' if opened else 'carry',trace)
                    if label=='Stabilizing cup' and metrics(state)['tilt_deg']>23:raise ValueError('Physical upright transition gate')
            if not opened or over is None:raise ValueError('Malformed drop plan')
            p=move(p,p.copy(),1.,'settle',trace)
            settled=placement_metrics(state)
            if not final_gate(settled):raise ValueError('Settled gate '+json.dumps(settled,ensure_ascii=False))
            # Retreat with jaws open. Try the reversed overhead pose first, then
            # upward IK; each independent trial starts from the same settled state.
            snap=np.empty_like(buf);mujoco.mj_getState(model,state,snap,spec)
            center,rot=planner.pad_fk(p);center=center.copy();rot=rot.copy()
            retreat=[];rev=over.copy();rev[5]=p[5]
            if np.max(np.abs(rev-p))>math.radians(2):retreat.append(rev)
            tilt=math.acos(float(np.clip(-rot[2,2],-1,1)))
            for dz in (.025,.04,.055):
                try:retreat.append(planner.solve(center+[0,0,dz],rot[:,1],tilt,p[5],p,transit=True,reach=True,orientation=rot))
                except ValueError:pass
            for q in retreat:
                restore(state,snap);temp=[]
                try:
                    rpose=move(p,q,.8,'retreat',temp)
                    rpose=move(rpose,rpose.copy(),.5,'retreat',temp)
                    m=placement_metrics(state)
                    newcenter,_=planner.pad_fk(rpose)
                    if not(final_gate(m) and newcenter[2]-center[2]>=.015):raise ValueError('Retreat/settle final gate')
                    trace.extend(temp);return m
                except ValueError:continue
            raise ValueError('No detached collision-free retreat')
        # Use the actual lifted cup pose relative to the wrist, not an assumed
        # vertical gripper.  Predict its pose only in FK; never teleport a cup.
        pad0,R0=planner.pad_fk(lift_pose);pad0=pad0.copy();R0=R0.copy()
        cup0=lift_state.xpos[bid].copy();C0=lift_state.xmat[bid].reshape(3,3).copy()
        offset=R0.T@(cup0-pad0);rel=R0.T@C0
        vertices=(collision_points(model,lift_state,'paper_cup')-cup0)@C0
        box_center=lift_state.xpos[dest].copy();half=box_inner_half_size(model,box)
        floor=float(_box_floor(lift_state,box));rim=float(box_center[2]+HEIGHT)
        limits=(arm.lower[:5],arm.upper[:5]);jaw=lift_pose[5]
        candidates=[];report['drop_candidates']=candidates;chosen={};ik_calls=0
        def fk(q):
            c,r=planner.pad_fk(q);r=r.copy()
            return c+r@offset,r@rel
        def tilt_of(r):return math.degrees(math.acos(float(np.clip(r[2,2],-1,1))))
        def shape(q):
            c,r=fk(q);pts=vertices@r.T+c
            return c,r,pts.min(axis=0),pts.max(axis=0)
        # Goal-region planning: a box admits a set of poses, not one exact XYZ.
        # No collision mask, physical guard, or final placement gate is relaxed.
        # Convex hull vertices preserve all extrema while speeding up FK checks.
        from scipy.spatial import ConvexHull
        vertices=vertices[ConvexHull(vertices).vertices]
        start_az=math.atan2(cup0[1],cup0[0])
        dest_az=math.atan2(box_center[1],box_center[0])
        az_delta=math.atan2(math.sin(dest_az-start_az),math.cos(dest_az-start_az))
        box_regions=[]
        for name in ('red','blue'):
            bc=lift_state.xpos[model.body(f'{name}_box').id].copy()
            bh=model.geom(f'{name}_box_base').size[:2].copy()
            box_regions.append((name,bc,bh,box_inner_half_size(model,name).copy(),float(bc[2]+HEIGHT)))
        other_pts=collision_points(model,lift_state,'paper_cup_b')
        other_lo,other_hi=other_pts.min(axis=0),other_pts.max(axis=0)
        edge_cache={};pose_cache={};rejects=Counter();report['route_diagnostics']=[]
        # Independent kinematic clone; placing its free body at the FK prediction
        # is a collision query only, never a physical execution or success test.
        kin=mujoco.MjData(model);restore(kin,snapshot)
        jid=int(model.body_jntadr[bid]);adr=int(model.jnt_qposadr[jid])
        if int(model.jnt_type[jid])!=int(mujoco.mjtJoint.mjJNT_FREE):raise ValueError('Expected cup free joint')
        def exact_reason(q,c,r):
            arm.set_pose(kin,q,np.zeros_like(q));kin.qpos[adr:adr+3]=c
            quat=np.empty(4);mujoco.mju_mat2Quat(quat,np.ascontiguousarray(r).reshape(-1))
            kin.qpos[adr+3:adr+7]=quat;kin.qvel[:]=0
            mujoco.mj_forward(model,kin)
            for con in kin.contact:
                if con.efc_address<0:continue
                g,h=int(con.geom1),int(con.geom2);u,v=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                if bid in (u,v):
                    k=h if u==bid else g;ob=int(model.geom_bodyid[k])
                    if ob in planner.arm_bodies and k not in pads:return 'cup_nonpad:'+model.geom(k).name
                    if ob in obstacles or ob==0:return 'cup_obstacle:'+model.geom(k).name
                    if k in pads and con.dist<-.002:return 'pad_penetration'
                if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles):
                    return 'arm_obstacle:'+model.geom(g).name+':'+model.geom(h).name
            return None
        def floor_height(q):
            # Equivalent vertex-height computation, without contact solver.
            arm.set_pose(kin,q);mujoco.mj_kinematics(model,kin)
            z=float(kin.xpos[safety.point_id,2])
            for gid,vs in safety.finger_geoms:
                z=min(z,float((vs@kin.geom_xmat[gid].reshape(3,3)[2,:]+kin.geom_xpos[gid,2]).min()))
            return z
        def pose_reason(q,exact=False,tilt_cap=23.):
            c,r,lo,hi=shape(q)
            if tilt_of(r)>tilt_cap:return 'tilt'
            if lo[2]<.003:return 'cup_floor'
            if floor_height(q)<.002:return 'finger_floor'
            # Use actual collision queries for ambiguous overlapping bounds instead
            # of rejecting the complete bounding box of a hollow destination.
            ambiguous=bool(np.all(hi>=other_lo-.002) and np.all(lo<=other_hi+.002))
            for name,bc,bh,inner,top in box_regions:
                overlap=np.all(hi[:2]>=bc[:2]-bh-.002) and np.all(lo[:2]<=bc[:2]+bh+.002)
                inside=np.all(lo[:2]>=bc[:2]-inner+.003) and np.all(hi[:2]<=bc[:2]+inner-.003)
                if overlap and lo[2]<top+.003 and not(name==box and inside):ambiguous=True
            if exact or ambiguous:return exact_reason(q,c,r)
            return None
        def valid_pose(q,exact=False):
            key=(exact,tuple(np.round(q,7)))
            if key not in pose_cache:pose_cache[key]=pose_reason(q,exact)
            reason=pose_cache[key]
            if reason:rejects[reason]+=1
            return reason is None
        def edge(q0,q1,exact=False):
            key=(exact,tuple(sorted((tuple(np.round(q0,7)),tuple(np.round(q1,7))))))
            if key not in edge_cache:
                n=max(1,int(np.ceil(np.max(np.abs(q1-q0))/math.radians(.5 if exact else 2))))
                ok=all(valid_pose(q0+(q1-q0)*f,exact) for f in np.linspace(0,1,n+1))
                if ok and exact:ok=not bool(safety.check_path(q0,q1))
                edge_cache[key]=ok
            return edge_cache[key]
        def goal_info(q):
            c,r,lo,hi=shape(q)
            clear=np.r_[lo[:2]-(box_center[:2]-half),(box_center[:2]+half)-hi[:2]]*1000
            return dict(cup_xyz_mm=(c*1000).round(3).tolist(),tilt_deg=tilt_of(r),bottom_gap_mm=float((lo[2]-floor)*1000),inside_xy=bool(np.min(clear)>=3),footprint_margin_mm=float(np.min(clear)),footprint_center_mm=(((lo[:2]+hi[:2])*.5)*1000).round(3).tolist())
        def goal_ok(m):
            return not release_region_reasons(m)
        emit('[WORKSPACE START]',dict(cup_xyz_mm=(cup0*1000).round(3).tolist(),box_xyz_mm=(box_center*1000).round(3).tolist(),box_inner_mm=(2*half*1000).round(3).tolist(),tilt_deg=tilt_of(C0)))
        def summary(trace):
            rows=[r for r in trace if r['phase']=='carry'];n=sum(r.get('carry_samples',0) for r in rows)
            return dict(samples=n,both_pad_fraction=sum(r.get('both_pad_samples',0) for r in rows)/max(n,1),wall_pinch_fraction=sum(r.get('wall_pinch_samples',0) for r in rows)/max(n,1),peak_relative_shift_mm=max((r.get('peak_relative_shift_mm',0.) for r in rows),default=0.),peak_relative_rotation_deg=max((r.get('peak_relative_rotation_deg',0.) for r in rows),default=0.))
        for srcrow in routes:
            # Revalidate the stored carry against this freshly reconstructed lift.
            path=[(v['label'],np.deg2rad(v['joint_deg']),float(v['duration_s'])) for v in srcrow['path']]
            carry=path[:-2];prev=lift_pose.copy();why=None
            try:
                for label,q,t in path:qcheck(q)
                for label,q,t in carry:
                    if abs(q[5]-jaw)>1e-6 or not edge(prev,q,True):raise ValueError('Saved carry edge rejected')
                    prev=q.copy()
                if not goal_ok(goal_info(prev)):raise ValueError('Fresh release goal gate')
                if any(np.max(np.abs(q[:5]-prev[:5]))>1e-6 for _,q,_ in path[-2:]):raise ValueError('Saved opening moves arm')
                if not (path[-2][1][5]<jaw and np.allclose(path[-2][1],path[-1][1],atol=1e-8)):raise ValueError('Saved opening invalid')
            except ValueError as e:
                why=str(e)
            rec=dict(source_index=srcrow['index'],passed=why is None,reason=why,waypoints=len(carry));report['route_diagnostics'].append(rec);emit('[SAVED ROUTE RECHECK]',rec);save()
            if why:continue
            torque=float(srcrow['weld_profile']['torquescale']);timeconst=.008 if torque==.24 else .012
            calibration=configure_weld(torque,timeconst)
            for opening_seconds in (.85,1.5):
                trial_path=carry+[(path[-2][0],path[-2][1],opening_seconds),path[-1]]
                row=dict(index=len(candidates)+1,source_index=srcrow['index'],goal=goal_info(prev),weld_profile=calibration,opening_seconds=opening_seconds,trace=[],path=[dict(label=l,joint_deg=np.rad2deg(q).tolist(),duration_s=t) for l,q,t in trial_path]);candidates.append(row)
                emit('[RELEASE TRIAL]',dict(index=row['index'],source_index=srcrow['index'],opening_seconds=opening_seconds,weld_profile=calibration))
                try:
                    state=mujoco.MjData(model);restore(state,snapshot);silent=True
                    final=run_drop(trial_path,row['trace']);row['final']=final;row['passed']=True;chosen.update(row=row,path=trial_path,torque=torque,timeconst=timeconst)
                    emit('[DROP CANDIDATE READY]',dict(index=row['index'],final=final,carry=summary(row['trace'])));break
                except ValueError as e:
                    row['passed']=False;row['error']=str(e);emit('[DROP CANDIDATE REJECT]',dict(index=row['index'],error=str(e),last_stage=row['trace'][-1] if row['trace'] else None,carry=summary(row['trace'])))
                finally:
                    row['carry_summary']=summary(row['trace']);state=lift_state;silent=False;save()
            if chosen:break
        if not chosen:raise ValueError('No validated placement after clear-before-release trials; preserve V11 carry results')
        # Replay the selected candidate once more from the lifted snapshot.
        report['selected_weld_profile']=configure_weld(chosen['torque'],chosen['timeconst'])
        state=lift_state;restore(state,snapshot);report['placement_trace']=[]
        final=run_drop(chosen['path'],report['placement_trace']);report['final']=final;report['carry_summary']=summary(report['placement_trace'])
        if not final_gate(final):raise ValueError('Final placement gate')
        report['status']='CUP_RIM_ASSISTED_PLACEMENT_READY'
        report['selected_candidate']=chosen['row']['index'];report['continuous_physical_pinch_validated']=False
    except (Exception,KeyboardInterrupt) as e:
        report['error']=f'{type(e).__name__}: {e}';report['status']='CUP_RIM_ASSISTED_PLACEMENT_REVIEW';emit('[BLOCKED]',report['error'])
    finally:sim.add_scene_objects=original;sim.FIXED_POSES=old;save()
    emit('[RESULT]',dict(status=report['status'],target=a.target,destination_box=box,lift_final=report.get('lift_final'),final=report.get('final'),carry_summary=report.get('carry_summary'),selected_weld_profile=report.get('selected_weld_profile'),continuous_physical_pinch_validated=False,drop_candidates=len(report.get('drop_candidates',[])),assisted_weld_used=report['assisted_weld_used'],unassisted_lift_validated=False,motion_authorized=False,hardware_motion_authorized=False,error=report.get('error')));print('[SAVED]',out,flush=True)
    return 0 if report['status']=='CUP_RIM_ASSISTED_PLACEMENT_READY' else 1
if __name__=='__main__':raise SystemExit(main())
