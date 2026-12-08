"""Headless geometry-only cup rim grasp probe. No live motion, inference or weld.
Fix only geom naming to restore ObjectPlanner.plan_cup_wall rim discovery.
Actual simulator poses are used for this geometry diagnostic, not perception.
"""
import argparse, json, math, sys, re
from pathlib import Path
from datetime import datetime
import xml.etree.ElementTree as ET
from itertools import product

BASE=Path(__file__).resolve().parent
NAMES=('paper_cup','paper_cup_b')

def repair_rim_names(world):
    result=[]
    for name in NAMES:
        b=world.find(f"body[@name='{name}']")
        if b is None:raise ValueError('Missing cup body '+name)
        candidates=[]
        for g in b.findall('geom'):
            old=g.get('name','')
            m=re.fullmatch(re.escape(name)+r'_(normal|defect)_rim_(\d{3})',old)
            if m and g.get('group')=='5' and (g.get('contype'),g.get('conaffinity'))==('4','7'):
                candidates.append((g,name+'_rim_'+m.group(2)))
        if len(candidates)!=36 or len({new for _,new in candidates})!=36:raise ValueError('Expected 36 unique active V3 rim geoms for '+name)
        if any(g.get('name') in {new for _,new in candidates} for g in b.findall('geom')):raise ValueError('Duplicate canonical rim names')
        for g,new in candidates:g.set('name',new)
        result.append(dict(body=name,rim_count=len(candidates)))
    return result

def static_gate(row):
    return bool(row['both_pads'] and row['wall_pinch'] and row['nonpad_target_contacts']==0 and row['other_arm_contacts']==0 and row['max_pad_penetration_mm']<=2.0 and row['floor_safe'])

def self_test():
    w=ET.Element('worldbody')
    for name,kind in zip(NAMES,('defect','normal')):
        b=ET.SubElement(w,'body',name=name)
        for i in range(0,144,4):ET.SubElement(b,'geom',name=f'{name}_{kind}_rim_{i:03}',mesh=f'{name}_{kind}_rim_{i:03}',group='5',contype='4',conaffinity='7')
        ET.SubElement(b,'geom',name=name+'_visual_rim',group='0',contype='0',conaffinity='0')
    before=[dict(g.attrib) for g in w.iter('geom')];r=repair_rim_names(w);after=[dict(g.attrib) for g in w.iter('geom')]
    assert [x['rim_count'] for x in r]==[36,36]
    assert all({k:v for k,v in a.items() if k!='name'}=={k:v for k,v in b.items() if k!='name'} for a,b in zip(before,after))
    assert sum(g['name'].startswith('paper_cup_rim_') for g in after)==36
    assert sum(g['name'].startswith('paper_cup_b_rim_') for g in after)==36
    try:repair_rim_names(w)
    except ValueError:pass
    else:raise AssertionError('Unexpected repeat rename accepted')
    row=dict(both_pads=True,wall_pinch=True,nonpad_target_contacts=0,other_arm_contacts=0,max_pad_penetration_mm=1.0,floor_safe=True)
    assert static_gate(row)
    for k,v in [('both_pads',False),('wall_pinch',False),('nonpad_target_contacts',1),('other_arm_contacts',1),('max_pad_penetration_mm',2.01),('floor_safe',False)]:assert not static_gate(dict(row,**{k:v}))
    print('[SELF TEST] 12 naming/contact gate checks passed; synthetic XML only')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--target',choices=('defect','normal'),default='defect');p.add_argument('--max-candidates',type=int,default=96);a=p.parse_args()
    if a.self_test:self_test();return 0
    if not 1<=a.max_candidates<=240:p.error('max-candidates must be 1..240')
    import numpy as np, mujoco
    import l3_cup_db_pad_diagnostic_v2 as masks
    import l3_cup_db_collision_probe_v1 as collision
    import l3_cup_db_grasp_preview_v2 as grasp
    sys.path.insert(0,str(BASE.parents[1]))
    import dofbot_sim as sim
    from robot_arm import ArmKinematics,FloorSafety
    from object_pick import ObjectPlanner,both_pads_touch,jaw_angles
    out=BASE/'cup_db_rim_grasp_probe_v1_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(status='BLOCKED',target=a.target,scope='headless static IK/contact geometry probe on simulator fixture; no path/lift or perception certification',motion_authorized=False,hardware_motion_authorized=False,simulation_motion_started=False,attempts=[])
    def emit(tag,row):print(tag,json.dumps(row,ensure_ascii=False),flush=True)
    def save():(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    original=sim.add_scene_objects;old=sim.FIXED_POSES
    try:
        src=BASE/'cup_db_preview_v3_runs';parts={k:collision.pieces(src,k)[0] for k in ('defect','normal')}
        side=.055 if a.target=='defect' else -.055
        def build(assets,world,top,selection):
            masks.corrected_build(original,assets,world,top,src,parts)
            if a.target=='normal':grasp.rename_pair(world)
            report['renamed_rims']=repair_rim_names(world);emit('[RIM NAME FIX]',report['renamed_rims'])
        sim.add_scene_objects=build;sim.FIXED_POSES={'paper_cup':(.225,side,20),'paper_cup_b':(.225,-side,20)}
        model,root=sim.load_model();data=mujoco.MjData(model);arm=ArmKinematics(model,root);safety=FloorSafety(model,arm.addresses,arm.followers)
        start=np.clip(sim.LOOK_POSE,arm.lower,arm.upper);arm.set_pose(data,start,np.zeros_like(start));sim.set_fixed_poses(model,data,sim.FIXED_POSES)
        emit('[MASKS]',masks.validate_masks(model));data=grasp.settle_clone(model,data,arm,lambda:None,report,emit)
        planner=ObjectPlanner(model,arm,safety);bid=model.body('paper_cup').id;other=model.body('paper_cup_b').id;origin=data.xpos[bid].copy();axis=data.xmat[bid].reshape(3,3)[:,2]
        if axis[2]<.99:raise ValueError('Expected upright cup')
        rims=[(model.geom(i).name,data.geom_xpos[i].copy()) for i in range(model.ngeom) if int(model.geom_bodyid[i])==bid and model.geom(i).name.startswith('paper_cup_rim_')]
        if len(rims)!=36:raise ValueError('Legacy planner would not see 36 rim pieces')
        # Explore both side sectors first (jaw closing direction roughly perpendicular to radial reach).
        reach=origin[:2]/np.linalg.norm(origin[:2]);rims.sort(key=lambda r:abs(float((r[1][:2]-origin[:2])@reach))/max(np.linalg.norm(r[1][:2]-origin[:2]),1e-9))
        report['legacy_rim_count']=len(rims);emit('[LEGACY RIM COUNT]',len(rims))
        trial=mujoco.MjData(model);spec=mujoco.mjtState.mjSTATE_INTEGRATION;buf=np.empty(mujoco.mj_stateSize(model,spec));mujoco.mj_getState(model,data,buf,spec)
        pads=set(planner.pads);obstacles={other}|planner.box_ids
        def assess(q):
            mujoco.mj_setState(model,trial,buf,spec);arm.set_pose(trial,q,np.zeros_like(q));mujoco.mj_forward(model,trial)
            nonpad=[];pad_hits={model.geom(i).name:0 for i in pads};other_hits=[];depths=[]
            for c in trial.contact:
                if c.efc_address<0:continue
                g,h=int(c.geom1),int(c.geom2);u,v=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                if u in planner.arm_bodies and v in obstacles or v in planner.arm_bodies and u in obstacles:other_hits.append([model.geom(g).name,model.geom(h).name])
                if u==bid and v in planner.arm_bodies:robot=h
                elif v==bid and u in planner.arm_bodies:robot=g
                else:continue
                if robot in pads:pad_hits[model.geom(robot).name]+=1;depths.append(max(0.,-float(c.dist)*1000))
                else:nonpad.append(model.geom(robot).name)
            return dict(both_pads=bool(both_pads_touch(model,trial,bid)),wall_pinch=bool(planner.cup_wall_contact(trial,bid)),pad_hits=pad_hits,nonpad_target_contacts=len(nonpad),nonpad_names=sorted(set(nonpad)),other_arm_contacts=len(other_hits),max_pad_penetration_mm=max(depths,default=0.),floor_safe=not bool(safety.check_path(q,q)))
        opened,closed=jaw_angles(.005);closed=min(float(closed),float(arm.upper[5]));opened=float(np.clip(opened,arm.lower[5],arm.upper[5]))
        emit('[JAW ANGLES]',dict(open_deg=math.degrees(opened),closed_deg=math.degrees(closed)))
        # Different depths, skew angles and tilt; round-robin rims rather than exhaust a single location.
        configs=[(d,t,s) for d,t,s in product((.002,.006,.001,.004),(0,18,-18,32),(0,-28,28,-52,52))]
        # Spread the initial budget over 12 sectors, not just one azimuth.
        chosen=rims[:12];number=0;ok=[]
        for depth,tilt,skew in configs:
            for name,center in chosen:
                if number>=a.max_candidates:break
                number+=1;radial=center-origin;radial[2]=0;radial/=np.linalg.norm(radial);tangent=np.cross([0.,0.,1.],radial);ang=math.radians(skew);lateral=math.cos(ang)*radial+math.sin(ang)*tangent
                if lateral[1]<0:lateral=-lateral
                xyz=center-depth*axis;row=dict(index=number,rim=name,target_mm=(xyz*1000).round(3).tolist(),tilt_deg=tilt,skew_deg=skew,depth_mm=depth*1000,static_pass=False)
                try:
                    q=planner.solve(xyz,lateral,math.radians(tilt),closed,start)
                    row['closed_joint_deg']=np.rad2deg(q).round(5).tolist();row.update(assess(q));row['static_pass']=static_gate(row)
                    if row['static_pass']:
                        qo=planner.solve(xyz,lateral,math.radians(tilt),opened,q);o=assess(qo);row['open_joint_deg']=np.rad2deg(qo).round(5).tolist();row['open_check']=o
                        row['static_pass']=o['nonpad_target_contacts']==0 and o['other_arm_contacts']==0 and sum(o['pad_hits'].values())==0 and o['floor_safe']
                        if row['static_pass']:ok.append(row)
                except ValueError as e:row['error']=str(e);row['static_pass']=False
                report['attempts'].append(row)
                if number%8==0 or row['static_pass']:emit('[RIM SEARCH]',dict(attempt=number,ik_solved=sum('closed_joint_deg' in x for x in report['attempts']),both_pads=sum(x.get('both_pads',False) for x in report['attempts']),clean_static=len(ok),last=row));save()
                if len(ok)>=3:break
            if number>=a.max_candidates or len(ok)>=3:break
        report['accepted_static_poses']=ok
        report['status']='CUP_RIM_STATIC_READY' if ok else 'CUP_RIM_STATIC_REVIEW'
    except (Exception,KeyboardInterrupt) as e:report['error']=f'{type(e).__name__}: {e}';emit('[BLOCKED]',report['error'])
    finally:sim.add_scene_objects=original;sim.FIXED_POSES=old;save()
    emit('[RESULT]',dict(status=report['status'],target=a.target,legacy_rim_count=report.get('legacy_rim_count'),attempts=len(report['attempts']),ik_solved=sum('closed_joint_deg' in r for r in report['attempts']),both_pad_poses=sum(r.get('both_pads',False) for r in report['attempts']),wall_pinch_poses=sum(r.get('wall_pinch',False) for r in report['attempts']),accepted_static_poses=len(report.get('accepted_static_poses',[])),motion_authorized=False,hardware_motion_authorized=False,error=report.get('error')));print('[SAVED]',out,flush=True)
    return 0 if report['status']=='CUP_RIM_STATIC_READY' else 1

