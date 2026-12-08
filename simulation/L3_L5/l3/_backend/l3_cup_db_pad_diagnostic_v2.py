"""Read-only MuJoCo diagnostic after restoring legacy workcell cup collision masks.
Replays recorded joint poses on a settled clone, not a path. No YOLO, VLM,
LLM, hardware, motion on the viewer state, or forced grip confirmation.
"""
import argparse, inspect, json, math, sys
from datetime import datetime
from pathlib import Path

BASE=Path(__file__).resolve().parent
# Representative distinct final joint poses from the failed 20261127 run.
POSES=[(13.569,74.148,.001,80.492,12.288,29.),
       (13.502,43.921,67.002,33.37,11.012,29.),
       (13.571,75.099,-.012,80.127,12.347,33.),
       (13.502,44.185,69.178,30.931,11.012,33.),
       (13.564,72.842,-.003,80.636,12.164,20.),
       (13.502,44.391,62.167,37.735,11.012,20.),
       (13.561,72.475,.003,80.413,12.1,15.),
       (13.503,45.088,59.548,39.658,11.013,15.)]

def mask_compatible(a,b,c,d):
    return bool((int(a)&int(d)) or (int(c)&int(b)))

def restore_masks(world):
    """Only restore the original workcell object mask on collision geoms."""
    for n in ('paper_cup','paper_cup_b'):
        body=world.find(f"body[@name='{n}']")
        if body is None:raise ValueError('Missing cup body: '+n)
        geoms=body.findall('geom')
        active=[g for g in geoms if g.get('group')=='5']
        visual=[g for g in geoms if g.get('group')=='0']
        if len(geoms)!=362 or len(active)!=360 or len(visual)!=2:
            raise ValueError('Unexpected cup geometry layout')
        if any((g.get('contype'),g.get('conaffinity'))!=('1','1') for g in active):
            raise ValueError('Unexpected V1 collision masks; review builder version')
        if any((g.get('contype'),g.get('conaffinity'))!=('0','0') for g in visual):
            raise ValueError('Visual geom collision must be disabled')
        for g in active:g.set('contype','4');g.set('conaffinity','7')

def corrected_build(original,assets,world,top,src,parts):
    import l3_cup_db_workcell_physics_v1 as physics
    physics.build_pair(original,assets,world,top,src,parts)
    restore_masks(world)

def validate_masks(model):
    pads=[model.geom(n).id for n in ('R_grip_pad','L_grip_pad')]
    result=[]
    for n in ('paper_cup','paper_cup_b'):
        bid=model.body(n).id
        ids=[i for i in range(model.ngeom) if int(model.geom_bodyid[i])==bid]
        active=[i for i in ids if int(model.geom_group[i])==5]
        visual=[i for i in ids if int(model.geom_group[i])==0]
        if len(ids)!=362 or len(active)!=360 or len(visual)!=2:
            raise ValueError('Compiled cup geom counts changed')
        if any((int(model.geom_contype[i]),int(model.geom_conaffinity[i]))!=(4,7) for i in active):
            raise ValueError('Corrected collision masks not compiled')
        if any(int(model.geom_contype[i]) or int(model.geom_conaffinity[i]) for i in visual):
            raise ValueError('Visual collision accidentally enabled')
        counts={model.geom(i).name:sum(mask_compatible(model.geom_contype[i],model.geom_conaffinity[i],model.geom_contype[j],model.geom_conaffinity[j]) for j in active) for i in pads}
        if any(n!=360 for n in counts.values()):raise ValueError('Pad collision masks incompatible')
        result.append(dict(body=n,collision_masks=[4,7],visual_masks=[0,0],compatible_geoms_by_pad=counts))
    return result

def self_test():
    assert mask_compatible(1,1,1,1)
    assert not mask_compatible(1,1,2,2)
    assert mask_compatible(1,1,2,1)
    assert mask_compatible(4,2,2,0)
    assert not mask_compatible(0,0,1,1)
    assert len(POSES)==len(set(POSES))==8
    assert all(len(q)==6 and all(math.isfinite(v) and abs(v)<=90 for v in q) for q in POSES)
    assert not mask_compatible(1,1,2,4)
    assert mask_compatible(4,7,2,4)
    assert mask_compatible(4,7,1,1)
    import xml.etree.ElementTree as ET
    def fixture():
        w=ET.Element('worldbody')
        for n in ('paper_cup','paper_cup_b'):
            b=ET.SubElement(w,'body',name=n)
            for i in range(360):ET.SubElement(b,'geom',group='5',contype='1',conaffinity='1',name=f'{n}_{i}')
            for i in range(2):ET.SubElement(b,'geom',group='0',contype='0',conaffinity='0',name=f'{n}_visual_{i}')
        return w
    w=fixture();restore_masks(w)
    assert sum((g.get('contype'),g.get('conaffinity'))==('4','7') for g in w.iter('geom'))==720
    assert sum((g.get('contype'),g.get('conaffinity'))==('0','0') for g in w.iter('geom'))==4
    for group in ('0','5'):
        w=fixture();g=next(g for g in w[0].findall('geom') if g.get('group')==group);g.set('contype','2')
        try:restore_masks(w)
        except ValueError:pass
        else:raise AssertionError('Unexpected mask accepted')
    print('[SELF TEST] 14 mask/XML checks passed; no MuJoCo or motion')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return 0
    import numpy as np, mujoco
    import l3_cup_db_workcell_physics_v1 as physics
    import l3_cup_db_collision_probe_v1 as collision
    import l3_cup_db_grasp_preview_v1 as grasp
    sys.path.insert(0,str(BASE.parents[1]))
    import dofbot_sim as sim
    from object_pick import ObjectPlanner,both_pads_touch
    from queue import Empty
    src=BASE/'cup_db_preview_v3_runs';parts={k:collision.pieces(src,k)[0] for k in ('normal','defect')}
    out=BASE/'cup_db_pad_diagnostic_v2_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(status='BLOCKED',scope='static replay of 8 recorded grip poses on gravity-settled clone; no path or grasp certification',motion_authorized=False,hardware_motion_authorized=False,simulation_motion_started=False)
    def emit(tag,data):print(tag,json.dumps(data,ensure_ascii=False),flush=True)
    original=sim.add_scene_objects;old=(sim.FIXED_POSES,sim.run_simulation,sys.argv[:])
    def wrapped(assets,world,top,selection):
        original(assets,world,top,selection)
        body=world.find("body[@name='paper_cup']")
        if body is None:raise ValueError('Original cup missing')
        rows=[dict(g.attrib) for g in body.findall('geom')];report['old_cup_xml_geoms']=rows
        # Save all original names and attributes; print only concise unique collision configuration.
        groups=sorted({(g.get('class','<default>'),g.get('contype','<default>'),g.get('conaffinity','<default>')) for g in rows})
        emit('[LEGACY CUP MASK XML]',dict(count=len(rows),class_type_affinity=groups,examples=rows[:3]))
    def build(assets,world,top,selection):corrected_build(wrapped,assets,world,top,src,parts)
    def run(model,data,arm,safety,viewer,commands):
        def live():
            if not viewer.is_running():raise RuntimeError('Viewer closed')
            while True:
                try:c=commands.get_nowait()
                except Empty:break
                if c is None or isinstance(c,str) and c in ('quit','reset'):raise RuntimeError('User stopped')
        report['compiled_mask_validation']=validate_masks(model);emit('[CORRECTED MASKS]',report['compiled_mask_validation'])
        settled=grasp.settle_clone(model,data,arm,live,report,emit)
        planner=ObjectPlanner(model,arm,safety);bid=model.body('paper_cup').id
        def name(i):return model.geom(int(i)).name or f'geom_{i}'
        def attrs(i):return dict(id=int(i),name=name(i),body=model.body(int(model.geom_bodyid[i])).name,contype=int(model.geom_contype[i]),conaffinity=int(model.geom_conaffinity[i]),group=int(model.geom_group[i]))
        target=[int(i) for i in np.flatnonzero(model.geom_bodyid==bid) if model.geom_contype[i] or model.geom_conaffinity[i]]
        arm_ids=[i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in planner.arm_bodies]
        # Pad discovery is diagnostic only. Original helper remains authoritative.
        pad_ids=[i for i in arm_ids if 'pad' in (name(i)+' '+model.body(int(model.geom_bodyid[i])).name).lower()]
        if not pad_ids:pad_ids=[i for i in arm_ids if any(k in (name(i)+' '+model.body(int(model.geom_bodyid[i])).name).lower() for k in ('finger','jaw','grip'))]
        report['pad_candidates']=[attrs(i) for i in pad_ids];report['arm_geoms']=[attrs(i) for i in arm_ids];report['target_masks']=sorted({(int(model.geom_contype[i]),int(model.geom_conaffinity[i])) for i in target})
        try:report['helper_source']=inspect.getsource(both_pads_touch)
        except (OSError,TypeError):report['helper_source']='unavailable'
        (out/'both_pads_touch.txt').write_text(report['helper_source'],encoding='utf-8')
        # Save local L2 implementation for diagnosing candidate generation, with no modifications.
        try:(out/'object_pick_source.txt').write_text(inspect.getsource(sys.modules['object_pick']),encoding='utf-8')
        except (OSError,TypeError):pass
        emit('[CONTACT HELPER]',report['helper_source'])
        if not pad_ids:emit('[ARM GEOMS]',report['arm_geoms'])
        masks=[]
        for i in pad_ids:
            n=sum(mask_compatible(model.geom_contype[i],model.geom_conaffinity[i],model.geom_contype[j],model.geom_conaffinity[j]) for j in target)
            masks.append(dict(**attrs(i),compatible_cup_geoms=n,total_cup_geoms=len(target)))
        report['pad_mask_check']=masks;emit('[PAD MASK CHECK]',dict(cup_masks=report['target_masks'],pads=masks))
        trial=mujoco.MjData(model);spec=mujoco.mjtState.mjSTATE_INTEGRATION;buf=np.empty(mujoco.mj_stateSize(model,spec));mujoco.mj_getState(model,settled,buf,spec)
        report['pose_trials']=[];distance_fn=getattr(mujoco,'mj_geomDistance',None)
        for idx,angles in enumerate(POSES,1):
            live();q=np.deg2rad(angles)
            if np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8):
                emit('[POSE SKIP]',dict(index=idx,reason='Joint limits'));continue
            mujoco.mj_setState(model,trial,buf,spec);arm.set_pose(trial,q,np.zeros_like(q));mujoco.mj_forward(model,trial)
            contacts=[]
            for c in trial.contact:
                g,h=int(c.geom1),int(c.geom2)
                if g in target and h in arm_ids:cup,robot=g,h
                elif h in target and g in arm_ids:cup,robot=h,g
                else:continue
                contacts.append(dict(cup=name(cup),robot=name(robot),dist_mm=float(c.dist)*1000,active=int(c.efc_address)>=0))
            gaps=[]
            for i in pad_ids:
                closest=None;error=None
                if distance_fn is not None:
                    for j in target:
                        try:
                            dist=float(distance_fn(model,trial,i,j,.15,np.zeros(6)))
                            if math.isfinite(dist) and dist<.15 and (closest is None or dist<closest[0]):closest=(dist,j)
                        except Exception as e:error=f'{type(e).__name__}: {e}';break
                r=dict(pad=name(i),nearest_gap_mm=round(closest[0]*1000,4) if closest else None,nearest_cup_geom=name(closest[1]) if closest else None,active_contacts=sum(c['active'] and c['robot']==name(i) for c in contacts))
                if error:r['distance_error']=error
                gaps.append(r)
            row=dict(index=idx,joint_deg=list(angles),cup_xyz_mm=(trial.xpos[bid]*1000).round(4).tolist(),both_pads_helper=bool(both_pads_touch(model,trial,bid)),arm_cup_contact_count=len(contacts),contacts=contacts,pad_gaps=gaps)
            report['pose_trials'].append(row);emit('[STATIC CONTACT]',row)
            (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        report['both_pad_pose_indices']=[r['index'] for r in report['pose_trials'] if r['both_pads_helper']]
        report['status']='CUP_PAD_MASK_CONTACT_READY' if len(report['pose_trials'])==8 and report['both_pad_pose_indices'] else 'CUP_PAD_MASK_CONTACT_REVIEW'
        report['distance_api_available']=distance_fn is not None
        emit('[CONTACT SUMMARY]',dict(both_pad_pose_indices=report['both_pad_pose_indices'],scope='static contact only; no grip or lift certification'))
    try:
        sim.add_scene_objects=build;sim.FIXED_POSES={'paper_cup':(.225,.055,20),'paper_cup_b':(.225,-.055,20)};sim.run_simulation=run;sys.argv=[old[2][0]];sim.main()
    except (Exception,KeyboardInterrupt) as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
    finally:
        sim.add_scene_objects=original;sim.FIXED_POSES,sim.run_simulation,sys.argv=old
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        emit('[RESULT]',dict(status=report['status'],pose_trials=len(report.get('pose_trials',[])),pad_candidates=len(report.get('pad_candidates',[])),distance_api_available=report.get('distance_api_available'),motion_authorized=False,hardware_motion_authorized=False,error=report.get('error')));print('[SAVED]',out,flush=True)
    return 0 if report['status']=='CUP_PAD_MASK_CONTACT_READY' else 1

