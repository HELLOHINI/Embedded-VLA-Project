"""V3 cup workcell collision integration; cloned-state settling only, no arm motion.
Uses the already tested V3 visual builder and convex-piece generator unchanged.
No Ollama, no YOLO, no hardware, no grasp or weld activation.
"""
import argparse, json, math, sys
from pathlib import Path
from datetime import datetime
import xml.etree.ElementTree as ET
import numpy as np
import l3_cup_db_collision_probe_v1 as collision
import l3_cup_db_workcell_probe_v3 as visual

BASE=Path(__file__).resolve().parent
KINDS={'paper_cup':'defect','paper_cup_b':'normal'}

def emit(tag,data):print(tag,json.dumps(data,ensure_ascii=False),flush=True)

def build_pair(original,assets,world,top,src,parts):
    visual.build_pair(original,assets,world,top,src)
    for name,kind in KINDS.items():
        body=world.find(f"body[@name='{name}']")
        if body is None:raise ValueError('Missing cup body: '+name)
        collision.add_collision(assets,body,parts[kind],name)
        geoms=body.findall('geom')
        active=[g for g in geoms if g.get('contype')!='0' or g.get('conaffinity')!='0']
        visible=[g for g in geoms if g.get('group')=='0']
        if len(active)!=360 or len(visible)!=2 or any(g.get('group')!='5' for g in active):raise ValueError('Unexpected visual/contact geometry counts')
        if any(g.get('contype')!='0' or g.get('conaffinity')!='0' for g in visible):raise ValueError('Visual mesh has active collision')
        if len(body.findall('inertial'))!=1:raise ValueError('Missing unique cup inertia')

def gate(r):
    return bool(r['finite'] and r['support_contacts']>0 and r['unexpected_contacts']==0 and r['xy_drift_mm']<3 and r['tilt_deg']<3 and abs(r['base_offset_mm'])<3 and r['speed_mm_s']<5 and r['angular_speed_rad_s']<.2 and abs(r['mass_g']-3)<.001 and r['collision_geoms']==360 and r['visual_geoms']==2 and r['weld_active'] is False)

def self_test(src,parts):
    def fake(assets,world,top,selection):
        b=ET.SubElement(world,'body',name='paper_cup');ET.SubElement(b,'freejoint',name='paper_cup_free');ET.SubElement(b,'geom',name='paper_cup_old_proxy',mass='.01')
    a=ET.Element('asset');w=ET.Element('worldbody');build_pair(fake,a,w,0,src,parts)
    assert len(w.findall('body'))==2
    assert all(len(b.findall('geom'))==362 and len(b.findall('inertial'))==1 for b in w)
    assert len({e.get('name') for e in a.findall('mesh')})==724
    r=dict(finite=True,support_contacts=1,unexpected_contacts=0,xy_drift_mm=0.,tilt_deg=0.,base_offset_mm=0.,speed_mm_s=0.,angular_speed_rad_s=0.,mass_g=3.,collision_geoms=360,visual_geoms=2,weld_active=False)
    assert gate(r)
    for k,v in [('finite',False),('support_contacts',0),('unexpected_contacts',1),('xy_drift_mm',3),('tilt_deg',3),('base_offset_mm',-3),('speed_mm_s',5),('angular_speed_rad_s',.2),('mass_g',4),('collision_geoms',359),('visual_geoms',1),('weld_active',True)]:assert not gate(dict(r,**{k:v})),k
    print('[SELF TEST] 16 XML/settling gate checks passed; real V3 meshes; no MuJoCo or robot',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--swap',action='store_true');p.add_argument('--source',type=Path,default=collision.SOURCE);args=p.parse_args()
    src=args.source.resolve();out=BASE/'cup_db_workcell_physics_v1_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(status='BLOCKED',scope='V3 visual and convex collision meshes in DoFBot workcell; cloned-state gravity only; no grasp, no arm motion, no hardware',swap=args.swap,motion_authorized=False,hardware_motion_authorized=False,simulation_motion_started=False)
    try:
        parts={};report['geometry']=[]
        for kind in KINDS.values():
            parts[kind],stats=collision.pieces(src,kind);report['geometry'].append(stats);emit('[COLLISION GEOMETRY]',stats)
        if args.self_test:self_test(src,parts);report['status']='CUP_WORKCELL_PHYSICS_SELF_TEST_READY'
        else:
            import mujoco
            sys.path.insert(0,str(BASE.parents[1]))
            import dofbot_sim as sim, scene_objects as scene
            from queue import Empty
            original=sim.add_scene_objects;old=(sim.FIXED_POSES,sim.run_simulation,sys.argv[:]);side=-.055 if args.swap else .055
            def build(assets,world,top,selection):build_pair(original,assets,world,top,src,parts)
            def run(model,data,arm,safety,viewer,commands):
                def live():
                    if not viewer.is_running():raise RuntimeError('Viewer closed')
                    while True:
                        try:c=commands.get_nowait()
                        except Empty:break
                        if c is None or isinstance(c,str) and c in ('quit','reset'):raise RuntimeError('User stopped')
                live();paper=model.geom('paper');top=float(paper.pos[2]+paper.size[2]);bids={n:model.body(n).id for n in KINDS};report['mat_top_mm']=top*1000
                trial=mujoco.MjData(model);spec=mujoco.mjtState.mjSTATE_INTEGRATION;buf=np.empty(mujoco.mj_stateSize(model,spec));mujoco.mj_getState(model,data,buf,spec);mujoco.mj_setState(model,trial,buf,spec);mujoco.mj_forward(model,trial)
                pose=trial.qpos[arm.addresses].copy();start={n:trial.body(n).xpos.copy() for n in KINDS}
                def weld(n):
                    return any(bool(trial.eq_active[i]) and int(model.eq_type[i])==int(mujoco.mjtEq.mjEQ_WELD) and bids[n] in (int(model.eq_obj1id[i]),int(model.eq_obj2id[i])) for i in range(model.neq))
                if any(weld(n) for n in KINDS):raise ValueError('Unexpected active cup weld')
                for n in KINDS:
                    ids=np.where(model.geom_bodyid==bids[n])[0];active=[int(i) for i in ids if model.geom_contype[i] or model.geom_conaffinity[i]];vis=[int(i) for i in ids if model.geom_group[i]==0]
                    row=dict(body=n,kind=KINDS[n],collision_geoms=len(active),visual_geoms=len(vis),mass_g=float(model.body_mass[bids[n]])*1000,initial_xyz_mm=(start[n]*1000).round(4).tolist(),weld_active=weld(n));emit('[WORKCELL MODEL]',row)
                    if len(active)!=360 or len(vis)!=2 or any(model.geom_group[i]!=5 for i in active) or abs(row['mass_g']-3)>.001:raise ValueError('Compiled cup geometry mismatch')
                dt=float(model.opt.timestep);steps=math.ceil(1.8/dt)
                if not 1<=steps<=10000:raise ValueError('Unexpected physics timestep')
                for i in range(steps):
                    if i%max(1,round(.15/dt))==0:live()
                    arm.set_pose(trial,pose,np.zeros_like(pose));mujoco.mj_step(model,trial)
                arm.set_pose(trial,pose,np.zeros_like(pose));mujoco.mj_forward(model,trial)
                results=[];report['settling']=results
                for n,bid in bids.items():
                    b=trial.body(n);v=trial.joint(n+'_free').qvel;support=0;unexpected=[]
                    for c in trial.contact:
                        if c.efc_address<0:continue
                        g,h=int(c.geom1),int(c.geom2);u,z=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                        if bid not in (u,z):continue
                        other=h if u==bid else g
                        # Mat contact may be paper itself or static support immediately below it.
                        if other==paper.id or (int(model.geom_bodyid[other])==0 and abs(float(c.pos[2])-top)<.003):support+=1
                        else:unexpected.append(model.geom(other).name or str(other))
                    ids=np.where(model.geom_bodyid==bid)[0];pts=scene.collision_points(model,trial,n,surface_step=.004);pts=np.asarray(pts)
                    if pts.ndim!=2 or pts.shape[1]!=3 or not len(pts) or not np.isfinite(pts).all():raise ValueError('Invalid planner collision surface points')
                    r=dict(body=n,kind=KINDS[n],finite=bool(np.isfinite(trial.qpos).all() and np.isfinite(trial.qvel).all()),position_mm=(b.xpos*1000).round(4).tolist(),xy_drift_mm=float(np.linalg.norm(b.xpos[:2]-start[n][:2])*1000),tilt_deg=math.degrees(math.acos(float(np.clip(b.xmat.reshape(3,3)[2,2],-1,1)))),base_offset_mm=float((pts[:,2].min()-top)*1000),support_contacts=support,unexpected_contacts=len(unexpected),unexpected_geom_names=sorted(set(unexpected)),speed_mm_s=float(np.linalg.norm(v[:3])*1000),angular_speed_rad_s=float(np.linalg.norm(v[3:])),mass_g=float(model.body_mass[bid])*1000,collision_geoms=sum(bool(model.geom_contype[i] or model.geom_conaffinity[i]) for i in ids),visual_geoms=sum(int(model.geom_group[i])==0 for i in ids),weld_active=weld(n),planner_surface_points=len(pts),planner_span_mm=(np.ptp(pts,axis=0)*1000).round(3).tolist())
                    r['pass_test']=gate(r);results.append(r);emit('[WORKCELL SETTLING]',r)
                report['status']='CUP_WORKCELL_PHYSICS_READY' if all(r['pass_test'] for r in results) else 'CUP_WORKCELL_PHYSICS_REVIEW'
            try:
                sim.add_scene_objects=build;sim.FIXED_POSES={'paper_cup':(.225,side,20),'paper_cup_b':(.225,-side,20)};sim.run_simulation=run;sys.argv=[old[2][0]];sim.main()
            finally:sim.add_scene_objects=original;sim.FIXED_POSES,sim.run_simulation,sys.argv=old
    except (Exception,KeyboardInterrupt) as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');emit('[RESULT]',report);print('[SAVED]',out,flush=True)
    return 0 if report['status'].endswith('_READY') else 1

