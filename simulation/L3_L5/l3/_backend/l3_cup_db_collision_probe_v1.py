"""V3 cup collision development: convex wall/rim sectors + bottom, rigid simulation only.
No robot, gripper, hardware or Ollama. Requires numpy, scipy, and MuJoCo for dynamics.
"""
import argparse, json, math
from pathlib import Path
from datetime import datetime
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull

BASE=Path(__file__).resolve().parent
SOURCE=BASE/'cup_db_preview_v3_runs'
N=144; LEVELS=48; RIM_K=12
ANG=4; VERTICAL=6
MASS=.003 # assumed 3 g, not a measured mass

def fmt(a):return ' '.join(f'{float(x):.10g}' for x in np.asarray(a).ravel())

def read_vertices(path):
    v=np.array([[float(x) for x in line.split()[1:4]] for line in path.read_text(encoding='ascii').splitlines() if line.startswith('v ')],float)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all():raise ValueError(f'Invalid mesh {path}')
    return v

def hull(name,points):
    p=np.unique(np.asarray(points,float),axis=0); h=ConvexHull(p)
    if h.volume<=1e-12:raise ValueError(f'Degenerate collision piece: {name}')
    v=p[h.vertices]; index={int(k):i for i,k in enumerate(h.vertices)}; faces=[]
    for face,eq in zip(h.simplices,h.equations):
        a,b,c=p[face]
        if np.dot(np.cross(b-a,c-a),eq[:3])<0:face=face[::-1]
        faces.append([index[int(k)] for k in face])
    if np.max(p@h.equations[:,:3].T+h.equations[:,3])>1e-8:raise ValueError('Hull failed containment')
    return dict(name=name,vertices=v,faces=np.array(faces),volume=float(h.volume))

def pieces(src,kind):
    body=read_vertices(src/(kind+'.obj')); rim=read_vertices(src/(kind+'_rim.obj'))
    count=(LEVELS+1)*N
    if len(body)!=2*count+2 or len(rim)!=N*RIM_K:raise ValueError('Unexpected V3 mesh topology; do not use an altered mesh')
    outer=body[:count].reshape(LEVELS+1,N,3); inner=body[count:2*count].reshape(LEVELS+1,N,3); roll=rim.reshape(N,RIM_K,3)
    if abs(outer[0,:,2]).max()>1e-7 or abs(inner[0,:,2]-.0015).max()>1e-7:raise ValueError('Unexpected V3 base')
    if np.max(np.linalg.norm(outer[:,:,:2]-inner[:,:,:2],axis=2))>.001:raise ValueError('Unexpected V3 wall thickness')
    if abs(body[-2]).max()>1e-7 or np.linalg.norm(body[-1]-[0,0,.0015])>1e-7:raise ValueError('Unexpected V3 base centers')
    parts=[]; clearance=[]
    for i in range(0,N,ANG):
        ids=np.arange(i,i+ANG+1)%N; a=2*np.pi*(i+ANG/2)/N; radial=np.array([np.cos(a),np.sin(a)])
        for j in range(0,LEVELS,VERTICAL):
            pts=np.concatenate([outer[j:j+VERTICAL+1,ids].reshape(-1,3),inner[j:j+VERTICAL+1,ids].reshape(-1,3)])
            p=hull(f'{kind}_wall_{i:03}_{j:02}',pts);parts.append(p);clearance.append(float(np.min(p['vertices'][:,:2]@radial)))
        p=hull(f'{kind}_rim_{i:03}',roll[ids].reshape(-1,3));parts.append(p);clearance.append(float(np.min(p['vertices'][:,:2]@radial)))
        parts.append(hull(f'{kind}_base_{i:03}',np.vstack([outer[0,ids],inner[0,ids],body[-2:]])))
    if min(clearance)<.004:raise ValueError('Collision hull approaches cavity center; review geometry')
    stats=dict(kind=kind,wall_pieces=N//ANG*(LEVELS//VERTICAL),rim_pieces=N//ANG,base_pieces=N//ANG,total_pieces=len(parts),axis_clearance_lower_bound_mm=round(min(clearance)*1000,3),total_convex_volume_mm3=round(sum(p['volume'] for p in parts)*1e9,3),assumed_mass_g=MASS*1000)
    return parts,stats

def add_collision(assets,body,parts,prefix,*,group='5'):
    # Replace hidden old proxies only; never use the entire hollow cup as one convex hull.
    for g in list(body.findall('geom')):
        if g.get('group')=='5':body.remove(g)
    if body.find('inertial') is not None:body.remove(body.find('inertial'))
    # Approximate rigid-body inertia; not a validated paper/material model.
    ET.SubElement(body,'inertial',pos='0 0 .038',mass=str(MASS),diaginertia='2.8e-6 2.8e-6 2.9e-6')
    for p in parts:
        name=prefix+'_'+p['name']
        ET.SubElement(assets,'mesh',name=name,vertex=fmt(p['vertices']),face=' '.join(str(int(i)) for i in p['faces'].ravel()))
        ET.SubElement(body,'geom',name=name,type='mesh',mesh=name,group=group,rgba='.8 .45 .12 .35',mass='0',contype='1',conaffinity='1',friction='.8 .005 .0001',condim='3',margin='0',solref='.012 1')

def build(src,out):
    root=ET.Element('mujoco',model='cup_db_collision_probe');ET.SubElement(root,'compiler',angle='degree',inertiafromgeom='auto')
    ET.SubElement(root,'option',timestep='.001',gravity='0 0 -9.81',iterations='100')
    assets=ET.SubElement(root,'asset');world=ET.SubElement(root,'worldbody')
    ET.SubElement(assets,'texture',name='cup_print',type='2d',file=(src/'cup_print.png').resolve().as_posix());ET.SubElement(assets,'material',name='cup_paper',texture='cup_print',texuniform='false')
    ET.SubElement(world,'geom',name='floor',type='plane',size='.5 .5 .01',friction='.8 .005 .0001',rgba='.6 .6 .6 1')
    stats=[]
    for kind,y in [('normal',.07),('defect',-.07)]:
        parts,s=pieces(src,kind);stats.append(s)
        body=ET.SubElement(world,'body',name=kind,pos=fmt([0,y,.001]));ET.SubElement(body,'freejoint',name=kind+'_free')
        for suffix in ('','_rim'):
            name=kind+suffix+'_visual';ET.SubElement(assets,'mesh',name=name,file=(src/(kind+suffix+'.obj')).resolve().as_posix());attrs=dict(name=name,type='mesh',mesh=name,group='0',mass='0',contype='0',conaffinity='0')
            if suffix:attrs['rgba']='.96 .94 .89 1'
            else:attrs['material']='cup_paper'
            ET.SubElement(body,'geom',**attrs)
        add_collision(assets,body,parts,kind)
    path=out/'collision_scene.xml';ET.ElementTree(root).write(path,encoding='utf-8',xml_declaration=True)
    return path,stats

def dynamics(path):
    import mujoco
    m=mujoco.MjModel.from_xml_path(str(path));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    initial={k:d.body(k).xpos.copy() for k in ('normal','defect')}
    for _ in range(1800):mujoco.mj_step(m,d)
    results=[];floor=m.geom('floor').id
    for k in ('normal','defect'):
        b=d.body(k);bid=m.body(k).id;pos=b.xpos.copy();R=b.xmat.reshape(3,3);tilt=math.degrees(math.acos(float(np.clip(R[2,2],-1,1))));vel=d.joint(k+'_free').qvel.copy();contact=0
        for i in range(d.ncon):
            c=d.contact[i];a,z=int(c.geom1),int(c.geom2)
            if a==floor and int(m.geom_bodyid[z])==bid or z==floor and int(m.geom_bodyid[a])==bid:contact+=1
        drift=float(np.linalg.norm(pos[:2]-initial[k][:2])*1000);speed=float(np.linalg.norm(vel[:3])*1000);angular=float(np.linalg.norm(vel[3:]))
        ok=bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and contact>0 and drift<3 and tilt<3 and abs(pos[2])<.003 and speed<5 and angular<.2)
        results.append(dict(kind=k,pass_test=ok,position_mm=(1000*pos).round(4).tolist(),xy_drift_mm=round(drift,4),tilt_deg=round(tilt,4),floor_contacts=contact,speed_mm_s=round(speed,4),angular_speed_rad_s=round(angular,4),mass_g=round(float(m.body_mass[bid])*1000,5)))
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true',help='geometry generation only, no MuJoCo');p.add_argument('--source',type=Path,default=SOURCE);a=p.parse_args()
    out=BASE/'cup_db_collision_probe_v1_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(status='BLOCKED',scope='V3 convex sector geometry; rigid approximate material; isolated gravity settling; no robot or hardware',motion_authorized=False,hardware_motion_authorized=False)
    try:
        path,stats=build(a.source,out);report['geometry']=stats
        for s in stats:print('[COLLISION GEOMETRY]',json.dumps(s),flush=True)
        if a.self_test:report['status']='CUP_COLLISION_GEOMETRY_READY'
        else:
            result=dynamics(path);report['settling']=result
            for r in result:print('[SETTLING]',json.dumps(r),flush=True)
            report['status']='CUP_COLLISION_SETTLE_READY' if all(r['pass_test'] for r in result) else 'CUP_COLLISION_SETTLE_REVIEW'
    except Exception as e:report['error']=f'{type(e).__name__}: {e}';print('[BLOCKED]',report['error'],flush=True)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('[RESULT]',json.dumps(report,ensure_ascii=False),flush=True);print('[SAVED]',out,flush=True)
    return 0 if report['status'].endswith('_READY') else 1

