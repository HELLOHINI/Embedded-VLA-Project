"""Pink paint DB-based cube visual-only preview. No robot commands, no network, no file edits to V5."""
import argparse, json, sys, datetime
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import cv2
BASE=Path(__file__).resolve().parent
ASSETS=BASE/'l3_cube_pink_assets'
# Pink paint DB: two adjacent faces from one frame; remaining side assignment approximate.
FACES=[('top',(0,0,1),(1,0,0),(0,1,0),'pink_top'),
       ('front',(0,-1,0),(1,0,0),(0,0,1),'pink_front'),
       ('right',(1,0,0),(0,1,0),(0,0,1),'pink_right'),
       ('back',(0,1,0),(-1,0,0),(0,0,1),'pink_back'),
       ('left',(-1,0,0),(0,-1,0),(0,0,1),'pink_left'),
       ('bottom',(0,0,-1),(1,0,0),(0,-1,0),'wood_bottom')]

def num(a): return ' '.join(f'{float(x):.9g}' for x in a)

def add_panels(assets, body, center, half, folder):
    center=np.asarray(center); half=np.asarray(half)
    for name,nn,uu,vv,texture in FACES:
        n,u,v=map(np.asarray,(nn,uu,vv)); assert np.all(np.cross(u,v)==n)
        a,b,c=abs(u)@half,abs(v)@half,abs(n)@half
        # Panels are only 0.05 mm thick; 0.12 mm beyond the original face.
        # Their mass and collision masks are zero. Never modify original geoms.
        mid=center+n*(c+.00012); vertices=[]
        for depth in (-.000025,.000025):
            for x,y in ((-1,-1),(1,-1),(1,1),(-1,1)):
                vertices.append(mid+x*a*u+y*b*v+depth*n)
        faces=[(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
        prefix='pink_cube_'+name; obj=folder/(prefix+'.obj')
        lines=['v '+num(p) for p in vertices]+['vt 0 0','vt 1 0','vt 1 1','vt 0 1']
        lines+=['f '+' '.join(f'{i+1}/{i%4+1}' for i in f) for f in faces]
        obj.write_text('\n'.join(lines)+'\n',encoding='ascii')
        path=ASSETS/(texture+'.png')
        if not path.is_file(): raise FileNotFoundError(path)
        ET.SubElement(assets,'texture',name=prefix+'_tex',type='2d',file=path.as_posix())
        ET.SubElement(assets,'material',name=prefix+'_mat',texture=prefix+'_tex',specular='0.03',shininess='0.10')
        ET.SubElement(assets,'mesh',name=prefix+'_mesh',file=obj.as_posix())
        ET.SubElement(body,'geom',name=prefix,type='mesh',mesh=prefix+'_mesh',material=prefix+'_mat',rgba='1 1 1 1',mass='0',contype='0',conaffinity='0',group='2')

def capture(mj,model,data,renderer,lookat,out):
    for name,az,el in [('top',90,-89),('front',90,-18),('right',180,-18),('back',-90,-18),('left',0,-18),('oblique',135,-35),('opposite',-45,-35)]:
        cam=mj.MjvCamera(); cam.type=mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:]=lookat; cam.distance=.095; cam.azimuth=az; cam.elevation=el
        renderer.update_scene(data,camera=cam); rgb=renderer.render().copy()
        ok,buf=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok: raise RuntimeError('PNG encoding failed')
        (out/(name+'.png')).write_bytes(buf.tobytes())
        print('[IMAGE]',out/(name+'.png'),flush=True)

def standalone(mj,out):
    xml=ET.Element('mujoco',model='db_cube_visual_only')
    ET.SubElement(xml,'compiler',angle='degree')
    visual=ET.SubElement(xml,'visual')
    ET.SubElement(visual,'headlight',active='1',ambient='.30 .30 .30',diffuse='.35 .35 .35',specular='.0 .0 .0')
    assets=ET.SubElement(xml,'asset'); world=ET.SubElement(xml,'worldbody')
    ET.SubElement(world,'light',pos='0 -0.15 0.25',dir='0 .15 -.25',directional='true',diffuse='.55 .55 .55',ambient='.12 .12 .12',castshadow='false')
    ET.SubElement(world,'light',pos='.15 .15 .2',dir='-.15 -.15 -.2',directional='true',diffuse='.45 .45 .45',ambient='.10 .10 .10',castshadow='false')
    ET.SubElement(world,'geom',type='plane',size='.2 .2 .01',rgba='.83 .83 .83 1')
    body=ET.SubElement(world,'body',name='wood_cube',pos='0 0 .015')
    ET.SubElement(body,'geom',name='wood_cube',type='box',size='.015 .015 .015',rgba='.55 .35 .18 1',mass='.018')
    add_panels(assets,body,[0,0,0],[.015]*3,out)
    model=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode')); data=mj.MjData(model); mj.mj_forward(model,data)
    with mj.Renderer(model,height=480,width=640) as renderer: capture(mj,model,data,renderer,[0,0,.015],out)

def project(mj,out):
    root=BASE.parents[1]
    if not (root/'dofbot_sim.py').is_file(): raise FileNotFoundError(root/'dofbot_sim.py')
    sys.path.insert(0,str(root)); import dofbot_sim as sim
    original=sim.add_scene_objects; original_run=sim.run_simulation; found=[]
    def build(assets,world,top,selection):
        original(assets,world,top,selection)
        body=world.find("body[@name='wood_cube']")
        if body is None: raise RuntimeError('wood_cube body missing; select the standard all-object scene')
        candidates=[]
        for g in body.findall('geom'):
            if g.get('type','sphere')!='box': continue
            size=np.fromstring(g.get('size',''),sep=' ')
            if size.shape==(3,) and np.allclose(size,.015,atol=.001) and (g.get('contype','1')!='0' or g.get('conaffinity','1')!='0'): candidates.append((g,size))
        if len(candidates)!=1: raise RuntimeError(f'Expected one 30mm cube collision box, found {len(candidates)}. No edits made.')
        g,half=candidates[0]; center=np.fromstring(g.get('pos','0 0 0'),sep=' ')
        if any(k in g.attrib for k in ('euler','axisangle','xyaxes','zaxis')) or ('quat' in g.attrib and not np.allclose(np.fromstring(g.get('quat'),sep=' '),[1,0,0,0])): raise RuntimeError('Rotated cube collision geom; inspect source before proceeding')
        before=ET.tostring(g); add_panels(assets,body,center,half,out); assert before==ET.tostring(g)
        found.append((center.copy(),g.get('name')))
    def render_only(model,data,arm,safety,viewer,commands):
        if not found: raise RuntimeError('No DB panels added')
        center,_=found[-1]; body=data.body('wood_cube'); lookat=body.xpos.copy()+body.xmat.reshape(3,3)@center
        capture(mj,model,data,viewer.renderer,lookat,out)
        print('[PREVIEW] Capture complete; no arm movement requested.',flush=True)
    try:
        sim.add_scene_objects=build; sim.run_simulation=render_only; sys.argv=[sys.argv[0]]; sim.main()
    finally:
        sim.add_scene_objects=original; sim.run_simulation=original_run
    if not (out/'oblique.png').exists(): raise RuntimeError('Project preview did not capture images')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--project',action='store_true'); args=p.parse_args()
    import mujoco as mj
    out=BASE/'l3_cube_db_preview_v3_runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    print('[OUTPUT]',out,flush=True)
    (project if args.project else standalone)(mj,out)
    print('[DONE]',out,flush=True)
