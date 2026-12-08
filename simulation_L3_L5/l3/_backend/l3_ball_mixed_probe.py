"""Mixed pingpong inspection: wrist RGB-D -> observed-centre virtual close-up -> matched depth comparison.
No robot motion, no VLM, no ground-truth object identity used for selection.
The fixture keeps spherical collision geometry even for the visually dented ball.
"""
import argparse
import copy
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from queue import Empty
import numpy as np
import cv2
from l3_ball_depth_probe import compare_depth, self_test as depth_self_test
from l3_defect_variants_preview import dented_ball
from l3_quality_probe import raw_decode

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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true');p.add_argument('--swap',action='store_true')
    p.add_argument('--command',default='불량 탁구공 한 개를 오른쪽 박스로 옮겨줘')
    p.add_argument('--reference',type=Path,default=BASE/'ball_depth_runs/20261126_125534_594887/reference')
    args=p.parse_args()
    if args.self_test:self_test();return 0
    intent=parse_command(args.command)
    if intent is None:p.error('Only a single defective pingpong ball and left/right box supported')
    intent['class']=intent.pop('class_name')
    ref,refbox=load_reference(args.reference)
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import mujoco
    import dofbot_sim as sim, scene_objects as scene
    from vision import YoloSensor,locate_on_mat
    from camera_pose import fit_pose
    out=BASE/'ball_mixed_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(scope='two-ball fixture; stationary wrist RGB-D and observation-directed virtual close-up; visible depth only; no robot motion',intent=intent,status='BLOCKED',motion_authorized=False,hardware_motion_authorized=False,evaluation_layout_only={'swap':args.swap},reference=str(args.reference))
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
            metrics,diff=compare_depth(ref,d,refbox,b['bbox'] if b else None)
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
    sim.run_simulation=run;sys.argv=[sys.argv[0]]
    try:sim.main()
    except Exception as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
    finally:
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');emit('[RESULT]',{k:v for k,v in report.items() if k not in ('objects','raw_boxes')});print('[SAVED]',out,flush=True)
    return int(report['status']=='BLOCKED')

