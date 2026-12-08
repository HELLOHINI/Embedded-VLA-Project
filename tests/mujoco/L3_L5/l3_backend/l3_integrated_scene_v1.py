"""L3 integrated scene inspection, simulation only. Five defects + one normal bottle.
No motion, no VLM calls, no ground truth used for classification. Fixture IDs are for construction only.
"""
import argparse
import copy
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from l3_defect_variants_preview import dented_ball, deform_cup_ring, remove_bottle_parts
from l3_cube_mixed_probe import texture_bytes
from l3_quality_probe import raw_decode

BASE = Path(__file__).resolve().parent
EXPECTED = {'vita500': 3, 'paper_cup': 1, 'wood_cube': 1, 'pingpong': 1}
LAYOUT = {'vita500':(.255,0.,30), 'vita500_b':(.255,.075,30),
          'vita500_c':(.255,-.075,30), 'paper_cup':(.170,-.075,20),
          'wood_cube':(.170,0.,0), 'pingpong':(.170,.075,0)}


def clone_bottle(body, name):
    duplicate = copy.deepcopy(body)
    for elem in duplicate.iter():
        old = elem.get('name')
        if old:
            if not old.startswith('vita500'):
                raise ValueError('Unexpected original bottle name: '+old)
            elem.set('name', name+old[len('vita500'):])
    return duplicate


def build_scene(scene, original, assets, world, top, texture):
    # Add original assets once, avoid duplicate shared materials.
    original(assets, world, top, 'all')
    for name in ('eraser','battery'):
        world.remove(world.find(f"body[@name='{name}']"))
    first = world.find("body[@name='vita500']")
    second, third = (clone_bottle(first,n) for n in ('vita500_b','vita500_c'))
    world.extend([second, third])
    remove_bottle_parts(first,'no_cap')
    removed = [g for g in third.findall('geom') if g.get('name','').startswith('vita500_c_label')]
    if not removed: raise ValueError('Bottle label geometry missing')
    for g in removed: third.remove(g)
    cup = world.find("body[@name='paper_cup']")
    for g in list(cup.findall('geom')): cup.remove(g)
    ring = scene._ring
    try:
        scene._ring = lambda r,h,n: deform_cup_ring(ring,r,h,n)
        scene._cup(assets,cup,'mixed_cup')
    finally:
        scene._ring = ring
    cube = world.find("body[@name='wood_cube']")
    ET.SubElement(assets,'texture',name='mixed_cube_p13',type='2d',file=texture.as_posix())
    ET.SubElement(assets,'material',name='mixed_cube_p13',texture='mixed_cube_p13',specular='0.03')
    scene._box_print(assets,cube,'mixed_cube_skin',(.01506,.015,.01506),tuple((i,'mixed_cube_p13') for i in range(4)))
    dented_ball(scene,assets,world.find("body[@name='pingpong']"))


def components(depth,pos,rot,fovy,paper,size):
    h,w=depth.shape
    f=.5*h/np.tan(np.deg2rad(fovy/2)); yy,xx=np.ogrid[:h,:w]
    u=(xx+.5-w/2)/f; v=(h/2-yy-.5)/f
    world=np.stack([(r[0]*u+r[1]*v-r[2])*depth+t for r,t in zip(np.asarray(rot).reshape(3,3),pos)],axis=-1)
    above=world[:,:,2]-paper[2]-size[2]
    mask=np.isfinite(depth)&(depth>0)&(above>.003)&(above<.135)
    for i in range(2): mask &= np.abs(world[:,:,i]-paper[i])<=size[i]+.003
    return component_rows(world,mask,above)


def component_rows(world,mask,above):
    h,w=mask.shape
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    rows=[]
    for k in range(1,n):
        x,y,bw,bh,count=map(int,stats[k])
        if count<180: continue
        pts=world[labels==k]; low,high=np.percentile(pts,(1,99),axis=0)
        rows.append(dict(bbox_xyxy=[x,y,x+bw,y+bh],depth_pixels=count,
                         clipped=min(x,y,w-x-bw,h-y-bh)<=2,
                         height_mm=round(float(np.percentile(above[labels==k],99))*1000,3),
                         xy_span_mm=((high-low)[:2]*1000).round(3).tolist(),
                         observed_center_xy_mm=((low+high)[:2]*500).round(3).tolist(),
                         class_verified=False,quality='UNKNOWN',motion_authorized=False))
    rows.sort(key=lambda r:(r['bbox_xyxy'][0],r['bbox_xyxy'][1]))
    for i,r in enumerate(rows,1):r['object_id']=f'obj_{i:02d}'
    return rows


def intersect(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def matching(boxes,region):
    # YOLO may cover only the cap, so compare overlap with detection area.
    out=[]
    for b in boxes:
        x,y,X,Y=b['bbox']; area=(X-x)*(Y-y)
        if area<=0 or b['confidence']<.5 or b['name'] not in EXPECTED: continue
        if intersect(b['bbox'],region)/area>=.65:out.append(b)
    return out


def decide_class(full,crop):
    # Disagreement is not resolved using expected fixture classes.
    names={b['name'] for b in full+crop}
    if len(names)!=1: return None
    return max(full+crop,key=lambda b:b['confidence'])


def summary(rows):
    counts=Counter(r['class'] for r in rows if r.get('class_verified'))
    ok=len(rows)==sum(EXPECTED.values()) and dict(counts)==EXPECTED and all(r.get('surface_xyz_mm') is not None for r in rows)
    return dict(status='MIXED_OBSERVATION_READY' if ok else 'NEEDS_REOBSERVATION',
                verified_counts=dict(counts),depth_candidate_count=len(rows),
                expected_fixture_counts=EXPECTED, motion_authorized=False,hardware_motion_authorized=False)


def self_test():
    root=ET.Element('body',name='vita500'); ET.SubElement(root,'freejoint',name='vita500_free'); ET.SubElement(root,'geom',name='vita500_label_print',mesh='vita500_label_print')
    b=clone_bottle(root,'vita500_c'); assert b.get('name')=='vita500_c' and b[0].get('name')=='vita500_c_free' and b[1].get('mesh')=='vita500_label_print'
    assert root.get('name')=='vita500'
    box=dict(name='vita500',confidence=.8,bbox=[20,20,40,40]); other=dict(name='wood_cube',confidence=.9,bbox=[20,20,40,40]); region=[10,10,60,80]
    assert matching([box],region)==[box]; assert not matching([box],[70,70,90,90]); assert not matching([dict(box,confidence=.3)],region)
    assert decide_class([box],[other]) is None; assert decide_class([],[box])==box; assert decide_class([],[]) is None
    mask=np.zeros((100,120),bool); world=np.zeros((100,120,3)); above=np.zeros((100,120)); mask[20:40,10:30]=True;mask[50:70,80:100]=True;above[mask]=.03
    assert len(component_rows(world,mask,above))==2
    rows=[dict(class_verified=True,**{'class':c},surface_xyz_mm=[1,2,3]) for c,n in EXPECTED.items() for _ in range(n)]
    assert summary(rows)['status']=='MIXED_OBSERVATION_READY'; assert summary(rows[:-1])['status']=='NEEDS_REOBSERVATION'; assert summary([dict(r,surface_xyz_mm=None) for r in rows])['status']=='NEEDS_REOBSERVATION'
    print('12 combined-scene helper assertions passed; no motion or network')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:self_test();return 0
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim, scene_objects as scene, mujoco
    from vision import YoloSensor,locate_on_mat
    out=BASE/'l3_integrated_scene_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(scope='Six-object read-only fixture; no defect verdicts; no motion',status='BLOCKED',motion_authorized=False,hardware_motion_authorized=False)
    def emit(tag,v):print(tag,json.dumps(v,ensure_ascii=False),flush=True)
    def save(name,rgb):
        ok,encoded=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('PNG encoding failed')
        (out/name).write_bytes(encoded.tobytes())
    original=sim.add_scene_objects
    with tempfile.TemporaryDirectory() as tmp:
        texture=Path(tmp)/'cube.png';texture.write_bytes(texture_bytes())
        sim.add_scene_objects=lambda assets,world,top,selection:build_scene(scene,original,assets,world,top,texture)
        sim.FIXED_POSES=dict(LAYOUT)
        def run(model,data,arm,safety,viewer,commands):
            sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
            sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
            rgb,depth,pos,rot,fovy,paper,size,_=viewer._capture_rgbd();h,w=rgb.shape[:2]
            save('wrist.png',rgb);np.save(out/'wrist_depth.npy',depth)
            boxes=sensor.detect(rgb)['boxes'];report['raw_wrist_yolo']=boxes;emit('[YOLO FULL]',boxes)
            rows=components(depth,pos,rot,fovy,paper,size);report['objects']=rows;overlay=rgb.copy()
            for r in rows:
                x,y,X,Y=r['bbox_xyxy'];r['class']=None
                # Do not certify crops that overlap another depth component.
                pad=max(3,round(.08*max(X-x,Y-y)));a,b,A,B=max(0,x-pad),max(0,y-pad),min(w,X+pad),min(h,Y+pad)
                r['crop_xyxy']=[a,b,A,B]
                if r['clipped'] or any(q is not r and intersect([a,b,A,B],q['bbox_xyxy']) for q in rows):
                    r['reason']='clipped or overlapping component'
                else:
                    crop=rgb[b:B,a:A];save(r['object_id']+'.png',crop)
                    enlarged=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
                    cb=sensor.detect(enlarged)['boxes']
                    cb=[dict(k,bbox=[k['bbox'][0]/3+a,k['bbox'][1]/3+b,k['bbox'][2]/3+a,k['bbox'][3]/3+b]) for k in cb]
                    full=matching(boxes,r['bbox_xyxy']);roi=matching(cb,r['bbox_xyxy']);r.update(full_evidence=full,crop_evidence=roi)
                    chosen=decide_class(full,roi)
                    if chosen:
                        v=locate_on_mat(r['bbox_xyxy'],depth,pos,rot,fovy,paper,size,homography=None)
                        if v is not None and len(v.points)>=100 and np.isfinite(v.points).all():
                            r.update(class_verified=True,confidence=chosen['confidence'],surface_xyz_mm=(1000*v.center).round(3).tolist());r['class']=chosen['name']
                        else:r['reason']='insufficient depth points'
                    else:r['reason']='missing or conflicting class evidence'
                color=(50,220,60) if r['class_verified'] else (255,100,30)
                cv2.rectangle(overlay,(x,y),(X,Y),color,2);cv2.putText(overlay,r['object_id']+' '+str(r['class'] or '?'),(x,max(14,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
                emit('[OBJECT]',r)
            save('wrist_objects.png',overlay)
            cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.215,0,float(paper[2]+size[2])+.055];cam.distance=.55;cam.azimuth=180;cam.elevation=-55
            viewer.renderer.update_scene(data,camera=cam);overview=viewer.renderer.render().copy();save('overview.png',overview)
            report['overview_yolo']=sensor.detect(overview)['boxes'];emit('[YOLO OVERVIEW]',report['overview_yolo'])
            report.update(summary(rows));emit('[RESULT]',summary(rows))
        sim.run_simulation=run;sys.argv=[sys.argv[0]]
        try:sim.main()
        except Exception as exc:report.update(status='BLOCKED',error=f'{type(exc).__name__}: {exc}');emit('[BLOCKED]',report['error'])
        finally:
            (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('[SAVED]',out,flush=True)
    return 0 if report['status']=='MIXED_OBSERVATION_READY' else 1

