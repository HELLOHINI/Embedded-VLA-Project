"""Two-bottle read-only scene pilot. IDs belong to detections in a single frame.
No body identity/quality is fed to YOLO or used for command execution.
"""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import sys
import traceback


def pair_scene(scene, original, assets, world, paper_top, selection, variant, swap):
    # Reuse original texture and mesh assets; no duplicate asset names.
    original(assets, world, paper_top, 'vita500')
    first = world.find("body[@name='vita500']")
    if first is None:
        raise RuntimeError('Original bottle missing')
    second = copy.deepcopy(first)
    second.set('name', 'vita500_b')
    for node in second.iter():
        if node is second:
            continue
        name = node.get('name')
        if name:
            node.set('name', 'vita500_b' + name[len('vita500'):] if name.startswith('vita500') else 'b_'+name)
    world.append(second)
    defective = first if swap else second
    prefix = defective.get('name') + ('_cap' if variant == 'no_cap' else '_label')
    removed = []
    for geom in list(defective.findall('geom')):
        name = geom.get('name', '')
        if name == prefix or name.startswith(prefix+'_'):
            defective.remove(geom)
            removed.append(name)
    if not removed:
        raise RuntimeError('No defect geometry removed')
    return removed


def iou(a,b):
    x0,y0,x1,y1=a; u0,v0,u1,v1=b
    inter=max(0,min(x1,u1)-max(x0,u0))*max(0,min(y1,v1)-max(y0,v0))
    return inter/max(1,(x1-x0)*(y1-y0)+(u1-u0)*(v1-v0)-inter)


def scene_records(boxes, frame_id, width, height):
    # Do not infer quality from a known test variant or body ordering.
    candidates = sorted([b for b in boxes if b['name']=='vita500'],key=lambda b:(b['bbox'][0]+b['bbox'][2])/2)
    records=[]
    for i,b in enumerate(candidates,1):
        x0,y0,x1,y1=b['bbox']
        clipped=min(x0,y0,width-x1,height-y1)<=2
        records.append(dict(object_id=f'vita500_{i}',frame_id=frame_id,**{'class':'vita500'},bbox_xyxy=b['bbox'],confidence=b['confidence'],quality='UNKNOWN',clipped=clipped,graspable=False,motion_authorized=False))
    distinct = len(records)==2 and iou(records[0]['bbox_xyxy'],records[1]['bbox_xyxy'])<.1
    complete = distinct and not any(r['clipped'] for r in records)
    return {'objects':records,'two_distinct_detections':distinct,'two_unclipped_detections':complete,'motion_authorized':False,'id_scope':'single frame only; not persistent or cross-view matched'}


def self_test():
    b=lambda xy:{'name':'vita500','confidence':.9,'bbox':xy}
    a,c=b([20,30,80,150]),b([200,30,260,150])
    r=scene_records([c,a],'test',640,480)
    assert r['two_unclipped_detections'] and [x['object_id'] for x in r['objects']]==['vita500_1','vita500_2']
    assert all(x['quality']=='UNKNOWN' and not x['motion_authorized'] for x in r['objects'])
    assert not scene_records([a],'test',640,480)['two_distinct_detections']
    assert not scene_records([a,a],'test',640,480)['two_distinct_detections']
    assert not scene_records([b([0,30,80,150]),c],'test',640,480)['two_unclipped_detections']
    assert not scene_records([a,c,b([400,50,450,100])],'test',640,480)['two_distinct_detections']
    print('5 scene association tests + motion invariant passed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=['no_cap','missing_label'],default='no_cap')
    p.add_argument('--swap',action='store_true')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    base=Path(__file__).resolve().parent
    root=base.parents[1]
    if not (root/'dofbot_sim.py').is_file():p.error('Place beside simulation_l2_O')
    sys.path.insert(0,str(root))
    import cv2
    import mujoco
    import dofbot_sim as sim
    import scene_objects as scene
    from vision import YoloSensor
    from l3_quality_probe import raw_decode
    out=base/'mixed_scene_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    report={'source':'read-only two-bottle scene; fixed poses used for layout only','motion_authorized':False,'views':{},'evaluation_layout_only':{'variant':args.variant,'swap':args.swap}}
    original=sim.add_scene_objects
    sim.add_scene_objects=lambda assets,world,paper_top,selection:pair_scene(scene,original,assets,world,paper_top,selection,args.variant,args.swap)
    sim.FIXED_POSES={'vita500':(.225,-.055,30),'vita500_b':(.225,.055,30)}
    def capture(model,data,arm,safety,viewer,commands):
        sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
        sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        def observe(name,rgb):
            h,w=rgb.shape[:2]
            boxes=sensor.detect(rgb)['boxes']
            result=scene_records(boxes,name,w,h)
            result['raw_boxes']=boxes
            report['views'][name]=result
            bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(out/(name+'.png')),bgr):raise RuntimeError('Image save failed')
            for r in result['objects']:
                x0,y0,x1,y1=map(round,r['bbox_xyxy'])
                cv2.rectangle(bgr,(x0,y0),(x1,y1),(0,255,0),2)
                cv2.putText(bgr,r['object_id'],(x0,max(15,y0-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
            if not cv2.imwrite(str(out/(name+'_ids.png')),bgr):raise RuntimeError('Annotated save failed')
            print('[VIEW]',name,json.dumps(result,ensure_ascii=False),flush=True)
        observe('wrist',viewer._capture_rgbd()[0])
        cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE
        paper=model.geom('paper');z=float(paper.pos[2]+paper.size[2])
        cam.lookat[:]=[.225,0,z+.06];cam.distance=.36;cam.azimuth=180;cam.elevation=-35
        viewer.renderer.update_scene(data,camera=cam)
        observe('overview',viewer.renderer.render().copy())
    sim.run_simulation=capture
    sys.argv=[sys.argv[0]]
    try:
        print('[MIXED] two bottles, fixed scene, no motion; two frames only',flush=True)
        sim.main()
    except Exception as e:
        report['error']=str(e);traceback.print_exc()
    finally:
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('[SAVED]',out,flush=True)
    if 'error' in report:raise SystemExit(1)

