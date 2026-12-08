"""Read-only wrist RGB-D identity and cap pilot, two bottles, two captures.
No old overview IDs, no ground-truth pose/quality in localization, no pick or motor calls.
"""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
from datetime import datetime
import sys
import traceback


def match_xy(first, second, tolerance=12.0):
    """Unique one-to-one XY association in mm, not a tracker across robot motion."""
    if len(first)!=2 or len(second)!=2:
        return None
    def xy(row):
        p=row.get('surface_xyz_mm')
        if not isinstance(p,list) or len(p)!=3 or not all(type(x) in (float,int) and math.isfinite(x) for x in p):
            raise ValueError('Invalid observed surface point')
        return p[:2]
    try: a,b=list(map(xy,first)),list(map(xy,second))
    except ValueError: return None
    if min(math.dist(*a),math.dist(*b))<50: return None
    valid=[]
    for p in itertools.permutations(range(2)):
        distances=[math.dist(a[i],b[j]) for i,j in enumerate(p)]
        if max(distances)<=tolerance: valid.append((p,distances))
    if len(valid)!=1:return None
    p,distances=valid[0]
    return [{'first_id':first[i]['object_id'],'second_id':second[j]['object_id'],'xy_shift_mm':round(distances[i],3)} for i,j in enumerate(p)]


def cap_candidates(rows, matches):
    if matches is None or len(rows)!=2:return []
    return [r['object_id'] for r in rows if r.get('cap_status')=='CAP_MISSING' and not r.get('cap_error')]


def self_test():
    def r(i,x,y):return {'object_id':i,'surface_xyz_mm':[x,y,80]}
    a=[r('a',225,-55),r('b',225,55)]; b=[r('c',226,54),r('d',224,-54)]
    m=match_xy(a,b);assert m and m[0]['second_id']=='d' and m[1]['second_id']=='c'
    assert match_xy(a,b[:1]) is None
    assert match_xy(a,[r('c',225,-55),r('d',225,-54)]) is None
    assert match_xy(a,[r('c',225,-55),r('d',260,55)]) is None
    assert match_xy(a,[r('c',225,-55),r('d',float('nan'),55)]) is None
    assert match_xy(a,[r('c',225,-55),r('d',225,55)]) is not None
    assert cap_candidates([{**a[0],'cap_status':'CAP_PRESENT'},{**a[1],'cap_status':'CAP_MISSING'}],m)==['b']
    assert cap_candidates([{**a[0],'cap_status':'CAP_PRESENT'},{**a[1],'cap_status':'CAP_MISSING'}],None)==[]
    print('8 identity/cap selection tests passed; no motion')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--swap',action='store_true');p.add_argument('--locate-only',action='store_true');args=p.parse_args()
    if args.self_test:self_test();return 0
    base=Path(__file__).resolve().parent; root=base.parents[1];sys.path.insert(0,str(root))
    import cv2
    import numpy as np
    import dofbot_sim as sim
    import scene_objects as scene
    from vision import YoloSensor,locate_on_mat
    from l3_mixed_scene_probe import pair_scene,scene_records
    from l3_quality_probe import raw_decode
    from l3_mixed_quality_probe import rectangles,intersects
    from l3_cap_probe import inspect
    out=base/'wrist_identity_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report={'scope':'new wrist RGB-D captures, unchanged simulated pose; no persistent tracking or motion','motion_authorized':False,'executable':False,'evaluation_layout_only':{'swap':args.swap}}
    original=sim.add_scene_objects
    sim.add_scene_objects=lambda assets,world,paper_top,selection:pair_scene(scene,original,assets,world,paper_top,selection,'no_cap',args.swap)
    sim.FIXED_POSES={'vita500':(.225,-.055,30),'vita500_b':(.225,.055,30)}
    def capture(model,data,arm,safety,viewer,commands):
        sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
        sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        def save(path,rgb):
            if not cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):raise RuntimeError('Image save failed')
        def observe(frame_id):
            rgb,depth,pos,rot,fovy,paper,size,H=viewer._capture_rgbd()
            h,w=rgb.shape[:2]; boxes=sensor.detect(rgb)['boxes']; result=scene_records(boxes,frame_id,w,h)
            save(out/(frame_id+'.png'),rgb);np.save(out/(frame_id+'_depth.npy'),depth)
            rows=result['objects']
            for o in rows:
                o['object_id']=frame_id+'_'+o['object_id']
                o['surface_xyz_mm']=None
                if not o['clipped'] and o['confidence']>=.5:
                    v=locate_on_mat(o['bbox_xyxy'],depth,pos,rot,fovy,paper,size,homography=None)
                    if v is not None and np.isfinite(v.center).all():
                        o['surface_xyz_mm']=(1000*v.center).round(3).tolist()
                        o['surface_height_above_mat_mm']=round(float((v.center[2]-paper[2]-size[2])*1000),3)
                        o['depth_sample_count']=len(v.points)
                o['cap_status']='UNKNOWN'
            print('[OBSERVE]',frame_id,json.dumps(rows,ensure_ascii=False),flush=True)
            report[frame_id]={'objects':rows,'two_unclipped_detections':result['two_unclipped_detections'],'raw_boxes':boxes,'camera_world_xyz_m':pos.tolist(),'camera_rotation':rot.tolist(),'fovy':fovy,'paper_top_world_m':float(paper[2]+size[2])}
            return rgb,rows,result['two_unclipped_detections']
        rgb,a,ok=observe('wrist_a')
        if ok and all(r['surface_xyz_mm'] is not None for r in a) and not args.locate_only:
            h,w=rgb.shape[:2]
            for i,r in enumerate(a):
                try:
                    _,roi=rectangles(r['bbox_xyxy'],w,h)
                    if intersects(roi,a[1-i]['bbox_xyxy']):raise ValueError('Overlapping cap crop')
                    x0,y0,x1,y1=roi;crop=rgb[y0:y1,x0:x1];scale=max(1,256/min(crop.shape[:2]));crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
                    path=out/(r['object_id']+'_cap.png');save(path,crop);r['cap_roi']=roi
                    print('[CAP]',r['object_id'],flush=True)
                    raw,parsed,status,elapsed=inspect(path,os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435'))
                    r.update(cap_status=status,cap_vlm=parsed,cap_s=elapsed)
                    (out/(r['object_id']+'_raw.json')).write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
                except Exception as e:r['cap_error']=str(e)
        _,b,ok2=observe('wrist_b')
        matches=match_xy(a,b) if ok and ok2 else None
        report['matches']=matches;report['association_status']='MATCHED_STATIC_XY' if matches else 'UNKNOWN'
        candidates=cap_candidates(a,matches)
        # Only a focused cap candidate; never a complete normal verdict or executable target.
        if len(candidates)==1 and not any(r.get('cap_error') for r in a):
            m=next(x for x in matches if x['first_id']==candidates[0]);target=next(r for r in b if r['object_id']==m['second_id'])
            report['preview_candidate']={'source_id':candidates[0],'reobserved_id':target['object_id'],'surface_xyz_mm':target['surface_xyz_mm'],'observed_defect':'no_cap','destination':'right','motion_authorized':False,'graspable':False}
        else:report['preview_candidate']=None
        print('[ASSOCIATION]',json.dumps(matches,ensure_ascii=False),flush=True)
        print('[CAP RESULTS]',json.dumps(a,ensure_ascii=False),flush=True)
        print('[CANDIDATE]',json.dumps(report['preview_candidate'],ensure_ascii=False),flush=True)
    sim.run_simulation=capture;sys.argv=[sys.argv[0]]
    try:sim.main()
    except Exception as e:report['error']=str(e);traceback.print_exc()
    finally:
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('[SAVED]',out,flush=True)
    return int('error' in report)

