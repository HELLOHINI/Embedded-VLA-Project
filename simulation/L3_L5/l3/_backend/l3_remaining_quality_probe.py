"""Read-only quality pilot for normal/defective ball, cup and cube.
Known class and fixed demo position are supplied for framing; no robot motion.
Run each case in a separate process. Original project files are not changed.
"""
import argparse
import base64
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
import xml.etree.ElementTree as ET

from l3_quality_probe import inspect_crop, raw_decode, overlap

# Initial viewing hypotheses, not calibrated wrist poses or optimized parameters.
# (target, variant, distance m, aim height above mat m, elevation degrees)
CASES = {
    'normal_ball': ('pingpong', None, .14, .020, -60.),
    'dented_ball': ('pingpong', 'dented_ball', .14, .020, -60.),
    'normal_cup': ('paper_cup', None, .20, .038, -50.),
    'dented_cup': ('paper_cup', 'dented_cup', .20, .038, -50.),
    'normal_cube': ('wood_cube', None, .14, .016, -50.),
    'stained_cube': ('wood_cube', 'stained_cube', .14, .016, -50.),
}


def select_box(boxes, target, width, height):
    """Conservative single-class association; never use expected quality to select."""
    candidates = [b for b in boxes if b['name'] == target]
    if len(candidates) != 1:
        return None, 'target class missing or ambiguous'
    b = candidates[0]
    x0, y0, x1, y1 = b['bbox']
    if x0 <= 2 or y0 <= 2 or x1 >= width-2 or y1 >= height-2:
        return None, 'target bounding box clipped'
    if min(x1-x0, y1-y0) < 24:
        return None, 'target box too small'
    if abs((x0+x1)/2-width/2) > .25*width or abs((y0+y1)/2-height/2) > .25*height:
        return None, 'target not near observation center'
    return b, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=CASES, required=True)
    p.add_argument('--yolo-only', action='store_true')
    p.add_argument('--azimuth', type=float, default=90.)
    p.add_argument('--elevation', type=float, choices=[-35.,-50.,-60.,-70.])
    p.add_argument('--distance', type=float, choices=[.14,.16,.18,.20,.24,.28])
    args = p.parse_args()
    base = Path(__file__).resolve().parent
    root = base.parents[1]
    if not (root/'dofbot_sim.py').is_file(): p.error('Place beside simulation_l2_O')
    target, variant, distance, height, elevation = CASES[args.case]
    distance = args.distance if args.distance is not None else distance
    elevation = args.elevation if args.elevation is not None else elevation
    sys.path.insert(0, str(root))
    import cv2
    import mujoco
    import dofbot_sim as sim
    import scene_objects as scene
    from vision import YoloSensor
    from l3_defect_variants_preview import install

    out = base/'remaining_quality_runs'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+args.case)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(case=args.case,target=target,quality='UNKNOWN',motion_authorized=False,
                  source='virtual free camera; known fixed target position and class hint for pilot only',
                  distance_m=distance,azimuth_deg=args.azimuth,elevation_deg=elevation)

    def save(name, rgb):
        if not cv2.imwrite(str(out/name), cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
            raise RuntimeError('Cannot save '+name)

    def capture(model,data,arm,safety,viewer,commands):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        x,y = sim.FIXED_POSES[target][:2]
        paper = model.geom('paper')
        z = float(paper.pos[2]+paper.size[2])
        cam.lookat[:] = [x,y,z+height]
        cam.distance = distance
        cam.azimuth = args.azimuth
        cam.elevation = elevation
        viewer.renderer.update_scene(data,camera=cam)
        rgb = viewer.renderer.render().copy()
        save('closeup.png',rgb)
        sensor = YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
        sensor.decode = lambda raw,scale,left,top,w,h,detail=False: raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        boxes = sensor.detect(rgb)['boxes']
        report['raw_boxes'] = boxes
        print('[YOLO]',json.dumps(boxes),flush=True)
        h,w = rgb.shape[:2]
        selected, reason = select_box(boxes,target,w,h)
        report['selected_box'] = selected
        if selected is None:
            report['reason'] = reason
            # Save evidence, do not claim quality or identity on a failed association.
            return
        b = selected['bbox']; x0,y0,x1,y1 = b
        report['overlapping_yolo_defect'] = any(d['name']=='defect' and overlap(d['bbox'],b)>=.5 for d in boxes)
        pad = max(4, round(.10*max(x1-x0,y1-y0)))
        crop = rgb[max(0,int(y0)-pad):min(h,int(y1)+pad+1),max(0,int(x0)-pad):min(w,int(x1)+pad+1)]
        if not crop.size:
            report['reason']='empty crop'; return
        scale = max(1.,256/min(crop.shape[:2]))
        crop = cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        save('target.png',crop)
        print('[IMAGE]',out/'target.png',flush=True)

    try:
        with tempfile.TemporaryDirectory(prefix='l3_remaining_') as tmp:
            if variant=='stained_cube':
                from l3_defect_cube_preview import TEXTURE
                path=Path(tmp)/'cube.png'; path.write_bytes(base64.b64decode(TEXTURE))
                original=sim.add_scene_objects
                def add(assets,world,paper_top,selection):
                    original(assets,world,paper_top,selection)
                    body=world.find("body[@name='wood_cube']")
                    if body is None: raise RuntimeError('wood_cube body missing')
                    ET.SubElement(assets,'texture',name='cube_p13',type='2d',file=path.as_posix())
                    ET.SubElement(assets,'material',name='cube_p13',texture='cube_p13',specular='0.03')
                    scene._box_print(assets,body,'cube_defect_skin',(.01506,.015,.01506),tuple((i,'cube_p13') for i in range(4)))
                sim.add_scene_objects=add
            elif variant:
                install(scene,sim,variant)
            sim.run_simulation=capture
            sys.argv=[sys.argv[0]]
            print('[QUALITY] one virtual camera capture | no motion |',target,flush=True)
            sim.main()
        if not args.yolo_only and (out/'target.png').is_file():
            print('[VLM] one request',flush=True)
            raw,parsed,quality,defects,elapsed=inspect_crop(out/'target.png',target,os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435'))
            report.update(vlm=parsed,vlm_quality=quality,defects=defects,vlm_s=round(elapsed,3))
            if quality=='NORMAL' and report.get('overlapping_yolo_defect'):
                quality='UNKNOWN'; report['reason']='YOLO defect disagrees with VLM'
            report['quality']=quality
            (out/'raw_model.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
        elif args.yolo_only: report['reason']='VLM not requested'
    except Exception as e:
        report.update(error=str(e),quality='UNKNOWN'); traceback.print_exc()
    finally:
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('[RESULT]',json.dumps(report,ensure_ascii=False),flush=True)
        print('[SAVED]',out,flush=True)
    return 1 if 'error' in report else 0

