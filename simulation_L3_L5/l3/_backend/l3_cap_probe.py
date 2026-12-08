"""One read-only virtual camera image and a focused cap check. No robot motion."""
import argparse
import base64
import json
import os
from pathlib import Path
import sys
import time
import traceback
import urllib.request
from datetime import datetime

from l3_quality_probe import raw_decode

SCHEMA = {'type':'object','additionalProperties':False,'properties':{
    'orange_cap':{'type':'string','enum':['YES','NO','UNKNOWN']},
    'open_mouth':{'type':'string','enum':['YES','NO','UNKNOWN']},
    'reason':{'type':'string'}},'required':['orange_cap','open_mouth','reason']}
PROMPT = '''비타500 병의 뚜껑 유무만 검사한다. 사진에서 병목과 입구를 관찰한다.
orange_cap: 주황색 플라스틱 뚜껑의 옆면과 윗면이 실제로 보이는가?
open_mouth: 갈색 병목 끝의 열린 원형 입구와 내부 빈 공간이 실제로 보이는가?
YES는 해당 특징이 명확히 보임, NO는 해당 위치가 충분히 보이고 그 특징이 없음, UNKNOWN은 가림 또는 판단 불가이다.
갈색 유리 병목 자체는 뚜껑이 아니다. 보이지 않는 부분은 추측하지 않는다. 두 특징을 각각 답하고, 관찰한 근거만 한국어로 짧게 적는다. 정상품 여부나 테스트 정답은 추측하지 않는다.'''


def decide(v):
    if not isinstance(v,dict) or set(v)!=set(SCHEMA['required']):
        raise ValueError('Unexpected cap response fields')
    if any(v[k] not in ('YES','NO','UNKNOWN') for k in ('orange_cap','open_mouth')) or not isinstance(v['reason'],str) or not v['reason'].strip():
        raise ValueError('Invalid cap response')
    if v['orange_cap']=='YES' and v['open_mouth']=='NO': return 'CAP_PRESENT'
    if v['orange_cap']=='NO' and v['open_mouth']=='YES': return 'CAP_MISSING'
    return 'UNKNOWN'


def inspect(path,url):
    body={'model':'qwen3-vl:8b-instruct','messages':[{'role':'user','content':PROMPT,'images':[base64.b64encode(path.read_bytes()).decode('ascii')]}], 'format':SCHEMA,'stream':False,'keep_alive':'5m','options':{'temperature':0,'num_ctx':8192,'num_predict':256}}
    req=urllib.request.Request(url.rstrip('/')+'/api/chat',data=json.dumps(body,ensure_ascii=False).encode('utf-8'),headers={'Content-Type':'application/json'})
    t=time.perf_counter()
    with urllib.request.urlopen(req,timeout=60) as response: raw=json.load(response)
    parsed=json.loads(raw['message']['content'])
    return raw,parsed,decide(parsed),round(time.perf_counter()-t,3)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=['normal','no_cap'],required=True)
    p.add_argument('--elevation',type=float,choices=[-25.,-50.,-65.],default=-50.)
    p.add_argument('--yolo-only',action='store_true')
    args=p.parse_args()
    base=Path(__file__).resolve().parent; root=base.parents[1]
    if not (root/'dofbot_sim.py').is_file(): p.error('Place this script beside simulation_l2_O')
    sys.path.insert(0,str(root))
    import cv2
    import mujoco
    import dofbot_sim as sim
    import scene_objects as scene
    from vision import YoloSensor
    from l3_defect_variants_preview import install
    out=base/'cap_runs'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+args.case)
    out.mkdir(parents=True,exist_ok=False)
    report={'case':args.case,'target':'vita500','source':'virtual free camera, fixed scene position for framing only','motion_authorized':False,'cap_status':'UNKNOWN','distance_m':.24,'azimuth_deg':90,'elevation_deg':args.elevation}
    def save(name,rgb):
        if not cv2.imwrite(str(out/name),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)): raise RuntimeError('Could not save '+name)
    def capture(model,data,arm,safety,viewer,commands):
        cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE
        x,y=sim.FIXED_POSES['vita500'][:2]; paper=model.geom('paper'); z=float(paper.pos[2]+paper.size[2])
        cam.lookat[:]=[x,y,z+.060]; cam.distance=.24; cam.azimuth=90; cam.elevation=args.elevation
        viewer.renderer.update_scene(data,camera=cam); rgb=viewer.renderer.render().copy(); save('closeup.png',rgb)
        sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
        sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        boxes=sensor.detect(rgb)['boxes']; report['raw_boxes']=boxes
        print('[YOLO]',json.dumps(boxes),flush=True)
        matches=[b for b in boxes if b['name']=='vita500']
        if len(matches)!=1:
            report['reason']='missing or ambiguous bottle detection'; return
        h,w=rgb.shape[:2]; x0,y0,x1,y1=matches[0]['bbox']; bw=x1-x0; bh=y1-y0
        if x0<=2 or y0<=2 or x1>=w-2 or y1>=h-2 or min(bw,bh)<12:
            report['reason']='bottle box clipped or too small'; return
        # Upper portion of the observed bottle box. Pad around neck; not a known cap location.
        left=max(0,int(x0-.16*bw)); right=min(w,int(x1+.16*bw)+1)
        top=max(0,int(y0-.12*bh)); bottom=min(h,int(y0+.50*bh)+1)
        crop=rgb[top:bottom,left:right]
        if not crop.size: report['reason']='empty crop'; return
        scale=max(1,256/min(crop.shape[:2])); crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        save('cap_crop.png',crop); report['crop_xyxy']=[left,top,right,bottom]
        print('[IMAGE]',out/'cap_crop.png',flush=True)
    try:
        if args.case=='no_cap': install(scene,sim,args.case)
        sim.run_simulation=capture; sys.argv=[sys.argv[0]]
        print('[CAP] virtual free camera | no motion | one image',flush=True)
        sim.main()
        if not args.yolo_only and (out/'cap_crop.png').is_file():
            raw,parsed,status,elapsed=inspect(out/'cap_crop.png',os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435'))
            report.update(cap_status=status,vlm=parsed,vlm_s=elapsed)
            (out/'raw_model.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
        elif args.yolo_only: report['reason']='VLM not requested'
    except Exception as e:
        report.update(error=str(e),cap_status='UNKNOWN'); traceback.print_exc()
    finally:
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('[RESULT]',json.dumps(report,ensure_ascii=False),flush=True); print('[SAVED]',out,flush=True)

