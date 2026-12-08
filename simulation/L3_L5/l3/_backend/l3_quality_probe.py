"""Read-only L5 visual inspection pilot. No motor interface."""
import json

CHECKS = {
    'pingpong': {
        'dent': '공의 외곽이 원형에서 벗어나거나 표면에 안쪽으로 눌린 오목한 면, 각진 접힘, 함몰이 보이는가? 공의 색상이나 크기가 정상이어도 이런 함몰은 결함이다.',
        'surface_damage': '균열이나 찢어짐이 보이는가?',
        'stain': '뚜렷한 오염이 보이는가?',
    },
    'vita500': {
        'no_cap': '병목의 열린 구멍 또는 노출된 나사산이 보이고 뚜껑이 없는가? 주황색 뚜껑이 실제로 닫혀 있으면 NO.',
        'missing_label': '병 몸통의 라벨 부착 영역에 주황색 인쇄 띠가 없고 갈색 유리만 드러나 있는가? 제품 글씨를 읽지 못해도 라벨 띠가 보이면 NO. 몸통이 보이지 않으면 UNKNOWN.',
        'label_damage': '붙어 있는 라벨이 손상되었는가?',
        'shape_damage': '병의 파손 또는 뚜렷한 형상 손상이 보이는가?',
        'stain': '뚜렷한 표면 오염이 보이는가?',
    },
    'wood_cube': {
        'surface_abnormality': '목재의 자연스러운 나뭇결과 다른 뚜렷한 인위적 낙서, 색칠, 흰 테이프 등 부착물이 표면에 보이는가? 바닥 무늬는 제외한다.',
        'shape_damage': '모서리의 파손 또는 큰 형상 손상이 보이는가?',
    },
    'paper_cup': {
        'shape_deformation': '입구 테두리의 국소적인 접힘이나 함몰, 컵 몸통의 눌림 또는 큰 주름이 보이는가? 원근 때문에 원형 입구가 매끄러운 타원으로 보이는 것은 결함이 아니다.',
        'tear_or_hole': '찢어짐이나 구멍이 보이는가?',
        'stain': '인쇄된 정상 초록색 잎 무늬와 다른 뚜렷한 오염이 보이는가?',
    },
}
VALUES = ['YES', 'NO', 'UNKNOWN']


def schema_for(obj):
    fields = {k: {'type': 'string', 'enum': VALUES} for k in CHECKS[obj]}
    return {'type': 'object', 'additionalProperties': False,
            'properties': {
                'target_visible': {'type': 'string', 'enum': VALUES},
                'checks': {'type': 'object', 'additionalProperties': False,
                           'properties': fields, 'required': list(fields)},
                'reason': {'type': 'string'},
            }, 'required': ['target_visible', 'checks', 'reason']}


def prompt_for(obj, reference=False):
    names = {'pingpong': '탁구공', 'vita500': '비타500 병', 'wood_cube': '원목 큐브', 'paper_cup': '종이컵'}
    questions = '\n'.join(f'- {k}: {v}' for k,v in CHECKS[obj].items())
    image_rule = ('첫 번째 사진은 정상 기준 제품, 두 번째 사진은 검사 대상이다. 첫 번째와 비교하되 두 번째 사진만 판정한다. 배경, 조명, 회전, 원근 차이는 결함으로 보지 않는다.' if reference else '사진 한 장이 검사 대상이다.')
    return f'''너는 제조 외관 검사 담당자다. 검사 대상 종류 힌트: {names[obj]} ({obj}). 힌트는 정답 판정이 아니다.
{image_rule}
검사 대상 사진에서 가장 크고 명확한 해당 종류의 물체 한 개만 검사한다. 대상이 없거나 어느 물체인지 모호하면 target_visible을 NO 또는 UNKNOWN으로 기록한다.
각 항목은 결함이 존재하는지를 묻는다. YES=명확한 결함이 보임, NO=관찰 가능한 해당 부분에 결함이 보이지 않음, UNKNOWN=가림, 흐림 또는 애매함으로 판단 불가.
NO는 사진에 보이는 범위만 뜻한다. 보이지 않는 반대쪽을 추측하지 않는다. 빛 반사나 그림자를 오염으로 단정하지 않는다.
비타500 검사에만 적용: 라벨 자체가 없다고 명확히 판단한 경우 missing_label=YES로 하고 label_damage는 UNKNOWN으로 둔다. 라벨이 붙어 있는지 확인할 수 없으면 missing_label=UNKNOWN으로 한다.
{questions}
reason은 보이는 근거를 짧은 한국어로 작성한다. 최종 정상/불량은 코드가 판단하므로 작성하지 않는다. 다음 스키마의 JSON만 반환한다.
{json.dumps(schema_for(obj), ensure_ascii=False)}'''


def validate_and_decide(obj, value):
    if not isinstance(value, dict) or set(value) != {'target_visible','checks','reason'}:
        raise ValueError('Unexpected output fields')
    if value['target_visible'] not in VALUES or not isinstance(value['reason'], str) or not value['reason'].strip():
        raise ValueError('Invalid target_visible or reason')
    checks = value['checks']
    if not isinstance(checks, dict) or set(checks) != set(CHECKS[obj]):
        raise ValueError('Unexpected check fields')
    if any(v not in VALUES for v in checks.values()):
        raise ValueError('Invalid check value')
    if value['target_visible'] != 'YES':
        return 'UNKNOWN', []
    defects = [k for k,v in checks.items() if v == 'YES']
    if defects:
        return 'DEFECT', defects
    if any(v == 'UNKNOWN' for v in checks.values()):
        return 'UNKNOWN', []
    return 'NORMAL', []


# One-shot MuJoCo camera observation. No robot motion or ground-truth quality input.
import argparse
import base64
import os
from pathlib import Path
import sys
import time
import tempfile
import urllib.request
import xml.etree.ElementTree as ET


def raw_decode(sensor, raw, scale, left, top, w, h, *, detail=False):
    import numpy as np
    import cv2
    if raw.shape != (1, 4+len(sensor.names), 8400):
        raise ValueError("Unexpected model output")
    rows = raw[0].T
    rows = rows[np.isfinite(rows).all(1)]
    cls = rows[:, 4:].argmax(1)
    scores = rows[np.arange(len(rows)), 4+cls]
    xy = (rows[:, :2] - rows[:, 2:4]/2 - [left, top])/scale
    wh = rows[:, 2:4]/scale
    result = []
    for c, name in enumerate(sensor.names):
        threshold = .16 if name in ('battery','eraser') else .25
        ix = np.flatnonzero((cls == c) & (scores >= threshold))
        if not len(ix):
            continue
        for k in np.asarray(cv2.dnn.NMSBoxes(np.c_[xy[ix],wh[ix]].tolist(),scores[ix].tolist(),0.,.45)).reshape(-1):
            j = ix[int(k)]
            lo, hi = np.maximum(xy[j],[0,0]), np.minimum(xy[j]+wh[j],[w,h])
            if np.any(hi-lo < 3):
                continue
            result.append({'name':name,'confidence':float(scores[j]),'bbox':np.r_[lo,hi].tolist()})
    return sorted(result,key=lambda b:-b['confidence'])


def overlap(a,b):
    x0,y0,x1,y1=a; X0,Y0,X1,Y1=b
    inter=max(0,min(x1,X1)-max(x0,X0))*max(0,min(y1,Y1)-max(y0,Y0))
    return inter/max(1,min((x1-x0)*(y1-y0),(X1-X0)*(Y1-Y0)))


def inspect_crop(path, target, url):
    body={'model':'qwen3-vl:8b-instruct','messages':[{'role':'user','content':prompt_for(target),'images':[base64.b64encode(path.read_bytes()).decode('ascii')]}], 'format':schema_for(target),'stream':False,'keep_alive':'5m','options':{'temperature':0,'num_ctx':8192,'num_predict':512}}
    req=urllib.request.Request(url.rstrip('/')+'/api/chat',data=json.dumps(body,ensure_ascii=False).encode('utf-8'),headers={'Content-Type':'application/json'})
    start=time.perf_counter()
    with urllib.request.urlopen(req,timeout=45) as response:
        raw=json.load(response)
    parsed=json.loads(raw['message']['content'])
    quality,defects=validate_and_decide(target,parsed)
    return raw,parsed,quality,defects,time.perf_counter()-start


def main_probe():
    parser=argparse.ArgumentParser(description='One frame, one target, one VLM request; no motion.')
    parser.add_argument('--case',choices=['normal','missing_label','no_cap','dented_ball','dented_cup','stained_cube'],default='missing_label')
    parser.add_argument('--target',choices=list(CHECKS))
    parser.add_argument('--yolo-only',action='store_true')
    args=parser.parse_args()
    target=args.target or {'normal':'vita500','missing_label':'vita500','no_cap':'vita500','dented_ball':'pingpong','dented_cup':'paper_cup','stained_cube':'wood_cube'}[args.case]
    base=Path(__file__).resolve().parent
    root=base.parents[1]
    if not (root/'dofbot_sim.py').is_file():
        raise SystemExit('Place beside simulation_l2_O folder.')
    sys.path.insert(0,str(root))
    import cv2
    import dofbot_sim as sim
    import scene_objects as scene
    from vision import YoloSensor
    from l3_defect_variants_preview import install
    out=base/'quality_runs'/time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    report={'case':args.case,'requested_class':target,'motion_authorized':False,'quality':'UNKNOWN','source':'one rendered wrist RGB frame','raw_defect_threshold':.25}
    def run(model,data,arm,safety,viewer,commands):
        frame=viewer._capture_rgbd()
        rgb=frame[0]
        cv2.imwrite(str(out/'wrist.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        _, result=viewer.detector.infer_on_mat(*frame,target=target)
        report['l2_boxes']=result['boxes']
        sensor=viewer.detector.detector
        sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        report['raw_boxes']=sensor.detect(rgb)['boxes']
        print('[RAW ALL CLASSES]',json.dumps(report['raw_boxes']),flush=True)
        matches=[b for b in result['boxes'] if b['name']==target]
        # Never select one of several same-class candidates by confidence alone.
        if len(matches)!=1 or len(result['mat_targets'].get(target,[]))!=1:
            report['reason']='target missing or ambiguous in L2 observation'
            return
        b=matches[0]; report['selected_box']=b
        report['overlapping_yolo_defect']=any(d['name']=='defect' and overlap(d['bbox'],b['bbox'])>=.5 for d in report['raw_boxes'])
        h,w=rgb.shape[:2]
        x0,y0,x1,y1=b['bbox']; pad=max(3,round(.10*max(x1-x0,y1-y0)))
        crop=rgb[max(0,int(y0)-pad):min(h,int(y1)+pad+1),max(0,int(x0)-pad):min(w,int(x1)+pad+1)]
        if not crop.size:
            report['reason']='empty crop'; return
        # Upscale for API compatibility, not extra optical information.
        scale=max(1,256/min(crop.shape[:2]))
        crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(out/'target.png'),cv2.cvtColor(crop,cv2.COLOR_RGB2BGR))
    sim.run_simulation=run
    sys.argv=[sys.argv[0]]
    try:
        with tempfile.TemporaryDirectory(prefix='l3_quality_') as folder:
            if args.case=='stained_cube':
                from l3_defect_cube_preview import TEXTURE
                path=Path(folder)/'cube.png'; path.write_bytes(base64.b64decode(TEXTURE))
                original=sim.add_scene_objects
                def add(assets,world,paper_top,selection):
                    original(assets,world,paper_top,selection)
                    body=world.find("body[@name='wood_cube']")
                    ET.SubElement(assets,'texture',name='cube_p13',type='2d',file=path.as_posix())
                    ET.SubElement(assets,'material',name='cube_p13',texture='cube_p13',specular='0.03')
                    scene._box_print(assets,body,'cube_defect_skin',(.01506,.015,.01506),tuple((i,'cube_p13') for i in range(4)))
                sim.add_scene_objects=add
            elif args.case!='normal':
                install(scene,sim,args.case)
            sim.main()
        if not args.yolo_only and (out/'target.png').is_file():
            url=os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435')
            print('[VLM] One request to',url,flush=True)
            raw,parsed,quality,defects,elapsed=inspect_crop(out/'target.png',target,url)
            report.update(vlm=parsed,vlm_quality=quality,defects=defects,vlm_s=round(elapsed,3))
            (out/'raw_model.json').write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
            if quality=='NORMAL' and report['overlapping_yolo_defect']:
                quality='UNKNOWN'; report['reason']='YOLO defect disagrees with VLM'
            report['quality']=quality
        elif args.yolo_only:
            report['reason']='VLM not requested'
    except Exception as exc:
        report['error']=str(exc); report['quality']='UNKNOWN'
    finally:
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda v:v.tolist()),encoding='utf-8')
        print('[RESULT]',json.dumps({k:report[k] for k in ('requested_class','quality','vlm','vlm_s','overlapping_yolo_defect','reason','error') if k in report},ensure_ascii=False),flush=True)
        print('[SAVED]',out,flush=True)

