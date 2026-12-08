"""V3 standalone cup preview: cross-class association and independent VLM inspection.
No motion, no model training, no workcell or hardware. Fixture truth only scores results.
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit
from l3_cup_db_yolo_probe_v1 import FILES, evaluate, iou

BASE = Path(__file__).resolve().parent
THRESHOLD = .5
OVERLAP = .8
# Predeclared quality subset: include the two defect-only detections, normal
# control views and both objects in the pair. Other views are detection-only.
INSPECT = {'normal_front.png','normal_oblique.png','normal_side.png',
           'defect_front.png','defect_oblique.png','defect_side.png','pair.png'}
PROMPT = '''이미지 한 장에서 중앙의 대상 물체를 독립적으로 검사한다. 예상 정답, 위치, 파일 이름, YOLO 결과는 제공되지 않는다.
object_type: 실제 종이컵으로 보이면 paper_cup, 다른 물체이면 other, 구별하기 어려우면 UNKNOWN. 찌그러져도 종이컵 특유의 속이 빈 용기, 종이 벽과 입구 테두리 등 실제 보이는 증거를 이용한다.
target_visible: 판정에 충분히 보이면 YES, 보이지 않으면 NO, 불확실하면 UNKNOWN.
shape_deformation: 몸통 접힘, 함몰, 비대칭 입구 등 물리적 변형이 명확하면 YES. 충분히 관측된 형상에서 이상이 보이지 않으면 NO. 각도, 가림, 그림자 등으로 판단이 불가능하면 UNKNOWN. 정상적인 원근에 의한 타원형 입구나 인쇄 무늬는 변형이 아니다. 종이컵인지 불명확하면 UNKNOWN. reason은 실제 관측 특징을 설명한다. JSON만 반환한다.'''
ENUM = ['YES','NO','UNKNOWN']
SCHEMA = {'type':'object','additionalProperties':False,'properties':{
    'target_visible':{'type':'string','enum':ENUM},
    'object_type':{'type':'string','enum':['paper_cup','other','UNKNOWN']},
    'shape_deformation':{'type':'string','enum':ENUM},'reason':{'type':'string'}},
    'required':['target_visible','object_type','shape_deformation','reason']}


def group_detections(boxes, width, height):
    valid=evaluate(boxes,width,height,threshold=THRESHOLD)['confident_boxes']
    cups=[b for b in valid if b['name']=='paper_cup']
    defects=[b for b in valid if b['name']=='defect']
    other=[b for b in valid if b['name'] not in ('paper_cup','defect')]
    issues=[]
    for name,items in [('paper_cup',cups),('defect',defects)]:
        if any(iou(a['bbox'],b['bbox'])>=.5 for i,a in enumerate(items) for b in items[i+1:]):
            issues.append('overlapping same-class detections: '+name)
    links={i:[j for j,b in enumerate(defects) if iou(a['bbox'],b['bbox'])>=OVERLAP] for i,a in enumerate(cups)}
    inverse={j:[i for i,js in links.items() if j in js] for j in range(len(defects))}
    if any(len(v)>1 for v in [*links.values(),*inverse.values()]):issues.append('ambiguous cross-class association')
    if other:issues.append('unexpected confident class')
    groups=[];used=set()
    for i,c in enumerate(cups):
        matched=[c];js=links[i]
        if len(js)==1 and len(inverse[js[0]])==1:
            j=js[0];matched.append(defects[j]);used.add(j)
        groups.append(make_group(matched))
    groups.extend(make_group([b]) for j,b in enumerate(defects) if j not in used)
    if any(iou(a['bbox'],b['bbox'])>=.2 for i,a in enumerate(groups) for b in groups[i+1:]):issues.append('overlapping unresolved object groups')
    groups.sort(key=lambda a:(a['bbox'][0]+a['bbox'][2])/2)
    return groups,issues


def make_group(boxes):
    xy=[min(b['bbox'][0] for b in boxes),min(b['bbox'][1] for b in boxes),max(b['bbox'][2] for b in boxes),max(b['bbox'][3] for b in boxes)]
    return dict(bbox=xy,raw_evidence=boxes,yolo_type='paper_cup' if any(b['name']=='paper_cup' for b in boxes) else 'UNKNOWN',
                defect_candidate=any(b['name']=='defect' for b in boxes))


def validate(v):
    if not isinstance(v,dict) or set(v)!=set(SCHEMA['required']) or v['target_visible'] not in ENUM or v['shape_deformation'] not in ENUM or v['object_type'] not in ('paper_cup','other','UNKNOWN') or not isinstance(v['reason'],str) or not v['reason'].strip():
        raise ValueError('Invalid VLM response')
    if v['target_visible']!='YES' or v['object_type']!='paper_cup':return 'UNKNOWN'
    return {'YES':'DEFECT_VISIBLE','NO':'NORMAL_VISIBLE','UNKNOWN':'UNKNOWN'}[v['shape_deformation']]


def fused_type(g,v):
    # Generic defect does not establish object type. Require visible positive VLM
    # type evidence for recovery. Never override a conflicting VLM type.
    if v['target_visible']!='YES' or v['object_type']!='paper_cup':return 'UNKNOWN'
    return 'paper_cup'


def score(rows):
    # Evaluation only; never used for crop selection, class recovery or VLM.
    good=[];inspected=[]
    for r in rows:
        gs=r['groups'];name=r['image'];expected=2 if name=='pair.png' else 1
        count_ok=len(gs)==expected and not r['issues']
        good.append(count_ok)
        if name in INSPECT:
            expected_quality=['DEFECT_VISIBLE','NORMAL_VISIBLE'] if name=='pair.png' else ['NORMAL_VISIBLE' if name.startswith('normal_') else 'DEFECT_VISIBLE']
            inspected.append(count_ok and [g.get('quality') for g in gs]==expected_quality and all(g.get('fused_type')=='paper_cup' for g in gs))
    return dict(detection_images_passed=sum(good),detection_images_total=len(good),quality_images_passed=sum(inspected),quality_images_total=len(inspected),
                status='CUP_PREVIEW_FUSION_READY' if len(good)==len(FILES) and all(good) and len(inspected)==len(INSPECT) and all(inspected) else 'CUP_PREVIEW_FUSION_REVIEW')


def self_test():
    c=dict(name='paper_cup',confidence=.82,bbox=[10,10,40,80]);d=dict(c,name='defect',confidence=.81);n=dict(c,bbox=[60,10,90,80]);u=dict(d,bbox=[60,10,90,80]);
    g,e=group_detections([c,d,n],100,100);assert len(g)==2 and not e and g[0]['defect_candidate'] and len(g[0]['raw_evidence'])==2
    g,e=group_detections([d],100,100);assert g[0]['yolo_type']=='UNKNOWN' and not e
    assert group_detections([c,n],100,100)[1]==[]
    assert group_detections([c,d,d],100,100)[1]
    assert group_detections([c,c,d],100,100)[1]
    assert group_detections([c,dict(d,name='wood_cube')],100,100)[1]
    assert len(group_detections([c,u],100,100)[0])==2
    assert group_detections([dict(d,confidence=.49)],100,100)[0]==[]
    v=dict(target_visible='YES',object_type='paper_cup',shape_deformation='YES',reason='fold')
    assert validate(v)=='DEFECT_VISIBLE' and fused_type(g[0],v)=='paper_cup'
    assert validate(dict(v,shape_deformation='NO'))=='NORMAL_VISIBLE'
    assert validate(dict(v,shape_deformation='UNKNOWN'))=='UNKNOWN'
    assert validate(dict(v,target_visible='NO'))=='UNKNOWN'
    assert fused_type(g[0],dict(v,object_type='other'))=='UNKNOWN'
    try:validate(dict(v,shape_deformation='maybe'))
    except ValueError:pass
    else:raise AssertionError('invalid VLM response accepted')
    assert score([])['status']=='CUP_PREVIEW_FUSION_REVIEW'
    print('[SELF TEST] 15 synthetic checks passed; no YOLO/VLM inference or motion',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return 0
    import cv2
    import numpy as np
    root=BASE.parents[1];sys.path.insert(0,str(root))
    from vision import YoloSensor
    from l3_quality_probe import raw_decode
    from l3_integrated_quality_v3 import request_vlm
    url=os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435').rstrip('/')
    u=urlsplit(url)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1') or not u.port or u.path or u.query or u.fragment or u.username or u.password:raise ValueError('Loopback Ollama URL required')
    src=BASE/'cup_db_preview_v3_runs'
    for path in [root/'models'/'best.onnx',root/'models'/'data.yaml',*(src/n for n in FILES)]:
        if not path.is_file():raise FileNotFoundError(path)
    sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml');sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
    out=BASE/'cup_db_fusion_probe_v1_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    rows=[];report=dict(status='BLOCKED',scope='standalone V3 preview; selected 8 crops; generic defect association; no depth, no motion',rows=rows,hardware_motion_authorized=False,motion_authorized=False)
    def emit(tag,r):print(tag,json.dumps(r,ensure_ascii=False),flush=True)
    def persist():(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    def save(name,img):
        ok,b=cv2.imencode('.png',img)
        if not ok:raise ValueError('PNG encode failed')
        path=out/name;path.write_bytes(b.tobytes());return path
    try:
        for index,name in enumerate(FILES,1):
            bgr=cv2.imdecode(np.frombuffer((src/name).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            if bgr is None:raise ValueError('Image decode failed: '+name)
            h,w=bgr.shape[:2];raw=sensor.detect(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))['boxes'];groups,issues=group_detections(raw,w,h)
            row=dict(image=name,groups=groups,issues=issues,raw_boxes=[dict(name=str(b['name']),confidence=float(b['confidence']),bbox=[float(x) for x in b['bbox']]) for b in raw]);rows.append(row)
            emit('[ASSOCIATION]',dict(image=name,groups=groups,issues=issues));persist()
            if name not in INSPECT or issues:continue
            for j,g in enumerate(groups,1):
                x,y,X,Y=g['bbox'];pad=max(5,round(.06*max(X-x,Y-y)));x,y,X,Y=max(0,math.floor(x-pad)),max(0,math.floor(y-pad)),min(w,math.ceil(X+pad)),min(h,math.ceil(Y+pad))
                if any(q is not g and max(0,min(X,q['bbox'][2])-max(x,q['bbox'][0]))*max(0,min(Y,q['bbox'][3])-max(y,q['bbox'][1]))>0 for q in groups):
                    g.update(quality='UNKNOWN',fused_type='UNKNOWN',error='crop overlaps other object');continue
                oid=f'view_{index:02d}_object_{j:02d}';path=save(oid+'.png',bgr[y:Y,x:X]);g['crop_file']=path.name
                try:
                    v,q,s=request_vlm(path,url,PROMPT,SCHEMA,validate,out,oid);g.update(vlm=v,quality=q,fused_type=fused_type(g,v),vlm_s=s)
                except Exception as exc:
                    g.update(quality='UNKNOWN',fused_type='UNKNOWN',error=f'{type(exc).__name__}: {exc}')
                    emit('[INSPECTION ERROR]',g);persist();raise RuntimeError('VLM inspection failed; stop rather than assume quality') from exc
                emit('[FUSION QUALITY]',dict(image=name,object_index=j,**g));persist()
        report.update(score(rows))
    except (Exception,KeyboardInterrupt) as exc:report.update(status='BLOCKED',error=f'{type(exc).__name__}: {exc}');emit('[BLOCKED]',report['error'])
    finally:
        persist();emit('[RESULT]',{k:v for k,v in report.items() if k!='rows'});print('[SAVED]',out,flush=True)
    return 0 if report['status']=='CUP_PREVIEW_FUSION_READY' else 1

