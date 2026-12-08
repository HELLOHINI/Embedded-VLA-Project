"""Read-only YOLO evaluation on the V3 cup preview renders. No robot or VLM."""
import argparse
import json
import math
import sys
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).resolve().parent
VIEWS = ('front', 'oblique', 'side', 'opposite', 'top')
FILES = [f'{k}_{v}.png' for k in ('normal','defect') for v in VIEWS] + ['pair.png']


def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]); bb=(b[2]-b[0])*(b[3]-b[1])
    return inter/(aa+bb-inter) if aa+bb>inter else 0.


def evaluate(boxes, width, height, pair=False, threshold=.5):
    valid=[]
    for b in boxes:
        c=float(b['confidence']); xy=[float(x) for x in b['bbox']]
        if len(xy)!=4 or not all(math.isfinite(x) for x in [c,*xy]) or not 0<=c<=1:
            raise ValueError('Invalid detection')
        if c<threshold: continue
        if not (0<=xy[0]<xy[2]<=width+1 and 0<=xy[1]<xy[3]<=height+1):
            raise ValueError('Invalid bbox')
        valid.append(dict(name=str(b['name']),confidence=c,bbox=xy))
    cups=[b for b in valid if b['name']=='paper_cup']
    # Fixture-specific evaluation only: exact class and count, separate pair boxes.
    expected=2 if pair else 1
    ok=len(cups)==expected and len(valid)==expected
    if pair and ok:
        centers=[(b['bbox'][0]+b['bbox'][2])/2 for b in cups]
        ok=min(centers)<width/2<max(centers) and iou(cups[0]['bbox'],cups[1]['bbox'])<.2
    return dict(pass_test=bool(ok),expected_count=expected,cup_count=len(cups),confident_boxes=valid,
                cup_confidences=[round(b['confidence'],6) for b in cups])


def self_test():
    a=dict(name='paper_cup',confidence=.8,bbox=[10,10,40,80]); b=dict(a,bbox=[60,10,90,80])
    assert evaluate([a],100,100)['pass_test']
    assert not evaluate([],100,100)['pass_test']
    assert not evaluate([dict(a,name='defect')],100,100)['pass_test']
    assert not evaluate([dict(a,confidence=.49)],100,100)['pass_test']
    assert evaluate([a,b],100,100,True)['pass_test']
    assert not evaluate([a,a],100,100,True)['pass_test']
    assert not evaluate([a,b],100,100)['pass_test']
    assert not evaluate([a,dict(b,name='wood_cube')],100,100)['pass_test']
    print('[SELF TEST] 8 synthetic evaluation checks passed; no YOLO inference')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test: self_test();return 0
    import cv2
    import numpy as np
    root=BASE.parents[1]
    sys.path.insert(0,str(root))
    from vision import YoloSensor
    from l3_quality_probe import raw_decode
    src=BASE/'cup_db_preview_v3_runs'
    for path in [root/'models'/'best.onnx',root/'models'/'data.yaml',*(src/name for name in FILES)]:
        if not path.is_file():raise FileNotFoundError(path)
    sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
    sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
    out=BASE/'cup_db_yolo_probe_v1_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    rows=[]
    for name in FILES:
        bgr=cv2.imdecode(np.frombuffer((src/name).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if bgr is None:raise ValueError('Image decode failed: '+name)
        h,w=bgr.shape[:2]
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        boxes=sensor.detect(rgb)['boxes']
        result=evaluate(boxes,w,h,name=='pair.png')
        result['image']=name
        result['raw_boxes']=[dict(name=str(b['name']),confidence=float(b['confidence']),bbox=[float(x) for x in b['bbox']]) for b in boxes]
        rows.append(result)
        for box in result['confident_boxes']:
            x,y,X,Y=map(round,box['bbox']);color=(30,180,30) if box['name']=='paper_cup' else (30,30,230)
            cv2.rectangle(bgr,(x,y),(X,Y),color,2)
            cv2.putText(bgr,f"{box['name']} {box['confidence']:.2f}",(x,max(15,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
        ok,encoded=cv2.imencode('.png',bgr)
        if not ok:raise ValueError('Image encode failed')
        (out/name).write_bytes(encoded.tobytes())
        print('[YOLO VIEW]',json.dumps({k:v for k,v in result.items() if k!='raw_boxes'},ensure_ascii=False),flush=True)
    summary={k:dict(passed=sum(r['pass_test'] for r in rows if r['image'].startswith(k+'_')),total=5) for k in ('normal','defect')}
    summary['pair']=rows[-1]['pass_test']
    status='CUP_PREVIEW_YOLO_READY' if all(r['pass_test'] for r in rows) else 'CUP_PREVIEW_YOLO_REVIEW'
    report=dict(status=status,scope='fixed standalone preview renders, not workcell, no VLM, no motion',threshold=.5,summary=summary,rows=rows)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[RESULT]',json.dumps(dict(status=status,**summary),ensure_ascii=False),flush=True)
    print('[SAVED]',out,flush=True)
    return 0 if status=='CUP_PREVIEW_YOLO_READY' else 1

