"""Read-only fixed-view cube comparison. Two finite requests, no motion.
Normal reference is also the normal control: not an independent validation.
"""
import argparse, base64, json, os, time, urllib.request
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
BASE=Path(__file__).resolve().parent
ROI=(220,170,420,330)
VALUES=['YES','NO','UNKNOWN']
KEYS=['localized_stain','artificial_mark','shape_damage']
SCHEMA={'type':'object','additionalProperties':False,'required':['target_visible','checks','reason'],'properties':{'target_visible':{'type':'string','enum':VALUES},'checks':{'type':'object','additionalProperties':False,'required':KEYS,'properties':{k:{'type':'string','enum':VALUES} for k in KEYS}},'reason':{'type':'string'}}}
PROMPT='''제조 외관 비교 검사. 한 장의 합성 이미지에서 A(왼쪽)는 정상 기준 원목 큐브이고 B(오른쪽)는 검사 대상이다. 두 사진은 같은 시뮬레이터 조명과 관측 자세다. B만 판정하라. B의 색과 질감이 A와 다르다는 사실만으로 불량이라고 단정하지 말고 국소적인 얼룩 또는 인위적인 흔적을 찾아라. 정상일 수도 불량일 수도 있다. 바닥 격자, 그림자, 조명 차이는 무시한다. 단순한 나뭇결과 얼룩을 구분하기 어려우면 UNKNOWN을 반환한다.
localized_stain: 윗면 또는 옆면에 주변과 구분되는 국소적 변색, 번짐, 불규칙한 오염 경계가 보이는가?
artificial_mark: 원형 테두리, 낙서, 색칠 등 자연스러운 목재 결을 따르지 않는 인위적 흔적이 보이는가?
shape_damage: 모서리 깨짐이나 형상 손상이 보이는가?
각 항목 YES=명확한 이상, NO=보이는 범위에 이상 없음, UNKNOWN=불확실. reason에 B에서 실제 관찰한 색, 위치, 경계 또는 판단할 수 없는 이유를 기록. 사진에 없는 면은 추측하지 않는다. JSON만 반환.'''
def decide(v):
    if not isinstance(v,dict) or set(v)!={'target_visible','checks','reason'}: raise ValueError('Invalid response fields')
    if v['target_visible'] not in VALUES or not isinstance(v['reason'],str) or not v['reason'].strip(): raise ValueError('Invalid response')
    c=v['checks']
    if not isinstance(c,dict) or set(c)!=set(KEYS) or any(x not in VALUES for x in c.values()): raise ValueError('Invalid checks')
    if v['target_visible']!='YES': return 'UNKNOWN'
    if 'YES' in c.values(): return 'DEFECT'
    return 'UNKNOWN' if 'UNKNOWN' in c.values() else 'NORMAL'
def crop(path):
    im=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    if im is None or im.shape[:2]!=(480,640): raise ValueError('Expected 640x480: '+str(path))
    x,y,X,Y=ROI
    return cv2.resize(im[y:Y,x:X],(400,320),interpolation=cv2.INTER_CUBIC)
def pair(a,b):
    out=np.full((364,824,3),235,np.uint8)
    out[44:364,:400]=a; out[44:364,424:]=b
    cv2.putText(out,'A: Reference',(12,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(20,20,20),2,cv2.LINE_AA)
    cv2.putText(out,'B: Target',(436,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(20,20,20),2,cv2.LINE_AA)
    return out
def request(img,url):
    data={'model':'qwen3-vl:8b-instruct','messages':[{'role':'user','content':PROMPT,'images':[base64.b64encode(img).decode('ascii')]}],'format':SCHEMA,'stream':False,'keep_alive':'5m','options':{'temperature':0,'num_ctx':8192,'num_predict':512}}
    req=urllib.request.Request(url.rstrip('/')+'/api/chat',data=json.dumps(data,ensure_ascii=False).encode('utf-8'),headers={'Content-Type':'application/json'})
    t=time.perf_counter()
    with urllib.request.urlopen(req,timeout=60) as resp: raw=json.load(resp)
    v=json.loads(raw['message']['content']); return raw,v,decide(v),round(time.perf_counter()-t,3)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--normal',type=Path,default=BASE/'remaining_quality_runs/20261126_124155_021912_normal_cube/closeup.png')
    p.add_argument('--stained',type=Path,default=BASE/'remaining_quality_runs/20261126_124208_596896_stained_cube/closeup.png')
    p.add_argument('--images-only',action='store_true');p.add_argument('--output',type=Path,default=BASE/'cube_compare_runs'); a=p.parse_args()
    ref=crop(a.normal); out=a.output/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    results=[]
    for name,path,expected in [('normal_cube',a.normal,'NORMAL'),('stained_cube',a.stained,'DEFECT')]:
        img=pair(ref,crop(path)); ok,encoded=cv2.imencode('.png',img)
        if not ok: raise RuntimeError('PNG encoding failed')
        image=encoded.tobytes();(out/(name+'_pair.png')).write_bytes(image)
        r={'case':name,'expected_for_evaluation_only':expected,'source':'manual fixed ROI; shared normal reference; normal self-control','quality':'UNKNOWN','autonomous_quality':'UNKNOWN','motion_authorized':False}
        if not a.images_only:
            try:
                print('[VLM]',name,'one comparison',flush=True)
                raw,v,q,s=request(image,os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435'))
                r.update(quality=q,vlm=v,vlm_s=s,matches_expected=q==expected)
                (out/(name+'_raw.json')).write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
            except Exception as e: r['error']=str(e)
        results.append(r);print('[RESULT]',json.dumps(r,ensure_ascii=False),flush=True)
    (out/'report.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8'); print('[SAVED]',out,flush=True)
    return int(any('error' in r for r in results))
