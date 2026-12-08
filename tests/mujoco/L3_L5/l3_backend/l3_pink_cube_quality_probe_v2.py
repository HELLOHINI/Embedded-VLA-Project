"""Read-only V3 pink cube integration with corrected VLM inspection prompt.
Preserve existing V5 and all safety/quality gates. Color evidence is diagnostic only.
"""
import json
import sys

CUBE_PROMPT = '''두 이미지 A와 B를 비교하여 원목 큐브 B의 보이는 표면을 검사한다.
A는 정상 갈색 원목 큐브의 기준 이미지이고 B는 검사 대상이다. 두 이미지의 카메라 각도, 밝기, 크기는 다를 수 있다.
정상 기준은 착색되지 않은 갈색/베이지색 원목 표면이다. 자연스러운 나뭇결, 그림자, 투시 차이는 불량이 아니다.
중요: 불량에는 작은 얼룩이나 낙서뿐 아니라 물감, 페인트, 잉크로 칠해진 넓은 영역이나 면 전체의 착색도 포함된다.
B의 표면에 자연 목재 색과 구분되는 분홍색/자홍색 등 인공 착색이 명확히 보이면 artificial_mark=YES로 판정한다. 균일하게 칠해져도 YES이다. 붓질이나 글자, 작은 얼룩이 반드시 있어야 하는 것은 아니다. 착색 때문에 나뭇결이 보이지 않아도 정상의 근거가 아니다.
국소적 얼룩이나 불규칙한 물감 번짐이 명확히 보이면 localized_stain=YES. 면 전체의 균일한 착색만 보이면 localized_stain은 NO일 수 있지만 artificial_mark는 YES이다.
shape_damage는 실제 모서리 파손이나 형상 변형이 보일 때만 YES. 색상만으로 형상 파손을 판정하지 않는다.
B가 잘 보이면 target_visible=YES. 관측할 수 없는 항목이나 조명 때문에 색인지 확신할 수 없는 항목은 UNKNOWN. 착색이나 얼룩이 보이지 않는 경우 해당 항목은 NO. B에 실제로 보이는 증거만 사용한다. 분홍색을 예상한다는 이유만으로 YES를 쓰지 않는다.
JSON만 출력: target_visible, checks(localized_stain, artificial_mark, shape_damage), reason. 각 판별값은 YES/NO/UNKNOWN 중 하나. reason에는 B에서 실제로 관찰한 색과 표면 특징을 간결히 설명한다.'''

def color_metrics(bgr):
    import cv2
    import numpy as np
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError('Invalid RGB crop')
    hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
    h,s,v=cv2.split(hsv)
    # isolated_crop uses neutral RGB(235,235,235) outside the depth-associated target.
    # Exclude near-neutral light background and very dark pixels. Diagnostic only.
    usable=~((s<=18)&(v>=215)) & (v>=30)
    pink=usable & (h>=135)&(h<=179)&(s>=65)&(v>=45)
    n=int(usable.sum()); count=int(pink.sum())
    return dict(usable_pixels=n,pink_pixels=count,pink_fraction=round(count/n,4) if n else None,scope='diagnostic only; provisional HSV ranges, not calibrated')

def self_test():
    import numpy as np
    a=np.full((60,60,3),235,np.uint8)
    a[10:50,10:50]=[80,35,220]
    assert color_metrics(a)['pink_fraction']==1.0
    a[10:50,10:50]=[50,90,140]
    assert color_metrics(a)['pink_fraction']==0.0
    a[:]=235
    assert color_metrics(a)['pink_fraction'] is None
    print('[SELF TEST] 3 synthetic color checks passed; no VLM or motion.')

def main():
    if sys.argv[1:]==['--self-test']:
        self_test();return 0
    import cv2
    import numpy as np
    import l3_integrated_quality_v3 as quality
    import l3_pink_cube_integrated_probe as probe
    old_prompt=quality.CUBE_PROMPT
    original=quality.request_vlm
    def request(path,url,prompt,schema,validate,out,oid):
        if prompt==CUBE_PROMPT:
            try:
                # Existing targeted() saves the isolated RGB-D crop separately from the A/B pair.
                crop=out/(oid+'.png')
                bgr=cv2.imdecode(np.frombuffer(crop.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
                metrics=color_metrics(bgr)
                record=dict(view=oid,**metrics)
                (out/(oid+'_pink_metrics.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
                print('[PINK RGB AUDIT]',json.dumps(record,ensure_ascii=False),flush=True)
            except Exception as exc:
                print('[PINK RGB AUDIT]',json.dumps(dict(view=oid,error=str(exc)),ensure_ascii=False),flush=True)
        return original(path,url,prompt,schema,validate,out,oid)
    try:
        quality.CUBE_PROMPT=CUBE_PROMPT
        quality.request_vlm=request
        print('[PINK QUALITY V2] revised cube-only prompt; HSV audit is not a verdict; no motion',flush=True)
        return probe.main()
    finally:
        quality.CUBE_PROMPT=old_prompt
        quality.request_vlm=original

