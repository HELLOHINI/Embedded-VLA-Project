"""Inspect each bottle in a single saved mixed-scene overview. No motion or cross-view ID matching."""
import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path
from l3_quality_gate_v1 import assess

BASE=Path(__file__).resolve().parent
DEFAULT_RUN='mixed_scene_runs/20261126_130045_926332'

def rectangles(box, w, h):
    if len(box)!=4 or not all(math.isfinite(x) for x in box):
        raise ValueError('Invalid bbox')
    x0,y0,x1,y1=box; bw=x1-x0; bh=y1-y0
    if min(x0,y0,w-x1,h-y1)<=2 or min(bw,bh)<12:
        raise ValueError('Clipped or too-small bbox')
    def rect(a,b,c,d): return [max(0,math.floor(a)),max(0,math.floor(b)),min(w,math.ceil(c)),min(h,math.ceil(d))]
    return rect(x0-.12*bw,y0-.08*bh,x1+.12*bw,y1+.08*bh),rect(x0-.16*bw,y0-.12*bh,x1+.16*bw,y0+.50*bh)

def intersects(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])

def plan(view,w,h):
    objects=view.get('objects',[])
    if view.get('motion_authorized') is not False or view.get('two_unclipped_detections') is not True or len(objects)!=2:
        raise ValueError('Exactly two complete detections required')
    if {o.get('object_id') for o in objects}!={'vita500_1','vita500_2'}:
        raise ValueError('Unexpected or duplicate IDs')
    result=[]
    for i,o in enumerate(objects):
        if o.get('class')!='vita500' or o.get('frame_id')!='overview' or o.get('clipped') is not False or o.get('motion_authorized') is not False:
            raise ValueError('Invalid object provenance')
        full,cap=rectangles(o['bbox_xyxy'],w,h)
        if intersects(full,objects[1-i]['bbox_xyxy']) or intersects(cap,objects[1-i]['bbox_xyxy']):
            raise ValueError('Crop overlaps another bottle; reobserve instead')
        result.append((o,full,cap))
    return result

def self_test():
    def obj(i,b): return dict(object_id=f'vita500_{i}',frame_id='overview',**{'class':'vita500'},bbox_xyxy=b,clipped=False,motion_authorized=False)
    a,b=obj(1,[191,143,270,332]),obj(2,[369,150,449,331])
    def view(a,b): return dict(objects=[a,b],two_unclipped_detections=True,motion_authorized=False)
    r=plan(view(a,b),640,480); assert len(r)==2 and r[0][1]==[181,127,280,348]
    for bad in [view(a,obj(2,[265,145,345,332])),view(a,obj(2,[0,150,90,331])),view(a,obj(1,[369,150,449,331])),view(a,{**b,'frame_id':'wrist'})]:
        try: plan(bad,640,480)
        except ValueError: pass
        else: raise AssertionError('Unsafe crop accepted')
    body={'target_visible':'YES','checks':dict.fromkeys(['no_cap','missing_label','label_damage','shape_damage','stain'],'NO')}
    assert assess('vita500',body=body,cap={'orange_cap':'NO','open_mouth':'YES'})['observed_quality']=='DEFECT'
    assert assess('vita500',body=body,cap={'orange_cap':'YES','open_mouth':'NO'})['observed_quality']=='NORMAL'
    assert assess('vita500',body=body)['observed_quality']=='UNKNOWN'
    print('8 crop/quality tests passed; no motion')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',default=DEFAULT_RUN);p.add_argument('--self-test',action='store_true');p.add_argument('--crop-only',action='store_true'); args=p.parse_args()
    if args.self_test: self_test();return 0
    import cv2
    from l3_quality_probe import inspect_crop
    from l3_cap_probe import inspect as inspect_cap
    src=BASE/args.run
    report=json.loads((src/'report.json').read_text(encoding='utf-8-sig'))
    if report.get('error') or report.get('motion_authorized') is not False: raise ValueError('Invalid source report')
    image=cv2.imread(str(src/'overview.png'))
    if image is None: raise ValueError('Missing overview.png')
    h,w=image.shape[:2]; planned=plan(report['views']['overview'],w,h)
    out=BASE/'mixed_quality_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    rows=[]; errors=0
    url=os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435')
    def save(path,rect):
        x0,y0,x1,y1=rect; crop=image[y0:y1,x0:x1]; scale=max(1,256/min(crop.shape[:2]));crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        if not cv2.imwrite(str(path),crop):raise RuntimeError('Image save failed')
    for o,full,cap in planned:
        oid=o['object_id']; fullpath=out/(oid+'_body.png');cappath=out/(oid+'_cap.png')
        save(fullpath,full);save(cappath,cap)
        row={**o,'source':'saved overview; single-frame ID only','source_run':str(src),'body_roi':full,'cap_roi':cap,'graspable':False,'motion_authorized':False}
        body=cap_result=None
        if not args.crop_only:
            for kind,path in [('body',fullpath),('cap',cappath)]:
                print('[VLM]',oid,kind,flush=True)
                try:
                    if kind=='body':
                        raw,body,_,_,elapsed=inspect_crop(path,'vita500',url);row['body_vlm']=body
                    else:
                        raw,cap_result,status,elapsed=inspect_cap(path,url);row['cap_vlm']=cap_result;row['cap_status']=status
                    row[kind+'_s']=round(elapsed,3)
                    (out/(oid+'_'+kind+'_raw.json')).write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
                except Exception as e:
                    errors+=1;row[kind+'_error']=str(e)
        verdict=assess('vita500',body=body,cap=cap_result)
        row.update(verdict);row['quality']=verdict['observed_quality'];rows.append(row)
        print('[RESULT]',json.dumps(row,ensure_ascii=False),flush=True)
    summary={'source_run':str(src),'scope':'one saved overview; no cross-view matching; no autonomous motion','objects':rows,'errors':errors,'motion_authorized':False}
    (out/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[SUMMARY]',json.dumps({'objects':len(rows),'normal':sum(r['quality']=='NORMAL' for r in rows),'defect':sum(r['quality']=='DEFECT' for r in rows),'unknown':sum(r['quality']=='UNKNOWN' for r in rows),'errors':errors}),flush=True)
    print('[SAVED]',out,flush=True);return int(errors>0)
