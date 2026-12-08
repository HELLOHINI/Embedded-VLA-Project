"""Align stationary virtual close-up depth images by the observed ball silhouette.
Default: replay saved depth, no MuJoCo, no VLM, no motion. --fresh: original mixed capture.
Only the validated 140 mm / 145 deg / -70 deg camera protocol is supported.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import l3_ball_mixed_probe as mixed
from l3_ball_depth_probe import compare_depth as fixed_compare

BASE = Path(__file__).resolve().parent
DEFAULT_RUN = BASE / 'ball_mixed_runs/20261126_160053_688983'
DEFAULT_REF = BASE / 'ball_depth_runs/20261126_125534_594887/reference'


def silhouette(depth, box):
    h,w = depth.shape
    if not mixed.valid_box(dict(name='pingpong',confidence=1.,bbox=box),w,h):
        raise ValueError('missing or invalid close-up detection')
    a = np.asarray(box,float)
    # Nominal camera-to-centre distance .140 m, 20 mm sphere radius.
    # Depth threshold isolates the foreground at this particular camera geometry.
    pad=16
    x,y=max(0,int(np.floor(a[0]))-pad),max(0,int(np.floor(a[1]))-pad)
    X,Y=min(w,int(np.ceil(a[2]))+pad),min(h,int(np.ceil(a[3]))+pad)
    d=depth[y:Y,x:X]
    near=(np.isfinite(d)&(d>.095)&(d<.145)).astype(np.uint8)
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(near,8)
    if n<2: raise ValueError('no foreground depth component')
    cx,cy=(a[:2]+a[2:])/2
    candidates=[]
    for i in range(1,n):
        l,t,bw,bh,area=map(int,stats[i]); ratio=np.array([bw,bh])/(a[2:]-a[:2])
        if area<1000 or np.any(ratio<.75) or np.any(ratio>1.25): continue
        if l==0 or t==0 or l+bw>=near.shape[1] or t+bh>=near.shape[0]: continue
        fill=area/(bw*bh)
        if not .60<=fill<=.90: continue
        center=np.array([x+l+(bw-1)/2,y+t+(bh-1)/2])
        if np.linalg.norm(center-[cx,cy])>18: continue
        mask=np.zeros((h,w),np.uint8); mask[y:Y,x:X]=(labels==i)
        candidates.append((center,np.array([bw,bh],float),mask))
    if len(candidates)!=1: raise ValueError('ambiguous or clipped depth silhouette')
    return candidates[0]


def aligned_compare(ref, obs, ref_box, obs_box):
    diagnostics={}
    def unknown(reason): return dict(visible_shape='UNKNOWN',reason=reason,registration=diagnostics),None
    if ref.ndim!=2 or ref.shape!=obs.shape: return unknown('incompatible depth images')
    if ref_box is None or obs_box is None:return unknown('missing or ambiguous YOLO association')
    try:
        ca,sa,ma=silhouette(ref,ref_box); cb,sb,mb=silhouette(obs,obs_box)
    except ValueError as e:return unknown(str(e))
    shift=ca-cb; scale=sb/sa
    diagnostics.update(reference_center_px=ca.tolist(),observed_center_px=cb.tolist(),shift_xy_px=shift.tolist(),diameter_ratio=scale.tolist())
    # Translation only: identical camera distance and intrinsics. Do not stretch away defects.
    if np.linalg.norm(shift)>30 or np.max(np.abs(scale-1))>.06:
        return unknown('registration displacement or scale outside bounds')
    M=np.array([[1,0,shift[0]],[0,1,shift[1]]],np.float32)
    h,w=ref.shape
    warped_mask=cv2.warpAffine(mb,M,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)>0
    ma=ma>0
    iou=float(np.count_nonzero(ma&warped_mask)/np.count_nonzero(ma|warped_mask))
    diagnostics['silhouette_iou']=round(iou,4)
    if iou<.92:return unknown('silhouette overlap insufficient after alignment')
    # Missing depth stays invalid; no zero-padding interpreted as a physical surface.
    src=obs.astype(np.float32); src[~np.isfinite(src)|(src<=0)]=np.nan
    aligned=cv2.warpAffine(src,M,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=float('nan'))
    # Use the measured reference silhouette for ring/inner sampling.
    a=np.r_[ca-sa/2,ca+sa/2].tolist()
    metrics,diff=fixed_compare(ref,aligned,a,a)
    metrics['registration']=diagnostics
    return metrics,diff


def self_test():
    mixed.self_test()
    h,w=300,400; yy,xx=np.indices((h,w),dtype=float)
    def render(cx,cy,dent=False,radius=80):
        r=np.hypot(xx-cx,yy-cy)/radius
        d=np.full((h,w),.17,np.float32); mask=r<=1
        d[mask]=.14-.02*np.sqrt(np.maximum(0,1-r[mask]**2))
        if dent:d[r<.34]+=.008*(1-(r[r<.34]/.34)**2)
        return d,[cx-radius,cy-radius,cx+radius,cy+radius]
    ref,a=render(200,150)
    cases=[(212,144,False,80,'NO_DENT_IN_VIEW'),(212,144,True,80,'DENT_DETECTED'),(191,157,True,80,'DENT_DETECTED'),(241,150,False,80,'UNKNOWN'),(200,150,False,68,'UNKNOWN')]
    for x,y,d,r,expected in cases:
        obs,b=render(x,y,d,r); got,_=aligned_compare(ref,obs,a,b)
        assert got['visible_shape']==expected,(got,expected)
    assert aligned_compare(ref,ref,a,None)[0]['visible_shape']=='UNKNOWN'
    assert aligned_compare(ref,ref[:10],a,a)[0]['visible_shape']=='UNKNOWN'
    # Valid geometry but a global offset above the previous ring tolerance is rejected.
    obs,b=render(200,150);obs[obs<.145]+=.004
    assert aligned_compare(ref,obs,a,b)[0]['visible_shape']=='UNKNOWN'
    print('8 additional curved-depth registration tests passed; synthetic only',flush=True)


def replay(run,ref_folder):
    ref,refbox=mixed.load_reference(ref_folder)
    src=json.loads((run/'report.json').read_text(encoding='utf-8'))
    rows=src.get('objects',[])
    if len(rows)!=2 or len({r.get('object_id') for r in rows})!=2:raise ValueError('Expected two saved observations')
    out=BASE/'ball_alignment_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    result=dict(scope='saved depth replay; visible surface only; no robot or VLM',source_run=str(run),motion_authorized=False,hardware_motion_authorized=False,objects=[])
    for old in rows:
        name=old['object_id']
        if name not in ('ball_1','ball_2'):raise ValueError('Unexpected object ID')
        obs=np.load(run/(name+'_depth.npy'),allow_pickle=False)
        b=(old.get('closeup_selected_box') or {}).get('bbox')
        metrics,diff=aligned_compare(ref,obs,refbox,b)
        row=dict(object_id=name,class_verified=old.get('class_verified') is True,**metrics)
        row['observed_quality']='DEFECT' if metrics['visible_shape']=='DENT_DETECTED' else 'UNKNOWN'
        result['objects'].append(row)
        if diff is not None:
            np.save(out/(name+'_residual_mm.npy'),diff,allow_pickle=False)
            heat=cv2.applyColorMap(np.uint8(np.clip(np.nan_to_num(diff,nan=0),0,10)*25.5),cv2.COLORMAP_TURBO)
            cv2.imwrite(str(out/(name+'_residual.png')),heat)
        print('[ALIGNED DEPTH]',json.dumps(row,ensure_ascii=False),flush=True)
    chosen=mixed.choose(result['objects'])
    result.update(status='BALL_SELECTED_FOR_PREVIEW' if chosen else 'BLOCKED',selected_object_id=chosen)
    (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[RESULT]',json.dumps({k:v for k,v in result.items() if k!='objects'},ensure_ascii=False),flush=True);print('[SAVED]',out,flush=True)
    return 0 if chosen else 1


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--fresh',action='store_true');p.add_argument('--swap',action='store_true');p.add_argument('--run',type=Path,default=DEFAULT_RUN);p.add_argument('--reference',type=Path,default=DEFAULT_REF)
    a=p.parse_args()
    if a.self_test:self_test();return 0
    if a.fresh:
        mixed.compare_depth=aligned_compare
        sys.argv=[sys.argv[0],'--reference',str(a.reference)]+(['--swap'] if a.swap else [])
        return mixed.main()
    if a.swap:p.error('--swap requires --fresh')
    return replay(a.run,a.reference)

