"""Fixed-view RGB-D pilot. Three captures, no motion and no VLM requests.
Normal reference and test use the same scene recipe; not independent evaluation.
All depth quantities are metric camera-axis depth (m), not physical dent depth.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import numpy as np


def compare_depth(ref, obs, ref_box, obs_box):
    import cv2
    def unknown(reason):
        return {'visible_shape': 'UNKNOWN', 'reason': reason}
    if ref.ndim != 2 or ref.shape != obs.shape:
        return unknown('incompatible depth images'), None
    if ref_box is None or obs_box is None:
        return unknown('missing or ambiguous YOLO association'), None
    a, b = np.asarray(ref_box, float), np.asarray(obs_box, float)
    if a.shape != (4,) or b.shape != (4,) or not np.isfinite([a,b]).all():
        return unknown('invalid bounding boxes'), None
    center=(a[:2]+a[2:])/2
    radii=(a[2:]-a[:2])/2
    if np.min(radii)<20 or np.max(np.abs((b[:2]+b[2:])/2-center))>4 or np.max(np.abs((b[2:]-b[:2])/(2*radii)-1))>.10:
        return unknown('fixed-view registration check failed'), None
    h,w=ref.shape
    if np.any(a[:2]<2) or a[2]>w-2 or a[3]>h-2:
        return unknown('reference ball clipped'), None
    y,x=np.indices(ref.shape)
    r=np.sqrt(((x-center[0])/radii[0])**2+((y-center[1])/radii[1])**2)
    inner=r<=.70
    ring=(r>=.78)&(r<=.88)
    valid=np.isfinite(ref)&np.isfinite(obs)&(ref>0)&(obs>0)
    if (valid&inner).sum()<.95*inner.sum() or (valid&ring).sum()<.95*ring.sum():
        return unknown('insufficient valid depth'),None
    diff=(obs.astype(float)-ref.astype(float))*1000
    offset=float(np.median(diff[ring&valid]))
    diff-=offset
    vals=diff[inner&valid]
    ring_p95=float(np.percentile(np.abs(diff[ring&valid]),95))
    if abs(offset)>3 or ring_p95>2:
        return unknown('depth alignment or outer surface mismatch'),diff
    mask=(inner&valid&(diff>=2.0)).astype('uint8')
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    largest=int(stats[1:,cv2.CC_STAT_AREA].max()) if len(stats)>1 else 0
    fraction=largest/len(vals)
    p95=float(np.percentile(vals,95)); abs95=float(np.percentile(np.abs(vals),95))
    if fraction>=.05 and p95>=2.0:
        state='DENT_DETECTED'
    elif abs95<=1.0 and fraction<.01:
        state='NO_DENT_IN_VIEW'
    else:
        state='UNKNOWN'
    return dict(visible_shape=state, depth_residual_p95_mm=round(p95,3),
                absolute_residual_p95_mm=round(abs95,3), ring_offset_mm=round(offset,3),
                ring_abs_residual_p95_mm=round(ring_p95,3),
                largest_positive_region_fraction=round(fraction,4),
                thresholds={'positive_residual_mm':2.0,'min_region_fraction':.05,'clear_abs_p95_mm':1.0}),diff


def capture(case, out):
    import cv2
    import mujoco
    base=Path(__file__).resolve().parent
    root=base.parents[1]
    sys.path.insert(0,str(root))
    import dofbot_sim as sim
    import scene_objects as scene
    from vision import YoloSensor
    from l3_quality_probe import raw_decode
    from l3_remaining_quality_probe import select_box
    from l3_defect_variants_preview import install
    if case=='dented_ball':
        install(scene,sim,'dented_ball')
    out.mkdir(parents=True,exist_ok=False)
    meta={'case':case,'source':'virtual free camera; known fixed scene position for framing only',
          'distance_m':.14,'azimuth_deg':145.,'elevation_deg':-70.,'motion_authorized':False}
    def once(model,data,arm,safety,viewer,commands):
        cam=mujoco.MjvCamera()
        cam.type=mujoco.mjtCamera.mjCAMERA_FREE
        x,y=sim.FIXED_POSES['pingpong'][:2]
        paper=model.geom('paper')
        cam.lookat[:]=[x,y,float(paper.pos[2]+paper.size[2])+.020]
        cam.distance=.14; cam.azimuth=145.; cam.elevation=-70.
        renderer=viewer.renderer
        renderer.update_scene(data,camera=cam)
        rgb=renderer.render().copy()
        renderer.enable_depth_rendering()
        try:
            depth=renderer.render().copy()
        finally:
            renderer.disable_depth_rendering()
        if not cv2.imwrite(str(out/'rgb.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
            raise RuntimeError('RGB save failed')
        np.save(out/'depth_m.npy',depth,allow_pickle=False)
        sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
        sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        boxes=sensor.detect(rgb)['boxes']
        selected,reason=select_box(boxes,'pingpong',rgb.shape[1],rgb.shape[0])
        meta.update(raw_boxes=boxes,selected_box=selected,selection_reason=reason)
        (out/'capture.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        print('[CAPTURE]',out,flush=True)
    sim.run_simulation=once
    sys.argv=[sys.argv[0]]
    sim.main()
    if not (out/'capture.json').is_file():
        raise RuntimeError('capture did not finish')


def self_test():
    n=200; y,x=np.indices((n,n)); r=np.hypot(x-100,y-100)
    ref=np.full((n,n),.14,dtype=float)
    box=[40,40,160,160]
    d=ref.copy(); d[r<24]+=.006
    for obs,b,expected in [(ref,box,'NO_DENT_IN_VIEW'),(d,box,'DENT_DETECTED'),(d,None,'UNKNOWN'),(ref,[50,50,170,170],'UNKNOWN'),(ref+.01,box,'UNKNOWN')]:
        got,_=compare_depth(ref,obs,box,b)
        assert got['visible_shape']==expected,(got,expected)
    print('5 synthetic depth logic checks passed (not MuJoCo rendering)')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--capture',choices=['normal_ball','dented_ball'])
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.self_test:
        self_test(); return 0
    if args.capture:
        if args.out is None: p.error('--out required')
        capture(args.capture,args.out); return 0
    import cv2
    root=Path(__file__).resolve().parent/'ball_depth_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    root.mkdir(parents=True)
    results=[]
    try:
        for label,case in [('reference','normal_ball'),('normal_test','normal_ball'),('dented_test','dented_ball')]:
            print('[RUN]',label,flush=True)
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--capture',case,'--out',str(root/label)],check=True,timeout=120,stdin=subprocess.DEVNULL)
        def load(label):
            folder=root/label
            m=json.loads((folder/'capture.json').read_text(encoding='utf-8'))
            return np.load(folder/'depth_m.npy',allow_pickle=False), (m.get('selected_box') or {}).get('bbox')
        ref,box=load('reference')
        for label in ('normal_test','dented_test'):
            obs,b=load(label)
            metrics,diff=compare_depth(ref,obs,box,b)
            metrics.update(case=label,motion_authorized=False,autonomous_quality='UNKNOWN',
                           source='matched fixed-view depth reference; visible shape only')
            results.append(metrics)
            if diff is not None:
                np.save(root/label/'depth_residual_mm.npy',diff,allow_pickle=False)
                heat=cv2.applyColorMap(np.uint8(np.clip(np.nan_to_num(diff,nan=0),0,10)*25.5),cv2.COLORMAP_TURBO)
                cv2.imwrite(str(root/label/'depth_residual.png'),heat)
            print('[RESULT]',json.dumps(metrics,ensure_ascii=False),flush=True)
    except Exception as e:
        print('[ERROR]',str(e),flush=True)
        (root/'error.txt').write_text(str(e),encoding='utf-8')
        return 1
    finally:
        (root/'report.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        print('[SAVED]',root,flush=True)
    return 0

