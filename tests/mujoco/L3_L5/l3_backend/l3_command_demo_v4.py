"""L3 v4 depth-recovered bottle regions with simulation-specific RGB label evidence. L3 two-bottle pilot: cap or label defect fixture; vision-selected target.
Korean rule parser, fresh wrist RGB-D and cap/body inspection, strict physical trials.
Simulator-only identity binding and weld assistance. No hardware interface.
Both destinations validated in v1 for no_cap only. New label fixture unvalidated.
"""
import argparse, itertools, json, math, os, sys, time
from pathlib import Path
from datetime import datetime
from l3_quality_select_probe import parse

BOX_MAP = {'right': 'red', 'left': 'blue'}


def command_gate(command):
    intent = parse(command)
    if not intent:
        return None, 'UNSUPPORTED', None
    if intent['quality_filter'] == 'NORMAL':
        return intent, 'NEEDS_REOBSERVATION', None
    if intent['quality_filter'] == 'ANY':
        return intent, 'CLARIFY', None
    if intent['class'] != 'vita500' or intent['quantity'] != 1 or intent['quality_filter'] != 'DEFECT' or intent['box'] not in BOX_MAP:
        return intent, 'UNSUPPORTED', None
    return intent, 'ACCEPTED_FOR_INSPECTION', BOX_MAP[intent['box']]


def command_self_test():
    cases = [
        ('불량 비타500 한 병을 오른쪽 박스로 옮겨줘', 'ACCEPTED_FOR_INSPECTION', 'red'),
        ('불량 비타500 한 병을 왼쪽 박스로 옮겨줘', 'ACCEPTED_FOR_INSPECTION', 'blue'),
        ('불량품 비타500 하나를 좌측 상자에 넣어주세요', 'ACCEPTED_FOR_INSPECTION', 'blue'),
        ('불량 비타500 1개를 우측 박스로 이동해줘', 'ACCEPTED_FOR_INSPECTION', 'red'),
        ('정상 비타500 한 병을 왼쪽 박스로 옮겨줘', 'NEEDS_REOBSERVATION', None),
        ('비타500 한 병을 오른쪽 박스로 옮겨줘', 'CLARIFY', None),
        ('불량 비타500 두 병을 오른쪽 박스로 옮겨줘', 'UNSUPPORTED', None),
        ('불량 비타500을 가운데 박스로 옮겨줘', 'UNSUPPORTED', None),
        ('탁구공을 왼쪽 박스로 옮겨줘', 'UNSUPPORTED', None),
        ('불량 비타500을 왼쪽 박스로 옮겨줘 그리고 오른쪽으로 옮겨줘', 'UNSUPPORTED', None),
        ('', 'UNSUPPORTED', None),
    ]
    for cmd, expected, box in cases:
        intent, status, actual = command_gate(cmd)
        assert (status, actual) == (expected, box), (cmd, status, actual)
    print(f'{len(cases)} command routing tests passed; no motion')


def choose_observed_defect(rows):
    """Select only from inspected evidence, never fixture type or ordering.
    Other bottle must be clear for both supported defect types, not certified normal.
    """
    if len(rows) != 2 or len({r.get('object_id') for r in rows}) != 2:
        raise ValueError('Two distinct inspected objects required')
    results = []
    for r in rows:
        cap = r.get('cap_status')
        label = {'LABEL_MISSING':'YES','LABEL_PRESENT':'NO'}.get(r.get('label_status'),'UNKNOWN')
        if cap not in ('CAP_PRESENT', 'CAP_MISSING') or label not in ('YES', 'NO'):
            raise ValueError('Uncertain cap/label evidence; reobserve instead')
        defects = (['no_cap'] if cap == 'CAP_MISSING' else []) + (['missing_label'] if label == 'YES' else [])
        results.append((r['object_id'], defects))
    matches = [r for r in results if r[1]]
    if len(matches) != 1:
        raise ValueError('No unique observed cap/label defect')
    target, defects = matches[0]
    other = next(oid for oid, _ in results if oid != target)
    return target, other, defects


def inspection_self_test():
    def row(oid, cap='CAP_PRESENT', label='NO', visible='YES'):
        return {'object_id':oid,'cap_status':cap,'label_status':({'YES':'LABEL_MISSING','NO':'LABEL_PRESENT'}.get(label,'UNKNOWN') if visible=='YES' else 'UNKNOWN')}
    a = row('a'); b = row('b', label='YES'); c = row('b', cap='CAP_MISSING')
    assert choose_observed_defect([a,b]) == ('b','a',['missing_label'])
    assert choose_observed_defect([b,a]) == ('b','a',['missing_label'])
    assert choose_observed_defect([a,c]) == ('b','a',['no_cap'])
    assert choose_observed_defect([a,row('b','CAP_MISSING','YES')]) == ('b','a',['no_cap','missing_label'])
    for bad in ([a,row('b')],[row('a',label='YES'),c],[a,row('b',label='UNKNOWN')],[a,row('b',visible='NO')],[a,row('b',cap='UNKNOWN')],[a,row('a',label='YES')]):
        try: choose_observed_defect(bad)
        except ValueError: pass
        else: raise AssertionError('Unsafe or ambiguous inspection accepted')
    print('10 cap/label selection tests passed; no motion')


def bind_unique(observed, bodies, tolerance_mm=10.):
    if len(observed)!=2 or len(bodies)!=2 or len(set(observed))!=2 or len(set(bodies))!=2:
        raise ValueError('Need exactly two distinct observations and bodies')
    if any(len(p)!=2 or not all(math.isfinite(x) for x in p) for p in [*observed.values(),*bodies.values()]):
        raise ValueError('Invalid XY coordinates')
    if min(math.dist(*observed.values()),math.dist(*bodies.values()))<50:
        raise ValueError('Objects too close for reliable binding')
    keys=list(observed); valid=[]
    for names in itertools.permutations(bodies):
        d=[math.dist(observed[k],bodies[n]) for k,n in zip(keys,names)]
        if max(d)<=tolerance_mm:
            valid.append({k:{'body':n,'xy_error_mm':round(e,3)} for k,n,e in zip(keys,names,d)})
    if len(valid)!=1:raise ValueError('Missing or ambiguous simulator-body binding')
    return valid[0]


MIN_UPRIGHT = .95


def tilt_deg(axis_z):
    if not math.isfinite(axis_z):
        raise ValueError('Non-finite bottle orientation')
    return math.degrees(math.acos(max(-1., min(1., axis_z))))


def verify_upright(axis_z):
    if not math.isfinite(axis_z) or axis_z < MIN_UPRIGHT or axis_z > 1.000001:
        raise ValueError('Bottle upright gate failed: axis_z='+str(axis_z))


def verify_lift(lift_mm, shift_mm, contact, held, axis_z):
    verify_upright(axis_z)
    if not all(math.isfinite(x) for x in (lift_mm, shift_mm)) or lift_mm < 30 or not 0 <= shift_mm <= 5 or not contact or not held:
        raise ValueError('Lift verification failed')


def self_test():
    a={'a':[225,55],'b':[225,-55]}; b={'vita500_b':[225,-55],'vita500':[225,55]}
    assert bind_unique(a,b)['a']['body']=='vita500'
    assert bind_unique(dict(reversed(list(a.items()))),b)['a']['body']=='vita500'
    for aa,bb in [(a,{'x':[225,55]}),(a,{'x':[245,55],'y':[225,-55]}),({'a':[225,55],'b':[225,56]},b),({'a':[float('nan'),55],'b':[225,-55]},b), (a,{'x':[225,55],'y':[225,56]})]:
        try:bind_unique(aa,bb)
        except ValueError:pass
        else:raise AssertionError('Unsafe binding accepted')
    assert abs(tilt_deg(.3810934700739367)-67.6)<.1
    verify_upright(.95); verify_upright(1.)
    verify_lift(30.,5.,True,True,.95)
    for values in [(67.413,.322,True,True,.3810934700739367),(29.9,0,True,True,1),(35,5.01,True,True,1),(35,0,False,True,1),(35,0,True,False,1),(35,0,True,True,float('nan'))]:
        try:verify_lift(*values)
        except ValueError:pass
        else:raise AssertionError('Unsafe lift accepted')
    print('7 binding + 10 upright/lift checks passed; no motion in self-test')


def verify_placement(inside, on_floor, base_contact, detached, clear, shift_mm, speed, angular_speed):
    if not all((inside, on_floor, base_contact, detached, clear)):
        raise ValueError('Placement geometry/contact/release gate failed')
    if not all(math.isfinite(x) for x in (shift_mm,speed,angular_speed)) or not (0<=shift_mm<=5 and 0<=speed<=.020 and 0<=angular_speed<=.30):
        raise ValueError('Placement stability/other bottle gate failed')


def placement_self_test():
    good=[True,True,True,True,True,.322,.005,.05]
    verify_placement(*good)
    for i,bad in enumerate([False,False,False,False,False,5.01,.021,.31]):
        v=good.copy();v[i]=bad
        try:verify_placement(*v)
        except ValueError:pass
        else:raise AssertionError('Invalid placement accepted')
    print('9 placement gate checks passed; no motion in self-test')



def recover_bottle_regions(depth, pos, rot, fovy, paper, size, boxes):
    """Match YOLO seeds to distinct visible above-mat depth components.
    No body names, simulator body poses, or fixture quality are used.
    Returns full visible image boxes; rejects incomplete or ambiguous geometry.
    """
    import cv2
    import numpy as np
    depth=np.asarray(depth,dtype=float); pos=np.asarray(pos,dtype=float); rot=np.asarray(rot,dtype=float).reshape(3,3)
    paper=np.asarray(paper,dtype=float); size=np.asarray(size,dtype=float)
    if depth.ndim!=2 or not 0<float(fovy)<180 or not np.isfinite(np.r_[pos,rot.ravel(),paper,size]).all():
        raise ValueError('Invalid RGB-D camera geometry')
    h,w=depth.shape
    f=.5*h/np.tan(np.deg2rad(fovy/2)); yy,xx=np.ogrid[:h,:w]
    u=(xx+.5-w/2)/f; v=(h/2-yy-.5)/f
    world=np.stack([(r[0]*u+r[1]*v-r[2])*depth+t for r,t in zip(rot,pos)],axis=-1)
    above=world[:,:,2]-paper[2]-size[2]
    mask=np.isfinite(depth)&(depth>0)&(above>.003)&(above<.135)
    for i in range(2):mask &= np.abs(world[:,:,i]-paper[i])<=size[i]+.004
    return match_depth_components(world,mask,above,boxes)


def match_depth_components(world,mask,above,boxes):
    import cv2
    import numpy as np
    h,w=mask.shape
    if len(boxes)!=2:raise ValueError('Exactly two YOLO seeds required')
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    chosen=[];results=[]
    for raw in boxes:
        if len(raw)!=4 or not np.isfinite(raw).all():raise ValueError('Invalid seed box')
        x0,y0,x1,y1=map(int,[np.floor(raw[0]),np.floor(raw[1]),np.ceil(raw[2]),np.ceil(raw[3])])
        if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('Invalid seed extent')
        counts=np.bincount(labels[y0:y1,x0:x1].ravel(),minlength=n); counts[0]=0
        valid=np.flatnonzero(counts>=max(100,.10*counts.sum()))
        if len(valid)!=1:raise ValueError('Depth seed ambiguous or missing')
        k=int(valid[0]);chosen.append(k)
        x,y,bw,bh,pixels=map(int,stats[k]);component=[x,y,x+bw,y+bh]
        if min(x,y,w-x-bw,h-y-bh)<=2:raise ValueError('Depth component touches image boundary; reobserve')
        points=world[labels==k];z=above[labels==k]
        low,high=np.percentile(points,(1,99),axis=0);zlo,zhi=np.percentile(z,(1,99))
        span=high-low
        # Approximate known bottle dimensions: 42 mm body width, 115-120 mm high.
        # Allow perspective, partial surface visibility and sampling error, not merged objects.
        if pixels<300 or not (.090<=zhi<=.135 and zlo<=.060 and zhi-zlo>=.055) or not (.012<=min(span[:2]) and max(span[:2])<=.065):
            raise ValueError('Visible depth component is not a sufficiently complete bottle: '+str({'box':component,'z_mm':[round(float(zlo*1000),2),round(float(zhi*1000),2)],'xy_span_mm':(span[:2]*1000).round(2).tolist()}))
        coverage=float(counts[k]/pixels)
        # Preserve an already good detector box, otherwise expand to the depth bounds.
        # Always include the full measured component, even for a good seed.
        box=[min(x,x0),min(y,y0),max(x+bw,x1),max(y+bh,y1)]
        if min(box[0],box[1],w-box[2],h-box[3])<=2:raise ValueError('Recovered bottle box is clipped')
        results.append({'bbox_xyxy':box,'depth_component_xyxy':component,'seed_coverage':round(coverage,4),'depth_pixels':pixels,'height_range_mm':[round(float(zlo*1000),3),round(float(zhi*1000),3)],'xy_span_mm':(span[:2]*1000).round(3).tolist(),'component_id':k})
    if len(set(chosen))!=2:raise ValueError('Two seeds map to the same depth component')
    a,b=[r['bbox_xyxy'] for r in results]
    if min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1]):raise ValueError('Recovered bottle boxes overlap')
    return results


def depth_roi_self_test():
    import numpy as np
    h,w=300,400
    yy,xx=np.mgrid[:h,:w]
    world=np.stack((xx*.0005,yy*.00018,np.zeros_like(xx,dtype=float)),axis=-1)
    mask=np.zeros((h,w),bool)
    for x in (40,240):
        mask[30:250,x:x+80]=True
        world[30:250,x:x+80,2]=np.linspace(.120,.006,220)[:,None]
    seed=[[55,32,105,95],[240,30,320,250]]
    def call(b=seed,m=mask,wr=world):return match_depth_components(wr,m,wr[:,:,2],b)
    result=call();assert result[0]['bbox_xyxy']==[40,30,120,250] and result[1]['bbox_xyxy']==seed[1]
    assert result[0]['seed_coverage']<.3 and result[1]['seed_coverage']==1
    rev=call(list(reversed(seed)));assert rev[0]['bbox_xyxy']==seed[1]
    merged=mask.copy();merged[40:60,120:240]=True
    clipped=mask.copy();clipped[:30,40:120]=True
    short=mask.copy();short[100:250,40:120]=False
    for boxes,mm in [(seed[:1],mask),([seed[0],seed[0]],mask),([seed[0],[140,50,180,120]],mask),(seed,merged),(seed,clipped),(seed,short)]:
        try:call(boxes,mm)
        except ValueError:pass
        else:raise AssertionError('Unsafe depth ROI accepted')
    # Backprojection check: top-down camera, two independent synthetic components.
    # Pixel-depth geometry is tested separately from synthetic world-mask matching.
    d=np.full((300,400),.4); d[60:220,40:95]=np.linspace(.28,.394,160)[:,None];d[60:220,250:305]=np.linspace(.28,.394,160)[:,None]
    r=recover_bottle_regions(d,[0,0,.4],np.eye(3),13,[0,0,0],[.3,.3,0],[[45,62,90,100],[250,60,305,220]])
    assert r[0]['bbox_xyxy']==[40,60,95,220] and r[1]['bbox_xyxy']==[250,60,305,220]
    print('10 depth ROI checks passed; synthetic RGB-D only; no motion')


def label_color_evidence(rgb, box):
    """Simulation-only appearance test on the lower region of a depth-recovered
    bottle box. No fixture variant, body name or ground-truth quality input.
    Warm saturated foreground is a heuristic, not a general object mask.
    Thresholds calibrated on one supplied two-bottle scene; fail closed.
    """
    import cv2
    import numpy as np
    rgb=np.asarray(rgb)
    if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError('Expected RGB uint8 image')
    if len(box)!=4 or not np.isfinite(box).all():raise ValueError('Invalid label ROI')
    x,y,X,Y=map(int,box);h,w=rgb.shape[:2]
    if not (2<x<X<w-2 and 2<y<Y<h-2 and X-x>=50 and Y-y>=100):
        raise ValueError('Incomplete bottle ROI for label test')
    top=y+int(.52*(Y-y));bottom=y+int(.93*(Y-y))
    crop=rgb[top:bottom,x:X].copy()
    hue,sat,val=cv2.split(cv2.cvtColor(crop,cv2.COLOR_RGB2HSV))
    valid=(sat>90)&(hue<45)&(val>8)&(val<200)
    n=int(valid.sum()); coverage=float(valid.mean())
    bright=float(np.mean(val[valid]>75)) if n else None
    dark=float(np.mean(val[valid]<=45)) if n else None
    status='UNKNOWN'
    if n>=500 and coverage>=.25:
        if bright>=.25:status='LABEL_PRESENT'
        elif bright<=.05 and dark>=.80:status='LABEL_MISSING'
    metrics={'label_status':status,'roi_xyxy':[x,top,X,bottom], 'valid_pixels':n,
             'valid_fraction':coverage,'bright_fraction':bright,'dark_fraction':dark,
             'scope':'simulation-specific RGB lower-body heuristic; calibrated on one pair',
             'thresholds':{'bright_v_gt':75,'dark_v_le':45,'present_bright_fraction_min':.25,
                           'missing_bright_fraction_max':.05,'missing_dark_fraction_min':.80,
                           'min_valid_pixels':500,'min_valid_fraction':.25}}
    return metrics,crop,valid


def label_self_test():
    import numpy as np
    box=[10,10,110,210];image=np.full((230,130,3),225,np.uint8)
    def trial(color, bright_part=0, cap=False):
        a=image.copy();a[114:196,20:100]=color
        if bright_part:a[114:114+bright_part,20:100]=[120,75,10]
        if cap:a[10:65,20:100]=[180,90,10]
        return label_color_evidence(a,box)[0]['label_status']
    assert trial([30,15,5])=='LABEL_MISSING'
    assert trial([30,15,5],cap=True)=='LABEL_MISSING'
    assert trial([30,15,5],bright_part=45)=='LABEL_PRESENT'
    assert trial([30,15,5],bright_part=12)=='UNKNOWN'
    assert trial([225,225,225])=='UNKNOWN'
    assert trial([55,25,8])=='UNKNOWN'
    for bad in ([0,10,110,210],[10,10,110,80],[10,10,110,231]):
        try:label_color_evidence(image,bad)
        except ValueError:pass
        else:raise AssertionError('Bad ROI accepted')
    print('9 lower-body color tests passed; synthetic RGB only; no motion')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--execute',action='store_true',help='Allow motion only inside MuJoCo after all gates pass');p.add_argument('--max-candidates',type=int,default=48);p.add_argument('--max-drop-candidates',type=int,default=96);p.add_argument('--command',type=str);p.add_argument('--variant',choices=['missing_label','no_cap'],default='missing_label',help='Fixture construction only, never selection');p.add_argument('--inspect-only',action='store_true');args=p.parse_args()
    if not 1<=args.max_candidates<=100:p.error('--max-candidates must be 1..100')
    if not 1<=args.max_drop_candidates<=200:p.error('--max-drop-candidates must be 1..200')
    if args.self_test:self_test();placement_self_test();command_self_test();inspection_self_test();depth_roi_self_test();label_self_test();return 0
    if args.execute and args.inspect_only:p.error('--inspect-only and --execute are mutually exclusive')
    command=args.command if args.command is not None else input('L3 한국어 명령 > ')
    intent,command_status,destination_box=command_gate(command)
    print('[INTENT]',json.dumps({'command':command,'intent':intent,'status':command_status,'destination_box':destination_box,'motion_authorized':False},ensure_ascii=False),flush=True)
    if command_status!='ACCEPTED_FOR_INSPECTION':
        print('[NO MOTION] Unsupported, ambiguous, or full normal inspection unavailable.',flush=True)
        return 0
    base=Path(__file__).resolve().parent;root=base.parents[1];sys.path.insert(0,str(root))
    import cv2, mujoco, numpy as np
    import dofbot_sim as sim, scene_objects as scene
    from vision import YoloSensor,locate_on_mat
    from camera_pose import fit_pose
    from object_pick import ObjectPlanner,GRIP_CHECKS,UPRIGHT_LIFT_CHECK,motion_pose,FRAME_INTERVAL,both_pads_touch,plan_box_drop,_on_box_floor
    from l3_mixed_scene_probe import pair_scene,scene_records
    from l3_quality_probe import raw_decode
    from l3_mixed_quality_probe import rectangles,intersects
    from l3_cap_probe import inspect
    from l3_wrist_identity_probe import match_xy
    from queue import Empty
    out=base/'l3_command_v4_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report={'scope':'rule-based command; fixed two-bottle fixture; fresh MuJoCo wrist observations; simulator-only body binding and physical validation; no hardware','status':'BLOCKED','execute_requested':args.execute,'simulation_motion_started':False,'hardware_motion_authorized':False,'box_placement_validated':False,'min_upright_axis_z':MIN_UPRIGHT,'candidate_budget':args.max_candidates,'candidate_trials':[],'drop_trials':[],'drop_candidate_budget':args.max_drop_candidates,'destination':destination_box,'command':command,'intent':intent,'command_status':command_status,'inspection_scope':'cap VLM and simulation-specific lower-body color; full visible depth ROI required; not full normal certification','evaluation_fixture_only':args.variant}
    def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)
    def save(name,rgb):
        if not cv2.imwrite(str(out/name),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):raise ValueError('Image save failed')
    def persist(): (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    original=sim.add_scene_objects
    # Fixture ONLY: put canonical slot at +Y, preserving previous visible layout.
    # L2 special upright bottle grasp logic is keyed to name vita500.
    # If observed defect binds to other body, block instead of assuming target.
    sim.add_scene_objects=lambda assets,world,paper_top,selection:pair_scene(scene,original,assets,world,paper_top,selection,args.variant,True)
    sim.FIXED_POSES={'vita500':(.225,.055,30),'vita500_b':(.225,-.055,30)}
    def run(model,data,arm,safety,viewer,commands):
        sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
        sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        def check_stop():
            if not viewer.is_running():raise RuntimeError('Viewer closed')
            while True:
                try:cmd=commands.get_nowait()
                except Empty:break
                if cmd is None or (isinstance(cmd,str) and cmd in ('quit','reset')):raise RuntimeError('User stopped simulation')
        def observe(fid):
            check_stop();rgb,depth,pos,rot,fovy,paper,size,_=viewer._capture_rgbd()
            h,w=rgb.shape[:2];rec=scene_records(sensor.detect(rgb)['boxes'],fid,w,h)
            save(fid+'.png',rgb);np.save(out/(fid+'_depth.npy'),depth)
            if not rec['two_unclipped_detections']:raise ValueError('Need two full bottle detections')
            rows=rec['objects'];views={}
            report[fid+'_raw_yolo']=[dict(r) for r in rows];persist()
            recovered=recover_bottle_regions(depth,pos,rot,fovy,paper,size,[r['bbox_xyxy'] for r in rows])
            overlay=rgb.copy()
            for row,region in zip(rows,recovered):
                row['yolo_bbox_xyxy']=row['bbox_xyxy'];row['bbox_xyxy']=region['bbox_xyxy'];row['depth_roi']=region
                xa,ya,xb,yb=map(round,row['yolo_bbox_xyxy']);cv2.rectangle(overlay,(xa,ya),(xb,yb),(255,180,0),2)
                xa,ya,xb,yb=row['bbox_xyxy'];cv2.rectangle(overlay,(xa,ya),(xb,yb),(0,255,0),2)
                row['object_id']=fid+'_'+row['object_id']
                emit('[DEPTH ROI]',{'object_id':row['object_id'],'raw_yolo':row['yolo_bbox_xyxy'],**region})
            save(fid+'_depth_roi.png',overlay)
            for row in rows:
                if not .5<=row['confidence']<=1:raise ValueError('Low confidence')
                v=locate_on_mat(row['bbox_xyxy'],depth,pos,rot,fovy,paper,size,homography=None)
                if v is None or len(v.points)<100 or not np.isfinite(v.points).all():raise ValueError('Insufficient depth')
                row['surface_xyz_mm']=(1000*v.center).round(3).tolist();views[row['object_id']]=v
            report[fid]=rows;emit('[OBSERVE]',rows);persist();return rgb,rows,views
        rgb,a,_=observe('a');h,w=rgb.shape[:2]
        url=os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435')
        for i,row in enumerate(a):
            check_stop()
            _,cap=rectangles(row['bbox_xyxy'],w,h)
            if intersects(row['bbox_xyxy'],a[1-i]['bbox_xyxy']) or intersects(cap,a[1-i]['bbox_xyxy']):raise ValueError('Overlapping crop')
            metrics,crop,valid=label_color_evidence(rgb,row['bbox_xyxy'])
            row.update(label_status=metrics['label_status'],label_color=metrics)
            save(row['object_id']+'_label.png',crop)
            save(row['object_id']+'_label_mask.png',np.repeat((valid.astype(np.uint8)*255)[:,:,None],3,axis=2))
            emit('[LABEL COLOR]',{'object_id':row['object_id'],**metrics});persist()
            x0,y0,x1,y1=cap;crop=rgb[y0:y1,x0:x1]
            if not crop.size:raise ValueError('Empty cap crop')
            scale=max(1,256/min(crop.shape[:2]));crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
            fn=row['object_id']+'_cap.png';save(fn,crop);print('[INSPECT]',row['object_id'],'cap',flush=True)
            raw,parsed,status,elapsed=inspect(out/fn,url)
            row.update(cap_status=status,cap_vlm=parsed,cap_s=elapsed,cap_roi=cap)
            (out/(row['object_id']+'_cap_raw.json')).write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8');persist()
        emit('[QUALITY RESULTS]',a)
        _,b,views=observe('b');matches=match_xy(a,b)
        if matches is None:raise ValueError('Static association required')
        target_a,other_a,observed_defects=choose_observed_defect(a)
        pairs={m['first_id']:m['second_id'] for m in matches}
        target=pairs[target_a];other=pairs[other_a]
        report.update(matches=matches,selected_observation=target,selected_defects=observed_defects);emit('[SELECTED]',{'object_id':target,'observed_defects':observed_defects,'destination':destination_box,'motion_authorized':False});persist()
        if args.inspect_only:
            report['status']='INSPECTION_SUCCESS';persist();return
        class UprightPlanner(ObjectPlanner):
            # Both prediction and execution run the SAME physics loop and gates.
            # Geometry-only candidates must also pass a trial on the fresh live state.
            def __init__(self,*a):
                super().__init__(*a);self.searching=True;self.candidates=0;self.drop_candidates=0

            def path(self,*a,**kw):
                path,lift,release=super().path(*a,**kw)
                if not kw.get('upright_cylinder',False):return path,lift,release
                # Try to hold the achieved wrist orientation for the full lift,
                # not just the first two lift-off steps. No object pose is forced.
                idx=next(i for i,(stage,_,_) in enumerate(path) if stage in GRIP_CHECKS)
                pose=path[idx][1].copy();_,rotation=self.pad_fk(pose);rotation=rotation.copy()
                new_lift=[]
                try:
                    for stage,q,duration in lift:
                        center,_=self.pad_fk(q);center=center.copy()
                        pose=self.solve(center,rotation[:,1],0.,q[5],pose,orientation=rotation)
                        new_lift.append((stage,pose,duration))
                except ValueError:
                    # Existing candidate is still allowed ONLY if strict physics passes.
                    return path,lift,release
                return path[:idx+1]+new_lift+[('Checking lift',pose,.40)],new_lift,release

            def predict(self,source,body,start,path,destination=None,protected=()):
                if destination is not None:
                    if destination!=destination_box or protected or source is not data:raise ValueError('Only requested live-state empty destination box supported')
                    if self.drop_candidates>=args.max_drop_candidates:raise RuntimeError('Bounded placement search exhausted')
                    self.drop_candidates+=1
                    check_stop()
                    eq=model.eq_data.copy();entry={'candidate':self.drop_candidates,'stages':[]}
                    try:
                        mujoco.mj_getState(model,source,self.state,self.state_spec)
                        mujoco.mj_setState(model,self.trial,self.state,self.state_spec)
                        mujoco.mj_forward(model,self.trial)
                        entry['metrics']=run_drop(self,self.trial,body,model.body('vita500_b').id,start,path,False,entry['stages'])
                        entry['passed']=True
                        emit('[DROP TRIAL PASS]',{'candidate':self.drop_candidates,**entry['metrics']})
                        return True
                    except ValueError as exc:
                        entry['error']=str(exc);self.rejection=('strict placement trial',str(exc))
                        emit('[DROP TRIAL REJECT]',{'candidate':self.drop_candidates,'error':str(exc),'last_stage':entry['stages'][-1] if entry['stages'] else None})
                        return False
                    finally:
                        model.eq_data[:]=eq;report['drop_trials'].append(entry);persist()
                if protected:raise ValueError('Unexpected protected objects')
                self.blocked_approach=None;self.rejection=('strict upright trial','')
                if self.searching:
                    if self.candidates>=args.max_candidates:raise RuntimeError('Bounded upright candidate search exhausted')
                    self.candidates+=1
                    print('[CANDIDATE TRIAL]',self.candidates,'/',args.max_candidates,flush=True)
                eq=model.eq_data.copy();notes={'candidate':self.candidates,'trials':[]}
                try:
                    # Require reconstructed scene AND current simulation state to pass.
                    sources=[('fitted',source),('live',data)] if source is not data else [('live',data)]
                    for name,state in sources:
                        model.eq_data[:]=eq
                        mujoco.mj_getState(model,state,self.state,self.state_spec)
                        mujoco.mj_setState(model,self.trial,self.state,self.state_spec)
                        mujoco.mj_forward(model,self.trial)
                        trace=[];entry={'scene':name,'stages':trace};notes['trials'].append(entry)
                        try:entry['result']=run_path(self,self.trial,body,model.body('vita500_b').id,start,path,False,trace)
                        except ValueError as exc:
                            entry['error']=str(exc);self.rejection=('strict upright trial',str(exc));return False
                    notes['passed']=True;return True
                finally:
                    model.eq_data[:]=eq
                    report['candidate_trials'].append(notes);persist()
                    if notes.get('passed'):emit('[STRICT TRIAL PASS]',{'candidate':self.candidates})
                    else:
                        last=notes['trials'][-1] if notes['trials'] else {}
                        emit('[STRICT TRIAL REJECT]',{'candidate':self.candidates,'scene':last.get('scene'),'error':last.get('error'),'last_stage':last.get('stages',[None])[-1] if last.get('stages') else None})

        def run_path(planner,state,body,obstacle,start,path,live,trace):
            origin=state.xpos[body].copy();other_origin=state.xpos[obstacle].copy()
            pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
            grip=None;contact_confirmed=False;obstacles={obstacle}|planner.box_ids
            def upright():return float(state.xmat[body].reshape(3,3)[2,2])
            def guard(carrying):
                if np.linalg.norm(state.xpos[obstacle]-other_origin)>.005:raise ValueError('Other bottle moved more than 5 mm')
                if not np.isfinite(state.qpos).all():raise ValueError('Invalid physics state')
                for c in state.contact:
                    if c.efc_address<0:continue
                    u,v=(int(model.geom_bodyid[g]) for g in (c.geom1,c.geom2))
                    if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles) or (carrying and ((u==body and v in obstacles) or (v==body and u in obstacles))):raise ValueError('Unexpected obstacle contact')
            for stage,q,duration in path:
                check_stop()
                row={'stage':stage,'start_axis_z':upright(),'min_axis_z':upright()};trace.append(row)
                if live:print('[MOVE]',stage,flush=True)
                count=max(1,round(duration/dt));first=pose.copy()
                for i in range(count):
                    if live and i%frame_steps==0:check_stop();frame_started=time.monotonic()
                    following,_=motion_pose(first,q,duration,(i+1)*dt)
                    vel=(following-pose)/dt;arm.set_pose(state,pose,vel);mujoco.mj_step(model,state);pose=following
                    if (i+1)%frame_steps==0 or i+1==count:
                        arm.set_pose(state,pose,vel);mujoco.mj_forward(model,state)
                        axis=upright();row['min_axis_z']=min(row['min_axis_z'],axis);row['last_axis_z']=axis;row['last_tilt_deg']=round(tilt_deg(axis),3)
                        guard(grip is not None)
                        if grip is not None:verify_upright(axis)
                        if live:
                            viewer.draw(stage,pose);time.sleep(max(0,FRAME_INTERVAL-(time.monotonic()-frame_started)))
                arm.set_pose(state,q,np.zeros_like(q));pose=q.copy();mujoco.mj_forward(model,state);guard(grip is not None)
                axis=upright();row['end_axis_z']=axis;row['end_tilt_deg']=round(tilt_deg(axis),3);row['min_axis_z']=min(row['min_axis_z'],axis)
                if stage in GRIP_CHECKS or stage in GRIP_CHECKS.values():
                    verify_upright(axis)
                    if not both_pads_touch(model,state,body):raise ValueError('Both pad contacts not confirmed')
                    planner.confirm_grip(state,body,stage);contact_confirmed=True;grip=planner.upright_grip_reference(state,body)
                    row['assisted_weld_active']=bool(planner.retained(state,body))
                elif grip is not None:
                    verify_upright(axis)
                    if stage in (UPRIGHT_LIFT_CHECK,'Checking lift'):planner.check_upright_lift(state,body,grip)
                if live:emit('[STAGE]',row);persist()
            lift=float((state.xpos[body,2]-origin[2])*1000);shift=float(np.linalg.norm(state.xpos[obstacle]-other_origin)*1000);held=bool(planner.holding(state,body));axis=upright()
            metrics={'lift_mm':round(lift,3),'other_bottle_shift_mm':round(shift,3),'both_pads_confirmed':contact_confirmed,'held':held,'upright_axis_z':axis,'tilt_deg':round(tilt_deg(axis),3),'assisted_weld_active':bool(planner.retained(state,body))}
            if live:report.update(metrics);persist()
            verify_lift(lift,shift,contact_confirmed,held,axis)
            return metrics

        def run_drop(planner,state,body,obstacle,start,path,live,trace):
            # Planning and execution use the identical loop, including extra settling.
            pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
            name=model.body(body).name;box=destination_box;base_geom=model.geom(f'{box}_box_base').id
            obstacles={obstacle}|planner.box_ids
            if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('No verified held bottle')
            released=False
            def upright():return float(state.xmat[body].reshape(3,3)[2,2])
            def shift_mm():return float(np.linalg.norm(state.xpos[obstacle]-other_initial)*1000)
            def contacts():
                return [(int(c.geom1),int(c.geom2)) for c in state.contact if c.efc_address>=0]
            def guard():
                if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Invalid placement physics')
                if shift_mm()>5:raise ValueError('Other bottle moved more than 5 mm')
                if not released:
                    verify_upright(upright())
                    if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('Grip lost during transfer')
                for g,h in contacts():
                    u,v=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                    if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles):raise ValueError('Arm collided with obstacle')
                    if (u==body and v==obstacle) or (v==body and u==obstacle):raise ValueError('Target collided with other bottle')
                    if not released and ((u==body and v in planner.box_ids) or (v==body and u in planner.box_ids)):raise ValueError('Carried bottle collided with box before release')
            guard()
            if sum(stage=='Releasing into box' for stage,_,_ in path)!=1:raise ValueError('Exactly one release stage required')
            full=[*path,('Extra settling verification',path[-1][1].copy(),1.2)]
            for stage,q,duration in full:
                check_stop()
                if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError('Unsafe placement path stage '+stage)
                row={'stage':stage,'start_axis_z':upright(),'min_axis_z':upright()};trace.append(row)
                if live:print('[DROP MOVE]',stage,flush=True)
                if stage=='Releasing into box':
                    guard();planner.release(state,body);released=True
                count=max(1,round(duration/dt));first=pose.copy()
                for i in range(count):
                    if live and i%frame_steps==0:check_stop();frame_started=time.monotonic()
                    following,_=motion_pose(first,q,duration,(i+1)*dt)
                    vel=(following-pose)/dt;arm.set_pose(state,pose,vel);mujoco.mj_step(model,state);pose=following
                    if (i+1)%frame_steps==0 or i+1==count:
                        arm.set_pose(state,pose,vel);mujoco.mj_forward(model,state)
                        axis=upright();row['min_axis_z']=min(row['min_axis_z'],axis);row['last_tilt_deg']=round(tilt_deg(axis),3)
                        guard()
                        if live:viewer.draw(stage,pose);time.sleep(max(0,FRAME_INTERVAL-(time.monotonic()-frame_started)))
                arm.set_pose(state,q,np.zeros_like(q));pose=q.copy();mujoco.mj_forward(model,state);guard()
                row.update(end_axis_z=upright(),end_tilt_deg=round(tilt_deg(upright()),3),released=released)
                if live:emit('[DROP STAGE]',row);persist()
            points=scene.collision_points(model,state,name);floor=float(state.body(f'{box}_box').xpos[2]+2*scene.BASE_HALF_THICKNESS)
            # L2 box test checks XY containment; a tall bottle can protrude above the rim.
            inside=bool(scene.inside_box(model,state,name,box,margin=.007))
            on_floor=bool(_on_box_floor(model,state,name,box) and abs(float(points[:,2].min())-floor)<=.007)
            base_contact=any((g==base_geom and int(model.geom_bodyid[h])==body) or (h==base_geom and int(model.geom_bodyid[g])==body) for g,h in contacts())
            arm_contact=any((int(model.geom_bodyid[g])==body and int(model.geom_bodyid[h]) in planner.arm_bodies) or (int(model.geom_bodyid[h])==body and int(model.geom_bodyid[g]) in planner.arm_bodies) for g,h in contacts())
            detached=bool(released and not planner.retained(state,body) and not planner.holding(state,body))
            velocity=state.joint(name+'_free').qvel
            speed=float(np.linalg.norm(velocity[:3]));angular=float(np.linalg.norm(velocity[3:]))
            metrics={'destination_box':box,'inside_destination_box_xy':inside,'on_box_floor':on_floor,'box_base_contact':base_contact,'detached':detached,'clear_of_arm':not arm_contact,'other_bottle_shift_mm':round(shift_mm(),3),'settled_speed_m_s':speed,'settled_angular_rad_s':angular,'final_tilt_deg':round(tilt_deg(upright()),3),'body_xyz_mm':(state.xpos[body]*1000).round(3).tolist()}
            if live:report['placement_metrics']=metrics;persist()
            verify_placement(inside,on_floor,base_contact,detached,not arm_contact,shift_mm(),speed,angular)
            return metrics

        planner=UprightPlanner(model,arm,safety);start=data.qpos[arm.addresses].copy();geometry=mujoco.MjData(model)
        arm.set_pose(geometry,start,np.zeros_like(start));paper=model.geom('paper');top=float(paper.pos[2]+paper.size[2]);fitted={}
        for i,name in enumerate(('vita500','vita500_b')):geometry.joint(name+'_free').qpos[:]=[3+.25*i,0,.2,1,0,0,0]
        mujoco.mj_forward(model,geometry)
        for oid,slot in ((target,'vita500'),(other,'vita500_b')):
            joint=geometry.joint(slot+'_free');template=scene.collision_points(model,geometry,slot,surface_step=.004)-joint.qpos[:3]
            origin,quat,error=fit_pose('vita500',views[oid],template,top)
            if not np.isfinite(np.r_[origin,quat,error]).all() or error>.012:raise ValueError('Pose fit failed')
            joint.qpos[:]=np.r_[origin,quat];mujoco.mj_forward(model,geometry)
            if geometry.body(slot).xmat.reshape(3,3)[2,2]<.95:raise ValueError('Upright bottles only')
            fitted[oid]={'position_mm':(origin*1000).round(3).tolist(),'fit_error_mm':round(float(error*1000),3)}
        # Ground-truth geometry here is an explicitly simulation-only identity adapter.
        # Do not use simulator body name/pose to select the defective observation.
        bodyxy={n:(data.body(n).xpos[:2]*1000).tolist() for n in ('vita500','vita500_b')}
        binding=bind_unique({k:v['position_mm'][:2] for k,v in fitted.items()},bodyxy)
        report.update(fitted=fitted,binding=binding);emit('[BINDING]',binding)
        if binding[target]['body']!='vita500' or binding[other]['body']!='vita500_b':raise ValueError('Observed target not supported by canonical L2 bottle slot')
        body=model.body('vita500').id;obstacle=model.body('vita500_b').id
        other_initial=data.xpos[obstacle].copy()
        if any(data.eq_active[list(planner.constraints.values())]):raise ValueError('Unexpected existing grip')
        eq_saved=model.eq_data.copy()
        try:
            print('[PLAN] Observation-based grasp path',flush=True)
            path,_,release=planner.plan(geometry,'vita500',start,destination=destination_box)
            previous=start
            for stage,q,duration in path:
                if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(previous,q):raise ValueError('Invalid path stage '+stage)
                previous=q
            model.eq_data[:]=eq_saved
            planner.searching=False
            print('[PREDICT] Check path against actual initial simulation state',flush=True)
            if not planner.predict(data,body,start,path):raise ValueError('Live-state trial rejected: '+str(planner.rejection))
        finally:model.eq_data[:]=eq_saved
        report.update(status='LIVE_PICK_PREDICTED',path=[{'stage':s,'joint_deg':np.rad2deg(q).round(3).tolist(),'duration_s':float(t)} for s,q,t in path]);persist();emit('[PLAN PASS]',{'stages':len(path),'execute_requested':args.execute})
        if not args.execute:return
        check_stop();report.update(simulation_motion_started=True,status='PICK_IN_PROGRESS',live_stages=[]);persist()
        try:
            metrics=run_path(planner,data,body,obstacle,start,path,True,report['live_stages'])
        except ValueError:
            # Save the actual failure pose and keep the original gate unchanged.
            cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.20,0,.10];cam.distance=.48;cam.azimuth=180;cam.elevation=-30
            viewer.renderer.update_scene(data,camera=cam);save('blocked_overview.png',viewer.renderer.render().copy());persist();raise
        pose=path[-1][1].copy();report.update(status='SIM_PICK_SUCCESS',**metrics);emit('[LIFT RESULT]',{'status':report['status'],**metrics});persist()
        cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.20,0,.10];cam.distance=.48;cam.azimuth=180;cam.elevation=-30
        viewer.renderer.update_scene(data,camera=cam);save('lift_overview.png',viewer.renderer.render().copy())
        # Keep successful pick unchanged. Plan placement from the actual held state.
        report.update(pick_status='SIM_PICK_SUCCESS',status='PLANNING_PLACEMENT',drop_stages=[]);persist()
        try:
            check_stop();print('[DROP PLAN]',scene.BOXES[destination_box][0],flush=True)
            angles=[q[5] for stage,q,_ in release if stage=='Opening gripper']
            if not angles:raise ValueError('No release angle from pick planner')
            release_angle=angles[-1] if angles[-1]>pose[5] else 0.
            eq_hold=model.eq_data.copy()
            try:drop=plan_box_drop(planner,data,'vita500',destination_box,pose,release_angle,cup_wall=False)
            finally:model.eq_data[:]=eq_hold
            report['drop_path']=[{'stage':s,'joint_deg':np.rad2deg(q).round(3).tolist(),'duration_s':float(t)} for s,q,t in drop];persist()
            emit('[DROP PLAN PASS]',{'stages':len(drop),'candidate':planner.drop_candidates})
            report['status']='PLACEMENT_IN_PROGRESS';persist()
            result=run_drop(planner,data,body,obstacle,pose,drop,True,report['drop_stages'])
            pose=drop[-1][1].copy();report.update(status='SIM_PICK_PLACE_SUCCESS',box_placement_validated=True,placement_metrics=result)
            emit('[PLACEMENT RESULT]',{'status':report['status'],**result});emit('[L3 RESULT]',{'status':report['status'],'command':command,'intent':intent,'selected_observation':target,'observed_defects':observed_defects,'destination_box':destination_box,'hardware_motion_authorized':False});persist()
        except (ValueError,RuntimeError):
            cam.lookat[:]=[.13,-.08 if destination_box=='red' else .08,.08];cam.distance=.66;viewer.renderer.update_scene(data,camera=cam);save('placement_blocked.png',viewer.renderer.render().copy());persist();raise
        cam.lookat[:]=[.13,-.08 if destination_box=='red' else .08,.08];cam.distance=.66;viewer.renderer.update_scene(data,camera=cam);save('placement_overview.png',viewer.renderer.render().copy())
        deadline=time.monotonic()+2
        while time.monotonic()<deadline and viewer.is_running():viewer.draw('SIM PICK PLACE SUCCESS',pose);time.sleep(.05)
    sim.run_simulation=run;sys.argv=[sys.argv[0]]
    try:sim.main()
    except (Exception,KeyboardInterrupt) as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
    finally:persist();print('[SAVED]',out,flush=True)
    return int(report['status']=='BLOCKED')

