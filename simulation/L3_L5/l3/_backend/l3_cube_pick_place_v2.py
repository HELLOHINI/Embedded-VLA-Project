"""L3 cube pick/place pilot. Simulation only, explicit --execute required."""
import argparse, ast, base64, copy, json, math, os, re, sys, tempfile
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import l3_cube_compare_probe as compare
from l3_quality_probe import raw_decode
from l3_command_demo_v4 import bind_unique, verify_placement, placement_self_test, tilt_deg
from l3_wrist_identity_probe import match_xy
import time
import urllib.request
BASE=Path(__file__).resolve().parent
PATTERN=re.compile(r'불량(?:품)?\s*(?:원목\s*)?큐브\s*(?:한\s*개|하나|1\s*개)?\s*(?:을|를)?\s*(왼쪽|좌측|오른쪽|우측)\s*(?:박스|상자)(?:에|로|으로)\s*(?:옮겨|넣어|보내|이동해)\s*(?:줘|주세요|주십시오)?[.!]?')

def parse_command(text):
    m=PATTERN.fullmatch(text.strip())
    return dict(class_name='wood_cube',quantity=1,quality_filter='DEFECT',box='left' if m[1] in ('왼쪽','좌측') else 'right') if m else None

def texture_bytes():
    tree=ast.parse((BASE/'l3_defect_cube_preview.py').read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TEXTURE' for t in node.targets):
            return base64.b64decode(ast.literal_eval(node.value),validate=True)
    raise ValueError('Missing P13 texture')

def pair_cubes(scene, original, assets, world, paper_top, texture):
    original(assets,world,paper_top,'wood_cube')
    first=world.find("body[@name='wood_cube']")
    if first is None: raise ValueError('Cube fixture unavailable')
    second=copy.deepcopy(first)
    for elem in second.iter():
        if 'name' in elem.attrib: elem.set('name',elem.get('name').replace('wood_cube','wood_cube_b',1))
    world.append(second)
    ET.SubElement(assets,'texture',name='cube_p13',type='2d',file=texture.as_posix())
    ET.SubElement(assets,'material',name='cube_p13',texture='cube_p13',specular='0.03')
    scene._box_print(assets,second,'cube_defect_skin',(.01506,.015,.01506),tuple((i,'cube_p13') for i in range(4)))

def depth_candidates(world,mask,above):
    h,w=mask.shape
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    out=[]
    for k in range(1,n):
        x,y,bw,bh,count=map(int,stats[k]); pts=world[labels==k]
        if count<180 or min(x,y,w-x-bw,h-y-bh)<=2:continue
        lo,hi=np.percentile(pts,(1,99),axis=0); span=hi-lo
        zhi=float(np.percentile(above[labels==k],99))
        if not (.024<=zhi<=.038 and .016<=min(span[:2]) and max(span[:2])<=.049):continue
        out.append({'bbox_xyxy':[x,y,x+bw,y+bh],'depth_pixels':count,'height_mm':round(zhi*1000,3),'xy_span_mm':(span[:2]*1000).round(3).tolist(),'center_xy_mm':((hi[:2]+lo[:2])*500).round(3).tolist()})
    return sorted(out,key=lambda r:r['bbox_xyxy'][0])

def proposals(depth,pos,rot,fovy,paper,size):
    h,w=depth.shape; f=.5*h/np.tan(np.deg2rad(fovy/2)); yy,xx=np.ogrid[:h,:w];u=(xx+.5-w/2)/f;v=(h/2-yy-.5)/f
    world=np.stack([(r[0]*u+r[1]*v-r[2])*depth+t for r,t in zip(np.asarray(rot).reshape(3,3),pos)],axis=-1)
    above=world[:,:,2]-paper[2]-size[2]
    mask=np.isfinite(depth)&(depth>0)&(above>.003)&(above<.045)
    for i in range(2):mask &= np.abs(world[:,:,i]-paper[i])<=size[i]+.003
    return depth_candidates(world,mask,above)

def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def verified(boxes,roi):
    # Require substantial coverage of the depth candidate, not merely a nearby class hit.
    valid=[]
    for b in boxes:
        bb=b['bbox']; area=(bb[2]-bb[0])*(bb[3]-bb[1]); inter=overlap(bb,roi); ra=(roi[2]-roi[0])*(roi[3]-roi[1])
        if b['name']=='wood_cube' and b['confidence']>=.5 and area>0 and inter/area>=.65 and inter/ra>=.35:valid.append(b)
    return max(valid,key=lambda b:b['confidence']) if valid else None

def choose(rows):
    if len(rows)!=2 or len({r['object_id'] for r in rows})!=2:return None
    if sorted(r['surface_state'] for r in rows)!=['CLEAR','MARK']:return None
    return next(r['object_id'] for r in rows if r['surface_state']=='MARK')

def surface_state(v):
    compare.decide(v)
    if v['target_visible']!='YES':return 'UNKNOWN'
    a,b=(v['checks'][k] for k in ('localized_stain','artificial_mark'))
    if 'YES' in (a,b):return 'MARK'
    return 'CLEAR' if a==b=='NO' else 'UNKNOWN'

def format_crop(bgr):
    # Preserve proportions. compare.pair expects 400x320 panels.
    h,w=bgr.shape[:2];scale=min(400/w,320/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale));im=cv2.resize(bgr,(nw,nh),interpolation=cv2.INTER_CUBIC)
    canvas=np.full((320,400,3),235,np.uint8);x=(400-nw)//2;y=(320-nh)//2;canvas[y:y+nh,x:x+nw]=im;return canvas

def self_test():
    assert parse_command('불량 원목 큐브 한 개를 오른쪽 박스로 옮겨줘')['box']=='right'
    assert parse_command('불량 큐브 하나를 좌측 상자에 넣어주세요')['box']=='left'
    assert parse_command('불량 큐브 두 개를 왼쪽 박스로 옮겨줘') is None
    assert parse_command('정상 큐브를 오른쪽 박스로 옮겨줘') is None
    mask=np.zeros((80,100),bool);world=np.zeros((80,100,3));above=np.zeros((80,100));yy,xx=np.mgrid[:20,:20]
    for x in (10,65):
        sl=np.s_[20:40,x:x+20];mask[sl]=True;world[sl]=np.stack((xx*.0015+x*.001,yy*.0015,np.full_like(xx,.03,dtype=float)),axis=-1);above[sl]=.03
    rs=depth_candidates(world,mask,above);assert len(rs)==2 and rs[0]['bbox_xyxy']==[10,20,30,40]
    assert len(depth_candidates(world,mask,above*.5))==0
    b=dict(name='wood_cube',confidence=.9,bbox=[10,20,30,40]);assert verified([b],rs[0]['bbox_xyxy'])==b
    assert verified([b],rs[1]['bbox_xyxy']) is None
    assert verified([dict(b,confidence=.3)],rs[0]['bbox_xyxy']) is None
    assert verified([dict(b,name='pingpong')],rs[0]['bbox_xyxy']) is None
    assert choose([dict(object_id='a',surface_state='CLEAR'),dict(object_id='b',surface_state='MARK')])=='b'
    assert choose([dict(object_id='a',surface_state='UNKNOWN'),dict(object_id='b',surface_state='MARK')]) is None
    assert choose([dict(object_id='a',surface_state='MARK'),dict(object_id='b',surface_state='MARK')]) is None
    assert format_crop(np.zeros((80,120,3),np.uint8)).shape==(320,400,3)
    assert texture_bytes().startswith(b'\x89PNG')
    print('15 cube command, depth proposal, YOLO association and selection checks passed; no motion')

def canonical_cube_names(world):
    # The original L2 planner has a wood_cube-specific path. Both cubes have
    # the same physical geometry; swap names only in fixture construction.
    first=world.find("body[@name='wood_cube']")
    second=world.find("body[@name='wood_cube_b']")
    if first is None or second is None:raise ValueError('Missing cube pair')
    for body in (first,second):
        for elem in body.iter():
            n=elem.get('name','')
            if n=='wood_cube_b' or n.startswith('wood_cube_b_'):
                elem.set('name','wood_cube'+n[len('wood_cube_b'):])
            elif n=='wood_cube' or n.startswith('wood_cube_'):
                elem.set('name','wood_cube_b'+n[len('wood_cube'):])

def cube_lift_gate(lift,shift,contact,held):
    if not (math.isfinite(lift) and math.isfinite(shift) and lift>=30 and 0<=shift<=5 and contact and held):
        raise ValueError('Cube lift gate failed')

def execution_tests():
    cube_lift_gate(35,.4,True,True)
    for v in [(29,0,True,True),(35,5.1,True,True),(35,0,False,True),(35,0,True,False),(float('nan'),0,True,True)]:
        try:cube_lift_gate(*v)
        except ValueError:pass
        else:raise AssertionError('Unsafe lift accepted')
    w=ET.fromstring('<worldbody><body name="wood_cube"><freejoint name="wood_cube_free"/><geom name="wood_cube"/></body><body name="wood_cube_b"><freejoint name="wood_cube_b_free"/><geom name="wood_cube_b"/><geom name="cube_defect_skin_0"/></body></worldbody>')
    canonical_cube_names(w)
    assert w[1].get('name')=='wood_cube' and w[1][0].get('name')=='wood_cube_free' and w[1][1].get('name')=='wood_cube'
    assert w[0].get('name')=='wood_cube_b' and w[1][2].get('name')=='cube_defect_skin_0'
    assert bind_unique({'a':[225,-55],'b':[225,55]},{'wood_cube':[225,-55],'wood_cube_b':[225,55]})['a']['body']=='wood_cube'
    assert match_xy([{'object_id':'a','surface_xyz_mm':[225,-55,31]},{'object_id':'b','surface_xyz_mm':[225,55,31]}],[{'object_id':'d','surface_xyz_mm':[225,55,31]},{'object_id':'c','surface_xyz_mm':[225,-55,31]}])[0]['second_id']=='c'
    placement_self_test()
    print('10 cube execution helper checks passed; no motion')

def request_checked(img, url, out, object_id, check_stop=lambda: None):
    """Bounded retry for invalid model replies; never infer missing fields."""
    start=time.perf_counter()
    last_error=None
    for attempt,budget in enumerate((1024,1536,2048),1):
        check_stop()
        payload={'model':'qwen3-vl:8b-instruct','messages':[{'role':'user','content':compare.PROMPT+'\nreason은 관측 근거를 한두 문장, 100자 이내로 간결하게 작성한다. 모든 JSON 필드를 완성한다.','images':[base64.b64encode(img).decode('ascii')]}],'format':compare.SCHEMA,'stream':False,'keep_alive':'5m','options':{'temperature':0,'num_ctx':8192,'num_predict':budget}}
        req=urllib.request.Request(url.rstrip('/')+'/api/chat',data=json.dumps(payload,ensure_ascii=False).encode('utf-8'),headers={'Content-Type':'application/json'})
        print('[VLM REQUEST]',json.dumps({'object_id':object_id,'attempt':attempt,'num_predict':budget}),flush=True)
        # Transport errors remain fail-closed; retry only malformed responses.
        with urllib.request.urlopen(req,timeout=60) as resp: body=resp.read()
        (out/f'{object_id}_attempt_{attempt}_raw.json').write_bytes(body)
        check_stop()
        try:
            raw=json.loads(body)
            if not isinstance(raw,dict) or raw.get('error') or raw.get('done') is not True or raw.get('done_reason')=='length':
                raise ValueError('Incomplete or unsuccessful Ollama response')
            v=json.loads(raw['message']['content'])
            q=compare.decide(v)
        except (ValueError,KeyError,TypeError) as e:
            last_error=f'{type(e).__name__}: {e}'
            info={'object_id':object_id,'attempt':attempt,'error':last_error,'retry':attempt<3}
            (out/f'{object_id}_attempt_{attempt}_error.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
            print('[VLM INVALID]',json.dumps(info,ensure_ascii=False),flush=True)
            continue
        return raw,v,q,round(time.perf_counter()-start,3)
    raise ValueError(f'{object_id}: VLM JSON/schema failed after 3 attempts; reobserve; {last_error}')


def response_tests():
    import io
    from unittest.mock import patch
    good={'target_visible':'YES','checks':dict.fromkeys(compare.KEYS,'NO'),'reason':'Visible surface clear'}
    defect=copy.deepcopy(good);defect['checks']['localized_stain']='YES'
    def packet(v, **kw):
        return json.dumps(dict({'done':True,'done_reason':'stop','message':{'content':json.dumps(v)}},**kw)).encode()
    broken=packet(good,message={'content':'{"reason":"unfinished'})
    bad_schema=packet({'target_visible':'YES'})
    limited=packet(good,done_reason='length')
    def run_case(responses, expected=None):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            with patch.object(urllib.request,'urlopen',side_effect=[io.BytesIO(x) for x in responses]) as mock:
                if expected is None:
                    try:request_checked(b'fake','http://test',dest,'cube')
                    except ValueError:pass
                    else:raise AssertionError('Invalid replies accepted')
                else:assert request_checked(b'fake','http://test',dest,'cube')[2]==expected
                assert mock.call_count==len(responses)
                assert len(list(dest.glob('*_raw.json')))==len(responses)
    run_case([packet(good)],'NORMAL')
    run_case([broken,packet(defect)],'DEFECT')
    run_case([bad_schema,packet(good)],'NORMAL')
    run_case([limited,packet(defect)],'DEFECT')
    run_case([broken,bad_schema,limited])
    unknown=copy.deepcopy(good);unknown['checks']['localized_stain']='UNKNOWN'
    run_case([packet(unknown)],'UNKNOWN')
    print('6 mocked VLM response/retry tests passed; no network or motion')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--max-candidates',type=int,default=120);p.add_argument('--max-drop-candidates',type=int,default=120);p.add_argument('--swap',action='store_true');p.add_argument('--command',default='불량 원목 큐브 한 개를 오른쪽 박스로 옮겨줘');p.add_argument('--reference',type=Path,default=BASE/'remaining_quality_runs/20261126_124155_021912_normal_cube/closeup.png');a=p.parse_args()
    if a.self_test:self_test();execution_tests();response_tests();return 0
    if not 1<=a.max_candidates<=300 or not 1<=a.max_drop_candidates<=300:p.error("Candidate budgets must be 1..300")
    intent=parse_command(a.command)
    if not intent:p.error('Only one defective cube and left/right box supported')
    intent['class']=intent.pop('class_name')
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim, scene_objects as scene
    from vision import YoloSensor, locate_on_mat
    from queue import Empty
    import mujoco
    from object_pick import ObjectPlanner, GRIP_CHECKS, motion_pose, FRAME_INTERVAL, both_pads_touch, plan_box_drop, _on_box_floor
    from camera_pose import fit_pose
    ref=compare.crop(a.reference)
    # Reference has a different camera pose; do not imply matched pose.
    compare.PROMPT=compare.PROMPT.replace('두 사진은 같은 시뮬레이터 조명과 관측 자세다.','두 사진은 같은 시뮬레이터에서 얻었지만 관측 각도와 크기가 다를 수 있다. 원근, 크기, 음영 차이를 불량으로 판단하지 않는다.')
    out=BASE/'cube_pick_place_v2_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report={'scope':'two-cube fixture; fresh RGB-D; simulator-only pose binding and physical verification; no hardware','intent':intent,'status':'BLOCKED','motion_authorized':False,'hardware_motion_authorized':False,'evaluation_layout_only':{'swap':a.swap}}
    def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)
    def save(name,bgr):
        ok,buf=cv2.imencode('.png',bgr)
        if not ok:raise ValueError('Image encoding failed')
        (out/name).write_bytes(buf.tobytes());return buf.tobytes()
    with tempfile.TemporaryDirectory(prefix='dofbot_cube_pair_') as d:
        texture=Path(d)/'cube_p13.png';texture.write_bytes(texture_bytes());original=sim.add_scene_objects
        def fixture(assets,world,paper_top,selection):
            pair_cubes(scene,original,assets,world,paper_top,texture)
            canonical_cube_names(world)
        sim.add_scene_objects=fixture
        side=.055 if a.swap else -.055
        sim.FIXED_POSES={'wood_cube':(.225,side,0),'wood_cube_b':(.225,-side,0)}
        def run(model,data,arm,safety,viewer,commands):
            def check_stop():
                if not viewer.is_running():raise RuntimeError('Viewer closed')
                while True:
                    try:cmd=commands.get_nowait()
                    except Empty:break
                    if cmd is None or isinstance(cmd,str) and cmd in ('quit','reset'):raise RuntimeError('User stopped')
            check_stop();rgb,depth,pos,rot,fovy,paper,size,_=viewer._capture_rgbd();save('wrist.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));np.save(out/'wrist_depth.npy',depth)
            sensor=YoloSensor(root/'models/best.onnx',root/'models/data.yaml');sensor.decode=lambda raw,scale,left,top,w,h,detail=False:raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
            full=sensor.detect(rgb)['boxes'];report['full_yolo']=full;emit('[YOLO FULL]',full)
            rows=proposals(depth,pos,rot,fovy,paper,size);report['objects']=rows;emit('[DEPTH CANDIDATES]',rows)
            if len(rows)!=2:raise ValueError('Expected exactly two distinct cube-sized depth components')
            h,w=rgb.shape[:2];annotated=rgb.copy()
            for i,r in enumerate(rows,1):
                check_stop();r['object_id']=f'cube_{i}';r['class_candidate']='wood_cube';r['class']='UNKNOWN';r['motion_authorized']=False;r['quality']='UNKNOWN';bb=r['bbox_xyxy'];x,y,X,Y=bb
                pad=max(5,round(.15*max(X-x,Y-y)));roi=[max(0,x-pad),max(0,y-pad),min(w,X+pad),min(h,Y+pad)];r['roi_xyxy']=roi
                if overlap(roi,rows[1 if i==1 else 0]['bbox_xyxy']):raise ValueError('Cube crops overlap')
                x0,y0,x1,y1=roi;crop=rgb[y0:y1,x0:x1].copy();zoom=max(1.,320/min(crop.shape[:2]));large=cv2.resize(crop,None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
                rerun=sensor.detect(large)['boxes'];mapped=[dict(b,bbox=[b['bbox'][0]/zoom+x0,b['bbox'][1]/zoom+y0,b['bbox'][2]/zoom+x0,b['bbox'][3]/zoom+y0]) for b in rerun]
                r['roi_yolo']=mapped;hit=verified(full,bb);source='full'
                if hit is None:hit=verified(mapped,bb);source='crop'
                r['class_verified']=hit is not None;r['class']='wood_cube' if hit else 'UNKNOWN';r['class_evidence']=source if hit else 'cube-sized geometry only';r['confidence']=hit['confidence'] if hit else None
                obs=locate_on_mat(bb,depth,pos,rot,fovy,paper,size,homography=None)
                if obs is None or len(obs.points)<100 or not np.isfinite(obs.points).all():raise ValueError('Insufficient cube depth')
                r['surface_xyz_mm']=(1000*obs.center).round(3).tolist();r['depth_sample_count']=len(obs.points)
                bgr=cv2.cvtColor(crop,cv2.COLOR_RGB2BGR);save(r['object_id']+'.png',bgr);pair=compare.pair(ref,format_crop(bgr));encoded=save(r['object_id']+'_pair.png',pair)
                emit('[OBSERVE]',r);print('[INSPECT]',r['object_id'],flush=True)
                raw,v,q,s=request_checked(encoded,os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435'),out,r['object_id'],check_stop);(out/(r['object_id']+'_raw.json')).write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
                r.update(vlm=v,observed_quality=q,surface_state=surface_state(v),vlm_s=s);emit('[QUALITY]',r)
                cv2.rectangle(annotated,(x,y),(X,Y),(0,255,0),2);cv2.putText(annotated,r['object_id'],(x,max(15,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
            save('wrist_ids.png',cv2.cvtColor(annotated,cv2.COLOR_RGB2BGR));selected=choose(rows)
            if selected is None:raise ValueError('No unique visible surface mark; reobserve')
            target=next(r for r in rows if r['object_id']==selected)
            status='CUBE_SELECTED_FOR_PREVIEW' if all(r['class_verified'] for r in rows) else 'GEOMETRY_ONLY_QUALITY_PREVIEW'
            report.update(status=status,selected_object_id=selected,surface_xyz_mm=target['surface_xyz_mm'],observed_defects=[k for k,v in target['vlm']['checks'].items() if v=='YES'],destination_box={'left':'blue','right':'red'}[intent['box']],all_classes_verified=all(r['class_verified'] for r in rows))
            destination_box=report['destination_box']
            if not a.execute:return
            if status!='CUBE_SELECTED_FOR_PREVIEW':raise ValueError('Both cubes require YOLO class evidence before motion')
            def persist(): (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            check_stop();rgb2,depth2,pos2,rot2,fovy2,paper2,size2,_=viewer._capture_rgbd()
            save('reobserve.png',cv2.cvtColor(rgb2,cv2.COLOR_RGB2BGR));np.save(out/'reobserve_depth.npy',depth2)
            second=proposals(depth2,pos2,rot2,fovy2,paper2,size2);views={}
            if len(second)!=2:raise ValueError('Expected two new depth components')
            full2=sensor.detect(rgb2)['boxes']
            for i,obj in enumerate(second,1):
                obj['object_id']=f'b_cube_{i}';bb=obj['bbox_xyxy'];x,y,X,Y=bb
                if verified(full2,bb) is None:
                    pad=max(5,round(.15*max(X-x,Y-y)));h,w=rgb2.shape[:2];x0,y0,x1,y1=max(0,x-pad),max(0,y-pad),min(w,X+pad),min(h,Y+pad)
                    roi=[x0,y0,x1,y1]
                    if overlap(roi,second[1 if i==1 else 0]['bbox_xyxy']):raise ValueError('Reobserve crop overlaps other cube')
                    crop=rgb2[y0:y1,x0:x1];zoom=max(1.,320/min(crop.shape[:2]));large=cv2.resize(crop,None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC)
                    mapped=[dict(b,bbox=[b['bbox'][0]/zoom+x0,b['bbox'][1]/zoom+y0,b['bbox'][2]/zoom+x0,b['bbox'][3]/zoom+y0]) for b in sensor.detect(large)['boxes']]
                    if verified(mapped,bb) is None:raise ValueError('Reobserved cube class not verified')
                obj['class']='wood_cube'
                v=locate_on_mat(bb,depth2,pos2,rot2,fovy2,paper2,size2,homography=None)
                if v is None or len(v.points)<100 or not np.isfinite(v.points).all():raise ValueError('Insufficient new cube depth')
                obj['surface_xyz_mm']=(1000*v.center).round(3).tolist();views[obj['object_id']]=v
            matches=match_xy(rows,second)
            if matches is None:raise ValueError('Cube association failed')
            pairs={m['first_id']:m['second_id'] for m in matches};target=pairs[selected];other=next(x for x in views if x!=target)
            report.update(reobserved=second,matches=matches,selected_reobserved_id=target,status='PLANNING_PICK');emit('[ASSOCIATION]',matches);persist()
            start=data.qpos[arm.addresses].copy();geometry=mujoco.MjData(model);arm.set_pose(geometry,start,np.zeros_like(start));paper=model.geom('paper');top=float(paper.pos[2]+paper.size[2])
            for i,name in enumerate(('wood_cube','wood_cube_b')):geometry.joint(name+'_free').qpos[:]=[3+.25*i,0,.2,1,0,0,0]
            mujoco.mj_forward(model,geometry);fitted={}
            # Simulator-only known geometry templates; never use fixture name to choose the defect.
            for oid,slot in ((target,'wood_cube'),(other,'wood_cube_b')):
                joint=geometry.joint(slot+'_free');template=scene.collision_points(model,geometry,slot,surface_step=.004)-joint.qpos[:3]
                origin,quat,error=fit_pose('wood_cube',views[oid],template,top)
                if not np.isfinite(np.r_[origin,quat,error]).all() or error>.012:raise ValueError('Cube pose fit failed')
                joint.qpos[:]=np.r_[origin,quat];mujoco.mj_forward(model,geometry)
                if geometry.body(slot).xmat.reshape(3,3)[2,2]<.8:raise ValueError('Only upright initial cubes supported')
                fitted[oid]={'position_mm':(origin*1000).round(3).tolist(),'fit_error_mm':round(float(error*1000),3)}
            binding=bind_unique({k:v['position_mm'][:2] for k,v in fitted.items()},{n:(data.body(n).xpos[:2]*1000).tolist() for n in ('wood_cube','wood_cube_b')})
            report.update(fitted=fitted,binding=binding);emit('[FIT]',fitted);emit('[BINDING]',binding);persist()
            if binding[target]['body']!='wood_cube' or binding[other]['body']!='wood_cube_b':raise ValueError('Selected object not supported by canonical cube planning slot')
            body=model.body('wood_cube').id;obstacle=model.body('wood_cube_b').id;other_initial=data.xpos[obstacle].copy()
            report.update(candidate_trials=[],drop_trials=[],simulation_motion_started=False)
            def run_path(planner,state,body,obstacle,start,path,live,trace):
                origin=state.xpos[body].copy();other_origin=state.xpos[obstacle].copy()
                pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
                grip=None;contact_confirmed=False;obstacles={obstacle}|planner.box_ids
                def upright():return float(state.xmat[body].reshape(3,3)[2,2])
                def guard(carrying):
                    if np.linalg.norm(state.xpos[obstacle]-other_origin)>.005:raise ValueError('Other cube moved more than 5 mm')
                    if not np.isfinite(state.qpos).all():raise ValueError('Invalid physics state')
                    for c in state.contact:
                        if c.efc_address<0:continue
                        u,v=(int(model.geom_bodyid[g]) for g in (c.geom1,c.geom2))
                        if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles) or ((u==body and v==obstacle) or (v==body and u==obstacle)) or (carrying and ((u==body and v in planner.box_ids) or (v==body and u in planner.box_ids))):raise ValueError('Unexpected obstacle contact')
                for stage,q,duration in path:
                    check_stop()
                    if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError("Unsafe motion path: "+stage)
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
                            if grip is not None and not planner.holding(state,body):raise ValueError("Grip lost during lift")
                            if live:
                                viewer.draw(stage,pose);time.sleep(max(0,FRAME_INTERVAL-(time.monotonic()-frame_started)))
                    arm.set_pose(state,q,np.zeros_like(q));pose=q.copy();mujoco.mj_forward(model,state);guard(grip is not None)
                    axis=upright();row['end_axis_z']=axis;row['end_tilt_deg']=round(tilt_deg(axis),3);row['min_axis_z']=min(row['min_axis_z'],axis)
                    if stage in GRIP_CHECKS or stage in GRIP_CHECKS.values():
                        if not both_pads_touch(model,state,body):raise ValueError('Both pad contacts not confirmed')
                        planner.confirm_grip(state,body,stage);contact_confirmed=True;grip=planner.upright_grip_reference(state,body)
                        row['assisted_weld_active']=bool(planner.retained(state,body))
                    elif grip is not None:
                        if not planner.holding(state,body):raise ValueError("Grip lost during lift")
                    if live:emit('[STAGE]',row);persist()
                lift=float((state.xpos[body,2]-origin[2])*1000);shift=float(np.linalg.norm(state.xpos[obstacle]-other_origin)*1000);held=bool(planner.holding(state,body));axis=upright()
                metrics={'lift_mm':round(lift,3),'other_cube_shift_mm':round(shift,3),'both_pads_confirmed':contact_confirmed,'held':held,'upright_axis_z':axis,'tilt_deg':round(tilt_deg(axis),3),'assisted_weld_active':bool(planner.retained(state,body))}
                if live:report.update(metrics);persist()
                cube_lift_gate(lift,shift,contact_confirmed,held)
                return metrics

            def run_drop(planner,state,body,obstacle,start,path,live,trace,other_initial):
                # Planning and execution use the identical loop, including extra settling.
                pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
                name=model.body(body).name;box=destination_box;base_geom=model.geom(f'{box}_box_base').id
                obstacles={obstacle}|planner.box_ids
                if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('No verified held cube')
                released=False
                def upright():return float(state.xmat[body].reshape(3,3)[2,2])
                def shift_mm():return float(np.linalg.norm(state.xpos[obstacle]-other_initial)*1000)
                def contacts():
                    return [(int(c.geom1),int(c.geom2)) for c in state.contact if c.efc_address>=0]
                def guard():
                    if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Invalid placement physics')
                    if shift_mm()>5:raise ValueError('Other cube moved more than 5 mm')
                    if not released:
                        if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('Grip lost during transfer')
                    for g,h in contacts():
                        u,v=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                        if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles):raise ValueError('Arm collided with obstacle')
                        if (u==body and v==obstacle) or (v==body and u==obstacle):raise ValueError('Target collided with other cube')
                        if not released and ((u==body and v in planner.box_ids) or (v==body and u in planner.box_ids)):raise ValueError('Carried cube collided with box before release')
                guard()
                if sum(stage=='Releasing into box' for stage,_,_ in path)!=1:raise ValueError('Exactly one release stage required')
                full=[*path,('Extra settling verification',path[-1][1].copy(),1.2)]
                for stage,q,duration in full:
                    check_stop()
                    if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError('Unsafe placement path stage '+stage)
                    if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8) or not math.isfinite(duration) or duration<=0 or safety.check_path(pose,q):raise ValueError("Unsafe motion path: "+stage)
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
                metrics={'destination_box':box,'inside_destination_box_xy':inside,'on_box_floor':on_floor,'box_base_contact':base_contact,'detached':detached,'clear_of_arm':not arm_contact,'other_cube_shift_mm':round(shift_mm(),3),'settled_speed_m_s':speed,'settled_angular_rad_s':angular,'final_tilt_deg':round(tilt_deg(upright()),3),'body_xyz_mm':(state.xpos[body]*1000).round(3).tolist()}
                if live:report['placement_metrics']=metrics;persist()
                verify_placement(inside,on_floor,base_contact,detached,not arm_contact,shift_mm(),speed,angular)
                return metrics


            class CubePlanner(ObjectPlanner):
                def __init__(self,*a):
                    super().__init__(*a);self.pick_count=0;self.drop_count=0
                def predict(self,source,body_id,pose,path,destination=None,protected=()):
                    if body_id!=body or protected:raise ValueError('Unsupported planning target or occupied box')
                    if destination is not None and destination!=destination_box:raise ValueError('Wrong destination')
                    drop=destination is not None
                    key='drop_trials' if drop else 'candidate_trials'
                    if drop:
                        self.drop_count+=1;number=self.drop_count;budget=a.max_drop_candidates
                    else:
                        self.pick_count+=1;number=self.pick_count;budget=a.max_candidates
                    if number>budget:raise RuntimeError('Bounded candidate search exhausted: '+key)
                    self.blocked_approach=None;self.rejection=('strict cube trial','')
                    eq=model.eq_data.copy();entry={'candidate':number,'scene':'live' if source is data else 'planning','stages':[]};passed=False
                    try:
                        mujoco.mj_getState(model,source,self.state,self.state_spec);mujoco.mj_setState(model,self.trial,self.state,self.state_spec);mujoco.mj_forward(model,self.trial)
                        if drop:entry['metrics']=run_drop(self,self.trial,body,obstacle,pose,path,False,entry['stages'],source.xpos[obstacle].copy() if source is not data else other_initial)
                        else:entry['metrics']=run_path(self,self.trial,body,obstacle,pose,path,False,entry['stages'])
                        passed=True;entry['passed']=True;return True
                    except ValueError as exc:
                        entry['error']=str(exc);self.rejection=('strict cube trial',str(exc));return False
                    finally:
                        # On success preserve trial state and weld data for L2 placement preview.
                        if not passed:model.eq_data[:]=eq
                        report[key].append(entry);persist();emit('[DROP TRIAL]' if drop else '[PICK TRIAL]',{'candidate':number,'passed':passed,'scene':entry['scene'],'error':entry.get('error')})
            planner=CubePlanner(model,arm,safety)
            if any(data.eq_active[list(planner.constraints.values())]):raise ValueError('Unexpected active grip')
            eq=model.eq_data.copy()
            try:
                print('[PLAN] Cube-specific grip search',flush=True)
                path,_,release=planner.plan(geometry,'wood_cube',start,destination=destination_box)
                model.eq_data[:]=eq
                if not planner.predict(data,body,start,path):raise ValueError('Fresh live-state pick trial rejected: '+str(planner.rejection))
            finally:model.eq_data[:]=eq
            report.update(status='PICK_IN_PROGRESS',simulation_motion_started=True,live_stages=[],path=[{'stage':s,'joint_deg':np.rad2deg(q).round(3).tolist(),'duration_s':float(t)} for s,q,t in path]);persist()
            metrics=run_path(planner,data,body,obstacle,start,path,True,report['live_stages']);report.update(pick_status='SIM_PICK_SUCCESS',lift_metrics=metrics);emit('[LIFT RESULT]',metrics);persist()
            pose=path[-1][1].copy();grip_stage=next(s for s,_,_ in path if s in GRIP_CHECKS or s in GRIP_CHECKS.values());cup_wall=False
            if not planner.retained(data,body):planner.retain(data,body)
            opening=[q[5] for stage,q,_ in release if stage=='Opening gripper'][-1]
            release_angle=opening if opening>pose[5] else 0.
            report.update(status='PLANNING_PLACEMENT',drop_stages=[],grip_stage=grip_stage);persist()
            eq=model.eq_data.copy()
            try:drop=plan_box_drop(planner,data,'wood_cube',destination_box,pose,release_angle,cup_wall=cup_wall)
            finally:model.eq_data[:]=eq
            report.update(status='PLACEMENT_IN_PROGRESS',drop_path=[{'stage':s,'joint_deg':np.rad2deg(q).round(3).tolist(),'duration_s':float(t)} for s,q,t in drop]);persist()
            metrics=run_drop(planner,data,body,obstacle,pose,drop,True,report['drop_stages'],other_initial)
            report.update(status='SIM_PICK_PLACE_SUCCESS',placement_metrics=metrics);emit('[PLACEMENT RESULT]',{'status':report['status'],**metrics});persist()
            cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.13,-.08 if destination_box=='red' else .08,.08];cam.distance=.66;cam.azimuth=180;cam.elevation=-30
            viewer.renderer.update_scene(data,camera=cam);save('placement_overview.png',cv2.cvtColor(viewer.renderer.render().copy(),cv2.COLOR_RGB2BGR))
            viewer.draw('SIM CUBE PICK PLACE SUCCESS',drop[-1][1]);time.sleep(1)
        sim.run_simulation=run;sys.argv=[sys.argv[0]]
        try:sim.main()
        except Exception as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
        finally:
            (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');emit('[RESULT]',{k:v for k,v in report.items() if k not in ('objects','full_yolo')});print('[SAVED]',out,flush=True)
    return 0 if report['status'] in ('CUBE_SELECTED_FOR_PREVIEW','GEOMETRY_ONLY_QUALITY_PREVIEW','SIM_PICK_PLACE_SUCCESS') else 1

