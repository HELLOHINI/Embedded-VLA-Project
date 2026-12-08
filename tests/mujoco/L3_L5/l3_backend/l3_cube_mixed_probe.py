"""Two-cube observation pilot. RGB-D geometry proposals, YOLO verification, VLM comparison. No motion."""
import argparse, ast, base64, copy, json, math, os, re, sys, tempfile
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import l3_cube_compare_probe as compare
from l3_quality_probe import raw_decode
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

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--swap',action='store_true');p.add_argument('--command',default='불량 원목 큐브 한 개를 오른쪽 박스로 옮겨줘');p.add_argument('--reference',type=Path,default=BASE/'remaining_quality_runs/20261126_124155_021912_normal_cube/closeup.png');a=p.parse_args()
    if a.self_test:self_test();return 0
    intent=parse_command(a.command)
    if not intent:p.error('Only one defective cube and left/right box supported')
    intent['class']=intent.pop('class_name')
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim, scene_objects as scene
    from vision import YoloSensor, locate_on_mat
    from queue import Empty
    ref=compare.crop(a.reference)
    # Reference has a different camera pose; do not imply matched pose.
    compare.PROMPT=compare.PROMPT.replace('두 사진은 같은 시뮬레이터 조명과 관측 자세다.','두 사진은 같은 시뮬레이터에서 얻었지만 관측 각도와 크기가 다를 수 있다. 원근, 크기, 음영 차이를 불량으로 판단하지 않는다.')
    out=BASE/'cube_mixed_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report={'scope':'two-cube fixture; geometry proposals plus YOLO; reference comparison; stationary observation only','intent':intent,'status':'BLOCKED','motion_authorized':False,'hardware_motion_authorized':False,'evaluation_layout_only':{'swap':a.swap}}
    def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)
    def save(name,bgr):
        ok,buf=cv2.imencode('.png',bgr)
        if not ok:raise ValueError('Image encoding failed')
        (out/name).write_bytes(buf.tobytes());return buf.tobytes()
    with tempfile.TemporaryDirectory(prefix='dofbot_cube_pair_') as d:
        texture=Path(d)/'cube_p13.png';texture.write_bytes(texture_bytes());original=sim.add_scene_objects
        sim.add_scene_objects=lambda assets,world,paper_top,selection:pair_cubes(scene,original,assets,world,paper_top,texture)
        side=-.055 if a.swap else .055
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
                raw,v,q,s=compare.request(encoded,os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435'));(out/(r['object_id']+'_raw.json')).write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
                r.update(vlm=v,observed_quality=q,surface_state=surface_state(v),vlm_s=s);emit('[QUALITY]',r)
                cv2.rectangle(annotated,(x,y),(X,Y),(0,255,0),2);cv2.putText(annotated,r['object_id'],(x,max(15,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
            save('wrist_ids.png',cv2.cvtColor(annotated,cv2.COLOR_RGB2BGR));selected=choose(rows)
            if selected is None:raise ValueError('No unique visible surface mark; reobserve')
            target=next(r for r in rows if r['object_id']==selected)
            status='CUBE_SELECTED_FOR_PREVIEW' if all(r['class_verified'] for r in rows) else 'GEOMETRY_ONLY_QUALITY_PREVIEW'
            report.update(status=status,selected_object_id=selected,surface_xyz_mm=target['surface_xyz_mm'],observed_defects=[k for k,v in target['vlm']['checks'].items() if v=='YES'],destination_box={'left':'blue','right':'red'}[intent['box']],all_classes_verified=all(r['class_verified'] for r in rows))
        sim.run_simulation=run;sys.argv=[sys.argv[0]]
        try:sim.main()
        except Exception as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
        finally:
            (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');emit('[RESULT]',{k:v for k,v in report.items() if k not in ('objects','full_yolo')});print('[SAVED]',out,flush=True)
    return int(report['status']=='BLOCKED')

