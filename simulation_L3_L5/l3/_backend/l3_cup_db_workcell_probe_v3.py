"""Stationary V3 cup pair: V3 closeup-first evidence fusion in the existing workcell. No motion or hardware.
Original collision proxies retained but hidden for RGB-D. Not a physical cup model.
"""
import argparse, copy, json, math, os, sys
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET

BASE=Path(__file__).resolve().parent
COMMANDS={'DEFECT_VISIBLE':'찌그러진 종이컵을 오른쪽 박스로 옮겨줘','NORMAL_VISIBLE':'정상 종이컵을 왼쪽 박스로 옮겨줘'}

def state(evidence):
    if len(evidence)!=3 or {e.get('view') for e in evidence}!={1,2,3}:return 'UNKNOWN'
    if any(e.get('error') or e.get('vlm',{}).get('target_visible')!='YES' or e.get('vlm',{}).get('object_type')!='paper_cup' for e in evidence):return 'UNKNOWN'
    votes=[e['vlm'].get('shape_deformation') for e in evidence]
    if votes.count('YES')>=2:return 'DEFECT_VISIBLE'
    if votes==['NO']*3:return 'NORMAL_VISIBLE'
    return 'UNKNOWN'

def evidence_type(boxes):
    names={b['name'] for b in boxes if b['confidence']>=.5}
    if not names or names-{'paper_cup','defect'}:return 'UNKNOWN'
    return 'paper_cup' if 'paper_cup' in names else 'GENERIC_DEFECT'

def evidence_names(boxes):
    return sorted({b['name'] for b in boxes if b['confidence']>=.5})

def type_gate(overview, closeups, evidence):
    # Overview is retained as diagnostic evidence, not a class veto. Only
    # depth-isolated, centered closeup boxes are used for the final type gate.
    # No position, expected class count or fixture identity is used here.
    if len(evidence)!=3 or {e.get('view') for e in evidence}!={1,2,3}:return False
    if any(e.get('error') or e.get('vlm',{}).get('target_visible')!='YES' or e.get('vlm',{}).get('object_type')!='paper_cup' for e in evidence):return False
    if len(closeups)!=3 or any(not g or set(g)-{'paper_cup','defect'} for g in closeups):return False
    # A generic defect alone does not independently establish cup identity.
    return any('paper_cup' in g for g in closeups)


def quality_gate(visual_state, rim_evidence):
    # Development fixture policy: two usable geometry measurements and
    # agreeing visual/geometry quality signals. Not a universal defect test.
    if len(rim_evidence)!=2 or any(e.get('error') for e in rim_evidence):return 'UNKNOWN'
    votes=[e.get('rim_status') for e in rim_evidence]
    if visual_state=='DEFECT_VISIBLE' and votes==['DEFORMATION_CANDIDATE']*2:return visual_state
    if visual_state=='NORMAL_VISIBLE' and votes==['NO_DEFORMATION_IN_VIEW']*2:return visual_state
    return 'UNKNOWN'

def isolated_yolo_boxes(sensor,crop):
    # Crop is depth-isolated by q.isolated_crop. Ignore tiny/off-centre
    # detections rather than attach a remote background box to the object.
    h,w=crop.shape[:2]; result=[]
    for b in sensor.detect(crop)['boxes']:
        x,y,X,Y=map(float,b['bbox']);c=float(b['confidence'])
        if not all(math.isfinite(v) for v in (x,y,X,Y,c)):continue
        if not (.5<=c<=1 and 0<=x<X<=w and 0<=y<Y<=h):continue
        if (X-x)*(Y-y)<.15*w*h or not (x<=w/2<=X and y<=h/2<=Y):continue
        result.append(dict(name=str(b['name']),confidence=c,bbox=[x,y,X,Y]))
    return result

def select(rows):
    if len(rows)!=2 or len({r['object_id'] for r in rows})!=2:return None
    if sorted(r['state'] for r in rows)!=['DEFECT_VISIBLE','NORMAL_VISIBLE']:return None
    if any(r.get('type_verified') is not True for r in rows):return None
    return {r['state']:dict(object_id=r['object_id'],command=COMMANDS[r['state']],destination_box='red' if r['state']=='DEFECT_VISIBLE' else 'blue',observed_center_xy_mm=r['observed_center_xy_mm']) for r in rows}

def build_pair(original,assets,world,top,src):
    original(assets,world,top,'paper_cup')
    first=world.find("body[@name='paper_cup']")
    if first is None:raise ValueError('Original cup not found')
    second=copy.deepcopy(first)
    for e in second.iter():
        n=e.get('name')
        if n:
            if not n.startswith('paper_cup'):raise ValueError('Unexpected cup element name: '+n)
            e.set('name','paper_cup_b'+n[len('paper_cup'):])
    world.append(second)
    ET.SubElement(assets,'texture',name='cup_db_print',type='2d',file=(src/'cup_print.png').as_posix())
    ET.SubElement(assets,'material',name='cup_db_paper',texture='cup_db_print',texuniform='false',rgba='1 1 1 1',specular='.02',shininess='.02')
    for body,kind in ((first,'defect'),(second,'normal')):
        # Retain original mass/contact proxies for scene initialization only.
        # RGB-D rendering explicitly hides group 5; V3 meshes never collide.
        for g in body.findall('geom'):g.set('group','5')
        for suffix in ('','_rim'):
            name='cup_db_'+kind+suffix
            ET.SubElement(assets,'mesh',name=name,file=(src/(kind+suffix+'.obj')).as_posix())
            attrs=dict(name=name+'_visual',type='mesh',mesh=name,group='0',mass='0',contype='0',conaffinity='0')
            if suffix:attrs['rgba']='.96 .94 .89 1'
            else:attrs['material']='cup_db_paper'
            ET.SubElement(body,'geom',**attrs)

def self_test():
    def ev(v):return [dict(view=i,vlm=dict(target_visible='YES',object_type='paper_cup',shape_deformation=v)) for i in (1,2,3)]
    assert state(ev('YES'))=='DEFECT_VISIBLE'
    assert state(ev('NO'))=='NORMAL_VISIBLE'
    assert state(ev('UNKNOWN'))=='UNKNOWN'
    assert state(ev('NO')[:2])=='UNKNOWN'
    bad=ev('YES');bad[0]['vlm']['object_type']='other';assert state(bad)=='UNKNOWN'
    bad=ev('NO');bad[1]['error']='timeout';assert state(bad)=='UNKNOWN'
    b=lambda n:dict(name=n,confidence=.9)
    assert evidence_type([b('paper_cup'),b('defect')])=='paper_cup'
    assert evidence_type([b('defect')])=='GENERIC_DEFECT'
    assert evidence_type([b('defect'),b('wood_cube')])=='UNKNOWN'
    assert evidence_type([])=='UNKNOWN'
    a=dict(object_id='a',state='DEFECT_VISIBLE',type_verified=True,observed_center_xy_mm=[225,55]);c=dict(a,object_id='b',state='NORMAL_VISIBLE',observed_center_xy_mm=[225,-55])
    assert select([a,c])['DEFECT_VISIBLE']['object_id']=='a'
    assert select([c,a])['NORMAL_VISIBLE']['object_id']=='b'
    assert select([a,a]) is None
    assert select([a,dict(c,type_verified=False)]) is None
    assets=ET.Element('asset');world=ET.Element('worldbody')
    def fake(a,w,t,s):
        body=ET.SubElement(w,'body',name='paper_cup');ET.SubElement(body,'freejoint',name='paper_cup_free');ET.SubElement(body,'geom',name='paper_cup_base',mass='.01')
    build_pair(fake,assets,world,0,Path('test'))
    assert len(world.findall('body'))==2 and world[1][0].get('name')=='paper_cup_b_free'
    assert all(b[1].get('group')=='5' and b[1].get('mass')=='.01' and all(g.get('mass')=='0' and g.get('contype')=='0' for g in list(b)[2:]) for b in world)
    # Exact observed V2 evidence patterns, plus negative controls.
    assert type_gate([[],['vita500'],['vita500'],['vita500']],[['defect'],['defect'],['paper_cup']],ev('YES'))
    assert type_gate([[],['vita500'],['paper_cup'],['paper_cup']],[['paper_cup']]*3,ev('NO'))
    assert not type_gate([['paper_cup']],[['defect']]*3,ev('YES'))
    assert not type_gate([['paper_cup']],[['paper_cup'],[],['defect']],ev('YES'))
    assert not type_gate([['paper_cup']],[['paper_cup'],['vita500'],['defect']],ev('YES'))
    assert not type_gate([['paper_cup']],[['paper_cup','vita500'],['defect'],['defect']],ev('YES'))
    assert not type_gate([['paper_cup']],[['paper_cup']]*2,ev('YES'))
    assert not type_gate([['paper_cup']],[['paper_cup']]*3,ev('YES')[:2])
    bad=ev('YES');bad[0]['vlm']['object_type']='other';assert not type_gate([['paper_cup']],[['paper_cup']]*3,bad)
    bad=ev('YES');bad[0]['vlm']['target_visible']='NO';assert not type_gate([['paper_cup']],[['paper_cup']]*3,bad)
    d=dict(rim_status='DEFORMATION_CANDIDATE');n=dict(rim_status='NO_DEFORMATION_IN_VIEW');u=dict(rim_status='UNKNOWN')
    assert quality_gate('DEFECT_VISIBLE',[d,d])=='DEFECT_VISIBLE'
    assert quality_gate('NORMAL_VISIBLE',[n,n])=='NORMAL_VISIBLE'
    assert quality_gate('DEFECT_VISIBLE',[n,n])=='UNKNOWN'
    assert quality_gate('NORMAL_VISIBLE',[d,d])=='UNKNOWN'
    assert quality_gate('DEFECT_VISIBLE',[d,n])=='UNKNOWN'
    assert quality_gate('NORMAL_VISIBLE',[n,u])=='UNKNOWN'
    assert quality_gate('DEFECT_VISIBLE',[d])=='UNKNOWN'
    assert quality_gate('UNKNOWN',[d,d])=='UNKNOWN'
    assert quality_gate('DEFECT_VISIBLE',[d,dict(d,error='failed')])=='UNKNOWN'
    class FakeCrop:shape=(100,100,3)
    class FakeSensor:
        def detect(self,crop):return {'boxes':[dict(name='paper_cup',confidence=.9,bbox=[10,10,90,90]),dict(name='defect',confidence=.9,bbox=[0,0,10,10]),dict(name='defect',confidence=.4,bbox=[10,10,90,90])]}
    assert evidence_names(isolated_yolo_boxes(FakeSensor(),FakeCrop()))==['paper_cup']
    print('[SELF TEST] 36 synthetic checks passed; no MuJoCo, YOLO, VLM or motion')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--swap',action='store_true');a=p.parse_args()
    if a.self_test:self_test();return 0
    import numpy as np,cv2,mujoco
    import l3_integrated_quality_v3 as q
    import l3_integrated_scene_v2 as obs
    import l3_cup_db_fusion_probe_v1 as fusion
    src=BASE/'cup_db_preview_v3_runs'
    for n in ('normal.obj','defect.obj','normal_rim.obj','defect_rim.obj','cup_print.png'):
        if not (src/n).is_file():raise FileNotFoundError(src/n)
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim
    from vision import YoloSensor
    from queue import Empty
    out=BASE/'cup_db_workcell_probe_v3_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(status='BLOCKED',scope='stationary V3 visual meshes; original hidden collision proxies; no physics validation; three visible VLM views; two rim depth votes required; overview conflicts logged; closeup-first type recovery; no automatic class assignment',swap=a.swap,motion_authorized=False,hardware_motion_authorized=False)
    side=-.055 if a.swap else .055
    layout={'paper_cup':(.225,side,20),'paper_cup_b':(.225,-side,20)}
    original=sim.add_scene_objects;old=(sim.FIXED_POSES,sim.run_simulation,q.v1.EXPECTED,sys.argv[:])
    def emit(tag,obj):print(tag,json.dumps(obj,ensure_ascii=False),flush=True)
    def save(name,rgb):
        ok,buf=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('PNG encode failed')
        (out/name).write_bytes(buf.tobytes())
    def build(assets,world,top,selection):
        build_pair(original,assets,world,top,src);q.add_quality_camera(world)
    def run(model,data,arm,safety,viewer,commands):
        def live():
            if not viewer.is_running():raise RuntimeError('Viewer closed')
            while True:
                try:c=commands.get_nowait()
                except Empty:break
                if c is None or isinstance(c,str) and c in ('quit','reset'):raise RuntimeError('User stopped')
        sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml');sensor.decode=lambda raw,scale,left,top,w,h,detail=False:q.v1.raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
        empty=mujoco.MjData(model);empty.qpos[:]=data.qpos
        for n in layout:empty.joint(n+'_free').qpos[2]=sim.FLOOR_Z-1
        mujoco.mj_forward(model,empty)
        renderer=viewer.renderer;paper=model.geom('paper');top=float(paper.pos[2]+paper.size[2]);opt=mujoco.MjvOption();opt.geomgroup[5]=0
        def capture(s,cam,depth=False):
            renderer.update_scene(s,camera=cam,scene_option=opt)
            if not depth:return renderer.render().copy()
            renderer.enable_depth_rendering()
            try:return renderer.render().copy()
            finally:renderer.disable_depth_rendering()
        views={};report['views']=views;report['raw_view_boxes']={}
        for name in q.VIEWS:
            live();cam='l3_obs_'+name;rgb=capture(data,cam);depth=capture(data,cam,True);bg=capture(empty,cam,True);c=data.camera(cam)
            rows,boxes=q.inspect_view(rgb,depth,bg,c.xpos.copy(),c.xmat.copy(),float(model.camera(cam).fovy[0]),paper.pos.copy(),paper.size.copy(),sensor,name,out,save)
            # Cross-class evidence refers to the same depth component; preserve all raw boxes.
            for r in rows:
                e=[*r.get('full_evidence',[]),*r.get('crop_evidence',[])];kind=evidence_type(e);r['type_evidence']=kind
                if not r['rejection'] and kind=='paper_cup':
                    r.update(class_verified=True,confidence=max(b['confidence'] for b in e if b['name']=='paper_cup'));r['class']='paper_cup'
                else:r.update(class_verified=False);r['class']=None
            views[name]=rows;report['raw_view_boxes'][name]=boxes;emit('[VIEW]',dict(view=name,raw_boxes=boxes,objects=[dict(id=r['view_id'],evidence=r['type_evidence'],names=evidence_names(r.get('full_evidence',[])+r.get('crop_evidence',[])),xy=r['observed_center_xy_mm'],height_mm=r['height_mm'],rejection=r['rejection']) for r in rows]))
        fused,result=obs.fuse(views);report['observation']=result;report['objects']=fused;emit('[OBSERVATION]',result)
        if len(fused)!=2 or result.get('association_issues') or len({r['object_id'] for r in fused})!=2:raise ValueError('Incomplete or ambiguous depth association')
        if any(len(v)!=2 or any(r['rejection'] for r in v) for v in views.values()) or any(len(r['views'])!=len(views) for r in fused):raise ValueError('Incomplete depth coverage across views')
        if math.dist(*(r['observed_center_xy_mm'] for r in fused))<95:raise ValueError('Cups too close for isolated crops')
        url=os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435');cam='l3_quality_target';camid=model.camera(cam).id
        def target(r,offset):
            live();x,y=np.asarray(r['observed_center_xy_mm'])/1000;pos,rot=q.view_pose([x,y,top+r['height_mm']/2000],offset)
            model.cam_pos[camid]=pos;quat=np.zeros(4);mujoco.mju_mat2Quat(quat,np.ascontiguousarray(rot.reshape(-1)));model.cam_quat[camid]=quat;mujoco.mj_forward(model,data)
            rgb=capture(data,cam);d=capture(data,cam,True);c=data.camera(cam);xyz=obs.world_points(d,c.xpos.copy(),c.xmat.copy(),float(model.cam_fovy[camid]));return rgb,d,xyz
        for r in fused:
            oid=r['object_id'];matched=[v for vs in views.values() for v in vs if v['view_id'] in r['views']]
            overview=[evidence_names(v.get('full_evidence',[])+v.get('crop_evidence',[])) for v in matched];r['overview_names']=overview
            closeups=[];r['closeup_yolo']=closeups
            emit('[TYPE RECOVERY]',dict(object_id=oid,overview_names=overview,action='inspect depth-isolated closeups'))
            evidence=[];r['inspection_views']=evidence
            for i,offset in enumerate(((-.105,.07,.18),(-.105,-.07,.18),(.10,0,.18)),1):
                tag=f'{oid}_quality_view{i}'
                try:
                    rgb,d,xyz=target(r,offset);save(tag+'_frame.png',rgb);np.save(out/(tag+'_depth.npy'),d,allow_pickle=False)
                    crop,meta=q.isolated_crop(rgb,xyz,r['observed_center_xy_mm'],top,r['height_mm'],.047);save(tag+'.png',crop)
                    cb=isolated_yolo_boxes(sensor,crop);closeups.append(evidence_names(cb));emit('[CLOSEUP YOLO]',dict(object_id=oid,view=i,boxes=cb))
                    v,_,elapsed=q.request_vlm(out/(tag+'.png'),url,fusion.PROMPT,fusion.SCHEMA,fusion.validate,out,tag);evidence.append(dict(view=i,vlm=v,vlm_s=elapsed,**meta))
                except Exception as e:evidence.append(dict(view=i,error=f'{type(e).__name__}: {e}'))
                emit('[QUALITY VIEW]',dict(object_id=oid,**evidence[-1]))
            r['visual_state']=state(evidence);r['state']=r['visual_state'];r['type_verified']=type_gate(overview,closeups,evidence)
            r['overview_conflicts']=sorted({n for group in overview for n in group}-{'paper_cup','defect'})
            emit('[TYPE FUSION]',dict(object_id=oid,overview_conflicts=r['overview_conflicts'],closeup_names=closeups,verified=r['type_verified'],policy='three depth-isolated YOLO views; at least one explicit cup; three agreeing VLM types; overview diagnostic only'))
            if not r['type_verified']:r['state']='UNKNOWN'
            r['fused_type']='paper_cup' if r['type_verified'] else 'UNKNOWN';r['rim_evidence']=[]
            for i,offset in enumerate(((.006,0,.22),(-.006,0,.22)),1):
                try:
                    rgb,d,xyz=target(r,offset);save(f'{oid}_rim{i}.png',rgb);m=q.cup_rim_geometry(xyz,r['observed_center_xy_mm'],top)
                except Exception as e:m=dict(rim_status='UNKNOWN',error=str(e))
                r['rim_evidence'].append(m);emit('[RIM DIAGNOSTIC]',dict(object_id=oid,view=i,**{k:v for k,v in m.items() if k!='rim_points_mm'}))
            r['state']=quality_gate(r['state'],r['rim_evidence'])
            emit('[PAIR QUALITY]',dict(object_id=oid,state=r['state'],visual_state=r['visual_state'],type=r['fused_type'],rim_votes=[e.get('rim_status') for e in r['rim_evidence']],overview_names=overview,closeup_names=closeups,xy=r['observed_center_xy_mm']))
        chosen=select(fused);correct=False
        if chosen:correct=all(math.dist(chosen[k]['observed_center_xy_mm'],[225.,side*1000 if k=='DEFECT_VISIBLE' else -side*1000])<20 for k in chosen)
        report.update(status='CUP_WORKCELL_PAIR_READY' if chosen and correct else 'CUP_WORKCELL_PAIR_REVIEW',selections=chosen,fixture_evaluation_pass=correct)
    try:
        sim.add_scene_objects=build;sim.FIXED_POSES=layout;q.v1.EXPECTED={'paper_cup':2};sim.run_simulation=run;sys.argv=[sys.argv[0]];sim.main()
    except (Exception,KeyboardInterrupt) as e:report.update(status='BLOCKED',error=f'{type(e).__name__}: {e}');emit('[BLOCKED]',report['error'])
    finally:
        sim.add_scene_objects=original;sim.FIXED_POSES,sim.run_simulation,q.v1.EXPECTED,sys.argv=old
        (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');emit('[RESULT]',{k:v for k,v in report.items() if k not in ('views','objects')});print('[SAVED]',out,flush=True)
    return 0 if report['status']=='CUP_WORKCELL_PAIR_READY' else 1

