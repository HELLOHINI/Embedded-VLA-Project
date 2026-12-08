"""Integrated L3 V3: depth-based cup rim geometry plus targeted multi-view quality reinspection, simulation only, no robot motion.
Reuse V2 multi-view observation, V4 bottle color, VLM cap/cup/cube and aligned ball depth.
"""
from l3_integrated_scene_v2 import (argparse,json,sys,tempfile,ET,datetime,Path,cv2,np,v1,BASE,VIEWS,inspect_view,fuse)
import os, base64, time, urllib.request
import l3_integrated_scene_v2 as obs2
import l3_cap_probe as cap
import l3_quality_probe as qp
import l3_cube_compare_probe as cube
from l3_cube_pick_place_v2 import format_crop, request_checked
from l3_command_demo_v4 import label_color_evidence
import l3_ball_mixed_probe as ball
from l3_ball_mixed_probe_v2 import aligned_compare


def bottle_decision(cap_status, label_status):
    defects=[]
    if cap_status=='CAP_MISSING':defects.append('no_cap')
    if label_status=='LABEL_MISSING':defects.append('missing_label')
    if defects:return 'DEFECT',defects
    if cap_status=='CAP_PRESENT' and label_status=='LABEL_PRESENT':return 'NORMAL',[]
    return 'UNKNOWN',[]


def combine_labels(statuses):
    # Confirm missing from both inspected sides; presence on one side is evidence of a label.
    if 'LABEL_PRESENT' in statuses and 'LABEL_MISSING' in statuses:return 'UNKNOWN'
    if 'LABEL_PRESENT' in statuses:return 'LABEL_PRESENT'
    if len(statuses)>=2 and all(s=='LABEL_MISSING' for s in statuses):return 'LABEL_MISSING'
    return 'UNKNOWN'


def add_quality_camera(world):
    obs2.add_cameras(world)
    ET.SubElement(world,'camera',name='l3_quality_target',pos='0 0 1',fovy='52')


def view_pose(target, offset):
    t=np.asarray(target,float);o=np.asarray(offset,float)
    z=o/np.linalg.norm(o);x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    return t+o,np.column_stack((x,y,z))


def bottle_region(rgb,xyz,center,top,height):
    # Crop measured surface points around the associated overhead XY; not simulator body IDs.
    xy=np.asarray(center,float)/1000
    mask=(np.isfinite(xyz).all(axis=-1)&(np.linalg.norm(xyz[:,:,:2]-xy,axis=-1)<=.030)
          &(xyz[:,:,2]>top+.004)&(xyz[:,:,2]<=top+height/1000+.006))
    yy,xx=np.where(mask)
    if len(xx)<1500:raise ValueError('Insufficient bottle depth points')
    x,y,X,Y=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    h,w=mask.shape
    if min(x,y,w-X,h-Y)<=3 or X-x<50 or Y-y<100:raise ValueError('Clipped or small bottle crop')
    z=xyz[:,:,2][mask]-top
    if np.percentile(z,95)<.075 or np.percentile(z,5)>.045 or np.ptp(z)<.085:raise ValueError('Bottle height not fully observed')
    # Retain only assigned depth pixels, avoiding labels on nearby objects.
    clean=rgb.copy();clean[~mask]=0
    metrics,crop,valid=label_color_evidence(clean,[x,y,X,Y])
    return metrics,clean[y:Y,x:X],crop,valid,[x,y,X,Y]


def request_vlm(path,url,prompt,schema,validate,out,oid):
    last=None;t=time.perf_counter()
    for attempt,budget in enumerate((1024,1536,2048),1):
        payload={'model':'qwen3-vl:8b-instruct','messages':[{'role':'user','content':prompt+'\nreason은 100자 이내로 간결하게 작성. 모든 필드를 완성.','images':[base64.b64encode(path.read_bytes()).decode('ascii')]}], 'format':schema,'stream':False,'keep_alive':'5m','options':{'temperature':0,'num_ctx':8192,'num_predict':budget}}
        req=urllib.request.Request(url.rstrip('/')+'/api/chat',data=json.dumps(payload,ensure_ascii=False).encode('utf-8'),headers={'Content-Type':'application/json'})
        print('[VLM REQUEST]',oid,attempt,flush=True)
        with urllib.request.urlopen(req,timeout=60) as resp:raw=resp.read()
        (out/f'{oid}_attempt_{attempt}_raw.json').write_bytes(raw)
        try:
            response=json.loads(raw)
            if response.get('done') is not True or response.get('error') or response.get('done_reason')=='length':raise ValueError('Incomplete response')
            value=json.loads(response['message']['content']);decision=validate(value)
            return value,decision,round(time.perf_counter()-t,3)
        except (ValueError,TypeError,KeyError,AttributeError) as exc:last=str(exc)
    raise ValueError('VLM response invalid: '+str(last))



# New camera poses are simulation-only hypotheses, not calibrated hardware poses.
# All crops are associated through observed XY, not object names or fixture truth.
CAP_PROMPT = cap.PROMPT + """
주의: 뚜껑 윗면의 인쇄된 원형 로고 또는 테두리는 열린 병 입구가 아니다.
open_mouth=YES는 뚜껑에 덮이지 않은 실제 유리 입구 안쪽 빈 공간이 보일 때만 사용한다.
뚜껑이 입구를 완전히 덮고 있는 것이 확인되면 orange_cap=YES, open_mouth=NO이다.
뚜껑과 열린 입구를 혼동하면 UNKNOWN으로 답한다. 다른 병은 검사하지 않는다."""
CUP_PROMPT = qp.prompt_for('paper_cup') + """
컵의 입구 테두리 전체와 몸통을 자세히 관찰한다. 정상 원형의 투시 타원과 실제 국소 함몰, 접힘, 비대칭 굴곡을 구분한다. 찌그러짐이 보여도 실제 구멍이나 찢어진 재질이 보이지 않으면 tear_or_hole을 YES로 하지 않는다."""
CUBE_PROMPT = cube.PROMPT.replace('두 사진은 같은 시뮬레이터 조명과 관측 자세다.', '두 사진은 동일한 시뮬레이터의 서로 다른 관측 각도일 수 있다.') + """
B의 실제 표면을 확대해 관찰한다. 자연스러운 나뭇결과 구분되는 국소적인 원형 테두리, 변색 또는 인위적 흔적이 있는지 확인한다. 가림, 원근, 크기 차이는 결함 근거가 아니다. B의 보이는 면에 대해서만 답한다."""


def isolated_crop(rgb, xyz, center_mm, mat_top, height_mm, radius, *, cap_only=False):
    """Depth-associated ROI. No visibility claim for hidden faces."""
    xy=np.asarray(center_mm,float)/1000
    height=float(height_mm)/1000
    z=xyz[:,:,2]-mat_top
    min_z=max(.004,height-.035) if cap_only else .002
    mask=(np.isfinite(xyz).all(axis=-1)&(np.linalg.norm(xyz[:,:,:2]-xy,axis=-1)<=radius)&(z>=min_z)&(z<=height+.008))
    yy,xx=np.where(mask)
    if len(xx)<500:raise ValueError('Insufficient associated surface pixels')
    x,y,X,Y=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    h,w=mask.shape
    if min(x,y,w-X,h-Y)<=3 or min(X-x,Y-y)<24:raise ValueError('Target ROI clipped or small')
    zvals=z[mask]
    if np.percentile(zvals,95)<height-.010:raise ValueError('Upper surface not observed')
    if not cap_only and np.percentile(zvals,5)>height*.55:raise ValueError('Body not sufficiently observed')
    pad=max(6,round(.08*max(X-x,Y-y)))
    a,b,A,B=max(0,x-pad),max(0,y-pad),min(w,X+pad),min(h,Y+pad)
    if a==0 or b==0 or A==w or B==h:raise ValueError('Padded ROI touches frame edge')
    # Neutral background isolates target; other scene objects are excluded.
    crop=rgb[b:B,a:A].copy(); valid=mask[b:B,a:A];crop[~valid]=235
    scale=max(1.,256/min(crop.shape[:2]))
    crop=cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    return crop,dict(bbox_xyxy=[a,b,A,B],depth_pixels=int(len(xx)),z_range_mm=(np.percentile(zvals,[5,95])*1000).round(3).tolist())


def combine_caps(statuses):
    votes=[s for s in statuses if s in ('CAP_PRESENT','CAP_MISSING')]
    if not votes or len(set(votes))!=1:return 'UNKNOWN'
    # Require two independent angles with consistent decisive observations.
    return votes[0] if len(votes)>=2 else 'UNKNOWN'


def visible_defects(evidence, keys):
    """A positive view establishes visible defect; negatives cannot clear unseen surfaces."""
    defects=sorted({k for v in evidence if v.get('target_visible')=='YES' for k in keys if v.get('checks',{}).get(k)=='YES'})
    return ('DEFECT',defects) if defects else ('UNKNOWN',[])


def cup_rim_geometry(xyz, center_mm, mat_top):
    """Measure upper rim in world coordinates, not projected image shape.
    Nominal 74-mm upright cup; conservative developmental thresholds.
    No object/body IDs, expected fixture labels or mesh vertices are consulted.
    """
    pts=np.asarray(xyz,float).reshape(-1,3)*1000
    center=np.asarray(center_mm,float)
    pts=pts[np.isfinite(pts).all(axis=1)]
    xy=pts[:,:2]-center; z=pts[:,2]-mat_top*1000
    mask=(np.linalg.norm(xy,axis=1)<=44)&(z>=48)&(z<=81)
    xy=xy[mask];z=z[mask]
    result={'rim_status':'UNKNOWN','upper_pixels':int(len(z)), 'scope':'upright cup; world-space visible upper rim; development thresholds'}
    if len(z)<500:return dict(result,reason='insufficient upper surface')
    bins=36; idx=np.floor((np.arctan2(xy[:,1],xy[:,0])+np.pi)*bins/(2*np.pi)).astype(int)%bins
    ring=[];sectors=[]
    for i in range(bins):
        sel=idx==i
        if sel.sum()<8:continue
        peak=np.percentile(z[sel],97)
        high=sel&(z>=peak-1.2)
        if high.sum()<3:continue
        ring.append([*np.median(xy[high],axis=0),peak]);sectors.append(i)
    result['sector_count']=len(ring)
    if len(ring)<32 or max(np.diff(sectors+[sectors[0]+bins]))>3:return dict(result,reason='incomplete rim coverage')
    ring=np.asarray(ring);x,y,h=ring.T
    A=np.column_stack((2*x,2*y,np.ones(len(x))))
    cx,cy,c=np.linalg.lstsq(A,x*x+y*y,rcond=None)[0]
    rad=np.hypot(x-cx,y-cy); radius=float(np.median(rad))
    if not (24<=radius<=40) or np.hypot(cx,cy)>9:return dict(result,reason='implausible rim fit')
    radial_spread=float(np.percentile(rad,90)-np.percentile(rad,10))
    height_spread=float(np.percentile(h,90)-np.percentile(h,10))
    # Remove a planar tilt so a merely tilted circular cup is not a defect.
    plane=np.column_stack((x,y,np.ones(len(x))))
    residual=h-plane@np.linalg.lstsq(plane,h,rcond=None)[0]
    height_resid=float(np.percentile(residual,90)-np.percentile(residual,10))
    result.update(radius_mm=round(radius,3),center_shift_mm=[round(float(cx),3),round(float(cy),3)],radial_spread_mm=round(radial_spread,3),height_spread_mm=round(height_spread,3),nonplanar_height_spread_mm=round(height_resid,3),thresholds={'radial_spread_mm':4.5,'nonplanar_height_spread_mm':2.0,'strong_radial_spread_mm':7.0},rim_points_mm=np.round(ring+np.array([*center,mat_top*1000]),3).tolist())
    if radial_spread>=7 or (radial_spread>=4.5 and height_resid>=2):result['rim_status']='DEFORMATION_CANDIDATE'
    elif radial_spread<=2 and height_resid<=1.5:result['rim_status']='NO_DEFORMATION_IN_VIEW'
    return result


def cup_rim_consensus(evidence):
    # Two full rim measurements must agree; negatives are not full normality.
    statuses=[e.get('rim_status') for e in evidence]
    if statuses.count('DEFORMATION_CANDIDATE')>=2 and 'NO_DEFORMATION_IN_VIEW' not in statuses:
        return 'DEFECT',['shape_deformation']
    return 'UNKNOWN',[]


def rim_self_test():
    from l3_defect_variants_preview import deform_cup_ring
    def original(r,h,n):
        return [(r*np.cos(a),r*np.sin(a),h) for a in np.arange(n)*2*np.pi/n]
    def samples(defect=False,offset=(0,0),rotation=0,cut=False):
        # Interpolate the exact 24-segment nominal/deformed upper wall rings.
        f=lambda r,h: deform_cup_ring(original,r,h,24) if defect else original(r,h,24)
        lower=np.array(f(.0304,.039));upper=np.array(f(.03625,.074)); rows=[]
        R=np.array([[np.cos(rotation),-np.sin(rotation)],[np.sin(rotation),np.cos(rotation)]])
        for t in np.linspace(.3,1,35):
            ring=(1-t)*lower+t*upper
            for s in np.linspace(0,1,20,endpoint=False):
                p=(1-s)*ring+s*np.roll(ring,-1,axis=0);p[:,:2]=p[:,:2]@R.T+np.array(offset)+[.170,-.075];rows.extend(p)
        pts=np.array(rows)
        if cut:pts=pts[pts[:,0]>.17]
        return pts
    normal=cup_rim_geometry(samples(),[170,-75],0)
    dent=cup_rim_geometry(samples(True),[170,-75],0)
    dent2=cup_rim_geometry(samples(True,(.002,-.001),1.1),[170,-75],0)
    print('[RIM SYNTHETIC]',[(v['rim_status'],v.get('radial_spread_mm'),v.get('nonplanar_height_spread_mm')) for v in (normal,dent,dent2)])
    assert normal['rim_status']=='NO_DEFORMATION_IN_VIEW'
    assert dent['rim_status']=='DEFORMATION_CANDIDATE'
    assert dent2['rim_status']=='DEFORMATION_CANDIDATE'
    assert cup_rim_geometry(samples(True,cut=True),[170,-75],0)['rim_status']=='UNKNOWN'
    assert cup_rim_geometry(np.zeros((20,3)),[170,-75],0)['rim_status']=='UNKNOWN'
    assert cup_rim_consensus([dent,dent2])==('DEFECT',['shape_deformation'])
    assert cup_rim_consensus([dent,normal])==('UNKNOWN',[])
    assert cup_rim_consensus([dent])==('UNKNOWN',[])
    assert cup_rim_consensus([normal,normal])==('UNKNOWN',[])
    print('9 cup rim geometry/consensus checks passed; synthetic only')


def quality_all(fused,model,data,viewer,sensor,paper,out,save,depth_render,args):
    import mujoco
    url=os.environ.get('OLLAMA_BASE_URL','http://127.0.0.1:11435')
    top=float(paper.pos[2]+paper.size[2]); renderer=viewer.renderer
    cube_ref=None;ball_ref=None
    camid=model.camera('l3_quality_target').id
    def live():
        if not viewer.is_running():raise RuntimeError('Viewer closed')
    def capture_target(r,offset,aim_height):
        x,y=np.asarray(r['observed_center_xy_mm'])/1000
        pos,rot=view_pose([x,y,top+aim_height],offset)
        model.cam_pos[camid]=pos
        q=np.zeros(4);mujoco.mju_mat2Quat(q,np.ascontiguousarray(rot.reshape(-1)));model.cam_quat[camid]=q
        mujoco.mj_forward(model,data)
        camera='l3_quality_target';renderer.update_scene(data,camera=camera);rgb=renderer.render().copy()
        depth=depth_render(data,camera);c=data.camera(camera)
        xyz=obs2.world_points(depth,c.xpos.copy(),c.xmat.copy(),float(model.cam_fovy[camid]))
        return rgb,depth,xyz
    def close_bottle(r,offset):
        rgb,depth,xyz=capture_target(r,offset,.060)
        return rgb,depth,bottle_region(rgb,xyz,r['observed_center_xy_mm'],top,r['height_mm'])
    def targeted(r,offset,aim,radius,tag,cap_only=False):
        live();rgb,depth,xyz=capture_target(r,offset,aim)
        save(tag+'_frame.png',rgb);np.save(out/(tag+'_depth.npy'),depth,allow_pickle=False)
        crop,meta=isolated_crop(rgb,xyz,r['observed_center_xy_mm'],top,r['height_mm'],radius,cap_only=cap_only)
        save(tag+'.png',crop)
        return out/(tag+'.png'),crop,meta
    for r in fused:
        live();oid=r['object_id'];kind=r['class'];r.update(observed_quality='UNKNOWN',observed_defects=[],quality='UNKNOWN',quality_scope='visible criteria only')
        try:
            if kind=='vita500':
                evidence=[];cap_evidence=[]
                for i,offset in enumerate(((.18,.045,.16),(.18,-.045,.16)),1):
                    try:
                        rgb,depth,(metrics,body,label,valid,box)=close_bottle(r,offset)
                        save(f'{oid}_bottle_{i}.png',rgb);np.save(out/f'{oid}_bottle_{i}_depth.npy',depth,allow_pickle=False)
                        save(f'{oid}_body_{i}.png',body);save(f'{oid}_label_{i}.png',label)
                        evidence.append(metrics)
                    except ValueError as exc:evidence.append({'label_status':'UNKNOWN','reason':str(exc)})
                ls=combine_labels([e['label_status'] for e in evidence]);r.update(label_status=ls,label_evidence=evidence)
                for i,offset in enumerate(((.105,.025,.155),(.105,-.025,.155),(.055,0.,.19)),1):
                    tag=f'{oid}_cap_view{i}'
                    try:
                        path,_,meta=targeted(r,offset,r['height_mm']/1000-.015,.026,tag,True)
                        value,cs,elapsed=request_vlm(path,url,CAP_PROMPT,cap.SCHEMA,cap.decide,out,tag)
                        cap_evidence.append(dict(view=i,cap_status=cs,vlm=value,vlm_s=elapsed,**meta))
                    except Exception as exc:cap_evidence.append(dict(view=i,cap_status='UNKNOWN',error=f'{type(exc).__name__}: {exc}'))
                    print('[CAP VIEW]',json.dumps(dict(object_id=oid,**cap_evidence[-1]),ensure_ascii=False),flush=True)
                cs=combine_caps([e['cap_status'] for e in cap_evidence]);r.update(cap_status=cs,cap_evidence=cap_evidence)
                q,defects=bottle_decision(cs,ls);r['quality_scope']='cap and body label only, simulation color heuristic; cap consensus across views'
            elif kind in ('paper_cup','wood_cube'):
                evidence=[];r['inspection_views']=evidence
                if kind=='paper_cup':
                    rim_evidence=[];r['rim_evidence']=rim_evidence
                    for i,offset in enumerate(((.006,0.,.18),(-.006,0.,.18)),1):
                        tag=f'{oid}_rim_view{i}'
                        try:
                            live();rgb,depth,xyz=capture_target(r,offset,.040)
                            save(tag+'.png',rgb);np.save(out/(tag+'_depth.npy'),depth,allow_pickle=False)
                            m=cup_rim_geometry(xyz,r['observed_center_xy_mm'],top)
                        except Exception as exc:m=dict(rim_status='UNKNOWN',reason=f'{type(exc).__name__}: {exc}')
                        rim_evidence.append(dict(view=i,**m))
                        print('[CUP RIM]',json.dumps(dict(object_id=oid,view=i,**{k:v for k,v in m.items() if k!='rim_points_mm'}),ensure_ascii=False),flush=True)
                    q,defects=cup_rim_consensus(rim_evidence)
                    if q=='DEFECT':
                        r.update(observed_quality=q,quality=q,observed_defects=defects,quality_scope='visible rim geometry; two near-overhead RGB-D views; simulation development thresholds')
                        print('[QUALITY]',json.dumps(r,ensure_ascii=False),flush=True)
                        continue
                if kind=='wood_cube' and cube_ref is None:cube_ref=cube.crop(args.cube_reference)
                # Closer oblique views; do not equate class detection confidence with quality visibility.
                offsets=((-0.085,.055,.145),(-.085,-.055,.145),(.065,0.,.16)) if kind=='paper_cup' else ((-.055,.035,.10),(-.055,-.035,.10),(.055,0.,.105))
                keys=('shape_deformation',) if kind=='paper_cup' else ('localized_stain','artificial_mark')
                for i,offset in enumerate(offsets,1):
                    tag=f'{oid}_quality_view{i}'
                    try:
                        path,crop,meta=targeted(r,offset,r['height_mm']/2000,.043 if kind=='paper_cup' else .025,tag)
                        if kind=='paper_cup':
                            v,_,elapsed=request_vlm(path,url,CUP_PROMPT,qp.schema_for(kind),lambda v:qp.validate_and_decide(kind,v),out,tag)
                        else:
                            pair=cube.pair(cube_ref,format_crop(cv2.cvtColor(crop,cv2.COLOR_RGB2BGR)));path=out/(tag+'_pair.png');save(path.name,cv2.cvtColor(pair,cv2.COLOR_BGR2RGB))
                            v,_,elapsed=request_vlm(path,url,CUBE_PROMPT,cube.SCHEMA,cube.decide,out,tag)
                        evidence.append(dict(view=i,vlm=v,vlm_s=elapsed,**meta))
                    except Exception as exc:evidence.append(dict(view=i,error=f'{type(exc).__name__}: {exc}'))
                    print('[QUALITY VIEW]',json.dumps(dict(object_id=oid,**evidence[-1]),ensure_ascii=False),flush=True)
                q,defects=visible_defects([e['vlm'] for e in evidence if 'vlm' in e],keys)
                r['quality_scope']='visible defect evidence from multiple closeups; negative views do not establish full normality'
            elif kind=='pingpong':
                if ball_ref is None:ball_ref=ball.load_reference(args.ball_reference)
                ref,refbox=ball_ref;x,y=np.asarray(r['observed_center_xy_mm'])/1000
                cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[x,y,top+.020];cam.distance=.14;cam.azimuth=145.;cam.elevation=-70.
                renderer.update_scene(data,camera=cam);rgb=renderer.render().copy();depth=depth_render(data,cam)
                save(f'{oid}_closeup.png',rgb);np.save(out/f'{oid}_depth.npy',depth,allow_pickle=False)
                boxes=sensor.detect(rgb)['boxes'];b=ball.closeup_box(boxes,rgb.shape[1],rgb.shape[0]);r.update(closeup_boxes=boxes,closeup_selected_box=b)
                metrics,diff=aligned_compare(ref,depth,refbox,b['bbox'] if b else None);r.update(depth_quality=metrics)
                if diff is not None:np.save(out/f'{oid}_residual_mm.npy',diff,allow_pickle=False)
                q,defects=('DEFECT',['dent']) if metrics['visible_shape']=='DENT_DETECTED' else ('UNKNOWN',[])
            else:raise ValueError('Unsupported class')
            r.update(observed_quality=q,quality=q,observed_defects=defects)
        except Exception as exc:r['quality_error']=f'{type(exc).__name__}: {exc}'
        print('[QUALITY]',json.dumps(r,ensure_ascii=False),flush=True)
    return quality_summary(fused)


def quality_summary(rows):
    counts={k:sum(r.get('observed_quality')==k for r in rows) for k in ('NORMAL','DEFECT','UNKNOWN')}
    # Do not force the fixture's expected quality labels or assign defect by position.
    return dict(status='MIXED_QUALITY_READY' if len(rows)==sum(counts.values()) and len({r['object_id'] for r in rows})==len(rows) and counts['UNKNOWN']==0 and v1.summary(rows)['status']=='MIXED_OBSERVATION_READY' else 'NEEDS_QUALITY_REOBSERVATION',quality_counts=counts,observed_defects={r['object_id']:r.get('observed_defects',[]) for r in rows if r.get('observed_quality')=='DEFECT'},motion_authorized=False,hardware_motion_authorized=False)


def quality_self_test():
    obs2.self_test()
    assert bottle_decision('CAP_MISSING','UNKNOWN')==('DEFECT',['no_cap'])
    assert bottle_decision('CAP_PRESENT','LABEL_MISSING')==('DEFECT',['missing_label'])
    assert bottle_decision('CAP_PRESENT','LABEL_PRESENT')==('NORMAL',[])
    assert bottle_decision('UNKNOWN','LABEL_PRESENT')==('UNKNOWN',[])
    assert combine_labels(['LABEL_MISSING','LABEL_MISSING'])=='LABEL_MISSING'
    assert combine_labels(['LABEL_MISSING','UNKNOWN'])=='UNKNOWN'
    assert combine_labels(['LABEL_MISSING','LABEL_PRESENT'])=='UNKNOWN'
    assert combine_labels(['LABEL_PRESENT','UNKNOWN'])=='LABEL_PRESENT'
    p,R=view_pose([.2,0,.06],[.18,.045,.16]);assert np.allclose(R.T@R,np.eye(3)) and np.linalg.det(R)>0
    # Synthetic upright image and measured 3D points, with unrelated bright background.
    rgb=np.full((240,200,3),220,np.uint8);xyz=np.zeros((240,200,3));xyz[:]=[.5,.5,0];rgb[30:210,65:135]=[35,18,8]
    xyz[30:210,65:135,0]=.2;xyz[30:210,65:135,1]=0;xyz[30:210,65:135,2]=np.linspace(.12,.008,180)[:,None]
    m,*_=bottle_region(rgb,xyz,[200,0],0,120);assert m['label_status']=='LABEL_MISSING'
    rgb[120:200,65:135]=[150,100,20];m,*_=bottle_region(rgb,xyz,[200,0],0,120);assert m['label_status']=='LABEL_PRESENT'
    rows=[dict(object_id=str(i),class_verified=True,observed_quality='DEFECT',observed_defects=['test'],surface_xyz_mm=[i,0,0],**{'class':c}) for i,c in enumerate(['vita500']*3+['paper_cup','wood_cube','pingpong'])]
    assert quality_summary(rows)['status']=='MIXED_QUALITY_READY'
    assert quality_summary(rows[:-1]+[dict(rows[-1],observed_quality='UNKNOWN')])['status']=='NEEDS_QUALITY_REOBSERVATION'
    assert quality_summary(rows[:1])['status']=='NEEDS_QUALITY_REOBSERVATION'
    print('14 integrated quality helper checks passed; synthetic only; no motion or network')
    assert combine_caps(['CAP_PRESENT','CAP_PRESENT','UNKNOWN'])=='CAP_PRESENT'
    assert combine_caps(['CAP_MISSING','CAP_MISSING'])=='CAP_MISSING'
    assert combine_caps(['CAP_PRESENT','CAP_MISSING','CAP_PRESENT'])=='UNKNOWN'
    assert combine_caps(['CAP_PRESENT','UNKNOWN'])=='UNKNOWN'
    assert combine_caps(['UNKNOWN','UNKNOWN'])=='UNKNOWN'
    pos={'target_visible':'YES','checks':{'artificial_mark':'YES'}}
    neg={'target_visible':'YES','checks':{'artificial_mark':'NO'}}
    hidden={'target_visible':'NO','checks':{'artificial_mark':'YES'}}
    assert visible_defects([neg,pos],['artificial_mark'])==('DEFECT',['artificial_mark'])
    assert visible_defects([neg,neg],['artificial_mark'])==('UNKNOWN',[])
    assert visible_defects([hidden],['artificial_mark'])==('UNKNOWN',[])
    assert visible_defects([],['artificial_mark'])==('UNKNOWN',[])
    crop,m=isolated_crop(rgb,xyz,[200,0],0,120,.030)
    assert m['depth_pixels']>500 and min(crop.shape[:2])>=256
    crop,m=isolated_crop(rgb,xyz,[200,0],0,120,.026,cap_only=True)
    assert m['z_range_mm'][0]>=85
    try:isolated_crop(rgb,xyz,[500,500],0,120,.025)
    except ValueError:pass
    else:raise AssertionError('Unassociated crop accepted')
    print('12 targeted ROI, cap consensus and conservative quality fusion checks passed; synthetic only')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--cube-reference',type=Path,default=BASE/'remaining_quality_runs/20261126_124155_021912_normal_cube/closeup.png');p.add_argument('--ball-reference',type=Path,default=BASE/'ball_depth_runs/20261126_125534_594887/reference');args=p.parse_args()
    if args.self_test:quality_self_test();rim_self_test();return 0
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim,scene_objects as scene,mujoco
    from vision import YoloSensor
    out=BASE/'l3_integrated_quality_v3_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(scope='simulation virtual RGB-D multi-view; calibrated empty scene; class-specific visible quality; no motion',status='BLOCKED',motion_authorized=False,hardware_motion_authorized=False)
    def emit(tag,v):print(tag,json.dumps(v,ensure_ascii=False),flush=True)
    def save(name,rgb):
        ok,encoded=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('PNG encoding failed')
        (out/name).write_bytes(encoded.tobytes())
    original=sim.add_scene_objects
    with tempfile.TemporaryDirectory() as tmp:
        texture=Path(tmp)/'cube.png';texture.write_bytes(v1.texture_bytes())
        def build(assets,world,top,selection):
            v1.build_scene(scene,original,assets,world,top,texture);add_quality_camera(world)
        sim.add_scene_objects=build;sim.FIXED_POSES=dict(v1.LAYOUT)
        def run(model,data,arm,safety,viewer,commands):
            sensor=YoloSensor(root/'models'/'best.onnx',root/'models'/'data.yaml')
            sensor.decode=lambda raw,scale,left,top,w,h,detail=False:v1.raw_decode(sensor,raw,scale,left,top,w,h,detail=detail)
            # Empty calibration snapshot: remove all loose objects from a COPY, as L2's sheet calibration does.
            # No actual object pose/ID read for classification or matching.
            empty=mujoco.MjData(model);empty.qpos[:]=data.qpos
            for name in v1.LAYOUT:empty.joint(name+'_free').qpos[2]=sim.FLOOR_Z-1
            mujoco.mj_forward(model,empty)
            renderer=viewer.renderer;paper=model.geom('paper');views={};report['view_observations']=views;report['view_yolo']={}
            def depth_render(state,cam):
                renderer.update_scene(state,camera=cam);renderer.enable_depth_rendering()
                try:return renderer.render().copy()
                finally:renderer.disable_depth_rendering()
            for name in VIEWS:
                cam='l3_obs_'+name;renderer.update_scene(data,camera=cam);rgb=renderer.render().copy()
                depth=depth_render(data,cam);bg=depth_render(empty,cam);c=data.camera(cam)
                rows,boxes=inspect_view(rgb,depth,bg,c.xpos.copy(),c.xmat.copy(),float(model.camera(cam).fovy[0]),paper.pos.copy(),paper.size.copy(),sensor,name,out,save)
                views[name]=rows;report['view_yolo'][name]=boxes
                emit('[VIEW]',dict(view=name,components=len(rows),verified=sum(r['class_verified'] for r in rows),objects=[{k:r[k] for k in ('view_id','class','rejection','observed_center_xy_mm','height_mm')} for r in rows]))
            fused,result=fuse(views);report['objects']=fused;report.update(result)
            for r in fused:emit('[FUSED OBJECT]',r)
            emit('[OBSERVATION RESULT]',result)
            if result['status']=='MIXED_OBSERVATION_READY':
                result=quality_all(fused,model,data,viewer,sensor,paper,out,save,depth_render,args);report.update(result)
            emit('[RESULT]',result)
        sim.run_simulation=run;sys.argv=[sys.argv[0]]
        try:sim.main()
        except Exception as exc:report.update(status='BLOCKED',error=f'{type(exc).__name__}: {exc}');emit('[BLOCKED]',report['error'])
        finally:
            (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('[SAVED]',out,flush=True)
    return 0 if report['status']=='MIXED_QUALITY_READY' else 1

