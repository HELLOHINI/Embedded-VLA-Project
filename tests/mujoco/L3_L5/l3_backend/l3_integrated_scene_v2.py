"""Simulation-only multi-view observation of the unchanged six-object L3 fixture.
Uses virtual fixed cameras and an empty-scene depth calibration; no robot movement,
no quality verdict, no ground-truth object identity for detection or association.
Requires l3_integrated_scene_v1.py and its original dependencies.
"""
import argparse
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import l3_integrated_scene_v1 as v1

BASE = Path(__file__).resolve().parent
VIEWS = {'top': (0., 0., .48), 'far': (.25, 0., .43),
         'side_l': (.14, .23, .43), 'side_r': (.14, -.23, .43)}
MATCH_MM = 22.
HEIGHT_MM = 20.


def add_cameras(world):
    paper = world.find("geom[@name='paper']")
    center = np.fromstring(paper.get('pos'), sep=' ')
    size = np.fromstring(paper.get('size'), sep=' ')
    target = center + [0., 0., size[2]+.045]
    for name, offset in VIEWS.items():
        pos = target + offset
        z = np.asarray(offset)/np.linalg.norm(offset)  # camera local +Z faces away
        x = np.cross([0., 1., 0.], z); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        fmt = lambda a: ' '.join(f'{float(i):.10f}' for i in a)
        ET.SubElement(world, 'camera', name='l3_obs_'+name, pos=fmt(pos),
                      xyaxes=fmt(np.r_[x,y]), fovy='52')


def world_points(depth, pos, rot, fovy):
    h,w=depth.shape; yy,xx=np.ogrid[:h,:w]
    f=.5*h/np.tan(np.deg2rad(fovy/2)); u=(xx+.5-w/2)/f; v=(h/2-yy-.5)/f
    return np.stack([(r[0]*u+r[1]*v-r[2])*depth+t
                     for r,t in zip(np.asarray(rot).reshape(3,3),pos)],axis=-1)


def foreground(depth, background, xyz, paper, size):
    above=xyz[:,:,2]-paper[2]-size[2]
    mask=(np.isfinite(depth)&np.isfinite(background)&(depth>0)
          &(background-depth>.003)&(above>.003)&(above<.135))
    for i in range(2):mask &= np.abs(xyz[:,:,i]-paper[i])<=size[i]+.003
    return mask,above


def proposals(xyz, mask, above):
    h,w=mask.shape
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
    rows=[]
    for k in range(1,n):
        x,y,bw,bh,count=map(int,stats[k]); pts=xyz[labels==k]
        if count<100:continue
        low,high=np.percentile(pts,(1,99),axis=0)
        span=(high-low)[:2]*1000
        if min(span)<8 or max(span)>90: # reject tiny fragments and merged objects; report separately
            flag='fragment_or_merge'
        elif min(x,y,w-x-bw,h-y-bh)<=2:flag='clipped'
        else:flag=None
        rows.append(dict(component=k,bbox_xyxy=[x,y,x+bw,y+bh],depth_pixels=count,
                         xy_span_mm=span.round(3).tolist(),height_mm=round(float(np.percentile(above[labels==k],99))*1000,3),
                         observed_center_xy_mm=((low+high)[:2]*500).round(3).tolist(),
                         surface_xyz_mm=np.r_[((low+high)[:2]*500),high[2]*1000].round(3).tolist(),
                         rejection=flag,class_verified=False,**{'class':None},quality='UNKNOWN',motion_authorized=False))
    return sorted(rows,key=lambda r:r['bbox_xyxy'][0]),labels


def matches_mask(boxes, labels, k):
    """Assign box to component only if most of its foreground pixels are that component."""
    h,w=labels.shape; out=[]
    for b in boxes:
        if b['confidence']<.5:continue
        x,y,X,Y=np.rint(b['bbox']).astype(int);x,X=np.clip([x,X],0,w);y,Y=np.clip([y,Y],0,h)
        if X<=x or Y<=y:continue
        sub=labels[y:Y,x:X]; count=np.count_nonzero(sub==k); total=np.count_nonzero(sub)
        if total and count>=20 and count/total>=.85 and count/((X-x)*(Y-y))>=.12:out.append(b)
    return out


def inspect_view(rgb, depth, bg, pos, rot, fovy, paper, size, sensor, name, out, save):
    xyz=world_points(depth,pos,rot,fovy);mask,above=foreground(depth,bg,xyz,paper,size)
    rows,labels=proposals(xyz,mask,above)
    save(name+'.png',rgb);np.save(out/(name+'_depth.npy'),depth,allow_pickle=False)
    np.save(out/(name+'_background_depth.npy'),bg,allow_pickle=False)
    save(name+'_foreground.png',np.repeat((mask.astype('uint8')*255)[:,:,None],3,axis=2))
    boxes=sensor.detect(rgb)['boxes'];overlay=rgb.copy();h,w=depth.shape
    for i,r in enumerate(rows,1):
        r.update(view=name,view_id=f'{name}_{i:02d}');x,y,X,Y=r['bbox_xyxy'];k=r['component']
        if not r['rejection']:
            # Tight crop can contain overlapping *rectangles* but not foreign foreground.
            a,b,A,B=max(0,x-4),max(0,y-4),min(w,X+4),min(h,Y+4)
            sub=labels[b:B,a:A];other=np.count_nonzero((sub!=0)&(sub!=k))
            if other>max(12,.015*r['depth_pixels']):
                r['rejection']='foreign foreground in crop'
            else:
                crop=rgb[b:B,a:A];r['crop_xyxy']=[a,b,A,B];r['crop_file']=r['view_id']+'.png';save(r['crop_file'],crop)
                enlarged=cv2.resize(crop,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
                cb=sensor.detect(enlarged)['boxes']
                cb=[dict(q,bbox=[q['bbox'][0]/3+a,q['bbox'][1]/3+b,q['bbox'][2]/3+a,q['bbox'][3]/3+b]) for q in cb]
                full=matches_mask(boxes,labels,k);roi=matches_mask(cb,labels,k)
                r.update(full_evidence=full,crop_evidence=roi)
                chosen=v1.decide_class(full,roi)
                if chosen and chosen['name'] in v1.EXPECTED:
                    r.update(class_verified=True,confidence=chosen['confidence']);r['class']=chosen['name']
                else:r['reason']='no unique supported YOLO class'
        color=(50,220,60) if r['class_verified'] else (255,100,30)
        cv2.rectangle(overlay,(x,y),(X,Y),color,2);cv2.putText(overlay,r['view_id']+' '+str(r['class'] or '?'),(x,max(13,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
    save(name+'_objects.png',overlay)
    return rows,boxes


def fuse(view_rows):
    """Use uncut overhead components as spatial anchors; class comes only from YOLO.
    Additional views must match uniquely in XY and height. No expected class is assigned.
    """
    anchors=[r for r in view_rows['top'] if not r['rejection']]
    clusters=[[r] for r in anchors]; issues=[]
    for view,rows in view_rows.items():
        if view=='top':continue
        assigned={}
        for r in rows:
            if r['rejection']:continue
            possible=[i for i,a in enumerate(anchors)
                      if np.linalg.norm(np.asarray(a['observed_center_xy_mm'])-r['observed_center_xy_mm'])<=MATCH_MM
                      and abs(a['height_mm']-r['height_mm'])<=HEIGHT_MM]
            if len(possible)==1:assigned.setdefault(possible[0],[]).append(r)
            elif r['class_verified']:issues.append(dict(view_id=r['view_id'],reason='unmatched or ambiguous verified observation',matches=possible))
        for i,group in assigned.items():
            if len(group)==1:clusters[i].extend(group)
            else:issues.append(dict(view=view,reason='multiple observations match same anchor',anchor=i))
    fused=[]
    for i,group in enumerate(clusters,1):
        a=group[0]; verified=[r for r in group if r['class_verified']]
        names={r['class'] for r in verified}
        best=max(verified,key=lambda r:r['confidence']) if len(names)==1 else None
        row=dict(object_id=f'obj_{i:02d}',**{'class':best['class'] if best else None},class_verified=best is not None,
                 confidence=best['confidence'] if best else None, surface_xyz_mm=a['surface_xyz_mm'],
                 observed_center_xy_mm=a['observed_center_xy_mm'],height_mm=a['height_mm'],quality='UNKNOWN',motion_authorized=False,
                 views=[r['view_id'] for r in group],best_crop=best.get('crop_file') if best else None,
                 best_view=best['view'] if best else None, class_evidence=sorted(names))
        fused.append(row)
    result=v1.summary(fused);result['association_issues']=issues
    if issues:result['status']='NEEDS_REOBSERVATION'
    return fused,result


def self_test():
    # The existing test suite checks XML cloning and count/class consistency.
    v1.self_test()
    d=np.ones((4,4))*.3;xyz=world_points(d,[0,0,.5],np.eye(3),52)
    assert xyz.shape==(4,4,3) and np.allclose(xyz[:,:,2],.2)
    xyz[:,:,2]=.03;bg=d.copy();bg[1:3,1:3]+=.02
    m,_=foreground(d,bg,xyz,[0,0,0],[1,1,.001]);assert m.sum()==4
    labels=np.zeros((50,60),int);labels[10:30,10:30]=1;labels[10:30,35:55]=2
    box=dict(name='wood_cube',confidence=.9,bbox=[10,10,30,30]);assert matches_mask([box],labels,1)==[box]
    assert not matches_mask([dict(box,bbox=[10,10,55,30])],labels,1)
    def r(i,x,c=None,view='top'):
        return dict(view=view,view_id=f'{view}_{i}',observed_center_xy_mm=[x,0],height_mm=30,surface_xyz_mm=[x,0,31],rejection=None,class_verified=bool(c),**{'class':c},confidence=.9,crop_file='test.png')
    classes=['vita500']*3+['paper_cup','wood_cube','pingpong'];top=[r(i,i*50) for i in range(6)]
    side=[r(i,i*50+3,c,'far') for i,c in enumerate(classes)]
    fused,res=fuse({'top':top,'far':side});assert res['status']=='MIXED_OBSERVATION_READY' and len(fused)==6
    assert fuse({'top':top,'far':side[:-1]})[1]['status']=='NEEDS_REOBSERVATION'
    assert fuse({'top':top,'far':side+[r(9,400,'wood_cube','far')]})[1]['status']=='NEEDS_REOBSERVATION'
    assert fuse({'top':top,'far':side,'side_l':[r(1,0,'paper_cup','side_l')]})[1]['status']=='NEEDS_REOBSERVATION'
    assert fuse({'top':top,'far':side+[r(9,2,'vita500','far')]})[1]['status']=='NEEDS_REOBSERVATION'
    world=ET.Element('worldbody');ET.SubElement(world,'geom',name='paper',pos='.2 0 0',size='.105 .1485 .0005');add_cameras(world)
    assert len(world.findall('camera'))==4
    for cam in world.findall('camera'):
        x,y=np.fromstring(cam.get('xyaxes'),sep=' ').reshape(2,3);assert np.allclose([np.linalg.norm(x),np.linalg.norm(y),x@y],[1,1,0],atol=1e-8)
    print('Multi-view projection, background, mask matching, association and camera XML tests passed; synthetic only')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:self_test();return 0
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim,scene_objects as scene,mujoco
    from vision import YoloSensor
    out=BASE/'l3_integrated_scene_v2_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(scope='simulation virtual RGB-D multi-view; calibrated empty scene; no quality or motion',status='BLOCKED',motion_authorized=False,hardware_motion_authorized=False)
    def emit(tag,v):print(tag,json.dumps(v,ensure_ascii=False),flush=True)
    def save(name,rgb):
        ok,encoded=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        if not ok:raise ValueError('PNG encoding failed')
        (out/name).write_bytes(encoded.tobytes())
    original=sim.add_scene_objects
    with tempfile.TemporaryDirectory() as tmp:
        texture=Path(tmp)/'cube.png';texture.write_bytes(v1.texture_bytes())
        def build(assets,world,top,selection):
            v1.build_scene(scene,original,assets,world,top,texture);add_cameras(world)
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
            emit('[RESULT]',result)
        sim.run_simulation=run;sys.argv=[sys.argv[0]]
        try:sim.main()
        except Exception as exc:report.update(status='BLOCKED',error=f'{type(exc).__name__}: {exc}');emit('[BLOCKED]',report['error'])
        finally:
            (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('[SAVED]',out,flush=True)
    return 0 if report['status']=='MIXED_OBSERVATION_READY' else 1

