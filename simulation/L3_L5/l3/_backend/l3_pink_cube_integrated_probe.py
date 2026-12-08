"""Use pink DB V3 in existing V5 six-object fixture; observation/selection only.
No edits to source files, no robot execution, no hardware.
"""
import argparse
import datetime
import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from l3_cube_db_preview_v3 import add_panels, ASSETS, FACES

BASE=Path(__file__).resolve().parent

def replace_cube(builder, scene, original, assets, world, top, texture, folder):
    old_print=scene._box_print
    skipped=[]
    def intercept(*args, **kwargs):
        if len(args)>=3 and args[2]=='mixed_cube_skin':
            if len(args)<2 or args[1].get('name')!='wood_cube':
                raise RuntimeError('Unexpected old skin target')
            skipped.append(args[1]); return None
        return old_print(*args, **kwargs)
    scene._box_print=intercept
    try:
        builder(scene,original,assets,world,top,texture)
    finally:
        scene._box_print=old_print
    body=world.find("body[@name='wood_cube']")
    if len(skipped)!=1 or skipped[0] is not body:
        raise RuntimeError('Old cube skin hook did not match exactly once')
    if any(g.get('name','').startswith('mixed_cube_skin') for g in body.findall('geom')):
        raise RuntimeError('Unexpected old skin geometry remains')
    candidates=[]
    for g in body.findall('geom'):
        if g.get('type','sphere')!='box': continue
        half=np.fromstring(g.get('size',''),sep=' ')
        if half.shape==(3,) and np.allclose(half,.015,atol=.001) and (g.get('contype','1')!='0' or g.get('conaffinity','1')!='0'):
            candidates.append((g,half))
    if len(candidates)!=1: raise RuntimeError(f'Expected one 30mm collision box; found {len(candidates)}')
    g,half=candidates[0]
    if any(k in g.attrib for k in ('euler','axisangle','xyaxes','zaxis')) or ('quat' in g.attrib and not np.allclose(np.fromstring(g.get('quat'),sep=' '),[1,0,0,0])):
        raise RuntimeError('Rotated collision geom not supported')
    center=np.fromstring(g.get('pos','0 0 0'),sep=' ')
    before=[(child,ET.tostring(child)) for child in body]
    add_panels(assets,body,center,half,folder)
    assert all(ET.tostring(c)==b for c,b in before)
    new=[c for c in body if all(c is not old for old,_ in before)]
    if len(new)!=6 or any(c.tag!='geom' or any(c.get(k)!='0' for k in ('mass','contype','conaffinity')) for c in new):
        raise RuntimeError('New panels failed visual-only guard')
    print('[PINK FIXTURE] six DB faces added; original cube geoms unchanged; old skin skipped',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['rule','ollama'],default='ollama')
    p.add_argument('--command',default='얼룩 있는 원목 큐브를 오른쪽 박스로 옮겨줘')
    args=p.parse_args()
    for *_,name in FACES:
        if not (ASSETS/(name+'.png')).is_file(): raise FileNotFoundError(ASSETS/(name+'.png'))
    import l3_integrated_execution_v5 as v5
    folder=BASE/'l3_pink_integration_assets_runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    old_builder=v5.v1.build_scene; old_other=v5.execute_other; old_bottle=v5.execute_bottle
    old_argv=sys.argv[:]; result={'selected':False}
    def build(scene,original,assets,world,top,texture):
        return replace_cube(old_builder,scene,original,assets,world,top,texture,folder)
    def stop(model,data,arm,safety,viewer,commands,scene,paper,report,selected,views,out,save,emit,args):
        # V5 has already applied its explicit defect and destination gates.
        is_cube=selected.get('class')=='wood_cube'
        report.update(status='PINK_SELECTION_READY' if is_cube else 'PINK_SELECTION_WRONG_CLASS',motion_authorized=False,hardware_motion_authorized=False)
        report['pink_probe_selected']=selected
        result['selected']=is_cube
        emit('[PINK SELECTION]',dict(status=report['status'],selected=selected))
        print('[PINK PROBE] Stopped before any pick/place planning or execution.',flush=True)
    try:
        v5.v1.build_scene=build; v5.execute_other=stop; v5.execute_bottle=stop
        sys.argv=[old_argv[0],'--mode',args.mode,'--command',args.command]
        rc=v5.main()
    finally:
        v5.v1.build_scene=old_builder; v5.execute_other=old_other; v5.execute_bottle=old_bottle; sys.argv=old_argv
    return 0 if result['selected'] else (rc or 1)

