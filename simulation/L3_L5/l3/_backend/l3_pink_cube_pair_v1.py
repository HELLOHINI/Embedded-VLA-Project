"""Two-cube read-only multiview validation. No hardware or movement.
Reuses the existing integrated quality pipeline and pink DB panels.
NORMAL_VISIBLE is only a three-view negative result, not full quality certification.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
KEYS = ('localized_stain', 'artificial_mark', 'shape_damage')


def classify(row):
    if row.get('class') != 'wood_cube' or row.get('class_verified') is not True:
        return 'UNKNOWN'
    ev = row.get('inspection_views', [])
    # Require three distinct, valid observations; communication errors cannot pass.
    if len(ev) != 3 or {e.get('view') for e in ev} != {1, 2, 3}:
        return 'UNKNOWN'
    if any('error' in e for e in ev):
        return 'UNKNOWN'
    vs = [e.get('vlm', {}) for e in ev]
    if any(v.get('target_visible') != 'YES' for v in vs):
        return 'UNKNOWN'
    checks = [v.get('checks', {}) for v in vs]
    if any(c.get(k) not in ('YES', 'NO', 'UNKNOWN') for c in checks for k in KEYS):
        return 'UNKNOWN'
    if sum(any(c[k] == 'YES' for k in KEYS[:2]) for c in checks) >= 2:
        return 'DEFECT_MARK'
    if all(c[k] == 'NO' for c in checks for k in KEYS):
        return 'NORMAL_VISIBLE'
    return 'UNKNOWN'


def selections(rows):
    if len(rows) != 2 or len({r.get('object_id') for r in rows}) != 2 or any(not r.get('object_id') for r in rows):
        return None
    states = [classify(r) for r in rows]
    if sorted(states) != ['DEFECT_MARK', 'NORMAL_VISIBLE']:
        return None
    result = {}
    for state, dest, command in [('DEFECT_MARK', 'red', '얼룩 있는 원목 큐브를 오른쪽 박스로 옮겨줘'), ('NORMAL_VISIBLE', 'blue', '정상 원목 큐브를 왼쪽 박스로 옮겨줘')]:
        r = rows[states.index(state)]
        result[state] = dict(command=command, object_id=r['object_id'], observed_center_xy_mm=r.get('observed_center_xy_mm'), destination_box=dest, motion_authorized=False)
    return result


def self_test():
    def row(oid, mark=False):
        return dict(object_id=oid, **{'class':'wood_cube'}, class_verified=True, inspection_views=[dict(view=i,vlm=dict(target_visible='YES',checks=dict(localized_stain='NO',artificial_mark='YES' if mark else 'NO',shape_damage='NO'))) for i in (1,2,3)])
    n,d=row('a'),row('b',True)
    assert classify(n)=='NORMAL_VISIBLE' and classify(d)=='DEFECT_MARK'
    assert selections([n,d])['DEFECT_MARK']['object_id']=='b'
    assert selections([d,n])['NORMAL_VISIBLE']['object_id']=='a'
    assert selections([n,row('c')]) is None
    assert selections([d,row('c',True)]) is None
    assert selections([n,dict(d,object_id='a')]) is None
    assert classify(dict(d,class_verified=False))=='UNKNOWN'
    assert classify(dict(d,inspection_views=d['inspection_views'][:2]))=='UNKNOWN'
    bad=copy.deepcopy(d);bad['inspection_views'][2]['error']='connection reset';assert classify(bad)=='UNKNOWN'
    bad=copy.deepcopy(n);bad['inspection_views'][0]['vlm']['checks']['shape_damage']='UNKNOWN';assert classify(bad)=='UNKNOWN'
    print('[SELF TEST] 10 synthetic classification/selection checks passed; no motion or network')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true');p.add_argument('--swap',action='store_true');a=p.parse_args()
    if a.self_test: self_test();return 0
    import numpy as np
    import l3_integrated_quality_v3 as q
    import l3_pink_cube_quality_probe_v2 as pink
    import l3_cube_db_preview_v3 as db
    import l3_pink_cube_integrated_probe as probe
    import tempfile
    for *_,name in db.FACES:
        if not (db.ASSETS/(name+'.png')).is_file(): raise FileNotFoundError(db.ASSETS/(name+'.png'))
    old=(q.v1.build_scene,q.v1.LAYOUT,q.v1.EXPECTED,q.CUBE_PROMPT,q.quality_all,sys.argv[:])
    original_quality=q.quality_all
    side=-.055 if a.swap else .055
    outcome={'ok':False}
    # Use existing approved normal cube geometry and texture; add pink DB panels to clone only.
    # Names are for fixture construction and post-selection evaluation, never quality inference.
    with tempfile.TemporaryDirectory(prefix='pink_pair_') as tmp:
        folder=Path(tmp)
        def base_builder(scene,original,assets,world,top,texture):
            original(assets,world,top,'wood_cube')
            body=world.find("body[@name='wood_cube']")
            if body is None: raise RuntimeError('Original cube not found')
            normal=copy.deepcopy(body)
            for elem in normal.iter():
                name=elem.get('name')
                if name:
                    if not name.startswith('wood_cube'): raise RuntimeError('Unexpected cube element name: '+name)
                    elem.set('name','wood_cube_b'+name[len('wood_cube'):])
            world.append(normal)
            # Existing pink wrapper intercepts this exact old skin call; it never adds old texture.
            scene._box_print(assets,body,'mixed_cube_skin',(.01506,.015,.01506),())
        def build(scene,original,assets,world,top,texture):
            return probe.replace_cube(base_builder,scene,original,assets,world,top,texture,folder)
        def inspect(fused,model,data,viewer,sensor,paper,out,save,depth_render,args):
            original_summary=original_quality(fused,model,data,viewer,sensor,paper,out,save,depth_render,args)
            for r in fused:
                r['pair_surface_state']=classify(r)
                print('[PAIR QUALITY]',json.dumps(dict(object_id=r['object_id'],state=r['pair_surface_state'],xy=r.get('observed_center_xy_mm')),ensure_ascii=False),flush=True)
            chosen=selections(fused)
            # Evaluate identity only AFTER selection. Fixture positions are never passed to classifier.
            correct=False
            if chosen:
                expected={'DEFECT_MARK':np.array([225.,side*1000]),'NORMAL_VISIBLE':np.array([225.,-side*1000])}
                correct=all(np.linalg.norm(np.asarray(chosen[k]['observed_center_xy_mm'],float)-xy)<15 for k,xy in expected.items())
            outcome['ok']=bool(chosen and correct)
            result=dict(status='PAIR_SELECTION_READY' if outcome['ok'] else 'PAIR_NEEDS_REOBSERVATION',pair_selections=chosen,fixture_evaluation_pass=correct,swap=a.swap,selection_mode='fixed command intent; no LLM language test',normal_scope='visible three-view criteria only',motion_authorized=False,hardware_motion_authorized=False)
            (out/'pair_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            print('[PAIR RESULT]',json.dumps(result,ensure_ascii=False),flush=True)
            # Keep original quality report conservative; separate scoped pair result.
            return dict(original_summary, pair_status=result['status'], pair_selections=chosen, fixture_evaluation_pass=correct, swap=a.swap)
        try:
            q.v1.build_scene=build;q.v1.LAYOUT={'wood_cube':(.225,side,0),'wood_cube_b':(.225,-side,0)};q.v1.EXPECTED={'wood_cube':2}
            q.CUBE_PROMPT=pink.CUBE_PROMPT;q.quality_all=inspect;sys.argv=[old[-1][0]]
            print('[PAIR TEST] multiview; swapped='+str(a.swap)+'; no motion; two fixed intents',flush=True)
            rc=q.main()
        finally:
            q.v1.build_scene,q.v1.LAYOUT,q.v1.EXPECTED,q.CUBE_PROMPT,q.quality_all,sys.argv=old
    return 0 if outcome['ok'] else 1

