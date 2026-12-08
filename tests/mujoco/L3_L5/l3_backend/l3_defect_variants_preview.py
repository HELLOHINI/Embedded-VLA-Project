"""Read-only L3 defect shape preview for simulation_l2_O. No original files edited."""
import argparse
from pathlib import Path
import sys
import time
from math import sin, cos, pi, exp
from queue import Empty

CASES = ('batch_a', 'no_cap', 'missing_label', 'dented_ball', 'dented_cup')


def dented_ball(scene, assets, body):
    """Photo P02-inspired concave shell; original sphere remains for collision only."""
    from math import sqrt
    n, rings = 48, 24
    axis = (0.36, -0.25, 0.899)
    norm = sqrt(sum(a*a for a in axis))
    axis = tuple(a/norm for a in axis)
    def point(t, p):
        u = (sin(t)*cos(p), sin(t)*sin(p), cos(t))
        dot = sum(a*b for a,b in zip(u, axis))
        # Deep, local inward depression with a smooth shoulder.
        r = .020 - .0105 * exp(-((1-dot)/.15)**2)
        return tuple(r*x for x in u)
    verts = [point(0,0)]
    for j in range(1,rings):
        verts.extend(point(pi*j/rings, 2*pi*i/n) for i in range(n))
    verts.append(point(pi,0))
    faces = []
    for i in range(n):
        k=(i+1)%n
        faces.append((0,1+i,1+k))
        for j in range(rings-2):
            a=1+j*n+i; b=1+j*n+k
            faces.extend(((a,a+n,b),(b,a+n,b+n)))
        a=1+(rings-2)*n+i; b=1+(rings-2)*n+k
        faces.append((a,len(verts)-1,b))
    name='l3_ball_dent_visual'
    scene._mesh(assets,name,verts,faces)
    body.find("geom[@name='pingpong']").set('rgba','0 0 0 0')
    scene._geom(body,name,'mesh',scene.ORANGE,mesh=name)


def deform_cup_ring(original, radius, height, segments):
    """P09/P16/P17-inspired inward fold, elliptical rim and uneven upper edge."""
    if height <= .002:
        return original(radius,height,segments)
    w=min(1.,max(0.,height/.074))
    out=[]
    for i in range(segments):
        a=2*pi*i/segments
        fold=exp(-((1-cos(a-.65))/.18)**2)
        radial=1 - w*(.40*fold + .08*(1+cos(2*a))*.5)
        x=radius*cos(a)*radial
        y=radius*sin(a)*radial*(1-.13*w)
        z=height - w*w*(.007*fold + .003*(1+sin(3*a))*.5)
        out.append((x,y,z))
    return out


def remove_bottle_parts(body, variant):
    prefix='vita500_cap' if variant=='no_cap' else 'vita500_label'
    removed=[]
    for geom in list(body.findall('geom')):
        name=geom.get('name','')
        if name==prefix or name.startswith(prefix+'_'):
            body.remove(geom); removed.append(name)
    if not removed:
        raise RuntimeError('Expected bottle geometry not found: '+prefix)
    return removed


def install(scene, sim, case):
    original=sim.add_scene_objects
    cup=scene._cup
    cup_changed=case in ('batch_a','dented_cup')
    ball_changed=case in ('batch_a','dented_ball')
    bottle_variant='no_cap' if case in ('batch_a','no_cap') else ('missing_label' if case=='missing_label' else None)
    def add(assets,world,paper_top,selection):
        original_ring=scene._ring
        def modified_cup(*args,**kwargs):
            scene._ring=lambda r,h,n: deform_cup_ring(original_ring,r,h,n)
            try:
                return cup(*args,**kwargs)
            finally:
                scene._ring=original_ring
        if cup_changed:
            scene._cup=modified_cup
        try:
            original(assets,world,paper_top,selection)
        finally:
            scene._cup=cup
        if ball_changed:
            body=world.find("body[@name='pingpong']")
            if body is not None:
                dented_ball(scene,assets,body)
        if bottle_variant:
            body=world.find("body[@name='vita500']")
            if body is not None:
                remove_bottle_parts(body,bottle_variant)
    sim.add_scene_objects=add


def read_only_loop(model,data,arm,safety,viewer,commands):
    # Original main sets calibrated LOOK and fixed object positions. Keep those unchanged.
    # No physics stepping, IK, grasp or sort commands in this visual inspection.
    seen=0; last=0.; frozen=False
    detector=viewer.detector
    while viewer.is_running():
        try:
            command=commands.get_nowait()
            if command is None:
                return
            print('[PREVIEW] Motion command ignored. Use Quit to exit.',flush=True)
        except Empty:
            pass
        viewer.set_controls((),None,True)
        viewer.draw('DEFECT PREVIEW | frozen LOOK | no motion',data.qpos[arm.addresses])
        if detector and detector.updated != last and detector.result is not None and not frozen:
            last=detector.updated; seen+=1
            print('[PREVIEW FRAME %d/3] '%seen + ', '.join('%s %.1f%%'%(b['name'],100*b['confidence']) for b in detector.result['boxes']),flush=True)
            if seen>=3:
                # Static scene: keep the final annotated image on screen and stop new requests.
                detector.update=lambda capture: None
                frozen=True
                print('[PREVIEW] 3 frames complete. Screenshot now; Quit when done.',flush=True)
        time.sleep(.04)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=CASES,default='batch_a')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    if not (root/'dofbot_sim.py').is_file():
        raise SystemExit('Place this script beside the simulation_l2_O folder.')
    sys.path.insert(0,str(root))
    import dofbot_sim as sim
    import scene_objects as scene
    from vision import LiveYolo
    install(scene,sim,args.case)
    # Safe to keep a snapshot visible: robot and objects remain static in this preview.
    LiveYolo.display=lambda self:self.preview
    sim.run_simulation=read_only_loop
    sys.argv=[sys.argv[0]]
    print('[PREVIEW] Case:',args.case,'| no robot motion | three YOLO snapshots only',flush=True)
    print('[PREVIEW] Existing body names retained. No quality verdict or grasp validation.',flush=True)
    sim.main()

