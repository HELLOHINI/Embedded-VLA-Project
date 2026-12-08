"""Integrated execution V3: diversified outer-bottle approach search. No hardware.
Uses fresh V3 observation and command V2; geometry and collision verification in MuJoCo.
Supports one observed bottle (normal, no-cap, or missing-label) per run. Other classes remain unsupported.
"""
from l3_integrated_quality_v3 import (argparse,json,sys,tempfile,datetime,Path,cv2,np,v1,BASE,VIEWS,inspect_view,fuse,add_quality_camera,quality_all,quality_self_test,rim_self_test)
import l3_integrated_scene_v2 as obs2
import l3_integrated_command_v2 as command
from l3_command_demo_v4 import verify_upright,verify_lift,verify_placement,tilt_deg
import math,time
from queue import Empty
DEFAULT_COMMAND=command.COMMANDS[0]

BOTTLE_NAMES = frozenset(('vita500','vita500_b','vita500_c'))

def single_target(decision):
    s=decision.get('selected',[]); intent=decision.get('intent',{})
    if decision.get('status')!='SELECTED_FOR_PREVIEW' or len(s)!=1 or s[0].get('class')!='vita500' or intent.get('class_filter')!='vita500' or intent.get('quantity')!=1:
        raise ValueError('This pilot supports one explicitly requested bottle only')
    row=s[0]; quality=row.get('observed_quality'); defects=row.get('observed_defects',[])
    filt=intent.get('defect_filter'); q=intent.get('quality_filter')
    if row.get('destination_box')!= {'left':'blue','right':'red'}.get(intent.get('box')) or row.get('destination_box') not in ('blue','red'):
        raise ValueError('Destination mismatch')
    if not ((quality=='NORMAL' and q=='NORMAL' and filt=='none' and not defects) or (quality=='DEFECT' and q=='DEFECT' and filt in ('no_cap','missing_label') and filt in defects)):
        raise ValueError('Explicit verified bottle quality required')
    return row

def bind_all(rows,bodies,tolerance=10.):
    if len(rows)!=6 or len(bodies)!=6 or len({r['object_id'] for r in rows})!=6:raise ValueError('Six unique identities required')
    mapping={}
    for r in rows:
        xy=r['observed_center_xy_mm']
        hits=[(n,math.dist(xy,b['xy'])) for n,b in bodies.items() if b['class']==r['class'] and math.dist(xy,b['xy'])<=tolerance]
        if len(hits)!=1:raise ValueError('Missing or ambiguous body binding: '+r['object_id'])
        n,d=hits[0];mapping[r['object_id']]=dict(body=n,xy_error_mm=round(d,3))
    if len({v['body'] for v in mapping.values()})!=6:raise ValueError('Non-bijective binding')
    return mapping

def max_shift(state,origins):
    return max(float(np.linalg.norm(state.xpos[i]-p)*1000) for i,p in origins.items())

def outer_search_specs():
    # Round-robin families: each batch tries distinct heights, directions and tilts.
    # Distances in metres; only the pose fit, not fixture identity, determines direction.
    stations=((.079,0.,.042),(.075,.006,.040),(.085,.006,.040),(.065,.010,.038),
              (.052,0.,.042),(.085,0.,.0416),(.075,.012,.035),(.092,.005,.037))
    families=((54,0,'out',.060),(48,12,'vertical',.065),(65,-12,'in',.070),
              (43,0,'direct',0.),(60,-24,'out',.075),(40,24,'other_side',.070),
              (67,0,'direct',0.),(22,0,'vertical',.080),(54,24,'in',.056),
              (60,-12,'other_side',.056),(40,0,'out',.056),(75,12,'direct',0.),
              (0,0,'vertical',.065),(48,-24,'other_side',.075),(54,0,'in',.060),
              (60,12,'direct',0.))
    for cycle in range(len(stations)):
        for index,family in enumerate(families):
            yield stations[(cycle+index)%len(stations)],family


def outer_search_self_test():
    specs=list(outer_search_specs())
    assert len(specs)==128 and len(set(specs))==128
    first=specs[:16]
    assert len({station[0] for station,_ in first})==6
    assert {family[2] for _,family in first}=={'out','in','other_side','vertical','direct'}
    assert all(.052<=station[0]<=.092 and .035<=station[2]<=.042 for station,_ in specs)
    assert all(family[3]>0 for _,family in specs if family[2]!='direct')
    print('5 diversified approach scheduling checks passed; synthetic only')


def execution_self_test():
    names=list(v1.LAYOUT);bodies={n:dict(xy=[i*50.,0.],**{'class':'vita500' if n.startswith('vita500') else n}) for i,n in enumerate(names)}
    rows=[dict(object_id=str(i),observed_center_xy_mm=b['xy'],**{'class':b['class']}) for i,b in enumerate(bodies.values())]
    assert bind_all(rows,bodies)['0']['body']==names[0]
    assert bind_all(rows[::-1],bodies)['0']['body']==names[0]
    for altered in (rows[:-1], [dict(rows[0],observed_center_xy_mm=[1000,0]),*rows[1:]], [dict(rows[0],**{'class':'wood_cube'}),*rows[1:]], [dict(rows[0],object_id=rows[1]['object_id']),*rows[1:]]):
        try:bind_all(altered,bodies)
        except ValueError:pass
        else:raise AssertionError('Unsafe binding accepted')
    r=dict(status='SELECTED_FOR_PREVIEW',selected=[dict(**{'class':'vita500'},observed_quality='DEFECT',observed_defects=['no_cap'],destination_box='red')],intent=dict(class_filter='vita500',quality_filter='DEFECT',defect_filter='no_cap',quantity=1,box='right'))
    assert single_target(r)==r['selected'][0]
    missing=dict(r,selected=[dict(r['selected'][0],observed_defects=['missing_label'])],intent=dict(r['intent'],defect_filter='missing_label'))
    normal=dict(r,selected=[dict(r['selected'][0],observed_quality='NORMAL',observed_defects=[],destination_box='blue')],intent=dict(r['intent'],quality_filter='NORMAL',defect_filter='none',box='left'))
    assert single_target(missing)==missing['selected'][0]
    assert single_target(normal)==normal['selected'][0]
    for bad in (dict(r,selected=[]),dict(r,selected=r['selected']*2),dict(r,intent=dict(r['intent'],defect_filter='none')),dict(r,status='CLARIFY'),dict(r,intent=dict(r['intent'],box='left')),dict(r,intent=dict(r['intent'],quantity=0)),dict(normal,selected=[dict(normal['selected'][0],observed_defects=['no_cap'])]),dict(missing,selected=r['selected'])):
        try:single_target(bad)
        except ValueError:pass
        else:raise AssertionError('Unsafe target accepted')
    assert all(name in BOTTLE_NAMES for name in ('vita500','vita500_b','vita500_c'))
    assert 'paper_cup' not in BOTTLE_NAMES
    print('19 integrated binding and bottle target guard checks passed; synthetic only')


def execute_bottle(model,data,arm,safety,viewer,commands,scene,paper,report,selected,views,out,save,emit,args):
    import mujoco
    from vision import DepthObservation
    from camera_pose import fit_pose
    from object_pick import ObjectPlanner,GRIP_CHECKS,UPRIGHT_LIFT_CHECK,motion_pose,FRAME_INTERVAL,both_pads_touch,plan_box_drop,_on_box_floor
    def persist():(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    def check_stop():
        if not viewer.is_running():raise RuntimeError('Viewer closed')
        while True:
            try:c=commands.get_nowait()
            except Empty:break
            if c is None or (isinstance(c,str) and c in ('quit','reset')):raise RuntimeError('User stopped simulation')
    destination_box=selected['destination_box'];target=selected['object_id']
    report.update(status='PLANNING',execute_requested=args.execute,candidate_trials=[],drop_trials=[],live_stages=[],drop_stages=[],simulation_motion_started=False)
    bodyxy={n:dict(xy=(data.body(n).xpos[:2]*1000).tolist(),**{'class':'vita500' if n.startswith('vita500') else n}) for n in v1.LAYOUT}
    binding=bind_all(report['objects'],bodyxy);report['binding']=binding;emit('[BINDING]',binding)
    body_name=binding[target]['body']
    if body_name not in BOTTLE_NAMES:raise ValueError('Selected body is not a bottle')
    body=model.body(body_name).id
    obstacle={model.body(n).id for n in v1.LAYOUT if n!=body_name}
    if len(obstacle)!=5:raise ValueError('Five protected bodies required')
    report['selected_body']=body_name
    other_initial={i:data.xpos[i].copy() for i in obstacle}
    # Fresh top-component cloud from the current run.
    cam='l3_obs_top';c=data.camera(cam);depth=np.load(out/'top_depth.npy',allow_pickle=False);bg=np.load(out/'top_background_depth.npy',allow_pickle=False)
    xyz=obs2.world_points(depth,c.xpos.copy(),c.xmat.copy(),float(model.camera(cam).fovy[0]));mask,above=obs2.foreground(depth,bg,xyz,paper.pos.copy(),paper.size.copy());_,labels=obs2.proposals(xyz,mask,above)
    row=next(r for r in report['objects'] if r['object_id']==target);anchor=next(r for r in views['top'] if r['view_id'] in row['views']);pts=xyz[labels==anchor['component']]
    if len(pts)<100 or not np.isfinite(pts).all():raise ValueError('Insufficient target depth')
    # Simulator collision-shape template for the bound body, not its actual world pose.
    template_state=mujoco.MjData(model);j=template_state.joint(body_name+'_free');j.qpos[:]=[3,0,.2,1,0,0,0];mujoco.mj_forward(model,template_state)
    template=scene.collision_points(model,template_state,body_name,surface_step=.004)-j.qpos[:3]
    top=float(paper.pos[2]+paper.size[2]);origin,quat,error=fit_pose('vita500',DepthObservation(np.asarray(row['surface_xyz_mm'])/1000,pts),template,top)
    if not np.isfinite(np.r_[origin,quat,error]).all() or error>.008 or np.linalg.norm(origin[:2]-np.asarray(row['observed_center_xy_mm'])/1000)>.012:raise ValueError('Target pose fit gate failed')
    if np.linalg.norm(origin[:2]-data.xpos[body,:2])>.010:raise ValueError('Simulator pose association mismatch')
    report['target_fit']=dict(position_mm=(origin*1000).round(3).tolist(),fit_error_mm=round(float(error*1000),3));emit('[FIT]',report['target_fit'])
    def clone(source):
        state=mujoco.MjData(model);spec=mujoco.mjtState.mjSTATE_INTEGRATION;buf=np.empty(mujoco.mj_stateSize(model,spec));mujoco.mj_getState(model,source,buf,spec);mujoco.mj_setState(model,state,buf,spec);mujoco.mj_forward(model,state);return state
    geometry=clone(data);geometry.joint(body_name+'_free').qpos[:]=np.r_[origin,quat];mujoco.mj_forward(model,geometry)
    if geometry.xmat[body].reshape(3,3)[2,2]<.95:raise ValueError('Upright target required')
    # Other five poses remain simulator collision-state truth; not a real perception-only planner.
    report['obstacle_scope']='all five actual simulated collision bodies; target fitted from fresh depth; simulator-only'
    # Class-aware adapter copied from the supplied L2 planner; original files unchanged.
    from collections import Counter
    from itertools import product
    from object_pick import _unit, collision_points
    from scene_objects import LONG_AXES
    def bottle_targets(model, data, name):
        body = data.body(name)
        points = collision_points(model, data, name)
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) * .5
        axis = body.xmat.reshape(3, 3)[:, LONG_AXES.get(name, 2)].copy()
        upright = abs(axis[2]) > .8
        if name == "battery" and not upright:
            return ([(center + [0, 0, dz], axis, .0145, 0) for dz in (.006, .005, .004, .007, .008)]
                    + [(center + [0, 0, .005], np.cross(axis, [0, 0, 1]), .0505, 0)])
        if name == "eraser" and not upright:
            return [(center + [0, 0, dz], axis, .017, 0) for dz in (.008, .006, .010, .004)]
        if name in BOTTLE_NAMES:
            rotation = body.xmat.reshape(3, 3)
            stations = ((.052, .042), (.059, .042), (.046, .042), (.065, .042))
            if not upright:
                stations = ((.052, .042), (.075, .042), (.028, .042), (.108, .023))
            return [(body.xpos + rotation @ [0, 0, z] + [0, 0, .003 if not upright else 0],
                     axis, width, 0) for z, width in stations]
        if name == "paper_cup":
            rotation = body.xmat.reshape(3, 3)
            if upright:
                return [(body.xpos + rotation @ [0, 0, z], axis, -width, 0)
                        for z, width in ((.037, .055), (.032, .053), (.046, .058), (.050, .059),
                                         (.030, .055), (.037, .058), (.046, .061), (.057, .062))]
            return [(body.xpos + rotation @ [0, 0, z] + [0, 0, .006], axis, width, 0)
                    for z, width in ((.012, .057), (.022, .060), (.005, .054), (.012, .052),
                                     (.022, .055), (.005, .049), (.030, .058), (.012, .047),
                                     (.025, .048), (.005, .045))]
        if name == "battery":
            return [(center + offset * axis, axis, .0145, 0) for offset in (0, .005, -.005, .010)]
        if name == "eraser":
            return [(center + [0, 0, .010], axis, width, 0) for width in (.011, .017)]
        if name == "pingpong":
            return [(center + [0, 0, dz], axis, .040, 0) for dz in (0, .003, -.003)]
        if name == "wood_cube":
            x, y = body.xmat.reshape(3, 3)[:, :2].T
            return [(center + [0, 0, rise], edge, .030, 0)
                    for rise in (.001, .004) for edge in (x, y)]
        return [(center + [0, 0, .001], axis, .030, 0)]

    class BottleClassPlanner(ObjectPlanner):
        def bind_for_simulation(self, data, body):
            rotation = data.xmat[self.wrist].reshape(3, 3)
            special_anchor = self.model.body(body).name in BOTTLE_NAMES
            anchor = data.geom_xpos[self.pads].mean(axis=0) if special_anchor else data.xpos[body]
            translation = rotation.T @ (anchor - data.xpos[self.wrist])
            inverse = data.xquat[self.wrist].copy()
            inverse[1:] *= -1
            relative = np.empty(4)
            mujoco.mju_mulQuat(relative, inverse, data.xquat[body])
            index = self.constraints[body]
            self.model.eq_data[index, :3] = data.xmat[body].reshape(3, 3).T @ (anchor - data.xpos[body])
            self.model.eq_data[index, 3:10] = np.r_[translation, relative]
            data.eq_active[index] = True

        def extended_grasps(self, name, targets, points):
            xyz, axis, width, _ = targets[0]
            radial = _unit(np.r_[xyz[:2], 0])
            across_radial = np.cross([0, 0, 1], radial)
            lateral = across_radial
            horizontal = np.r_[axis[:2], 0]
            lying = np.linalg.norm(horizontal) > .5
            if lying:
                lateral = _unit(np.cross(horizontal, [0, 0, 1]))
                if lateral @ across_radial < 0:
                    lateral = -lateral

            if width < 0:
                # Reach the nearer chord of an upright cup instead of its center.
                rim = points[:, 2].max()
                radius = np.max((xyz - points) @ radial)
                for fraction in (.52, .64, .42, .73):
                    back = fraction * radius
                    chord = 2 * np.sqrt(radius**2 - back**2)
                    for height, aperture in product((rim - .004, rim - .008), (.80, .91)):
                        target = xyz - back * radial
                        target[2] = height
                        yield target, lateral, -chord * aperture
            else:
                # Keep the across-object direction for long objects and use the existing
                # off-center grasp stations when their nearer end is easier to reach.
                for target, _, span, _ in targets[:4]:
                    yield target, lateral, span
                if not lying:
                    bottle = name in BOTTLE_NAMES
                    if bottle:
                        # A near-side aim point can recover a few millimetres of
                        # reach. The contact check still rejects tip-only grips.
                        xyz = max(targets, key=lambda target: target[0][2])[0]
                    depth = np.max((xyz - points) @ radial)
                    for offset, rise in product((.35 * depth, .55 * depth), (.004, .008, .012)):
                        target = xyz - offset * radial + [0, 0, rise]
                        span = width * .90 if bottle or "pingpong" in name else width
                        yield target, lateral, span

        def outer_plan(self, geometry, name, start):
            body=self.model.body(name).id
            self.transit_attempts=0  # own geometric routing before costly physics trials
            failures=Counter();stats=dict(ik_reject=0,geometry_reject=0,geometry_pass=0,generated=0)
            report['outer_approach_search']=stats
            radial=_unit(np.r_[geometry.xpos[body,:2],0.]);across=np.cross([0.,0.,1.],radial)
            # Select the outward tangent using the observed target side, not its quality or body name.
            side=across if across[1]*radial[1]>=0 else -across
            directions={'out':side,'other_side':-side,'in':-radial,'vertical':np.zeros(3)}
            movable=(set(self.constraints)-{body})|self.box_ids
            probe=mujoco.MjData(model);probe.qpos[:]=geometry.qpos
            def clear_pose(q):
                if not np.isfinite(q).all() or np.any(q<arm.lower-1e-8) or np.any(q>arm.upper+1e-8):return False
                if safety.minimum_height(q)<.002:return False
                arm.set_pose(probe,q);mujoco.mj_fwdPosition(model,probe)
                for c in probe.contact:
                    if c.dist>=0:continue
                    g,h=int(c.geom1),int(c.geom2);a,b=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                    if (a in self.arm_bodies and b in movable) or (b in self.arm_bodies and a in movable):return False
                    # Before closure, allow intended pad contact but not a wrist/link hit on target.
                    if (a==body and b in self.arm_bodies and h not in self.pads) or (b==body and a in self.arm_bodies and g not in self.pads):return False
                return True
            def clear_segment(a,b):
                n=max(1,int(np.ceil(np.max(np.abs(b-a))/np.deg2rad(2))))
                return all(clear_pose(a+(b-a)*t) for t in np.linspace(0.,1.,n+1))
            def connect(a,b,allow_tree):
                if clear_segment(a,b):return []
                if not clear_pose(b):return None
                for yaw in (a[0],b[0],(a[0]+b[0])/2):
                    # Fold upward, rotate base while clear, then extend.
                    for bend in ((0.,0.,0.),(.35,.35,.35),(.55,.65,.45)):
                        q=np.array([yaw,*bend,0.,b[5]])
                        if clear_segment(a,q) and clear_segment(q,b):return [q]
                if allow_tree:
                    route=self.clear_transit(geometry,a,b)
                    if route is not None and all(clear_segment(x,y) for x,y in zip([a,*route],[*route,b])):return route
                return None
            def reroute(path):
                split=next(i for i,(label,_,_) in enumerate(path) if label!='Approaching object')
                approach=path[:split];tail=path[split:]
                if not approach or not clear_pose(approach[-1][1]):return None
                # First prefer the original series of approach poses, then omit a colliding
                # intermediate waypoint only when a fully checked alternative exists.
                for first_index in range(len(approach)):
                    q=start;new=[];ok=True
                    for idx,(label,target,duration) in enumerate(approach[first_index:],first_index):
                        detour=connect(q,target,allow_tree=(idx==first_index and first_index==0))
                        if detour is None:ok=False;break
                        for x in detour:
                            new.append(('Avoiding obstacle',x,max(.65,float(np.max(np.abs(x-q)))/np.deg2rad(65))));q=x
                        new.append((label,target,max(duration,1.16 if idx==first_index else .28,float(np.max(np.abs(target-q)))/np.deg2rad(65))));q=target
                    if ok:return new+tail
                return None
            for station,family in outer_search_specs():
                check_stop();stats['generated']+=1
                height,inset,width=station;tilt,offset,kind,rise=family
                target=geometry.xpos[body].copy()+[0,0,height]-radial*inset
                theta=np.deg2rad(offset);lateral=np.cos(theta)*across+np.sin(theta)*np.cross([0,0,1],across)
                route=None if kind=='direct' else (directions[kind],rise)
                try:
                    path,lift,release=self.path(target,lateral,np.deg2rad(tilt),width,start,
                        variant=True,route=route,extended=False,upright_cylinder=True)
                except ValueError:
                    stats['ik_reject']+=1;continue
                path=reroute(path)
                if path is None:
                    stats['geometry_reject']+=1
                    if stats['geometry_reject']%10==0:emit('[APPROACH FILTER]',dict(stats))
                    continue
                stats['geometry_pass']+=1
                emit('[APPROACH CANDIDATE]',dict(height_mm=height*1000,inset_mm=inset*1000,tilt_deg=tilt,yaw_offset_deg=offset,route=kind,rise_mm=rise*1000,**stats))
                if trial:=self.try_path(geometry,body,start,path,failures,assisted_first=False):
                    return trial,lift,self.withdrawal_path(trial,path,release)
            emit('[APPROACH SUMMARY]',dict(stats,physics_failures=dict(failures)))
            raise ValueError('Diversified outer approach exhausted; no verified safe grasp')

        def plan(self, geometry, name, start, destination=None, retry=False):
            if name in BOTTLE_NAMES and np.linalg.norm(geometry.xpos[self.model.body(name).id,:2])>=.26:
                return self.outer_plan(geometry,name,start)
            body = self.model.body(name).id
            self.transit_attempts = 8
            failures = Counter()
            data = geometry
            points = collision_points(self.model, geometry, name)
            bounds = self.nearby_bounds(data, body, points)
            original = bottle_targets(self.model, geometry, name)
            upright_cylinder = (name == "battery" or name in BOTTLE_NAMES) and abs(original[0][1][2]) > .8
            assisted_first = (name == "battery" and not upright_cylinder) or (upright_cylinder and retry)
            shifted = list(self.shifted_targets(original, points))
            far = np.linalg.norm(geometry.xpos[body, :2]) >= .26
            if name == "paper_cup":
                axis = original[0][1]
                if axis[2] >= .8:
                    if wall_grip := self.plan_cup_wall(data, body, start, failures, destination):
                        return wall_grip
                elif abs(axis[2]) < .5:
                    radial = _unit(np.r_[geometry.xpos[body, :2], 0.])
                    facing = axis @ radial
                    if facing >= .55:
                        if grip := self.plan_cup_base(data, body, start, failures, retry=retry):
                            return grip
                        raise ValueError("종이컵 밑면 가까운 몸통을 안정적으로 잡을 경로가 없습니다.")
                    if facing <= -.55:
                        if grip := self.plan_cup_wall(data, body, start, failures, destination, upper=True):
                            return grip
                        raise ValueError("종이컵 입구 쪽 위벽을 안팎에서 집을 경로가 없습니다.")
            if far:
                targets = shifted + original
                if name == "wood_cube":
                    if rear_grip := self.plan_rear_cube(data, body, start, points, bounds, failures):
                        return rear_grip
                    if side_grip := self.plan_rear_cube(data, body, start, points, bounds, failures,
                                                       side_entry=True):
                        return side_grip
                for target, across, width in self.extended_grasps(name, targets, points):
                    for tilt, offset in product((48, 54, 43, 60, 67, 75), (0, -12, 12)):
                        c, s = np.cos(np.deg2rad(offset)), np.sin(np.deg2rad(offset))
                        lateral = c * across + s * np.cross([0, 0, 1], across)
                        try:
                            path, lift, release = self.path(target, lateral, np.deg2rad(tilt),
                                                            width, start, variant=True, extended=True,
                                                            upright_cylinder=upright_cylinder)
                        except ValueError:
                            failures["역기구학"] += 1
                            continue
                        if trial := self.try_path(data, body, start, path, failures, assisted_first):
                            return trial, lift, self.withdrawal_path(trial, path, release)
                if name in ("pingpong", "battery"):
                    if rear_grip := self.plan_rear_grip(data, name, body, start, original, failures, retry):
                        return rear_grip
            else:
                targets = original + shifted
            # Try ordinary paths before detours. Revisit multiple grasp points on the detour pass.
            for use_detours in (False, True):
                if use_detours and name == "wood_cube" and not far:
                    if side_grip := self.plan_rear_cube(data, body, start, points, bounds, failures,
                                                       side_entry=True):
                        return side_grip
                candidates = targets
                first, axis, width, angle = original[0]
                extent = np.ptp(points, axis=0)
                if use_detours and 0 < width <= .045 and max(extent) < .050:
                    inward = _unit(np.r_[first[:2], 0])
                    alternatives = [(first - .004 * inward + [0, 0, rise], axis, width, angle)
                                    for rise in (.004, .008)]
                    candidates = alternatives + targets
                for xyz, axis, width, side_tilt in candidates:
                    for tilt, lateral, variant, route in self.grasp_routes(
                            xyz, axis, width, side_tilt, name, use_detours, bounds):
                        try:
                            path, lift, release = self.path(xyz, lateral, np.deg2rad(tilt),
                                                            width, start, variant, route,
                                                            upright_cylinder=upright_cylinder)
                        except ValueError:
                            failures["역기구학"] += 1
                            continue
                        if trial := self.try_path(data, body, start, path, failures, assisted_first):
                            return trial, lift, self.withdrawal_path(trial, path, release)
            details = ", ".join(f"{reason} {n}개" for reason, n in failures.most_common(5))
            message = ("도달 가능한 파지 자세를 찾지 못했습니다."
                       if failures and all("역기구학" in reason for reason in failures)
                       else "충돌 없이 파지하고 들어 올릴 경로를 찾지 못했습니다.")
            raise ValueError(f"{name}: {message} 후보 탈락: {details}")

        def grasp_routes(self, xyz, axis, width, side_tilt, name, use_detours, bounds):
            horizontal = axis.copy()
            horizontal[2] = 0
            if np.linalg.norm(horizontal) > .5:
                across = _unit(np.cross(horizontal, [0, 0, 1]))
                if across[1] < 0:
                    across = -across
                laterals = (across, -across)
                if 0 < width <= .026:
                    for offset in (-10, 10, -18, 18, -25, 25):
                        c, s = np.cos(np.deg2rad(offset)), np.sin(np.deg2rad(offset))
                        rotated = np.array([c * across[0] - s * across[1],
                                            s * across[0] + c * across[1], 0])
                        laterals += (rotated, -rotated)
            else:
                laterals = (np.array([0, 1, 0]), np.array([1., 0, 0]))
                if name == "eraser" and width == .011:
                    laterals = laterals[::-1]
                if use_detours or "pingpong" in name or name in BOTTLE_NAMES or name == "battery":
                    across_radial = _unit(np.array([-xyz[1], xyz[0], 0]))
                    if abs(across_radial[0]) > .15:
                        laterals += (across_radial,)
            tilts = (side_tilt,) if side_tilt else (0, 22, 40)
            if name == "battery" and abs(axis[2]) <= .8:
                tilts = (40, -35, 22, 0, 55)
            if use_detours:
                tilts = tuple(dict.fromkeys((*tilts, 54, 65, -25)))
                for tilt, route, lateral in product(tilts, self.approach_routes(xyz, width, bounds),
                                                    laterals[:3]):
                    yield tilt, lateral, False, route
            else:
                for tilt, lateral, variant in product(tilts, laterals, (False, True)):
                    yield tilt, lateral, variant, None

    class UprightPlanner(BottleClassPlanner):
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
                if destination!=destination_box or protected :raise ValueError('Only requested empty destination box supported')
                if self.drop_candidates>=args.max_drop_candidates:raise RuntimeError('Bounded placement search exhausted')
                self.drop_candidates+=1
                check_stop()
                eq=model.eq_data.copy();entry={'candidate':self.drop_candidates,'stages':[]}
                try:
                    mujoco.mj_getState(model,source,self.state,self.state_spec)
                    mujoco.mj_setState(model,self.trial,self.state,self.state_spec)
                    mujoco.mj_forward(model,self.trial)
                    entry['metrics']=run_drop(self,self.trial,body,obstacle,start,path,False,entry['stages'])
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
                    try:entry['result']=run_path(self,self.trial,body,obstacle,start,path,False,trace)
                    except ValueError as exc:
                        entry['error']=str(exc)
                        if self.rejection[0]!='충돌 예측':self.rejection=('strict upright trial',str(exc))
                        return False
                notes['passed']=True;return True
            finally:
                model.eq_data[:]=eq
                report['candidate_trials'].append(notes);persist()
                if notes.get('passed'):emit('[STRICT TRIAL PASS]',{'candidate':self.candidates})
                else:
                    last=notes['trials'][-1] if notes['trials'] else {}
                    emit('[STRICT TRIAL REJECT]',{'candidate':self.candidates,'scene':last.get('scene'),'error':last.get('error'),'last_stage':last.get('stages',[None])[-1] if last.get('stages') else None})

    def run_path(planner,state,body,obstacle,start,path,live,trace):
        origin=state.xpos[body].copy();other_origin=other_initial
        pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
        grip=None;contact_confirmed=False;obstacles=obstacle|planner.box_ids
        def upright():return float(state.xmat[body].reshape(3,3)[2,2])
        def guard(carrying):
            if max_shift(state,other_origin)>5:raise ValueError('Protected object moved more than 5 mm')
            if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Invalid physics state')
            for c in state.contact:
                if c.efc_address<0:continue
                u,v=(int(model.geom_bodyid[g]) for g in (c.geom1,c.geom2))
                if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles) or (carrying and ((u==body and v in obstacles) or (v==body and u in obstacles))):
                    other=v if v in obstacles else u
                    planner.rejection=('충돌 예측',model.body(other).name)
                    if stage in ('Approaching object','Avoiding obstacle'):planner.blocked_approach=leg
                    raise ValueError(f'Obstacle contact: {model.body(u).name} / {model.body(v).name} at {stage}')
        for leg,(stage,q,duration) in enumerate(path):
            check_stop()
            row={'stage':stage,'start_axis_z':upright(),'min_axis_z':upright(),'leg_index':leg,'target_joint_deg':np.rad2deg(q).round(3).tolist()};trace.append(row)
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
        lift=float((state.xpos[body,2]-origin[2])*1000);shift=max_shift(state,other_origin);held=bool(planner.holding(state,body));axis=upright()
        metrics={'lift_mm':round(lift,3),'max_other_object_shift_mm':round(shift,3),'both_pads_confirmed':contact_confirmed,'held':held,'upright_axis_z':axis,'tilt_deg':round(tilt_deg(axis),3),'assisted_weld_active':bool(planner.retained(state,body))}
        metrics['protected_shift_mm']={model.body(i).name:round(float(np.linalg.norm(state.xpos[i]-p)*1000),3) for i,p in other_origin.items()}
        if live:report.update(metrics);persist()
        verify_lift(lift,shift,contact_confirmed,held,axis)
        return metrics

    def run_drop(planner,state,body,obstacle,start,path,live,trace):
        # Planning and execution use the identical loop, including extra settling.
        pose=start.copy();dt=float(model.opt.timestep);frame_steps=max(1,round(FRAME_INTERVAL/dt))
        name=model.body(body).name;box=destination_box;base_geom=model.geom(f'{box}_box_base').id
        obstacles=obstacle|planner.box_ids
        if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('No verified held bottle')
        released=False
        def upright():return float(state.xmat[body].reshape(3,3)[2,2])
        def shift_mm():return max_shift(state,other_initial)
        def contacts():
            return [(int(c.geom1),int(c.geom2)) for c in state.contact if c.efc_address>=0]
        def guard():
            if not np.isfinite(state.qpos).all() or not np.isfinite(state.qvel).all():raise ValueError('Invalid placement physics')
            if shift_mm()>5:raise ValueError('Protected object moved more than 5 mm')
            if not released:
                verify_upright(upright())
                if not planner.retained(state,body) or not planner.holding(state,body):raise ValueError('Grip lost during transfer')
            for g,h in contacts():
                u,v=int(model.geom_bodyid[g]),int(model.geom_bodyid[h])
                if (u in planner.arm_bodies and v in obstacles) or (v in planner.arm_bodies and u in obstacles):raise ValueError('Arm collided with obstacle')
                if (u==body and v in obstacle) or (v==body and u in obstacle):raise ValueError('Target collided with protected object')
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
        metrics={'destination_box':box,'inside_destination_box_xy':inside,'on_box_floor':on_floor,'box_base_contact':base_contact,'detached':detached,'clear_of_arm':not arm_contact,'max_other_object_shift_mm':round(shift_mm(),3),'settled_speed_m_s':speed,'settled_angular_rad_s':angular,'final_tilt_deg':round(tilt_deg(upright()),3),'body_xyz_mm':(state.xpos[body]*1000).round(3).tolist()}
        metrics['protected_shift_mm']={model.body(i).name:round(float(np.linalg.norm(state.xpos[i]-p)*1000),3) for i,p in other_initial.items()}
        if live:report['placement_metrics']=metrics;persist()
        verify_placement(inside,on_floor,base_contact,detached,not arm_contact,shift_mm(),speed,angular)
        return metrics

    planner=UprightPlanner(model,arm,safety);start=data.qpos[arm.addresses].copy()
    if any(data.eq_active[list(planner.constraints.values())]):raise ValueError('Unexpected existing grip')
    eq=model.eq_data.copy();serialize=lambda path:[dict(stage=s,joint_deg=np.rad2deg(q).round(3).tolist(),duration_s=float(t)) for s,q,t in path]
    try:
        print('[PLAN] Six-object bottle grasp search',flush=True)
        path,_,release=planner.plan(geometry,body_name,start,destination=destination_box)
        planner.searching=False;model.eq_data[:]=eq
        held=clone(data);metrics=run_path(planner,held,body,obstacle,start,path,False,[])
        if not planner.retained(held,body):planner.retain(held,body)
        pose=path[-1][1].copy();angles=[q[5] for s,q,_ in release if s=='Opening gripper']
        if not angles:raise ValueError('Missing opening angle')
        angle=angles[-1] if angles[-1]>pose[5] else 0.
        print('[DROP PLAN] Preflight on predicted held state',flush=True)
        drop=plan_box_drop(planner,held,body_name,destination_box,pose,angle,cup_wall=False)
        report.update(status='FULL_PATH_PREVIEW_READY',path=serialize(path),drop_path=serialize(drop),preview_lift=metrics,preview_placement=report['drop_trials'][-1].get('metrics'));persist();emit('[PREVIEW PASS]',dict(pick_stages=len(path),drop_stages=len(drop),execute=args.execute))
    finally:model.eq_data[:]=eq
    if not args.execute:return
    check_stop();report.update(status='PICK_IN_PROGRESS',simulation_motion_started=True);persist()
    metrics=run_path(planner,data,body,obstacle,start,path,True,report['live_stages']);report['lift_metrics']=metrics;emit('[LIFT RESULT]',metrics)
    if not planner.retained(data,body):planner.retain(data,body)
    report['transfer_assisted_weld_active']=bool(planner.retained(data,body));report['status']='PLACEMENT_IN_PROGRESS';persist()
    # Revalidate exact selected drop path against actual held state, then execute.
    eq_hold=model.eq_data.copy()
    try:
        predicted=clone(data);run_drop(planner,predicted,body,obstacle,pose,drop,False,[])
    finally:model.eq_data[:]=eq_hold
    metrics=run_drop(planner,data,body,obstacle,pose,drop,True,report['drop_stages']);report.update(status='SIM_PICK_PLACE_SUCCESS',placement_metrics=metrics);persist();emit('[PLACEMENT RESULT]',dict(status=report['status'],**metrics))
    cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.13,-.08 if destination_box=='red' else .08,.08];cam.distance=.66;cam.azimuth=180;cam.elevation=-30;viewer.renderer.update_scene(data,camera=cam);save('placement_overview.png',viewer.renderer.render().copy())
    deadline=time.monotonic()+2
    while time.monotonic()<deadline and viewer.is_running():viewer.draw('SIM PICK PLACE SUCCESS',drop[-1][1]);time.sleep(.05)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--cube-reference',type=Path,default=BASE/'remaining_quality_runs/20261126_124155_021912_normal_cube/closeup.png');p.add_argument('--ball-reference',type=Path,default=BASE/'ball_depth_runs/20261126_125534_594887/reference');p.add_argument('--execute',action='store_true');p.add_argument('--mode',choices=['rule','ollama'],default='ollama');p.add_argument('--command',default=DEFAULT_COMMAND);p.add_argument('--max-candidates',type=int,default=48);p.add_argument('--max-drop-candidates',type=int,default=48);args=p.parse_args()
    if not 1<=args.max_candidates<=100 or not 1<=args.max_drop_candidates<=100:p.error('Candidate budget must be 1..100')
    if args.self_test:quality_self_test();rim_self_test();command.self_test();execution_self_test();outer_search_self_test();return 0
    root=BASE.parents[1];sys.path.insert(0,str(root))
    import dofbot_sim as sim,scene_objects as scene,mujoco
    from vision import YoloSensor
    out=BASE/'l3_integrated_execution_v3_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    report=dict(scope='six-object simulator fixture; fresh quality and language; single observed bottle (three bottle types supported); simulator collision-state adapter; no hardware',status='BLOCKED',motion_authorized=False,hardware_motion_authorized=False)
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
            if result['status']=='MIXED_QUALITY_READY':
                rows=command.validate(report);decision=command.plan(args.command,rows,args.mode)
                report['command_result']=decision;emit('[COMMAND RESULT]',decision)
                if decision['status']!='SELECTED_FOR_PREVIEW':report['status']=decision['status'];return
                selected=single_target(decision)
                execute_bottle(model,data,arm,safety,viewer,commands,scene,paper,report,selected,views,out,save,emit,args)
            emit('[RESULT]',{k:v for k,v in report.items() if k not in ('objects','view_observations','view_yolo','candidate_trials','drop_trials','live_stages','drop_stages')})
        sim.run_simulation=run;sys.argv=[sys.argv[0]]
        try:sim.main()
        except (Exception,KeyboardInterrupt) as exc:report.update(status='BLOCKED',error=f'{type(exc).__name__}: {exc}');emit('[BLOCKED]',report['error'])
        finally:
            (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print('[SAVED]',out,flush=True)
    return 0 if report['status'] in ('SIM_PICK_PLACE_SUCCESS','FULL_PATH_PREVIEW_READY') else 1

