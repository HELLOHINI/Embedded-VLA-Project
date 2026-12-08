"""Model-based grasp planning for the movable MuJoCo scene objects."""
from collections import Counter
from itertools import chain, product
from typing import NamedTuple

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from camera_pose import fit_pose

from scene_objects import (BASE_HALF_THICKNESS, BOXES, HEIGHT, box_inner_half_size,
                           collision_points, grasp_targets, inside_box, object_kind)

PAD_NAMES = ("L_grip_pad", "R_grip_pad")
FRAME_INTERVAL = .020
GRIP_CHECKS = {
    "Checking grip": "Checking assisted grip",
    "Checking cup wall grip": "Checking assisted cup wall grip",
    "Checking upper cup wall grip": "Checking assisted upper cup wall grip",
    "Checking oblique upper cup wall grip": "Checking assisted oblique upper cup wall grip",
    "Checking cup base grip": "Checking assisted cup base grip",
}
UPRIGHT_LIFT_CHECK = "Checking upright lift"


class Grasp(NamedTuple):
    name: str
    evaluation_origin: np.ndarray
    lift_poses: list
    release: list
    stage: str


def motion_pose(start, target, duration, elapsed):
    if elapsed >= duration - 1e-9:
        return target, True
    return start + (elapsed / duration) * (target - start), False


def both_pads_touch(model, data, body):
    pads = {model.geom(name).id for name in PAD_NAMES}
    touching = set()
    for contact in data.contact:
        if contact.efc_address < 0:
            continue
        for pad, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
            if pad in pads and model.geom_bodyid[other] == body:
                touching.add(pad)
    return pads == touching


def _unit(vector):
    return vector / np.linalg.norm(vector)


def jaw_angles(width):
    # Jaw aperture is nonlinear and opening shifts the pad midpoint.
    openings = [0, 25, 35, 50, 60, 73, 80, 89.9]
    gaps = [62, 57, 52, 41, 33, 22, 15, 5]
    inside = width < 0
    width_mm = abs(width) * 1000
    open_gap = width_mm - 23 if inside else width_mm + 10
    closed_gap = width_mm if inside else width_mm - (6 if width_mm < 22 else 7)
    return np.deg2rad(np.interp([open_gap, closed_gap], gaps[::-1], openings[::-1]))


class ObjectPlanner:
    def __init__(self, model, arm, safety, *, cup_wall_only=False):
        self.model, self.arm, self.safety = model, arm, safety
        self.cup_wall_only = cup_wall_only
        self.pads = [model.geom(name).id for name in PAD_NAMES]
        self.trial = mujoco.MjData(model)
        self.route_probe = mujoco.MjData(model)
        self.templates = {}
        self.camera_observations = {}
        self.state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mujoco.mj_stateSize(model, self.state_spec))
        self.constraints = {int(model.eq_obj2id[index]): index for index in range(model.neq)
                            if model.eq_type[index] == mujoco.mjtEq.mjEQ_WELD}
        self.wrist = model.body("arm5_Link").id
        self.box_ids = {model.body(f"{box}_box").id for box in BOXES}
        self.arm_bodies = {model.body("base_link").id}
        for body in range(model.nbody):
            if model.body_parentid[body] in self.arm_bodies:
                self.arm_bodies.add(body)

    def retained(self, data, body):
        return bool(data.eq_active[self.constraints[body]])

    def holding(self, data, body):
        return self.retained(data, body) or both_pads_touch(self.model, data, body)

    def upright_grip_reference(self, data, body):
        center = data.geom_xpos[self.pads].mean(axis=0)
        rotation = data.xmat[body].reshape(3, 3)
        return rotation.T @ (center - data.xpos[body]), float(center[2])

    def check_upright_lift(self, data, body, grip_start):
        # Track the material point at jaw height, not the bottom of the bottle.
        anchor, initial_height = grip_start
        point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ anchor
        center = data.geom_xpos[self.pads].mean(axis=0)
        if (point[2] - initial_height < .007 or np.linalg.norm(point - center) > .006
                or not self.holding(data, body)):
            raise ValueError(f"{self.model.body(body).name}: 수직 상승 중 파지가 미끄러졌습니다.")

    def cup_pad_contacts(self, data, body):
        axis = data.xmat[body].reshape(3, 3)[:, 2]
        pad_faces = {pad: [] for pad in self.pads}
        for contact in data.contact:
            if contact.efc_address < 0:
                continue
            for pad, surface, sign in ((contact.geom1, contact.geom2, -1),
                                       (contact.geom2, contact.geom1, 1)):
                if pad not in pad_faces or self.model.geom_bodyid[surface] != body:
                    continue
                name = self.model.geom(surface).name
                if "_wall_" not in name and "_rim_" not in name:
                    continue
                offset = contact.pos - data.xpos[body]
                height = float(offset @ axis)
                radial = _unit(offset - axis * height)
                face = sign * contact.frame[:3] @ radial
                pad_faces[pad].append((radial, face, height))
        left, right = self.pads
        return pad_faces[left], pad_faces[right]

    def cup_wall_contact(self, data, body, upper=False, min_axial=.052):
        """Require the two pads to pinch one wall from opposite faces."""
        left, right = self.cup_pad_contacts(data, body)
        return any(a @ b > .80 and fa * fb < -.16
                   and (not upper or min(a[2], b[2]) > .60 and min(ha, hb) >= min_axial)
                   for (a, fa, ha), (b, fb, hb) in product(left, right))

    def cup_base_contact(self, data, body):
        left, right = self.cup_pad_contacts(data, body)
        return any(a @ b < -.65 and min(fa, fb) > .35 and max(ha, hb) < .029
                   for (a, fa, ha), (b, fb, hb) in product(left, right))

    def confirm_grip(self, data, body, stage):
        if "cup wall" in stage:
            min_axial = .045 if "oblique upper" in stage else .052
            if not self.cup_wall_contact(data, body, upper="upper" in stage, min_axial=min_axial):
                raise ValueError("종이컵 벽 안팎에 집게가 각각 닿지 않았습니다.")
        elif "cup base" in stage:
            if not self.cup_base_contact(data, body):
                raise ValueError("종이컵 밑면 가까운 몸통의 양옆을 잡지 못했습니다.")
        elif not both_pads_touch(self.model, data, body):
            raise ValueError(f"{self.model.body(body).name}에 집게 양쪽이 닿지 않았습니다.")
        if stage in GRIP_CHECKS.values():
            self.retain(data, body)

    def release(self, data, body):
        data.eq_active[self.constraints[body]] = False

    def retain(self, data, body):
        # Soft simulator-only retention after both pads physically touch.
        if not both_pads_touch(self.model, data, body):
            raise ValueError("집게 양쪽의 접촉이 확인되지 않았습니다.")
        self.bind_for_simulation(data, body)

    def bind_for_simulation(self, data, body):
        rotation = data.xmat[self.wrist].reshape(3, 3)
        special_anchor = object_kind(self.model.body(body).name) == "vita500"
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

    def pad_fk(self, joints):
        self.arm.set_pose(self.arm.probe, joints)
        mujoco.mj_kinematics(self.model, self.arm.probe)
        centers = self.arm.probe.geom_xpos[self.pads]
        return centers.mean(axis=0), self.arm.wrist.xmat.reshape(3, 3)

    def solve(self, xyz, lateral, tilt, angle, seed, transit=False, reach=False, orientation=None):
        forward = np.array([lateral[1], -lateral[0], 0]) * np.sin(tilt)
        forward[2] = -np.cos(tilt)
        limits = self.arm.lower[:5], self.arm.upper[:5]

        lateral_weight, forward_weight = (.017, .010) if transit else (.032, .021)
        position_limit, lateral_limit, forward_limit = (
            (.0035, .78, .70) if transit else (.0025, .93, .91))
        if reach and not transit:
            lateral_weight, forward_weight = .018, .009
            lateral_limit, forward_limit = .84, .74
        if orientation is not None:
            lateral, forward = orientation[:, 1], orientation[:, 2]
            lateral_limit = forward_limit = .94 if reach else .995

        def residual(q):
            center, rotation = self.pad_fk(np.r_[q, angle])
            return np.r_[center - xyz, lateral_weight * (rotation[:, 1] - lateral),
                         forward_weight * (rotation[:, 2] - forward)]

        azimuth = np.arctan2(xyz[1], xyz[0])
        roll = azimuth - np.arctan2(-lateral[0], lateral[1])
        if orientation is not None and abs(lateral[2]) > .5:
            roll = np.sign(lateral[2]) * np.pi / 2
        seeds = (seed[:5], [azimuth, .8, 1.3, 1.1-tilt, roll],
                 [azimuth, 1.45, .4, 1.25-tilt, roll])
        for initial in seeds:
            fit = least_squares(residual, np.clip(initial, *limits), bounds=limits,
                                max_nfev=65, diff_step=1e-5)
            pose = np.r_[fit.x, angle]
            center, rotation = self.pad_fk(pose)
            if (np.linalg.norm(center - xyz) <= position_limit and rotation[:, 1] @ lateral > lateral_limit
                    and rotation[:, 2] @ forward > forward_limit):
                return pose
        raise ValueError("IK")

    def path(self, xyz, lateral, tilt, width, start, variant, route=None, extended=False,
             cup_wall=False, reach_route=None, upright_cylinder=False, open_angle=None,
             side_entry=False):
        opened, closed = jaw_angles(width)
        if open_angle is not None:
            opened = open_angle
        radial = _unit(np.r_[xyz[:2], 0])
        toward = radial if variant else np.array([1, 0, 0])
        offsets = ((.039, .048), (.021, .030), (.007, .012)) if variant else (
            (.020, .050), (.009, .030), (0, .012))
        pose = start
        path = []
        approach = [(xyz - back * toward + [0, 0, up], tilt) for back, up in offsets]
        lift_waypoints = [(xyz - back * toward + [0, 0, up], tilt)
                          for back, up in ((.002, .010), (.008, .024), (.015, .040), (.021, .052))]
        if extended:
            # Solve the contact pose first so unreachable candidates fail before planning motion.
            contact = self.solve(xyz, lateral, tilt, opened, start)
            pose = contact
            approach = [(xyz - back * toward + [0, 0, up], angle)
                        for back, up, angle in ((.052, .050, tilt * .72),
                                                (.031, .035, tilt * .85),
                                                (.012, .018, tilt))]
            lift_waypoints = [(xyz - back * toward + [0, 0, up], angle)
                              for back, up, angle in ((.001, .010, tilt),
                                                      (.008, .025, tilt),
                                                      (.023, .041, tilt * .88),
                                                      (.041, .052, tilt * .75))]
        if route is not None:
            direction, rise = route
            approach = [(xyz + distance * direction + [0, 0, up], tilt * blend)
                        for distance, up, blend in ((.044, rise, .45), (.028, .040, .7),
                                                    (.010, .019, .9))]
            # Lift straight off the mat first; sweep sideways after gaining clearance.
            lift_waypoints = [(xyz + distance * direction + [0, 0, up], tilt * blend)
                              for distance, up, blend in ((0, .012, 1), (0, .026, .9),
                                                          (.012, .042, .7), (.026, .055, .55))]
        if cup_wall:
            # Straddle the rim from above before closing over the wall.
            approach = [(xyz - back * radial + [0, 0, up], tilt)
                        for back, up in ((.037, .049), (.017, .032), (0, .014))]
            lift_waypoints = [(xyz - back * radial + [0, 0, up], tilt)
                              for back, up in ((0, .010), (.004, .022), (.017, .037), (.030, .050))]
        if reach_route is not None:
            # Approach from within reach and gain height while retracting.
            # The final point still uses the strict position and angle check.
            direction = reach_route
            levels = ((.050, .040, .78), (.028, .023, .90), (.010, .009, 1.)) if not cup_wall else (
                (.040, .056, .74), (.020, .032, .88), (.005, .014, 1.))
            approach = [(xyz + distance * direction + [0, 0, up], tilt * blend)
                        for distance, up, blend in levels]
            lift_waypoints = [(xyz + distance * direction + [0, 0, up], tilt * blend)
                              for distance, up, blend in ((.006, .008, 1.), (.018, .020, .95),
                                                          (.033, .036, .85), (.048, .051, .75))]
        if side_entry:
            # Clear the neighboring objects high, then slide onto the cube's side.
            approach = [(xyz + back * reach_route + [0, 0, rise], tilt * blend)
                        for back, rise, blend in ((.052, .042, .65), (.033, .022, .82),
                                                  (.012, .003, 1.))]
            lift_waypoints = [(xyz + back * reach_route + [0, 0, rise], tilt * blend)
                              for back, rise, blend in ((.005, .009, 1.), (.019, .023, .94),
                                                        (.034, .039, .83), (.048, .054, .70))]
        for index, (target, angle) in enumerate([*approach, (xyz, tilt)]):
            if extended and index == len(approach):
                pose = contact
            else:
                pose = self.solve(target, lateral, angle, opened, pose,
                                  transit=(route is not None or extended or reach_route is not None)
                                  and index < 2, reach=reach_route is not None and not cup_wall)
            path.append(("Approaching object", pose, 1.16 if index == 0 else .28))
        open_pose = pose.copy()
        close_path = []
        for fraction in (.33, .66, 1.):
            angle = opened + fraction*(closed-opened)
            pose = self.solve(xyz, lateral, tilt, angle, pose,
                              reach=reach_route is not None and not cup_wall)
            close_path.append(("Closing gripper", pose, .24))
        path.extend(close_path)
        grip_check = "Checking cup wall grip" if cup_wall else "Checking grip"
        path.append((grip_check, pose, .26))
        lift_path = []
        if upright_cylinder:
            # Keep the achieved grasp orientation and jaw angle during lift-off.
            center, rotation = self.pad_fk(pose)
            rotation = rotation.copy()
            for rise, label in ((.006, "Lifting object"), (.013, UPRIGHT_LIFT_CHECK)):
                pose = self.solve(center + [0, 0, rise], lateral, tilt, closed, pose,
                                  orientation=rotation)
                lift_path.append((label, pose, .60))
            lift_waypoints = lift_waypoints[1:]
        for index, (target, angle) in enumerate(lift_waypoints):
            pose = self.solve(target, lateral, angle, closed, pose,
                              transit=(route is not None or extended or reach_route is not None)
                              and index >= (1 if upright_cylinder else 2),
                              reach=reach_route is not None and not cup_wall)
            lift_path.append(("Lifting object", pose, .50 if upright_cylinder else .34))
        path.extend(lift_path)
        path.append(("Checking lift", pose, .40))
        # Opening retraces the compensated, open-jaw approach before retreating.
        release = [("Opening gripper", position, .26) for _, position, _ in reversed(close_path[:-1])]
        release.append(("Opening gripper", open_pose, .26))
        release.extend(("Withdrawing open gripper", position, .28)
                       for _, position, _ in reversed(path[:3]))
        return path, lift_path, release

    def predict(self, data, body, start, path, destination=None, protected=()):
        self.rejection = ("파지·들어 올리기", "")
        self.blocked_approach = None
        mujoco.mj_getState(self.model, data, self.state, self.state_spec)
        mujoco.mj_setState(self.model, self.trial, self.state, self.state_spec)
        mujoco.mj_forward(self.model, self.trial)
        initial = self.trial.xpos[body].copy()
        obstacles = (self.constraints.keys() - {body}) | self.box_ids
        initial_contacts = set()
        for contact in self.trial.contact:
            first, second = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if body in (first, second):
                initial_contacts.add(second if first == body else first)
        dt = self.model.opt.timestep
        steps_per_frame = max(1, round(FRAME_INTERVAL / dt))
        releasing = False
        upright_cylinder = any(label == UPRIGHT_LIFT_CHECK for label, _, _ in path)
        grip_start = None
        upper_wall_path = any("upper cup wall grip" in label for label, _, _ in path)
        for leg, (label, target, seconds) in enumerate(path):
            if label == "Releasing into box":
                if not self.holding(self.trial, body):
                    return False
                self.release(self.trial, body)
                releasing = True
            count = round(seconds / dt)
            current = start
            for index in range(count):
                following, _ = motion_pose(start, target, seconds, (index + 1) * dt)
                velocity = (following - current) / dt
                self.arm.set_pose(self.trial, current, velocity)
                mujoco.mj_step(self.model, self.trial)
                current = following
                if (index + 1) % steps_per_frame == 0 or index + 1 == count:
                    self.arm.set_pose(self.trial, current, velocity)
                    mujoco.mj_forward(self.model, self.trial)
                    if (upper_wall_path and label in ("Approaching object", "Closing gripper")
                            and np.linalg.norm(self.trial.xpos[body, :2] - initial[:2]) > .016):
                        self.rejection = ("접근 중 종이컵 밀림", "")
                        return False
                    for contact in self.trial.contact:
                        if contact.efc_address < 0:
                            continue
                        first, second = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
                        obstacle = second if first in self.arm_bodies else first
                        arm_collision = ((first in self.arm_bodies or second in self.arm_bodies)
                                         and obstacle in obstacles)
                        carrying = label in ("Lifting object", "Lifting cube", "Checking lift",
                                             UPRIGHT_LIFT_CHECK)
                        carrying |= destination is not None and not releasing
                        if carrying and body in (first, second):
                            obstacle = second if first == body else first
                            carrying_collision = obstacle in obstacles and obstacle not in initial_contacts
                        else:
                            carrying_collision = False
                        if releasing and body in (first, second):
                            other = second if first == body else first
                            if other in self.constraints:
                                self.rejection = ("안착 중 다른 물체와 충돌", self.model.body(int(other)).name)
                                return False
                        if arm_collision or carrying_collision:
                            self.rejection = ("충돌 예측", self.model.body(int(obstacle)).name)
                            if arm_collision and label == "Approaching object":
                                self.blocked_approach = leg
                            return False
            if label in GRIP_CHECKS or label in GRIP_CHECKS.values():
                try:
                    self.confirm_grip(self.trial, body, label)
                    if upright_cylinder:
                        grip_start = self.upright_grip_reference(self.trial, body)
                except ValueError:
                    return False
            elif grip_start is not None and label in (UPRIGHT_LIFT_CHECK, "Checking lift"):
                try:
                    self.check_upright_lift(self.trial, body, grip_start)
                except ValueError:
                    self.rejection = ("수직 상승 중 미끄러짐", "")
                    return False
            start = target
        if destination is not None:
            return (inside_box(self.model, self.trial, self.model.body(body).name, destination, margin=.007)
                    and all(inside_box(self.model, self.trial, name, destination) for name in protected))
        return (self.holding(self.trial, body)
                and self.trial.xpos[body, 2] - initial[2] >= .030)

    def nearby_bounds(self, data, body, points):
        low, high = points.min(axis=0), points.max(axis=0)
        target_xy = (low[:2] + high[:2]) * .5
        bounds = []
        for other in self.constraints.keys() - {body}:
            if np.linalg.norm(data.xpos[other, :2] - target_xy) > .25:
                continue
            name = self.model.body(other).name
            vertices = collision_points(self.model, data, name)
            lower, upper = vertices.min(axis=0), vertices.max(axis=0)
            gap = np.maximum(np.maximum(low[:2] - upper[:2], lower[:2] - high[:2]), 0)
            if np.linalg.norm(gap) < .085:
                bounds.append((lower, upper))
        return bounds

    def approach_routes(self, xyz, width, bounds):
        radial = _unit(np.r_[xyz[:2], 0])
        perpendicular = np.cross([0, 0, 1], radial)
        directions = (np.zeros(3), -radial, perpendicular, -perpendicular, radial)
        margin = min(.035, abs(width) / 2 + .012)
        ranked = []
        for direction in directions:
            # Rank the available corridors. A full articulated simulation checks the final choice.
            samples = xyz + np.array([.010, .028, .044])[:, None] * direction
            rise = .072
            occupied = 0
            for low, high in bounds:
                inside = np.all((samples[:, :2] >= low[:2] - margin) &
                                (samples[:, :2] <= high[:2] + margin), axis=1)
                occupied += np.count_nonzero(inside & (samples[:, 2] + [.019, .040, .072] < high[2] + .010))
                if inside[-1]:
                    rise = max(rise, high[2] - xyz[2] + .022)
            ranked.append((occupied, rise, direction))
        options = sorted(ranked, key=lambda item: item[:2])
        high = [(direction, rise) for _, rise, direction in options]
        # At the edge of the workspace a tall entry may exceed arm reach.
        low = [(direction, min(rise, .056)) for _, rise, direction in options[:3]]
        return low + high

    def shifted_targets(self, targets, points):
        for xyz, axis, width, tilt in targets:
            if abs(axis[2]) > .35 or width <= 0:
                continue
            direction = _unit(np.r_[axis[:2], 0])
            if np.dot(direction, xyz) > 0:
                direction = -direction
            along = (points - xyz) @ direction
            if np.ptp(along) < max(.035, width * 1.1):
                continue
            for end in (direction, -direction):
                available = np.max((points - xyz) @ end)
                offset = min(.016, available - .008)
                if offset >= .006:
                    yield xyz + offset * end, axis, width, tilt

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
                bottle = name == "vita500"
                if bottle:
                    # A near-side aim point can recover a few millimetres of
                    # reach. The contact check still rejects tip-only grips.
                    xyz = max(targets, key=lambda target: target[0][2])[0]
                depth = np.max((xyz - points) @ radial)
                for offset, rise in product((.35 * depth, .55 * depth), (.004, .008, .012)):
                    target = xyz - offset * radial + [0, 0, rise]
                    span = width * .90 if bottle or "pingpong" in name else width
                    yield target, lateral, span

    def plan_rear_grip(self, data, name, body, start, original, failures, retry=False):
        center, axis, width, _ = original[0]
        radial = _unit(np.r_[center[:2], 0.])
        across_radial = np.cross([0., 0., 1.], radial)
        lying_battery = name == "battery" and abs(axis[2]) < .8
        upright_battery = name == "battery" and abs(axis[2]) > .8
        if lying_battery:
            lengthwise = _unit(np.r_[axis[:2], 0.])
            across = np.cross([0., 0., 1.], lengthwise)
            if across @ across_radial < 0:
                across, lengthwise = -across, -lengthwise
            end = -.015 if lengthwise @ radial > 0 else .015
            # The terminal/end region and the pad leading edges can remain
            # within reach when the center of a lying AA is too far away.
            stations = ((end, 0, .004), (end, -.003, .007), (.018 * np.sign(end), .001, .009),
                        (0, 0, .004), (0, 0, 0), (-end, 0, 0))
        elif name == "pingpong":
            across, lengthwise = across_radial, -radial
            stations = ((.016, .003, 0), (.019, .005, 0), (.023, .007, 0),
                        (.012, .004, 0), (.024, .002, 0), (.018, .011, 0))
        else:
            across = across_radial
            lengthwise = -radial
            stations = ((0, 0, 0), (.005, .003, 0), (.008, -.002, 0), (0, -.003, 0))
        tilts = (55, 69, 43, 77, 30, -52) if lying_battery else (47, 61, 75, 31, 85, 22)
        offsets = (0, -15, 15, -31, 31, -46, 46)
        simulations = 0
        for (shift, rise, retract), tilt_deg, yaw in product(stations, tilts, offsets):
            xyz = center + shift * lengthwise - retract * radial + [0., 0., rise]
            tilt = np.deg2rad(tilt_deg)
            angle = np.deg2rad(yaw)
            lateral = (np.cos(angle) * across
                       + np.sin(angle) * np.cross([0., 0., 1.], across))
            span = width / np.cos(angle) if lying_battery else width
            if name == "pingpong":
                # Near-side chords let the fingertips meet a round object
                # without requiring the wrist to reach its geometric center.
                perpendicular = np.cos(angle) * min(shift, .017)
                span = 2 * np.sqrt(max(.000035, (width / 2) ** 2 - perpendicular**2 - rise**2))
            # Reject unreachable final poses before solving full trajectories.
            try:
                grip = self.solve(xyz, lateral, tilt, jaw_angles(span)[0], start, reach=True)
            except ValueError:
                failures["뒷줄 역기구학"] += 1
                continue
            sideways = np.sign(lateral @ across_radial) * across_radial
            for direction in (-radial, _unit(-radial + .65 * sideways),
                              _unit(-radial - .65 * sideways)):
                try:
                    path, lift, release = self.path(xyz, lateral, tilt, span, grip,
                                                    variant=True, reach_route=direction,
                                                    upright_cylinder=upright_battery)
                except ValueError:
                    failures["뒷줄 접근·후퇴 역기구학"] += 1
                    continue
                trial = self.try_path(data, body, start, path, failures,
                                      lying_battery or (upright_battery and retry))
                if trial:
                    return trial, lift, self.withdrawal_path(trial, path, release)
                simulations += 1
                if simulations >= 12:
                    return None
        return None

    def plan_rear_cube(self, data, body, start, points, bounds, failures, side_entry=False):
        # Use the fitted cube's faces to estimate the jaw aperture even when
        # the fingers meet the near half of the cube instead of its center.
        center = (points.min(axis=0) + points.max(axis=0)) * .5
        axes = data.xmat[body].reshape(3, 3)[:2, :2]
        half = np.max(np.abs((points[:, :2] - center[:2]) @ axes), axis=0)
        inward = -_unit(np.r_[center[:2], 0.])
        across = np.cross(inward, [0., 0., 1.])
        face_angles = [np.arctan2(axis[1], axis[0]) for axis in axes.T]
        radial_angle = np.arctan2(across[1], across[0])
        face_angles = [radial_angle + (angle - radial_angle + np.pi / 2) % np.pi - np.pi / 2
                       for angle in face_angles]
        face_angles.sort(key=lambda angle: abs(angle - radial_angle))
        yaw_options = (face_angles[0], radial_angle,
                       (face_angles[0] + radial_angle) * .5,
                       radial_angle - np.deg2rad(22), radial_angle + np.deg2rad(22),
                       face_angles[1])
        # The depth fit can be off by a few millimeters or a fraction of
        # the cube yaw search step. Prefer a grip that tolerates that error.
        variants = []
        for yaw_error, offset in ((-7.5, -.002), (7.5, .002)):
            probe = mujoco.MjData(self.model)
            probe.qpos[:] = data.qpos
            joint = probe.joint(f"{self.model.body(body).name}_free")
            joint.qpos[:3] += offset * inward
            rotation = Rotation.from_quat(np.roll(joint.qpos[3:], -1))
            rotated = Rotation.from_euler("z", yaw_error, degrees=True) * rotation
            joint.qpos[3:] = np.roll(rotated.as_quat(), 1)
            mujoco.mj_forward(self.model, probe)
            variants.append(probe)
        simulations = 0
        nominal_grip = None
        stations = ((.012, .006), (.017, .007), (.020, .007), (.009, .004),
                    (.024, .005), (.016, .011), (.022, .011), (.006, .003))
        if side_entry:
            stations = ((.017, .004), (.012, .007), (.022, .009), (.008, .004))
        pitches = (65, 76, 84, 89, 56) if side_entry else (38, 52, 29, 63, 72, 18)
        for shift, rise in stations:
            # The pad has length along the finger: its center can stay closer
            # to the robot while its front edge reaches the wood.
            section = ((max(0., shift - .008) * inward[:2]) @ axes)
            for yaw, pitch in product(yaw_options, pitches):
                lateral = np.array([np.cos(yaw), np.sin(yaw), 0.])
                direction = lateral[:2] @ axes
                low, high = -np.inf, np.inf
                for coordinate, slope, extent in zip(section, direction, half):
                    if abs(slope) > 1e-6:
                        entry, leave = sorted(((-extent - coordinate) / slope,
                                               (extent - coordinate) / slope))
                        low, high = max(low, entry), min(high, leave)
                    elif abs(coordinate) > extent:
                        high = -np.inf
                if not .015 <= high - low <= .047:
                    continue
                xyz = center + shift * inward + (low + high) / 2 * lateral + [0., 0., rise]
                tilt = np.deg2rad(pitch)
                span = high - low
                try:
                    grip = self.solve(xyz, lateral, tilt, jaw_angles(span)[0], start, reach=True)
                except ValueError:
                    failures["뒷줄 큐브 역기구학"] += 1
                    continue
                routes = self.approach_routes(xyz, span, bounds)
                for route in (inward, routes[0][0], routes[1][0]):
                    try:
                        path, lift, release = self.path(xyz, lateral, tilt, span, grip,
                                                        variant=True, reach_route=route,
                                                        side_entry=side_entry)
                    except ValueError:
                        failures["뒷줄 큐브 접근·후퇴 역기구학"] += 1
                        continue
                    if trial := self.try_path(data, body, start, path, failures):
                        grip = trial, lift, self.withdrawal_path(trial, path, release)
                        if all(self.predict(probe, body, start, trial) for probe in variants):
                            return grip
                        if nominal_grip is None:
                            nominal_grip = grip
                    simulations += 1
                    if simulations >= 24:
                        return nominal_grip
        return nominal_grip

    def clear_transit(self, data, start, goal):
        """Connect the current pose to the first approach pose in joint space."""
        probe = self.route_probe
        probe.qpos[:] = data.qpos
        movable = set(self.constraints) | self.box_ids

        def clear_segment(first, second):
            distance = np.max(np.abs(second - first))
            samples = max(1, int(np.ceil(distance / np.deg2rad(3))))
            for fraction in np.linspace(0, 1, samples + 1)[1:]:
                pose = first + fraction * (second - first)
                if self.safety.minimum_height(pose) < .002:
                    return False
                self.arm.set_pose(probe, pose)
                mujoco.mj_fwdPosition(self.model, probe)
                for contact in probe.contact:
                    if contact.dist >= 0:
                        continue
                    a, b = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
                    if ((a in self.arm_bodies and b in movable) or
                            (b in self.arm_bodies and a in movable)):
                        return False
            return True

        if not clear_segment(goal, goal):
            return None
        # Try upright waypoints at the current/goal base angle before sampling.
        for yaw in (start[0], goal[0], (start[0] + goal[0]) / 2):
            upright = np.array([yaw, 0, 0, 0, 0, goal[5]])
            if clear_segment(start, upright) and clear_segment(upright, goal):
                return [upright]
        rng = np.random.default_rng(0)
        tree = [start]
        parents = [-1]
        for trial in range(100):
            sample = goal if trial % 4 == 0 else rng.uniform(self.arm.lower, self.arm.upper)
            sample = sample.copy()
            sample[5] = goal[5]
            parent = int(np.argmin(np.linalg.norm(np.asarray(tree) - sample, axis=1)))
            delta = sample - tree[parent]
            scale = min(1., np.deg2rad(18) / max(np.max(np.abs(delta)), 1e-9))
            waypoint = tree[parent] + scale * delta
            if not clear_segment(tree[parent], waypoint):
                continue
            tree.append(waypoint)
            parents.append(parent)
            if not clear_segment(waypoint, goal):
                continue
            path = [waypoint]
            while parent > 0:
                path.append(tree[parent])
                parent = parents[parent]
            return path[::-1]
        return None

    def cup_wall_poses(self, rims, origin, axis, far):
        # Straddle one wall near the rim with one pad inside and one outside.
        # Test radially aligned and slightly oblique jaws on different segments.
        for rim in rims[:8:2]:
            outward = _unit(rim - origin - axis * ((rim - origin) @ axis))
            tangent = np.cross(axis, outward)
            radial = _unit(np.r_[rim[:2], 0.])
            for tilt, skew, depth in product((0, 18, -18, 32) if not far else (32, 44, 18, -18),
                                             (0, -28, 28, -52, 52), (.002, .006)):
                angle = np.deg2rad(skew)
                lateral = np.cos(angle) * outward + np.sin(angle) * tangent
                lateral[2] = 0
                if lateral[1] < 0:
                    lateral = -lateral
                yield rim - depth * axis, _unit(lateral), tilt, -radial

        tilts = (22, 40, 0, 50, -22) if far else (0, 22, 40, -22, 50)
        for rim in rims[:12:2]:
            offset = rim - origin
            outward = _unit(offset - axis * (offset @ axis))
            tangent = np.cross(axis, outward)
            for tilt, depth, skew in product(tilts, (.001, .004), (-45, 45, -65, 65)):
                angle = np.deg2rad(skew)
                lateral = np.cos(angle) * outward + np.sin(angle) * tangent
                lateral[2] = 0
                if lateral[1] < 0:
                    lateral = -lateral
                yield rim - depth * axis, _unit(lateral), tilt, None

    def upper_cup_wall_paths(self, origin, axis, start):
        up = np.array([0., 0., 1.])
        along = _unit(np.r_[-axis[:2], 0.])
        upper = _unit(up - (up @ axis) * axis)
        opened, closed = jaw_angles(.005)
        mouth = origin + .074 * axis
        radial = _unit(np.r_[mouth[:2], 0.])
        frontal = product((38, 42, 32, 48), (.012, .019, .006),
                          (0, 35, -35, 55, -55), (0, -.003, .003), (False,))
        oblique = product((36, 29, 44), (.010, .017), (0, 32, -32, 52, -52),
                          (0, -.003), (True,))
        candidates = chain(oblique, frontal) if radial @ along < .94 else frontal
        for pitch, depth, twist, shift, angled in candidates:
            tilt = np.deg2rad(pitch)
            angle = np.deg2rad(twist)
            heading = _unit(.65 * radial + .35 * along) if angled else along
            forward = np.sin(tilt) * heading - np.cos(tilt) * up
            normal = _unit(upper - (upper @ forward) * forward)
            lateral = np.cos(angle) * normal + np.sin(angle) * np.cross(forward, normal)
            orientation = np.column_stack((np.cross(lateral, forward), lateral, forward))
            xyz = origin + (.074 - depth) * axis + (.035 - .16 * depth + shift) * upper

            def solve(target, jaw, seed):
                return self.solve(target, lateral, tilt, jaw, seed, reach=True, orientation=orientation)

            # Align in front of the opening, then slide one open jaw into it.
            try:
                contact = solve(xyz, opened, start)
                entry_height = .003 if angled else .010
                entry = solve(xyz - .017 * along + entry_height * up, opened, contact)
                ready = self.solve(xyz - .029 * along + .035 * up, lateral, tilt, opened, entry,
                                   transit=True, orientation=orientation)
                path = [("Approaching object", ready, 1.16), ("Approaching object", entry, .36),
                        ("Approaching object", contact, .42)]
                close = solve(xyz, closed, contact)
                path.extend([("Closing gripper", close, .50), ("Checking upper cup wall grip", close, .26)])
                lift = []
                pose = close
                for back, rise in ((.004, .012), (.013, .033), (.029, .052)):
                    pose = solve(xyz - back * along + rise * up, closed, pose)
                    lift.append(("Lifting object", pose, .45))
            except ValueError:
                continue
            release = [("Opening gripper", contact, .40), ("Withdrawing open gripper", entry, .36),
                       ("Withdrawing open gripper", ready, .36)]
            yield [*path, *lift, ("Checking lift", pose, .40)], lift, release

    def upright_cup_wall_paths(self, rims, origin, axis, start, far, failures):
        for xyz, lateral, tilt, route in self.cup_wall_poses(rims, origin, axis, far):
            try:
                yield self.path(xyz, lateral, np.deg2rad(tilt), .005, start,
                                variant=True, cup_wall=True, reach_route=route)
            except ValueError:
                failures["컵 벽면 역기구학"] += 1

    def oblique_cup_wall_paths(self, origin, axis, start, failures):
        up = np.array([0., 0., 1.])
        upper = _unit(up - (up @ axis) * axis)
        across = np.cross(axis, upper)
        for arc, depth, skew, tilt in product((0, -27, 27, -42, 42), (.006, .014, .021),
                                              (45, -45, 70, -70), (8, 22, 35, -18)):
            angle = np.deg2rad(arc)
            radial = np.cos(angle) * upper + np.sin(angle) * across
            target = origin + (.074 - depth) * axis + (.036 - .16 * depth) * radial
            angle = np.deg2rad(skew)
            lateral = np.cos(angle) * radial + np.sin(angle) * np.cross(axis, radial)
            lateral[2] = 0.
            if lateral[1] < 0:
                lateral = -lateral
            try:
                path, lift, release = self.path(target, _unit(lateral), np.deg2rad(tilt), .005,
                                                start, variant=True, cup_wall=True)
            except ValueError:
                failures["컵 위쪽 벽 역기구학"] += 1
                continue
            path = [(label.replace("Checking cup wall", "Checking oblique upper cup wall"), pose,
                     .12 if label == "Checking cup wall grip" else seconds)
                    for label, pose, seconds in path]
            yield path, lift, release

    def plan_cup_wall(self, data, body, start, failures, destination, upper=False):
        origin = data.xpos[body]
        axis = data.xmat[body].reshape(3, 3)[:, 2]
        name = self.model.body(body).name
        if upper:
            front = self.upper_cup_wall_paths(origin, axis, start)
            oblique = self.oblique_cup_wall_paths(origin, axis, start, failures)
            mouth = (origin + .074 * axis)[:2]
            direct = _unit(mouth) @ _unit(-axis[:2]) >= .94
            paths = chain(oblique, front) if direct and np.linalg.norm(mouth) < .205 else chain(front, oblique)
        else:
            first = self.model.body_geomadr[body]
            stop = first + self.model.body_geomnum[body]
            rims = [data.geom_xpos[i] for i in range(first, stop)
                    if self.model.geom(i).name.startswith(f"{name}_rim_")]
            rims.sort(key=lambda point: np.linalg.norm(point[:2]))
            far = np.linalg.norm(origin[:2]) >= .26
            paths = self.upright_cup_wall_paths(rims, origin, axis, start, far, failures)
        placement_failures = 0
        for path, lift, release in paths:
            trial = self.try_path(data, body, start, path, failures)
            if not trial:
                continue
            if destination is not None:
                # Keep the simulated lift result separate: box prediction reuses self.trial.
                picked = mujoco.MjData(self.model)
                mujoco.mj_getState(self.model, self.trial, self.state, self.state_spec)
                mujoco.mj_setState(self.model, picked, self.state, self.state_spec)
                mujoco.mj_forward(self.model, picked)
                try:
                    if not self.retained(picked, body):
                        self.retain(picked, body)
                    opening = [pose[5] for stage, pose, _ in release if stage == "Opening gripper"][-1]
                    plan_box_drop(self, picked, name, destination, trial[-1][1], opening, cup_wall=True)
                except ValueError:
                    failures["박스에 내려놓기"] += 1
                    placement_failures += 1
                    if placement_failures == 3:
                        return None
                    continue
            return trial, lift, self.withdrawal_path(trial, path, release)
        return None

    def plan_cup_base(self, data, body, start, failures, retry=False):
        axis = data.xmat[body].reshape(3, 3)[:, 2]
        across = _unit(np.cross([0., 0., 1.], axis))
        stations = (.023, .018, .012) if retry else (.018, .023, .012)
        for length, tilt, rise, yaw in product(stations, (25, 38, 12),
                                                (.013, .019, .008), (0, -10, 10)):
            target = data.xpos[body] + length * axis + [0., 0., rise]
            angle = np.deg2rad(yaw)
            lateral = np.cos(angle) * across + np.sin(angle) * np.cross([0, 0, 1], across)
            try:
                path, lift, release = self.path(target, lateral, np.deg2rad(tilt), .050 + .29 * length,
                                                start, variant=True, route=(np.zeros(3), .054),
                                                open_angle=0.)
            except ValueError:
                failures["컵 밑면 몸통 역기구학"] += 1
                continue
            path = [("Checking cup base grip", pose, .06) if label == "Checking grip" else (label, pose, seconds)
                    for label, pose, seconds in path]
            if trial := self.try_path(data, body, start, path, failures):
                return trial, lift, self.withdrawal_path(trial, path, release)
        return None

    def try_path(self, data, body, start, path, failures, assisted_first=False):
        previous = start
        for _, target, _ in path:
            if self.safety.check_path(previous, target):
                failures["바닥 여유"] += 1
                return None
            previous = target
        assisted = [(GRIP_CHECKS.get(label, label), q, t) for label, q, t in path]
        for trial in ((assisted, path) if assisted_first else (path, assisted)):
            if self.predict(data, body, start, trial):
                return trial
            reason, obstacle = self.rejection
            failures[f"{reason}({obstacle})" if obstacle else reason] += 1
            if reason == "충돌 예측":
                if self.blocked_approach is not None and self.transit_attempts:
                    self.transit_attempts -= 1
                    index = self.blocked_approach
                    first = path[index - 1][1] if index else start
                    goal = path[index][1]
                    waypoints = self.clear_transit(data, first, goal)
                    if waypoints:
                        prefix = [("Avoiding obstacle", q, .56) for q in waypoints]
                        if all(not self.safety.check_path(a, b) for a, b in
                               zip([first, *waypoints], [*waypoints, goal])):
                            candidate = trial[:index] + prefix + trial[index:]
                            if self.predict(data, body, start, candidate):
                                return candidate
                break
        return None

    def camera_scene(self, arm_pose, observations, required=None):
        """Construct a planning state from calibrated fixtures, joint angles and RGB-D."""
        paper = self.model.geom("paper")
        top = paper.pos[2] + paper.size[2]
        geometry = mujoco.MjData(self.model)
        self.arm.set_pose(geometry, arm_pose)
        fitted = set()
        for index, body in enumerate(self.constraints):
            name = self.model.body(body).name
            joint = geometry.joint(f"{name}_free")
            joint.qpos[:] = (3 + index * .25, 0, .2, 1, 0, 0, 0)
            matches = observations.get(name, ())
            if len(matches) != 1:
                continue
            if name not in self.templates:
                mujoco.mj_fwdPosition(self.model, geometry)
                self.templates[name] = (collision_points(self.model, geometry, name, surface_step=.004)
                                        - joint.qpos[:3])
            try:
                position, rotation, error = fit_pose(name, matches[0], self.templates[name], top)
            except ValueError:
                if name == required:
                    raise
                continue
            joint.qpos[:] = np.r_[position, rotation]
            fitted.add(name)
            if name == required:
                print(f"[자세 추정] {name}: 중심원점 {np.round(position * 1000, 1)} mm, "
                      f"회전 wxyz {np.round(rotation, 3)}, 표면 오차 {error * 1000:.1f} mm", flush=True)
        if required is not None and required not in fitted:
            raise ValueError(f"{required}: 카메라로 확인한 자세가 없습니다.")
        mujoco.mj_fwdPosition(self.model, geometry)
        return geometry

    def plan(self, geometry, name, start, destination=None, retry=False):
        body = self.model.body(name).id
        self.transit_attempts = 8
        failures = Counter()
        data = geometry
        points = collision_points(self.model, geometry, name)
        bounds = self.nearby_bounds(data, body, points)
        original = grasp_targets(self.model, geometry, name)
        kind = object_kind(name)
        upright_cylinder = kind in ("battery", "vita500") and abs(original[0][1][2]) > .8
        assisted_first = (kind == "battery" and not upright_cylinder) or (upright_cylinder and retry)
        shifted = list(self.shifted_targets(original, points))
        far = np.linalg.norm(geometry.xpos[body, :2]) >= .26
        if kind == "paper_cup":
            axis = original[0][1]
            if axis[2] >= .8:
                if wall_grip := self.plan_cup_wall(data, body, start, failures, destination):
                    return wall_grip
            elif abs(axis[2]) < .5:
                radial = _unit(np.r_[geometry.xpos[body, :2], 0.])
                facing = axis @ radial
                if facing >= .55 and not self.cup_wall_only:
                    if grip := self.plan_cup_base(data, body, start, failures, retry=retry):
                        return grip
                    raise ValueError("종이컵 밑면 가까운 몸통을 안정적으로 잡을 경로가 없습니다.")
                if facing <= -.55:
                    if grip := self.plan_cup_wall(data, body, start, failures, destination, upper=True):
                        return grip
                    raise ValueError("종이컵 입구 쪽 위벽을 안팎에서 집을 경로가 없습니다.")
            if self.cup_wall_only:
                details = ", ".join(f"{reason} {count}개" for reason, count in failures.most_common(4))
                raise ValueError(f"{name}: 컵 한쪽 벽을 안팎에서 집는 경로가 없습니다. {details}")
        if far:
            targets = shifted + original
            if kind == "wood_cube":
                if rear_grip := self.plan_rear_cube(data, body, start, points, bounds, failures):
                    return rear_grip
                if side_grip := self.plan_rear_cube(data, body, start, points, bounds, failures,
                                                   side_entry=True):
                    return side_grip
            for target, across, width in self.extended_grasps(kind, targets, points):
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
            if kind in ("pingpong", "battery"):
                if rear_grip := self.plan_rear_grip(data, kind, body, start, original, failures, retry):
                    return rear_grip
        else:
            targets = original + shifted
        # Try ordinary paths before detours. Revisit multiple grasp points on the detour pass.
        for use_detours in (False, True):
            if use_detours and kind == "wood_cube" and not far:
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
                        xyz, axis, width, side_tilt, kind, use_detours, bounds):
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

    def withdrawal_path(self, trial, path, release):
        if len(trial) == len(path):
            return release
        approach = [q for label, q, _ in trial if label in ("Approaching object", "Avoiding obstacle")]
        return [step for step in release if step[0] == "Opening gripper"] + [
            ("Withdrawing open gripper", q, .56) for q in reversed(approach[:-1])]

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
            if use_detours or "pingpong" in name or name == "vita500" or name == "battery":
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


def _box_floor(data, box):
    return data.body(f"{box}_box").xpos[2] + 2 * BASE_HALF_THICKNESS


def _on_box_floor(model, data, name, box, margin=0.):
    return (inside_box(model, data, name, box, margin=margin)
            and collision_points(model, data, name)[:, 2].min() <= _box_floor(data, box) + .007)


def _tray_occupants(planner, data, body, box):
    model = planner.model
    center = data.body(f"{box}_box").xpos[:2]
    half_size = box_inner_half_size(model, box)
    occupants = []
    for other in planner.constraints.keys() - {body}:
        name = model.body(other).name
        points = collision_points(model, data, name)
        low, high = points.min(axis=0), points.max(axis=0)
        if (low[2] <= _box_floor(data, box) + HEIGHT
                and np.all(high[:2] >= center - half_size)
                and np.all(low[:2] <= center + half_size)):
            occupants.append((name, low, high))
    return occupants


def _clear_floor_patch(low, high, occupants, gap):
    # Reserve the silhouette of each object, including the opening of a cup.
    return all(np.any((high[:2] + gap <= lower[:2]) | (upper[:2] + gap <= low[:2]))
               for _, lower, upper in occupants)


def plan_box_drop(planner, data, name, box, start, release_angle, cup_wall=False):
    occupants = _tray_occupants(planner, data, planner.model.body(name).id, box)
    stage_first = cup_wall or (object_kind(name) == "paper_cup" and release_angle == 0.)
    for staged in (stage_first, not stage_first):
        path = _find_drop_path(planner, data, name, box, start, release_angle, cup_wall, staged,
                               occupants)
        if path is not None:
            return path
    raise ValueError(f"{BOXES[box][0]}에 안전하게 내려놓을 경로를 찾지 못했습니다.")


def _find_drop_path(planner, data, name, box, start, release_angle, cup_wall, staged, occupants):
    model = planner.model
    body = model.body(name).id
    wrist = data.body("arm5_Link")
    wrist_rotation = wrist.xmat.reshape(3, 3)
    current_pad, current_rotation = planner.pad_fk(start)
    points = collision_points(model, data, name)
    relative = (points - current_pad) @ wrist_rotation
    center = data.body(f"{box}_box").xpos.copy()
    interior = box_inner_half_size(model, box)
    center_release = object_kind(name) == "paper_cup"
    tilts = (0, 22, -15, 40) if center_release else (22, 0, 40, -15)
    lower_cup = object_kind(name) == "paper_cup" and not cup_wall
    if lower_cup:
        heights = (-.038, -.027, -.012, 0., .026)
    elif center_release:
        heights = (-.020, -.012, 0., .026)
    else:
        heights = (0., -.012, .026)
    current_lateral = np.r_[current_rotation[:2, 1], 0.]
    norm = np.linalg.norm(current_lateral)
    transfer_prefixes = [] if staged else [()]
    if norm > .1:
        current_lateral /= norm
        current_forward = current_rotation[:, 2]
        pitch = np.arctan2(current_forward @ np.array(
            [current_lateral[1], -current_lateral[0], 0]), -current_forward[2])
        lifts = ((1., .040), (.84, .060), (.72, .085)) if staged else ((.79, .055),)
        if occupants:
            lifts = ((.66, .110), (.72, .090), (.80, .075))
        for retract, rise in lifts:
            here = np.r_[current_pad[:2] * retract, current_pad[2] + rise]
            try:
                raised = planner.solve(here, current_lateral, pitch, start[5], start, transit=True)
                transfer_prefixes.append((("Lifting before transfer", raised, .60),))
            except ValueError:
                continue
    if not transfer_prefixes:
        return None
    positions = ((0, 0), (-.014, 0), (.014, 0), (0, -20), (0, 20), (-.014, 40), (.014, -40))
    if staged:
        near_y = -np.copysign(.022, center[1])
        positions = ((near_y, 0), (0, 0), (near_y, -25), (near_y, 25),
                     (0, -40), (0, 40), (near_y, -58), (near_y, 58))
        tilts = (0, 22, -22, 40, -40, 55)
    positions = [(None, y, yaw) for y, yaw in positions]
    occupant_top = 0.
    protected = tuple(item for item, _, _ in occupants if inside_box(model, data, item, box))
    # A tapered cup and a bottle can fit side by side even when their widest
    # points overlap in the top view. Keep checking their full 3D path.
    footprint_obstacles = [bounds for bounds in occupants
                           if not (center_release and object_kind(bounds[0]) == "vita500")]
    if occupants:
        occupied = np.array([data.body(item).xpos[:2] for item, _, _ in occupants])
        occupant_top = max(high[2] for _, _, high in occupants)
        x, y = np.maximum(interior - .041, .022)
        slots = list(product((-x, x, 0.), (-y, y), (0, -24, 24)))
        slots.sort(key=lambda slot: -np.linalg.norm(
            occupied - (center[:2] + slot[:2]), axis=1).min())
        x, y = interior - .016
        edge_slots = list(product((-x, -x / 2, 0., x / 2, x),
                                  (-y, -y / 2, 0., y / 2, y), (0, -24, 24)))
        edge_slots.sort(key=lambda slot: -np.linalg.norm(
            occupied - (center[:2] + slot[:2]), axis=1).min())
        positions = slots + edge_slots + positions
    for preferred_x, y_offset, yaw_offset in positions:
        y = center[1] + y_offset
        azimuth = np.arctan2(y, center[0]) + np.deg2rad(yaw_offset)
        radial = np.array([np.cos(azimuth), np.sin(azimuth), 0.])
        lateral = np.array([-radial[1], radial[0], 0.])
        for tilt_degrees in tilts:
            tilt = np.deg2rad(tilt_degrees)
            forward = radial * np.sin(tilt) + [0, 0, -np.cos(tilt)]
            goal_rotation = np.column_stack((np.cross(lateral, forward), lateral, forward))
            projected = relative @ goal_rotation.T
            low, high = projected.min(axis=0), projected.max(axis=0)
            half_span = (high[:2] - low[:2]) / 2
            clearance = interior - .004 - half_span
            if np.any(clearance < 0):
                continue
            # Give cups clearance on all sides; smaller objects can use the reachable front half.
            x_offset = .024 if staged else (0. if center_release else .014)
            if preferred_x is not None:
                x_offset = preferred_x
            xy = center[:2] + np.clip([x_offset, y_offset], -clearance, clearance)
            if not _clear_floor_patch(xy - half_span, xy + half_span, footprint_obstacles, .004):
                continue
            target = np.r_[xy - (low + high)[:2] * .5,
                           max(.105, center[2] + HEIGHT + .023 - projected[:, 2].min())]
            if staged:
                # Begin close to the tray floor and relax the release height if the
                # fingers or object cannot clear the rim during descent.
                gaps = (.013, .027, .046) if center_release else (.007, .013, .027, .046)
                heights = tuple(max(.063, _box_floor(data, box) + gap - low[2]) - target[2]
                                for gap in gaps)
            elif occupants and not center_release:
                low_heights = tuple(max(.063, _box_floor(data, box) + gap - low[2]) - target[2]
                                    for gap in (.008, .018))
                heights = (*low_heights, -.012, 0., .026)
            for height_adjust in heights:
                xyz = target + [0, 0, height_adjust]
                try:
                    close = planner.solve(xyz, lateral, tilt, start[5], start, transit=True)
                except ValueError:
                    continue
                overhead = [close]
                if staged or height_adjust < -.020 or occupants:
                    overhead = []
                    elevations = (max(target[2], xyz[2] + .035),
                                  max(target[2] + .026, xyz[2] + .050)) if staged else (target[2],)
                    if occupants:
                        clearance_height = occupant_top + .024 - low[2]
                        elevations = (max(elevations[0], clearance_height),
                                      max(elevations[-1], clearance_height + .025), *elevations)
                    for elevation in dict.fromkeys(elevations):
                        try:
                            overhead.append(planner.solve(np.r_[xyz[:2], elevation], lateral, tilt,
                                                          start[5], close, transit=True))
                        except ValueError:
                            continue
                # Open with the wrist held still, then let the object settle.
                opening = close.copy()
                opening[5] = release_angle
                for over in overhead:
                    descent = "Lowering into " if staged else "Over "
                    for prefix in transfer_prefixes:
                        path = [*prefix,
                                ("Moving to " + BOXES[box][0], over, 1.20),
                                (descent + BOXES[box][0], close, .52 if staged else .44),
                                ("Releasing into box", opening, .38),
                                ("Settling in box", opening, .78)]
                        poses = [start, *(pose for _, pose, _ in path)]
                        if any(planner.safety.check_path(a, b) for a, b in zip(poses, poses[1:])):
                            continue
                        if not planner.predict(data, body, start, path, destination=box, protected=protected):
                            continue
                        if not _on_box_floor(model, planner.trial, name, box, margin=.012 if staged else .007):
                            continue
                        settled = collision_points(model, planner.trial, name)
                        if _clear_floor_patch(settled.min(axis=0), settled.max(axis=0),
                                              footprint_obstacles, 0.):
                            return path
    return None


def _check_path(safety, start, path):
    for _, target, _ in path:
        if error := safety.check_path(start, target):
            raise ValueError(error)
        start = target


def pick_object_sequence(data, planner, start, name, locate, destination=None):
    body = data.body(name)
    origin = body.xpos.copy()
    for attempt in range(2):
        geometry = yield from locate(name)
        start = data.qpos[planner.arm.addresses].copy()
        path, lift_path, release = planner.plan(geometry, name, start, destination, retry=bool(attempt))
        upright_cylinder = any(stage == UPRIGHT_LIFT_CHECK for stage, _, _ in path)
        directional_cup = any("cup base grip" in stage or "upper cup wall grip" in stage
                              for stage, _, _ in path)
        upper_cup = any("upper cup wall grip" in stage for stage, _, _ in path)
        cup_origin = body.xpos[:2].copy() if upper_cup else None
        try:
            grip_start = None
            for stage, target, duration in path:
                if upper_cup and stage in ("Approaching object", "Closing gripper"):
                    initial = data.qpos[planner.arm.addresses].copy()
                    elapsed = 0.
                    while elapsed < duration - 1e-9:
                        chunk = min(4 * FRAME_INTERVAL, duration - elapsed)
                        elapsed += chunk
                        yield stage, initial + (elapsed / duration) * (target - initial), chunk
                        if np.linalg.norm(body.xpos[:2] - cup_origin) > .016:
                            raise ValueError("접근 중 종이컵이 밀려 파지를 다시 시도합니다.")
                else:
                    yield stage, target, duration
                if stage in GRIP_CHECKS or stage in GRIP_CHECKS.values():
                    planner.confirm_grip(data, body.id, stage)
                    if upright_cylinder:
                        grip_start = planner.upright_grip_reference(data, body.id)
                elif grip_start is not None and stage in (UPRIGHT_LIFT_CHECK, "Checking lift"):
                    planner.check_upright_lift(data, body.id, grip_start)
            height = float(body.xpos[2] - origin[2])
            if height < .026 or not planner.holding(data, body.id):
                raise ValueError(f"{name}의 파지를 유지하지 못했습니다.")
        except ValueError:
            planner.release(data, body.id)
            if upright_cylinder or directional_cup:
                current = data.qpos[planner.arm.addresses].copy()
                pose = current.copy()
                pose[5] = next(target[5] for stage, target, _ in path if stage == "Approaching object")
                if not planner.safety.check_path(current, pose):
                    yield "Opening gripper after failed grasp", pose, .35
                    if directional_cup and not attempt:
                        retreat = next(target for label, target, _ in release
                                       if label == "Withdrawing open gripper")
                        waypoints = planner.clear_transit(data, pose, retreat)
                        if waypoints is not None:
                            for waypoint in [*waypoints, retreat]:
                                yield "Withdrawing after failed cup grasp", waypoint, .45
            if attempt:
                raise
            print(f"[재시도] {name}의 현재 위치를 다시 확인합니다.", flush=True)
        else:
            print(f"[성공] {name}을(를) {1000 * height:.1f} mm 들어 올렸습니다.", flush=True)
            grip_stage, close_pose = next((stage, target) for stage, target, _ in path
                                          if stage in GRIP_CHECKS or stage in GRIP_CHECKS.values())
            planner.camera_observations.pop(name, None)
            return Grasp(name, origin, [close_pose, *(target for _, target, _ in lift_path)],
                         release, grip_stage)
    raise ValueError(f"{name}의 파지를 완료하지 못했습니다.")


def place_sequence(model, data, safety, planner, start, grasp):
    name, origin, lift_poses, release = (grasp.name, grasp.evaluation_origin,
                                        grasp.lift_poses, grasp.release)
    body = model.body(name).id
    path = [("Returning above pickup point", lift_poses[-1], 0.8)]
    path.extend(("Lowering object", target, 0.35) for target in reversed(lift_poses[:-1]))
    path.extend(release)
    _check_path(safety, start, path)
    if not planner.holding(data, body):
        raise ValueError(f"집게가 {name}을(를) 잡고 있지 않습니다.")
    for stage, target, duration in path:
        if stage == "Opening gripper" and planner.retained(data, body):
            planner.release(data, body)
        yield stage, target, duration
    delta = data.body(name).xpos - origin
    horizontal_error = np.linalg.norm(delta[:2])
    if object_kind(name) == "wood_cube" and (horizontal_error > .005 or abs(delta[2]) > .003):
        raise ValueError("나무큐브가 집기 전 위치에서 벗어났습니다.")
    print(f"[내려놓기] {name}, 집기 전 위치와 수평 차이 {horizontal_error * 1000:.1f} mm",
          flush=True)


def sort_sequence(data, planner, start, name, box, locate, grasp=None, *, report=None):
    if grasp is None:
        yield "Planning sort", start, FRAME_INTERVAL
        try:
            grasp = yield from pick_object_sequence(data, planner, start, name, locate, destination=box)
        except ValueError:
            if report is not None:
                report("pick", False)
            raise
    if report is not None:
        report("pick", True)
    name = grasp[0]
    model = planner.model
    body = model.body(name).id
    start = data.qpos[planner.arm.addresses].copy()
    yield "Planning placement", start, FRAME_INTERVAL
    try:
        if not planner.retained(data, body):
            planner.retain(data, body)
        # A grip inside a cup releases by retracting the fingers inward.
        approach_angle = [q[5] for stage, q, _ in grasp.release if stage == "Opening gripper"][-1]
        cup_wall = "cup wall" in grasp.stage
        release_angle = approach_angle if cup_wall or approach_angle > start[5] else 0.0
        # LOOK can recognize the objects on the mat but cannot see into the
        # trays. Use live MuJoCo state to predict the placement in either tray.
        path = plan_box_drop(planner, data, name, box, start, release_angle, cup_wall=cup_wall)
    except ValueError as error:
        # A different destination or put down can still be chosen while holding it.
        print(f"[분류 중단] {error}", flush=True)
        if report is not None:
            report("sort", False)
        return grasp
    for stage, pose, duration in path:
        if stage == "Releasing into box":
            planner.release(data, body)
        yield stage, pose, duration
    settled = _on_box_floor(model, data, name, box)
    if report is not None:
        report("sort", bool(settled))
    if not settled:
        raise ValueError(f"{name}이(가) {BOXES[box][0]} 바닥에 안착하지 않았습니다.")
    print(f"[분류 완료] {name} -> {BOXES[box][0]}", flush=True)
    return None
