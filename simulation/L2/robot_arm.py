"""DoFBot kinematics, joint limits and simulated gripper clearance."""
import math
from itertools import product

import mujoco
import numpy as np
from scipy.optimize import least_squares

OPEN = np.deg2rad(25)
CLOSED = np.deg2rad(73)
# Midpoint between the finger pads, in the arm5 link frame.
PAD_CENTER = np.array([-0.003, 0.0005, 0.098])
FLOOR_Z = 0.0
CLEARANCE = 0.002
MAX_ANGLE_STEP = np.deg2rad(0.25)


class ArmKinematics:
    def __init__(self, model, root):
        self.model = model
        names = [f"arm{i}_Joint" for i in range(1, 6)] + ["Rlink1_Joint"]
        ids = [model.joint(name).id for name in names]
        self.lower, self.upper = model.jnt_range[ids].T.copy()
        self.addresses = model.jnt_qposadr[ids]
        self.dofs = model.jnt_dofadr[ids]
        self.followers = []
        self.follower_dofs = []
        for joint in root.findall("joint"):
            mimic = joint.find("mimic")
            if mimic is not None:
                follower = model.joint(joint.get("name"))
                source = names.index(mimic.get("joint"))
                multiplier = float(mimic.get("multiplier", "1"))
                offset = float(mimic.get("offset", "0"))
                self.followers.append((follower.qposadr[0], source, multiplier, offset))
                self.follower_dofs.append(follower.dofadr[0])
        self.probe = mujoco.MjData(model)
        self.wrist = self.probe.body("arm5_Link")

    def set_pose(self, data, angles, velocities=None):
        data.qpos[self.addresses] = angles
        for address, source, multiplier, offset in self.followers:
            data.qpos[address] = angles[source] * multiplier + offset
        if velocities is not None:
            data.qvel[self.dofs] = velocities
            for dof, (_, source, multiplier, _) in zip(self.follower_dofs, self.followers):
                data.qvel[dof] = velocities[source] * multiplier

    def fk(self, angles):
        self.set_pose(self.probe, angles)
        mujoco.mj_kinematics(self.model, self.probe)
        rotation = self.wrist.xmat.reshape(3, 3)
        return self.wrist.xpos + rotation @ PAD_CENTER, rotation

    def solve(self, target, seed, tilt=None):
        # Prioritize the pad center and keep the jaws aligned with the cube faces.
        forward = [0, 0, -1] if tilt is None else [np.sin(tilt), 0, -np.cos(tilt)]
        pitch_weight = 0.012 if tilt is None else 0.025
        min_alignment = 0.84 if tilt is None else np.cos(np.deg2rad(8))

        def residual(angles):
            center, rotation = self.fk(np.r_[angles, seed[5]])
            return np.r_[center - target, 0.035 * (rotation[:, 1] - [0, 1, 0]),
                         pitch_weight * (rotation[:, 2] - forward)]
        azimuth = np.arctan2(target[1], target[0])
        grasp_seed = [azimuth, 1.4, 0.3, 1.4, azimuth]
        limits = (self.lower[:5], self.upper[:5])
        solutions = []
        for initial in (seed[:5], grasp_seed):
            result = least_squares(residual, np.clip(initial, *limits), bounds=limits,
                                   max_nfev=100, diff_step=1e-5)
            angles = np.r_[result.x, seed[5]]
            center, rotation = self.fk(angles)
            if (np.linalg.norm(center - target) <= 0.002 and rotation[1, 1] > 0.96
                    and rotation[:, 2] @ forward > min_alignment):
                solutions.append((np.linalg.norm(result.fun), angles))
        if not solutions:
            raise ValueError("블록 위치에서 안전한 집게 자세를 계산할 수 없습니다.")
        return min(solutions, key=lambda solution: solution[0])[1]

    def grasp_path(self, xy, paper_top, start):
        # Re-solve IK at intermediate heights so the open jaws descend vertically.
        xy = np.asarray(xy)
        approach = self.solve(np.r_[xy, paper_top + 0.075], np.r_[start[:5], OPEN])
        path = [("Approaching cube", approach, 1.0)]
        pose = approach
        for height in (0.060, 0.045, 0.030, 0.016):
            pose = self.solve(np.r_[xy, paper_top + height], pose)
            path.append(("Lowering gripper", pose, 0.24))
        closed = np.r_[pose[:5], CLOSED]
        path.extend([("Closing gripper", closed, 0.65), ("Checking grip", closed, 0.25)])
        pose = closed
        for height in (0.030, 0.045, 0.060, 0.075):
            pose = self.solve(np.r_[xy, paper_top + height], pose)
            path.append(("Lifting cube", pose, 0.28))
        path.append(("Checking lift", pose, 0.45))
        return path

    def side_grasp_path(self, xy, paper_top, start, tilt_degrees):
        # Offset the pad midpoint toward the near edges of the two side faces.
        grip = np.r_[xy, paper_top] + [-0.005, 0, 0.020]
        pose = np.r_[start[:5], OPEN]
        path = []
        approach = ((0.048, 0.045, 35), (0.030, 0.027, 42),
                    (0.015, 0.013, tilt_degrees), (0, 0, tilt_degrees))
        for index, (back, up, tilt) in enumerate(approach):
            pose = self.solve(grip + [-back, 0, up], pose, np.deg2rad(tilt))
            path.append(("Approaching cube from side", pose, 1.0 if index == 0 else 0.32))
        pose = np.r_[pose[:5], CLOSED]
        path.extend([("Closing gripper", pose, 0.65), ("Checking grip", pose, 0.25)])
        # Lift while retracting toward the base to stay within reach.
        lift = ((0.003, 0.012, tilt_degrees), (0.012, 0.028, tilt_degrees),
                (0.025, 0.045, 44), (0.040, 0.059, 38))
        for back, up, tilt in lift:
            pose = self.solve(grip + [-back, 0, up], pose, np.deg2rad(tilt))
            path.append(("Lifting cube", pose, 0.35))
        path.append(("Checking lift", pose, 0.45))
        return path


class FloorSafety:
    def __init__(self, model, addresses, followers):
        self.model = model
        self.addresses = addresses
        self.followers = followers
        self.probe = mujoco.MjData(model)
        self.point_id = model.body("Gripping_point_Link").id
        self.finger_geoms = []
        for name in ("Llink2_Link", "Rlink2_Link"):
            body_id = model.body(name).id
            for geom_id in np.flatnonzero(model.geom_bodyid == body_id):
                mesh_id = model.geom_dataid[geom_id]
                geom_type = model.geom_type[geom_id]
                if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
                    vertices = np.array(list(product((-1, 1), repeat=3))) * model.geom_size[geom_id]
                    self.finger_geoms.append((int(geom_id), vertices))
                    continue
                if geom_type != mujoco.mjtGeom.mjGEOM_MESH:
                    raise ValueError("Expected a mesh for the gripper finger.")
                first = model.mesh_vertadr[mesh_id]
                count = model.mesh_vertnum[mesh_id]
                self.finger_geoms.append(
                    (int(geom_id), model.mesh_vert[first:first + count].copy())
                )
        if len(self.finger_geoms) < 2:
            raise ValueError("Both gripper finger meshes are required.")

    def minimum_height(self, angles):
        self.probe.qpos[self.addresses] = angles
        for address, source, multiplier, offset in self.followers:
            self.probe.qpos[address] = angles[source] * multiplier + offset
        mujoco.mj_forward(self.model, self.probe)
        height = self.probe.xpos[self.point_id, 2]
        for geom_id, vertices in self.finger_geoms:
            rotation = self.probe.geom_xmat[geom_id].reshape(3, 3)
            vertex_heights = vertices @ rotation[2, :] + self.probe.geom_xpos[geom_id, 2]
            height = min(height, float(vertex_heights.min()))
        return height

    def check_path(self, start, target):
        # Includes both endpoints and keeps every joint increment <= 0.25 degrees.
        steps = max(1, math.ceil(float(np.max(np.abs(target - start))) / MAX_ANGLE_STEP))
        for fraction in np.linspace(0.0, 1.0, steps + 1):
            height = self.minimum_height(start + fraction * (target - start))
            if height < FLOOR_Z + CLEARANCE:
                return (
                    f"[명령 거부] 경로 {fraction:.1%}에서 집게 최저점 "
                    f"{height * 1000:.1f} mm. "
                    f"기준면 위 {CLEARANCE * 1000:.1f} mm 이상이 필요합니다. "
                    "현재 자세를 유지합니다."
                )
        return None
