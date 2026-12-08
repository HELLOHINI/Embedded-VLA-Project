"""Workbench, objects and sorting trays. Lengths are metres, masses kilograms."""
from itertools import combinations
from math import cos, pi, sin
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull, QhullError

PAPER_GAP = .040
PAPER_HALF_SIZE = (.105, .1485, .0005)
BOXES = {
    "red": ("Right box (red)", -0.215, (0.87, 0.23, 0.25)),
    "blue": ("Left box (blue)", 0.215, (0.18, 0.46, 0.92)),
}
BOX_X = .030
OUTER_HALF_SIZE = .075
WALL_HALF_THICKNESS = .002
WALL_CENTER = OUTER_HALF_SIZE - WALL_HALF_THICKNESS
INNER_HALF_SIZE = WALL_CENTER - WALL_HALF_THICKNESS
BASE_HALF_THICKNESS = .002
HEIGHT = .040

CUBE_CENTER_X = 0.180
CUBE_HALF_SIZE = 0.015

# Preserve a clear approach lane to the original wood cube.
OBJECT_POSITIONS = {
    "wood_cube": (CUBE_CENTER_X, 0),
    "paper_cup": (0.294, -0.101),
    "pingpong": (0.177, -0.106),
    "vita500": (0.315, 0),
    "eraser": (0.227, 0.103),
    "battery": (0.208, 0.056),
}
DEFECT_TYPES = {
    "defect_wood_cube": "wood_cube",
    "defect_paper_cup": "paper_cup",
    "defect_pingpong": "pingpong",
    "defect_vita500_cap": "vita500",
    "defect_vita500_label": "vita500",
}


def object_kind(name):
    return DEFECT_TYPES.get(name, name)


OBJECT_CHOICES = ("all", *OBJECT_POSITIONS)

L2_DESTINATIONS = {
    "wood_cube": "red",
    "paper_cup": "blue",
    "pingpong": "red",
    "vita500": "blue",
    "eraser": "red",
    "battery": "red",
}

WHITE = "0.95 0.94 0.88 1"
WOOD = "0.56 0.36 0.19 1"
ORANGE = "1 0.39 0.065 1"
GLASS = "0.23 0.097 0.035 1"
BOTTLE_CAP = "0.95 0.36 0.09 1"
LABEL = "0.98 0.49 0.09 1"


def _values(values):
    return " ".join(f"{value:.9g}" for value in values)


def _geom(body, name, kind, color, *, pos=(0, 0, 0), mass=0,
          size=(), friction="0.60 0.006 0.0003", **attrs):
    if size:
        attrs["size"] = _values(size)
    if mass:
        # Round bodies need rolling resistance in addition to sliding friction.
        if name == "battery" or name.startswith(("battery_", "vita500", "defect_vita500_")):
            sliding, spinning, _ = friction.split()
            friction = f"{sliding} {spinning} 0.005"
            attrs["condim"] = "6"
        attrs.update(contype="4", conaffinity="7", friction=friction,
                     condim=attrs.pop("condim", "4"), solref="0.008 1")
    else:
        attrs.update(contype="0", conaffinity="0")
    ET.SubElement(body, "geom", name=name, type=kind, rgba=color,
                  pos=_values(pos), mass=str(mass), **attrs)


def _mesh(assets, name, vertices, faces, uv=()):
    mesh = ET.SubElement(assets, "mesh", name=name,
                  vertex=_values(value for point in vertices for value in point),
                  face=" ".join(str(index) for face in faces for index in face))
    if uv:
        mesh.set("texcoord", _values(value for point in uv for value in point))


def _ring(radius, height, segments):
    return [(radius * cos(2 * pi * i / segments), radius * sin(2 * pi * i / segments), height)
            for i in range(segments)]


def _shell(assets, body, name, lower, upper, thickness, color, mass, *, paper=False):
    """Use convex wall sections so the opening remains hollow in collisions."""
    segments = len(lower)
    faces = ((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
             (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
             (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7))

    def inner(point):
        x, y, z = point
        radius = (x * x + y * y) ** 0.5
        ratio = (radius - thickness) / radius
        return x * ratio, y * ratio, z

    for index in range(segments):
        next_index = (index + 1) % segments
        low, low_next = lower[index], lower[next_index]
        high, high_next = upper[index], upper[next_index]
        vertices = (low, low_next, inner(low_next), inner(low),
                    high, high_next, inner(high_next), inner(high))
        part = f"{name}_{index}"
        _mesh(assets, part, vertices, faces)
        _geom(body, part, "mesh", color, mesh=part, mass=mass / segments,
              friction="0.73 0.01 0.004" if paper else "0.60 0.006 0.0003",
              condim="6" if paper else "4")


def _cup_skin(assets, body, name, rings, print_height):
    segments = len(rings[0])
    stride = segments + 1
    vertices, uv, faces = [], [], []
    for inside in (False, True):
        start = len(vertices)
        for row, ring in enumerate(rings):
            for i in range(stride):
                x, y, z = ring[i % segments]
                if inside:
                    factor = 1 - .001 / (x * x + y * y) ** .5
                    x, y = x * factor, y * factor
                vertices.append((x, y, z))
                uv.append((i / segments, .015 if inside else .97 - z / print_height * .94))
                if row < len(rings) - 1 and i < segments:
                    a = start + row * stride + i
                    triangles = ((a, a + 1, a + stride),
                                 (a + 1, a + stride + 1, a + stride))
                    faces.extend(face[::-1] if inside else face for face in triangles)
    _mesh(assets, name, vertices, faces, uv)
    _geom(body, name, "mesh", "1 1 1 1", mesh=name, material="paper_cup_leaves")


def _cup(assets, body, name):
    segments = 24
    lower = _ring(0.0245, 0.001, segments)
    rings = [lower, _ring(0.0304, 0.039, segments), _ring(0.03625, 0.074, segments)]
    _geom(body, name, "cylinder", WHITE, pos=(0, 0, 0.0008),
          size=(0.0245, 0.0008))
    # A flat box inside the circular base gives stable multi-point contact on the thin mat.
    _geom(body, f"{name}_base", "box", "0 0 0 0", pos=(0, 0, 0.0008),
          size=(0.0172, 0.0172, 0.0008), mass=0.001)
    wall_mass = .004 / (len(rings) - 1)
    for i, (bottom, top) in enumerate(zip(rings, rings[1:])):
        _shell(assets, body, f"{name}_wall_{i}", bottom, top, .001, "0 0 0 0",
               wall_mass, paper=True)
    _cup_skin(assets, body, f"{name}_print", rings, .074)
    upper = rings[-1]
    rim = [(x, y, z - 0.0021) for x, y, z in upper]
    _shell(assets, body, f"{name}_rim", rim, upper, 0.0016, "0.99 0.98 0.96 1", 0.0005, paper=True)


def _closed_profile(assets, name, profile, segments=24):
    vertices = [point for radius, height in profile for point in _ring(radius, height, segments)]
    faces = []
    for row in range(len(profile) - 1):
        for index in range(segments):
            a = row * segments + index
            b = row * segments + (index + 1) % segments
            faces.extend(((a, b, a + segments), (b, b + segments, a + segments)))
    top = (len(profile) - 1) * segments
    for i in range(1, segments - 1):
        faces.extend(((0, i + 1, i), (top, top + i, top + i + 1)))
    _mesh(assets, name, vertices, faces)


def _wrap(assets, body, name, material, radius, low, high, **attrs):
    """A printed sleeve with a duplicated UV seam and no physical contacts."""
    segments = 48
    vertices, uv, faces = [], [], []
    for i in range(segments + 1):
        angle = 2 * pi * i / segments
        x, y = radius * cos(angle), radius * sin(angle)
        vertices.extend(((x, y, low), (x, y, high)))
        uv.extend(((i / segments, .999), (i / segments, .001)))
        if i < segments:
            j = 2 * i
            faces.extend(((j, j + 2, j + 1), (j + 2, j + 3, j + 1)))
    _mesh(assets, name, vertices, faces, uv)
    _geom(body, name, "mesh", "1 1 1 1", mesh=name, material=material, **attrs)


def _cap_print(assets, body, name):
    segments = 36
    radius = .01245
    vertices = _ring(radius, .12004, segments)
    uv = [(.5 + x / (2 * radius), .5 - y / (2 * radius)) for x, y, _ in vertices]
    faces = [(0, i, i + 1) for i in range(1, segments - 1)]
    # Close the mesh with a shallow underside so MuJoCo can compile its hull.
    vertices.append((0, 0, .1197))
    uv.append((.5, .5))
    faces.extend((i, segments, (i + 1) % segments) for i in range(segments))
    _mesh(assets, name, vertices, faces, uv)
    _geom(body, name, "mesh", "1 1 1 1", mesh=name, material="vita500_cap")


def _box_print(assets, body, name, half_size, materials):
    hx, hy, hz = half_size
    corners = ((-hx, -hz), (hx, -hz), (hx, hz), (-hx, hz))
    faces = ((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
             (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
             (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7))
    for index, material in materials:
        x, z = corners[index]
        nx, nz = corners[(index + 1) % 4]
        vertices = ((x, -hy, z), (nx, -hy, nz), (nx, hy, nz), (x, hy, z),
                    (x * .98, -hy, z * .98), (nx * .98, -hy, nz * .98),
                    (nx * .98, hy, nz * .98), (x * .98, hy, z * .98))
        uv = ((0, 1), (0, 0), (1, 0), (1, 1)) * 2
        part = f"{name}_{index}"
        _mesh(assets, part, vertices, faces, uv)
        _geom(body, part, "mesh", "1 1 1 1", mesh=part, material=material)


def _bottle(assets, body, name):
    mesh = f"{name}_glass"
    _closed_profile(assets, mesh, ((0.0185, 0), (0.0203, 0.002), (0.021, 0.005),
                                   (0.021, 0.079), (0.0208, 0.085), (0.019, 0.092),
                                   (0.0155, 0.099), (0.0115, 0.105)))
    _geom(body, name, "mesh", GLASS, mass=0.0725, mesh=mesh,
          material="amber_glass", friction="0.46 0.004 0.0002")
    _shell(assets, body, f"{name}_neck", _ring(0.0115, 0.105, 16),
           _ring(0.0115, 0.115, 16), 0.002, GLASS, 0.005)
    _geom(body, f"{name}_label", "cylinder", LABEL, pos=(0, 0, 0.047),
          size=(0.02115, 0.025), mass=0.0005)
    _wrap(assets, body, f"{name}_label_print", "vita500_label", .02123, .022, .072)
    _geom(body, f"{name}_cap", "cylinder", BOTTLE_CAP, pos=(0, 0, 0.115),
          size=(0.0125, 0.005), mass=0.002)

    _cap_print(assets, body, f"{name}_cap_print")
    for index, (x, y, z) in enumerate(_ring(.01242, .115, 36)):
        _geom(body, f"{name}_cap_rib_{index}", "box", "0.99 0.44 0.12 1",
              pos=(x, y, z), size=(.00013, .00024, .0032),
              axisangle=f"0 0 1 {2 * pi * index / 36}")


def add_scene_objects(assets, world, paper_top, selection):
    texture_dir = Path(__file__).resolve().with_name("textures")
    textures = {"aa_wrap": .42, "eraser_sleeve": .03, "eraser_side": .03,
                "vita500_label": .12, "vita500_cap": .19, "paper_cup_leaves": .02}
    for name, specular in textures.items():
        ET.SubElement(assets, "texture", name=name, type="2d",
                      file=(texture_dir / f"{name}.png").as_posix())
        ET.SubElement(assets, "material", name=name, texture=name, specular=str(specular))
    ET.SubElement(assets, "material", name="amber_glass", specular=".45", shininess=".55")
    names = OBJECT_POSITIONS if selection == "all" else (selection,)
    for name in names:
        x, y = OBJECT_POSITIONS[name] if selection == "all" else (
            (CUBE_CENTER_X, 0) if name == "wood_cube" else (0.215, 0))
        height = 0.0
        if name == "wood_cube":
            height = CUBE_HALF_SIZE
        elif name == "pingpong":
            height = 0.020
        elif name == "eraser":
            height = 0.0055
        elif name == "battery":
            height = 0.00725
        attributes = {}
        if selection != "all" and name in ("battery", "eraser"):
            attributes["quat"] = "0.707106781 0 0 0.707106781"
        body = ET.SubElement(world, "body", name=name, pos=_values((x, y, paper_top + height)),
                             **attributes)
        ET.SubElement(body, "freejoint", name=f"{name}_free")

        if name == "wood_cube":
            ET.SubElement(body, "geom", name=name, type="box", size="0.015 0.015 0.015",
                          density="600", rgba=WOOD, friction="0.65 0.005 0.0001",
                          contype="4", conaffinity="3", solref="0.008 1")
        elif name == "paper_cup":
            _cup(assets, body, name)
        elif name == "pingpong":
            _geom(body, name, "sphere", ORANGE, size=(0.020,), mass=0.0027,
                  friction="0.38 0.003 0.00012")
        elif name == "vita500":
            _bottle(assets, body, name)
        elif name == "eraser":
            _geom(body, name, "box", "0.92 0.91 0.87 1", size=(0.0085, 0.028, 0.0055),
                  mass=0.015, friction="0.95 0.008 0.0004")
            _box_print(assets, body, "eraser_print", (.00854, .028, .00554),
                       ((0, "eraser_sleeve"), (1, "eraser_side"),
                        (2, "eraser_sleeve"), (3, "eraser_side")))
        elif name == "battery":
            sideways = "1 0 0 1.57079632679"
            _geom(body, name, "cylinder", "0.43 0.46 0.48 1", pos=(0, 0.0005, 0),
                  size=(0.00725, 0.02475), mass=0.0225, axisangle=sideways)
            _geom(body, "battery_positive", "cylinder", "0.77 0.79 0.81 1",
                  pos=(0, -0.02475, 0), size=(0.00275, 0.0005), mass=0.0005, axisangle=sideways)
            _wrap(assets, body, "battery_print", "aa_wrap", .00730,
                  -.02525, .02425, axisangle=sideways)
            _geom(body, "battery_terminal_ring", "cylinder", "0.17 0.18 0.18 1",
                  pos=(0, -.02424, 0), size=(.00724, .0001), axisangle=sideways)
            _geom(body, "battery_negative_contact", "cylinder", "0.70 0.72 0.70 1",
                  pos=(0, .02525, 0), size=(.00555, .00005), axisangle=sideways)


# Long axis in the model's local coordinates. Other objects stay upright.
LONG_AXES = {
    "paper_cup": 2, "vita500": 2, "battery": 1, "eraser": 1,
}


def resting_tilts(name):
    """Physically supported orientations before a free yaw about the table normal."""
    rotations = {
        "paper_cup": (("x", 81),),
        "vita500": (("x", 90),),
        "battery": (("x", -90),),
        "eraser": (("y", 90), ("x", 90)),
    }
    return (Rotation.identity(), *(Rotation.from_euler(axis, angle, degrees=True)
                                   for axis, angle in rotations.get(object_kind(name), ())))


def collision_points(model, data, name, *, surface_step=None):
    """Return world-space samples of the object's collision surfaces."""
    body = model.body(name).id
    points = []
    for geom in range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body]):
        if not model.geom_contype[geom]:
            continue
        kind, size = model.geom_type[geom], model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[first:first + count]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            local = _ring(size[0], -size[1], 24) + _ring(size[0], size[1], 24)
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            local = [(0, 0, -size[0]), (0, 0, size[0])]
            for lat in range(1, 12):
                angle = pi * lat / 12
                local += _ring(size[0] * sin(angle), -size[0] * cos(angle), 24)
        else:
            local = [[x, y, z] for x in (-size[0], size[0]) for y in (-size[1], size[1])
                     for z in (-size[2], size[2])]
        local = np.asarray(local)
        if surface_step is not None:
            samples = [local]
            try:
                triangles = ConvexHull(local).simplices
            except QhullError:
                triangles = ()
            for triangle in triangles:
                a, b, c = local[triangle]
                edge = max(np.linalg.norm(a - b), np.linalg.norm(a - c), np.linalg.norm(b - c))
                steps = min(24, max(1, int(np.ceil(edge / surface_step))))
                samples.append([a + (i * (b - a) + j * (c - a)) / steps
                                for i in range(steps + 1) for j in range(steps + 1 - i)])
            local = np.unique(np.round(np.concatenate(samples), 5), axis=0)
        points.append(local @ data.geom_xmat[geom].reshape(3, 3).T
                      + data.geom_xpos[geom])
    return np.concatenate(points)


def randomize_objects(model, data, rng, count, *, candidates=None, upright_only=False,
                      require_mixed=False):
    """Place objects in shuffled slots, or scatter a random subset."""
    names = list(OBJECT_POSITIONS if candidates is None else candidates)
    selected = names if count == len(names) else rng.choice(names, size=count, replace=False).tolist()
    if require_mixed and not 0 < sum(name in DEFECT_TYPES for name in selected) < count:
        mixed_sets = [
            group for group in combinations(names, count)
            if 0 < sum(name in DEFECT_TYPES for name in group) < count
        ]
        if not mixed_sets:
            raise ValueError("정상·불량을 함께 포함하는 배치를 구성할 수 없습니다.")
        selected = mixed_sets[rng.integers(len(mixed_sets))]
    paper = model.geom("paper")
    top = paper.pos[2] + paper.size[2]
    paper_min = paper.pos[:2] - paper.size[:2]
    paper_max = paper.pos[:2] + paper.size[:2]
    for index, name in enumerate(names):
        joint = data.joint(f"{name}_free")
        joint.qpos[:3] = (3 + index * 0.25, 0, 0.2)
        joint.qvel[:] = 0
    # Reject layouts that roll out of the field while settling. The live simulation
    # keeps its own state and clock, and receives only the accepted object poses.
    trial = mujoco.MjData(model)
    joints = [model.joint(f"{name}_free") for name in selected]
    robot_qpos = model.joint(f"{names[0]}_free").qposadr[0]
    robot_dof = model.joint(f"{names[0]}_free").dofadr[0]
    arm_pose = data.qpos[:robot_qpos].copy()
    upright_angles = {"battery": -90, "eraser": 90}
    upright_rotations = {
        name: Rotation.from_euler("x", upright_angles.get(name, 0), degrees=True)
        for name in selected
    } if upright_only else {}
    upright_axes = {name: rotation.inv().apply([0, 0, 1])
                    for name, rotation in upright_rotations.items()}

    def settle(positions):
        mujoco.mj_resetData(model, trial)
        trial.qpos[:] = data.qpos
        for name, joint in zip(selected, joints):
            trial.joint(joint.id).qpos[:3] = positions[name]
        for _ in range(round(.70 / model.opt.timestep)):
            trial.qpos[:robot_qpos] = arm_pose
            trial.qvel[:robot_dof] = 0
            mujoco.mj_step(model, trial)
        mujoco.mj_forward(model, trial)
        for name, joint in zip(selected, joints):
            points = collision_points(model, trial, name)
            if upright_only:
                world_up = trial.body(name).xmat.reshape(3, 3)[2]
                if world_up @ upright_axes[name] < cos(5 * pi / 180):
                    return False
            if (np.any(points[:, :2] < paper_min + .002)
                    or np.any(points[:, :2] > paper_max - .002)
                    or points[:, 2].min() > top + .003
                    or np.linalg.norm(trial.joint(joint.id).qvel[:3]) > .015):
                return False
        for joint in joints:
            data.joint(joint.id).qpos[:] = trial.joint(joint.id).qpos
        return True

    def place_in_slots():
        columns = (.186, .264) if candidates is not None else (.198, .283)
        row_offset = .091 if candidates is not None else .093
        slots = [(x, y) for x in columns for y in (-row_offset, 0, row_offset)]
        for attempt in range(96 if candidates is not None else 64):
            compact = attempt >= 40
            positions, occupied = {}, []
            for name, xy in zip(selected, rng.permutation(slots)):
                joint = data.joint(f"{name}_free")
                if upright_only:
                    rest = upright_rotations[name]
                else:
                    alternatives = resting_tilts(name)
                    rest = alternatives[0 if compact else rng.integers(len(alternatives))]
                    if candidates is not None and name == "defect_pingpong":
                        rest = Rotation.random(random_state=rng)
                yaw = rng.uniform(-180, 180)
                rotation = Rotation.from_euler("z", yaw, degrees=True) * rest
                joint.qpos[3:] = np.roll(rotation.as_quat(), 1)
                mujoco.mj_kinematics(model, data)
                points = collision_points(model, data, name) - joint.qpos[:3]
                low, high = points.min(axis=0), points.max(axis=0)
                jitter = (.014, .018) if upright_only and not compact else (.003, .005)
                center = xy + rng.uniform(-np.asarray(jitter), jitter)
                offset = center - (low[:2] + high[:2]) / 2
                lower, upper = offset + low[:2], offset + high[:2]
                if np.any(lower < paper_min + .004) or np.any(upper > paper_max - .004):
                    break
                if any(np.all(upper + .003 > previous_low) and np.all(previous_high + .003 > lower)
                       for previous_low, previous_high in occupied):
                    break
                occupied.append((lower, upper))
                positions[name] = (*offset, top - low[2] + .0004)
            if len(positions) == len(selected) and settle(positions):
                return
        if candidates is not None:
            raise ValueError(f"안정된 물체 {count}개 배치를 찾지 못했습니다. Reset으로 다시 시도하세요.")
        # Fall back to the original scene if no shuffled poses settle safely.
        print("[배치] 안정된 랜덤 자세를 찾지 못해 기본 배치를 사용합니다.", flush=True)
        for name in selected:
            joint = model.joint(f"{name}_free")
            address = joint.qposadr[0]
            data.joint(joint.id).qpos[:] = model.qpos0[address:address + 7]

    if candidates is not None or count == len(names):
        place_in_slots()
        mujoco.mj_forward(model, data)
        return tuple(selected)

    layout = {}
    for name in selected:
        axis = LONG_AXES.get(name)
        rotation = Rotation.identity()
        if axis is not None:
            upright = bool(rng.integers(2))
            # Cups and bottles are modelled along Z. AA and eraser are along Y.
            if upright != (axis == 2):
                # Stand the AA on its flat negative end.
                rotation = Rotation.from_euler("x", -90 if name == "battery" else 90, degrees=True)
            # A small yaw variation preserves free space for the approaching jaws.
            if not upright and name == "paper_cup":
                # Let the narrow base and wider rim both rest on the paper.
                rotation = Rotation.from_euler("x", 81, degrees=True)
            yaw = (0 if upright else 90) + rng.uniform(-9, 9)
            rotation = Rotation.from_euler("z", yaw, degrees=True) * rotation
        joint = data.joint(f"{name}_free")
        joint.qpos[3:] = np.roll(rotation.as_quat(), 1)
        mujoco.mj_kinematics(model, data)
        vertices = collision_points(model, data, name) - joint.qpos[:3]
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        layout[name] = (low, high)

    # Shuffle locations and orientations independently. Place larger footprints first.
    order = sorted(selected, key=lambda name: -np.prod(layout[name][1][:2] - layout[name][0][:2]))
    positions = {}
    for _ in range(60):
        positions.clear()
        boxes = []
        for name in order:
            low, high = layout[name]
            center = (low[:2] + high[:2]) / 2
            lower = np.maximum(paper_min - low[:2] + .004,
                               np.array([.173, -.122]) - center)
            upper = np.minimum(paper_max - high[:2] - .004,
                               np.array([.282, .122]) - center)
            if np.any(lower > upper):
                break
            for _ in range(110):
                xy = rng.uniform(lower, upper)
                minimum, maximum = xy + low[:2], xy + high[:2]
                if all(np.any(maximum + .010 < a) or np.any(minimum - .010 > b) for a, b in boxes):
                    boxes.append((minimum, maximum))
                    positions[name] = (*xy, top - low[2] + .0004)
                    break
            else:
                break
        if len(positions) == len(order) and settle(positions):
            break
    else:
        place_in_slots()
    mujoco.mj_forward(model, data)
    return tuple(selected)


def grasp_targets(model, data, name):
    body = data.body(name)
    points = collision_points(model, data, name)
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) * .5
    name = object_kind(name)
    axis = body.xmat.reshape(3, 3)[:, LONG_AXES.get(name, 2)].copy()
    upright = abs(axis[2]) > .8
    if name == "battery" and not upright:
        return ([(center + [0, 0, dz], axis, .0145, 0) for dz in (.006, .005, .004, .007, .008)]
                + [(center + [0, 0, .005], np.cross(axis, [0, 0, 1]), .0505, 0)])
    if name == "eraser" and not upright:
        return [(center + [0, 0, dz], axis, .017, 0) for dz in (.008, .006, .010, .004)]
    if name == "vita500":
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



def add_workbench(assets, world, floor, paper_front):
    # Approximate diffuse daylight with fixed, low-contrast lighting. The mat
    # is in +X, so the main light shines from behind the robot (negative X).
    ET.SubElement(world, "light", name="daylight_main", pos="-0.65 0.16 1.65",
                  dir="0.52 -0.09 -1", directional="true", castshadow="false",
                  ambient="0.33 0.33 0.33", diffuse="0.34 0.34 0.33",
                  specular="0.045 0.045 0.045")
    ET.SubElement(world, "light", name="daylight_left_fill", pos="0.7 0.85 1.25",
                  dir="-0.34 -0.68 -1", directional="true", castshadow="false",
                  diffuse="0.16 0.17 0.18", specular="0 0 0")
    ET.SubElement(world, "light", name="daylight_right_fill", pos="0.65 -0.85 1.35",
                  dir="-0.30 0.65 -1", directional="true", castshadow="false",
                  diffuse="0.15 0.16 0.17", specular="0 0 0")

    # Static surfaces (1) and robot (2) each contact movable objects (4).
    ET.SubElement(world, "geom", name="floor", type="plane", size="0.6 0.6 0.01",
                  pos=f"0 0 {floor}", rgba="0.66 0.51 0.40 1",
                  contype="1", conaffinity="4")
    ET.SubElement(assets, "texture", name="calib_mat", type="2d",
                  file=Path(__file__).resolve().with_name("calib_mat.png").as_posix())
    ET.SubElement(assets, "material", name="calib_paper", texture="calib_mat",
                  specular="0", shininess="0")
    half_x, half_y, half_z = PAPER_HALF_SIZE
    ET.SubElement(world, "geom", name="paper", type="box", material="calib_paper",
                  size=f"{half_x} {half_y} {half_z}",
                  pos=f"{paper_front + half_x:.6f} 0 {floor + half_z}",
                  contype="1", conaffinity="4", solref="0.008 1")

    paper_top = floor + 2 * half_z
    return paper_top


def add_sort_boxes(world, floor, blue_half_size=None, *, half_size=None):
    for key, (_, y, color) in BOXES.items():
        box_size = half_size
        if box_size is None and key == "blue":
            box_size = blue_half_size
        half_x, half_y = box_size or (OUTER_HALF_SIZE, OUTER_HALF_SIZE)
        body = ET.SubElement(world, "body", name=f"{key}_box", pos=_values((BOX_X, y, floor)))
        parts = [("base", (0, 0, BASE_HALF_THICKNESS),
                  (half_x, half_y, BASE_HALF_THICKNESS))]
        for side, direction in (("plus", 1), ("minus", -1)):
            parts.append((f"x_{side}", (direction * (half_x - WALL_HALF_THICKNESS), 0, HEIGHT / 2),
                          (WALL_HALF_THICKNESS, half_y, HEIGHT / 2)))
            parts.append((f"y_{side}", (0, direction * (half_y - WALL_HALF_THICKNESS), HEIGHT / 2),
                          (half_x - 2 * WALL_HALF_THICKNESS, WALL_HALF_THICKNESS, HEIGHT / 2)))
        for part, pos, size in parts:
            ET.SubElement(body, "geom", name=f"{key}_box_{part}", type="box",
                          pos=_values(pos), size=_values(size), rgba=_values((*color, 1)),
                          contype="1", conaffinity="6", friction="0.8 0.012 0.002")


def box_inner_half_size(model, box):
    return model.geom(f"{box}_box_base").size[:2] - 2 * WALL_HALF_THICKNESS


def inside_box(model, data, name, box, margin=0.):
    points = collision_points(model, data, name)
    center = data.body(f"{box}_box").xpos
    return (np.all(np.abs(points[:, :2] - center[:2]) <= box_inner_half_size(model, box) - margin)
            and points[:, 2].min() <= center[2] + HEIGHT)


def in_field(model, data, name):
    points = collision_points(model, data, name)
    paper = model.geom("paper")
    # Use the same geometric center as the object coordinate display.
    center = (points[:, :2].min(axis=0) + points[:, :2].max(axis=0)) * .5
    on_mat = np.all(np.abs(center - paper.pos[:2]) <= paper.size[:2])
    return on_mat and points[:, 2].min() <= paper.pos[2] + paper.size[2] + .012
