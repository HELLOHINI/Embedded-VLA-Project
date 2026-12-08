"""MuJoCo DoFBot defect models. Dimensions are metres, masses are kilograms."""
from math import cos, pi, sin
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


CUBE_HALF_SIZE = 0.015
WHITE = "0.95 0.94 0.88 1"
WOOD = "0.56 0.36 0.19 1"
GLASS = "0.31 0.126 0.046 1"
GLASS_EDGE = "0.48 0.214 0.068 1"
GLASS_INTERIOR = "0.082 0.035 0.015 1"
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
        if name == "battery" or name.startswith(("battery_", "vita500", "defect_vita500")):
            sliding, spinning, _ = friction.split()
            friction = f"{sliding} {spinning} 0.005"
            attrs["condim"] = "6"
        attrs.update(contype="4", conaffinity="7", friction=friction,
                     condim=attrs.pop("condim", "4"), solref="0.008 1")
    else:
        attrs.update(contype="0", conaffinity="0")
    if "material" in attrs:
        attrs["material"] = "dofbot_defect_" + attrs["material"]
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


def _cup_skin(assets, body, name, rings):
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
                uv.append((i / segments, .015 if inside else .97 - .94 * row / (len(rings) - 1)))
                if row < len(rings) - 1 and i < segments:
                    a = start + row * stride + i
                    triangles = ((a, a + 1, a + stride),
                                 (a + 1, a + stride + 1, a + stride))
                    faces.extend(face[::-1] if inside else face for face in triangles)
    _mesh(assets, name, vertices, faces, uv)
    _geom(body, name, "mesh", "1 1 1 1", mesh=name, material="paper_cup_leaves")


def _cup(assets, body, name):
    segments = 32
    # The paper base remains round. Opposing pinches narrow the waist and
    # flatten the mouth, while one corner of the lip is folded downward.
    rings = [_ring(.0245, .001, segments)]
    levels = ((.026, .009, .004, .001, .000),
              (.027, .022, .011, .002, .001),
              (.030, .035, .014, .004, .001),
              (.035, .045, .012, .007, .008),
              (.036, .058, .012, .008, .018))
    for radius, height, pinch, crease, lip_fold in levels:
        ring = []
        for i in range(segments):
            angle = 2 * pi * i / segments
            left = max(0, cos(angle - .72)) ** 8
            right = max(0, cos(angle - .72 - pi)) ** 8
            lip = max(0, cos(angle + .5)) ** 9
            bulge = crease * cos(3 * angle + .15)
            r = radius - pinch * (left + .78 * right) + bulge
            z = height + crease * sin(2 * angle + .6) - lip_fold * lip
            ring.append((r * cos(angle) + .08 * height, r * sin(angle), z))
        rings.append(ring)
    _geom(body, name, "cylinder", WHITE, pos=(0, 0, 0.0008),
          size=(0.0245, 0.0008))
    # A flat box inside the circular base gives stable multi-point contact on the thin mat.
    _geom(body, f"{name}_base", "box", "0 0 0 0", pos=(0, 0, 0.0008),
          size=(0.0172, 0.0172, 0.0008), mass=0.001)
    wall_mass = .004 / (len(rings) - 1)
    for i, (bottom, top) in enumerate(zip(rings, rings[1:])):
        _shell(assets, body, f"{name}_wall_{i}", bottom, top, .001, "0 0 0 0",
               wall_mass, paper=True)
    _cup_skin(assets, body, f"{name}_print", rings)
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
        if material == "painted_cube_side" and index == 3:
            uv = ((1, 0), (1, 1), (0, 1), (0, 0)) * 2
        part = f"{name}_{index}"
        _mesh(assets, part, vertices, faces, uv)
        _geom(body, part, "mesh", "1 1 1 1", mesh=part, material=material)


def _bottle(assets, body, name, label, cap):
    mesh = f"{name}_glass"
    _closed_profile(assets, mesh, ((0.0185, 0), (0.0203, 0.002), (0.021, 0.005),
                                   (0.021, 0.079), (0.0208, 0.085), (0.019, 0.092),
                                   (0.0155, 0.099), (0.0115, 0.105)))
    _geom(body, name, "mesh", GLASS, mass=0.0725, mesh=mesh,
          material="amber_glass", friction="0.46 0.004 0.0002")
    _shell(assets, body, f"{name}_neck", _ring(.0115, .105, 24),
           _ring(.0102, .1143, 24), .002, GLASS, .005)
    _geom(body, f"{name}_mouth_cavity", "cylinder", GLASS_INTERIOR,
          pos=(0, 0, .1051), size=(.0094, .0002))
    if not cap:
        for index, (height, radius, color) in enumerate((
            (.1042, .0128, GLASS_EDGE), (.1084, .0115, GLASS),
            (.1110, .0112, GLASS_EDGE), (.1140, .0110, GLASS_EDGE),
        )):
            _shell(assets, body, f"{name}_thread_{index}",
                   _ring(radius, height - .00042, 24), _ring(radius, height + .00042, 24),
                   .0016, color, .00003)
    if not label:
        _shell(assets, body, f"{name}_heel_band", _ring(.0204, .0028, 24),
               _ring(.02105, .0064, 24), .0007, GLASS_EDGE, .00012)
    if label:
        _geom(body, f"{name}_label", "cylinder", LABEL, pos=(0, 0, 0.047),
              size=(0.02115, 0.025), mass=0.0005)
        _wrap(assets, body, f"{name}_label_print", "vita500_label", .02123, .022, .072)
    if cap:
        _geom(body, f"{name}_cap", "cylinder", BOTTLE_CAP, pos=(0, 0, 0.115),
              size=(0.0125, 0.005), mass=0.002)

        _cap_print(assets, body, f"{name}_cap_print")
        for index, (x, y, z) in enumerate(_ring(.01242, .115, 36)):
            _geom(body, f"{name}_cap_rib_{index}", "box", "0.99 0.44 0.12 1",
                  pos=(x, y, z), size=(.00013, .00024, .0032),
                  axisangle=f"0 0 1 {2 * pi * index / 36}")


BALL_PANEL_AXES = np.array(((.80, .00, .60), (-.40, .693, .60), (-.40, -.693, .60)))
BALL_PANEL_AXES /= np.linalg.norm(BALL_PANEL_AXES, axis=1, keepdims=True)


def _dented_ball(assets, body, name):
    # Three broad sunken panels meet at narrow ridges. The base has a small
    # flat contact patch so the ridges remain visible in an upright layout.
    segments, latitudes = 64, 32

    def surface(direction):
        alignment = BALL_PANEL_AXES @ direction
        concavity = np.clip((alignment.max() - .65) / .35, 0, 1) ** 1.4
        x, y, z = (.0198 - .0083 * concavity) * direction
        return x, y, max(z, -.0182)

    vertices, uv, faces = [], [], []
    stride = segments + 1
    for row in range(latitudes + 1):
        phi = pi * row / latitudes
        for col in range(stride):
            theta = 2 * pi * (col % segments) / segments
            direction = np.array((sin(phi) * cos(theta), sin(phi) * sin(theta), -cos(phi)))
            vertices.append(surface(direction))
            uv.append((col / segments, 1 - row / latitudes))
    for row in range(latitudes):
        for col in range(segments):
            a = row * stride + col
            b = a + 1
            if row:
                faces.append((a, b, a + stride))
            if row < latitudes - 1:
                faces.append((b, b + stride, a + stride))
    _mesh(assets, name, vertices, faces, uv)
    _geom(body, name, "mesh", "1 1 1 1", mass=.0027, mesh=name,
          material="dented_ball_panels", friction="0.40 0.005 0.003", condim="6")


DEFECT_MODELS = (
    "defect_paper_cup",
    "defect_pingpong",
    "defect_vita500_cap",
    "defect_vita500_label",
    "defect_wood_cube",
)


def add_defect_assets(assets):
    """Register the shared material and textures once per scene."""
    texture_dir = Path(__file__).resolve().with_name("textures")
    textures = {
        "paper_cup_leaves": .02,
        "dented_ball_panels": .10,
        "vita500_label": .12,
        "vita500_cap": .19,
        "painted_cube_top": .04,
        "painted_cube_drip": .04,
        "painted_cube_side": .04,
    }
    for name, specular in textures.items():
        asset_name = f"dofbot_defect_{name}"
        ET.SubElement(assets, "texture", name=asset_name, type="2d",
                      file=(texture_dir / f"{name}.png").as_posix())
        ET.SubElement(assets, "material", name=asset_name, texture=asset_name,
                      specular=str(specular))
    ET.SubElement(assets, "material", name="dofbot_defect_amber_glass",
                  specular=".43", shininess=".55")


def add_defect_object(assets, world, name, *, x, y, paper_top):
    """Add a free-moving defect at the given XY position above the work surface."""
    if name not in DEFECT_MODELS:
        raise ValueError(f"Unknown DoFBot defect model: {name}")

    offset = {"defect_wood_cube": CUBE_HALF_SIZE, "defect_pingpong": .0182}.get(name, 0.0)
    body = ET.SubElement(world, "body", name=name, pos=_values((x, y, paper_top + offset)))
    ET.SubElement(body, "freejoint", name=f"{name}_free")

    if name == "defect_wood_cube":
        _geom(body, name, "box", WOOD, size=(0.015, 0.015, 0.015), mass=0.0162)
        _box_print(assets, body, f"{name}_paint", (.01504, .015, .01504),
                   ((2, "painted_cube_top"), (1, "painted_cube_drip"),
                    (3, "painted_cube_side")))
    elif name == "defect_paper_cup":
        _cup(assets, body, name)
    elif name == "defect_pingpong":
        _dented_ball(assets, body, name)
    else:
        _bottle(assets, body, name, label=name != "defect_vita500_label",
                cap=name != "defect_vita500_cap")
    return body
