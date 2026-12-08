import time
import xml.etree.ElementTree as ET
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

import mujoco
import mujoco.viewer
import numpy as np


def load_model():
    folder = Path(__file__).resolve().parent / "dofbot_urdf"
    root = ET.parse(folder / "urdf" / "dofbot.urdf").getroot()
    extension = root.find("mujoco")
    if extension is None:
        extension = ET.SubElement(root, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(extension, "compiler")
    compiler.set("meshdir", str(folder / "meshes"))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), root


def read_commands(commands, lower, upper):
    while True:
        try:
            text = input("J1 J2 J3 J4 J5 J6 seconds (q to quit) > ").strip()
        except EOFError:
            text = "q"
        if text.lower() == "q":
            commands.put(None)
            return
        try:
            values = np.array([float(value) for value in text.split()])
        except ValueError:
            print("Enter six angles in degrees and a duration in seconds.")
            continue
        if len(values) != 7 or not np.isfinite(values).all() or values[6] <= 0:
            print("Enter seven finite numbers with a positive duration.")
            continue
        angles = np.deg2rad(values[:6])
        if np.any(angles < lower) or np.any(angles > upper):
            print("Outside model limits. J1-J5: about -89.95 to 89.95 degrees; J6: 0 to 89.95.")
            continue
        commands.put((angles, values[6]))


def main():
    model, root = load_model()
    data = mujoco.MjData(model)
    names = [f"arm{i}_Joint" for i in range(1, 6)] + ["Rlink1_Joint"]
    joint_ids = [model.joint(name).id for name in names]
    addresses = model.jnt_qposadr[joint_ids]
    lower, upper = model.jnt_range[joint_ids].T

    # Apply the manufacturer's mimic relationships explicitly during pose updates.
    followers = []
    for joint in root.findall("joint"):
        mimic = joint.find("mimic")
        if mimic is not None:
            source = names.index(mimic.get("joint"))
            address = model.joint(joint.get("name")).qposadr[0]
            followers.append((
                address, source, float(mimic.get("multiplier", "1")),
                float(mimic.get("offset", "0")),
            ))

    def set_pose(angles):
        data.qpos[addresses] = angles
        for address, source, multiplier, offset in followers:
            data.qpos[address] = angles[source] * multiplier + offset
        mujoco.mj_forward(model, data)

    # Provisional starting angles for this new model.
    initial = np.deg2rad([0, 0, 0, 0, 0, 0])
    set_pose(initial)
    commands = Queue()
    motion = None

    with mujoco.viewer.launch_passive(model, data) as viewer:
        Thread(target=read_commands, args=(commands, lower, upper), daemon=True).start()
        while viewer.is_running():
            try:
                command = commands.get_nowait()
            except Empty:
                pass
            else:
                if command is None:
                    break
                target, duration = command
                with viewer.lock():
                    start = data.qpos[addresses].copy()
                motion = (start, target, duration, time.monotonic())

            if motion is not None:
                start, target, duration, started = motion
                progress = min((time.monotonic() - started) / duration, 1.0)
                with viewer.lock():
                    set_pose(start + progress * (target - start))
                if progress >= 1.0:
                    motion = None
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
