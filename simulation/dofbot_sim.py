import time
import numpy as np
import mujoco
import mujoco.viewer

# DOFBOT 모델 불러오기
model = mujoco.MjModel.from_xml_path(
    "dofbot_model/urdf/dofbot.urdf"
)
data = mujoco.MjData(model)

# 2번 관절의 시작 각도와 목표 각도
joint_id = model.joint("joint2").id
qpos_id = model.jnt_qposadr[joint_id]

start_angle = np.deg2rad(-20)  # 화면에서 확인한 MuJoCo 각도로 바꾸기
target_angle = start_angle
data.qpos[qpos_id] = start_angle
mujoco.mj_forward(model, data)

# MuJoCo 화면 실행
with mujoco.viewer.launch_passive(model, data) as viewer:

    # 3초 동안 관절 각도 변경
    for i in range(101):
        ratio = i / 100

        data.qpos[qpos_id] = (
            start_angle
            + (target_angle - start_angle) * ratio
        )

        # 변경된 관절 위치를 3D 모델에 반영
        mujoco.mj_forward(model, data)
        viewer.sync()

        time.sleep(0.03)

    # 최종 자세 유지
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.03)