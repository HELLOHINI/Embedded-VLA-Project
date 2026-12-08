# MuJoCo Vision 참조 코드

`L2/`, `L3_L5/`의 `vision.py`, `camera_pose.py`, `sheet_calibration.py`, `calib_mat.png`는 각 시뮬레이션의 동일 사본입니다.

YOLO 모델은 중복 복사하지 않고 실행본을 참조합니다:
- [L2 모델](../../../simulation/L2/models/best.onnx)
- [L3~L5 모델](../../../simulation/L3_L5/models/best.onnx)

본 폴더에 모델 파일이 없으므로 직접 실행하지 마세요. 정식 실행은 `simulation/` 원본을 사용합니다. 실물 DoFBOT Vision 코드는 추후 별도로 반영합니다.
