# Vision

- `camera_stream.py`, `camera_stream_tests.py`: Jetson USB 카메라 MJPEG 스트리밍 및 초기 기능 시험
- [mujoco/](mujoco/): L2·L3_L5 `vision.py`, 카메라 위치·시트 보정 **참고 사본**
- YOLO ONNX 실제 실행 파일: `simulation/L2/models/best.onnx`, `simulation/L3_L5/models/best.onnx`
- 실물 DoFBOT 최종 비전 소스: 아직 업로드 전. 추후 `dofbot/`에 별도 배치.

`vision/mujoco/`에서는 모델을 이중 보관하지 않고 실행본의 `simulation/` 모델을 기준으로 합니다. 이 위치에서 모듈을 단독 실행할 수 있다고 보장하지 않습니다.
