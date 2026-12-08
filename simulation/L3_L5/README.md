# DoFBOT L3~L5 — MuJoCo Hybrid Command 통합본

정상·불량 혼합 배치, 한국어 자연어 명령, Ollama 및 복합 명령, 되묻기·음성 입력을 포함하는 **시뮬레이션 실행본**입니다. 실물 로봇 통합본은 아닙니다.

## 실행 (Windows PowerShell, 저장소 최상위에서)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\simulation\L3_L5\requirements.txt
ollama pull qwen3:4b-instruct
.\.venv\Scripts\python.exe .\simulation\L3_L5\dofbot_sim.py
```

- `--fixed-demo`: 정상품 고정 배치 (이 통합본의 고정 모드이며 L2 발표 당시 원본과는 별개)
- `--mixed-defects`: 기본 정상/불량 혼합 배치
- `--defects-only`: 불량 3종 무작위 배치
- `--seed 2`: 혼합 배치 재현
- `--show-yolo`: YOLO 오버레이 표시

## 주요 파일

| 파일/폴더 | 기능 |
| --- | --- |
| `dofbot_sim.py` | 시뮬레이션 진입점 |
| `command_final/`, `command_recognition/` | 명령 해석·검증·되묻기 |
| `scene_language.py`, `hybrid_rules.py`, `source_command_validation.py` | 자연어 표현·검증 |
| `vision.py`, `camera_pose.py`, `sheet_calibration.py` | YOLO·좌표 보정 |
| `camera_window.py`, `command_panel.py`, `voice_input.py` | GUI·음성 명령 |
| `robot_arm.py`, `object_pick.py`, `scene_objects.py`, `defect_models.py` | 기구학·파지·장면·불량 모델 |
| `models/`, `dofbot_urdf/`, `textures/`, `mixed_assets/` | 모델과 필수 실행 에셋 |
| `l3/` | 별도 L3 개발·품질 확인 시나리오 |

더 많은 문형/실행 옵션은 [README_MIXED.md](README_MIXED.md), [START_HERE.md](START_HERE.md), [VERSION_INFO.md](VERSION_INFO.md), [L3 실험](l3/README_L3.md) 참고.

**기능별 상위 디렉터리에 있는 사본은 단독 실행본이 아닙니다.** Python 의존성·Ollama·MuJoCo 구동 검증은 사용 환경에서 별도로 필요합니다.
