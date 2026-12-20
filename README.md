# Embedded-VLA-Project — DoFBOT VLA Smart Manufacturing Cell

Jetson Nano + DOFBOT 기반 Vision · Language · Action 통합 제조 셀 프로젝트입니다. 한국어 자연어 명령으로 정상·불량 물체를 인식하고, 작업 계획을 검증한 뒤 Pick & Place를 수행합니다. MuJoCo에서 사전 개발하고 실물에 단계별로 적용합니다.

> GitHub의 시뮬레이션과 실물 DoFBOT 코드는 구분해서 사용합니다. 실물 통합 관련 GUI·에이전트·시험 코드가 추가되었으며, 현재 저장소만으로 실물 전체의 재현을 보장하지 않습니다.

## 주요 기능

- Vision: YOLO ONNX 추론, 카메라 영상 및 좌표 보정
- Language: 자연어 명령 해석, Hybrid Command, Ollama 연동 및 검증
- Simulation: MuJoCo 기반 관절·그리퍼 제어, 정상 및 불량품 모델링, Pick & Place
- Integration: 실물 통합 GUI, 명령 에이전트, 불량품 종류 판별 관련 코드 및 테스트

## 실행 구조

![VLA 통합 시스템 구성 및 실행 흐름](docs/system_architecture.png)

MuJoCo 시뮬레이션은 별도 실행 환경이며, 실물 제어에서는 기구학·카메라·서보 보정과 안전 점검이 필요합니다.

## 단계별 구현 및 검증 범위

| 단계 | 기능 |
| --- | --- |
| L1 | 정상 6종과 불량 통합 1종 검출, 실시간 추론 |
| L2 | 좌표 추정, 물체별 파지, 목적지 분류 및 LOOK 복귀 |
| L3 | 단일 한국어 자연어 명령 처리 |
| L4 | 복합 명령의 순서, 조건, 제외 표현 처리 |
| L5 | 실행 결과 확인, 재관측·재시도, 불량품 판별, 되묻기 및 거부 |

개발 시에는 좌우 두 박스를 사용하여 우선 검증했습니다. 일부 MuJoCo 시험에서는 가상 좌표와 고정(Weld) 보조를 사용했으며 실물 관측·파지 성능과 동일한 조건이 아닙니다.

## YOLO 데이터셋 및 학습 모델

CVAT에서 수동 및 반자동 라벨을 검수하고 원본·밝기·채도 변형을 활용했습니다. 정상 6종(battery, wood_cube, eraser, vita500, pingpong, paper_cup) 및 불량 통합 클래스(defect)로 구성됩니다.

| 데이터 분할 | 이미지 | 객체 인스턴스 |
| --- | ---: | ---: |
| Train | 20,082 | 22,164 |
| Validation | 2,517 | 2,748 |
| Test | 2,541 | 3,114 |
| 합계 | 25,140 | 28,026 |

YOLO11n, 입력 640×640, 50 Epoch. Colab Tesla T4에서 24 Epoch까지 학습한 뒤 GPU 사용 제한으로 RTX 3060 Ti PC에서 학습을 이어 완료했습니다. best.pt를 ONNX(opset 12, 고정 입력, simplify=True)로 변환하고 Jetson에서 TensorRT 엔진을 생성했습니다.

팀 공유 자료 (Google Drive 접근 권한 필요):
- [최종 데이터셋 ZIP (약 1.89GB)](https://drive.google.com/file/d/1sBmlVNKWLd9iNV4S2rhUax7bFNT5a-mw/view)
- [최종 학습 가중치 best.pt](https://drive.google.com/file/d/1U94yQwnJgF6RhCOyiYDQ6kJgYKZUQN7D/view)
- [최종 ONNX 모델 best.onnx](https://drive.google.com/file/d/1-dKkzNKeQx5Tn6B8X4XDJq69F2-oP4qM/view)

시뮬레이션 추론용 ONNX는 저장소의 `simulation/L2/models/` 및 `simulation/L3_L5/models/`에도 포함되어 있습니다. 학습을 재현할 때 data.yaml의 로컬 데이터셋 경로를 실제 저장 위치에 맞게 변경해야 합니다.

## 주요 성능 검증

| 항목 | 결과 | 평가 조건 및 한계 |
| --- | --- | --- |
| PC 학습 mAP@0.5 / mAP@0.5:0.95 | 0.995 / 0.975 | PC 검증 데이터, 50 Epoch |
| Jetson TensorRT mAP@0.5 / mAP@0.5:0.95 | 0.986 / 0.966 | Test 이미지 2,541장 |
| Jetson 실시간 검출 | 평균 14.54 FPS | 1,010초, 검출 14,687회; 5초 구간 최저 10 FPS |
| 자연어 해석 구성 A | 82/100 | LLM 호출 30회, 응답시간 중앙값 3.05초, 오류 0건 |
| 자연어 해석 구성 B | 82/100 | LLM 호출 47회, 응답시간 중앙값 3.62초, 오류 1건 |
| 통합 규칙 재시험 v6 | 498/500 | 99.6% 전체 문장 통과 비율; 2건은 LLM 호출 필요로 미평가, 실물 구동 없음 |
| MuJoCo 불량품 검출 비교 | 17/60 → 21/60 | 뚜껑 없는 비타500 검출 실패 한계 |
| 실물 최초 이송 | 190/211 (90.0%) | 12월 8일 통합시험 공유 결과 |
| 실물 최종 이송 | 205/211 (97.2%) | 재시도 포함; 작업대 대상 잔류 여부 기준 |
| 실물 추가 시험 | 114/117 (97.4%) | 12월 5~7일, 재시도 포함; 별도 시험 |
| 실물 재검출 개선 후 | 90/90 | 별도 시험 결과로 전체 환경 일반화 보장 아님 |

실물 이송 성공은 작업대에서 대상 물체가 제거되었는지로 판정했습니다. 목적지 박스 내부의 정확한 안착을 직접 확인한 비율은 아닙니다. 연속 촬영·증강 이미지 간 유사성은 객체 검출 일반화 성능을 과대평가할 가능성이 있으므로 별도 환경 평가가 필요합니다.

출처: 2026-12-19 최종보고서 3.1~3.4절 및 팀 실험 기록(통합 규칙 500회 시험 v6 포함).

> 상세 개발 이력, 실험 원본 데이터 및 검증 자료는 팀 Google Sheets에서 별도로 관리합니다. 개인정보 및 내부 자료 보호를 위해 공개 GitHub에는 해당 시트 링크를 게시하지 않으며, 관련 자료는 최종보고서의 하이퍼링크를 통해 확인할 수 있습니다.

## 디렉터리

| 경로 | 용도 |
| --- | --- |
| `simulation/original/` | 초기 MuJoCo 관절 구동 |
| `simulation/L2/` | L2 발표용 고정 배치·YOLO·Pick & Place |
| `simulation/L3_L5/` | Hybrid Command·복합 명령·정상/불량 혼합 MuJoCo |
| `vision/` | 초기 카메라 스트림 및 MuJoCo Vision 참고 사본 |
| `language/` | MuJoCo 자연어 명령 해석 참고 사본 |
| `robot/` | 초기 실물 서보 진단과 자체 안전 계층 |
| `integration/` | 실물 GUI·명령 에이전트·불량품 판별 관련 코드, Google Sheets 로거 및 MuJoCo GUI 사본 |
| `models/` | 특징 추출 모델 및 YOLO 가중치 |
| `tests/` | 시뮬레이션 시험 진입점 및 통합 관련 시험 코드 |

### Windows PowerShell (저장소 루트에서)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\simulation\L3_L5\requirements.txt
ollama pull qwen3:4b-instruct
.\.venv\Scripts\python.exe .\simulation\L3_L5\dofbot_sim.py
```

- L2: `.\.venv\Scripts\python.exe .\simulation\L2\dofbot_sim.py`
- L3~L5 불량 전용: `.\.venv\Scripts\python.exe .\simulation\L3_L5\dofbot_sim.py --defects-only`
- L3~L5 고정 배치: `.\.venv\Scripts\python.exe .\simulation\L3_L5\dofbot_sim.py --fixed-demo`

기타 옵션·의존성은 각 시뮬레이션 README 참조. 실행 경로만 정적 검토했으며 실제 PC 구동 검증은 별도 필요합니다.

## 운영 원칙

- 실행 기준은 `simulation/`; `vision/mujoco`, `language/mujoco`, `integration/mujoco`는 **조회용 사본**이며 독립 실행 보증하지 않음.
- `tests/mujoco`에는 원본 시험 코드 실행 진입점이 있으며, `tests/`에 실물 통합 관련 시험 코드도 있습니다.
- 실물 통합 코드와 시뮬레이션 코드를 구분하고 기존 기본 기능을 덮어쓰지 않음.
- 가상환경, 비밀번호/토큰, 원시 로그는 Git에 커밋하지 않음. 안전 지침은 [CLAUDE.md](CLAUDE.md) 참조.
