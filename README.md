# Embedded-VLA-Project — DoFBOT VLA Smart Manufacturing Cell

Jetson Nano + DoFBOT 기반 Vision · Language · Robot 통합 제조 셀 프로젝트. MuJoCo에서 사전 개발하고 실물에 단계별로 적용합니다.

> GitHub의 시뮬레이션과 실물 DoFBOT 코드는 구분해서 사용합니다. 실물 통합 관련 GUI·에이전트·시험 코드가 추가되었으며, 현재 저장소만으로 실물 전체의 재현을 보장하지 않습니다.

## 주요 기능

- Vision: YOLO ONNX 추론, 카메라 영상 및 좌표 보정
- Language: 자연어 명령 해석, Hybrid Command, Ollama 연동 및 검증
- Simulation: MuJoCo 기반 관절·그리퍼 제어, 정상 및 불량품 모델링, Pick & Place
- Integration: 실물 통합 GUI, 명령 에이전트, 불량품 종류 판별 관련 코드 및 테스트

## 실행 구조

```mermaid
flowchart LR
    A[카메라 관측] --> B[Vision 및 좌표 추정]
    C[사용자 명령] --> D[Hybrid Command]
    B --> E[명령 및 장면 검증]
    D --> E
    E --> F[Pick & Place]
    F --> G[실행 결과 확인]
    G --> E
```

MuJoCo 시뮬레이션은 별도 실행 환경이며, 실물 제어에서는 기구학·카메라·서보 보정과 안전 점검이 필요합니다.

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
