# Embedded-VLA-Project — DoFBOT VLA Smart Manufacturing Cell

Jetson Nano + DoFBOT 기반 Vision · Language · Robot 통합 제조 셀 프로젝트. MuJoCo에서 사전 개발하고 실물에 단계별로 적용합니다.

> 2026-12-08 기준 GitHub의 시뮬레이션은 실기체 최종본과 다릅니다. 최종 실물 DoFBOT 전체 소스는 아직 반영하지 않았습니다.

## 디렉터리

| 경로 | 용도 |
| --- | --- |
| `simulation/original/` | 초기 MuJoCo 관절 구동 |
| `simulation/L2/` | L2 발표용 고정 배치·YOLO·Pick & Place |
| `simulation/L3_L5/` | Hybrid Command·복합 명령·정상/불량 혼합 MuJoCo |
| `vision/` | 초기 카메라 스트림 및 MuJoCo Vision 참고 사본 |
| `language/` | MuJoCo 자연어 명령 해석 참고 사본 |
| `robot/` | 초기 실물 서보 진단과 자체 안전 계층 |
| `integration/` | Google Sheets 테스트 로거 및 MuJoCo GUI 사본 |
| `tests/` | 원본 시뮬레이션의 테스트 진입점 |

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
- `tests/mujoco`에는 원본 시험 코드를 실행하는 진입점만 유지.
- 실물 DoFBOT 소스는 추가 입수 후 분야별 `dofbot/` 경로로 구분. 기존 기본 기능을 덮어쓰지 않음.
- 가상환경, 비밀번호/토큰, 원시 로그는 Git에 커밋하지 않음. 안전 지침은 [CLAUDE.md](CLAUDE.md) 참조.
