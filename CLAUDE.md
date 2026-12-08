# Embedded VLA — Claude Code 작업 지침

Jetson Nano + DoFBOT 기반 Vision·Language·Robot 스마트 제조 셀. GitHub: https://github.com/HELLOHINI/Embedded-VLA-Project

## 개발 환경

- Jetson 공식 개발 경로: `/home/nano/Embedded-VLA-Project`, Ubuntu 18.04, VS Code Remote SSH.
- sysroot/patchelf 등 기존 원격 호환 환경을 임의 변경하거나 재설치하지 않는다.
- 참고·백업 `/home/nano/jetson-project`는 임의 수정하지 않는다.
- Windows MuJoCo: Python 3.12, 각 버전의 `requirements.txt` 우선.

## GitHub 구조

- `simulation/original/`: 초기 관절 제어
- `simulation/L2/`: 발표용 L2 고정 데모
- `simulation/L3_L5/`: Hybrid Command·L3~L5 시뮬레이션
- `vision/mujoco/`, `language/mujoco/`, `integration/mujoco/`: 조회용 참고 사본 (기준 실행은 `simulation/`)
- `robot/`: 초기 실물 서보/안전 코드, **실물 최종본은 아직 미업로드**
- `integration/project_logger.py`: Google Sheets 로그
- `tests/mujoco/`: 원본 시뮬레이션 스크립트 시험 진입점

## 작업 원칙

1. 작업 내용·수정 대상·테스트 범위를 먼저 정리하고, 실제 코드 기준으로 판단한다.
2. 안전 계층, 경로, 기본 자세, 작동 중인 기능을 임의로 덮어쓰지 않는다.
3. 실물 DoFBOT 모터 제어·위험 동작에는 사전 승인과 안전 확인이 필요하다.
4. `robot/dofbot_safety.py`는 11월 5일 자체 작성 안전 코드이며 과제 공식 래퍼가 아니다.
5. 시뮬레이션의 성공이 실물의 성공을 뜻하지 않는다. 미검증은 미검증으로 기록한다.
6. ChatGPT는 계획·프롬프트 작성, Claude는 승인된 범위에서 코드 수정·테스트 후 변경 파일·결과·문제·후속 작업을 보고.
7. `main`에 임의 변경하지 않고 코드 변경은 브랜치·검토를 권장한다. commit/push/merge 전 사용자 승인을 얻는다.
8. `.env`, 인증키, 비밀번호, 서비스 계정 키 및 원시 로그는 Git에 업로드하지 않는다.
9. Google Sheets 기록은 실전송·실제 시트 반영을 확인하고 성공 여부를 보고한다.
10. 추후 실물 DoFBOT 최종 소스를 받으면 기능별 `dofbot/` 하위로 구분하고, MuJoCo 실행본을 덮어쓰지 않는다.
