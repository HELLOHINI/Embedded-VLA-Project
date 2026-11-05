# CLAUDE.md

VLA 기반 스마트 제조 셀 프로젝트 (3인 공동 개발).
Jetson Nano + DoFBot 로봇팔로 Vision(객체 인식) · Language(명령 해석) · Robot(로봇 제어)을 통합하여 Pick & Place를 구현한다.

- 공식 경로: `/home/nano/Embedded-VLA-Project`
- GitHub: https://github.com/HELLOHINI/Embedded-VLA-Project
- 작업 환경: VS Code Remote SSH → Jetson Nano (Ubuntu 18.04)

## 1. 프로젝트 구조

| 폴더 | 역할 |
|---|---|
| `vision/` | 카메라, 객체 인식, 좌표 보정 |
| `robot/` | DoFBot 서보모터 제어, 기구학, Pick & Place, 안전 제어 |
| `language/` | 자연어 명령 처리, JSON 인터페이스 |
| `simulation/` | MuJoCo 시뮬레이션, Sim-to-Real |
| `integration/` | 모듈 통신, Google Sheets 연동 (`project_logger.py`) |
| `tests/` | 통합 테스트 |

## 2. ChatGPT–Claude 역할 분담

- **ChatGPT**: 작업 계획, 구현 방법, 테스트 절차 설계, Claude 실행 프롬프트 작성
- **Claude**: 전달받은 프롬프트에 따라 실제 파일 확인, Python 코드 작성·수정, 승인된 테스트 실행
- 프로젝트 전체를 불필요하게 분석하거나 작업 범위를 확장하지 않는다.
- 프롬프트 내용과 실제 코드가 다르면 실제 코드를 기준으로 확인하고 사용자에게 차이를 알린다.
- 작업 완료 후 **수정 파일 / 실행 결과 / 오류 / 다음 작업**을 간결하게 요약한다.

## 3. 개발 환경 및 안전 규칙

### 환경
- Jetson Nano, Ubuntu 18.04.
- VS Code Remote SSH는 별도 sysroot, patchelf, 호환 라이브러리 설정으로 동작 중이다.
  **SSH, sysroot, VS Code 서버, 시스템 라이브러리 설정을 임의로 변경·재설치하지 않는다.**
- `/home/nano/jetson-project`는 참고·백업용으로 보존한다 (수정 금지). 공식 개발은 이 저장소에서만 진행한다.
- Python 인터프리터, 가상환경, 설치 패키지, 파일 경로의 호환성을 확인한 뒤 작업한다.
- 기존 Python 코드와 정상 동작 중인 기능을 보존한다.

### 로봇 안전
- **실제 DoFBot 구동 전 반드시 사용자 승인을 받는다.**
- 서보모터 각도 제한, 충돌 방지, 비상 정지를 항상 고려한다.
- 실제로 테스트하지 않은 기능을 성공했다고 보고하지 않는다.

## 4. Google Sheets 및 GitHub

### Google Sheets
- 테스트 결과 자동 기록에는 기존 `integration/project_logger.py`를 확인 후 재사용한다.
- 기록 항목: 테스트 성공 여부, 실행시간, 오류, 비고를 남길 수 있도록 설계한다.
- 자동 기록이 연결되지 않은 테스트는 "기록 완료"라고 주장하지 않는다.

### GitHub
- `main` 브랜치를 임의로 덮어쓰지 않는다. 새 기능은 별도 브랜치에서 개발하고 Pull Request로 통합한다.
- **Commit, Push, Merge는 사용자 승인 후에만 수행한다.**
- API 토큰, 비밀번호, 인증키, `.env`, 서비스 계정 키 파일은 커밋·업로드·출력하지 않는다.
- 강제 Push, 기존 코드 삭제, 환경 초기화 등 위험한 작업은 사용자 승인 없이 실행하지 않는다.

## 5. 작업 진행 방식

1. ChatGPT가 작업 내용·테스트 절차를 설계하고 Claude용 프롬프트를 작성한다.
2. Claude는 프롬프트에 필요한 파일만 확인하고, 요청 범위 안에서만 작업한다.
3. 코드 변경 전 수정 대상과 목적을 간단히 설명한다.
4. 단계별로 진행하며, 중요한 변경이나 실제 로봇 실행 전 사용자 확인을 받는다.
5. 완료 후 ChatGPT에 전달할 수 있도록 수정 파일, 테스트 결과, 남은 문제를 요약한다.

## 6. 모듈 통합 원칙

- Vision ↔ Language ↔ Robot 간 데이터 교환은 명확한 JSON 인터페이스로 설계한다.
- 다른 모듈과 연결되는 함수는 입력값, 출력값, 데이터 형식을 문서화한다.
- MuJoCo 시뮬레이션에서 성공한 코드도 실제 DoFBot에서 별도로 검증한다.
- 팀원별 담당 폴더를 존중하며, 다른 팀원의 코드를 임의로 수정하지 않는다.
