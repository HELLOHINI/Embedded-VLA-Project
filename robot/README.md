# Robot — 초기 실물 서보 시험 코드

| 파일 | 역할 |
| --- | --- |
| `dofbot_safety.py` | Arm_Lib 접근 안전 계층 (2026-11-05 자체 작성, 공식 제공 래퍼 아님) |
| `servo_check.py`, `servo_check_tests.py` | 관절 상태 검사·시험 |
| `servo_quick_check.py`, `servo_quick_tests.py` | 빠른 진단·시험 |
| `servo_report.py` | 진단 보고 |
| `servo_test_config.json`, `servo_quick_config.json` | 관절 시험 설정 |
| `SERVO_TEST_NOTES.md` | 장비 측정·검증 한계 |

현재 파일은 초기 실물 검증 코드입니다. 후속 L1~L5 최종 DoFBOT Pick & Place/안전 제어 코드로 간주하면 안 됩니다. 최종 소스 입수 후 `robot/dofbot/`에 별도 추가합니다. 실물 구동 전 장비 안전 설정·사용자 승인 필수.
