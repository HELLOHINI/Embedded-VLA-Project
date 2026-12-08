# Tests

- [mujoco/](mujoco/): L3~L5 원본 시뮬레이션을 호출하는 시험 실행 진입점
- 개발 시 사용된 `l3_*probe.py`, `*_preview.py` 원본: `simulation/L3_L5/l3/_backend/`
- 초기 서보 시험: `robot/servo*_tests.py`
- 실물 DoFBOT의 최종 반복시험·결과 기록: 최종 소스 입수 후 `tests/dofbot/` 등으로 분리 예정

개발용 probe가 모두 성공 검증을 통과했다는 의미는 아닙니다.
