# Integration

- `project_logger.py`: Apps Script 웹 앱으로 Google Sheets 테스트 기록 전송
- `test_logger.py`, `test_sheets.py`: 초기 Logger/웹 앱 연동 시험
- [mujoco/](mujoco/): L2·L3_L5 카메라/명령/음성 GUI **참고 사본**
- 실물 DoFBOT 통합 GUI 최종 코드는 아직 미반영. 추후 `dofbot/`에서 관리 예정.

Google Sheets에는 `SHEETS_WEB_APP_URL`, `SHEETS_API_TOKEN` 환경변수가 필요합니다. 인증키는 저장소에 올리지 않습니다. 기록 성공은 실제 시트에서 검증해야 합니다.
