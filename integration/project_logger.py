
import os
import uuid
import requests


def save_test_result(
    assignee,
    environment,
    task,
    success,
    position_error=None,
    execution_time=None,
    log_link="",
    note=""
):
    """테스트 결과를 Google Sheets에 자동 저장"""

    url = os.getenv("SHEETS_WEB_APP_URL")
    token = os.getenv("SHEETS_API_TOKEN")

    if not url or not token:
        raise ValueError("Google Sheets API 환경변수가 없습니다.")

    if environment not in ("MuJoCo", "실기체"):
        raise ValueError("환경은 MuJoCo 또는 실기체여야 합니다.")

    data = {
        "token": token,
        "action": "saveTestResult",
        "data": {
            "id": str(uuid.uuid4()),
            "assignee": assignee,
            "environment": environment,
            "task": task,
            "success": success,
            "positionError": position_error,
            "executionTime": execution_time,
            "logLink": log_link,
            "note": note
        }
    }

    response = requests.post(
        url,
        json=data,
        timeout=30
    )
    response.raise_for_status()

    result = response.json()

    if not result.get("success"):
        raise RuntimeError(result.get("error", "저장 실패"))

    return result
