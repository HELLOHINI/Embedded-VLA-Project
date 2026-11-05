
import requests
import uuid
import getpass

# Apps Script 웹 앱 주소
url = input("웹 앱 URL: ").strip()

# API_TOKEN 값 입력 (화면에 표시되지 않음)
token = getpass.getpass("API_TOKEN: ")

# 테스트 데이터
data = {
    "token": token,
    "action": "saveTestResult",
    "data": {
        "id": str(uuid.uuid4()),
        "assignee": "연동 테스트",
        "environment": "MuJoCo",
        "task": "Python 자동 저장 테스트",
        "success": "성공",
        "positionError": 0.5,
        "executionTime": 2.3,
        "logLink": "",
        "note": "Python에서 자동 전송"
    }
}

# Google Sheets로 데이터 전송
response = requests.post(
    url,
    json=data,
    timeout=30
)

print("HTTP 상태:", response.status_code)
print("서버 응답:", response.text)
