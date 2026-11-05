
from project_logger import save_test_result

result = save_test_result(
    assignee="연동 테스트",
    environment="MuJoCo",
    task="공통 Logger 모듈 테스트",
    success="성공",
    position_error=0.5,
    execution_time=2.3,
    note="project_logger.py 연동 확인"
)

print("저장 결과:", result)
