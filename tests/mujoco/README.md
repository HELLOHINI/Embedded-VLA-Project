# MuJoCo 테스트 진입점

`L3_L5/`에는 원본 스크립트를 호출하는 래퍼만 보관합니다. 개발 실험 스크립트 약 50개의 원본은 `simulation/L3_L5/l3/_backend/`에 있으며 중복 사본을 정리했습니다.

저장소 루트에서:

```powershell
.\.venv\Scripts\python.exe .\tests\mujoco\L3_L5\run_l3.py --self-test
.\.venv\Scripts\python.exe .\tests\mujoco\L3_L5\compare_ollama_models.py
```

실행 환경과 Ollama 모델 설치 등이 필요합니다. 이 정리 작업은 저장소의 경로를 검토했지만 실제 시뮬레이션 테스트를 실행하지는 않았습니다.
