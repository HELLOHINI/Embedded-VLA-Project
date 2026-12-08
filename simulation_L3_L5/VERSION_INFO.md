# simulation_L3_L5

이 폴더는 2026년 12월 8일 전달된 `DoFBot_Hybrid_Command.zip`을 기반으로 한 L3~L5 MuJoCo/LLM 통합 시뮬레이션 스냅샷입니다.

원본 소스 및 실행 자산은 유지하고 Python `__pycache__`, `.pyc`, 과거 자동 생성 실험 결과(`*_runs`)만 제외하였습니다. 실제 DoFBOT 실기체 검증이 완료된 버전이라고 보아서는 안 됩니다.

## 실행 (저장소 최상위 폴더의 PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\simulation_L3_L5\requirements.txt
ollama pull qwen3:4b-instruct
.\.venv\Scripts\python.exe .\simulation_L3_L5\dofbot_sim.py
```

자세한 해석 우선순위, Ollama 포트 포워딩, 한국어 명령 예시는 `START_HERE.md`를 참고하십시오.

## 주의

- L2 발표 원본은 이 폴더와 별도로 `simulation_L2/`에 보존하십시오.
- URDF/STL 및 ONNX 모델 등 이진 자산을 포함하므로 GitHub 업로드 시 전체 폴더를 함께 올려야 합니다.
- `--fixed-demo`는 통합본에 들어 있는 고정 데모 모드이며 11월 L2 발표 당시 원본과 같다는 의미는 아닙니다.
- 실행·성능 수치는 현재 사용 환경에서 별도 검증이 필요합니다.
