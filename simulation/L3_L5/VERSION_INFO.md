# simulation/L3_L5 — 버전 및 재현 정보

이 폴더는 2026-12-08 업로드한 DoFBOT Hybrid Command 기반의 **MuJoCo L3~L5 통합 시뮬레이션 스냅샷**입니다. 실물 DoFBOT 최종 검증 버전이 아닙니다.

- 초기 관절 데모: `simulation/original/`
- L2 발표용 독립 실행본: `simulation/L2/`
- L3~L5 자연어 통합본: `simulation/L3_L5/`
- 실행에 필요한 ONNX·URDF/STL·텍스처 자산은 버전 폴더마다 유지합니다.
- `vision/mujoco`, `language/mujoco`, `integration/mujoco`의 소스는 기능별 조회용 **사본**입니다.

## 실행 — GitHub 저장소 최상위 PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\simulation\L3_L5\requirements.txt
ollama pull qwen3:4b-instruct
.\.venv\Scripts\python.exe .\simulation\L3_L5\dofbot_sim.py
```

옵션과 Ollama 주소, 음성 입력은 `README.md`, `README_MIXED.md`, `START_HERE.md` 참고.

> 과거 압축본의 파일명과 경로를 현재 GitHub 경로로 변경했습니다. 정적 코드 검토 외 실제 실행과 성능 검증은 아직 수행하지 않았습니다.
