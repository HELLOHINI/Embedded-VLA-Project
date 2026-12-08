# DoFBot L3 · 원목 큐브와 종이컵

GitHub 저장소의 `simulation/L3_L5/l3/`에 보존한 별도 L3 시나리오입니다. 저장소 루트에서 실행합니다.

## 처음 실행

기존 L2용 Python 3.12 가상환경이 있으면 같은 Python을 사용한다. 아래는 가상환경이 없는 경우의 Windows PowerShell 명령이다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\simulation\L3_L5\requirements.txt
.\.venv\Scripts\python.exe .\simulation\L3_L5\l3\run_l3.py --self-test
.\.venv\Scripts\python.exe .\simulation\L3_L5\l3\run_l3.py
```

| 메뉴 | 동작 | Ollama |
| --- | --- | --- |
| 1 | 정상 원목 큐브를 왼쪽 파란 박스에 배치 | 필요 |
| 2 | 핑크 얼룩이 있는 원목 큐브를 오른쪽 빨간 박스에 배치 | 필요 |
| 3 | 정상 종이컵을 왼쪽 파란 박스에 배치 | 저장 경로 실행 시 불필요 |
| 4 | 찌그러진 종이컵을 오른쪽 빨간 박스에 배치 | 저장 경로 실행 시 불필요 |

3번과 4번은 저장된 경로를 새 MuJoCo 상태에서 다시 실행하고 배치 결과를 검사한다. 창 없이 터미널에서 확인하려면 아래 명령을 사용한다. 정상 컵의 대상 박스는 파란색이고 불량 컵은 빨간색이다.

```powershell
.\.venv\Scripts\python.exe .\simulation\L3_L5\l3\run_l3.py --demo cup-normal --headless
.\.venv\Scripts\python.exe .\simulation\L3_L5\l3\run_l3.py --demo cup-defect --headless
```

종이컵 성공 시 `CUP_RIM_ASSISTED_PLACEMENT_READY`가 출력된다. 저장 위치는 터미널의 `[SAVED]`에 표시되며, 해당 폴더의 `report.json`에서 배치 결과를 확인할 수 있다.

## 현재 화면을 새로 인식하는 시험

로컬 Ollama에서 조원이 사용한 모델을 준비한다. 실행기는 기본 주소로 `http://127.0.0.1:11434`를 사용하며, 이미 설정된 `OLLAMA_BASE_URL` 환경 변수가 있으면 그 값을 우선한다.

```powershell
ollama pull qwen3-vl:8b-instruct
.\.venv\Scripts\python.exe .\simulation\L3_L5\l3\run_l3.py --demo cube-normal
.\.venv\Scripts\python.exe .\simulation\L3_L5\l3\run_l3.py --demo cube-defect
.\.venv\Scripts\python.exe .\simulation\L3_L5\l3\run_l3.py --demo cup-normal --fresh --headless
.\.venv\Scripts\python.exe .\simulation\L3_L5\l3\run_l3.py --demo cup-defect --fresh --headless
```

컵에서 MuJoCo 창도 보려면 `--headless`를 빼고 실행한다. 큐브는 현재 관측과 자연어 해석을 거쳐 `SIM_PICK_PLACE_SUCCESS`를 확인한다. 컵 `--fresh`는 현재 관측과 자연어 해석 후 해당 경로를 재검증하며 `L3_CUP_INTEGRATED_SIM_READY`를 확인한다.

이 패키지의 실행 대상은 팀 로그에 성공이 기록된 네 가지 고정 시나리오다. 큐브 운반과 컵 상승·운반에는 MuJoCo의 Weld 보조가 쓰인다. 모든 명령은 시뮬레이션에서 실행된다.
