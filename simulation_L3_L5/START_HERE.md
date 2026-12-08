# DoFBot 통합 한국어 명령 해석

압축을 풀어 `DoFBot_Hybrid_Command` 폴더를 기존 `.venv`가 있는 프로젝트 루트에 놓고 PowerShell에서 실행한다. 기존 환경에 의존성이 빠져 있다면 먼저 첫 줄을 실행한다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\DoFBot_Hybrid_Command\requirements.txt
.\.venv\Scripts\python.exe .\DoFBot_Hybrid_Command\dofbot_sim.py
```

실행 후 F2 또는 화면의 명령칸에서 한국어 문장을 입력한다. 기본 실행은 정상·불량 물체가 섞여 있는 무작위 장면이다.

1. 조원 V2의 규칙으로 문장 전체를 해석할 수 있으면 해당 계획을 현재 장면에 대조한다.
2. 규칙이 표현을 처리하지 못하면 기존 해석기를 사용한다. 기존 해석기는 되묻기와 원문으로 확정할 수 있는 명령을 직접 처리하고, 필요할 때 Ollama를 호출한다.

두 경로 모두 상자 이동 계획을 MuJoCo에 전달하기 전에 대상과 현재 장면을 확인한다. 명령 결과를 확인할 때 터미널의 `[계획]` 로그에서 처리 경로를 볼 수 있다. `--fixed-demo`는 기존 고정 배치 데모의 명령 동작을 사용한다.

## 학교 PC Ollama 연결

기본 주소는 `http://127.0.0.1:11434`다. 노트북의 로컬 `11435` 포트가 학교 PC의 Ollama로 포워딩되어 있다면, **노트북의 로컬 PowerShell**에서 응답을 확인하고 같은 창에서 실행한다. 출력된 모델 목록에 기본 모델 `qwen3:4b-instruct`가 있는지 확인한다.

```powershell
Invoke-RestMethod "http://127.0.0.1:11435/api/tags"
$env:DOFBOT_OLLAMA_URL = "http://127.0.0.1:11435"
.\.venv\Scripts\python.exe .\DoFBot_Hybrid_Command\dofbot_sim.py
```

다른 Ollama 모델을 쓰려면 같은 창에서 `DOFBOT_OLLAMA_MODEL` 환경 변수에 설치된 모델 이름을 지정한다.

## 물체 이름이 불명확할 때

- `망치를 왼쪽으로 옮겨줘`처럼 지원 범위 밖으로 등록된 물품이 들어오면 화면과 터미널에 `[거절]`을 표시한다.
- `건전찌를 파란 상자로 옮겨줘`처럼 등록된 이름과 비슷하고 현재 장면에서 후보가 하나면 `[되묻기]`로 확인한다. `네` 또는 실제 물체 이름을 답하면 다음 단계로 넘어간다.
- 후보를 좁히기 어려우면 매트 위 물체 중 무엇을 옮길지 묻는다. 처음 보는 별칭을 자동 등록하지 않는다.
