# DoFBot 초기 MuJoCo 관절 제어 데모

아래 명령은 GitHub 저장소 최상위 폴더 기준입니다. 이 버전은 L2/L3~L5 통합본 이전의 초기 관절 제어 데모입니다.

Windows PowerShell, Python 3.12, MuJoCo 3.2.5 기준.

Yahboom 공식 모델을 사용하며 일부 STL은 MuJoCo의 삼각형 수 제한에 맞춰 경량화했다.

## 최초 설치

프로젝트 최상위 폴더에서 실행한다.

```powershell
py -3.12 -m venv .\simulation\.venv
.\simulation\.venv\Scripts\python.exe -m pip install -r .\simulation\requirements.txt
```

## 실행

```powershell
.\simulation\.venv\Scripts\python.exe .\simulation\dofbot_sim.py
```

## 실시간 제어

터미널에 J1 J2 J3 J4 J5 J6 이동시간(초) 순서로 입력한다.
J1~J5는 팔 관절, J6는 집게 연동 기준 각도다.
각도는 MuJoCo 기준 절대 목표값이며 단위는 도(°)다.
이동 중 새 명령을 입력하면 현재 자세에서 새 목표로 이동한다.
q를 입력하면 종료한다.

팀 기본 자세는 [0, 20, 0, 0, 0, 0]이다.

```text
0 20 0 0 0 0 2
0 20 0 0 0 30 2
0 20 0 0 0 85 2
0 20 0 0 0 0 2
```

입력 범위는 J1~J5 약 -89.95~89.95°, J6 0~89.95°다.
집게 관절들은 공식 URDF의 mimic 관계에 따라 연동한다.
현재 코드는 관절 자세를 보간해 표시한다.
실물 서보 각도 대응과 접촉·동역학 검증은 별도로 필요하다.

공식 자료 출처
https://github.com/YahboomTechnology/dofbot-jetson_nano
공식 배포 자료의 DOFBOT_AI_Code.rar 내 dofbot_urdf 패키지 사용.
