# -*- coding: utf-8 -*-
"""L3·L4·L5 채팅 명령 실행부 (2026-12-05 사용자 지시). 기존 GUI (integration/vla_gui.py) 의 작업 함수를 그대로 감싼다.

흐름: 관측 -> 계획 (language/l345: 조원 명령 해석, 규칙 또는 모델) -> 검증 -> 실행 (기존 _job_cycle) -> 확인 -> 필요 시 재관측·복구 -> 보고
- 서보 명령은 기존 작업 함수만 보냄 (이 파일은 위치·집게·토크 명령을 직접 보내지 않음). 실행 중에는 GUI 작업 잠금을 잡아 다른 요청은 거부.
- 좌표·구역 보정·파지법·운반·놓기·LOOK 복귀는 기존 코드가 계산 (중복 구현 없음). 이 파일은 어떤 물체를 어느 박스로 보낼지만 정함.
- 관측: 기존 카메라·검출·위치 계산·불량품 사진 비교 (defect_kind). 같은 종류 여러 개는 위치로 추적 (검출 순번이 아니라 ID).
- 확인: 동작 함수 완료와 실제 파지·투입을 구분. 파지는 작업 뒤 재관측 (작업대에 남았는지) + J6 읽기 (참고 근거, 물체별),
  박스 안 투입은 LOOK 카메라 시야 밖이라 확인 불가로 보고.
- 모델: 텍스트 명령 해석 모델 (Ollama, 환경 변수로 주소 지정) 만. 영상 확인용 비전 모델은 없음 — 영상 확인처럼 표시하지 않음.
기록: integration/agent_logs/agent_YYYYMMDD.jsonl (명령마다 한 줄)
"""
import json
import math
import os
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
if os.path.join(PROJECT, "language") not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT, "language"))

from l345 import engine as LE          # noqa: E402
from l345 import semantics as LS       # noqa: E402
import agent_talk as TALK              # noqa: E402  채팅 표시 문장

TIME_LIMIT_S = 180.0          # 전체 명령 제한시간 (모델 호출·재시도 포함)
TRACK_R_MM = 40.0             # 같은 물체로 보는 위치 차이 (관측 사이)
MOVED_MAX_MM = 150.0          # 대상이 움직였을 때 같은 물체로 다시 연결할 최대 거리 (같은 종류·품질 후보가 하나일 때만)
SAME_SPOT_MM = 3.0            # 파지 실패 뒤 물체가 이만큼도 안 움직였으면 같은 좌표 재시도는 하지 않음
MAX_RETRY = 2                 # 파지 실패 복구: 최초 시도 외 최대 2회
REFIND_TRIES = 3              # 다음 대상이 안 보일 때 다시 검출하는 횟수 (2026-12-07, 사람이 옮기는 중일 수 있음)
REFIND_WAIT_S = 1.0
MORE_MAX = 10                 # 2026-12-08: '전부'·'불량품'·'나머지' 명령에서 나중에 보인 (가려져 있던) 물체를 이어서 옮기는 최대 개수. 0 = 하지 않음
MORE_LEFT_S = 25.0            # 제한시간이 이만큼은 남아 있어야 이어서 옮김
AXIS_Y_MM = 7.4               # 로봇 회전축 y (move_xyz.XY_OFFSET). 이보다 왼쪽에 있으면 왼쪽 박스가 가까움
CHANGED_MM = 10.0             # 처음 관측 위치에서 이만큼 넘게 옮겨진 물체를 옮기면 결과에 (복구) 표시 (가만히 있는 물체의 검출 흔들림은 보통 1 mm 안팎)
LOG_DIR = os.path.join(HERE, "agent_logs")
# 2026-12-05: 옮긴 뒤 확인 관측의 LOOK 판정 — 허용치 (vla_gui.LOOK_TOL_DEG) 는 그대로, 복귀 직후 흔들림을 기다려 다시 읽기만 함 (이동 명령 없음)
LOOK_SETTLE_S = 0.5           # 다시 읽기 간격
LOOK_SETTLE_READS = 4         # 최대 읽기 횟수 (첫 읽기 포함, 최대 대기 약 1.5 s)
LOOK_LOG = os.path.join(LOG_DIR, "look_check.jsonl")   # LOOK 판정마다 한 줄 (허용치 변경 근거용 통계)
LOOK_UNCERTAIN = "동작 완료, 결과 확인 불가—LOOK 오차"
DK_CAUSE = {"wood_cube_defect": "surface_mark", "pingpong_defect": "dent", "paper_cup_defect": "deformation",
            "vita500_nocap": "cap_missing", "vita500_nolabel": "label_missing_or_damaged"}
CAUSE_KO = {"surface_mark": "얼룩", "dent": "찌그러짐", "deformation": "찌그러짐", "cap_missing": "뚜껑 없음",
            "label_missing_or_damaged": "라벨 없음"}
STATUS_KO = {"PLAN_ONLY": "실행 가능", "PREVIEW_ONLY": "실행 가능", "CLARIFY": "되묻기", "REFUSE": "거부", "BLOCKED": "거부 (검증 실패)",
             "NO_ACTION": "옮길 대상 없음"}
# 경로 이름은 처리 방식만 뜻함 (RULE_FAST = 모델 사용 설정이지만 단순 명령이라 모델을 부르지 않은 규칙 처리 — 서버 응답 증거 아님)
ROUTE_KO = {"RULE_ONLY": "규칙 처리 (모델 미사용)", "RULE_FAST": "규칙 처리 (모델 호출 안 함)", "LLM": "모르는 말만 모델이 풀이 + 규칙 해석",
            "SLOT_FILL": "되묻기 답 규칙 처리 (모델 호출 안 함)"}
# J6 근거: 물체가 닫힌 집게 폭보다 충분히 두꺼울 때만 (종이컵 얇은 벽은 근거 없음). 빈 집게 실측값이 없어 임계값은 보수적
J6_EMPTY_TOL = 3.0            # 읽기 >= 명령 - 3 이면 '빈 집게처럼 끝까지 닫힘'
J6_HOLD_MIN = 5.0             # 읽기 <= 명령 - 5 이면 '물체에 막힘'


def josa(word, pair=("을", "를")):
    """마지막 글자 받침 유무로 조사 선택 (숫자는 읽는 소리: 500 = 오백 -> 받침 있음)."""
    w = (word or "").rstrip()
    if w and w[-1].isdigit():
        if w.endswith("00"):
            return pair[0]                       # 백·천
        return pair[0] if w[-1] in "0136 78" else pair[1]
    for ch in reversed(w):
        if "가" <= ch <= "힣":
            return pair[0] if (ord(ch) - 0xAC00) % 28 else pair[1]
    return pair[0] + "(" + pair[1] + ")"


def _is_group(t):
    """여러 개를 뜻하는 대상: 종류를 정하지 않음 ('전부', '불량품', '나머지') 또는 '큐브 전부'."""
    return (t["kind"] == "ANY" and t["count"] == 0) or t["count"] == -1


def _step_for(steps, row):
    """새로 보인 물체가 들어갈 이동 단계 (번호, move). 말한 순서대로 먼저 맞는 단계, 여러 개를 뜻하는 단계에 해당하지 않으면 (None, None)."""
    if row is None:
        return None, None

    def fits(s):
        return s["kind"] in ("ANY", row["identity"]) and s["quality"] in ("ANY", row["quality"]) and s["cause"] in ("ANY", row.get("cause"))
    hits = [(k, m, t) for k, m in enumerate(steps) if not any(fits(x) for x in m["exclude"]) for t in m["targets"] if t["count"] <= 0 and fits(t)]
    if not any(_is_group(t) for _k, _m, t in hits):
        return None, None
    # 품질로 따로 부른 단계가 있으면 그쪽 ('나무큐브는 왼쪽, 불량품은 오른쪽'), 아니면 먼저 말한 단계
    k, m, _t = next((h for h in hits if h[2]["quality"] != "ANY"), hits[0])
    return k, m


def _dist(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


class Agent(object):
    def __init__(self, gui, gmod):
        """gmod: GUI 모듈 (vla_gui — 스크립트로 실행되면 __main__) — 로그·이름표를 같은 것으로 쓰려고 직접 받음."""
        self.gui = gui
        self.G = gmod
        self.lock = threading.Lock()
        self.running = False
        self.msgs = []                # 채팅 기록 [{role, text, time}]
        self.plan_view = None         # 마지막 구조화 계획 (status, steps, message)
        self.steps = []               # 진행 단계 표시
        self.result = None            # 마지막 최종 결과
        self.pending = None           # 되묻기 대기 {original, question}
        self.tracks = {}
        self.counter = {}
        self.new_ids = []             # 마지막 관측에서 새로 생긴 ID
        self.done = set()             # 이번 명령에서 옮긴 것으로 확인된 ID
        self.plan_ids = set()         # 계획할 때 있던 ID (그 뒤에 생긴 ID 만 '옮겨진 대상' 후보)
        self.cmd_calls = 0            # 이번 명령의 실제 Ollama 호출 수
        self.todo = []                # 아직 차례가 안 된 대상 ID
        self.deadline = None
        self.timed_out = False
        # text = 명령 해석 모델 사용 설정 / server = 서버 실제 응답 확인 (시각) / calls = 실제 모델 호출 수 — 서로 따로 표시
        self.model = {"text": "확인 중", "vision": "없음 — 영상 확인은 검출기 재관측·J6 근거만 사용",
                      "server": {"state": "확인 전", "checked": None, "rtt_s": None, "why": None},
                      "calls_total": 0, "last_cmd_calls": None, "last_call": None}
        self.client = None
        self.recognizer = LE.CommandRecognizer(client=None, deadline=60, max_calls=3)
        self._setup_boxes()
        threading.Thread(target=self._setup_model, name="agent-model", daemon=True).start()

    # ---------------------------------------------------------------- 준비
    def _setup_boxes(self):
        """좌우 = 로봇 뒤에서 바라본 기준 (로봇 +x 방향을 볼 때 왼쪽 = +y). 실물 박스 설정 중심 y (회전축 y 기준) 로 정함."""
        import move_xyz as M
        ax = float(M.XY_OFFSET[1])
        ys = {k: float(b["center_xy_mm"][1]) - ax for k, b in self.gui.boxes.items()}
        left = max(ys, key=lambda k: ys[k])
        right = min(ys, key=lambda k: ys[k])
        self.side_box = {"left": left, "right": right}
        colors = {"blue": ("파란색", "파랑색", "파란", "파랑"), "red": ("빨간색", "빨강색", "빨간", "빨강")}
        LS.set_box_colors({side: colors[k] for side, k in self.side_box.items() if k in colors})

    def _setup_model(self):
        url = os.environ.get("DOFBOT_OLLAMA_URL", "").strip()
        name = os.environ.get("DOFBOT_OLLAMA_MODEL", "qwen3:4b-instruct").strip()
        if not url:
            self.model["text"] = "모델 사용 안 함 (DOFBOT_OLLAMA_URL 미설정) — 명령 해석은 규칙 처리"
            self.model["server"] = {"state": "미설정", "checked": None, "rtt_s": None, "why": None}
            return
        cl = LE.Ollama(url, name)
        self.ping_server(cl)
        try:
            names = cl.tags(timeout=3.0)
        except Exception as e:   # noqa: BLE001
            self.model["text"] = "모델 사용 안 함: 시작 시 서버 응답 없음 ({}) — 규칙 처리".format(type(e).__name__)
            return
        if name not in names:
            self.model["text"] = "모델 '{}' 없음 (서버 모델: {}) — 규칙 처리".format(name, ", ".join(names[:6]) or "없음")
            return
        self.model["text"] = "예열 중: {}".format(name)
        okk, msg = cl.warmup(timeout=90.0)
        if not okk:
            self.model["text"] = "모델 예열 실패 ({}) — 규칙 처리".format(msg[:80])
            return
        self.client = cl
        self.recognizer = LE.CommandRecognizer(client=cl, deadline=60, max_calls=3)
        self.model["text"] = "모델 사용 설정: {} (텍스트 명령 해석 전용, 예열 {} 응답)".format(name, time.strftime("%H:%M:%S"))

    def ping_server(self, cl=None):
        """모델 서버 실제 응답 확인 (모델 목록 요청만, 생성 없음). 결과를 model['server'] 에 기록하고 반환."""
        cl = cl or self.client
        if cl is None:
            return self.model["server"]
        t0 = time.monotonic()
        try:
            cl.tags(timeout=2.0)
            sv = {"state": "응답함", "checked": time.strftime("%H:%M:%S"), "rtt_s": round(time.monotonic() - t0, 3), "why": None}
        except Exception as e:   # noqa: BLE001
            sv = {"state": "응답 없음", "checked": time.strftime("%H:%M:%S"), "rtt_s": None, "why": "{}: {}".format(type(e).__name__, e)[:120]}
        self.model["server"] = sv
        return sv

    # ---------------------------------------------------------------- 상태 (GUI)
    def state(self):
        return {"running": self.running, "messages": self.msgs[-60:], "plan": self.plan_view, "steps": self.steps, "result": self.result,
                "pending": self.pending["question"] if self.pending else None, "model": self.model, "time_limit_s": TIME_LIMIT_S,
                "elapsed": round(time.time() - self.t_start, 1) if self.running and getattr(self, "t_start", None) else None,
                "boxes": {side: self.gui_box_ko(k) for side, k in self.side_box.items()}}

    def gui_box_ko(self, key):
        G = self.G
        return G.BOX_KO.get(key, key)

    def _say(self, role, text, final=False):
        """final: 명령 하나의 마지막 메시지 — 입력 접수부터 걸린 시간과 이 명령의 실제 Ollama 호출 수를 함께 (화면 표시용)."""
        m = {"role": role, "text": text, "time": time.strftime("%H:%M:%S")}
        if final:
            m.update(elapsed_s=round(time.time() - self.t_start, 1), ollama_calls=self.cmd_calls)
        self.msgs.append(m)

    # ---------------------------------------------------------------- 입력
    def submit(self, text):
        """채팅 입력 (명령 또는 되묻기 답). 반환 (ok, msg). 실행은 별도 스레드."""
        G = self.G
        text = (text or "").strip()
        if not text:
            return False, "빈 입력"
        if len(text) > 300:
            return False, "너무 긴 입력 (300자 이하)"
        if self.running:
            return False, "다른 명령 실행 중 — 끝난 뒤 입력 (대기열 없음)"
        gui = self.gui
        if gui.args.fake_detect:
            return False, "--fake-detect 모드에서는 채팅 명령을 쓰지 않음 (실제 관측 필요)"
        if gui.phase != "준비 완료":
            return False, "상태 '{}' — 준비 완료일 때만".format(gui.phase)
        if not gui.job_lock.acquire(False):
            return False, "다른 동작 실행 중 (대기열 없음)"
        if gui.robot.torque.startswith("해제"):
            gui.job_lock.release()
            return False, "토크 해제 상태 — '토크 실행' 후 사용"
        self.running = True
        self.t_start = time.time()
        self.cmd_calls = 0
        self._say("user", text)
        G.info("채팅 명령 접수: {}".format(text))
        threading.Thread(target=self._main, args=(text,), name="agent", daemon=True).start()
        return True, "접수"

    # ---------------------------------------------------------------- 실행 스레드
    def _main(self, text):
        G = self.G
        gui = self.gui
        t0 = time.time()
        self.deadline = t0 + TIME_LIMIT_S
        self.timed_out = False
        log = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "input": text, "mock_arm": gui.args.mock_arm, "events": []}
        self.log = log
        stop_wd = threading.Event()
        threading.Thread(target=self._watchdog, args=(stop_wd,), name="agent-watchdog", daemon=True).start()
        try:
            gui.job = {"name": "채팅 명령 (관측·계획)", "t0": t0, "t": {}, "stage": "관측"}
            gui.update_phase()
            if not gui.robot.torque.startswith("해제"):
                gui.robot.abort.clear()
                gui.robot.abort_reason = ""
            self._handle(text, log)
        except BaseException as e:   # noqa: BLE001
            log["exception"] = traceback.format_exc()
            self._say("agent", "오류로 중단: {}".format(e), final=True)
            G.err("채팅 명령 오류: {}".format(e))
        finally:
            stop_wd.set()
            log["seconds"] = round(time.time() - t0, 2)
            log["timed_out"] = self.timed_out
            self._write_log(log)
            gui.job = None
            if gui.det:
                gui.det.paused = False
            self.running = False
            gui.job_lock.release()
            gui.update_phase()

    def _watchdog(self, stop):
        """제한시간: 넘으면 실행 중인 동작은 기존 정지 (현재 자세 유지, 토크 유지 — 토크 해제 아님) 로 멈춤."""
        G = self.G
        fired = False
        while not stop.wait(0.3):
            if not fired and time.time() > self.deadline:
                fired = True
                self.timed_out = True
                G.warn("채팅 명령 제한시간 {:.0f} s 초과 — 정지".format(TIME_LIMIT_S))
                if self.gui.job is not None and self.gui.job.get("agent_robot_job"):
                    self.gui.stop_all()                # 기존 정지: 현재 자세 유지 (토크 유지)
                    self.gui.robot.abort_reason = "채팅 명령 제한시간 {:.0f} s 초과 — 정지 (그 자세 유지)".format(TIME_LIMIT_S)

    def _left(self):
        return max(0.0, self.deadline - time.time())

    def _event(self, log, event, **kw):
        e = dict(event=event, t=round(time.time() - self.t_start, 2), **kw)
        log["events"].append(e)
        return e

    def _handle(self, text, log):
        G = self.G
        self.steps, self.plan_view, self.result = [], None, None
        self.cur_target = None
        self.done, self.plan_ids, self.todo = set(), set(), []
        pend = self.pending
        self.pending = None
        reply_mode = False
        if pend:                                   # 되묻기 답 (온전한 새 명령이면 새 명령으로)
            try:
                LS.compile_source(text)
            except LS.SourceError:
                reply_mode = True
            except Exception:   # noqa: BLE001
                reply_mode = True
        if not pend:
            self.tracks, self.counter = {}, {}
        obs = self.observe("명령 전 관측")
        self._event(log, "observe", ok=obs.get("ok"), why=obs.get("why"), rows=obs.get("rows_log"))
        if not obs["ok"]:
            self._say("agent", TALK.observe_sentence(obs["why"]), final=True)
            self.result = {"status": "관측 실패", "text": obs["why"]}
            return
        r = self._plan(text, pend, reply_mode, obs, log)
        for attempt in range(2):                   # 계획 검증 실패 시 이유를 붙여 최대 1회 재계획 (다시 관측 후)
            why = self._check_plan(r, obs)
            if not why:
                break
            self._event(log, "plan_invalid", why=why, attempt=attempt)
            if attempt == 1 or self._left() < 10:
                r = LE.result("BLOCKED", "계획 검증 실패: " + why, route=r.get("route"))
                break
            G.warn("계획 검증 실패 ({}) — 다시 관측해 1회 재계획".format(why))
            obs = self.observe("재계획 관측")
            if not obs["ok"]:
                r = LE.result("BLOCKED", "재계획 관측 실패: " + obs["why"], route=r.get("route"))
                break
            r = self._plan(text, pend, reply_mode, obs, log)
        self.plan_view = self._plan_json(r, obs)
        log["plan"] = self.plan_view
        st = r["status"]
        if st == "CLARIFY":
            q = r.get("reason") or "무엇을 어느 박스로 옮길까요?"
            self.pending = {"original": pend["original"] if (pend and reply_mode) else text, "question": q}
            self._say("agent", TALK.plan_sentence(text, r, obs.get("rows", [])), final=True)
            self.result = {"status": "되묻기", "text": q}
            return
        if st in ("REFUSE", "BLOCKED"):
            self._say("agent", TALK.plan_sentence(text, r, obs.get("rows", [])), final=True)
            self.result = {"status": "거부", "text": r.get("reason")}
            return
        if st == "NO_ACTION" or not r.get("actions"):
            self._say("agent", TALK.plan_sentence(text, dict(r, status="NO_ACTION"), obs.get("rows", [])), final=True)
            self.result = {"status": "옮길 대상 없음", "text": "명령 조건에 맞는 물체가 없음"}
            return
        self._say("agent", "계획: " + ", ".join(
            "{} → {}".format(self._short(self._name(a["object_id"])), self.gui_box_ko(self.side_box[a["destination_box"]])) for a in r["actions"]))
        self._execute(r, log)

    def _plan(self, text, pend, reply_mode, obs, log):
        rows = obs["rows"]
        unknown = obs["unknown"]
        if reply_mode:
            r = self.recognizer.reply(pend["original"], text, rows)
            if r["status"] not in ("PLAN_ONLY", "PREVIEW_ONLY"):     # 답이 아니라 모르는 말이 섞인 새 명령일 수 있음
                r2 = self.recognizer.analyze(text, rows, deadline=max(1.0, min(60.0, self._left() - 5)))
                r = r2 if r2["status"] in ("PLAN_ONLY", "PREVIEW_ONLY") else dict(r, llm_calls=r2["llm_calls"], receipts=r2["receipts"])
        else:
            if self.client is not None:            # 표시·기록용 서버 응답 확인 (처리 경로는 바꾸지 않음)
                self._event(log, "server_check", **self.ping_server())
            r = self.recognizer.analyze(text, rows, deadline=max(1.0, min(60.0, self._left() - 5)))
        calls = int(r.get("llm_calls") or 0)
        self.model["last_cmd_calls"] = calls
        self.model["calls_total"] += calls
        self.cmd_calls += calls
        if r.get("receipts"):
            x = r["receipts"][-1]
            self.model["last_call"] = {"time": time.strftime("%H:%M:%S"), "seconds": x.get("seconds"), "accepted": bool(x.get("accepted")),
                                       "error": x.get("error") or x.get("validation_error")}
        p = (r.get("trace") or {}).get("plan")
        if unknown and p and r["status"] in ("PLAN_ONLY", "PREVIEW_ONLY", "NO_ACTION"):
            sels = []
            for key in ("then_steps", "else_steps"):
                for m in p.get(key) or []:
                    sels += m["targets"]
            if p.get("guard"):
                sels.append(p["guard"])
            if any(s_["kind"] == "ANY" or s_["quality"] == "DEFECT" or s_["kind"] in [u["guess"] for u in unknown] for s_ in sels):
                r = LE.result("CLARIFY", "종류를 판별하지 못한 불량품이 {}개 있습니다 ({}). 물체 위치를 바꾸거나 조명을 확인한 뒤 다시 명령해 주세요.".format(
                    len(unknown), ", ".join(u["why"] for u in unknown)), route=r.get("route"))
        self._event(log, "plan", status=r["status"], reason=r.get("reason"), route=r.get("route"), llm_calls=r.get("llm_calls"),
                    receipts=[{k: v for k, v in x.items() if k != "raw"} for x in r.get("receipts", [])],
                    plan=(r.get("trace") or {}).get("plan"), actions=r.get("actions"),
                    words=(r.get("trace") or {}).get("words"), rewritten=(r.get("trace") or {}).get("rewritten"))
        for w, m in (r.get("trace") or {}).get("words") or []:
            self.G.info("모르는 말 풀이 (Ollama): '{}' -> {}".format(w, m))
        return r

    def _check_plan(self, r, obs):
        """코드 검증: 형식, 존재하는 ID, 목적지, 중복 대상, 순서, 단계 수. 반환 오류 문자열 또는 None."""
        if r.get("status") not in ("PLAN_ONLY", "PREVIEW_ONLY"):
            return None
        acts = r.get("actions")
        if type(acts) != list or not acts:
            return "단계 없음"
        if len(acts) > LE.MAX_ROWS:
            return "단계 수 초과"
        ids = {x["object_id"]: x for x in obs["rows"]}
        seen = set()
        last = 0
        for a in acts:
            if set(a) != {"step", "object_id", "kind", "quality", "destination_box"}:
                return "단계 형식 오류"
            if a["object_id"] not in ids:
                return "관측에 없는 ID {}".format(a["object_id"])
            if a["object_id"] in seen:
                return "중복 대상 {}".format(a["object_id"])
            if a["destination_box"] not in self.side_box:
                return "목적지 오류 {}".format(a["destination_box"])
            if a["kind"] != ids[a["object_id"]]["identity"] or a["quality"] != ids[a["object_id"]]["quality"]:
                return "종류·품질 불일치 {}".format(a["object_id"])
            if type(a["step"]) != int or a["step"] < last:
                return "순서 오류"
            if self.tracks[a["object_id"]].get("xy") is None:
                return "위치 계산 안 된 대상 {}".format(a["object_id"])
            last = a["step"]
            seen.add(a["object_id"])
        return None

    def _plan_json(self, r, obs):
        steps = [{"order": i + 1, "clause": a["step"], "object_id": a["object_id"], "kind": a["kind"], "quality": a["quality"],
                  "destination": a["destination_box"], "box": self.side_box.get(a["destination_box"])} for i, a in enumerate(r.get("actions") or [])]
        status = {"PLAN_ONLY": "EXECUTE", "PREVIEW_ONLY": "EXECUTE", "CLARIFY": "CLARIFY", "NO_ACTION": "NO_ACTION"}.get(r["status"], "REFUSE")
        return {"status": status, "steps": steps, "message": r.get("reason") or "", "route": r.get("route"),
                "route_ko": ROUTE_KO.get(r.get("route"), r.get("route")), "llm_calls": r.get("llm_calls", 0),
                "llm_call_seconds": [x.get("seconds") for x in r.get("receipts") or []], "server": dict(self.model["server"]),
                "semantic_plan": (r.get("trace") or {}).get("plan"), "condition_branch": r.get("branch"),
                "observed": [{k: x[k] for k in ("object_id", "identity", "quality") if k in x} for x in obs.get("rows", [])]}

    # ---------------------------------------------------------------- 관측
    def _look_check(self, purpose, settle):
        """현재 자세가 LOOK 인지 (J1~J5, 허용 G.LOOK_TOL_DEG 그대로). settle=True 면 벗어났을 때 LOOK_SETTLE_S 간격으로
        최대 LOOK_SETTLE_READS 회까지 다시 읽기만 함 (이동 명령 없음). 매 판정을 LOOK_LOG 에 기록. 반환 dict(ok, dj, reads, why)."""
        G = self.G
        tol = float(G.LOOK_TOL_DEG)
        reads = []
        t0 = time.monotonic()
        why = None
        for k in range(LOOK_SETTLE_READS if settle else 1):
            if k:
                time.sleep(LOOK_SETTLE_S)
            try:
                cur = self.gui.robot.read("before")
            except BaseException as e:   # noqa: BLE001  read_now 는 읽기 실패 시 SystemExit
                why = "각도 읽기 실패: {}".format(e)
                break
            dj = [round(a - b, 2) for a, b in zip(cur[:5], self.gui.look_ref[:5])]
            reads.append({"t": round(time.monotonic() - t0, 2), "dj": dj})
            if max(abs(v) for v in dj) <= tol:
                break
        okk = bool(reads) and why is None and max(abs(v) for v in reads[-1]["dj"]) <= tol
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "purpose": purpose, "settle": settle, "tol_deg": tol, "ok": okk,
               "reads": reads, "why": why, "input": (getattr(self, "log", None) or {}).get("input"),
               "object_id": getattr(self, "cur_target", None)}
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            with open(LOOK_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:   # noqa: BLE001
            pass
        return {"ok": okk, "dj": reads[-1]["dj"] if reads else None, "reads": reads, "why": why}

    def observe(self, purpose, settle=False):
        """LOOK 에서 현재 화면 검출 -> 물체 목록 (ID 추적). 위치·구역은 기존 함수. 반환 dict(ok, rows, unknown, why).
        settle=True (옮긴 뒤 확인): LOOK 판정 전에 안정화 다시 읽기. LOOK 을 벗어나면 look_error=True 로 구분."""
        G = self.G
        import pick_cube as PC
        import pick_cup as PCU
        import pick_place as PP
        import zone_cal as ZC
        gui = self.gui
        if gui.job is not None:
            gui.job["stage"] = purpose
        lk = self._look_check(purpose, settle)
        if not lk["ok"]:
            if lk["why"]:
                return {"ok": False, "why": lk["why"], "look": lk}
            return {"ok": False, "look_error": True, "look": lk,
                    "why": "LOOK 자세가 아님 (J1~J5 차이 {}, 허용 {}°{}) — 'LOOK 복귀' 후 다시 명령해 주세요".format(
                        lk["dj"], G.LOOK_TOL_DEG, ", {}회 읽기 {} s".format(len(lk["reads"]), lk["reads"][-1]["t"]) if settle else "")}
        res = gui.det.fresh(time.monotonic(), 3.0)
        gui.det.paused = False
        if res.get("error"):
            return {"ok": False, "why": res["error"]}
        stem = os.path.join(G.LOG_DIR, "agent_" + time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(G.LOG_DIR, exist_ok=True)
        try:
            open(stem + ".jpg", "wb").write(res["jpg"])
            if res.get("ann"):
                open(stem + "_det.jpg", "wb").write(res["ann"])
        except Exception:   # noqa: BLE001
            pass
        seen = []
        unknown = []
        for d in res["dets"]:
            c = d["class_name"]
            o = {"det_class": c, "confidence": float(d["confidence"]), "bbox": [float(v) for v in d["bbox_xyxy"]], "cause": None}
            if c == "defect":
                k = gui.det.defect_kind(res["img"], d["bbox_xyxy"])
                o["defect_kind"] = {x: k.get(x) for x in ("ok", "kind", "grasp_class", "first", "gap", "why")}
                if k.get("ok"):
                    o.update(identity=k["grasp_class"], quality="DEFECT", cause=DK_CAUSE.get(k["kind"]))
                else:
                    o.update(identity="UNKNOWN", quality="DEFECT", why=k.get("why") or "판별 보류")
            elif c in G.CLASS_KO:
                o.update(identity=c, quality="NORMAL")
            else:
                continue
            o["xy"] = None
            if o["identity"] != "UNKNOWN":
                try:
                    if o["identity"] == "paper_cup":
                        xy, _sel, why = PCU.reference_from_bbox(gui.H, d["bbox_xyxy"])
                        o["xy"], o["xy_why"] = (list(xy) if xy else None), why
                    else:
                        pos = PP.position_from_detection(PC.PROFILES[o["identity"]], d, gui.H, gui.C)
                        o["xy"] = [round(float(v), 1) for v in pos["center_mm"]] if "center_mm" in pos else None
                        o["xy_why"] = pos.get("error")
                except Exception as e:   # noqa: BLE001
                    o["xy_why"] = "위치 계산 오류: {}".format(e)
            with gui.zlock:
                m = ZC.match_zone(d["bbox_xyxy"], gui.zcal)
            o["zone"] = m.get("zone")
            seen.append(o)
        self._assign(seen)
        rows = []
        for tid, t in sorted(self.tracks.items(), key=lambda kv: -kv[1]["confidence"]):
            if not t["present"]:
                continue
            if t["identity"] == "UNKNOWN":
                unknown.append({"object_id": tid, "why": t.get("why", "판별 보류"), "guess": None})
                continue
            row = {"object_id": tid, "identity": t["identity"], "quality": t["quality"]}
            if t.get("cause"):
                row["cause"] = t["cause"]
            if t.get("xy"):                        # 방향을 맡긴 명령 ('알아서', '아무데나') 에서 쓸 가까운 박스
                row["xy"] = list(t["xy"])              # '제일 왼쪽에 있는 것' 같은 위치 표현
                row["side"] = "left" if float(t["xy"][1]) > AXIS_Y_MM else "right"
            rows.append(row)
        rows_log = [{"object_id": k, "identity": t["identity"], "quality": t["quality"], "cause": t.get("cause"), "xy": t.get("xy"),
                     "zone": t.get("zone"), "conf": round(t["confidence"], 2), "det_class": t["det_class"], "present": t["present"]}
                    for k, t in self.tracks.items()]
        G.info("관측 ({}): {}".format(purpose, ", ".join("{} {}{}{}".format(
            x["object_id"], G.CLASS_KO.get(x["identity"], x["identity"]), "(불량)" if x["quality"] == "DEFECT" else "",
            " {}".format(x["xy"]) if x["xy"] else "") for x in rows_log if x["present"]) or "물체 없음"))
        return {"ok": True, "rows": rows, "unknown": unknown, "rows_log": rows_log, "image": os.path.basename(stem + ".jpg"), "t": time.time()}

    def _assign(self, seen):
        """새 관측을 기존 ID 에 연결: 같은 종류·품질·검출 클래스, 위치 차이 TRACK_R_MM 안, 가까운 순 (검출 순번 무관)."""
        for t in self.tracks.values():
            t["present"] = False
        pairs = []
        for i, o in enumerate(seen):
            for tid, t in self.tracks.items():
                if tid in self.done:               # 이미 박스로 옮긴 물체: 그 자리에 새로 놓인 물체와 잇지 않음
                    continue
                if t["identity"] == o["identity"] and t["quality"] == o["quality"] and t["det_class"] == o["det_class"] \
                        and o.get("xy") and t.get("xy"):
                    d = _dist(o["xy"], t["xy"])
                    if d <= TRACK_R_MM:
                        pairs.append((d, i, tid))
        used_o, used_t = set(), set()
        for d, i, tid in sorted(pairs):
            if i in used_o or tid in used_t:
                continue
            used_o.add(i)
            used_t.add(tid)
            self.tracks[tid].update(seen[i], present=True, seen=time.time())
        self.new_ids = []
        for i, o in enumerate(seen):
            if i in used_o:
                continue
            k = o["identity"] if o["identity"] != "UNKNOWN" else "defect"
            self.counter[k] = self.counter.get(k, 0) + 1
            tid = "{}-{}".format(k, self.counter[k])
            self.tracks[tid] = dict(o, present=True, seen=time.time())
            self.new_ids.append(tid)

    def _relink(self, tid, ref_xy):
        """대상 ID 가 안 보일 때, 이번 관측에서 새로 생긴 같은 종류·품질 물체가 하나뿐이고 ref_xy 에서 MOVED_MAX_MM 안이면
        같은 물체가 밀려난 것으로 보고 원래 ID 로 합침. 반환 합쳤는지."""
        t = self.tracks[tid]
        c = [k for k in self.new_ids if k != tid and self.tracks[k]["identity"] == t["identity"] and self.tracks[k]["quality"] == t["quality"]
             and self.tracks[k].get("xy") and ref_xy and _dist(self.tracks[k]["xy"], ref_xy) <= MOVED_MAX_MM]
        if len(c) != 1:
            return False
        t.update({x: y for x, y in self.tracks[c[0]].items()}, present=True)
        del self.tracks[c[0]]
        self.new_ids.remove(c[0])
        return True

    def _same_group(self, a, b):
        a, b = self.tracks[a], self.tracks[b]
        return all(a.get(k) == b.get(k) for k in ("identity", "quality", "cause"))

    def _find_moved(self, tid):
        """2026-12-07 사용자 지시: 앞 물체를 옮기는 동안 자리가 바뀐 대상을 최신 검출에서 다시 찾음 (거리 제한 없음).
        후보 = 계획 뒤에 새로 생긴 같은 종류·품질·결함 원인의 물체. 안 보이는 대상 수보다 후보가 많으면 (새 물체를 더 놓은 경우) 고르지 않음.
        반환 (찾았는지, 사유)."""
        t = self.tracks[tid]
        if t["present"]:
            return True, None
        c = [k for k, v in self.tracks.items() if v["present"] and v.get("xy") and k not in self.plan_ids and k not in self.done
             and self._same_group(k, tid)]
        lost = [k for k in self.todo if k != tid and not self.tracks[k]["present"] and self._same_group(k, tid)]
        if not c:
            return False, "작업대에서 보이지 않음"
        if len(c) > 1 + len(lost):
            return False, "같은 종류의 새 물체가 {}개라 어느 것인지 알 수 없음".format(len(c))
        k = min(c, key=lambda x: _dist(self.tracks[x]["xy"], t["xy"]))
        old = t["xy"]
        t.update(self.tracks.pop(k), present=True)
        if k in self.new_ids:
            self.new_ids.remove(k)
        self.G.info("{} 자리가 바뀜 {} -> {} — 새 위치로 실행".format(self._name(tid), old, t["xy"]))
        return True, None

    def _refind(self, tid, log, force=False):
        """다음 대상을 최신 검출에서 확인. 안 보이면 (force: 무조건) LOOK 에서 다시 검출 (이동 명령 없음). 반환 (찾았는지, 사유)."""
        found, why = (False, None) if force else self._find_moved(tid)
        for k in range(REFIND_TRIES):
            if found or self.timed_out or self._left() <= 0 or self.gui.robot.abort.is_set():
                break
            if k:
                time.sleep(REFIND_WAIT_S)
            obs = self.observe("다음 대상 다시 검출", settle=True)
            found, why = self._find_moved(tid) if obs["ok"] else (False, obs["why"])
            self._event(log, "refind", object_id=tid, ok=found, why=why, rows=obs.get("rows_log"))
        return found, why

    def _give_to_waiting(self, tid, prev_xy, j6):
        """방금 옮긴 tid 자리·근처에서 같은 종류가 보이는데 차례를 기다리던 같은 종류 대상이 사라졌으면, 사람이 옮긴 그 대상으로 볼지 판단.
        J6 '빈 집게' 면 파지 실패로 두고, '물체에 막힘' 이거나 TRACK_R_MM 넘게 떨어진 자리면 기다리던 대상에 연결. 반환 연결했는지."""
        t = self.tracks[tid]
        lost = [k for k in self.todo if not self.tracks[k]["present"] and self._same_group(k, tid)]
        res = (j6 or {}).get("result")
        if not lost or res == "empty":
            return False
        if t["present"]:
            if not t.get("xy") or not prev_xy or (res != "held" and _dist(t["xy"], prev_xy) < TRACK_R_MM):
                return False
            self.tracks[lost[0]].update({k: v for k, v in t.items()}, present=True)
            t["present"] = False
            return True
        c = [k for k in self.new_ids if self._same_group(k, tid)]
        return 0 < len(c) <= len(lost)             # 새로 보이는 것은 기다리던 대상 몫 (차례가 되면 _find_moved 가 연결)

    def _name(self, tid):
        G = self.G
        t = self.tracks.get(tid, {})
        n = G.CLASS_KO.get(t.get("identity"), t.get("identity"))
        if t.get("quality") == "DEFECT":
            n = "불량 {}{}".format(n, "({})".format(CAUSE_KO[t["cause"]]) if t.get("cause") in CAUSE_KO else "")
        return "{}({})".format(n, tid)

    # ---------------------------------------------------------------- 실행 대상 선택 (vla_gui._detect 에서 호출, 실행 스레드)
    def choose_candidate(self, j, rec, cands, res):
        """기존 작업의 새 화면 검출 후보 중 이 명령의 대상 ID 에 해당하는 것. 없으면 None (작업 중단 사유 기록)."""
        import pick_cube as PC
        import pick_cup as PCU
        import pick_place as PP
        gui = self.gui
        tg = j["agent_target"]
        tid = tg["object_id"]
        t = self.tracks[tid]

        def xy_of(d, ident):
            try:
                if ident == "paper_cup":
                    xy, _s, _w = PCU.reference_from_bbox(gui.H, d["bbox_xyxy"])
                    return list(xy) if xy else None
                pos = PP.position_from_detection(PC.PROFILES[ident], d, gui.H, gui.C)
                return pos.get("center_mm")
            except Exception:   # noqa: BLE001
                return None
        cx = [xy_of(c, t["identity"]) for c in cands]
        # 같은 검출 클래스의 다른 추적 물체와 함께 가까운 순으로 연결 (검출 순번이 바뀌어도 ID 유지)
        group = {k: v for k, v in self.tracks.items() if v["det_class"] == t["det_class"] and v.get("xy") and
                 (v["present"] or k == tid) and k not in self.done}
        pairs = sorted((_dist(cx[i], v["xy"]), i, k) for i in range(len(cands)) if cx[i] for k, v in group.items())
        used_c, used_t, got = set(), set(), {}
        for d, i, k in pairs:
            if i in used_c or k in used_t or d > TRACK_R_MM:
                continue
            used_c.add(i)
            used_t.add(k)
            got[k] = (i, d)
        info = {"object_id": tid, "candidates": [{"bbox": [round(v) for v in c["bbox_xyxy"]], "xy": cx[i]} for i, c in enumerate(cands)]}
        if tid in got:
            i, d = got[tid]
            info.update(chosen=i, dist_mm=round(d, 1), how="같은 위치 (추적)")
        else:
            free = [i for i in range(len(cands)) if i not in used_c and cx[i] and _dist(cx[i], t["xy"]) <= MOVED_MAX_MM]
            if len(free) == 1:
                i = free[0]
                info.update(chosen=i, dist_mm=round(_dist(cx[i], t["xy"]), 1), how="대상이 움직임 — 새 위치로 재계획 (같은 종류 후보 하나)")
            else:
                info.update(chosen=None, why="대상 {} 을 다시 찾지 못함 (후보 {}개, 연결 가능 {}개)".format(tid, len(cands), len(free)))
                rec["agent_match"] = info
                gui._stop(rec, "대상 재확인", info["why"])
                return None
        rec["agent_match"] = info
        c = cands[info["chosen"]]
        t["xy"] = list(cx[info["chosen"]])
        t["bbox"] = [float(v) for v in c["bbox_xyxy"]]
        G = self.G
        G.info("채팅 대상 {} — {} (위치 {}, 차이 {} mm)".format(self._name(tid), info["how"], t["xy"], info["dist_mm"]))
        return c

    # ---------------------------------------------------------------- 실행
    def _execute(self, r, log):
        G = self.G
        gui = self.gui
        acts = list(r["actions"])                  # 실행 중 뒤에 덧붙을 수 있음 (_more)
        self.more = {"plan": (r.get("trace") or {}).get("plan"), "branch": r.get("branch") or "then_steps", "tried": {a["object_id"] for a in acts}, "n": 0}
        self.done = set()
        self.plan_ids = set(self.tracks)
        self.xy0 = {k: list(v["xy"]) for k, v in self.tracks.items() if v.get("xy")}      # 처음 관측 위치
        self.steps = [{"n": i + 1, "object_id": a["object_id"], "name": self._name(a["object_id"]),
                       "box": self.gui_box_ko(self.side_box[a["destination_box"]]), "status": "대기", "note": ""} for i, a in enumerate(acts)]
        results = []
        ended = None
        for i, a in enumerate(acts):
            step = self.steps[i]
            if ended:
                step.update(status="실행 안 함", note=ended)
                continue
            if self.timed_out or self._left() <= 0:
                ended = "제한시간 초과"
                step.update(status="실행 안 함", note=ended)
                continue
            if gui.robot.abort.is_set():
                ended = gui.robot.abort_reason or "정지"
                step.update(status="실행 안 함", note=ended)
                continue
            box = self.side_box[a["destination_box"]]
            self.todo = [x["object_id"] for x in acts[i + 1:]]
            if i:                                  # 앞 물체를 옮기는 동안 자리가 바뀌었을 수 있음: 최신 검출로 대상 확인
                step.update(status="대상 확인", note="다시 검출")
                found, why = self._refind(a["object_id"], log)
                if not found and not (self.timed_out or gui.robot.abort.is_set()):
                    why = "다시 검출했지만 찾지 못함: {}".format(why)
                    step.update(status="실패", note=why)
                    results.append({"object_id": a["object_id"], "name": self._name(a["object_id"]), "box": box, "attempts": [],
                                    "status": "실패", "why": why})
                    if i == len(acts) - 1:
                        self._more(acts, log)
                    continue
                if not found:
                    ended = "제한시간 초과" if self.timed_out else (gui.robot.abort_reason or "정지")
                    step.update(status="실행 안 함", note=ended)
                    continue
            out = self._do_one(a, box, step, log)
            results.append(out)
            if out.get("end_all"):
                ended = out["end_all"]
            elif i == len(acts) - 1:               # 계획한 것을 다 했으면: 새로 보이는 해당 물체가 있는지
                self._more(acts, log)
        self.result = self._report(results, ended)
        log["result"] = self.result
        self._say("agent", TALK.result_sentence(results, [x["name"] for x in self.steps if x["status"] == "실행 안 함"], G.BOX_KO, ended), final=True)      # 채팅은 짧게, 자세한 근거는 실행 로그·기록 파일
        G.ok("채팅 명령 결과: {}".format(self.result["text"])) if self.result["status"] == "완료" else G.warn("채팅 명령 결과: {}".format(self.result["text"]))

    def _more(self, acts, log):
        """2026-12-08 사용자 지시: 처음 화면에서 가려져 있던 물체. 여러 개를 뜻하는 명령 ('전부', '불량품', '정상품', '나머지', '큐브 전부') 이면
        마지막 화면에 새로 보이는 해당 물체를 실행 목록 (acts, self.steps) 뒤에 덧붙임. 이름만 말한 명령 ('건전지를') 은 처음 본 것만."""
        G, mo = self.G, self.more
        plan = mo["plan"]
        if not plan or mo["n"] >= MORE_MAX or self.timed_out or self._left() < MORE_LEFT_S or self.gui.robot.abort.is_set():
            return
        steps = plan[mo["branch"]]
        if not any(_is_group(t) for m in steps for t in m["targets"]):
            return

        def fresh_ids():
            return [k for k, t in self.tracks.items() if t["present"] and t["identity"] != "UNKNOWN" and t.get("xy")
                    and k not in self.plan_ids and k not in self.done and k not in mo["tried"]]
        if not fresh_ids():
            return
        obs = self.observe("새로 보인 물체 확인", settle=True)          # 한 번 더 봐서 잠깐 잡힌 검출·손은 거름
        self._event(log, "more_observe", ok=obs.get("ok"), why=obs.get("why"), rows=obs.get("rows_log"))
        if not obs["ok"]:
            return
        rows = {x["object_id"]: x for x in obs["rows"]}
        for tid in fresh_ids():
            k, m = _step_for(steps, rows.get(tid))
            if m is None or mo["n"] >= MORE_MAX:
                continue
            side = m["box"] if m["box"] != "auto" else rows[tid].get("side") or "left"
            mo["n"] += 1
            mo["tried"].add(tid)
            a = {"step": k + 1, "object_id": tid, "kind": rows[tid]["identity"], "quality": rows[tid]["quality"], "destination_box": side, "more": True}
            acts.append(a)
            self.steps.append({"n": len(acts), "object_id": tid, "name": self._name(tid), "box": self.gui_box_ko(self.side_box[side]), "status": "대기",
                               "note": "나중에 보임"})
            self._event(log, "more", object_id=tid, box=side)
            G.info("새로 보인 물체도 명령에 해당 — 이어서 옮김: {} → {}".format(self._name(tid), self.gui_box_ko(self.side_box[side])))

    def _do_one(self, a, box, step, log):
        """대상 하나: 실행 -> 확인 -> 파지 실패면 재관측·재계획 (최초 외 최대 MAX_RETRY 회)."""
        G = self.G
        tid = a["object_id"]
        t = self.tracks[tid]
        out = {"object_id": tid, "name": self._name(tid), "box": box, "attempts": [], "status": None}
        prev_xy = None
        self.cur_target = tid
        for att in range(1 + MAX_RETRY):
            if self.timed_out or self._left() <= 0:
                out.update(status="실패", why="제한시간 초과", end_all="제한시간 초과")
                break
            if att and t.get("xy") and prev_xy and _dist(t["xy"], prev_xy) < SAME_SPOT_MM:
                out.update(status="파지 실패", why="물체가 같은 자리 ({} mm 이내) — 같은 좌표 재시도는 하지 않음 (보정 확인 필요)".format(SAME_SPOT_MM))
                break
            step.update(status="실행 중", note="시도 {}".format(att + 1))
            prev_xy = list(t["xy"]) if t.get("xy") else None
            rec, path = self._run_job(t, box, att)
            ev = self._outcome(rec)
            if ev["kind"] == "no_motion" and (rec.get("stop") or {}).get("stage") in ("검출", "대상 재확인") \
                    and not self.timed_out and not self.gui.robot.abort.is_set():
                # 확인 관측과 실행 검출 사이에 움직인 경우: 로봇은 아직 안 움직임 -> 다시 검출해 한 번 더
                self._event(log, "execute", object_id=tid, box=box, **dict(ev, attempt=att + 1, rec_file=path, target_xy=prev_xy))
                if self._refind(tid, log, force=True)[0]:
                    prev_xy = list(t["xy"]) if t.get("xy") else None
                    rec, path = self._run_job(t, box, att)
                    ev = self._outcome(rec)
            ev.update(attempt=att + 1, rec_file=path, target_xy=prev_xy)
            out["attempts"].append(ev)
            self._event(log, "execute", object_id=tid, box=box, **ev)
            # 처음 화면과 달라진 물체 (자리 바뀜, 또는 파지 실패로 밀려 새 위치에서 다시 집음)
            changed = att > 0 or bool(t.get("xy") and self.xy0.get(tid) and _dist(t["xy"], self.xy0[tid]) >= CHANGED_MM)
            if ev["kind"] == "abort":
                if self.timed_out:
                    ev["why"] = "제한시간 {:.0f} s 초과 — 정지 (그 자세 유지, 토크 유지)".format(TIME_LIMIT_S)
                out.update(status="중단", why=ev["why"], end_all=ev["why"])
                break
            if ev["kind"] in ("comm", "motion_stop"):
                out.update(status="실패", why=ev["why"], end_all="로봇 상태 확인 필요 ({})".format(ev["why"]))
                break
            if ev["kind"] == "no_motion":
                out.update(status="실패", why=ev["why"])
                break
            # 동작 함수 완료 (LOOK 복귀) -> 실제 확인: 다시 관측
            obs = self.observe("옮긴 뒤 확인 관측", settle=True)
            self._event(log, "verify_observe", ok=obs.get("ok"), why=obs.get("why"), rows=obs.get("rows_log"),
                        look_reads=(obs.get("look") or {}).get("reads"))
            if not obs["ok"] and obs.get("look_error"):
                # 동작 함수는 LOOK 복귀까지 끝남. 확인만 못 함 -> 파지 실패로 보지 않고 재시도 (다시 집기) 하지 않음
                out.update(status=LOOK_UNCERTAIN, look_uncertain=True,
                           why="LOOK 복귀 뒤 J1~J5 차이 {} (허용 {}°, {}회 읽기) · 파지 근거: {} · 파지 실패로 보지 않음 (다시 집지 않음)".format(
                               obs["look"]["dj"], G.LOOK_TOL_DEG, len(obs["look"]["reads"]), (ev.get("j6") or {}).get("text")),
                           end_all="LOOK 오차로 결과 확인 불가 — 'LOOK 복귀' 후 다시 명령해 주세요")
                break
            if not obs["ok"]:
                out.update(status="확인 불가", why="확인 관측 실패: {}".format(obs["why"]), end_all="관측 실패")
                break
            if self._give_to_waiting(tid, prev_xy, ev.get("j6")):
                G.info("{} 은 옮긴 것으로 보고, 보이는 같은 종류 물체는 다음 차례 대상으로 봄".format(self._name(tid)))
            elif not t["present"] and self._relink(tid, prev_xy):
                G.warn("{} 이 다른 자리에서 다시 보임 (밀리거나 떨어짐) — 같은 물체로 연결".format(self._name(tid)))
            still = t["present"]
            ver = {"on_table_after": still, "j6": ev.get("j6"), "box_check": "확인 불가 — 박스는 LOOK 카메라 시야 밖"}
            ev["verify"] = ver
            if not still:
                self.done.add(tid)
                out.update(status="완료", recovered=changed or bool(a.get("more")), why="작업대에서 사라짐 · 파지 근거: {}{}".format(
                    ev["j6"]["text"], " · 시도 {}회 (파지 실패 뒤 다시 관측한 새 위치로 재시도)".format(att + 1) if att else ""), verify=ver)
                break
            moved = prev_xy and t.get("xy") and _dist(t["xy"], prev_xy) >= SAME_SPOT_MM
            G.warn("파지 실패로 판단 — {} 이 작업대에 남아 있음 (위치 {}, 이전 {})".format(self._name(tid), t.get("xy"), prev_xy))
            if att >= MAX_RETRY:
                out.update(status="파지 실패", why="재시도 {}회 후에도 작업대에 남아 있음".format(MAX_RETRY), verify=ver)
                break
            if not moved:
                out.update(status="파지 실패", why="물체가 같은 자리 — 같은 좌표 재시도는 하지 않음 (보정 확인 필요)", verify=ver)
                break
            step.update(note="파지 실패 — 새 위치로 재시도")
        step.update(status=out["status"], note=out.get("why", ""))
        return out

    def _run_job(self, t, box, att):
        """기존 작업 함수 한 번 (GUI 버튼과 같은 _job_cycle). 작업 잠금은 명령 전체 동안 이 실행부가 잡고 있음. 반환 (rec, 기록 경로)."""
        G = self.G
        import smooth_move as SM
        import place_box as PB
        import speed_profile as SPF
        gui = self.gui
        obj = "defect" if t["quality"] == "DEFECT" else t["identity"]
        tid = [k for k, v in self.tracks.items() if v is t][0]
        name = "채팅: {} → {}{}".format(self._name(tid), G.BOX_KO[box], " (재시도 {})".format(att) if att else "")
        j = {"name": name, "t0": time.time(), "t": {}, "stage": "접수", "cal_zone": None, "agent_robot_job": True,
             "agent_target": {"object_id": tid, "identity": t["identity"], "quality": t["quality"], "xy": t.get("xy")}}
        gui.job = j
        gui.update_phase()
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "integration/vla_gui.py (채팅 명령)", "kind": "defect" if obj == "defect" else "run",
               "object": obj, "box_name": box, "mock_arm": gui.args.mock_arm, "fake_detect": gui.args.fake_detect, "h_file": gui.h_file,
               "agent": {"input": self.log.get("input"), "object_id": tid, "attempt": att + 1}}
        mode = gui.speed_mode
        j["speed_mode"] = rec["speed_mode"] = mode
        SPF.apply_globals(mode, SM, PB)
        G.info("채팅 실행: {}".format(name))
        try:
            gui._job_cycle(j, rec, obj, box)
        except BaseException as e:   # noqa: BLE001
            rec["stop"] = {"stage": j.get("stage"), "why": "예외: {}".format(e)}
            rec["traceback"] = traceback.format_exc()
            G.err("[중단] {} — {}: {}".format(name, j.get("stage"), e))
        finally:
            rec["timing_s"] = j["t"]
            gui.last_timing = dict(j["t"], name=name, result="중단" if rec.get("stop") else "완료")
            path = gui._save(rec)
            gui.selection = None
            gui.job = {"name": "채팅 명령 (확인)", "t0": time.time(), "t": {}, "stage": "확인"}
            if gui.det:
                gui.det.paused = False
        if rec.get("defect_kind", {}).get("grasp_class") and rec["defect_kind"]["grasp_class"] != t["identity"]:
            rec["agent_identity_changed"] = [t["identity"], rec["defect_kind"]["grasp_class"]]
        return rec, path

    def _outcome(self, rec):
        """작업 결과 분류: abort (정지·제한시간), comm (통신·도착 등 동작 중 실패), motion_stop (움직인 뒤 중단), no_motion (움직이기 전 중단), done."""
        stop = rec.get("stop")
        j6 = self._j6_evidence(rec)
        if not stop:
            return {"kind": "done", "why": "LOOK 복귀까지 실행", "j6": j6}
        why = "{}: {}".format(stop.get("stage"), stop.get("why"))
        moved = bool(rec.get("pick_run"))
        if any(k in why for k in ("정지 버튼", "토크 해제", "제한시간")):
            return {"kind": "abort", "why": why, "j6": j6, "moved": moved}
        if any(k in why for k in ("전송 실패", "읽기 실패", "도착 차이", "추종 차이", "예외")):
            return {"kind": "comm", "why": why, "j6": j6, "moved": moved}
        if moved or rec.get("holding_possible"):
            return {"kind": "motion_stop", "why": why, "j6": j6, "moved": moved}
        return {"kind": "no_motion", "why": why, "j6": j6, "moved": False}

    def _j6_evidence(self, rec):
        """J6 근거 (물체별): 잡은 물체가 닫힌 집게 폭보다 두꺼운 클래스만. 종이컵 등은 근거 없음."""
        import pick_cube as PC
        import place_box as PB
        cls = (rec.get("defect_kind") or {}).get("grasp_class") or rec.get("object")
        rd = rec.get("pick_close_j6_read")
        cmd = None
        for s_ in rec.get("pick_plan") or []:
            if s_.get("kind") == "grip" and s_["cmd"][5] > 100:
                cmd = float(s_["cmd"][5])
                break
        pf = PC.PROFILES.get(cls)
        if rd is None or cmd is None or pf is None or cls == "paper_cup":
            return {"text": "J6 근거 없음 ({})".format("종이컵 얇은 벽 — 집게 읽기로 판단 불가" if cls == "paper_cup" else "읽기 없음"),
                    "read": rd, "cmd": cmd, "result": "unknown"}
        width = 2.0 * float(pf["half"])
        gap = PB.gap_at_j6(cmd)
        if width < gap + 5.0:
            return {"text": "J6 근거 없음 (물체 {:.0f} mm 가 닫힌 집게 {:.0f} mm 와 비슷)".format(width, gap), "read": rd, "cmd": cmd, "result": "unknown"}
        diff = cmd - float(rd)
        if diff >= J6_HOLD_MIN:
            res = ("held", "닫기 {:.0f} -> 읽기 {:.1f} (물체에 막혀 {:.1f}도 덜 닫힘)".format(cmd, rd, diff))
        elif diff <= J6_EMPTY_TOL:
            res = ("empty", "닫기 {:.0f} -> 읽기 {:.1f} (끝까지 닫힘 — 빈 집게 의심)".format(cmd, rd))
        else:
            res = ("unclear", "닫기 {:.0f} -> 읽기 {:.1f} (애매)".format(cmd, rd))
        return {"text": res[1], "read": rd, "cmd": cmd, "result": res[0]}

    @staticmethod
    def _short(name):
        """'불량 나무큐브(얼룩)(wood_cube-2)' -> '불량 나무큐브(얼룩)' (채팅 표시용)."""
        return name.rsplit("(", 1)[0] if name.endswith(")") else name

    def _report(self, results, ended):
        G = self.G
        okk = [r for r in results if r.get("status") == "완료"]
        unsure = [r for r in results if r.get("look_uncertain")]
        bad = [r for r in results if r.get("status") != "완료"]
        parts = []
        for r in okk:
            ko = r["name"].split("(")[0]
            parts.append("{}{} {}로 옮겼습니다{}".format(r["name"], josa(ko), G.BOX_KO[r["box"]],
                                                    " (재시도 {}회)".format(len(r["attempts"]) - 1) if len(r.get("attempts", [])) > 1 else ""))
        txt = (", ".join(parts) + " (작업대에서 사라짐 확인, 박스 안 투입은 카메라 시야 밖이라 확인 불가)." if parts
               else ("옮겼는지 확인하지 못함 (동작은 LOOK 복귀까지 완료)." if unsure else "옮긴 물체 없음."))
        if bad:
            txt += " " + " / ".join("{} → {}: {} ({})".format(r["name"], G.BOX_KO[r["box"]], r.get("status"), r.get("why")) for r in bad)
        if ended:
            txt += " — 이후 작업 중단: {}".format(ended)
        real_bad = [r for r in bad if not r.get("look_uncertain")]
        if okk and not bad and not ended:
            st = "완료"
        elif unsure and not real_bad:
            st = "확인 불가 (LOOK 오차)" if not okk else "일부 확인 불가 (LOOK 오차)"
        else:
            st = "일부 실패" if okk else "실패"
        return {"status": st, "text": txt, "items": [{k: r.get(k) for k in ("object_id", "name", "box", "status", "why", "recovered")} for r in results],
                "elapsed_s": round(time.time() - self.t_start, 1)}

    def _write_log(self, log):
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
            p = os.path.join(LOG_DIR, "agent_{}.jsonl".format(time.strftime("%Y%m%d")))
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(log, ensure_ascii=False, default=str) + "\n")
        except Exception:   # noqa: BLE001
            pass
