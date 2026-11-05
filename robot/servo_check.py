#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DOFBOT 서보 1~6 전체 범위 동작 검증 (Ubuntu 18.04 / Python 3.6.9 / Arm_Lib 0.0.5).

범위 세 가지를 구분한다.
  API 허용 범위   : Arm_Lib 변환식의 범위 (dofbot_safety.API_RANGE). 안전 범위가 아니다.
  승인 시험 범위  : servo_test_config.json tests[N][..].min/max. 사용자가 승인한(approved=true) 값만 쓴다.
  실측 도달 범위  : 실제 시험에서 '통과' 판정을 받은 목표 지점의 최소·최대 (읽기값 단순 집계가 아님).

모드
  python3 servo_check.py                         읽기 전용: 6개 각도와 모든 시험 계획 출력 (명령 없음)
  python3 servo_check.py --to-pose A [--yes]     승인된 시험 자세로 이동 (한 서보씩, 단계 이동)
  python3 servo_check.py --servo N --test NAME [--yes]   서보 N의 승인된 범위 시험 (한 번에 하나)
  python3 servo_check.py --servo N --test NAME --dry-run 위 시험의 계획만 출력
  python3 servo_check.py --observe RUN_ID --text "..."   사용자 관찰 결과 기록
  python3 servo_check.py --report                최종 표 (logs/REPORT_*.md)
  python3 servo_check.py --validate-inputs       하드웨어 없이 범위 밖 입력 거부 시험
  python3 servo_check.py --self-test             하드웨어 없이 가짜 장치로 판정·중단 로직 시험
  python3 servo_check.py --torque-off [--yes]    6개 전체 토크 해제 (사용자가 결정할 때만)

중단
  - 읽기 실패, 목표 도달 실패, 통신 오류(Arm_Lib 출력 포함), 다른 관절 변화가 생기면 추가 이동 없이 중단한다.
  - 사용자 중단: 다른 터미널에서  touch /home/nano/Embedded-VLA-Project/robot/STOP  (매 명령 전과 대기 중에 확인)
    또는 이 프로그램을 직접 실행한 터미널에서 Ctrl+C. SIGTERM도 같은 처리.
  - 어느 방법이든 '다음 명령을 보내지 않음'이다. 이미 보낸 한 단계(최대 약 1초)는 서보가 끝까지 수행한다.
    즉시 정지는 확장보드 전원 스위치뿐이다 (토크가 풀려 팔이 처질 수 있다).
  - 전류·토크 피드백이 없다 (Arm_Lib에 해당 기능 없음). 과부하는 자동으로 감지하지 못한다.
    도달 실패 지점은 '도달 실패'일 뿐 기계적 한계로 단정하지 않는다.

범위 표기
  목표 범위       : tests[..].target. 최종적으로 검증하려는 범위 (승인과 무관).
  최종 승인 범위  : approved=true일 때의 tests[..].min~max. 이 값만 명령에 쓴다.

관찰 확인 (같은 실행 안에서 대기)
  - tests[..].observe / poses[..].observe 에 지정한 지점에서 이동을 멈추고 사용자 확인을 기다린다.
    'y [메모]' 입력 시 계속, 'n [메모]' 입력 시 전체 중단. 입력 내용은 같은 실행 로그에 기록된다.
  - 관찰 확인은 승인이 아니다. 작은 움직임이 괜찮았다고 전체 경로를 자동으로 안전 판정하지 않는다.

준비 보정 (tests[..].start_correction)
  - 시작 각도가 승인 범위 밖이면, 그 시험에 명시되고 승인된 보정(현재 각도 -> to, 차이 max_offset_deg 이하)만
    시험과 구분된 'prep_correct' 단계로 수행한다. 안전 계층 검사(API 범위, 1회 이동량, 속도)를 그대로 거친다.
"""

import argparse
import csv
import json
import logging
import math
import os
import signal
import sys
import time

from dofbot_safety import API_RANGE, SERVO_IDS, ArmFault, SafeArm, SafetyRejected

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "servo_test_config.json")
LOG_ROOT = os.path.join(HERE, "logs")

PASS, FAIL, UNVERIFIABLE = "통과", "실패", "확인 불가"
V_FULL, V_PARTIAL, V_FAIL, V_NONE = "승인된 전체 범위 검증 완료", "일부 범위만 검증", "실패", "미실시"

CSV_FIELDS = [
    "time", "run_id", "test", "servo", "phase", "step", "before_deg", "target_deg", "delta_deg",
    "move_ms", "reach_elapsed_s", "step_elapsed_s", "settle_reads", "max_abs_error_deg",
    "trace", "others_before", "others_after", "others_max_change_deg",
    "read_retry_events", "arm_lib_output", "comm_error", "result", "reason", "observation",
]
OBSERVED, OBS_STOP = "관찰 확인", "관찰 중단"

USER_OBSERVATION_ITEMS = [
    "명령 방향과 실제 회전 방향이 일치했는가",
    "이상 소음(긁힘, 딸깍, 고주파음, 버티는 소리)이 없었는가",
    "떨림·진동 없이 부드럽게 움직였는가",
    "다른 링크·테이블·배선·카메라와 닿지 않았는가",
    "다른 관절이 처지거나 흔들리지 않았는가",
    "(6번) 닫힘 쪽에서 집게 손가락이 서로 닿았는가, 닿았다면 몇 도 부근이었는가",
]


class Interrupted(Exception):
    """Ctrl+C / SIGTERM"""


class UserStop(Exception):
    """STOP 파일"""


class StepFailed(Exception):
    pass


STOP_EXC = (StepFailed, ArmFault, SafetyRejected, UserStop, Interrupted, KeyboardInterrupt)


# ---------------------------------------------------------------- 공통
def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def make_run_dir(tag):
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = os.path.join(LOG_ROOT, "{}_{}".format(stamp, tag))
    path, n = base, 1
    while os.path.exists(path):
        n += 1
        path = "{}-{}".format(base, n)
    os.makedirs(path)
    return path


def setup_logging(run_dir):
    log = logging.getLogger("servo_check")
    log.handlers[:] = []
    log.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    con = logging.StreamHandler(sys.stdout)
    con.setFormatter(fmt)
    con.setLevel(logging.INFO)
    log.addHandler(con)
    if run_dir:
        fh = logging.FileHandler(os.path.join(run_dir, "detail.log"), encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def fmt_angles(d):
    return " ".join("{}:{}".format(k, v) for k, v in sorted(d.items()))


def move_time_ms(delta, s):
    ms = int(math.ceil(abs(delta) / float(s["max_speed_deg_per_s"]) * 1000.0))
    return max(s["min_move_ms"], min(s["max_move_ms"], ms))


def pose_angles(cfg, name):
    return {int(k): int(v) for k, v in cfg["poses"][name]["angles"].items()}


def find_test(cfg, servo_id, name):
    for t in cfg["tests"].get(str(servo_id), []):
        if t["name"] == name:
            return t
    return None


def path_str(pts):
    return " ".join(("R" if ph == "return" else ("p" if ph == "precheck" else "")) + str(p) for ph, p in pts)


# ---------------------------------------------------------------- 경로 계획
def plan_leg(a, b, step, end_zone, end_step, b_is_end, ends):
    """a -> b. b가 시험 끝점이면 end_zone 안은 end_step 간격. 끝점 근처에서 출발할 때도 작은 간격."""
    pts, cur = [], a
    while cur != b:
        dist = abs(b - cur)
        d = 1 if b > cur else -1
        if b_is_end:
            st = end_step if dist <= end_zone else min(step, dist - end_zone)
        else:
            near = min(abs(cur - e) for e in ends)
            st = end_step if near < end_zone else step
        cur += d * min(st, dist)
        pts.append(cur)
    return pts


def plan_range_test(start, tmin, tmax, first, s, precheck):
    """[(phase, target)] : 사전 확인 왕복 -> 첫 끝점 -> 반대 끝점 -> 시작 각도."""
    pts = []
    near_unknown_end = any(e != start and abs(start - e) < s["end_zone_deg"] for e in (tmin, tmax))
    for d in precheck:
        if near_unknown_end:   # 확인 안 된 끝점 근처에서는 사전 왕복도 끝점 접근 간격으로
            d = (1 if d > 0 else -1) * min(abs(d), s["end_step_deg"])
        t = start + d
        if tmin <= t <= tmax and t != start:
            pts += [("precheck", t), ("precheck", start)]
    ends = (tmin, tmax)
    e1, e2 = (tmin, tmax) if first == "min" else (tmax, tmin)
    step, ez, es = s["sweep_step_deg"], s["end_zone_deg"], s["end_step_deg"]
    pts += [("sweep", p) for p in plan_leg(start, e1, step, ez, es, True, ends)]
    pts += [("sweep", p) for p in plan_leg(e1, e2, step, ez, es, True, ends)]
    pts += [("return", p) for p in plan_leg(e2, start, step, ez, es, False, ends)]
    return pts


def plan_pose_move(start, target, first_step, step):
    pts, cur = [], start
    d = 1 if target > start else -1
    while cur != target:
        cur += d * min(first_step if not pts else step, abs(target - cur))
        pts.append(cur)
    return pts


def estimate_sec(pts, start, s):
    total, cur = 0.0, start
    overhead = s["dwell_sec"] + s["settle_samples"] * (s["settle_sample_interval_sec"] + 0.03) + 0.4
    for _, p in pts:
        total += move_time_ms(p - cur, s) / 1000.0 + overhead
        cur = p
    return total


# ---------------------------------------------------------------- 실행 컨텍스트
class Context(object):
    def __init__(self, arm, cfg, log, run_dir, run_id, clock=time.time, sleep=time.sleep, stop_path=None,
                 observe_fn=None):
        self.arm, self.cfg, self.s, self.log = arm, cfg, cfg["settings"], log
        self.run_dir, self.run_id = run_dir, run_id
        self.clock, self._sleep = clock, sleep
        self.stop_path = stop_path
        self.observe_fn = observe_fn   # (제목, 질문) -> (계속 여부, 메모). None이면 관찰 지점에서 진행 거부
        self.observations = []         # 같은 실행 안에서 받은 관찰 기록
        self.next_desc = ""            # 일괄 실행에서 지금 단계 다음에 올 단계 설명 (관찰 안내용)
        self.current_test = ""   # 일괄 실행에서 각 행이 어느 단계(시험·자세 전환)에 속하는지
        self.rows = []
        self.csv_file = self.csv_writer = None
        if run_dir:
            self.csv_file = open(os.path.join(run_dir, "steps.csv"), "w", encoding="utf-8-sig", newline="")
            self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=CSV_FIELDS)
            self.csv_writer.writeheader()

    def stop_requested(self):
        return bool(self.stop_path) and os.path.exists(self.stop_path)

    def check_stop(self):
        if self.stop_requested():
            raise UserStop("STOP 파일 감지 ({})".format(self.stop_path))

    def sleep(self, d):
        """대기 중에도 STOP 파일을 확인한다."""
        end = self.clock() + d
        while True:
            self.check_stop()
            left = end - self.clock()
            if left <= 0:
                return
            self._sleep(min(left, 0.1))

    def record(self, row):
        row = dict(row)
        row.setdefault("time", time.strftime("%Y-%m-%d %H:%M:%S"))
        row.setdefault("test", self.current_test)
        row["run_id"] = self.run_id
        self.rows.append(row)
        if self.csv_writer:
            self.csv_writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
            self.csv_file.flush()

    def close(self):
        if self.csv_file:
            self.csv_file.close()


def read_all(ctx, exclude=None):
    return {sid: ctx.arm.read_angle(sid) for sid in SERVO_IDS if sid != exclude}


# ---------------------------------------------------------------- 관찰 확인 (같은 실행 안에서 대기)
def turning_points(start, seq):
    """start에서 seq 순서로 갈 때 방향이 바뀌는 지점과 마지막 지점."""
    out, prev, d = [], start, 0
    for i, p in enumerate(seq):
        nd = (p > prev) - (p < prev)
        if d and nd and nd != d:
            out.append(prev)
        if nd:
            d = nd
        prev = p
    if seq:
        out.append(seq[-1])
    return out


def next_segment_lines(flat, k, angles, tail_desc):
    """관찰 지점 k(flat의 인덱스) 다음에 일어날 이동을 한국어로 설명한다.

    flat: [(서보, 목표 각도, 관찰 종류 또는 None)] — 실행 순서대로. 다음 관찰 지점까지(포함)를 보여 준다.
    """
    rest = flat[k + 1:]
    j = next((n for n, x in enumerate(rest) if x[2]), None)
    seg = rest if j is None else rest[:j + 1]
    if not seg:
        return ["다음 이동 관절: 없음 (이 단계의 이동 끝)", "이후: {}".format(tail_desc)]
    lines = ["다음 이동 관절: 서보 {}".format(seg[0][0]),
             "다음 목표 각도: {}도 (현재 실측 {}도)".format(seg[0][1], angles.get(seg[0][0]))]
    groups, cur = [], dict(angles)
    for sid, tgt, _ in seg:
        if groups and groups[-1][0] == sid:
            groups[-1][1].append(tgt)
        else:
            groups.append((sid, [tgt]))
    parts = []
    for sid, ts in groups:
        parts.append("서보 {}: {}도 -> {} ({}단계)".format(
            sid, cur.get(sid), " -> ".join("{}도".format(x) for x in turning_points(cur.get(sid), ts)), len(ts)))
        cur[sid] = ts[-1]
    lines.append("이후 이동 구간: " + "; ".join(parts))
    if j is None:
        lines.append("다음 관찰 정지: 없음 — 이 구간 끝까지 멈추지 않음. 그다음: {}".format(tail_desc))
    else:
        sid, tgt, kind = seg[-1]
        lines.append("다음 관찰 정지: 서보 {} {}도 도달 후 ({})".format(sid, tgt, kind_ko(kind)))
    return lines


KIND_KO = {"after_precheck": "사전 왕복 확인", "end_zone": "끝점 접근 전 확인", "first_step": "첫 단계 방향 확인",
           "servo_done": "관절 도달 확인", "at": "중간 지점 확인"}


def kind_ko(kind):
    for k, v in KIND_KO.items():
        if kind == k or kind.startswith(k + "_"):
            return v + (" " + kind[len(k) + 1:] + "도" if kind.startswith(k + "_") and kind[len(k) + 1:].isdigit() else "")
    return kind


def checkpoint(ctx, servo_id, kind, question, info_fn=None):
    """이동을 멈춘 상태에서 사용자 관찰을 받는다. 계속이면 반환, 중단이면 UserStop.

    관찰 확인은 '그 지점까지 사용자가 본 결과'의 기록이며, 이후 경로의 안전 판정이 아니다.
    info_fn(현재 각도) -> 다음 이동 설명 줄 목록.
    """
    ctx.check_stop()
    angles = read_all(ctx)   # 대기 시점 실측 (읽기 실패면 ArmFault로 중단)
    if info_fn:
        question = "확인할 것: {}\n    {}".format(question, "\n    ".join(info_fn(angles)))
    row = {"servo": servo_id, "phase": "observe", "step": kind, "others_after": fmt_angles(angles),
           "reason": question.replace("\n    ", " / ")}
    if ctx.observe_fn is None:
        row.update(result=OBS_STOP, observation="관찰 입력 수단 없음")
        ctx.record(row)
        raise SafetyRejected("관찰 확인 지점({})이 있으나 사용자 입력을 받을 수 없음 — 진행 거부".format(kind))
    title = "[관찰 확인] 단계 {} / 서보 {} / {} ({})\n현재 실측 각도: {}".format(
        ctx.current_test or "-", servo_id, kind_ko(kind), kind, fmt_angles(angles))
    ctx.log.info("%s\n    %s", title, question)
    t0 = ctx.clock()
    try:
        ok, text = ctx.observe_fn(title, question)
    except KeyboardInterrupt:
        row.update(result=OBS_STOP, observation="Ctrl+C (관찰 대기 중)")
        ctx.record(row)
        raise Interrupted()
    obs = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "servo": servo_id, "test": ctx.current_test,
           "kind": kind, "angles": angles, "ok": bool(ok), "text": text, "in_run": True}
    ctx.observations.append(obs)
    row.update(result=OBSERVED if ok else OBS_STOP, observation=text, step_elapsed_s=round(ctx.clock() - t0, 1))
    ctx.record(row)
    ctx.log.info("    관찰 %s: %s", "계속" if ok else "중단", text or "(메모 없음)")
    if not ok:
        raise UserStop("관찰 확인에서 사용자 중단 ({}: {})".format(kind, text or "메모 없음"))
    ctx.check_stop()   # 대기 중 만든 STOP 파일도 여기서 반영


def range_checkpoints(pts, start, tmin, tmax, observe, s):
    """{단계 번호(1부터): (종류, 질문)} — 그 단계 통과 직후 대기한다.

    after_precheck : 사전 왕복 끝 (방향·소음·간섭)
    end_zone       : 시작점이 아닌 끝점의 end_zone_deg 안으로 처음 들어가기 직전
    정수 각도       : 그 각도를 지나거나 도달한 단계 직후
    """
    observe = observe or []
    cps = {}
    ez = s["end_zone_deg"]
    pre = [i for i, (ph, _) in enumerate(pts, 1) if ph == "precheck"]
    if "after_precheck" in observe and pre:
        seq = " -> ".join([str(start)] + [str(p) for ph, p in pts if ph == "precheck"])
        cps[pre[-1]] = ("after_precheck",
                        "사전 왕복 완료 (명령 {}). ① 각도가 커지는(+) 명령 때 실제 회전 방향 "
                        "② 이상 소음 ③ 링크·카메라·배선·테이블 접촉 ④ 다른 관절 처짐".format(seq))
    if "end_zone" in observe:
        prev = start
        for i, (ph, p) in enumerate(pts, 1):
            if ph == "sweep":
                for e in (tmin, tmax):
                    if e != start and abs(p - e) <= ez < abs(prev - e) and i > 1:
                        cps.setdefault(i - 1, ("end_zone_{}".format(e),
                                               "끝점 {}도까지 {}도 남음 (방금 {}도 도달). 끝점 쪽 링크·카메라·배선과의 "
                                               "여유 공간, 소음, 처짐. 이후 {}도 간격으로 접근".format(
                                                   e, abs(prev - e), prev, s["end_step_deg"])))
            prev = p
    prev = start
    for a in [x for x in observe if isinstance(x, int) and not isinstance(x, bool)]:
        prev = start
        for i, (ph, p) in enumerate(pts, 1):
            if (prev < a <= p) or (prev > a >= p):
                cps.setdefault(i, ("at_{}".format(a), "{}도 지점 도달. 간섭 여유, 소음, 처짐".format(p)))
            prev = p
    return cps


def pose_checkpoints(pose, sid, start, pts, next_desc):
    """자세 전환 중 서보 sid의 {단계 번호: (종류, 질문)}."""
    observe = pose.get("observe", [])
    at = pose.get("observe_at", {}).get(str(sid), [])
    cps = {}
    if not pts:
        return cps
    if "first_step" in observe:
        cps[1] = ("first_step", "서보 {} 첫 단계 {} -> {}도 실행됨. 실제 회전 방향, 소음, 간섭".format(sid, start, pts[0]))
    prev = start
    for i, p in enumerate(pts, 1):
        for a in at:
            if (prev < a <= p) or (prev > a >= p):
                cps.setdefault(i, ("at_{}".format(a), "서보 {} {}도 지점 (최종 목표 {}도). 링크·카메라·배선 여유, 소음, 처짐".format(
                    sid, p, pts[-1])))
        prev = p
    if "servo_done" in observe:
        cps.setdefault(len(pts), ("servo_done", "서보 {} 목표 {}도 도달. 팔 형태, 간섭 여유".format(sid, pts[-1])))
    return cps


def run_step(ctx, servo_id, phase, idx, target, allowed, expected_before, ref_others=None, move_ms=None):
    """한 단계: 이동 전 읽기 -> (STOP 확인) -> 명령 -> 도달 대기 -> 정착 후 여러 번 읽기 -> 판정.

    통과면 마지막 읽기값을 돌려준다. 실패는 StepFailed, 통신·피드백 이상은 ArmFault.
    ref_others: 시험 자세 기준 다른 서보 각도 (단계별 변화와 누적 변화 중 큰 쪽으로 판정).
    move_ms: 이동 시간 고정값(ms). None이면 직전 실측 각도와 목표 차이로 계산. 어느 쪽이든 안전 계층이 검사한다.
    """
    s, arm = ctx.s, ctx.arm
    row = {"servo": servo_id, "phase": phase, "step": idx, "target_deg": target}
    t_step = ctx.clock()
    try:
        before = arm.read_angle(servo_id)
        row["before_deg"] = before
        if abs(before - expected_before) > s["tolerance_deg"]:
            raise StepFailed("이동 전 각도 {}도가 예상 {}도와 {}도 넘게 다름".format(
                before, expected_before, s["tolerance_deg"]))
        others_before = read_all(ctx, exclude=servo_id)
        row["others_before"] = fmt_angles(others_before)
        ms = move_ms if move_ms is not None else move_time_ms(target - before, s)
        row.update(move_ms=ms, delta_deg=target - before)
        ctx.check_stop()   # 명령 직전 마지막 확인
        ctx.log.info("[%s-%d] 서보 %d: %d도 -> 목표 %d도 (%+d도, %d ms)",
                     phase, idx, servo_id, before, target, target - before, ms)
        retry_before = arm.read_retry_events
        t0 = ctx.clock()
        row["sent"] = True
        arm.move(servo_id, target, ms, allowed, before)
        row["arm_lib_output"] = arm.last_output

        trace, reach_t = [], None
        deadline = t0 + ms / 1000.0 + s["reach_timeout_extra_sec"]
        while True:
            ctx.sleep(s["poll_interval_sec"])
            now = ctx.clock()
            a = arm.read_angle(servo_id)
            trace.append((round(now - t0, 2), a))
            within = abs(a - target) <= s["tolerance_deg"]
            if within and reach_t is None:
                reach_t = now - t0
            if not within:
                reach_t = None
            if (now - t0 >= ms / 1000.0 and reach_t is not None) or now >= deadline:
                break
        row["trace"] = " ".join("{}s:{}".format(t, a) for t, a in trace)
        row["reach_elapsed_s"] = "" if reach_t is None else round(reach_t, 2)

        ctx.sleep(s["dwell_sec"])
        samples = []
        for i in range(s["settle_samples"]):
            if i:
                ctx.sleep(s["settle_sample_interval_sec"])
            samples.append(arm.read_angle(servo_id))
        row["settle_reads"] = " ".join(str(v) for v in samples)
        max_err = max(abs(v - target) for v in samples)
        row["max_abs_error_deg"] = max_err

        others_after = read_all(ctx, exclude=servo_id)
        row["others_after"] = fmt_angles(others_after)
        changes = {k: others_after[k] - others_before[k] for k in others_before}
        if ref_others:
            cum = {k: others_after[k] - ref_others[k] for k in others_after if k in ref_others}
            if max(abs(v) for v in cum.values()) > max(abs(v) for v in changes.values()):
                changes = cum
        max_change = max(abs(v) for v in changes.values())
        row.update(others_max_change_deg=max_change, read_retry_events=arm.read_retry_events - retry_before,
                   step_elapsed_s=round(ctx.clock() - t_step, 2))

        fail = None
        if reach_t is None:
            fail = "타임아웃({:.1f}s) 안에 목표 ±{}도 도달 실패 (마지막 읽기 {}도). 기계적 한계로 단정하지 않음".format(
                ms / 1000.0 + s["reach_timeout_extra_sec"], s["tolerance_deg"], trace[-1][1])
        elif max_err > s["tolerance_deg"]:
            fail = "정착 후 읽기 {} 최대 오차 {}도 > 허용 {}도".format(samples, max_err, s["tolerance_deg"])
        elif max_change > s["other_servo_tolerance_deg"]:
            moved = {k: v for k, v in changes.items() if abs(v) > s["other_servo_tolerance_deg"]}
            fail = "다른 관절 예상 밖 변화 {} (허용 {}도)".format(moved, s["other_servo_tolerance_deg"])
        if fail:
            row.update(result=FAIL, reason=fail)
            ctx.record(row)
            raise StepFailed(fail)
        reason = "도달 {:.2f}s, 정착 읽기 {}회 최대 오차 {}도, 다른 관절 최대 변화 {}도".format(
            reach_t, len(samples), max_err, max_change)
        row.update(result=PASS, reason=reason)
        ctx.record(row)
        ctx.log.info("    통과: 실측 %s (오차 최대 %d도), 다른 관절 변화 최대 %d도", samples, max_err, max_change)
        return samples[-1]
    except ArmFault as e:
        row.update(result=UNVERIFIABLE, comm_error=str(e), reason="읽기·통신 오류로 판정 불가",
                   arm_lib_output=arm.last_output, step_elapsed_s=round(ctx.clock() - t_step, 2))
        ctx.record(row)
        raise
    except SafetyRejected as e:
        row.update(result=UNVERIFIABLE, reason="안전 계층 거부(명령 미전송): {}".format(e))
        ctx.record(row)
        raise
    except UserStop as e:
        row.update(result=UNVERIFIABLE, reason="사용자 중단 ({}){}".format(
            e, " — 이 단계 명령은 이미 보냄" if row.get("sent") else " — 이 단계 명령은 보내지 않음"))
        ctx.record(row)
        raise
    except KeyboardInterrupt:
        row.update(result=UNVERIFIABLE, reason="Ctrl+C/SIGTERM 중단 (이미 보낸 이동은 서보가 계속 수행했을 수 있음)")
        ctx.record(row)
        raise Interrupted()


def torque_on_and_check(ctx, start_all):
    """토크 켜기 = 움직임이 생길 수 있는 단계. 켤 때마다 감시하고 변화가 있으면 중단."""
    s = ctx.s
    tol = s["other_servo_tolerance_deg"]
    monitor = max(s["torque_on_settle_sec"], s.get("torque_monitor_sec", 3.0))
    current = dict(start_all)
    for n in range(1, s["torque_on_repeat"] + 1):
        row = {"servo": "all", "phase": "torque_on", "step": n, "others_before": fmt_angles(start_all)}
        t0 = ctx.clock()
        try:
            ctx.check_stop()
            ctx.log.info("토크 켜기 %d/%d (6개 전체, 위치 명령 아님). %.1fs 감시", n, s["torque_on_repeat"], monitor)
            ctx.arm.set_torque(True)
            row["arm_lib_output"] = ctx.arm.last_output
            trace, worst = [], 0
            while ctx.clock() - t0 < monitor:
                ctx.sleep(s["poll_interval_sec"])
                current = read_all(ctx)
                dev = max(abs(current[k] - start_all[k]) for k in current)
                worst = max(worst, dev)
                trace.append("{:.2f}s:{}".format(ctx.clock() - t0, dev))
                if dev > tol:
                    break
        except ArmFault as e:
            row.update(result=UNVERIFIABLE, comm_error=str(e), reason="토크 켜기 중 통신 오류")
            ctx.record(row)
            raise
        except UserStop as e:
            row.update(result=UNVERIFIABLE, reason="사용자 중단 ({})".format(e))
            ctx.record(row)
            raise
        except KeyboardInterrupt:
            row.update(result=UNVERIFIABLE, reason="Ctrl+C/SIGTERM 중단")
            ctx.record(row)
            raise Interrupted()
        row.update(others_after=fmt_angles(current), others_max_change_deg=worst, trace=" ".join(trace),
                   step_elapsed_s=round(ctx.clock() - t0, 2))
        ctx.log.info("토크 켜기 %d 후: %s (최대 변화 %d도)", n, fmt_angles(current), worst)
        if worst > tol:
            moved = {k: current[k] - start_all[k] for k in current if abs(current[k] - start_all[k]) > tol}
            reason = "토크 켜기 후 각도 변화 {} (허용 {}도) — 이동 없이 중단".format(moved, tol)
            row.update(result=FAIL, reason=reason)
            ctx.record(row)
            raise StepFailed(reason)
        row.update(result=PASS, reason="감시 {:.1f}s 최대 변화 {}도".format(monitor, worst))
        ctx.record(row)
    return current


def _fault_verdict(result, e, log):
    if isinstance(e, StepFailed):
        result.update(verdict=V_FAIL, stop_reason=str(e), stop_kind="도달 실패·다른 관절 변화")
    elif isinstance(e, ArmFault):
        result.update(verdict=V_FAIL, stop_reason=str(e), stop_kind="읽기·통신 오류")
    elif isinstance(e, SafetyRejected):
        result.update(verdict=V_FAIL, stop_reason="안전 계층 거부: {}".format(e), stop_kind="안전 계층 거부")
    elif isinstance(e, UserStop):
        result.update(verdict=V_PARTIAL, stop_reason=str(e), stop_kind="사용자 중단")
    else:
        result.update(verdict=V_PARTIAL, stop_reason="Ctrl+C/SIGTERM", stop_kind="사용자 중단")
    log.error("중단: %s — 추가 이동 명령을 보내지 않습니다.", result["stop_reason"])


# ---------------------------------------------------------------- 시험 자세로 이동
def run_to_pose(ctx, pose_name, confirm_fn):
    cfg, s, log = ctx.cfg, ctx.s, ctx.log
    tol = s["tolerance_deg"]
    result = {"mode": "to_pose", "pose": pose_name, "verdict": None, "stop_reason": None, "fail_point": None}
    pose = cfg["poses"].get(pose_name)
    if pose is None or not pose.get("approved"):
        result.update(verdict=V_NONE, stop_reason="자세 {} 없음 또는 미승인".format(pose_name))
        log.error(result["stop_reason"])
        return result
    target = pose_angles(cfg, pose_name)
    if ctx.stop_requested():
        result.update(verdict=V_NONE, stop_reason="STOP 파일이 있어 시작하지 않음 (삭제 후 재실행)")
        log.error(result["stop_reason"])
        return result
    try:
        start = read_all(ctx)
    except ArmFault as e:
        result.update(verdict=V_NONE, stop_reason=str(e))
        log.error("시작 읽기 실패, 명령 없음: %s", e)
        return result
    result["start"] = start
    log.info("현재 6개 각도: %s / 자세 %s 목표: %s", fmt_angles(start), pose_name, fmt_angles(target))
    order = pose.get("path_order", [])
    bad = [sid for sid in SERVO_IDS if sid not in order and abs(start[sid] - target[sid]) > tol]
    if bad:
        result.update(verdict=V_NONE, stop_reason="경로에 없는 서보 {}가 목표와 다름 (명령 없음)".format(bad))
        log.error(result["stop_reason"])
        return result
    plan = []
    for sid in order:
        if abs(start[sid] - target[sid]) <= tol:
            log.info("서보 %d: %d도 (목표 %d도, 허용 오차 안) — 명령 없음", sid, start[sid], target[sid])
            continue
        pts = plan_pose_move(start[sid], target[sid], s["pose_first_step_deg"], s["sweep_step_deg"])
        plan.append((sid, pts))
        log.info("서보 %d: %d도 -> %d도, %d단계 %s", sid, start[sid], target[sid], len(pts), pts)
    result["planned"] = {sid: pts for sid, pts in plan}
    if plan and ctx.observe_fn is None and any(pose_checkpoints(pose, sid, start[sid], pts, "") for sid, pts in plan):
        result.update(verdict=V_NONE, stop_reason="관찰 확인 지점이 있으나 사용자 입력 수단이 없음 (명령 없음)")
        log.error(result["stop_reason"])
        return result
    if not plan:
        result.update(verdict=PASS, final=start, stop_reason="이미 자세 ±{}도 안 — 명령 없음".format(tol))
        log.info(result["stop_reason"])
        return result
    if not confirm_fn("자세 {}로 이동 (명령 대상 {})".format(pose_name, [sid for sid, _ in plan])):
        result.update(verdict=V_NONE, stop_reason="취소 또는 dry-run (명령 미전송)")
        return result
    ctx.arm.motion_enabled = True
    try:
        ref = dict(start)
        all_cps = {sid: pose_checkpoints(pose, sid, start[sid], pts, "") for sid, pts in plan}
        flat = [(sid, p, all_cps[sid][i][0] if i in all_cps[sid] else None)
                for sid, pts in plan for i, p in enumerate(pts, 1)]
        tail = "자세 {} 6개 각도 확인{}".format(pose_name, " -> " + ctx.next_desc if ctx.next_desc else "")
        k_flat = -1
        for n_srv, (sid, pts) in enumerate(plan):
            lo, hi = min(start[sid], target[sid]), max(start[sid], target[sid])
            expected = ref[sid]
            others_ref = {k: v for k, v in ref.items() if k != sid}
            cps = all_cps[sid]
            for i, t in enumerate(pts, 1):
                k_flat += 1
                try:
                    expected = run_step(ctx, sid, "to_pose", i, t, (lo, hi), expected, ref_others=others_ref)
                except STOP_EXC:
                    result["fail_point"] = "서보{} {}도".format(sid, t)
                    raise
                if i in cps:
                    checkpoint(ctx, sid, cps[i][0], "자세 {} 전환 중 — {}".format(pose_name, cps[i][1]),
                               lambda ang, k=k_flat: next_segment_lines(flat, k, ang, tail))
            ref = read_all(ctx)
        final = read_all(ctx)
        result["final"] = final
        off = {k: (final[k], target[k]) for k in SERVO_IDS if abs(final[k] - target[k]) > tol}
        row = {"servo": "all", "phase": "pose_check", "step": 1, "others_after": fmt_angles(final),
               "max_abs_error_deg": max(abs(final[k] - target[k]) for k in SERVO_IDS)}
        if off:
            row.update(result=FAIL, reason="자세 ±{}도 밖 (실측, 목표) {}".format(tol, off))
            ctx.record(row)
            raise StepFailed(row["reason"])
        row.update(result=PASS, reason="6개 모두 자세 {} ±{}도 안".format(pose_name, tol))
        ctx.record(row)
        result["verdict"] = PASS
        log.info("자세 %s 도달: %s", pose_name, fmt_angles(final))
    except STOP_EXC as e:
        _fault_verdict(result, e, log)
    finally:
        ctx.arm.motion_enabled = False
    return result


# ---------------------------------------------------------------- 범위 시험
def check_start_correction(test, servo_id, current, pose_target):
    """시작 각도가 승인 범위 밖일 때 명시·승인된 준비 보정을 쓸 수 있는지. 쓸 수 있으면 None, 아니면 거부 이유."""
    c = test.get("start_correction")
    if not c:
        return "이 시험에 명시된 준비 보정 없음"
    if not c.get("approved"):
        return "준비 보정 미승인 ({})".format(c.get("basis", ""))
    to, off = c.get("to"), c.get("max_offset_deg")
    if not (_plain_int(to) and _plain_int(off)):
        return "준비 보정 설정 오류 (to/max_offset_deg 정수 아님)"
    api_lo, api_hi = API_RANGE[servo_id]
    if not api_lo <= current <= api_hi:
        return "현재 {}도가 API 범위 {}~{} 밖".format(current, api_lo, api_hi)
    if to != pose_target:
        return "보정 목표 {}도가 시험 자세 각도 {}도와 다름".format(to, pose_target)
    if not test["min"] <= to <= test["max"]:
        return "보정 목표 {}도가 승인 범위 밖".format(to)
    if abs(current - to) > off:
        return "현재 {}도와 보정 목표 {}도 차이 {}도 > 승인된 보정 한도 {}도".format(current, to, abs(current - to), off)
    return None


def _plain_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def run_range_test(ctx, servo_id, test_name, confirm_fn):
    cfg, s, log = ctx.cfg, ctx.s, ctx.log
    test = find_test(cfg, servo_id, test_name)
    result = {"mode": "range", "servo": servo_id, "test": test_name, "verdict": None, "stop_reason": None,
              "stop_kind": None, "fail_point": None, "returned": False, "api_range": list(API_RANGE[servo_id]),
              "label": ctx.current_test or None}
    if test is None:
        result.update(verdict=V_NONE, stop_reason="시험 정의 없음")
        return result
    result.update(approved_range=[test.get("min"), test.get("max")] if test.get("approved") else None,
                  target_range=test.get("target"), pose=test["pose"], approved=bool(test.get("approved")))

    def refuse(msg):
        result.update(verdict=V_NONE, stop_reason=msg)
        log.error("시험 거부 (명령 없음): %s", msg)
        finalize_range_result(result, [], servo_id, test)
        return result

    if not test.get("approved"):
        return refuse("시험 범위 미승인 (approved=false)")
    if not cfg["poses"][test["pose"]].get("approved"):
        return refuse("시험 자세 {} 미승인".format(test["pose"]))
    lo, hi = API_RANGE[servo_id]
    if not (isinstance(test.get("min"), int) and isinstance(test.get("max"), int)):
        return refuse("시험 범위 미확정 ({}~{}) {}".format(test.get("min"), test.get("max"), test.get("pending", "")))
    if not (lo <= test["min"] <= test["max"] <= hi):
        return refuse("승인 범위가 API 범위 밖")
    tg = test.get("target")
    if tg and not (tg[0] <= test["min"] <= test["max"] <= tg[1]):
        return refuse("승인 범위 {}~{}가 목표 범위 {}~{} 밖".format(test["min"], test["max"], tg[0], tg[1]))
    if ctx.stop_requested():
        return refuse("STOP 파일이 있어 시작하지 않음 (삭제 후 재실행)")
    try:
        start_all = read_all(ctx)
    except ArmFault as e:
        return refuse("시작 읽기 실패: {}".format(e))
    pose = pose_angles(cfg, test["pose"])
    tol = s["pose_match_tolerance_deg"]
    off = {k: (start_all[k], pose[k]) for k in SERVO_IDS if abs(start_all[k] - pose[k]) > tol}
    result["start_all"] = start_all
    if off:
        return refuse("현재 자세가 시험 자세 {}와 다름 (현재, 목표) {} — 먼저 --to-pose {}".format(
            test["pose"], off, test["pose"]))
    measured_start = start_all[servo_id]
    correction = None
    if not test["min"] <= measured_start <= test["max"]:
        msg = check_start_correction(test, servo_id, measured_start, pose[servo_id])
        if msg:
            return refuse("시작 {}도가 승인 범위 {}~{} 밖: {}".format(measured_start, test["min"], test["max"], msg))
        correction = test["start_correction"]["to"]
    start = measured_start if correction is None else correction
    pts = plan_range_test(start, test["min"], test["max"], test.get("first", "min"), s, test.get("precheck_deltas", []))
    cps = range_checkpoints(pts, start, test["min"], test["max"], test.get("observe"), s)
    result["start_deg"] = start
    result["measured_start_deg"] = measured_start
    result["planned_points"] = [p for _, p in pts]
    result["checkpoints"] = {i: k for i, (k, _) in sorted(cps.items())}
    log.info("서보 %d 시험 '%s': 자세 %s, API %d~%d도, 목표 %s, 승인 %d~%d도, 시작 %d도", servo_id, test_name, test["pose"],
             lo, hi, test.get("target"), test["min"], test["max"], measured_start)
    if correction is not None:
        log.info("준비 보정 (시험 아님): 서보 %d %d도 -> %d도 (승인된 보정, 허용 차이 %d도)", servo_id, measured_start,
                 correction, test["start_correction"]["max_offset_deg"])
    log.info("경로 %d단계 (예상 약 %.0f초, 관찰 대기 제외): %s", len(pts), estimate_sec(pts, start, s), path_str(pts))
    if cps:
        log.info("관찰 확인 지점: %s", ", ".join("{}단계 후({}도, {})".format(i, pts[i - 1][1], k)
                                          for i, (k, _) in sorted(cps.items())))
        if ctx.observe_fn is None:
            return refuse("관찰 확인 지점이 있으나 사용자 입력 수단이 없음")
    if not confirm_fn("서보 {} '{}' 시험 실행".format(servo_id, test_name)):
        result.update(verdict=V_NONE, stop_reason="취소 또는 dry-run (명령 미전송)")
        finalize_range_result(result, [], servo_id, test)
        return result

    allowed = (test["min"], test["max"])
    flat = [(servo_id, p, cps[i][0] if i in cps else None) for i, (_, p) in enumerate(pts, 1)]
    tail = "시험 끝 (서보 {} 시작 {}도 복귀, 6개 자세 확인){}".format(
        servo_id, start, " -> " + ctx.next_desc if ctx.next_desc else "")
    others_ref = {k: v for k, v in start_all.items() if k != servo_id}
    home = dict(start_all)   # 시험 후 돌아와야 하는 자세 (보정했으면 보정 목표)
    ctx.arm.motion_enabled = True
    expected, last_ok = measured_start, start
    try:
        if correction is not None:
            try:
                # 시험 범위 밖에서 시작하는 보정: 현재 각도~보정 목표 사이만 허용 (안전 계층 검사는 그대로)
                expected = run_step(ctx, servo_id, "prep_correct", 0, correction,
                                    (min(measured_start, correction), max(measured_start, correction)),
                                    measured_start, ref_others=others_ref)
            except STOP_EXC:
                result["fail_point"] = "준비 보정 {}도".format(correction)
                raise
            result["start_correction"] = "{}도 -> {}도 (실측 {}도)".format(measured_start, correction, expected)
            home[servo_id] = correction
        for i, (phase, target) in enumerate(pts, 1):
            try:
                expected = run_step(ctx, servo_id, phase, i, target, allowed, expected, ref_others=others_ref)
                last_ok = target
            except STOP_EXC:
                result["fail_point"] = target
                raise
            if i in cps:
                checkpoint(ctx, servo_id, cps[i][0], cps[i][1],
                           lambda ang, k=i - 1: next_segment_lines(flat, k, ang, tail))
        result["returned"] = True
        final = read_all(ctx)
        offp = {k: (final[k], home[k]) for k in SERVO_IDS if abs(final[k] - home[k]) > tol}
        row = {"servo": "all", "phase": "pose_check", "step": 1, "others_after": fmt_angles(final),
               "max_abs_error_deg": max(abs(final[k] - home[k]) for k in SERVO_IDS)}
        if offp:
            row.update(result=FAIL, reason="시험 후 시작 자세 ±{}도 밖 {}".format(tol, offp))
            ctx.record(row)
            raise StepFailed(row["reason"])
        row.update(result=PASS, reason="시험 후 6개 모두 시작 자세 ±{}도 안".format(tol))
        ctx.record(row)
    except STOP_EXC as e:
        _fault_verdict(result, e, log)
        if isinstance(e, StepFailed) and test.get("backoff_on_reach_fail") and "도달 실패" in str(e):
            backoff(ctx, servo_id, last_ok, allowed, result)
    finally:
        ctx.arm.motion_enabled = False
    try:
        result["final_all"] = read_all(ctx)
        log.info("종료 시 6개 각도: %s (시작 %s)", fmt_angles(result["final_all"]), fmt_angles(start_all))
    except STOP_EXC as e:
        log.warning("종료 시 읽기 실패: %s", e)
    finalize_range_result(result, ctx.rows, servo_id, test)
    return result


def backoff(ctx, servo_id, last_ok, allowed, result):
    """사용자가 이 시험에 한해 승인한 예외(backoff_on_reach_fail=true)일 때만:
    도달 실패 후 마지막 통과 각도로 한 번만 되돌린다 (막힌 채 계속 미는 상태를 피하려고). 그 뒤 명령 없음."""
    log = ctx.log
    ctx.arm.motion_enabled = True
    try:
        cur = ctx.arm.read_angle(servo_id)
        ms = move_time_ms(last_ok - cur, ctx.s)
        log.warning("승인된 예외: 서보 %d를 마지막 통과 각도 %d도로 한 번 되돌림 (현재 %d도)", servo_id, last_ok, cur)
        ctx.arm.move(servo_id, last_ok, ms, allowed, cur)
        ctx._sleep(ms / 1000.0 + 0.5)
        after = ctx.arm.read_angle(servo_id)
        ok = abs(after - last_ok) <= ctx.s["tolerance_deg"]
        ctx.record({"servo": servo_id, "phase": "backoff", "step": 1, "before_deg": cur, "target_deg": last_ok,
                    "move_ms": ms, "settle_reads": after, "max_abs_error_deg": abs(after - last_ok),
                    "result": PASS if ok else FAIL, "reason": "도달 실패 후 1회 되돌림 (승인된 예외)"})
        result["backoff"] = "{}도로 되돌림, 실측 {}도".format(last_ok, after)
    except Exception as e:  # 어떤 오류든 더 이상 명령하지 않는다
        result["backoff"] = "되돌림 실패: {}".format(e)
        log.error("되돌림 실패: %s", e)
    finally:
        ctx.arm.motion_enabled = False


def finalize_range_result(result, rows, servo_id, test):
    """실측 도달 범위 = '통과' 판정 단계의 목표 각도 최소·최대 (흔들린 읽기값 집계가 아님)."""
    label = result.get("label")
    mine = [r for r in rows if r.get("servo") == servo_id and r.get("phase") in ("precheck", "sweep", "return")
            and (label is None or r.get("test") == label)]
    ok = [r for r in mine if r.get("result") == PASS]
    reached = sorted(set(r["target_deg"] for r in ok))
    def reads_at(t):
        return [r["settle_reads"] for r in ok if r["target_deg"] == t][:1]
    result["reached_min_reads"] = reads_at(min(reached))[0] if reached else None
    result["reached_max_reads"] = reads_at(max(reached))[0] if reached else None
    errs = [r["max_abs_error_deg"] for r in ok]
    result["steps"] = len(mine)
    result["reached_points"] = reached
    result["reached_min"] = min(reached) if reached else None
    result["reached_max"] = max(reached) if reached else None
    result["max_abs_error_deg"] = max(errs) if errs else None
    result["fail_rows"] = ["{}도: {} ({})".format(r.get("target_deg"), r.get("result"), r.get("reason")) for r in mine
                           if r.get("result") != PASS]
    tmin, tmax = test["min"], test["max"]
    why = result.get("stop_reason") or ""
    gaps = []
    if not reached:
        gaps.append("{}~{}도 전체: {}".format(tmin, tmax, why or "시험 안 함"))
    else:
        if result["reached_min"] > tmin:
            gaps.append("{}~{}도 미도달·미시험: {}".format(tmin, result["reached_min"], why or "-"))
        if result["reached_max"] < tmax:
            gaps.append("{}~{}도 미도달·미시험: {}".format(result["reached_max"], tmax, why or "-"))
    result["gaps"] = gaps
    if result["verdict"] is None:
        full = result["reached_min"] == tmin and result["reached_max"] == tmax
        result["verdict"] = V_FULL if full else V_PARTIAL
    elif result["verdict"] == V_PARTIAL and not reached:
        result["verdict"] = V_NONE


# ---------------------------------------------------------------- 일괄 검증 (--test-all)
def build_batch_plan(cfg):
    """[('pose', 이름) | ('test', 서보, 시험)] : A -> 1번 -> ... -> 6번 -> A. 시험 전마다 자세 단계를 둔다."""
    items = [("pose", "A")]
    for sid in SERVO_IDS:
        for t in cfg["tests"].get(str(sid), []):
            items.append(("pose", t["pose"]))
            items.append(("test", sid, t["name"]))
    items.append(("pose", "A"))
    # 같은 자세가 연달아 나오면 하나로 (실행 시 이미 그 자세면 명령 없이 확인만 한다)
    out = []
    for it in items:
        if out and it[0] == "pose" and out[-1] == it:
            continue
        out.append(it)
    return out


def item_label(it, n=None):
    """시험: s<서보>_<시험> (고유). 자세 전환: pose<순번>_<자세> (같은 자세가 여러 번 나오므로 순번)."""
    if it[0] == "pose":
        return "pose{:02d}_{}".format(n or 0, it[1])
    return "s{}_{}".format(it[1], it[2])


def item_desc(it, n):
    if it[0] == "pose":
        return "다음 단계 {}: 자세 {} 확인/전환".format(item_label(it, n), it[1])
    return "다음 단계 {}: 서보 {} '{}' 시험".format(item_label(it, n), it[1], it[2])


def batch_preflight(cfg):
    """실행 전에 막아야 할 문제 목록. 미승인·미확정 항목을 건너뛰지 않고 실행 자체를 거부한다."""
    problems = []
    for name, p in cfg["poses"].items():
        used = any(t["pose"] == name for ts in cfg["tests"].values() for t in ts) or name == "A"
        if used and not p.get("approved"):
            problems.append("자세 {} 미승인{}".format(name, " ({})".format(p["pending"]) if p.get("pending") else ""))
    for sid in SERVO_IDS:
        tests = cfg["tests"].get(str(sid), [])
        if not tests:
            problems.append("서보 {} 시험 정의 없음".format(sid))
        for t in tests:
            if not t.get("approved"):
                problems.append("서보 {} '{}' 미승인{}".format(sid, t["name"],
                                " ({})".format(t["pending"]) if t.get("pending") else ""))
            lo, hi = API_RANGE[sid]
            if not (isinstance(t.get("min"), int) and isinstance(t.get("max"), int) and lo <= t["min"] <= t["max"] <= hi):
                problems.append("서보 {} '{}' 범위 {}~{}가 정수가 아니거나 API 범위 밖".format(sid, t["name"], t.get("min"), t.get("max")))
            elif t.get("target") and not (t["target"][0] <= t["min"] <= t["max"] <= t["target"][1]):
                problems.append("서보 {} '{}' 승인 범위 {}~{}가 목표 범위 {} 밖".format(sid, t["name"], t["min"], t["max"], t["target"]))
            c = t.get("start_correction")
            if c and not c.get("approved"):
                problems.append("서보 {} '{}' 준비 보정 미승인 ({})".format(sid, t["name"], c.get("basis", "")))
    return problems


def describe_batch(cfg, log, current):
    s = cfg["settings"]
    items = build_batch_plan(cfg)
    log.info("=== 일괄 검증 계획 (%d단계) ===", len(items))
    total = 0.0
    sim = {k: v for k, v in current.items()}   # 계획상 각도 추적 (시작은 실측값)
    lines = []

    def cp_text(cps, pts):
        return ", ".join("{}도 후 {}".format(pts[i - 1], k) for i, (k, _) in sorted(cps.items()))

    for n, it in enumerate(items, 1):
        if it[0] == "pose":
            pose = cfg["poses"][it[1]]
            tgt = pose_angles(cfg, it[1])
            moves = []
            for sid in pose.get("path_order", []):
                if abs(sim[sid] - tgt[sid]) > s["tolerance_deg"]:
                    pts = plan_pose_move(sim[sid], tgt[sid], s["pose_first_step_deg"], s["sweep_step_deg"])
                    est = estimate_sec([("p", x) for x in pts], sim[sid], s)
                    total += est
                    cps = pose_checkpoints(pose, sid, sim[sid], pts, "")
                    moves.append("서보{} {}->{} ({}단계 약 {:.0f}s{})".format(
                        sid, sim[sid], tgt[sid], len(pts), est,
                        "; 관찰: " + cp_text(cps, pts) if cps else ""))
                    sim[sid] = tgt[sid]
            msg = "{:2d}. 자세 {}{} 확인/전환: {}".format(n, it[1], "" if pose.get("approved") else " [미승인]",
                                                   ", ".join(moves) or "명령 없음 (6개 모두 허용 오차 안이면)")
        else:
            sid, name = it[1], it[2]
            t = find_test(cfg, sid, name)
            api = "API {}~{}".format(*API_RANGE[sid])
            appr = "{}~{}".format(t["min"], t["max"]) if t.get("approved") else "미승인"
            head = "{:2d}. 서보 {} '{}' (자세 {}): {}, 목표 {}, 최종 승인 {}".format(
                n, sid, name, t["pose"], api, t.get("target"), appr)
            if not (isinstance(t.get("min"), int) and isinstance(t.get("max"), int)):
                msg = head + " — 범위 미확정 " + t.get("pending", "")
                log.info(msg)
                lines.append(msg)
                continue
            start, extra = sim[sid], ""
            if not t["min"] <= start <= t["max"]:
                why = check_start_correction(t, sid, start, pose_angles(cfg, t["pose"])[sid])
                if why:
                    extra = " / 시작 {}도가 범위 밖 -> 실행 시 거부: {}".format(start, why)
                else:
                    extra = " / 준비 보정(시험 아님) {}->{}도".format(start, t["start_correction"]["to"])
                    start = t["start_correction"]["to"]
            pts = plan_range_test(start, t["min"], t["max"], t.get("first", "min"), s, t.get("precheck_deltas", []))
            cps = range_checkpoints(pts, start, t["min"], t["max"], t.get("observe"), s)
            est = estimate_sec(pts, start, s)
            total += est
            sim[sid] = start
            msg = head + "{}, 사전 왕복 {}, {} 끝 먼저, {}단계 약 {:.0f}s; 관찰: {}".format(
                extra, t.get("precheck_deltas"), t.get("first", "min"), len(pts), est,
                [ "{}도 후 {}".format(pts[i - 1][1], k) for i, (k, _) in sorted(cps.items())] or "없음")
        log.info(msg)
        lines.append(msg)
    log.info("예상 총 시간 약 %.0f분 (읽기·정착 대기 포함 추정, 관찰 대기 시간 제외)", total / 60.0)
    return items, lines, total


def run_all(ctx, confirm_fn):
    """한 번의 실행으로 A -> 1~6번 -> A. 어느 단계든 이상이 생기면 전체 중단 (자동 복귀·다음 관절 없음)."""
    cfg, log = ctx.cfg, ctx.log
    batch = {"mode": "batch", "verdict": None, "stop_reason": None, "items": [], "torque": torque_history()}
    problems = batch_preflight(cfg)
    try:
        current = read_all(ctx)
    except ArmFault as e:
        problems.append("시작 읽기 실패: {}".format(e))
        current = None
    log.info("토크 상태: %s", batch["torque"])
    if current:
        log.info("현재 6개 각도: %s", fmt_angles(current))
        batch["start"] = current
        _, lines, total = describe_batch(cfg, log, current)
        batch["plan_lines"] = lines
    items = build_batch_plan(cfg)
    if ctx.stop_requested():
        problems.append("STOP 파일이 있음 (삭제 후 재실행)")
    if problems:
        for p in problems:
            log.error("실행 불가: %s", p)
        batch.update(verdict="실행 안 함", stop_reason="; ".join(problems))
        batch["items"] = [{"item": item_label(it, n), "status": "미시험"} for n, it in enumerate(items, 1)]
        return batch
    if not confirm_fn("위 일괄 계획 전체를 실행합니다. 실행 승인은 이번 1회이며, 이후에는 지정된 관찰 지점에서만 멈추고 "
                      "y(다음 구간 진행) / n(전체 중단) 입력을 받습니다. 오류·n·Ctrl+C 시 추가 이동·자동 복귀·토크 해제 없음."):
        batch.update(verdict="실행 안 함", stop_reason="취소 또는 dry-run (명령 미전송)")
        batch["items"] = [{"item": item_label(it, n), "status": "미시험"} for n, it in enumerate(items, 1)]
        return batch

    stopped = False
    for n, it in enumerate(items, 1):
        label = item_label(it, n)
        if stopped:
            batch["items"].append({"item": label, "status": "미시험"})
            continue
        ctx.current_test = label
        ctx.next_desc = item_desc(items[n], n + 1) if n < len(items) else "일괄 시험 종료 (토크 유지, 자동 해제 없음)"
        log.info("------ 단계 %s ------", label)
        try:
            if it[0] == "pose":
                r = run_to_pose(ctx, it[1], lambda m: True)
                ok = r["verdict"] == PASS
            else:
                r = run_range_test(ctx, it[1], it[2], lambda m: True)
                ok = r["verdict"] == V_FULL
        except KeyboardInterrupt:   # 단계 사이에서 눌린 Ctrl+C
            r, ok = {"verdict": V_PARTIAL, "stop_reason": "Ctrl+C/SIGTERM (단계 사이)"}, False
        batch["items"].append({"item": label, "status": "수행", "result": r})
        if not ok:
            stopped = True
            batch["stop_reason"] = "{}: {}".format(label, r.get("stop_reason") or r.get("verdict"))
            log.error("전체 중단: %s — 자동 복귀·다음 관절 시험을 하지 않습니다. 남은 단계는 미시험.", batch["stop_reason"])
    ctx.current_test = ""
    tests = [x for x in batch["items"] if x["item"].startswith("s")]
    if not stopped and all(x["result"]["verdict"] == V_FULL for x in tests):
        batch["verdict"] = "6개 관절 모두 승인된 전체 범위 검증 완료"
    else:
        batch["verdict"] = "중단 — 일부만 검증" if any(x.get("result", {}).get("reached_min") is not None
                                                     for x in tests) else "중단 — 검증 완료된 관절 없음"
    try:
        batch["final"] = read_all(ctx)
        log.info("종료 시 6개 각도: %s", fmt_angles(batch["final"]))
    except STOP_EXC as e:
        log.warning("종료 시 읽기 실패: %s", e)
    log.info("일괄 판정: %s", batch["verdict"])
    return batch



def torque_history(log_root=None):
    """Arm_Lib에는 토크 상태 읽기 기능이 없다. 로그에 남은 마지막 토크 명령으로 추정만 한다."""
    import glob
    last = None
    for p in sorted(glob.glob(os.path.join(log_root or LOG_ROOT, "*", "summary.json"))):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (IOError, ValueError):
            continue
        if d.get("simulated") or not d.get("torque_calls"):
            continue
        last = (d["run_id"], "해제" if d.get("mode") == "torque_off" and d.get("end_torque") == "해제" else "켜기")
    head = "현재 토크 상태: 확인 불가 (Arm_Lib에 토크 상태 읽기 기능 없음). 이 실행은 토크 명령을 보내지 않고, 종료 시 해제하지 않음. "
    if last is None:
        return head + "이 프로젝트 로그(robot/logs)에 토크 명령 기록 없음 (이전 경로 기록은 SERVO_TEST_NOTES.md 참고)"
    return head + ("로그상 마지막 토크 명령: {} '{}'. "
                   "그 뒤 전원을 껐다 켰거나 다른 프로그램을 썼다면 이 추정은 틀릴 수 있음".format(last[0], last[1]))


# ---------------------------------------------------------------- 요약·관찰
def write_summary(run_dir, data):
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    r = data.get("result") or {}
    lines = ["# DOFBOT 시험 실행 요약", "", "- 실행: {}".format(data["run_id"]), "- 모드: {}".format(data["mode"]),
             "- 이동 명령 {}회, 토크 명령 {}회".format(data.get("write_calls"), data.get("torque_calls")), ""]
    if data.get("simulated"):
        lines += ["> 가짜 장치 시뮬레이션 결과 (실제 하드웨어 아님)", ""]
    if data["mode"] == "range" and r:
        lines += ["| 항목 | 값 |", "|---|---|"]
        for k, v in [("서보", r.get("servo")), ("시험", r.get("test")), ("시험 자세", r.get("pose")),
                     ("API 허용 범위", r.get("api_range")), ("목표 범위", r.get("target_range")),
                     ("최종 승인 범위", r.get("approved_range") or "미승인"),
                     ("시작 각도 (실측)", r.get("measured_start_deg")),
                     ("준비 보정 (시험 아님)", r.get("start_correction", "-")),
                     ("관찰 확인 지점 (단계: 종류)", r.get("checkpoints") or "-"),
                     ("통과한 목표 지점", r.get("reached_points")),
                     ("실측 도달 최소·최대 (통과 목표 기준)", "{} ~ {}".format(r.get("reached_min"), r.get("reached_max"))),
                     ("최대 오차(도)", r.get("max_abs_error_deg")),
                     ("실패·확인 불가 단계", "; ".join(r.get("fail_rows", [])) or "없음"),
                     ("미도달·미시험 구간", "; ".join(r.get("gaps", [])) or "없음"),
                     ("시작 자세 복귀", "예" if r.get("returned") else "아니오"), ("되돌림(예외)", r.get("backoff", "-")),
                     ("판정", r.get("verdict")), ("중단 이유", r.get("stop_reason") or "-"),
                     ("종료 토크", data.get("end_torque"))]:
            lines.append("| {} | {} |".format(k, str(v).replace("|", "/")))
        lines += ["", "> 통과는 시험한 목표 지점에서의 결과이며, 지점 사이 모든 연속 각도의 동작을 보장하지 않는다.",
                  "> 도달 실패 지점을 기계적 한계로 단정하지 않는다. 전류·토크 피드백이 없어 과부하는 자동 감지하지 못한다.",
                  "", "## 사용자 관찰 항목 (기록: python3 servo_check.py --observe {} --text \"...\")".format(data["run_id"]), ""]
        lines += ["- [ ] " + x for x in USER_OBSERVATION_ITEMS]
    elif data["mode"] == "to_pose" and r:
        lines += ["| 항목 | 값 |", "|---|---|"]
        for k, v in [("자세", r.get("pose")), ("시작", r.get("start")), ("계획", r.get("planned")),
                     ("최종", r.get("final")), ("판정", r.get("verdict")), ("실패 지점", r.get("fail_point")),
                     ("중단 이유", r.get("stop_reason")), ("종료 토크", data.get("end_torque"))]:
            lines.append("| {} | {} |".format(k, str(v).replace("|", "/")))
    if data["mode"].startswith("batch") and r:
        import servo_report
        lines += ["## 일괄 검증: {}".format(r.get("verdict")), "",
                  "- 토크 상태: {}".format(r.get("torque")), "- 시작 6개 각도: {}".format(r.get("start")),
                  "- 종료 6개 각도: {}".format(r.get("final")), "- 중단 이유: {}".format(r.get("stop_reason") or "-"), "",
                  "### 단계별 진행", "", "| 단계 | 상태 | 판정 | 비고 |", "|---|---|---|---|"]
        for x in r.get("items", []):
            rr = x.get("result") or {}
            lines.append("| {} | {} | {} | {} |".format(x["item"], x["status"], rr.get("verdict", "-"),
                                                         str(rr.get("stop_reason") or "-").replace("|", "/")))
        lines += [""] + servo_report.render(data_cfg(data), servo_report.expand([dict(data, _dir=run_dir)]), detail=False)
        if r.get("plan_lines"):
            lines += ["", "### 실행 전 계획", ""] + ["    " + l for l in r["plan_lines"]]
    for extra in data.get("extra_lines", []):
        lines.append(extra)
    if data.get("observations"):
        lines += ["", "## 기록된 사용자 관찰", "", "| 시각 | 단계 | 서보 | 지점 | 결과 | 실측 각도 | 메모 |",
                  "|---|---|---|---|---|---|---|"]
        for o in data["observations"]:
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                o["time"], o.get("test") or "-", o.get("servo") or "-", o.get("kind") or "실행 후 기록",
                ("계속" if o.get("ok") else "중단") if o.get("in_run") else "-",
                fmt_angles(o["angles"]) if o.get("angles") else "-", str(o.get("text") or "").replace("|", "/")))
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def data_cfg(data):
    return data.get("config") or load_config()


def add_observation(run_id, text, servo=None):
    run_dir = os.path.join(LOG_ROOT, run_id)
    with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("observations", []).append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "text": text,
                                                "servo": servo})
    write_summary(run_dir, data)
    print("관찰 기록: {} -> {}".format(run_id, text))
    return 0


# ---------------------------------------------------------------- 읽기 전용 계획
def dry_run(arm, cfg, log, only_servo=None, only_test=None):
    s = cfg["settings"]
    log.info("=== 읽기 전용: 이동·토크 명령을 보내지 않습니다 ===")
    angles = {}
    extra = ["", "## 현재 상태", "", "| 서보 | 각도 | 원시값 | 상태 |", "|---|---|---|---|"]
    for sid in SERVO_IDS:
        try:
            a = arm.read_angle(sid)
            raw = arm.read_raw(sid)
            angles[sid] = a
            log.info("서보 %d: %d도, 원시 %s (%s)", sid, a, raw.get("raw"), raw["note"])
            extra.append("| {} | {} | {} | {} |".format(sid, a, raw.get("raw"), raw["note"]))
        except ArmFault as e:
            angles[sid] = None
            log.error("서보 %d: %s", sid, e)
            extra.append("| {} | 읽기 실패 | - | {} |".format(sid, e))
    extra += ["", "## 시험 계획", "",
              "| 서보 | 시험 | 자세 | API 범위 | 목표 범위 | 최종 승인 범위 | 단계 수 | 예상 시간 | 관찰 지점 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for sid in SERVO_IDS:
        if only_servo and sid != only_servo:
            continue
        for t in cfg["tests"].get(str(sid), []):
            if only_test and t["name"] != only_test:
                continue
            start = pose_angles(cfg, t["pose"])[sid]
            if not (isinstance(t.get("min"), int) and isinstance(t.get("max"), int)):
                log.info("서보 %d '%s': 범위 미확정 (%s~%s) — %s", sid, t["name"], t.get("min"), t.get("max"), t.get("pending"))
                continue
            pts = plan_range_test(start, t["min"], t["max"], t.get("first", "min"), s, t.get("precheck_deltas", []))
            cps = range_checkpoints(pts, start, t["min"], t["max"], t.get("observe"), s)
            est = estimate_sec(pts, start, s)
            appr = "{}~{}".format(t["min"], t["max"]) if t.get("approved") else "미승인"
            cpt = ", ".join("{}도 후 {}".format(pts[i - 1][1], k) for i, (k, _) in sorted(cps.items())) or "없음"
            log.info("서보 %d '%s': 자세 %s(시작 %d도), API %s, 목표 %s, 최종 승인 %s, %d단계 약 %.0f초",
                     sid, t["name"], t["pose"], start, API_RANGE[sid], t.get("target"), appr, len(pts), est)
            log.info("   경로: %s", path_str(pts))
            log.info("   관찰 확인: %s", cpt)
            extra.append("| {} | {} | {} | {}~{} | {} | {} | {} | {:.0f}s | {} |".format(
                sid, t["name"], t["pose"], API_RANGE[sid][0], API_RANGE[sid][1], t.get("target"), appr,
                len(pts), est, cpt))
    log.info("이동 명령 %d회, 토크 명령 %d회 (0이어야 함)", arm.write_calls, arm.torque_calls)
    return angles, extra


# ---------------------------------------------------------------- 메인
def make_confirm(args, log, key):
    def confirm(msg):
        log.info(msg)
        if args.dry_run:
            log.info("--dry-run: 명령 없이 종료")
            return False
        if args.yes:
            log.info("확인 생략 (--yes: 실행 승인으로 대신함). 승인된 범위 안에서는 중간 확인 없이 진행")
            return True
        try:
            ans = input("실행하려면 '{}' 입력: ".format(key))
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        return ans.strip() == key
    return confirm


def interactive_observe(title, question):
    """관찰 확인 입력. 'y [메모]' 계속, 'n [메모]' 중단. 다른 입력은 다시 묻는다. 입력 종료(EOF)는 중단."""
    print("\n" + "=" * 70)
    print(title)
    print("  " + question)
    print("  (대기 중에는 새 명령을 보내지 않습니다. 이미 보낸 이동은 끝난 상태입니다.)")
    while True:
        try:
            ans = input("  다음 구간 진행: y [메모] / 전체 중단: n [메모] > ").strip()
        except EOFError:
            print()
            return False, "입력 종료(EOF)"
        word, _, memo = ans.partition(" ")
        if word == "y":
            return True, memo.strip()
        if word == "n":
            return False, memo.strip()
        print("  진행하려면 'y' 또는 'y 메모', 중단하려면 'n' 또는 'n 메모'를 입력하세요. (다른 입력은 진행하지 않음)")


def release_torque(arm, args, log, cfg):
    log.warning("토크 해제는 6개 서보 전체에 적용되어 팔이 처지거나 쓰러질 수 있습니다.")
    if args.yes:
        d = cfg["settings"]["release_delay_sec"]
        log.warning("%.0f초 뒤 해제. 팔을 받쳐 주세요.", d)
        time.sleep(d)
    else:
        try:
            input("팔을 받친 뒤 Enter (취소: Ctrl+C): ")
        except (EOFError, KeyboardInterrupt):
            print()
            return "유지 (해제 취소)"
    arm.motion_enabled = True
    try:
        arm.set_torque(False)
    except ArmFault as e:
        log.error("토크 해제 실패: %s", e)
        return "해제 실패"
    finally:
        arm.motion_enabled = False
    return "해제"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DOFBOT 서보 1~6 전체 범위 검증")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--servo", type=int, choices=SERVO_IDS)
    p.add_argument("--test", help="시험 이름 (config tests)")
    p.add_argument("--to-pose", help="승인된 시험 자세로 이동")
    p.add_argument("--test-all", action="store_true", help="일괄 검증: A -> 1~6번 -> A (계획 확인 1회)")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--observe", metavar="RUN_ID")
    p.add_argument("--text")
    p.add_argument("--report", action="store_true")
    p.add_argument("--validate-inputs", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--torque-off", action="store_true")
    p.add_argument("--config", default=CONFIG_PATH)
    return p.parse_args(argv)


def _sigterm(signum, frame):
    raise KeyboardInterrupt()


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.validate_inputs or args.self_test:
        import servo_check_tests as t
        return t.main_validate(cfg) if args.validate_inputs else t.main_selftest(cfg)
    if args.report:
        import servo_report
        return servo_report.main(cfg)
    if args.observe:
        return add_observation(args.observe, args.text or "", args.servo)
    if args.test and not args.servo:
        print("--test에는 --servo가 필요합니다.")
        return 2
    signal.signal(signal.SIGTERM, _sigterm)
    moving = (args.test_all or args.to_pose or args.test) and not args.dry_run
    if moving and not sys.stdin.isatty():
        print("실제 실행은 관찰 확인 입력이 필요해 터미널(대화형)에서만 시작합니다. 명령 없음.")
        return 2

    if args.test_all:
        tag = "all{}".format("_dryrun" if args.dry_run else "")
    elif args.torque_off:
        tag = "torqueoff"
    elif args.to_pose:
        tag = "pose{}{}".format(args.to_pose, "_dryrun" if args.dry_run else "")
    elif args.test:
        tag = "s{}_{}{}".format(args.servo, args.test, "_dryrun" if args.dry_run else "")
    else:
        tag = "dryrun"
    run_dir = make_run_dir(tag)
    run_id = os.path.basename(run_dir)
    log = setup_logging(run_dir)
    log.info("실행 %s, 옵션 %s", run_id, vars(args))
    log.info("설정 %s", json.dumps(cfg["settings"], ensure_ascii=False))

    from Arm_Lib import Arm_Device
    try:
        dev = Arm_Device()
    except (IOError, OSError) as e:
        log.error("Arm_Device 초기화 실패: %s (명령 없음)", e)
        return 1
    arm = SafeArm(dev, cfg["settings"], log, motion_enabled=False)
    stop_path = os.path.join(HERE, cfg["settings"]["stop_file"])
    data = {"run_id": run_id, "simulated": False, "end_torque": "유지 (해제 명령 없음)"}
    rc = 0
    try:
        if args.test_all:
            data["mode"] = "batch"
            data["config"] = cfg
            ctx = Context(arm, cfg, log, run_dir, run_id, stop_path=stop_path, observe_fn=interactive_observe)
            try:
                r = run_all(ctx, make_confirm(args, log, "ALL"))
            finally:
                ctx.close()
            data["result"] = r
            data["observations"] = ctx.observations
            if args.dry_run:
                data["mode"] = "batch_dryrun"
            rc = 0 if r["verdict"].startswith("6개") or args.dry_run else 1
            log.info("종료 정책: 토크 유지 (해제 명령 없음)")
        elif args.torque_off:
            data["mode"] = "torque_off"
            data["end_torque"] = release_torque(arm, args, log, cfg)
        elif args.to_pose or args.test:
            ctx = Context(arm, cfg, log, run_dir, run_id, stop_path=stop_path, observe_fn=interactive_observe)
            try:
                if args.to_pose:
                    data["mode"] = "to_pose"
                    r = run_to_pose(ctx, args.to_pose, make_confirm(args, log, args.to_pose))
                    ok = r["verdict"] == PASS
                else:
                    data["mode"] = "range"
                    if args.dry_run:
                        data["extra_lines"] = dry_run(arm, cfg, log, args.servo, args.test)[1]
                    r = run_range_test(ctx, args.servo, args.test, make_confirm(args, log, str(args.servo)))
                    ok = r["verdict"] == V_FULL
            finally:
                ctx.close()
            data["result"] = r
            data["observations"] = ctx.observations
            if args.dry_run:
                data["mode"] += "_dryrun"   # 보고서 집계에서 제외
            rc = 0 if ok or args.dry_run else 1
            log.info("판정: %s%s", r["verdict"], " / " + r["stop_reason"] if r.get("stop_reason") else "")
            log.info("종료 정책: 토크 유지 (해제 명령 없음)")
        else:
            data["mode"] = "dry_run"
            data["extra_lines"] = dry_run(arm, cfg, log)[1]
    except KeyboardInterrupt:
        log.warning("Ctrl+C: 추가 명령 없이 종료")
        rc = 1
        data.setdefault("mode", "interrupted")
    data["write_calls"] = arm.write_calls
    data["torque_calls"] = arm.torque_calls
    write_summary(run_dir, data)
    log.info("로그 폴더: %s", run_dir)
    return rc


if __name__ == "__main__":
    sys.exit(main())
