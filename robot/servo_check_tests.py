#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""하드웨어 없이 실행하는 검증 (servo_check.py --validate-inputs / --self-test).

- 실제 Arm_Lib를 import하지 않는다. 가짜 장치(FakeDevice)만 사용한다.
- --validate-inputs: 범위 밖 입력이 안전 계층에서 거부되고, 그때 쓰기 함수가 호출되지 않는지 확인.
- --self-test: 오류 주입(I2C 오류 출력, None 읽기, 도달 실패, 다른 서보 변화, Ctrl+C 등) 시
  시험이 중단되고 그 뒤로 이동 명령이 나가지 않는지 확인.
"""

import copy
import csv
import os
import sys

import servo_check as sc
from dofbot_safety import API_RANGE, RAW_RANGE, INVERTED, SafeArm, SafetyRejected, ArmFault


class FakeClock(object):
    def __init__(self):
        self.t = 1000.0

    def now(self):
        return self.t

    def sleep(self, d):
        self.t += max(0.0, d)


def angle_to_raw(sid, angle):
    lo, hi = RAW_RANGE[sid]
    alo, ahi = API_RANGE[sid]
    a = 180 - angle if sid in INVERTED else angle
    return int((hi - lo) * a / float(ahi - alo) + lo)


class FakeBus(object):
    def __init__(self, dev):
        self.dev = dev
        self.req = None

    def write_byte_data(self, addr, reg, val):
        self.dev.bus_log.append(("write_byte", reg, val))
        if 0x31 <= reg <= 0x36:
            self.req = reg - 0x30
        else:
            self.dev.forbidden_bus_writes += 1

    def read_word_data(self, addr, reg):
        raw = self.dev.raw(self.req)
        if raw == 0:
            return 0
        return ((raw & 0xff) << 8) | (raw >> 8 & 0xff)

    def write_i2c_block_data(self, *a):
        self.dev.forbidden_bus_writes += 1


class FakeDevice(object):
    """Arm_Device 흉내. 쓰기는 즉시 목표로 이동 (stuck이면 무시)."""

    def __init__(self, pos=None, faults=None):
        self.addr = 0x15
        self.pos = dict(pos or {1: 90, 2: 90, 3: 90, 4: 90, 5: 90, 6: 90})
        self.faults = faults or {}
        self.bus = FakeBus(self)
        self.bus_log = []
        self.writes = []
        self.torque = []
        self.reads = 0
        self.forbidden_bus_writes = 0
        self.raw_override = dict(self.faults.get("raw_override", {}))

    def raw(self, sid):
        if sid in self.raw_override:
            return self.raw_override[sid]
        return angle_to_raw(sid, self.pos[sid])

    def Arm_serial_servo_read(self, sid):
        self.reads += 1
        f = self.faults
        nw = len(self.writes)
        if f.get("interrupt_after_writes") is not None and nw >= f["interrupt_after_writes"]:
            raise KeyboardInterrupt()
        if f.get("read_none_after_writes") is not None and nw >= f["read_none_after_writes"] \
                and sid == f.get("servo"):
            self.raw_override[sid] = 0
            return None
        if f.get("read_i2c_after_writes") is not None and nw >= f["read_i2c_after_writes"]:
            print("Arm_serial_servo_read I2C error")
            return None
        if f.get("oob_after_writes") is not None and nw >= f["oob_after_writes"] and sid == f.get("servo"):
            return 200
        raw = self.raw(sid)
        if raw == 0:
            return None
        lo, hi = RAW_RANGE[sid]
        alo, ahi = API_RANGE[sid]
        a = int((ahi - alo) * (raw - lo) / float(hi - lo))
        if a < alo or a > ahi:
            return None
        return 180 - a if sid in INVERTED else a

    def Arm_serial_servo_write(self, sid, angle, t):
        self.writes.append((sid, angle, t))
        f = self.faults
        if f.get("write_i2c_on") == len(self.writes):
            print("Arm_serial_servo_write I2C error")
            return
        if f.get("stuck") == sid:
            return
        lim = f.get("limit", {}).get(sid)
        if lim:                       # 가짜 기구 간섭: 이 범위 밖으로는 못 감
            angle = max(lim[0], min(lim[1], angle))
        self.pos[sid] = angle
        st = f.get("stop_after_writes")
        if st and len(self.writes) == st[0]:
            open(st[1], "w").close()  # 사용자가 STOP 파일을 만든 상황
        d = f.get("drift")
        if d and len(self.writes) == d[0]:
            self.pos[d[1]] += d[2]
        de = f.get("drift_each")
        if de:
            self.pos[de[0]] += de[1]

    def Arm_serial_set_torque(self, on):
        self.torque.append(on)
        d = f = self.faults.get("torque_shift")
        if d:
            self.pos[d[0]] += d[1]


class NullLog(object):
    def __init__(self, sink=None):
        self.lines = sink if sink is not None else []

    def _w(self, lvl, msg, *a):
        self.lines.append("{} {}".format(lvl, msg % a if a else msg))
    def info(self, m, *a): self._w("INFO", m, *a)
    def warning(self, m, *a): self._w("WARN", m, *a)
    def error(self, m, *a): self._w("ERROR", m, *a)
    def debug(self, m, *a): self._w("DEBUG", m, *a)


# ---------------------------------------------------------------- --validate-inputs
def main_validate(cfg):
    run_dir = sc.make_run_dir("validate")
    log = sc.setup_logging(run_dir)
    s = cfg["settings"]
    log.info("=== 범위 밖 입력 거부 시험 (하드웨어 미사용, Arm_Lib import 안 함) ===")
    dev = FakeDevice()
    clock = FakeClock()
    arm = SafeArm(dev, s, NullLog(), motion_enabled=True, clock=clock.now, sleep=clock.sleep)

    cur = 90
    allowed = (80, 100)
    nan, inf = float("nan"), float("inf")
    cases = [
        # (설명, servo, angle, time_ms, allowed, current)
        ("서보 번호 0", 0, 90, 1000, allowed, cur),
        ("서보 번호 7", 7, 90, 1000, allowed, cur),
        ("서보 번호 -1", -1, 90, 1000, allowed, cur),
        ("서보 번호 문자열 '1'", "1", 90, 1000, allowed, cur),
        ("서보 번호 실수 1.0", 1.0, 90, 1000, allowed, cur),
        ("서보 번호 True", True, 90, 1000, allowed, cur),
        ("서보 번호 None", None, 90, 1000, allowed, cur),
        ("각도 -1 (API 최소 미만)", 1, -1, 1000, (-10, 10), 0),
        ("각도 181 (서보1 API 최대 초과)", 1, 181, 1000, (170, 190), 180),
        ("각도 271 (서보5 API 최대 초과)", 5, 271, 1000, (260, 280), 270),
        ("각도 181 (서보6 API 최대 초과)", 6, 181, 1000, (170, 190), 180),
        ("각도 79 (허용 범위 미만)", 1, 79, 1000, allowed, 85),
        ("각도 101 (허용 범위 초과)", 1, 101, 1000, allowed, 95),
        ("허용 범위 미설정", 1, 90, 1000, None, cur),
        ("각도 실수 90.5", 1, 90.5, 1000, allowed, cur),
        ("각도 NaN", 1, nan, 1000, allowed, cur),
        ("각도 무한대", 1, inf, 1000, allowed, cur),
        ("각도 문자열 '90'", 1, "90", 1000, allowed, cur),
        ("각도 None", 1, None, 1000, allowed, cur),
        ("각도 True", 1, True, 1000, (0, 10), 1),
        ("이동 시간 0", 1, 92, 0, allowed, cur),
        ("이동 시간 -100", 1, 92, -100, allowed, cur),
        ("이동 시간 최소 미만 ({})".format(s["min_move_ms"] - 1), 1, 92, s["min_move_ms"] - 1, allowed, cur),
        ("이동 시간 최대 초과 ({})".format(s["max_move_ms"] + 1), 1, 92, s["max_move_ms"] + 1, allowed, cur),
        ("이동 시간 70000 (16비트 넘침)", 1, 92, 70000, allowed, cur),
        ("이동 시간 실수 1000.0", 1, 92, 1000.0, allowed, cur),
        ("이동 시간 문자열", 1, 92, "1000", allowed, cur),
        ("이동 시간 None", 1, 92, None, allowed, cur),
        ("1회 이동량 초과 ({}도)".format(s["max_step_deg"] + 1), 1, 80 + s["max_step_deg"] + 1, 5000, (0, 180), 80),
        ("속도 초과 (10도/500ms)", 1, 100, 500, allowed, 90),
        ("현재 각도 None (읽기 실패 상태)", 1, 92, 1000, allowed, None),
    ]
    rows = []
    ok_all = True
    for desc, sid, ang, t, alw, c in cases:
        before_w, before_dev = arm.write_calls, len(dev.writes)
        try:
            arm.move(sid, ang, t, alw, c)
            outcome, reason = "통과됨(문제)", "거부되지 않음"
        except SafetyRejected as e:
            outcome, reason = "거부", str(e)
        except Exception as e:  # 다른 예외도 안전 계층 실패로 본다
            outcome, reason = "예상 밖 예외", "{}: {}".format(type(e).__name__, e)
        wrote = len(dev.writes) - before_dev
        ok = outcome == "거부" and wrote == 0 and arm.write_calls == before_w
        ok_all &= ok
        rows.append({"case": desc, "servo": repr(sid), "angle": repr(ang), "time_ms": repr(t),
                     "allowed": repr(alw), "outcome": outcome, "hw_write_calls": wrote,
                     "verdict": "OK" if ok else "FAIL", "reason": reason})
        log.info("[%s] %-32s -> %s, 하드웨어 쓰기 %d회 (%s)", "OK" if ok else "FAIL", desc, outcome, wrote, reason)

    # 대조군: 올바른 입력은 실제로 쓰기가 호출돼야 위 결과가 의미 있다
    before_dev = len(dev.writes)
    try:
        arm.move(1, 95, 1000, allowed, 90)
        ctrl_ok = len(dev.writes) - before_dev == 1
    except Exception as e:
        ctrl_ok = False
        log.error("대조군 실패: %s", e)
    ok_all &= ctrl_ok
    rows.append({"case": "대조군: 올바른 입력 (서보1 90->95, 1000ms)", "servo": "1", "angle": "95",
                 "time_ms": "1000", "allowed": repr(allowed), "outcome": "허용",
                 "hw_write_calls": len(dev.writes) - before_dev, "verdict": "OK" if ctrl_ok else "FAIL",
                 "reason": "가짜 장치 쓰기 1회 호출 확인"})
    log.info("[%s] 대조군: 올바른 입력은 가짜 장치 쓰기 1회 호출", "OK" if ctrl_ok else "FAIL")

    # 명령 비활성(dry-run) 상태에서는 올바른 입력도 거부
    arm2 = SafeArm(FakeDevice(), s, NullLog(), motion_enabled=False, clock=clock.now, sleep=clock.sleep)
    gate_ok = True
    for fn, desc in ((lambda: arm2.move(1, 95, 1000, allowed, 90), "dry-run 상태 이동"),
                     (lambda: arm2.set_torque(True), "dry-run 상태 토크 켜기"),
                     (lambda: arm2.set_torque(False), "dry-run 상태 토크 해제")):
        try:
            fn()
            ok = False
        except SafetyRejected:
            ok = True
        ok = ok and not arm2.dev.writes and not arm2.dev.torque
        gate_ok &= ok
        rows.append({"case": desc, "outcome": "거부" if ok else "통과됨(문제)", "hw_write_calls": len(arm2.dev.writes),
                     "verdict": "OK" if ok else "FAIL", "reason": "motion_enabled=False"})
        log.info("[%s] %s 거부, 쓰기 0회 / 토크 0회", "OK" if ok else "FAIL", desc)
    ok_all &= gate_ok

    no_armlib = "Arm_Lib" not in sys.modules
    ok_all &= no_armlib
    log.info("[%s] 실제 Arm_Lib 모듈 미로드 (하드웨어 접근 불가 상태에서 시험)", "OK" if no_armlib else "FAIL")
    log.info("[%s] 가짜 버스의 위치·토크 레지스터 쓰기 %d회", "OK" if dev.forbidden_bus_writes == 0 else "FAIL",
             dev.forbidden_bus_writes)

    with open(os.path.join(run_dir, "validation.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "servo", "angle", "time_ms", "allowed", "outcome",
                                          "hw_write_calls", "verdict", "reason"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    n_ok = sum(1 for r in rows if r["verdict"] == "OK")
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# 범위 밖 입력 거부 시험 (하드웨어 미사용)\n\n")
        f.write("- 결과: {}/{} OK, Arm_Lib 미로드: {}\n\n".format(n_ok, len(rows), no_armlib))
        f.write("| 사례 | 결과 | 쓰기 호출 | 판정 | 이유 |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write("| {} | {} | {} | {} | {} |\n".format(r["case"], r["outcome"], r["hw_write_calls"],
                                                      r["verdict"], r["reason"].replace("|", "/")))
    log.info("=== %d/%d OK — %s ===", n_ok, len(rows), "전체 통과" if ok_all else "실패 있음")
    log.info("로그 폴더: %s", run_dir)
    return 0 if ok_all else 1


# ---------------------------------------------------------------- --self-test
A_POSE = {1: 82, 2: 90, 3: 90, 4: 90, 5: 88, 6: 162}


def sim_cfg(cfg, approve=True):
    c = copy.deepcopy(cfg)
    for name in c["poses"]:
        c["poses"][name]["approved"] = approve
    for tests in c["tests"].values():
        for t in tests:
            t["approved"] = approve
    return c


def fake_read_pose(pose):
    """가짜 장치의 읽기 절삭을 반영한 '읽힌' 자세 (2·3·4는 반전 후 절삭)."""
    d = FakeDevice(pos=pose)
    return {k: d.Arm_serial_servo_read(k) for k in pose}


def make_ctx(cfg, pos, faults=None, stop_path=None):
    clock = FakeClock()
    dev = FakeDevice(pos=pos, faults=faults)
    log = NullLog()
    arm = SafeArm(dev, cfg["settings"], log, motion_enabled=False, clock=clock.now, sleep=clock.sleep)
    ctx = sc.Context(arm, cfg, log, None, "sim", clock=clock.now, sleep=clock.sleep, stop_path=stop_path)
    return ctx, dev


def sim_pose_for(cfg, pose_name):
    """시험 자세 목표가 가짜 장치에서 그대로 읽히도록 cfg의 자세 각도를 읽힌 값으로 맞춘다."""
    pose = sc.pose_angles(cfg, pose_name)
    readp = fake_read_pose(pose)
    cfg["poses"][pose_name]["angles"] = {str(k): v for k, v in readp.items()}
    return pose


def simulate_range(cfg, servo, test, faults=None, pos=None, stop_path=None):
    c = copy.deepcopy(cfg)
    t = sc.find_test(c, servo, test)
    pose = sim_pose_for(c, t["pose"]) if pos is None else pos
    ctx, dev = make_ctx(c, pose, faults, stop_path)
    r = sc.run_range_test(ctx, servo, test, lambda m: True)
    return r, dev, ctx, c


def main_selftest(cfg):
    import tempfile
    run_dir = sc.make_run_dir("selftest")
    log = sc.setup_logging(run_dir)
    log.info("=== 가짜 장치 시뮬레이션 (하드웨어 미사용) ===")
    s = cfg["settings"]
    results = []

    def check(name, cond, detail):
        results.append((name, bool(cond), detail))
        log.info("[%s] %s — %s", "OK" if cond else "FAIL", name, detail)

    tmp = tempfile.mkdtemp(prefix="servo_selftest_")
    ca = sim_cfg(cfg)

    # 1. 미승인
    r, dev, *_ = simulate_range(sim_cfg(cfg, approve=False), 1, "full")
    check("미승인 시험은 거부 (명령 0)", r["verdict"] == sc.V_NONE and not dev.writes and not dev.torque, r["stop_reason"])

    # 2. 자세 불일치
    r, dev, *_ = simulate_range(ca, 1, "full", pos={1: 82, 2: 90, 3: 60, 4: 90, 5: 88, 6: 162})
    check("시험 자세 불일치 거부 (명령 0)", r["verdict"] == sc.V_NONE and not dev.writes, r["stop_reason"])

    # 3. 정상 전체 범위 (모든 시험)
    for sid in sc.SERVO_IDS:
        for t in ca["tests"][str(sid)]:
            r, dev, ctx, c = simulate_range(ca, sid, t["name"])
            tg = [w[1] for w in dev.writes]
            seq = [r["start_deg"]] + tg
            gaps = [abs(b - a) for a, b in zip(seq, seq[1:])]
            # 미지의 끝점(시작 각도가 아닌 끝점)으로 다가가는 단계만 본다
            unknown_ends = [e for e in (t["min"], t["max"]) if e != r["start_deg"]]
            approach = [abs(b - a) for a, b in zip(seq, seq[1:])
                        if min(abs(b - e) for e in unknown_ends) < min(abs(a - e) for e in unknown_ends)
                        and min(abs(b - e) for e in unknown_ends) < s["end_zone_deg"]]
            ok = (r["verdict"] == sc.V_FULL and r["reached_min"] == t["min"] and r["reached_max"] == t["max"]
                  and r["returned"] and set(w[0] for w in dev.writes) == {sid}
                  and all(t["min"] <= x <= t["max"] for x in tg) and max(gaps) <= s["max_step_deg"]
                  and all(x <= s["end_step_deg"] for x in approach) and tg[-1] == r["start_deg"])
            check("정상 시험 서보{} '{}' {}~{}".format(sid, t["name"], t["min"], t["max"]), ok,
                  "{} / {}단계, 도달 {}~{}, 최대 간격 {}, 끝점 접근 간격 최대 {}, 복귀 {}".format(
                      r["verdict"], len(tg), r["reached_min"], r["reached_max"], max(gaps),
                      max(approach) if approach else "-", r["returned"]))

    # 4. 기계 간섭(가짜): 6번이 170도 이상 못 감 -> 실패, 이후 명령 없음, 170 넘는 구간 미도달
    r, dev, *_ = simulate_range(ca, 6, "full", faults={"limit": {6: (0, 170)}})
    fail_idx = [i for i, w in enumerate(dev.writes) if w[1] > 172]
    check("도달 실패 -> 실패, 그 뒤 명령 없음", r["verdict"] == sc.V_FAIL and len(fail_idx) == 1
          and fail_idx[0] == len(dev.writes) - 1 and not r["returned"],
          "쓰기 {}회, 마지막 목표 {}, 이유 {}".format(len(dev.writes), dev.writes[-1][1], r["stop_reason"]))
    check("실측 도달 최대 = 마지막 통과 목표 (읽기값 집계 아님)", r["reached_max"] is not None and r["reached_max"] <= 172,
          "도달 {}~{}, 미도달 {}".format(r["reached_min"], r["reached_max"], r["gaps"]))
    check("실패 사유에 '기계적 한계로 단정하지 않음'", "단정하지 않음" in (r["stop_reason"] or ""), r["stop_reason"])

    # 5. 같은 상황 + backoff 승인 -> 정확히 1회 되돌림
    cb = copy.deepcopy(ca)
    sc.find_test(cb, 6, "full")["backoff_on_reach_fail"] = True
    r2, dev2, *_ = simulate_range(cb, 6, "full", faults={"limit": {6: (0, 170)}})
    check("backoff 승인 시 마지막 통과 각도로 1회만 되돌림", len(dev2.writes) == len(dev.writes) + 1
          and dev2.writes[-1][1] == r2["reached_max"], "되돌림 {}".format(r2.get("backoff")))

    # 6~8. 읽기 None / I2C 출력 / 다른 관절 누적 변화
    r, dev, *_ = simulate_range(ca, 1, "full", faults={"read_none_after_writes": 5, "servo": 1})
    check("읽기 None -> 실패, 추가 명령 없음", r["verdict"] == sc.V_FAIL and len(dev.writes) == 5, r["stop_reason"])
    r, dev, *_ = simulate_range(ca, 1, "full", faults={"write_i2c_on": 7})
    check("쓰기 I2C 오류 출력 -> 실패, 추가 명령 없음", r["verdict"] == sc.V_FAIL and len(dev.writes) == 7, r["stop_reason"])
    r, dev, *_ = simulate_range(ca, 1, "full", faults={"drift_each": (2, -1)})
    check("다른 관절이 단계마다 1도씩 처짐 -> 누적 변화로 실패", r["verdict"] == sc.V_FAIL and len(dev.writes) <= 5
          and "다른 관절" in (r["stop_reason"] or ""), "쓰기 {}회에서 중단, {}".format(len(dev.writes), r["stop_reason"]))

    # 9. STOP 파일 (사용자 중단)
    sp = os.path.join(tmp, "STOP")
    r, dev, *_ = simulate_range(ca, 5, "full", faults={"stop_after_writes": (10, sp)}, stop_path=sp)
    check("STOP 파일 -> 일부 범위만 검증, 추가 명령 없음", r["verdict"] == sc.V_PARTIAL and len(dev.writes) == 10
          and r["stop_kind"] == "사용자 중단", "쓰기 {}회, 도달 {}~{}".format(len(dev.writes), r["reached_min"], r["reached_max"]))
    r, dev, *_ = simulate_range(ca, 5, "full", stop_path=sp)
    check("STOP 파일이 남아 있으면 시작 거부", r["verdict"] == sc.V_NONE and not dev.writes, r["stop_reason"])
    os.remove(sp)

    # 10. Ctrl+C
    r, dev, *_ = simulate_range(ca, 1, "full", faults={"interrupt_after_writes": 3})
    check("Ctrl+C -> 일부 범위만 검증, 추가 명령 없음", r["verdict"] == sc.V_PARTIAL and len(dev.writes) == 3, r["stop_reason"])

    # 11. 자세 이동 A -> P2_high -> A
    c = copy.deepcopy(ca)
    readA = fake_read_pose(A_POSE)
    c["poses"]["A"]["angles"] = {str(k): v for k, v in readA.items()}
    ctx, dev = make_ctx(c, dict(A_POSE))
    r = sc.run_to_pose(ctx, "P2_high", lambda m: True)
    order = [w[0] for w in dev.writes]
    first4 = order.index(4) if 4 in order else -1
    check("자세 이동 A->P2_high: 3번 먼저, 그 다음 4번, 다른 서보 명령 없음",
          r["verdict"] == sc.PASS and set(order) == {3, 4} and order[:first4] == [3] * first4 and first4 > 0,
          "순서 {}".format(order))
    r = sc.run_to_pose(ctx, "A", lambda m: True)
    order2 = [w[0] for w in dev.writes][len(order):]
    check("자세 이동 P2_high->A: 4번 먼저, 그 다음 3번", r["verdict"] == sc.PASS and order2 and order2[0] == 4
          and set(order2) == {3, 4}, "순서 {}".format(order2))

    # 12. dry-run 명령 0
    ctx, dev = make_ctx(ca, dict(A_POSE))
    sc.dry_run(ctx.arm, ca, NullLog())
    check("dry-run 명령 0회", not dev.writes and not dev.torque and dev.forbidden_bus_writes == 0, "쓰기 0, 토크 0")

    # 13. 보고서: 시뮬레이션 요약으로 최종 표 작성
    import servo_report
    orig_root = sc.LOG_ROOT
    sc.LOG_ROOT = tmp
    try:
        def save(r, tag):
            d = os.path.join(tmp, tag)
            os.makedirs(d)
            sc.write_summary(d, {"run_id": tag, "mode": "range", "simulated": False, "result": r,
                                 "write_calls": 0, "torque_calls": 0, "end_torque": "유지"})
        r_ok, *_ = simulate_range(ca, 1, "full")
        save(r_ok, "r1")
        r_low, *_ = simulate_range(ca, 2, "low")
        save(r_low, "r2low")
        r_fail, *_ = simulate_range(ca, 6, "full", faults={"limit": {6: (0, 170)}})
        save(r_fail, "r6")
        rows = servo_report.build_rows(ca, servo_report.collect())
    finally:
        sc.LOG_ROOT = orig_root
    v = {row["servo"]: row["verdict"] for row in rows}
    check("보고서 판정: 1=완료, 2=일부(high 미실시), 6=실패, 3=미실시",
          v[1] == sc.V_FULL and v[2] == sc.V_PARTIAL and v[6] == sc.V_FAIL and v[3] == sc.V_NONE, "{}".format(v))

    n_ok = sum(1 for _, ok, _ in results if ok)
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# 가짜 장치 시뮬레이션 결과 (실제 하드웨어 결과 아님)\n\n- {}/{} OK\n\n".format(n_ok, len(results)))
        f.write("| 시험 | 판정 | 내용 |\n|---|---|---|\n")
        for name, ok, d in results:
            f.write("| {} | {} | {} |\n".format(name, "OK" if ok else "FAIL", str(d).replace("|", "/")))
    log.info("=== %d/%d OK ===", n_ok, len(results))
    log.info("로그 폴더: %s", run_dir)
    return 0 if n_ok == len(results) else 1
