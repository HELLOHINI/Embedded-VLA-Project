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


SIM_ONLY_GRIPPER_MAX = 170   # 시뮬레이션 전용 대체값 (실제 승인값 아님)


def sim_cfg(cfg, approve=True):
    c = copy.deepcopy(cfg)
    for tests in c["tests"].values():
        for t in tests:
            if t.get("max") is None and approve:
                t["max"] = SIM_ONLY_GRIPPER_MAX
                t["target"] = [t["min"], SIM_ONLY_GRIPPER_MAX]
                t["basis"] = "시뮬레이션 전용 값"
    for name in c["poses"]:
        c["poses"][name]["approved"] = approve
    for tests in c["tests"].values():
        for t in tests:
            t["approved"] = approve
            if t.get("start_correction"):
                t["start_correction"]["approved"] = approve
    return c


def auto_yes(answers=None, calls=None):
    """가짜 관찰 입력. answers: {(시험 라벨 또는 '', 종류): (계속여부, 메모)}. 기본은 계속."""
    answers = answers or {}
    calls = calls if calls is not None else []

    def fn(title, question):
        calls.append(title)
        for (lab, kind), ans in answers.items():
            if kind in title and (not lab or lab in title):
                return ans
        return True, "sim"
    fn.calls = calls
    return fn


def fake_read_pose(pose):
    """가짜 장치의 읽기 절삭을 반영한 '읽힌' 자세 (2·3·4는 반전 후 절삭)."""
    d = FakeDevice(pos=pose)
    return {k: d.Arm_serial_servo_read(k) for k in pose}


def make_ctx(cfg, pos, faults=None, stop_path=None, observe="yes"):
    clock = FakeClock()
    dev = FakeDevice(pos=pos, faults=faults)
    log = NullLog()
    arm = SafeArm(dev, cfg["settings"], log, motion_enabled=False, clock=clock.now, sleep=clock.sleep)
    ctx = sc.Context(arm, cfg, log, None, "sim", clock=clock.now, sleep=clock.sleep, stop_path=stop_path,
                     observe_fn=auto_yes() if observe == "yes" else observe)
    return ctx, dev


def sim_pose_for(cfg, pose_name):
    """시험 자세 목표가 가짜 장치에서 그대로 읽히도록 cfg의 자세 각도를 읽힌 값으로 맞춘다."""
    pose = sc.pose_angles(cfg, pose_name)
    readp = fake_read_pose(pose)
    cfg["poses"][pose_name]["angles"] = {str(k): v for k, v in readp.items()}
    return pose


def simulate_range(cfg, servo, test, faults=None, pos=None, stop_path=None, observe="yes"):
    c = copy.deepcopy(cfg)
    t = sc.find_test(c, servo, test)
    pose = sim_pose_for(c, t["pose"]) if pos is None else pos
    ctx, dev = make_ctx(c, pose, faults, stop_path, observe)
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

    # 실제 설정의 6번 집게 범위(후보 0~162)로 가짜 장치 시험: 162 초과 명령이 없어야 한다.
    real6 = sc.find_test(cfg, 6, "full")
    if isinstance(real6.get("max"), int):
        r, dev, *_ = simulate_range(sim_cfg(cfg), 6, "full")
        tg = [w[1] for w in dev.writes]
        check("실제 설정 6번 {}~{}: 모든 명령이 범위 안 (가짜 장치)".format(real6["min"], real6["max"]),
              r["verdict"] == sc.V_FULL and tg and max(tg) <= real6["max"] and min(tg) >= real6["min"],
              "{} / 명령 {}회, 최소 {} 최대 {}".format(r["verdict"], len(tg), min(tg) if tg else "-",
                                                  max(tg) if tg else "-"))

    # 아래 시나리오(미확정 거부, 집게 간섭 등)는 6번 max가 null인 고정 기준을 전제로 한다.
    # 실제 설정값과 무관하게 같은 조건으로 판정·중단 로직을 시험하려고 복사본에서만 null로 둔다.
    cfg = copy.deepcopy(cfg)
    sc.find_test(cfg, 6, "full")["max"] = None
    ca = sim_cfg(cfg)

    # 1. 미승인
    r, dev, *_ = simulate_range(sim_cfg(cfg, approve=False), 1, "full")
    check("미승인 시험은 거부 (명령 0)", r["verdict"] == sc.V_NONE and not dev.writes and not dev.torque, r["stop_reason"])

    # 1b. 승인 표시만 있고 범위가 미확정(null)이면 거부 (임의로 채우지 않음)
    cn = copy.deepcopy(cfg)
    for name in cn["poses"]:
        cn["poses"][name]["approved"] = True
    t6 = sc.find_test(cn, 6, "full")
    t6["approved"] = True
    r, dev, *_ = simulate_range(cn, 6, "full")
    check("범위 미확정(null)이면 승인 표시가 있어도 거부", r["verdict"] == sc.V_NONE and not dev.writes, r["stop_reason"])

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

    # 4. 가짜 간섭: 6번이 166도(시작 162도와 시뮬레이션 끝 170도 사이) 넘게 못 감
    #    -> 닫힘 끝 접근 중 도달 실패, 그 명령이 마지막, 복귀 없음
    LIM = 166
    r, dev, *_ = simulate_range(ca, 6, "full", faults={"limit": {6: (0, LIM)}})
    over = [w[1] for w in dev.writes if w[1] > LIM]
    check("도달 실패 -> 실패, 그 뒤 명령 없음", r["verdict"] == sc.V_FAIL and over and dev.writes[-1][1] == max(over)
          and len(over) <= 2 and not r["returned"],
          "쓰기 {}회, 마지막 목표 {}, 이유 {}".format(len(dev.writes), dev.writes[-1][1], r["stop_reason"]))
    check("실측 도달 최대 = 마지막 통과 목표 (읽기값 집계 아님)", r["reached_max"] is not None
          and r["reached_max"] < dev.writes[-1][1] and any(g.startswith("{}~170".format(r["reached_max"])) for g in r["gaps"]),
          "도달 {}~{}, 미도달 {}".format(r["reached_min"], r["reached_max"], r["gaps"]))
    check("실패 사유에 '기계적 한계로 단정하지 않음'", "단정하지 않음" in (r["stop_reason"] or ""), r["stop_reason"])

    # 5. 같은 상황 + backoff 승인 -> 정확히 1회 되돌림
    cb = copy.deepcopy(ca)
    sc.find_test(cb, 6, "full")["backoff_on_reach_fail"] = True
    r2, dev2, *_ = simulate_range(cb, 6, "full", faults={"limit": {6: (0, LIM)}})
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
        r_fail, *_ = simulate_range(ca, 6, "full", faults={"limit": {6: (0, 166)}})
        save(r_fail, "r6")
        rows = servo_report.build_rows(ca, servo_report.collect())
    finally:
        sc.LOG_ROOT = orig_root
    v = {row["servo"]: row["verdict"] for row in rows}
    check("보고서 판정: 1=완료, 2=일부(high 미시험), 6=실패, 3=미시험",
          v[1] == sc.V_FULL and v[2] == sc.V_PARTIAL and v[6] == sc.V_FAIL and v[3] == "미시험", "{}".format(v))

    # ---------------- 일괄 검증 (--test-all)
    now = {1: 82, 2: 93, 3: 89, 4: 90, 5: 88, 6: 162}

    def batch(cfgx, faults=None, stop_path=None, pos=None):
        c = copy.deepcopy(cfgx)
        for name in c["poses"]:
            sim_pose_for(c, name)
        ctx, dev = make_ctx(c, dict(pos or now), faults, stop_path)
        b = sc.run_all(ctx, lambda m: True)
        return b, dev, ctx, c

    # B1. 미확정 항목이 있으면 실행 자체를 거부 (건너뛰지 않음)
    cu = copy.deepcopy(cfg)
    sc.find_test(cu, 3, "full")["approved"] = False     # 하나만 미승인이어도
    b, dev, ctx, c = batch(cu)
    check("일괄: 미승인·미확정 항목이 있으면 실행 거부, 명령 0", b["verdict"] == "실행 안 함" and not dev.writes
          and not dev.torque and all(x["status"] == "미시험" for x in b["items"]), b["stop_reason"][:200])

    # B2. 전부 승인 -> 완주
    b, dev, ctx, c = batch(ca)
    labels = [x["item"] for x in b["items"]]
    test_rows = [r for r in ctx.rows if r.get("phase") in ("precheck", "sweep", "return")]
    wrong = [r for r in test_rows if "s{}_".format(r["servo"]) != r["test"][:len("s{}_".format(r["servo"]))]]
    pose_rows = [r for r in ctx.rows if r.get("phase") == "to_pose"]
    # 자세 전환 안에서 서보가 한 번에 하나씩(연속 구간) 움직였는지
    seq_ok = True
    for lab in set(r["test"] for r in pose_rows):
        ss = [r["servo"] for r in pose_rows if r["test"] == lab]
        blocks = [x for i, x in enumerate(ss) if i == 0 or ss[i - 1] != x]
        seq_ok &= len(blocks) == len(set(blocks))
    order = [int(l[1]) for l in labels if l.startswith("s")]
    check("일괄: 전부 승인 시 A -> 1~6번 -> A 완주", b["verdict"].startswith("6개") and labels[0].endswith("_A")
          and labels[-1].endswith("_A") and order == sorted(order) and not dev.torque,
          "{} / 단계 {}".format(b["verdict"], labels))
    check("일괄: 관절 시험 중에는 그 관절에만 명령", not wrong and test_rows, "다른 관절 명령 {}건".format(len(wrong)))
    moved = {lab: [x for i, x in enumerate([r['servo'] for r in pose_rows if r['test'] == lab])
                   if i == 0 or [r['servo'] for r in pose_rows if r['test'] == lab][i - 1] != x]
             for lab in sorted(set(r['test'] for r in pose_rows))}
    p2 = [v for k, v in moved.items() if k.endswith("_P2_high")]
    back = [v for k, v in moved.items() if k.endswith("_A") and v == [4, 3]]
    check("일괄: 자세 전환은 한 관절씩 (P2_high 진입 3->4, 복귀 4->3)", seq_ok and p2 == [[3, 4]] and back,
          "전환 순서 {}".format({lab: [x for i, x in enumerate([r['servo'] for r in pose_rows if r['test'] == lab])
                                    if i == 0 or [r['servo'] for r in pose_rows if r['test'] == lab][i - 1] != x]
                               for lab in sorted(set(r['test'] for r in pose_rows))}))
    fin = b.get("final", {})
    A = sc.pose_angles(c, "A")
    check("일괄: 끝나면 기본 자세 A, 토크 명령 0", all(abs(fin[k] - A[k]) <= 3 for k in A) and not dev.torque,
          "종료 {}".format(fin))

    # B3. 3번 시험 중 도달 실패 -> 전체 중단, 4~6번 미시험, 자동 복귀 없음
    b, dev, ctx, c = batch(ca, faults={"limit": {3: (0, 150)}})
    st = {x["item"]: x["status"] for x in b["items"]}
    after = [r for r in ctx.rows if r.get("test") in ("s4_full", "s5_full", "s6_full")]
    last_write = dev.writes[-1]
    check("일괄: 3번 실패 -> 전체 중단, 이후 단계 미시험, 추가 명령 없음",
          b["verdict"].startswith("중단") and st.get("s4_full") == "미시험" and st.get("s6_full") == "미시험"
          and not after and last_write[0] == 3 and last_write[1] > 150,
          "중단 {} / 마지막 명령 {}".format(b["stop_reason"][:120], last_write))
    rows_rep = servo_report.build_rows(c, servo_report.expand([{"run_id": "b3", "mode": "batch", "result": b}]))
    vv = {r["servo"]: r["verdict"] for r in rows_rep}
    check("일괄 보고서: 1·2 완료, 3 실패, 4~6 미시험", vv[1] == sc.V_FULL and vv[2] == sc.V_FULL and vv[3] == sc.V_FAIL
          and all(vv[k] == "미시험" for k in (4, 5, 6)), "{}".format(vv))

    # B4. STOP 파일 (시험 도중) -> 중단
    sp = os.path.join(tmp, "STOP2")
    n_before = None
    b, dev, ctx, c = batch(ca, faults={"stop_after_writes": (70, sp)}, stop_path=sp)
    check("일괄: STOP 파일 -> 전체 중단, 그 뒤 명령 없음", b["verdict"].startswith("중단") and len(dev.writes) == 70
          and "STOP" in b["stop_reason"], "쓰기 {}회, {}".format(len(dev.writes), b["stop_reason"][:100]))
    os.remove(sp)

    # B5. Ctrl+C
    b, dev, ctx, c = batch(ca, faults={"interrupt_after_writes": 40})
    st = {x["item"]: x["status"] for x in b["items"]}
    check("일괄: Ctrl+C -> 전체 중단, 남은 단계 미시험", b["verdict"].startswith("중단") and len(dev.writes) == 40
          and list(st.values())[-1] == "미시험", b["stop_reason"])

    # ---------------- 준비 보정 (start_correction)
    def pos_reading(sid, want, base):
        """가짜 장치에서 서보 sid가 want로 읽히는 내부 위치."""
        for c in range(0, 271):
            p = dict(base)
            p[sid] = c
            if FakeDevice(pos=p).Arm_serial_servo_read(sid) == want:
                return p
        raise ValueError(want)

    cA = copy.deepcopy(ca)
    sim_pose_for(cA, "A")
    p93 = pos_reading(2, 93, dict(A_POSE))
    r, dev, ctx, _ = simulate_range(cA, 2, "low", pos=p93)
    prep = [x for x in ctx.rows if x.get("phase") == "prep_correct"]
    check("준비 보정: 2번 93 -> 90을 시험과 구분된 단계로 1회, 이후 시험 완료",
          r["verdict"] == sc.V_FULL and len(prep) == 1 and prep[0]["target_deg"] == 90 and prep[0]["before_deg"] == 93
          and dev.writes[0] == (2, 90, 500) and 93 not in r["reached_points"] and r.get("start_correction"),
          "{} / 첫 명령 {} / {}".format(r["verdict"], dev.writes[0] if dev.writes else None, r.get("start_correction")))

    cN = copy.deepcopy(cA)
    sc.find_test(cN, 2, "low")["start_correction"]["approved"] = False
    r, dev, *_ = simulate_range(cN, 2, "low", pos=p93)
    check("준비 보정 미승인 -> 거부, 명령 0", r["verdict"] == sc.V_NONE and not dev.writes, r["stop_reason"])
    cN = copy.deepcopy(cA)
    sc.find_test(cN, 2, "low")["start_correction"]["max_offset_deg"] = 2
    r, dev, *_ = simulate_range(cN, 2, "low", pos=p93)
    check("준비 보정 한도(2도) 초과 -> 거부, 명령 0", r["verdict"] == sc.V_NONE and not dev.writes, r["stop_reason"])
    cN = copy.deepcopy(cA)
    del sc.find_test(cN, 2, "low")["start_correction"]
    r, dev, *_ = simulate_range(cN, 2, "low", pos=p93)
    check("명시된 보정 없음 -> 거부, 명령 0", r["verdict"] == sc.V_NONE and not dev.writes, r["stop_reason"])
    r, dev, *_ = simulate_range(cA, 1, "full", pos=p93)
    check("다른 서보 시험에서는 2번 보정이 일어나지 않음", all(w[0] == 1 for w in dev.writes), "명령 서보 {}".format(
        sorted(set(w[0] for w in dev.writes))))

    # ---------------- 관찰 확인 지점
    calls = []
    r, dev, ctx, _ = simulate_range(ca, 4, "full", observe=auto_yes(calls=calls))
    kinds = [x["step"] for x in ctx.rows if x.get("phase") == "observe"]
    check("4번: 사전 왕복 후, 0도 끝점 접근 전, 180도 끝점 접근 전에 관찰 대기",
          kinds == ["after_precheck", "end_zone_0", "end_zone_180"] and r["verdict"] == sc.V_FULL, "{}".format(kinds))
    obs_rows = [x for x in ctx.rows if x.get("phase") == "observe"]
    tg = [w[1] for w in dev.writes]
    ez_ok = True
    for o in obs_rows[1:]:
        e = int(o["step"].split("_")[-1])
        i = ctx.rows.index(o)
        nxt = next(x for x in ctx.rows[i + 1:] if x.get("phase") == "sweep")
        prv = [x for x in ctx.rows[:i] if x.get("phase") in ("sweep", "precheck")][-1]
        ez_ok &= abs(prv["target_deg"] - e) > s["end_zone_deg"] >= abs(nxt["target_deg"] - e)
    check("끝점 관찰은 end_zone 진입 직전 (그 뒤부터 3도 간격)", ez_ok, "")

    r, dev, ctx, _ = simulate_range(ca, 2, "high")
    kinds = [x["step"] for x in ctx.rows if x.get("phase") == "observe"]
    check("2번 high: 사전 왕복 후, 180도 접근 전 관찰", kinds == ["after_precheck", "end_zone_180"], "{}".format(kinds))

    r, dev, ctx, _ = simulate_range(ca, 4, "full", observe=auto_yes({("", "end_zone_0"): (False, "카메라 닿을 듯")}))
    obs_i = next(i for i, x in enumerate(ctx.rows) if x.get("step") == "end_zone_0")
    after_obs = [x for x in ctx.rows[obs_i + 1:] if x.get("phase") in ("sweep", "return", "precheck")]
    check("관찰 'n' -> 중단, 그 뒤 명령 없음, 복귀 없음, 메모 기록",
          r["verdict"] == sc.V_PARTIAL and not after_obs and not r["returned"]
          and ctx.observations[-1]["text"] == "카메라 닿을 듯" and not ctx.observations[-1]["ok"],
          "{} / {}".format(r["verdict"], r["stop_reason"]))

    r, dev, *_ = simulate_range(ca, 4, "full", observe=None)
    check("관찰 지점이 있는데 입력 수단 없음 -> 시작 전 거부, 명령 0", r["verdict"] == sc.V_NONE and not dev.writes,
          r["stop_reason"])

    c = copy.deepcopy(ca)
    readA = fake_read_pose(A_POSE)
    c["poses"]["A"]["angles"] = {str(k): v for k, v in readA.items()}
    ctx, dev = make_ctx(c, dict(A_POSE))
    sc.run_to_pose(ctx, "P2_high", lambda m: True)
    pk = [(x["servo"], x["step"]) for x in ctx.rows if x.get("phase") == "observe"]
    check("P2_high 진입 관찰: 3번 첫 단계·도달, 4번 첫 단계·45도·도달",
          pk == [(3, "first_step"), (3, "servo_done"), (4, "first_step"), (4, "at_45"), (4, "servo_done")], "{}".format(pk))

    # ---------------- 이동 시간 = 직전 실측 각도와 목표 차이로 계산
    b, dev, ctx, c = batch(ca, pos=pos_reading(2, 93, dict(now)))
    mv = [x for x in ctx.rows if x.get("move_ms") not in (None, "")]
    bad = [x for x in mv if x["move_ms"] != sc.move_time_ms(x["target_deg"] - x["before_deg"], s)
           or abs(x["target_deg"] - x["before_deg"]) / (x["move_ms"] / 1000.0) > s["max_speed_deg_per_s"] + 1e-9
           or x["move_ms"] < s["min_move_ms"]]
    prep = [x for x in ctx.rows if x.get("phase") == "prep_correct"]
    check("일괄 (2번 실측 93): 준비 보정 후 완주, 모든 이동 시간이 실측 기준·10도/s·500ms 이상",
          b["verdict"].startswith("6개") and len(prep) == 1 and prep[0]["test"] == "s2_low" and mv and not bad,
          "{} / 이동 {}건, 위반 {}건".format(b["verdict"], len(mv), len(bad)))
    obs_tests = sorted(set(o["test"] for o in ctx.observations))
    check("일괄: 관찰 기록이 같은 실행에 단계별로 남음", len(ctx.observations) >= 6 + 2 and "s4_full" in obs_tests
          and any(t.endswith("_P2_high") for t in obs_tests), "관찰 {}건, 단계 {}".format(len(ctx.observations), obs_tests))

    cN = copy.deepcopy(ca)
    sc.find_test(cN, 2, "high")["start_correction"]["approved"] = False
    b3, dev3, *_ = batch(cN)
    check("일괄: 준비 보정 하나라도 미승인이면 실행 거부, 명령 0", b3["verdict"] == "실행 안 함" and not dev3.writes,
          b3["stop_reason"][:120])

    # ---------------- 관찰 안내 문구와 입력 판정
    seen = []
    r, dev, ctx, _ = simulate_range(ca, 4, "full", observe=lambda t, q: (seen.append((t, q)) or (True, "")))
    t0, q0 = seen[0]
    t1, q1 = seen[1]
    check("관찰 안내: 다음 이동 관절·다음 목표 각도·이후 구간·다음 정지 표시 (한국어)",
          all(x in q0 for x in ("다음 이동 관절: 서보 4", "다음 목표 각도: 83도", "이후 이동 구간: 서보 4:",
                                "다음 관찰 정지: 서보 4 13도 도달 후 (끝점 접근 전 확인 0도)"))
          and "다음 목표 각도: 10도" in q1 and "-> 0도 -> 168도" in q1 and "다음 관찰 정지: 서보 4 168도 도달 후" in q1 and "현재 실측 각도" in t0,
          q1.replace("\n", " | ")[:300])
    q_last = seen[-1][1]
    check("마지막 관찰 뒤 '정지 없음'과 시험 끝 이후 동작을 표시", "다음 관찰 정지: 없음" in q_last and "시험 끝" in q_last,
          q_last.replace("\n", " | ")[-160:])

    c = copy.deepcopy(ca)
    c["poses"]["A"]["angles"] = {str(k): v for k, v in fake_read_pose(A_POSE).items()}
    seen = []
    ctx, dev = make_ctx(c, dict(A_POSE), observe=lambda t, q: (seen.append(q) or (True, "")))
    ctx.next_desc = "다음 단계 s2_high: 서보 2 'high' 시험"
    sc.run_to_pose(ctx, "P2_high", lambda m: True)
    q_done3 = seen[1]
    check("자세 전환 안내: 3번 도달 후 다음 관절(4번)과 목표 표시, 마지막은 다음 단계 표시",
          "다음 이동 관절: 서보 4" in q_done3 and "다음 목표 각도: 85도" in q_done3
          and "다음 단계 s2_high" in seen[-1], q_done3.replace("\n", " | ")[:200])

    import builtins
    orig_input = builtins.input
    def run_inputs(seq):
        it = iter(seq)
        builtins.input = lambda prompt="": next(it)
        try:
            return sc.interactive_observe("t", "q")
        finally:
            builtins.input = orig_input
    import io as _io, contextlib as _cl
    with _cl.redirect_stdout(_io.StringIO()):
        a1 = run_inputs(["", "yes", "Y", "ㅛ", "y 소음 없음"])
        a2 = run_inputs(["no", "n 카메라 닿음"])
        a3 = run_inputs(["y"])
    check("입력 판정: 'y'/'y 메모'만 진행, 'n'은 중단, 그 밖(빈칸·yes·Y·ㅛ·no)은 다시 물음",
          a1 == (True, "소음 없음") and a2 == (False, "카메라 닿음") and a3 == (True, ""), "{} {} {}".format(a1, a2, a3))

    n_ok = sum(1 for _, ok, _ in results if ok)
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# 가짜 장치 시뮬레이션 결과 (실제 하드웨어 결과 아님)\n\n- {}/{} OK\n\n".format(n_ok, len(results)))
        f.write("| 시험 | 판정 | 내용 |\n|---|---|---|\n")
        for name, ok, d in results:
            f.write("| {} | {} | {} |\n".format(name, "OK" if ok else "FAIL", str(d).replace("|", "/")))
    log.info("=== %d/%d OK ===", n_ok, len(results))
    log.info("로그 폴더: %s", run_dir)
    return 0 if n_ok == len(results) else 1
