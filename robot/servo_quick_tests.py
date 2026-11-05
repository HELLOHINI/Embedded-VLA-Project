#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""servo_quick_check.py 하드웨어 없는 검사 (python3 robot/servo_quick_check.py --self-test).

실제 Arm_Lib를 import하지 않고 servo_check_tests의 가짜 장치(FakeDevice)만 쓴다.
가짜 장치 결과는 실제 로봇 결과가 아니다.
"""

import copy
import os
import sys
import tempfile

import servo_check as sc
import servo_check_tests as t
import servo_quick_check as qc
from dofbot_safety import SERVO_IDS, SafeArm

A_POSE = {1: 82, 2: 90, 3: 90, 4: 90, 5: 88, 6: 162}


def sim(cfg, q, pos=None, faults=None, stop_path=None, execute=True):
    c = copy.deepcopy(cfg)
    t.sim_pose_for(c, "A")
    s = qc.demo_settings(c, q)
    clock = t.FakeClock()
    dev = t.FakeDevice(pos=dict(pos or A_POSE), faults=faults)
    log = t.NullLog()
    arm = SafeArm(dev, s, log, motion_enabled=False, clock=clock.now, sleep=clock.sleep)
    ctx = sc.Context(arm, dict(c, settings=s), log, None, "sim", clock=clock.now, sleep=clock.sleep,
                     stop_path=stop_path)
    out = qc.run_demo(ctx, q, lambda ang: [qc.plan_servo(i, ang.get(i), c, q) for i in SERVO_IDS], execute)
    return out, dev, ctx


def main(cfg, q):
    run_dir = sc.make_run_dir("demo_selftest")
    log = sc.setup_logging(run_dir)
    log.info("=== 서보 시연: 가짜 장치 검사 (하드웨어 미사용, 실제 로봇 결과 아님) ===")
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond), detail))
        log.info("[%s] %s — %s", "OK" if cond else "FAIL", name, detail)

    check("실제 Arm_Lib 미로드", "Arm_Lib" not in sys.modules)

    # 1. 정상
    out, dev, ctx = sim(cfg, q)
    res = {r["servo"]: r["result"] for r in out["servos"]}
    check("정상: 6개 모두 완료", res == {i: "완료" for i in SERVO_IDS}, "{}".format(res))
    seq = [w[0] for w in dev.writes]
    check("순서 1->6, 관절당 명령 2회(이동 1 + 복귀 1), 나눠 보내지 않음",
          seq == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6], "{}".format(seq))
    check("모든 명령 1000 ms, 토크 명령 0", all(w[2] == 1000 for w in dev.writes) and not dev.torque,
          "{}".format(sorted(set(w[2] for w in dev.writes))))
    d = {r["servo"]: r["target"] - r["start"] for r in out["servos"]}
    check("방향(기존 유지): 1 +30, 2 -30, 3 -30, 4 -30, 5 +30, 6 -30",
          d == {1: 30, 2: -30, 3: -30, 4: -30, 5: 30, 6: -30},
          "{}".format({r["servo"]: (r["start"], r["target"]) for r in out["servos"]}))
    back = {w[0]: w[1] for i, w in enumerate(dev.writes) if i % 2 == 1}
    starts = {r["servo"]: r["start"] for r in out["servos"]}
    check("복귀 명령은 시작 각도로 1회", back == starts, "{}".format(back))
    check("6번 명령은 162 이하", max(w[1] for w in dev.writes if w[0] == 6) <= 162,
          "{}".format([w for w in dev.writes if w[0] == 6]))
    check("실제 소요 시간 기록 (관절별, 전체)", out["elapsed_s"] and all(r.get("elapsed_s") for r in out["servos"]),
          "전체 {} s (가짜 시계), 관절별 {}".format(out["elapsed_s"], [r["elapsed_s"] for r in out["servos"]]))
    fin = out.get("final", {})
    check("끝나면 6개 모두 시작 각도 ±3도", all(abs(fin[k] - out["start"][k]) <= 3 for k in SERVO_IDS),
          "시작 {} 종료 {}".format(out["start"], fin))
    check("기존 기본 한도(1회 10도, 10도/초)는 그대로", cfg["settings"]["max_step_deg"] == 10
          and cfg["settings"]["max_speed_deg_per_s"] == 10)

    # 2. 실행 전 거부 (명령 0)
    def refused(name, qq=None, pos=None, **kw):
        out, dev, _ = sim(cfg, qq or q, pos=pos, **kw)
        check(name, out["verdict"] == "실행 안 함" and not dev.writes, out["stop_reason"])

    q6 = copy.deepcopy(q)
    q6["servos"]["6"]["direction"] = 1
    refused("6번 +30(192): 범위 밖 -> 실행 전 전체 거부, 명령 0, 이유 표시", q6)
    q2 = copy.deepcopy(q)
    q2["servos"]["2"]["direction"] = 1
    refused("2번 +30(120): 자세 A 승인 0~90 밖 -> 거부 (방향을 바꾸지 않음)", q2)
    q4 = copy.deepcopy(q)
    q4["delta_deg"] = 80
    refused("80도 요청: 4번 10도는 실측 확인 17~90 밖 등 -> 거부 (목표를 자르지 않음)", q4)
    qs = copy.deepcopy(q)
    qs["move_ms"] = 500
    refused("30도/500 ms(60도/초): 시연 속도 한도 초과 -> 거부", qs)
    refused("자세 A 아님 -> 거부 (자동 초기화 없음)", pos={1: 82, 2: 90, 3: 60, 4: 90, 5: 88, 6: 162})
    sp = os.path.join(tempfile.mkdtemp(prefix="demo_"), "STOP")
    open(sp, "w").close()
    refused("STOP 파일이 있으면 시작 거부", stop_path=sp)
    os.remove(sp)
    out, dev, _ = sim(cfg, q, execute=False)
    check("읽기 전용(--run 없음): 계획만, 명령 0", not dev.writes and out.get("plan_lines"), out["stop_reason"])

    # 3. 실행 중 오류 -> 이후 이동 중단 (자동 복귀 없음)
    def stopped(name, faults, n_writes, failed, stop_path=None):
        out, dev, _ = sim(cfg, q, faults=faults, stop_path=stop_path)
        res = {r["servo"]: r["result"] for r in out["servos"]}
        later = [k for k in SERVO_IDS if k > failed]
        check(name, out["verdict"].startswith("중단") and len(dev.writes) == n_writes
              and all(res[k] == "미시험" for k in later),
              "쓰기 {}회, {} / {}".format(len(dev.writes), res, out["stop_reason"]))
        return out
    stopped("3번 읽기 실패 -> 이후 이동 없음", {"read_none_after_writes": 5, "servo": 3}, 5, 3)
    out = stopped("4번 도달 실패 -> 복귀 명령 없이 중단", {"stuck": 4}, 7, 4)
    check("도달 실패 관절은 '실패'", {r["servo"]: r["result"] for r in out["servos"]}[4] == "실패")
    stopped("1번 이동 중 2번 5도 변함 -> 중단", {"drift": (1, 2, 5)}, 1, 1)
    stopped("쓰기 I2C 오류 출력 -> 중단", {"write_i2c_on": 3}, 3, 2)
    stopped("Ctrl+C -> 중단", {"interrupt_after_writes": 4}, 4, 2)
    sp = os.path.join(tempfile.mkdtemp(prefix="demo_"), "STOP")
    stopped("STOP 파일 -> 중단", {"stop_after_writes": (6, sp)}, 6, 3, stop_path=sp)

    n_ok = sum(1 for _, ok, _ in results if ok)
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# 서보 시연 가짜 장치 검사 (실제 하드웨어 결과 아님)\n\n- {}/{} OK\n\n".format(n_ok, len(results)))
        for name, ok, dd in results:
            f.write("- [{}] {} — {}\n".format("OK" if ok else "FAIL", name, str(dd)))
    log.info("=== %d/%d OK ===", n_ok, len(results))
    log.info("로그 폴더: %s", run_dir)
    return 0 if n_ok == len(results) else 1
