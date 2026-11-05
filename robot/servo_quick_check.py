#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DOFBOT 서보 1~6 시연 동작 (개발환경 발표용). 전체 가동 범위 검증이 아니다.

python3 robot/servo_quick_check.py --run 한 번으로 바로 시작한다 (추가 입력 없음).
  1 -> 2 -> 3 -> 4 -> 5 -> 6번을 하나씩: 30도 이동(명령 1회, 1000 ms) -> 원위치 복귀(명령 1회, 1000 ms)
  중간 대기 없음. 관절당 명령 시간 2초, 전체 목표 약 12초. 실제 소요 시간은 로그에 기록한다
  (각 명령 후 도달 확인 읽기가 있어 실제 시간은 목표보다 길어질 수 있다).

실행
  python3 robot/servo_quick_check.py --run        실제 동작 (확인 입력 없이 바로 시작)
  python3 robot/servo_quick_check.py              읽기 전용: 현재 각도와 계획만 표시 (명령 없음)
  python3 robot/servo_quick_check.py --self-test  하드웨어 없이 가짜 장치로 로직 확인

제한
  - 목표 = 시작 실측 각도 ± 30 (servo_quick_config.json 의 기존 방향 고정).
    허용 = API 범위 ∩ 자세 A 승인 시험 범위(servo_test_config.json) ∩ 실측 확인 범위(new_path면 제외) ∩ 집게 상한 162.
    하나라도 허용 밖이면 실행 전에 전체를 거부하고 이유를 표시한다. 방향을 바꾸거나 목표를 자르지 않는다.
  - 시작 자세가 자세 A(±3도)가 아니면 움직이지 않는다 (자동 초기화 없음).
  - 시연 전용 속도·이동량 한도(demo_limits: 1회 33도, 33도/초)는 이 프로그램에만 적용한다.
    기존 전체 검증 프로그램의 기본 한도(1회 10도, 10도/초)는 바꾸지 않는다. 모든 명령은 SafeArm 검사를 거친다.

오류
  - 읽기 실패·통신 오류(Arm_Lib 오류 출력 포함)·도달 실패(1000 ms + 1.5 s 안에 목표 ±3도)·다른 관절 ±3도 초과 변화·
    STOP 파일·Ctrl+C가 생기면 이후 이동을 중단한다. 자동 복귀·토크 명령·토크 해제를 하지 않는다.
  - Ctrl+C·STOP 파일은 다음 명령만 막는다. 이미 보낸 명령(최대 1초)은 서보가 끝까지 수행한다.
    즉시 정지는 확장보드 전원 스위치뿐이다 (토크가 풀려 팔이 처질 수 있다).
  - 명령 전송 성공은 성공 근거가 아니다. 실측이 목표 ±3도 안에 들어와야 도달로 본다.
"""

import argparse
import copy
import json
import os
import signal
import sys
import time

import servo_check as sc
from dofbot_safety import API_RANGE, SERVO_IDS, ArmFault, SafeArm, SafetyRejected

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK_CONFIG = os.path.join(HERE, "servo_quick_config.json")

DONE, FAILED, UNTESTED = "완료", "실패", "미시험"


def load_quick(path=QUICK_CONFIG):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def approved_range_at_pose(cfg, sid, pose):
    """자세 pose에서 승인된 시험 범위 (없으면 None)."""
    for t in cfg["tests"].get(str(sid), []):
        if t.get("pose") == pose and t.get("approved") and isinstance(t.get("min"), int) \
                and isinstance(t.get("max"), int):
            return (t["min"], t["max"])
    return None


def plan_servo(sid, start, cfg, q):
    """서보 하나의 계획. status = 'move' 또는 'hold'."""
    sq = q["servos"][str(sid)]
    d = q["delta_deg"]
    api = API_RANGE[sid]
    appr = approved_range_at_pose(cfg, sid, q["pose"])
    ver = tuple(sq["verified"]) if sq.get("verified") else None
    cap = sq.get("max_command_deg")
    new = bool(sq.get("new_path"))
    plan = {"servo": sid, "start": start, "api": api, "approved": appr, "verified": ver,
            "direction": sq.get("direction"), "basis": sq.get("basis", ""), "target": None, "status": "hold",
            "kind": sq.get("path_note") or ("새 경로 (실측 기록 없음)" if new else "실측 확인 범위 안")}

    def why_not(t):
        if not api[0] <= t <= api[1]:
            return "API 범위 {}~{} 밖".format(*api)
        if appr is None:
            return "자세 {} 승인 시험 범위 없음".format(q["pose"])
        if not appr[0] <= t <= appr[1]:
            return "자세 {} 승인 범위 {}~{} 밖".format(q["pose"], *appr)
        if not new:    # 새 경로는 실측 기록 조건만 제외 (나머지 검사는 동일)
            if ver is None:
                return "실측 확인 범위 없음"
            if not ver[0] <= t <= ver[1]:
                return "실측 확인 범위 {}~{} 밖".format(*ver)
        if cap is not None and t > cap:
            return "명령 상한 {}도 초과".format(cap)
        return None

    direction = sq.get("direction")
    if direction is None:
        plan["reason"] = "방향·범위 불명확 — 사용자 결정 전 보류 ({})".format(sq.get("basis", ""))
        return plan
    if start is None:
        plan["reason"] = "시작 각도 읽기 실패"
        return plan
    cands = (1, -1) if direction == "auto" else (direction,)
    reasons = []
    for sign in cands:
        t = start + sign * d
        w = why_not(t)
        if w is None:
            note = "" if sign == 1 or direction != "auto" else " (+{} 불가: {})".format(d, reasons[0])
            plan.update(target=t, sign=sign, status="move", reason="{:+d}도{}".format(sign * d, note))
            return plan
        reasons.append("{}도({:+d}) {}".format(t, sign * d, w))
    plan["reason"] = "이동하지 않음 (방향 변경·목표 자르기 없음): " + "; ".join(reasons)
    if direction != "auto":
        plan["needed"] = "시작 {}도 -> 목표 {}도 필요. 실행하려면 해당 범위 승인 변경 또는 delta 축소를 사용자가 결정".format(
            start, start + direction * d)
    return plan


def demo_settings(cfg, q):
    """시연 전용 설정: 기본 설정 복사본에 demo_limits(속도·1회 이동량·정착 읽기)만 덮어쓴다. 각도 제한은 그대로."""
    s = copy.deepcopy(cfg["settings"])
    for k, v in q.get("demo_limits", {}).items():
        if not k.startswith("_"):
            s[k] = v
    return s


def preflight(plans, q, s):
    """실행 전 거부 사유 목록. 하나라도 있으면 아무 명령도 보내지 않는다."""
    problems = []
    for p in plans:
        if p["status"] != "move":
            problems.append("서보 {}: {}{}".format(p["servo"], p["reason"],
                                                 " / " + p["needed"] if p.get("needed") else ""))
    for key in ("move_ms", "return_ms"):
        ms = q[key]
        if not s["min_move_ms"] <= ms <= s["max_move_ms"]:
            problems.append("{} {} ms가 허용 {}~{} ms 밖".format(key, ms, s["min_move_ms"], s["max_move_ms"]))
        elif q["delta_deg"] / (ms / 1000.0) > s["max_speed_deg_per_s"]:
            problems.append("{}: {}도/{} ms가 시연 속도 한도 {}도/초 초과".format(key, q["delta_deg"], ms,
                                                                       s["max_speed_deg_per_s"]))
    if q["delta_deg"] > s["max_step_deg"]:
        problems.append("이동량 {}도가 시연 1회 이동량 한도 {}도 초과".format(q["delta_deg"], s["max_step_deg"]))
    return problems


def describe(plans, q, s, log):
    log.info("=== 서보 시연 계획 (전체 가동 범위 검증 아님) ===")
    log.info("순서 1->6, 한 번에 하나. %d도 이동(명령 1회 %d ms) -> 복귀(명령 1회 %d ms), 중간 대기 없음. "
             "목표 전체 약 %s초. 시연 한도: 1회 %d도, %s도/초", q["delta_deg"], q["move_ms"], q["return_ms"],
             q.get("target_total_sec"), s["max_step_deg"], s["max_speed_deg_per_s"])
    lines = []
    for p in plans:
        rng = "API {}~{}, 승인(자세 {}) {}, 실측 확인 {}".format(
            p["api"][0], p["api"][1], q["pose"], "{}~{}".format(*p["approved"]) if p["approved"] else "없음",
            "{}~{}".format(*p["verified"]) if p["verified"] else "없음")
        if p["status"] == "move":
            msg = "서보 {}: {} -> {} -> {}도 ({}) | {} | {}".format(
                p["servo"], p["start"], p["target"], p["start"], p["reason"], p["kind"], rng)
        else:
            msg = "서보 {}: 거부 — {}{} | {}".format(p["servo"], p["reason"],
                                                " / " + p["needed"] if p.get("needed") else "", rng)
        log.info(msg)
        lines.append(msg)
    return lines


def run_demo(ctx, q, plans_fn, execute):
    """반환: {'verdict', 'stop_reason', 'servos', 'start', 'final', 'elapsed_s'}"""
    log = ctx.log
    out = {"mode": "quick_demo", "verdict": None, "stop_reason": None, "servos": [], "elapsed_s": None}

    def refuse(msg, notes=None):
        out.update(verdict="실행 안 함", stop_reason=msg)
        log.error("실행 거부 (명령 없음): %s", msg)
        out["servos"] = out["servos"] or [{"servo": s, "result": UNTESTED, "note": notes or msg} for s in SERVO_IDS]
        return out

    try:
        start_all = sc.read_all(ctx)
    except ArmFault as e:
        return refuse("시작 읽기 실패: {}".format(e))
    out["start"] = start_all
    log.info("현재 6개 각도: %s", sc.fmt_angles(start_all))
    log.info("토크 상태: 확인 불가 (Arm_Lib에 읽기 기능 없음). 토크 명령·자동 해제 없음")
    plans = plans_fn(start_all)
    out["plan_lines"] = describe(plans, q, ctx.s, log)
    pose = sc.pose_angles(ctx.cfg, q["pose"])
    tol = ctx.s["pose_match_tolerance_deg"]
    off = {k: (start_all[k], pose[k]) for k in SERVO_IDS if abs(start_all[k] - pose[k]) > tol}
    if off:
        return refuse("현재 자세가 자세 {}(±{}도)와 다름 (현재, 기준) {} — 자동 초기화하지 않음".format(q["pose"], tol, off))
    problems = preflight(plans, q, ctx.s)
    if problems:
        out["servos"] = [{"servo": p["servo"], "start": p["start"], "target": p["target"], "result": UNTESTED,
                          "note": "거부: " + p["reason"] if p["status"] != "move" else "다른 서보 거부로 실행 안 함"}
                         for p in plans]
        return refuse("; ".join(problems))
    if ctx.stop_requested():
        return refuse("STOP 파일이 있음 (삭제 후 재실행)")
    if not execute:
        out["servos"] = [{"servo": p["servo"], "start": p["start"], "target": p["target"], "result": UNTESTED,
                          "note": "읽기 전용 (명령 없음)"} for p in plans]
        out.update(verdict="실행 안 함", stop_reason="읽기 전용 (--run 없음)")
        log.info("읽기 전용: 명령 없이 종료. 실제 동작은 --run")
        return out

    stopped = None
    t_all = ctx.clock()
    ctx.arm.motion_enabled = True
    try:
        for p in plans:
            sid = p["servo"]
            rec = {"servo": sid, "start": p["start"], "target": p["target"], "result": UNTESTED, "note": ""}
            out["servos"].append(rec)
            if stopped:
                rec["note"] = "앞 단계 중단으로 미시험"
                continue
            ctx.current_test = "q{}".format(sid)
            t0 = ctx.clock()
            try:
                cur_all = sc.read_all(ctx)
                start = cur_all[sid]
                if start != p["start"]:   # 앞 서보 동안 ±3 안에서 바뀌었으면 같은 규칙으로 다시 계산
                    np_ = plans_fn(cur_all)[sid - 1]
                    if np_["status"] != "move":
                        raise SafetyRejected("시작 각도 {}도로 바뀌어 목표 거부: {}".format(start, np_["reason"]))
                    p = np_
                    rec.update(start=start, target=p["target"])
                others = {k: v for k, v in cur_all.items() if k != sid}
                lo, hi = min(start, p["target"]), max(start, p["target"])
                log.info("서보 %d: %d -> %d -> %d도", sid, start, p["target"], start)
                reached = sc.run_step(ctx, sid, "demo_go", 1, p["target"], (lo, hi), start,
                                      ref_others=others, move_ms=q["move_ms"])
                rec["reached"] = reached
                if q.get("hold_sec"):
                    ctx.sleep(q["hold_sec"])
                back = sc.run_step(ctx, sid, "demo_return", 2, start, (lo, hi), reached,
                                   ref_others=others, move_ms=q["return_ms"])
                rec.update(returned=back, result=DONE, note="도달·복귀 실측 확인 ({})".format(p["kind"]))
            except sc.STOP_EXC as e:
                kind = {sc.StepFailed: "도달 실패·다른 관절 변화", ArmFault: "읽기·통신 오류",
                        SafetyRejected: "안전 계층 거부(명령 미전송)", sc.UserStop: "사용자 중단(STOP)"}.get(
                    type(e), "사용자 중단(Ctrl+C)")
                rec["result"] = UNTESTED if kind.startswith("사용자") else FAILED
                rec["note"] = "{}: {}".format(kind, str(e) or kind)
                stopped = "서보 {} — {}".format(sid, rec["note"])
                log.error("중단: %s — 이후 이동·자동 복귀·토크 해제 없음", stopped)
            finally:
                rec["elapsed_s"] = round(ctx.clock() - t0, 2)
                if rec["result"] == DONE:
                    log.info("    서보 %d 완료: 도달 %s, 복귀 %s (%.2f s)", sid, rec["reached"], rec["returned"],
                             rec["elapsed_s"])
    except KeyboardInterrupt:   # 서보 사이에서 눌린 Ctrl+C
        stopped = stopped or "Ctrl+C (서보 사이)"
        done = {r["servo"] for r in out["servos"]}
        out["servos"] += [{"servo": p["servo"], "start": p["start"], "target": p["target"], "result": UNTESTED,
                           "note": "Ctrl+C로 미시험"} for p in plans if p["servo"] not in done]
        log.error("중단: Ctrl+C — 이후 이동 없음")
    finally:
        ctx.arm.motion_enabled = False
        ctx.current_test = ""
        out["elapsed_s"] = round(ctx.clock() - t_all, 2)
    out["stop_reason"] = stopped
    n_done = sum(1 for r in out["servos"] if r["result"] == DONE)
    n_fail = sum(1 for r in out["servos"] if r["result"] == FAILED)
    out["verdict"] = ("중단" if stopped else "종료") + " — 완료 {} / 실패 {} / 미시험 {}".format(
        n_done, n_fail, len(SERVO_IDS) - n_done - n_fail)
    log.info("실제 소요 시간 %.2f s (목표 약 %s s)", out["elapsed_s"], q.get("target_total_sec"))
    try:
        out["final"] = sc.read_all(ctx)
        log.info("종료 시 6개 각도: %s", sc.fmt_angles(out["final"]))
    except sc.STOP_EXC as e:
        log.warning("종료 시 읽기 실패: %s", e)
    return out


def result_table(out):
    L = ["| 서보 | 시작 | 목표 | 도달 실측 | 복귀 실측 | 소요(s) | 결과 | 비고 |", "|---|---|---|---|---|---|---|---|"]
    for r in out["servos"]:
        L.append("| {} | {} | {} | {} | {} | {} | **{}** | {} |".format(
            r["servo"], r.get("start", "-"), r.get("target") if r.get("target") is not None else "-",
            r.get("reached", "-"), r.get("returned", "-"), r.get("elapsed_s", "-"), r["result"],
            str(r.get("note", "")).replace("|", "/")))
    return L


def write_summary(run_dir, data):
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    out = data["result"]
    L = ["# 서보 시연 동작 결과 (개발환경 발표용)", "",
         "> 각 서보 30도 이동·복귀 시연 결과다. **전체 가동 범위 검증이 아니다.**", "",
         "- 실행: {}".format(data["run_id"]), "- 판정: {}".format(out.get("verdict")),
         "- 중단·거부 이유: {}".format(out.get("stop_reason") or "-"),
         "- 실제 소요 시간: {} s (목표 약 {} s)".format(out.get("elapsed_s"), data.get("target_total_sec")),
         "- 이동 명령 {}회, 토크 명령 {}회 (토크 상태 확인 불가, 자동 해제 없음)".format(
             data.get("write_calls"), data.get("torque_calls")),
         "- 시작 6개 각도: {}".format(out.get("start")), "- 종료 6개 각도: {}".format(out.get("final")), ""]
    if data.get("simulated"):
        L += ["> 가짜 장치 시뮬레이션 결과 (실제 하드웨어 아님)", ""]
    L += result_table(out) + ["", "### 실행 전 계획", ""] + ["    " + x for x in out.get("plan_lines", [])]
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def _sigterm(signum, frame):
    raise KeyboardInterrupt()


def main(argv=None):
    ap = argparse.ArgumentParser(description="DOFBOT 서보 1~6 시연 동작 (발표용, 전체 가동 범위 검증 아님)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--run", action="store_true", help="실제 동작 (확인 입력 없이 바로 시작)")
    g.add_argument("--dry-run", action="store_true", help="읽기 전용: 현재 각도와 계획만 표시 (기본 동작)")
    g.add_argument("--self-test", action="store_true", help="하드웨어 없이 가짜 장치로 로직 확인")
    args = ap.parse_args(argv)
    cfg, q = sc.load_config(), load_quick()
    if args.self_test:
        import servo_quick_tests
        return servo_quick_tests.main(cfg, q)
    signal.signal(signal.SIGTERM, _sigterm)
    run_dir = sc.make_run_dir("demo" if args.run else "demo_dryrun")
    run_id = os.path.basename(run_dir)
    log = sc.setup_logging(run_dir)
    log.info("실행 %s (%s)", run_id, "실제 동작" if args.run else "읽기 전용")
    log.info("Ctrl+C·STOP 파일은 다음 명령만 막습니다. 이미 보낸 명령(최대 1초)은 끝까지 수행됩니다. "
             "즉시 정지는 확장보드 전원 스위치(팔이 처질 수 있음).")
    from Arm_Lib import Arm_Device
    try:
        dev = Arm_Device()
    except (IOError, OSError) as e:
        log.error("Arm_Device 초기화 실패: %s (명령 없음)", e)
        return 1
    s = demo_settings(cfg, q)
    arm = SafeArm(dev, s, log, motion_enabled=False)
    dcfg = dict(cfg, settings=s)
    ctx = sc.Context(arm, dcfg, log, run_dir, run_id, stop_path=os.path.join(HERE, cfg["settings"]["stop_file"]))
    try:
        out = run_demo(ctx, q, lambda angles: [plan_servo(i, angles.get(i), cfg, q) for i in SERVO_IDS], args.run)
    except KeyboardInterrupt:
        log.warning("Ctrl+C: 추가 명령 없이 종료")
        out = {"mode": "quick_demo", "verdict": "중단 (Ctrl+C)", "servos": []}
    finally:
        ctx.close()
    data = {"run_id": run_id, "mode": "quick_demo" if args.run else "quick_demo_dryrun", "simulated": False,
            "result": out, "write_calls": arm.write_calls, "torque_calls": arm.torque_calls,
            "target_total_sec": q.get("target_total_sec"), "demo_limits": q.get("demo_limits")}
    write_summary(run_dir, data)
    print()
    print("\n".join(result_table(out)))
    log.info("판정: %s / 실제 소요 %s s / 이동 명령 %d회, 토크 명령 %d회", out.get("verdict"), out.get("elapsed_s"),
             arm.write_calls, arm.torque_calls)
    log.info("로그 폴더: %s (전체 가동 범위 검증 아님)", run_dir)
    if not args.run:
        return 0
    return 0 if out.get("verdict", "").startswith("종료") and "실패 0" in out["verdict"] else 1


if __name__ == "__main__":
    sys.exit(main())
