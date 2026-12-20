# -*- coding: utf-8 -*-
"""LOOK 판정 통계 (읽기 전용, 로봇 명령 없음) — LOOK 허용치 (vla_gui.LOOK_TOL_DEG) 를 바꿀 근거 확인용.

  python3 tests/look_check_stats.py

자료:
  1) integration/agent_logs/look_check.jsonl  — 채팅 명령의 LOOK 판정 (2026-12-05 수정 뒤, 옮긴 뒤 확인은 안정화 다시 읽기 포함)
  2) integration/agent_logs/agent_*.jsonl     — 수정 전 채팅 기록의 '옮긴 뒤 확인 관측' LOOK 실패 (J1~J5 차이 문구)
  3) robot/pick_logs/gui_*.json               — GUI 작업 시작 때 LOOK 확인 (joint_diff_from_look, 이전 작업의 LOOK 복귀 뒤 상태)
"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
TOL = 1.5
TRY = (1.5, 2.0, 2.5, 3.0)


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def summary(name, rows):
    """rows: [(dj 5개, 출처)]"""
    print("\n=== {} — {}건".format(name, len(rows)))
    if not rows:
        return
    for j in range(5):
        a = [abs(d[j]) for d, _ in rows]
        print("  J{}: |차이| 평균 {:.2f}  95% {:.2f}  최대 {:.2f}".format(j + 1, sum(a) / len(a), pct(a, .95), max(a)))
    for t in TRY:
        n = sum(1 for d, _ in rows if max(abs(v) for v in d) > t)
        print("  허용 {:.1f}° 였다면 벗어남 {}건 ({:.0f}%)".format(t, n, 100.0 * n / len(rows)))
    worst = sorted(rows, key=lambda r: -max(abs(v) for v in r[0]))[:5]
    print("  가장 큰 차이:", "; ".join("{} {}".format(d, src) for d, src in worst))


def main():
    # 1) 새 기록
    p = os.path.join(PROJECT, "integration", "agent_logs", "look_check.jsonl")
    recs = [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
    verify = [r for r in recs if r.get("settle")]
    print("채팅 LOOK 판정 기록 (look_check.jsonl): 전체 {}건, 옮긴 뒤 확인 {}건".format(len(recs), len(verify)))
    if verify:
        first_ok = sum(1 for r in verify if r["reads"] and max(abs(v) for v in r["reads"][0]["dj"]) <= r["tol_deg"])
        settle_ok = sum(1 for r in verify if r["ok"]) - first_ok
        fail = [r for r in verify if not r["ok"]]
        print("  첫 읽기 통과 {} / 안정화 뒤 통과 {} / 끝까지 벗어남 (결과 확인 불가) {}".format(first_ok, settle_ok, len(fail)))
        for r in fail:
            print("   - {} {} 읽기 {}".format(r["time"], r.get("object_id"), [x["dj"] for x in r["reads"]]))
        summary("옮긴 뒤 확인 — 첫 읽기", [(r["reads"][0]["dj"], r["time"]) for r in verify if r["reads"]])
        summary("옮긴 뒤 확인 — 마지막 읽기", [(r["reads"][-1]["dj"], r["time"]) for r in verify if r["reads"]])
    pre = [r for r in recs if not r.get("settle") and r["reads"]]
    summary("채팅 명령 전 관측 (한 번 읽기)", [(r["reads"][0]["dj"], r["time"]) for r in pre])

    # 2) 수정 전 채팅 기록
    old = []
    for f in sorted(glob.glob(os.path.join(PROJECT, "integration", "agent_logs", "agent_*.jsonl"))):
        for l in open(f, encoding="utf-8"):
            try:
                rec = json.loads(l)
            except ValueError:
                continue
            for e in rec.get("events", []):
                if e.get("event") == "verify_observe" and not e.get("look_reads"):
                    m = re.search(r"J1~J5 차이 (\[[^\]]*\])", e.get("why") or "")
                    old.append((json.loads(m.group(1)) if m else None, rec["time"], e.get("ok")))
    print("\n수정 전 채팅 '옮긴 뒤 확인 관측': {}건, LOOK 벗어남 {}건 {}".format(
        len(old), sum(1 for d, _, _ in old if d), [(t, d) for d, t, _ in old if d]))

    # 3) GUI 작업 시작 때 LOOK 확인
    rows = []
    for f in sorted(glob.glob(os.path.join(PROJECT, "robot", "pick_logs", "gui_*.json"))):
        try:
            r = json.load(open(f, encoding="utf-8"))
        except Exception:   # noqa: BLE001
            continue
        d = r.get("joint_diff_from_look")
        if d and len(d) == 5 and not r.get("mock_arm"):
            rows.append((d, os.path.basename(f)))
    summary("GUI 작업 시작 LOOK 확인 (실물, robot/pick_logs)", rows)
    print("\n현재 허용치 {}°. 위 통계는 근거 자료일 뿐이며 허용치는 바꾸지 않음.".format(TOL))
    return 0


if __name__ == "__main__":
    sys.exit(main())
