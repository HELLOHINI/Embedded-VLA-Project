#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""실제 하드웨어 범위 시험 기록(logs/*/summary.json, mode=range)을 모아 서보별 최종 표를 만든다.

python3 servo_check.py --report  ->  logs/REPORT_<시각>.md

- 같은 서보·시험을 여러 번 했으면 가장 최근 실행을 쓴다 (이전 실행도 표 아래 목록에 남긴다).
- 실측 도달 최소·최대 = 각 실행에서 '통과' 판정을 받은 목표 지점의 최소·최대.
"""

import csv
import glob
import json
import os
import time

import servo_check as sc
from dofbot_safety import API_RANGE, SERVO_IDS


def collect():
    runs = []
    for path in sorted(glob.glob(os.path.join(sc.LOG_ROOT, "*", "summary.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except (IOError, ValueError):
            continue
        if d.get("mode") == "range" and not d.get("simulated") and d.get("result"):
            d["_dir"] = os.path.dirname(path)
            runs.append(d)
    return runs


def build_rows(cfg, runs):
    rows = []
    for sid in SERVO_IDS:
        tests = cfg["tests"].get(str(sid), [])
        latest, history = {}, []
        for d in runs:
            r = d["result"]
            if r.get("servo") == sid:
                history.append(d)
                if r.get("verdict") != sc.V_NONE or r.get("test") not in latest:
                    latest[r.get("test")] = d   # 거부·취소(미실시)는 이전 실제 결과를 덮지 않는다
        approved = ["{}:{}~{}{}".format(t["name"], t["min"], t["max"], "" if t.get("approved") else "(미승인)")
                    for t in tests]
        rmins, rmaxs, errs, gaps, fails, returned, obs, verdicts = [], [], [], [], [], [], [], []
        for t in tests:
            d = latest.get(t["name"])
            if d is None:
                gaps.append("{}~{}도 미시험 (시험 '{}' 미실시)".format(t["min"], t["max"], t["name"]))
                verdicts.append(sc.V_NONE)
                continue
            r = d["result"]
            verdicts.append(r.get("verdict"))
            if r.get("reached_min") is not None:
                rmins.append(r["reached_min"])
                rmaxs.append(r["reached_max"])
            if r.get("max_abs_error_deg") is not None:
                errs.append(r["max_abs_error_deg"])
            gaps += ["[{}] {}".format(t["name"], g) for g in r.get("gaps", [])]
            fails += ["[{}] {}".format(t["name"], f) for f in r.get("fail_rows", [])]
            returned.append("{}:{}".format(t["name"], "예" if r.get("returned") else "아니오"))
            obs += ["[{}] {}".format(t["name"], o["text"]) for o in d.get("observations", [])]
        if tests and all(v == sc.V_FULL for v in verdicts):
            verdict = sc.V_FULL
        elif any(v == sc.V_FAIL for v in verdicts):
            verdict = sc.V_FAIL
        elif rmins:
            verdict = sc.V_PARTIAL
        else:
            verdict = sc.V_NONE
        rows.append({
            "servo": sid, "api": "{}~{}".format(*API_RANGE[sid]), "approved": ", ".join(approved) or "-",
            "reached": "{}~{}".format(min(rmins), max(rmaxs)) if rmins else "-",
            "max_err": max(errs) if errs else "-", "gaps": "; ".join(gaps) or "없음",
            "fails": "; ".join(fails) or "없음", "returned": ", ".join(returned) or "-",
            "obs": "; ".join(obs) or "(기록 없음)", "verdict": verdict,
            "latest": latest, "history": history,
        })
    return rows


def step_table(d):
    p = os.path.join(d["_dir"], "steps.csv") if "_dir" in d else None
    if not p or not os.path.exists(p):
        return []
    out = ["| 단계 | 구분 | 이동 전 | 목표 | 실측(정착 후) | 최대 오차 | 다른 관절 변화 | 오류 | 결과 |",
           "|---|---|---|---|---|---|---|---|---|"]
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r["step"], r["phase"], r["before_deg"], r["target_deg"], r["settle_reads"], r["max_abs_error_deg"],
                r["others_max_change_deg"], (r["comm_error"] or r["arm_lib_output"] or "-").replace("|", "/"),
                r["result"]))
    return out


def main(cfg):
    runs = collect()
    rows = build_rows(cfg, runs)
    L = ["# DOFBOT 서보 1~6 전체 범위 검증 — 최종 표", "",
         "- 작성: {}".format(time.strftime("%Y-%m-%d %H:%M:%S")),
         "- 근거: 실제 하드웨어 범위 시험 {}건 (시뮬레이션·dry-run 제외)".format(len(runs)),
         "- API 허용 범위 = Arm_Lib 변환식 범위(안전 범위 아님) / 승인 시험 범위 = 사용자 승인 값 / "
         "실측 도달 = '통과' 판정 목표 지점의 최소·최대",
         "- 통과 지점 사이의 모든 연속 각도를 보장하지 않는다. 도달 실패 지점을 기계적 한계로 단정하지 않는다. "
         "전류·토크 피드백이 없어 과부하는 자동 감지하지 못한다.", "",
         "| 서보 | API 허용 | 승인 시험 범위 | 실측 도달 | 최대 오차 | 실패·미시험 구간과 이유 | 시작 자세 복귀 | 사용자 관찰 | 최종 판정 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| {servo} | {api} | {approved} | {reached} | {max_err} | {gaps} | {returned} | {obs} | **{verdict}** |"
                 .format(**{k: str(v).replace("|", "/") for k, v in r.items()}))
    for r in rows:
        L += ["", "## 서보 {} 단계 기록".format(r["servo"]), ""]
        if not r["latest"]:
            L.append("실행 기록 없음")
        for name, d in sorted(r["latest"].items()):
            L += ["### 시험 '{}' — 실행 {} ({})".format(name, d["run_id"], d["result"].get("verdict")), ""]
            L += step_table(d) or ["(단계 기록 없음)"]
            L.append("")
        older = [d["run_id"] for d in r["history"] if d not in r["latest"].values()]
        if older:
            L.append("이전 실행: " + ", ".join(older))
    os.makedirs(sc.LOG_ROOT, exist_ok=True)
    out = os.path.join(sc.LOG_ROOT, "REPORT_{}.md".format(time.strftime("%Y%m%d-%H%M%S")))
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:9 + len(rows)]))
    print("\n저장: {}".format(out))
    return 0
