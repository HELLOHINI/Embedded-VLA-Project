#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""실제 하드웨어 시험 기록(logs/*/summary.json: mode=range 또는 batch)을 모아 서보별 최종 표를 만든다.

python3 servo_check.py --report  ->  logs/REPORT_<시각>.md

- 같은 서보·시험을 여러 번 했으면 가장 최근 실행을 쓴다 (거부·취소된 실행은 이전 결과를 덮지 않는다).
- 실측 도달 최소·최대 = '통과' 판정을 받은 목표 지점의 최소·최대. 끝점 실측값 = 그 목표에서 정착 후 읽은 값.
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
        if d.get("simulated") or d.get("mode") not in ("range", "batch") or not d.get("result"):
            continue
        d["_dir"] = os.path.dirname(path)
        runs.append(d)
    return expand(runs)


def expand(runs):
    """일괄 실행은 시험별 기록으로 펼친다. 미시험 항목도 남긴다."""
    out = []
    for d in runs:
        if d.get("mode", "").startswith("batch"):
            for x in d["result"].get("items", []):
                if not x["item"].startswith("s"):
                    continue
                sid, name = int(x["item"][1:].split("_", 1)[0]), x["item"].split("_", 1)[1]
                obs = [o for o in d.get("observations", []) if o.get("servo") in (None, sid)]
                if x["status"] == "미시험":
                    out.append({"run_id": d["run_id"], "_dir": d.get("_dir"), "label": x["item"],
                                "result": {"servo": sid, "test": name, "verdict": sc.V_NONE, "untested": True,
                                           "stop_reason": "일괄 실행이 앞 단계에서 중단되어 미시험"},
                                "observations": obs})
                else:
                    out.append({"run_id": d["run_id"], "_dir": d.get("_dir"), "label": x["item"],
                                "result": x["result"], "observations": obs})
        else:
            d = dict(d)
            d["label"] = None
            out.append(d)
    return out


def build_rows(cfg, runs):
    rows = []
    for sid in SERVO_IDS:
        tests = cfg["tests"].get(str(sid), [])
        latest, history = {}, []
        for d in runs:
            r = d["result"]
            if r.get("servo") != sid:
                continue
            history.append(d)
            prev = latest.get(r.get("test"))
            real = r.get("verdict") != sc.V_NONE
            if prev is None or real or prev["result"].get("verdict") == sc.V_NONE:
                latest[r.get("test")] = d
        target = ["{}:{}~{}".format(t["name"], *(t.get("target") or (t["min"], t["max"]))) for t in tests]
        approved = ["{}:{}".format(t["name"], "{}~{}".format(t["min"], t["max"]) if t.get("approved") else "미승인")
                    for t in tests]
        reached, ends, errs, gaps, errors, returned, obs, verdicts = [], [], [], [], [], [], [], []
        for t in tests:
            d = latest.get(t["name"])
            if d is None or d["result"].get("untested"):
                gaps.append("[{}] {}~{}도 미시험{}".format(t["name"], t["min"], t["max"],
                                                       " (" + d["result"]["stop_reason"] + ")" if d else ""))
                verdicts.append(sc.V_NONE)
                returned.append("{}:-".format(t["name"]))
                continue
            r = d["result"]
            verdicts.append(r.get("verdict"))
            if r.get("reached_min") is not None:
                reached.append("[{}] {}~{}".format(t["name"], r["reached_min"], r["reached_max"]))
                ends.append("[{}] {}도→{} / {}도→{}".format(t["name"], r["reached_min"], r.get("reached_min_reads"),
                                                           r["reached_max"], r.get("reached_max_reads")))
            if r.get("max_abs_error_deg") is not None:
                errs.append(r["max_abs_error_deg"])
            gaps += ["[{}] {}".format(t["name"], g) for g in r.get("gaps", [])]
            errors += ["[{}] {}".format(t["name"], f) for f in r.get("fail_rows", [])]
            if r.get("verdict") == sc.V_NONE and r.get("stop_reason"):
                errors.append("[{}] 실행 거부: {}".format(t["name"], r["stop_reason"]))
            returned.append("{}:{}".format(t["name"], "예" if r.get("returned") else "아니오"))
            obs += ["[{}] {}{}".format(t["name"], (o.get("kind") + ": ") if o.get("kind") else "", o.get("text") or "")
                    for o in d.get("observations", []) if o.get("test") in (None, "", d.get("label"))]
        if tests and all(v == sc.V_FULL for v in verdicts):
            verdict = sc.V_FULL
        elif any(v == sc.V_FAIL for v in verdicts):
            verdict = sc.V_FAIL
        elif reached:
            verdict = sc.V_PARTIAL
        else:
            verdict = "미시험"
        api = API_RANGE[sid]
        cover = ""
        if verdict == sc.V_FULL:
            tmin, tmax = min(t["min"] for t in tests), max(t["max"] for t in tests)
            if (tmin, tmax) != tuple(api):
                cover = " (API {}~{} 중 {}~{}만 승인)".format(api[0], api[1], tmin, tmax)
            short = [t["name"] for t in tests if t.get("target") and [t["min"], t["max"]] != list(t["target"])]
            if short:
                cover += " (목표 범위보다 좁게 승인: {})".format(", ".join(short))
        rows.append({
            "servo": sid, "api": "{}~{}".format(*api), "target": ", ".join(target) or "-",
            "approved": ", ".join(approved) or "-",
            "reached": "; ".join(reached) or "-", "ends": "; ".join(ends) or "-",
            "max_err": max(errs) if errs else "-", "returned": ", ".join(returned) or "-",
            "errors": "; ".join(errors) or "없음", "gaps": "; ".join(gaps) or "없음",
            "obs": "; ".join(obs) or "(기록 없음)", "verdict": verdict + cover,
            "_latest": latest, "_history": history,
        })
    return rows


def step_table(d):
    p = os.path.join(d["_dir"], "steps.csv") if d.get("_dir") else None
    if not p or not os.path.exists(p):
        return []
    out = ["| 단계 | 구분 | 이동 전 | 목표 | 실측(정착 후) | 최대 오차 | 다른 관절 변화 | 오류 | 결과 |",
           "|---|---|---|---|---|---|---|---|---|"]
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if d.get("label") and r.get("test") != d["label"]:
                continue
            out.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r["step"], r["phase"], r["before_deg"], r["target_deg"], r["settle_reads"], r["max_abs_error_deg"],
                r["others_max_change_deg"], (r["comm_error"] or r["arm_lib_output"] or "-").replace("|", "/"),
                r["result"]))
    return out


def render(cfg, runs, detail=True):
    rows = build_rows(cfg, runs)
    L = ["### 관절별 결과", "",
         "- API 허용 = Arm_Lib 변환식 범위(안전 범위 아님) / 목표 = 최종 검증하려는 범위 / 최종 승인 = 실행에 쓴 사용자 승인 값 / "
         "도달 확인 = '통과' 판정 목표의 최소~최대 / 끝점 실측 = 그 목표에서 정착 후 5회 읽은 값",
         "- 통과 지점 사이의 모든 연속 각도를 보장하지 않는다. 도달 실패 지점을 기계적 한계로 단정하지 않는다. "
         "전류·토크 피드백이 없어 과부하는 자동 감지하지 못한다.", "",
         "| 서보 | API 허용 | 목표 | 최종 승인 | 도달 확인 최소~최대 목표 | 끝점 실측 | 최대 오차 | 복귀 | 오류 | 미시험·미도달 구간 | 사용자 관찰 | 판정 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| {servo} | {api} | {target} | {approved} | {reached} | {ends} | {max_err} | {returned} | {errors} | {gaps} | {obs} | **{verdict}** |"
                 .format(**{k: str(v).replace("|", "/") for k, v in r.items() if not k.startswith("_")}))
    if detail:
        for r in rows:
            L += ["", "## 서보 {} 단계 기록".format(r["servo"]), ""]
            if not r["_latest"]:
                L.append("실행 기록 없음")
            for name, d in sorted(r["_latest"].items()):
                L += ["### 시험 '{}' — 실행 {} ({})".format(name, d["run_id"], d["result"].get("verdict")), ""]
                L += step_table(d) or ["(단계 기록 없음)"]
                L.append("")
    return L


def main(cfg):
    runs = collect()
    L = ["# DOFBOT 서보 1~6 전체 범위 검증 — 최종 보고서", "",
         "- 작성: {}".format(time.strftime("%Y-%m-%d %H:%M:%S")),
         "- 근거: 실제 하드웨어 실행 기록 (시뮬레이션·dry-run 제외), 시험 기록 {}건".format(len(runs)), ""]
    L += render(cfg, runs)
    os.makedirs(sc.LOG_ROOT, exist_ok=True)
    out = os.path.join(sc.LOG_ROOT, "REPORT_{}.md".format(time.strftime("%Y%m%d-%H%M%S")))
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:16]))
    print("\n저장: {}".format(out))
    return 0
