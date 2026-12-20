# -*- coding: utf-8 -*-
"""L3·L4 명령 해석 — 실제 Ollama 모델 dry-run (로봇·카메라·GUI 없음, 동작 명령 없음).

  DOFBOT_OLLAMA_URL=http://127.0.0.1:11435 python3 tests/l345_ollama_dryrun.py          기본 문장 전부
  DOFBOT_OLLAMA_URL=... python3 tests/l345_ollama_dryrun.py --force-llm "문장"           단순 명령도 모델 경로로 강제 (RULE_FAST 생략 안 함)
  python3 tests/l345_ollama_dryrun.py --mock                                            가짜 모델 (서버 없이 검증 동작만)

각 문장: 실제 모델 호출 -> JSON 계획 -> 원문 검증 (semantics.verify, 완화 없음) -> 가상 관측에서 대상 결정.
출력: 경로, 실제 모델 호출 수, 호출별 응답 시간, 검증 결과, 규칙 해석과의 일치, 대상 목록. 결과는 integration/agent_logs/ollama_dryrun_*.jsonl.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(PROJECT, "language")]
from l345 import engine as E, semantics as S   # noqa: E402

S.set_box_colors({"left": ("파란색", "파랑색", "파란", "파랑"), "right": ("빨간색", "빨강색", "빨간", "빨강")})


def row(i, k, q="NORMAL", c=None):
    r = {"object_id": "{}-{}".format(k, i), "identity": k, "quality": q}
    if c:
        r["cause"] = c
    return r


B = [row(1, "wood_cube"), row(2, "wood_cube"), row(3, "wood_cube", "DEFECT", "surface_mark"), row(1, "vita500"),
     row(2, "vita500", "DEFECT", "cap_missing"), row(1, "pingpong", "DEFECT", "dent"), row(1, "battery"), row(1, "eraser")]

# (분류, 문장) — 프롬프트 예시 문장 ('탁구공은 ... 나머지는', '큐브 두 개는 ... 나머지 큐브는') 과 다른 문장으로 확인
CASES = [
    ("나머지", "불량품은 왼쪽에 넣고 나머지는 오른쪽에 넣어"),           # 이번 실패 문장
    ("나머지", "정상품은 왼쪽에 넣고 나머지는 오른쪽에 넣어"),
    ("나머지", "건전지를 왼쪽에 넣고 나머지는 오른쪽에 넣어"),
    ("나머지", "먼저 지우개를 오른쪽에 넣고 그다음 나머지는 왼쪽에 넣어"),
    ("나머지", "정상 큐브 하나는 왼쪽에 넣고 나머지 큐브는 오른쪽에 넣어"),
    ("개수", "정상 큐브 두 개를 왼쪽 박스에 넣어"),
    ("개수", "큐브 전부 오른쪽에 넣어"),
    ("순서", "먼저 건전지를 왼쪽에 넣고 그다음 정상 비타500을 오른쪽에 넣어"),
    ("순서", "건전지를 왼쪽에 넣고 마지막에 얼룩진 큐브를 오른쪽에 넣어"),
    ("조건", "지우개가 있으면 왼쪽에 넣고 없으면 건전지를 오른쪽에 넣어"),
    ("조건", "종이컵이 있으면 왼쪽에 넣고 없으면 건전지를 오른쪽에 넣어"),
    ("제외", "비타500 빼고 전부 오른쪽에 넣어"),
    ("제외", "큐브를 제외하고 전부 왼쪽에 넣어"),
    # 표현을 바꾼 문장 (프롬프트 예시와 다른 종류·어순·조사)
    ("개수*", "모든 큐브를 오른쪽 상자로 옮겨줘"),
    ("개수*", "건전지 다 왼쪽에 넣어"),
    ("개수*", "비타500은 전부 왼쪽 박스에 넣어줘"),
    ("개수*", "정상품 전부 오른쪽에 넣어"),
    ("제외*", "건전지 빼고 모두 왼쪽에 넣어"),
    ("제외*", "불량품 빼고 전부 오른쪽에 넣어"),
    ("제외*", "지우개를 제외하고 다 오른쪽 상자에 넣어줘"),
    ("제외*", "정상품 중에서 큐브 빼고 전부 오른쪽에 넣어"),
    ("나머지*", "찌그러진 탁구공은 오른쪽에 넣고 남은 것은 왼쪽에 넣어"),
    ("조건*", "건전지가 있으면 오른쪽에 넣고 없으면 지우개를 왼쪽에 넣어"),
    ("순서*", "우선 지우개를 왼쪽에 넣고 그다음 뚜껑 없는 비타500을 오른쪽에 넣어"),
    # 2026-12-05 추가: 나머지 + 종류 (되묻지 않고 남은 그 종류 전부), 품질 그룹 제외 (반대 품질 선택과 공통 의미)
    ("나머지+종류", "정상 큐브 하나는 오른쪽에 넣고 나머지 큐브는 왼쪽에 넣어"),
    ("나머지+종류", "건전지는 왼쪽에 넣고 나머지 큐브는 오른쪽에 넣어"),
    ("나머지+종류", "불량 비타500은 왼쪽에 넣고 나머지 비타500은 오른쪽에 넣어"),
    ("품질제외", "정상품을 제외하고 전부 오른쪽에 넣어"),
    ("품질제외", "불량품을 빼고 모두 왼쪽에 넣어줘"),
    ("품질제외", "불량품 제외하고 다 오른쪽 상자로 옮겨"),
]


class FakeLLM(object):
    """--mock: 서버 없이 검증 경로만. '나머지' 문장에 일부러 NORMAL 로 잘못 답해 검증이 막는지 확인."""

    def generate(self, tag, messages, schema, budget, timeout):
        cmd = messages[-1]["content"]
        p = S.canonical(S.compile_source(cmd))
        if "나머지" in cmd and tag == "full":
            for m in p["then_steps"]:
                if m["remaining"]:
                    m["remaining"] = False
                    m["targets"] = [dict(kind="ANY", quality="NORMAL", cause="ANY", count=0)]
        return p


def run(client, text, force_llm=False):
    if force_llm:                                  # analyze() 의 LLM 분기와 같은 호출·검증 (엔진 코드 변경 없이 단순 명령도 모델로)
        b = E.Budget(client, 60, 2)
        t0 = time.monotonic()
        try:
            raw = b.generate("full", [dict(role="system", content=E.PROMPT), dict(role="user", content=text)], E.LLM_SCHEMA, 1400)
            p = S.verify(text, raw)
            b.receipts[-1]["accepted"] = True
            r = E.resolve(p, B)
            r.update(route="LLM(강제)")
        except Exception as e:   # noqa: BLE001
            r = E.result("BLOCKED", str(e), route="LLM(강제)")
        r.update(llm_calls=b.calls, receipts=b.receipts, seconds=round(time.monotonic() - t0, 3))
        return r
    return E.CommandRecognizer(client=client, deadline=60, max_calls=2).analyze(text, B)


def main(argv):
    mock = "--mock" in argv
    force = "--force-llm" in argv
    texts = [a for a in argv if not a.startswith("--")]
    if mock:
        client, label = FakeLLM(), "가짜 모델"
    else:
        url = os.environ.get("DOFBOT_OLLAMA_URL", "").strip()
        name = os.environ.get("DOFBOT_OLLAMA_MODEL", "qwen3:4b-instruct").strip()
        if not url:
            print("DOFBOT_OLLAMA_URL 미설정")
            return 2
        client = E.Ollama(url, name)
        t0 = time.monotonic()
        try:
            tags = client.tags(timeout=3.0)
        except Exception as e:   # noqa: BLE001
            print("모델 서버 응답 없음: {}".format(e))
            return 2
        print("모델 서버 응답: {} ({:.2f} s), 모델 {} {}".format(url, time.monotonic() - t0, name, "있음" if name in tags else "없음"))
        label = name
    cases = [("지정", t) for t in texts] if texts else CASES
    out = []
    bad = 0
    n_ver = n_exec = 0
    for cat, text in cases:
        rule = E.CommandRecognizer().analyze(text, B)          # 모델 없는 규칙 처리 결과 (기대 대상)
        rule_acts = [(a["object_id"], a["destination_box"]) for a in rule["actions"]]
        try:
            exp = S.canonical(S.compile_source(text))
        except S.SourceError as e:
            exp = None
            print("[규칙 해석 불가] {}: {}".format(text, e))
        r = run(client, text, force)
        acc = [x for x in r.get("receipts", []) if x.get("accepted")]
        same = bool(acc) and exp is not None and S.normalize(S.canonical(acc[-1]["raw"])) == S.normalize(exp)   # verify 와 같은 비교
        acts = [(a["object_id"], a["destination_box"]) for a in r["actions"]]
        # 검증 = 모델 계획이 원문 문법 해석과 같음 (규칙 경로는 해당 없음)
        # 실행 성공 = 실행 가능 상태 + 대상 있음 + 규칙 처리 결과와 같은 대상·순서. CLARIFY·BLOCKED·NO_ACTION 은 실행 성공 아님
        verified = r["route"].startswith("RULE") or same
        executable = r["status"] in ("PLAN_ONLY", "PREVIEW_ONLY") and bool(acts) and acts == rule_acts
        okk = verified and executable
        n_ver += verified
        n_exec += executable
        bad += not okk
        print("\n{} [{}] {}  (검증 {}, 실행 {})".format("OK" if okk else "XX", cat, text, "통과" if verified else "실패",
                                                      "가능" if executable else "불가 — " + r["status"]))
        print("   경로 {} | 실제 모델 호출 {}회 | 해석 {} s | 상태 {} {}".format(r["route"], r["llm_calls"], r["seconds"], r["status"], r.get("reason") or ""))
        for x in r.get("receipts", []):
            print("   호출 {:<5} {:>6.2f} s  검증 {}{}".format(x["tag"], x["seconds"], "통과" if x.get("accepted") else "실패",
                                                         " — " + (x.get("validation_error") or x.get("error") or "") if not x.get("accepted") else ""))
            if not x.get("accepted") and "raw" in x:
                print("     모델 출력: {}".format(json.dumps(x["raw"], ensure_ascii=False)))
        print("   대상: {}  (motion_authorized={}, dispatch_count={})".format(
            [(a["object_id"], a["destination_box"]) for a in r["actions"]], r.get("motion_authorized"), r.get("dispatch_count")))
        out.append({"category": cat, "text": text, "route": r["route"], "llm_calls": r["llm_calls"], "seconds": r["seconds"],
                    "status": r["status"], "reason": r.get("reason"), "same_as_rule": same, "verified": verified,
                    "executable": executable, "rule_actions": rule_acts, "ok": okk,
                    "receipts": [{k: v for k, v in x.items()} for x in r.get("receipts", [])],
                    "actions": [(a["object_id"], a["destination_box"]) for a in r["actions"]]})
    print("\n{} — 문장 {}개: 모델 검증 통과 {}개, 실행 성공 {}개 (CLARIFY 제외), 실패 {}개, 모델 호출 합계 {}회, 해석 시간 합계 {:.0f} s".format(
        label, len(out), n_ver, n_exec, bad, sum(x["llm_calls"] for x in out), sum(x["seconds"] for x in out)))
    if not mock and not os.environ.get("OLLAMA_DRYRUN_NOLOG"):
        d = os.path.join(PROJECT, "integration", "agent_logs")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "ollama_dryrun_{}.jsonl".format(time.strftime("%Y%m%d")))
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": label, "force_llm": force, "cases": out},
                               ensure_ascii=False) + "\n")
        print("기록: {}".format(os.path.relpath(p, PROJECT)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
