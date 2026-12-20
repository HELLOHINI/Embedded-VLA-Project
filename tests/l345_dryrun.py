# -*- coding: utf-8 -*-
"""L3·L4 명령 해석 dry-run (로봇·카메라 없음, 동작 명령 없음). 가상 관측 목록에 대해 계획만 출력하고 기대값과 비교.

  python3 tests/l345_dryrun.py                 기본 시험 전부 (L3 변형 20 + L4 + 되묻기·거부)
  python3 tests/l345_dryrun.py "문장"          가상 장면에서 문장 하나 해석 결과 출력
  python3 tests/l345_dryrun.py --log robot/pick_logs/gui_....json "문장"   저장된 실제 검출 목록 (종류만) 으로 해석

좌우: 왼쪽 = 로봇 뒤에서 볼 때 왼쪽 (실물 박스 설정: blue). 색상 단어도 실물 설정 기준.
"""
import json
import os
import sys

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


# 가상 장면 A: 6 클래스 정상 하나씩
A = [row(1, k) for k in ("wood_cube", "pingpong", "eraser", "battery", "paper_cup", "vita500")]
# 가상 장면 B: 정상·불량 섞임, 같은 종류 여러 개
B = [row(1, "wood_cube"), row(2, "wood_cube"), row(3, "wood_cube", "DEFECT", "surface_mark"), row(1, "vita500"),
     row(2, "vita500", "DEFECT", "cap_missing"), row(3, "vita500", "DEFECT", "label_missing_or_damaged"),
     row(1, "pingpong", "DEFECT", "dent"), row(1, "battery"), row(1, "paper_cup", "DEFECT", "deformation")]

# 장면 C: 2026-12-07 13:50 실제 관측 (agent_20261207.jsonl) — 건전지, 나무큐브, 불량 나무큐브, 불량 탁구공
C = [row(1, "pingpong", "DEFECT", "dent"), row(1, "wood_cube"), row(2, "wood_cube", "DEFECT", "surface_mark"), row(1, "battery")]
C0 = C[:3]                                                      # 건전지 없음
C2 = C + [row(3, "wood_cube")]                                  # 정상 큐브 2개
CU = C[:2] + [row(2, "wood_cube", "UNKNOWN"), C[3]]             # 품질 미확인 큐브
CD = [C[2], C[1], C[3]]                                         # 불량 큐브가 목록 앞

# (문장, 장면, 기대 상태, 기대 [(대상, 목적지)] 또는 None=확인 안 함)
L3 = [
    ("건전지를 왼쪽 박스에 넣어줘", A, "PLAN_ONLY", [("battery-1", "left")]),
    ("배터리 왼쪽 상자에 넣어", A, "PLAN_ONLY", [("battery-1", "left")]),
    ("AA 건전지를 좌측 박스로 옮겨줘", A, "PLAN_ONLY", [("battery-1", "left")]),
    ("왼쪽 상자에 건전지 넣어주세요", A, "PLAN_ONLY", [("battery-1", "left")]),
    ("원목큐브를 오른쪽 상자에 놓아", A, "PLAN_ONLY", [("wood_cube-1", "right")]),
    ("나무블록 우측 박스로 치워줘", A, "PLAN_ONLY", [("wood_cube-1", "right")]),
    ("큐브 오른쪽에 넣어", A, "PLAN_ONLY", [("wood_cube-1", "right")]),
    ("지우개 좀 왼쪽 박스에 넣어줄래", A, "PLAN_ONLY", [("eraser-1", "left")]),
    ("지우개를 왼쪽 상자로 정리해 주세요", A, "PLAN_ONLY", [("eraser-1", "left")]),
    ("비타500을 오른쪽 박스에 넣어", A, "PLAN_ONLY", [("vita500-1", "right")]),
    ("비타민음료 오른쪽 상자에 담아줘", A, "PLAN_ONLY", [("vita500-1", "right")]),
    ("병을 우측 상자로 옮겨", A, "PLAN_ONLY", [("vita500-1", "right")]),
    ("탁구공 왼쪽에 넣어줘", A, "PLAN_ONLY", [("pingpong-1", "left")]),
    ("공을 좌측 박스에 버려", A, "PLAN_ONLY", [("pingpong-1", "left")]),
    ("종이컵을 오른쪽 상자에 모아줘", A, "PLAN_ONLY", [("paper_cup-1", "right")]),
    ("컵 오른쪽 박스로 옮겨주세요", A, "PLAN_ONLY", [("paper_cup-1", "right")]),
    ("파란 상자에 탁구공 넣어", A, "PLAN_ONLY", [("pingpong-1", "left")]),
    ("빨간색 박스로 지우개 옮겨줘", A, "PLAN_ONLY", [("eraser-1", "right")]),
    ("불량품을 왼쪽 박스에 넣어", B, "PREVIEW_ONLY", [("wood_cube-3", "left"), ("vita500-2", "left"), ("vita500-3", "left"),
                                                    ("pingpong-1", "left"), ("paper_cup-1", "left")]),
    ("결함 있는 것 오른쪽 상자로 치워줘", B, "PREVIEW_ONLY", [("wood_cube-3", "right"), ("vita500-2", "right"), ("vita500-3", "right"),
                                                          ("pingpong-1", "right"), ("paper_cup-1", "right")]),
]
L4 = [
    ("정상 큐브 두 개를 왼쪽 박스에 넣어", B, "PREVIEW_ONLY", [("wood_cube-1", "left"), ("wood_cube-2", "left")]),
    ("정상 큐브 하나만 왼쪽에 넣어", B, "PREVIEW_ONLY", [("wood_cube-1", "left")]),
    ("정상 큐브 세 개를 왼쪽에 넣어", B, "CLARIFY", None),
    ("큐브 전부 오른쪽에 넣어", B, "PREVIEW_ONLY", [("wood_cube-1", "right"), ("wood_cube-2", "right"), ("wood_cube-3", "right")]),
    ("뚜껑 없는 비타500은 왼쪽에 넣고 라벨 없는 비타500은 오른쪽에 넣어", B, "PREVIEW_ONLY", [("vita500-2", "left"), ("vita500-3", "right")]),
    ("먼저 건전지를 왼쪽에 넣고 그다음 정상 비타500을 오른쪽에 넣어", B, "PREVIEW_ONLY", [("battery-1", "left"), ("vita500-1", "right")]),
    ("건전지를 왼쪽에 넣고 마지막에 찌그러진 컵을 오른쪽에 넣어", B, "PREVIEW_ONLY", [("battery-1", "left"), ("paper_cup-1", "right")]),
    ("건전지가 있으면 왼쪽에 넣어", B, "PREVIEW_ONLY", [("battery-1", "left")]),
    ("지우개가 있으면 왼쪽에 넣고 없으면 건전지를 오른쪽에 넣어", B, "PREVIEW_ONLY", [("battery-1", "right")]),
    ("불량품은 왼쪽에 넣고 나머지는 오른쪽에 넣어", B, "PREVIEW_ONLY",
     [("wood_cube-3", "left"), ("vita500-2", "left"), ("vita500-3", "left"), ("pingpong-1", "left"), ("paper_cup-1", "left"),
      ("wood_cube-1", "right"), ("wood_cube-2", "right"), ("vita500-1", "right"), ("battery-1", "right")]),
    ("비타500 빼고 전부 오른쪽에 넣어", B, "PREVIEW_ONLY", None),
    ("정상품만 왼쪽 박스에 넣어", B, "PREVIEW_ONLY", [("wood_cube-1", "left"), ("wood_cube-2", "left"), ("vita500-1", "left"), ("battery-1", "left")]),
    ("불량품만 오른쪽에 넣어", B, "PREVIEW_ONLY", None),
    ("얼룩진 큐브를 오른쪽에 넣어", B, "PREVIEW_ONLY", [("wood_cube-3", "right")]),
]
_TWO = "건전지가 있으면 나무큐브를 오른쪽으로 옮기고 건전지가 없으면 불량품을 왼쪽으로 옮겨줘"
_DEF = [("pingpong-1", "left"), ("wood_cube-2", "left")]
_FST = [("pingpong-1", "right"), ("wood_cube-2", "right"), ("wood_cube-1", "left")]
COND = [                                                        # 2026-12-07 조건 물체 반복, 이름만 말하면 정상품
    (_TWO, C, "PREVIEW_ONLY", [("wood_cube-1", "right"), ("wood_cube-2", "right")]),
    (_TWO, C0, "PREVIEW_ONLY", _DEF),
    ("건전지가 있으면 나무큐브를 오른쪽으로 옮겨줘", C, "PREVIEW_ONLY", [("wood_cube-1", "right"), ("wood_cube-2", "right")]),
    ("건전지가 없으면 불량품을 왼쪽으로 옮기고, 건전지가 있으면 나무큐브를 오른쪽으로 옮겨줘", C, "PREVIEW_ONLY", [("wood_cube-1", "right"), ("wood_cube-2", "right")]),
    ("배터리가 있으면 큐브를 오른쪽에 넣고 그리고 건전지가 없으면 불량품을 왼쪽에 넣어", C0, "PREVIEW_ONLY", _DEF),
    ("건전지가 있으면 오른쪽으로 옮기고 건전지가 없으면 불량품을 왼쪽으로 옮겨줘", C, "PREVIEW_ONLY", [("battery-1", "right")]),
    ("건전지가 있으면 건전지를 왼쪽에 넣고 나무큐브를 오른쪽에 넣고 건전지가 없으면 불량품을 왼쪽에 넣어", C, "PREVIEW_ONLY",
     [("battery-1", "left"), ("wood_cube-1", "right"), ("wood_cube-2", "right")]),
    ("건전지가 있으면 나무큐브를 오른쪽으로 옮기고 지우개가 없으면 불량품을 왼쪽으로 옮겨줘", C, "PREVIEW_ONLY", [("wood_cube-1", "right")] + _DEF),   # 서로 다른 조건: 각각 판단
    ("건전지가 있으면 나무큐브를 옮기고 건전지가 없으면 불량품을 왼쪽으로 옮겨줘", C, "CLARIFY", None),            # 방향이 정말 빠짐
    ("나무큐브를 오른쪽으로 옮겨줘", C, "PLAN_ONLY", [("wood_cube-1", "right"), ("wood_cube-2", "right")]),
    ("불량 나무큐브를 왼쪽으로 옮겨줘", C, "PREVIEW_ONLY", [("wood_cube-2", "left")]),
    ("큐브 하나를 오른쪽에 넣어", CD, "PREVIEW_ONLY", [("wood_cube-1", "right")]),
    ("큐브 전부 오른쪽에 넣어", C, "PREVIEW_ONLY", [("wood_cube-1", "right"), ("wood_cube-2", "right")]),
    # '먼저' 위치 (2026-12-07 14:11 실제 명령)
    ("불량품을 오른쪽에 먼저 옮기고 나무큐브를 왼쪽으로 옮겨줘", C, "PREVIEW_ONLY", _FST),
    ("불량품을 먼저 오른쪽에 옮기고 나무큐브를 왼쪽으로 옮겨줘", C, "PREVIEW_ONLY", _FST),
    ("먼저 불량품을 오른쪽에 옮기고 나무큐브를 왼쪽으로 옮겨줘", C, "PREVIEW_ONLY", _FST),
    ("불량품 먼저 오른쪽 박스에 넣고 나무큐브를 왼쪽에 넣어줘", C, "PREVIEW_ONLY", _FST),
    ("오른쪽 박스에 먼저 불량품을 넣고 나무큐브를 왼쪽에 넣어줘", C, "PREVIEW_ONLY", _FST),
    ("불량품을 오른쪽 상자로 우선 옮기고 그다음 나무큐브를 왼쪽으로 옮겨줘", C, "PREVIEW_ONLY", _FST),
    ("건전지를 오른쪽에 먼저 옮겨줘", C, "PLAN_ONLY", [("battery-1", "right")]),
    ("건전지랑 나무큐브를 먼저 오른쪽에 넣고 불량품을 왼쪽에 넣어", C, "PREVIEW_ONLY", [("battery-1", "right"), ("wood_cube-1", "right")] + _DEF),
    ("나무큐브를 왼쪽으로 옮기고 불량품을 오른쪽에 먼저 옮겨줘", C, "CLARIFY", None),      # 말한 순서와 '먼저' 가 반대
    ("나무큐브를 오른쪽으로 옮겨줘", C2, "CLARIFY", None),          # 정상 큐브 2개면 되묻기 유지
    ("나무큐브를 오른쪽으로 옮겨줘", CU, "CLARIFY", None),          # 품질 미확인이 섞이면 되묻기 유지
]
# 'ㅇㅇㅇ 불량품' = '불량품 ㅇㅇㅇ' (2026-12-07 14:12 실제 명령). 모든 종류·품질, 목적어 앞뒤 순서
D = [row(1, k) for k in ("wood_cube", "pingpong", "paper_cup", "vita500", "eraser", "battery")] + \
    [row(2, "wood_cube", "DEFECT", "surface_mark"), row(2, "pingpong", "DEFECT", "dent"), row(2, "paper_cup", "DEFECT", "deformation"),
     row(2, "vita500", "DEFECT", "cap_missing"), row(3, "vita500", "DEFECT", "label_missing_or_damaged")]
TAIL = []
for _ko, _k, _ids in (("비타오백", "vita500", (2, 3)), ("비타500", "vita500", (2, 3)), ("나무큐브", "wood_cube", (2,)), ("큐브", "wood_cube", (2,)),
                      ("탁구공", "pingpong", (2,)), ("종이컵", "paper_cup", (2,)), ("컵", "paper_cup", (2,))):
    _w = [("{}-{}".format(_k, i), "right") for i in _ids]
    for _t in ("{} 불량품을 오른쪽으로 옮겨줘", "{} 불량을 오른쪽으로 옮겨줘", "불량품 {} 오른쪽으로 옮겨줘", "오른쪽에 {} 불량품 전부 넣어줘"):
        TAIL.append((_t.format(_ko), D, "PREVIEW_ONLY", _w))
    TAIL.append(("{} 정상품을 왼쪽에 넣어줘".format(_ko), D, "PREVIEW_ONLY", [(_k + "-1", "left")]))
TAIL += [("비타오백 불량품 하나를 오른쪽에 넣어", D, "PREVIEW_ONLY", [("vita500-2", "right")]),
         ("탁구공 불량품을 먼저 오른쪽에 넣고 나무큐브를 왼쪽에 넣어", D, "PREVIEW_ONLY", [("pingpong-2", "right"), ("wood_cube-1", "left"), ("wood_cube-2", "left")]),
         ("종이컵 불량품이 있으면 오른쪽에 넣고 종이컵 불량품이 없으면 건전지를 왼쪽에 넣어", D, "PREVIEW_ONLY", [("paper_cup-2", "right")]),
         ("탁구공 불량품이랑 나무큐브 불량품을 왼쪽에 넣어", D, "PREVIEW_ONLY", [("pingpong-2", "left"), ("wood_cube-2", "left")]),
         ("건전지 불량품을 왼쪽에 넣어", D, "REFUSE", None), ("정상 비타오백 불량품을 왼쪽에 넣어", D, "CLARIFY", None)]
# 이름만 말하면 정상·불량 모두 (2026-12-07). 종류별: 둘 다 / 불량만 / 정상만
NAME = []
for _ko, _k, _ids in (("나무큐브", "wood_cube", (2,)), ("탁구공", "pingpong", (2,)), ("종이컵", "paper_cup", (2,)), ("비타오백", "vita500", (2, 3))):
    _n, _d = [(_k + "-1", "left")], [("{}-{}".format(_k, x), "left") for x in _ids]
    _t = _ko + " 왼쪽으로 옮겨줘"
    NAME += [(_t, D, "PLAN_ONLY", _n + _d), (_t, [r for r in D if r["quality"] == "DEFECT"], "PLAN_ONLY", _d),
             (_t, [r for r in D if r["quality"] == "NORMAL"], "PLAN_ONLY", _n),
             ("불량품 {} 왼쪽으로 옮겨줘".format(_ko), D, "PREVIEW_ONLY", _d), ("정상 {} 왼쪽으로 옮겨줘".format(_ko), D, "PREVIEW_ONLY", _n),
             ("{} 불량품은 오른쪽에 넣고 {} 왼쪽에 넣어".format(_ko, _ko), D, "PREVIEW_ONLY", [(x, "right") for x, _ in _d] + _n),
             ("{} 왼쪽에 넣고 {} 불량품은 오른쪽에 넣어".format(_ko, _ko), D, "PREVIEW_ONLY", _n + [(x, "right") for x, _ in _d])]
NAME += [("나무큐브를 왼쪽으로 옮기고 불량품을 오른쪽으로 옮겨줘", C, "PREVIEW_ONLY", [("wood_cube-1", "left"), ("pingpong-1", "right"), ("wood_cube-2", "right")]),
         ("나무큐브랑 탁구공을 왼쪽에 넣어", C, "PREVIEW_ONLY", [("pingpong-1", "left"), ("wood_cube-1", "left"), ("wood_cube-2", "left")]),
         ("뚜껑 없는 비타500을 오른쪽에 넣고 비타500을 왼쪽에 넣어", D, "PREVIEW_ONLY", [("vita500-2", "right"), ("vita500-1", "left"), ("vita500-3", "left")])]
# 방향을 맡기는 말 (2026-12-08): 물체마다 가까운 박스 (side)
G = [dict(r, side=x) for r, x in zip(C, ("left", "right", "left", "right"))]      # 불량 탁구공 왼쪽, 나무큐브 오른쪽, 불량 큐브 왼쪽, 건전지 오른쪽
_B, _Q, _F = [("battery-1", "right")], [("wood_cube-1", "right"), ("wood_cube-2", "left")], [("pingpong-1", "left"), ("wood_cube-2", "left")]
AUTO = [(t, G, "PLAN_ONLY", _B) for t in ("건전지 알아서 옮겨줘", "건전지를 아무데나 옮겨", "건전지 아무 곳이나 옮겨줘", "건전지를 아무 박스에나 넣어줘", "알아서 건전지를 치워줘", "건전지 어디든 넣어줘",
                                          "건전지를 적당한 곳에 넣어줘", "건전지는 네 맘대로 옮겨", "건전지 알아서 해줘", "건전지를 어느 쪽이든 상관없이 넣어줘", "건전지 좀 알아서 잘 옮겨줘", "건전지를 알아서 판단해서 옮겨줘")]
AUTO += [("나무큐브 아무데나 옮겨줘", G, "PLAN_ONLY", _Q), ("불량품은 알아서 치워줘", G, "PREVIEW_ONLY", _F), ("전부 알아서 옮겨줘", G, "PREVIEW_ONLY", [_F[0], _Q[0], _Q[1], _B[0]]),
         ("건전지를 알아서 왼쪽에 넣어줘", G, "PLAN_ONLY", [("battery-1", "left")]), ("건전지는 왼쪽에 넣고 정상 큐브는 아무데나 넣어", G, "PREVIEW_ONLY", [("battery-1", "left"), _Q[0]]),
         ("건전지가 있으면 불량품을 아무데나 옮기고 없으면 큐브를 왼쪽에 넣어", G, "PREVIEW_ONLY", _F), ("건전지 옮겨줘", G, "CLARIFY", None), ("드라이버 알아서 옮겨줘", G, "REFUSE", None),
         ("알아서 옮겨줘", G, "CLARIFY", None), ("건전지를 아무데나 던져", G, "REFUSE", None)]
DIALOG = [
    ("큐브를 왼쪽에 넣어", B, "CLARIFY", None),          # 같은 종류 여러 개
    ("건전지 옮겨줘", A, "CLARIFY", None),               # 목적지 없음
    ("그거 왼쪽에 넣어", A, "CLARIFY", None),            # 대상 지시어
    ("왼쪽 박스에 넣어", A, "CLARIFY", None),            # 대상 없음
    ("망치를 왼쪽 박스에 넣어", A, "REFUSE", None),      # 없는 물체 이름
    ("공을 던져", A, "REFUSE", None),                   # 지원하지 않는 동작
    ("지우개를 가운데 상자에 넣어", A, "REFUSE", None),    # 지원하지 않는 목적지
    ("지우개를 오른쪽에 넣지 마", A, "REFUSE", None),     # 부정
    ("뚜껑 없는 비타500을 왼쪽에 넣어", A, "REFUSE", None),  # 관측에 없는 대상
]


def run_one(text, rows):
    return E.CommandRecognizer().analyze(text, rows)


def check(suite_name, suite):
    bad = 0
    print("=== {} ({}개)".format(suite_name, len(suite)))
    for text, rows, want_st, want_acts in suite:
        r = run_one(text, rows)
        got = [(a["object_id"], a["destination_box"]) for a in r["actions"]]
        okk = r["status"] == want_st and (want_acts is None or got == want_acts)
        bad += not okk
        print("{} {:<44} -> {} {} {}".format("OK " if okk else "XX ", text, r["status"], r.get("reason") or "", got))
        if not okk:
            print("      기대: {} {}".format(want_st, want_acts))
    return bad


def main(argv):
    if len(argv) >= 1 and argv[0] != "--log":
        r = run_one(argv[0], B)
        print(json.dumps({k: r[k] for k in ("status", "reason", "route", "actions", "trace")}, ensure_ascii=False, indent=1))
        return 0
    if len(argv) >= 3 and argv[0] == "--log":
        rec = json.load(open(argv[1], encoding="utf-8"))
        rows = []
        for i, d in enumerate(rec.get("detections") or []):
            if d["class_name"] != "defect":
                rows.append(row(i + 1, d["class_name"]))
        r = run_one(argv[2], rows)
        print(json.dumps({"rows": rows, "status": r["status"], "reason": r["reason"], "actions": r["actions"]}, ensure_ascii=False, indent=1))
        return 0
    bad = check("L3 단일 명령 변형", L3) + check("L4 복합 명령", L4) + check("조건 반복·이름만", COND) + check("종류 뒤 불량품", TAIL) + check("이름만 = 정상+불량", NAME) + check("방향 맡김", AUTO) + check("되묻기·거부", DIALOG)
    print("\n불일치 {}개".format(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
