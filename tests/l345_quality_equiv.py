# -*- coding: utf-8 -*-
"""품질 그룹 제외 정규화 확인 (로봇 없음): 'Q 빼고 전부' 와 '반대 품질 선택' 이 engine.resolve 에서 같은 결과인지 무작위 장면으로 비교.
장면에 UNKNOWN·SUSPECT_DEFECT 품질을 섞어 대상이 달라지는 경우가 있는지도 확인. 그리고 '나머지 + 종류' 되묻기 규칙 확인.

  python3 tests/l345_quality_equiv.py
"""
import itertools
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "language")]
from l345 import engine as E, semantics as S   # noqa: E402

KINDS = ("wood_cube", "pingpong", "eraser", "battery", "paper_cup", "vita500")
QUAL = ("NORMAL", "DEFECT", "UNKNOWN", "SUSPECT_DEFECT")


def outcome(p, rows):
    try:
        r = E.resolve(p, rows)
        return ("OK", tuple((a["object_id"], a["destination_box"]) for a in r["actions"]))
    except S.SourceError as e:
        return (e.status, str(e))


def main():
    rnd = random.Random(1205)
    n = diff = changed = 0
    unknown_cases = 0
    for _ in range(20000):
        rows = []
        for i in range(rnd.randint(0, 8)):
            k = rnd.choice(KINDS)
            q = rnd.choice(QUAL if rnd.random() < .3 else QUAL[:2])
            rows.append({"object_id": "o{}".format(i), "identity": k, "quality": q})
        q = rnd.choice(("NORMAL", "DEFECT"))
        ex = [S.selector(quality=q)]
        if rnd.random() < .4:
            ex.append(S.selector(rnd.choice(KINDS)))          # 종류 제외 함께
        first = S.move([S.selector(rnd.choice(KINDS))], "left")
        tgt = S.selector(count=rnd.choice((0, 0, 1, 2)))
        mv = S.move([tgt], "right", exclude=ex, remaining=rnd.random() < .5, total=rnd.choice((0, 0, 2)))
        steps = [first, mv] if (mv["remaining"] or rnd.random() < .5) else [mv]
        p = S.canonical(S.plan(None, steps))
        np_ = S.normalize(p)
        if np_ == p:
            continue
        changed += 1
        a, b = outcome(p, rows), outcome(np_, rows)
        unknown_cases += any(r["quality"] not in ("NORMAL", "DEFECT") for r in rows)
        n += 1
        if a != b:
            diff += 1
            if diff <= 5:
                print("다름:", rows, p, a, b)
    print("품질 그룹 제외 정규화: 비교 {}건 (UNKNOWN/SUSPECT 포함 장면 {}건), 결과 다름 {}건".format(n, unknown_cases, diff))

    # 종류 이름이 있는 대상은 바꾸지 않음 (되묻기 규칙이 달라 같지 않음)
    p = S.canonical(S.plan(None, [S.move([S.selector("wood_cube")], "left", exclude=[S.selector(quality="DEFECT")])]))
    print("종류 이름 대상은 정규화 안 함:", S.normalize(p) == p)

    B = [{"object_id": "wood_cube-{}".format(i), "identity": "wood_cube", "quality": q} for i, q in ((1, "NORMAL"), (2, "NORMAL"), (3, "DEFECT"))] + \
        [{"object_id": "battery-1", "identity": "battery", "quality": "NORMAL"}]
    rec = E.CommandRecognizer()
    for t in ("정상 큐브 하나는 왼쪽에 넣고 나머지 큐브는 오른쪽에 넣어", "건전지는 왼쪽에 넣고 나머지 큐브는 오른쪽에 넣어",
              "큐브를 왼쪽에 넣어", "그 큐브 왼쪽에 넣어", "건전지는 왼쪽에 넣고 그 큐브는 오른쪽에 넣어",
              "불량품 빼고 전부 오른쪽에 넣어", "정상품 전부 오른쪽에 넣어", "정상품 빼고 다 왼쪽에 넣어"):
        r = rec.analyze(t, B)
        print("  {:<40} -> {} {} {}".format(t, r["status"], r.get("reason") or "", [(a["object_id"], a["destination_box"]) for a in r["actions"]]))
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
