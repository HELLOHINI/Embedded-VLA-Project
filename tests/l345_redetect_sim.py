# -*- coding: utf-8 -*-
"""채팅 순차 실행 중 물체가 옮겨지는 경우 모의 시험 (로봇·카메라·검출 모델·GUI 없음, 기록은 임시 폴더).

  python3 tests/l345_redetect_sim.py
가짜 작업대 (물체 목록) 에서 실제 agent_l345 의 관측·계획·대상 선택·실행 순서를 그대로 돌림. _job_cycle 만 가짜 (물체를 목록에서 뺌).
"""
import os
import sys
import tempfile
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(P, "integration"), os.path.join(P, "robot"), os.path.join(P, "language")]
import agent_l345 as AG   # noqa: E402
import pick_place as PP   # noqa: E402
import zone_cal as ZC     # noqa: E402

TMP = tempfile.mkdtemp(prefix="l345_sim_")
AG.LOG_DIR, AG.LOOK_LOG, AG.REFIND_WAIT_S = TMP, os.path.join(TMP, "look.jsonl"), 0.01
PP.position_from_detection = lambda pf, d, H, C: {"center_mm": list(d["bbox_xyxy"][:2])}
ZC.match_zone = lambda bbox, z: {"zone": None}
LOOK = [85, 108, 2, 1, 90, 171]


def quiet(*a):
    pass


class Sim(object):
    """world: {이름: [종류, 품질, x, y]}. moves: 작업 n 번째 (1부터) 도중 실행할 함수. before: 작업 n 번째 검출 직전. fail: 파지 실패할 작업 번호."""

    def __init__(self, world, moves=None, before=None, fail=(), j6="held", seen=None):
        self.w, self.moves, self.before, self.fail, self.j6 = dict(world), moves or {}, before or {}, fail, j6
        self.n, self.placed, self.looks, self.seen = 0, [], 0, seen or {}
        G = types.SimpleNamespace(LOOK_TOL_DEG=1.5, LOG_DIR=TMP, BOX_KO={"blue": "왼쪽 박스", "red": "오른쪽 박스"}, info=quiet, warn=quiet,
                                  ok=quiet, err=quiet, CLASS_KO={"wood_cube": "나무큐브", "pingpong": "탁구공", "battery": "건전지", "vita500": "비타500", "defect": "불량품"})
        robot = types.SimpleNamespace(read=lambda ph: list(LOOK), abort=threading.Event(), abort_reason="", torque="켜짐")
        det = types.SimpleNamespace(fresh=self.fresh, paused=False, defect_kind=self.kind)
        self.gui = types.SimpleNamespace(
            robot=robot, det=det, look_ref=LOOK, job=None, H=None, C=None, zcal=None, zlock=threading.Lock(), speed_mode="normal", h_file="",
            args=types.SimpleNamespace(mock_arm=True, fake_detect=False), boxes={"blue": {"center_xy_mm": [0, 200]}, "red": {"center_xy_mm": [0, -200]}},
            update_phase=quiet, _save=lambda rec: "sim", _job_cycle=self.cycle, _stop=lambda rec, st, why: rec.update(stop={"stage": st, "why": why}))
        os.environ.pop("DOFBOT_OLLAMA_URL", None)
        self.a = AG.Agent(self.gui, G)
        self.a._j6_evidence = lambda rec: {"text": self.j6, "result": self.j6}

    def dets(self):
        return [{"class_name": "defect" if q == "DEFECT" else k, "confidence": .9, "bbox_xyxy": [x, y, x + 1, y + 1], "name": n}
                for n, (k, q, x, y) in sorted(self.w.items())]

    def fresh(self, t, timeout):
        self.looks += 1
        if self.looks in self.seen:
            self.seen[self.looks](self.w)
        return {"dets": self.dets(), "jpg": b"", "img": None}

    def kind(self, img, bbox):
        k = [v[0] for v in self.w.values() if v[2:] == list(bbox[:2])][0]
        return {"ok": True, "grasp_class": k, "kind": k + "_defect"}

    def cycle(self, j, rec, cls, box):
        self.n += 1
        n = self.n
        self.before.get(n, quiet)(self.w)
        c = [d for d in self.dets() if d["class_name"] == cls]
        if not c:
            return self.gui._stop(rec, "검출", "미검출")
        d = self.a.choose_candidate(j, rec, c, None)
        if d is None:
            return
        if n not in self.fail:
            del self.w[d["name"]]
            self.placed.append((d["name"], {"blue": "왼쪽", "red": "오른쪽"}[box]))
        self.moves.get(n, quiet)(self.w)

    def run(self, text):
        self.a.t_start = AG.time.time()
        self.a.deadline = self.a.t_start + 100
        self.a.log = {"input": text, "events": []}
        self.a._handle(text, self.a.log)
        return self.placed, (self.a.result or {}).get("status")


def mv(name, x, y):
    return lambda w: w[name].__setitem__(slice(2, 4), [x, y])


def cube(x, y, q="NORMAL"):
    return ["wood_cube", q, x, y]


BALL = ["pingpong", "NORMAL", 229.0, -8.4]
T1 = "탁구공를 먼저 오른쪽으로 옮기고 나무큐브을 왼쪽으로 옮겨"
T2 = "정상 큐브 하나는 왼쪽에 넣고 나머지 큐브는 오른쪽에 넣어"
OKB = [("ball", "오른쪽"), ("c1", "왼쪽")]


def cases():
    base = lambda: {"ball": list(BALL), "c1": cube(157.0, 48.8)}    # noqa: E731
    two = lambda: {"c1": cube(160.0, 60.0), "c2": cube(220.0, -60.0)}    # noqa: E731
    yield "안 움직임", Sim(base()), T1, OKB, "완료"
    yield "14:02 실물: 탁구공 옮기는 중 큐브 이동 (132 mm)", Sim(base(), {1: mv("c1", 217.7, -68.4)}), T1, OKB, "완료"
    yield "14:04 실물: 불량 큐브 옮기는 중 정상 큐브 이동", Sim({"d1": cube(218.6, 7.5, "DEFECT"), "c1": cube(217.9, -68.4)}, {1: mv("c1", 159.0, -5.4)}), \
        "불량품 먼저 오른쪽으로 넣고 나무큐브를 왼쪽으로 넣어줘", [("d1", "오른쪽"), ("c1", "왼쪽")], "완료"
    yield "멀리 이동 (200 mm 넘음)", Sim(base(), {1: mv("c1", 250.0, -140.0)}), T1, OKB, "완료"
    yield "확인 관측 뒤, 실행 검출 직전에 멀리 이동", Sim(base(), before={2: mv("c1", 250.0, -140.0)}), T1, OKB, "완료"
    yield "확인 관측 때 손에 들려 안 보이다가 다시 놓임", Sim(base(), {1: lambda w: w.pop("c1")}, seen={4: lambda w: w.update(c1=cube(230.0, -50.0))}), T1, OKB, "완료"
    yield "큐브를 치움", Sim(base(), {1: lambda w: w.pop("c1")}), T1, OKB[:1], "일부 실패"
    yield "큐브를 치우고 새 큐브 2개 놓음 (고르지 않음)", Sim(base(), {1: lambda w: (w.pop("c1"), w.update(x=cube(220., 60.), y=cube(230., -60.)))}), T1, OKB[:1], "일부 실패"
    yield "탁구공 옛 자리에 큐브를 놓음", Sim(base(), {1: mv("c1", 229.0, -8.4)}), T1, OKB, "완료"
    want = [("c1", "왼쪽"), ("c2", "오른쪽")]
    yield "같은 종류 2개: 첫 큐브 옮기는 중 둘째 이동", Sim(two(), {1: mv("c2", 190.0, 10.0)}), T2, want, "완료"
    yield "같은 종류 2개: 둘째를 첫째의 옛 자리로", Sim(two(), {1: mv("c2", 160.0, 60.0)}), T2, want, "완료"
    yield "파지 실패로 밀린 큐브 재시도 (기존 동작)", Sim({"c1": cube(160., 60.)}, {1: mv("c1", 170.0, 60.0)}, fail=(1,), j6="empty"), "나무큐브를 왼쪽에 넣어", want[:1], "완료"
    yield "파지 실패 + 둘째 그대로 (기존 동작)", Sim(two(), {1: mv("c1", 170.0, 60.0)}, fail=(1,), j6="held"), T2, want, "완료"


def main():
    bad = 0
    for name, sim, text, want, st in cases():
        got, status = sim.run(text)
        okk = got == want and status == st
        bad += not okk
        print("{} {:<44} {} {}{}".format("OK" if okk else "XX", name, got, status, "" if okk else "  기대 {} {}".format(want, st)))
        if not okk:
            print("    ", (sim.a.result or {}).get("text"))
    # '전부' 명령: 처음에 가려져 있던 물체가 나중에 보이면 이어서 옮김
    vita = ["vita500", "NORMAL", 180.0, 40.0]
    add = lambda **o: (lambda w: w.update({k: list(v) for k, v in o.items()}))    # noqa: E731
    hid = ["pingpong", "NORMAL", 225.0, 45.0]
    bad_cube = cube(225.0, -50.0, "DEFECT")
    for name, sim, text, want in (
            ("전부: 병 뒤 탁구공", Sim({"v": vita, "b": ["battery", "NORMAL", 170.0, -50.0]}, {2: add(ball=hid)}), "전부 아무곳이나 넣어줘", [("b", "오른쪽"), ("v", "왼쪽"), ("ball", "왼쪽")]),
            ("첫 물체 뒤에 있던 것", Sim({"v": vita, "b": ["battery", "NORMAL", 170.0, -50.0]}, {1: add(ball=hid)}), "전부 오른쪽에 넣어", [("b", "오른쪽"), ("v", "오른쪽"), ("ball", "오른쪽")]),
            ("연달아 두 번 나타남", Sim({"v": vita}, {1: add(ball=hid), 2: add(c9=cube(210.0, 0.0))}), "전부 왼쪽에 넣어", [("v", "왼쪽"), ("ball", "왼쪽"), ("c9", "왼쪽")]),
            ("불량 왼쪽·나머지 오른쪽", Sim({"v": vita, "d": cube(160.0, -60.0, "DEFECT")}, {2: add(ball=hid, d2=bad_cube)}), "불량품은 왼쪽에 넣고 나머지는 오른쪽에 넣어",
             [("d", "왼쪽"), ("v", "오른쪽"), ("ball", "오른쪽"), ("d2", "왼쪽")]),
            ("제외한 것은 안 옮김", Sim({"v": vita}, {1: add(ball=hid, b=["battery", "NORMAL", 170.0, -50.0])}), "탁구공 빼고 전부 왼쪽에 넣어", [("v", "왼쪽"), ("b", "왼쪽")]),
            ("불량품만: 정상은 안 옮김", Sim({"d": cube(160.0, -60.0, "DEFECT")}, {1: add(ball=hid)}), "불량품을 왼쪽에 넣어", [("d", "왼쪽")]),
            ("이름만 말한 명령은 처음 것만", Sim({"v": vita}, {1: add(v2=["vita500", "NORMAL", 215.0, -120.0])}), "비타500을 왼쪽에 넣어", [("v", "왼쪽")]),
            ("잠깐 잡힌 검출은 무시", Sim({"v": vita}, {1: add(ball=hid)}, seen={3: lambda w: w.pop("ball")}), "전부 왼쪽에 넣어", [("v", "왼쪽")])):
        got, _st = sim.run(text)
        okk = sorted(got) == sorted(want) and got[:1] == want[:1]
        bad += not okk
        print("{} {:<18} {} | {}".format("OK" if okk else "XX", name, got, sim.a.msgs[-1]["text"]))
    # (복구) 머리말: 처음 화면과 달라진 물체를 옮겼을 때만
    base = lambda: {"ball": list(BALL), "c1": cube(157.0, 48.8)}    # noqa: E731
    for name, sim, want in (("안 움직임", Sim(base()), False), ("3 mm 흔들림", Sim(base(), {1: mv("c1", 160.0, 48.8)}), False),
                            ("20 mm 이동", Sim(base(), {1: mv("c1", 177.0, 48.8)}), True), ("132 mm 이동", Sim(base(), {1: mv("c1", 217.7, -68.4)}), True),
                            ("직전 이동", Sim(base(), before={2: mv("c1", 250.0, -140.0)}), True), ("큐브를 치움", Sim(base(), {1: lambda w: w.pop("c1")}), False)):
        sim.run(T1)
        msg = sim.a.msgs[-1]["text"]
        okk = msg.startswith("(복구) ") == want
        bad += not okk
        print("{} {:<12} {}".format("OK" if okk else "XX", name, msg))
    print("실패 {}개".format(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
