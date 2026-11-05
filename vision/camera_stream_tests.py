#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""camera_stream.py 하드웨어 없는 검사 (python3 vision/camera_stream.py --self-test).

실제 카메라를 열지 않는다. 가짜 캡처 객체로 열기 실패, 프레임 없음, 정상 스트리밍,
읽기 실패 시 종료, 포트 충돌, 종료 시 자원 해제를 확인한다. 실제 카메라 결과가 아니다.
"""

import argparse
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np

import camera_stream as cs


class FakeCapture(object):
    def __init__(self, opened=True, frames=None, fail_after=None):
        self.opened = opened
        self.frames = frames          # None이면 무한, 0이면 처음부터 실패
        self.fail_after = fail_after
        self.n = 0
        self.released = 0
        self.props = {}

    def isOpened(self):
        return self.opened

    def set(self, k, v):
        self.props[k] = v
        return True

    def get(self, k):
        return self.props.get(k, 0)

    def read(self):
        if self.frames == 0 or (self.fail_after is not None and self.n >= self.fail_after):
            time.sleep(0.01)
            return False, None
        self.n += 1
        img = np.zeros((480, 640, 3), np.uint8)
        img[:, :, 1] = self.n % 255
        time.sleep(0.01)
        return True, img

    def release(self):
        self.released += 1


def args_for(port=0):
    return argparse.Namespace(device=0, host="127.0.0.1", port=port, width=640, height=480, fps=30, quality=80)


def run_server(fake, port=0, actions=None):
    """서버를 스레드로 띄우고 actions(base_url)를 실행한 뒤 멈춘다."""
    log = cs.setup_logging(None)
    stop = threading.Event()
    box = {}

    def ready(server):
        box["url"] = "http://127.0.0.1:{}".format(server.server_address[1])

    def target():
        box["ret"] = cs.serve(args_for(port), log, "selftest", capture_factory=lambda d: fake, ready=ready,
                              stop_event=stop)
    th = threading.Thread(target=target, daemon=True)
    th.start()
    t0 = time.time()
    while "url" not in box and th.is_alive() and time.time() - t0 < 5:
        time.sleep(0.05)
    out = None
    if "url" in box and actions:
        out = actions(box["url"])
    stop.set()
    th.join(timeout=10)
    return box.get("ret"), out, th.is_alive()


def main():
    run_dir = cs.make_run_dir("camera_selftest")
    log = cs.setup_logging(run_dir)
    log.info("=== 카메라 서버 가짜 캡처 검사 (실제 카메라 미사용) ===")
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond)))
        log.info("[%s] %s — %s", "OK" if cond else "FAIL", name, detail)

    # 1. 열기 실패
    fake = FakeCapture(opened=False)
    (rc, res, cam), _, alive = run_server(fake)
    check("열기 실패 -> 종료 코드 1, 서버 안 엶, 자원 해제", rc == 1 and res["camera"] == "실패" and fake.released >= 1
          and not alive, res["error"])

    # 2. 열렸지만 프레임 없음
    fake = FakeCapture(frames=0)
    (rc, res, cam), _, _ = run_server(fake)
    check("프레임 없음 -> 종료 코드 1, 자원 해제", rc == 1 and fake.released >= 1 and "프레임" in res["error"], res["error"])

    # 3. 정상 스트리밍
    import cv2
    fake = FakeCapture()

    def actions(base):
        o = {}
        o["page"] = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
        o["status"] = json.loads(urllib.request.urlopen(base + "/status", timeout=5).read().decode("utf-8"))
        snap = urllib.request.urlopen(base + "/snapshot.jpg", timeout=5).read()
        o["snap"] = cv2.imdecode(np.frombuffer(snap, np.uint8), cv2.IMREAD_COLOR)
        r = urllib.request.urlopen(base + "/stream.mjpg", timeout=5)
        o["ctype"] = r.headers.get("Content-Type")
        data = b""
        while data.count(b"--frame") < 3 and len(data) < 2000000:
            data += r.read(4096)
        r.close()
        o["parts"] = data.count(b"--frame")
        first = data.split(b"\r\n\r\n", 1)[1]
        o["frame_jpeg"] = first[:2] == b"\xff\xd8"
        try:
            urllib.request.urlopen(base + "/nope", timeout=5)
            o["404"] = False
        except urllib.error.HTTPError as e:
            o["404"] = e.code == 404
        return o
    (rc, res, cam), o, alive = run_server(fake, actions=actions)
    check("페이지(/)에 스트림 이미지 포함", o and '<img src="/stream.mjpg"' in o["page"])
    check("상태(/status): 실제 해상도 640x480, 오류 없음", o and o["status"]["actual"]["width"] == 640
          and o["status"]["actual"]["height"] == 480 and o["status"]["error"] is None, "{}".format(o and o["status"]))
    check("정지 화면(/snapshot.jpg) JPEG 디코딩 640x480", o and o["snap"] is not None and o["snap"].shape[:2] == (480, 640))
    check("스트림(/stream.mjpg) multipart MJPEG, 여러 프레임 수신", o and "multipart/x-mixed-replace" in o["ctype"]
          and o["parts"] >= 3 and o["frame_jpeg"], "{}".format(o and o["parts"]))
    check("없는 주소 404", o and o["404"])
    check("정상 종료: 코드 0, 서버 스레드 종료, 카메라 해제 1회", rc == 0 and not alive and fake.released == 1,
          "해제 {}회, 프레임 {}".format(fake.released, res.get("frames")))

    # 4. 읽기가 계속 실패 -> 오류 표시 후 종료, 해제
    fake = FakeCapture(fail_after=5)

    def wait_err(base):
        """카메라 오류가 나면 서버가 스스로 닫힌다. 닫힐 때까지 기다린다."""
        t0 = time.time()
        while time.time() - t0 < 8:
            try:
                urllib.request.urlopen(base + "/status", timeout=2).read()
            except (urllib.error.URLError, ConnectionError):
                return "서버 닫힘"
            time.sleep(0.2)
        return "서버 계속 열림"
    (rc, res, cam), st, alive = run_server(fake, actions=wait_err)
    check("프레임 읽기 연속 실패 -> 오류 기록, 서버 스스로 종료, 코드 1, 자원 해제", rc == 1 and res["error"]
          and st == "서버 닫힘" and fake.released == 1 and not alive, "{} / {}".format(res.get("error"), st))

    # 5. 포트 충돌
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    busy = s.getsockname()[1]
    fake = FakeCapture()
    (rc, res, cam), _, _ = run_server(fake, port=busy)
    s.close()
    check("포트 사용 중 -> 종료 코드 1, 카메라 해제", rc == 1 and "서버 시작 실패" in res["error"] and fake.released == 1,
          res["error"])

    # 6. 기본값: 127.0.0.1:8765
    a = cs.parse_args([])
    check("기본 바인드 127.0.0.1:8765, 장치 0, 640x480@30", (a.host, a.port, a.device, a.width, a.height, a.fps)
          == ("127.0.0.1", 8765, 0, 640, 480, 30))

    n_ok = sum(1 for _, ok in results if ok)
    with open(os.path.join(run_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# 카메라 서버 가짜 캡처 검사 (실제 카메라 결과 아님)\n\n- {}/{} OK\n\n".format(n_ok, len(results)))
        for name, ok in results:
            f.write("- [{}] {}\n".format("OK" if ok else "FAIL", name))
    log.info("=== %d/%d OK ===", n_ok, len(results))
    log.info("로그 폴더: %s", run_dir)
    return 0 if n_ok == len(results) else 1
