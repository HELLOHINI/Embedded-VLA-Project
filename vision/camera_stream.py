#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""USB 카메라 MJPEG 스트리밍 서버 (개발환경 발표용 하드웨어 확인).

젯슨에서 127.0.0.1:8765로만 열고, 노트북에서는 VS Code Remote-SSH 포트 포워딩으로 본다.

실행 (프로젝트 루트 기준)
  python3 vision/camera_stream.py                 # /dev/video0, 640x480, 30fps
  python3 vision/camera_stream.py --device 1      # 다른 카메라
  python3 vision/camera_stream.py --self-test     # 카메라 없이 가짜 프레임으로 서버 동작 확인
종료: Ctrl+C (카메라 해제 후 종료)

주소 (포워딩 후 노트북 브라우저)
  http://localhost:8765/             영상 페이지
  http://localhost:8765/stream.mjpg  MJPEG 스트림
  http://localhost:8765/snapshot.jpg 정지 화면 1장
  http://localhost:8765/status       상태(JSON)

카메라 설정 근거: 제조사 예제 ~/Downloads/Jetson-dofbot-Code/Arm/camera.py
  (VideoCapture(0), FOURCC MJPG, 640x480, 30fps). 밝기·대비·노출 고정값은 카메라마다 결과가 달라 쓰지 않았다.
추가 패키지 없음: OpenCV(cv2)와 Python 표준 라이브러리만 사용한다.
"""

import argparse
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_ROOT = os.path.join(HERE, "logs")
BOUNDARY = "frame"

PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>Jetson 카메라 확인</title>
<style>body{{font-family:sans-serif;background:#111;color:#eee;text-align:center}}
img{{max-width:95vw;border:1px solid #444}} small{{color:#aaa}}</style></head>
<body><h2>Jetson USB 카메라 (MJPEG)</h2>
<img src="/stream.mjpg" alt="카메라 스트림">
<p><small>장치 {device} · {width}x{height} · 실행 {run_id} · <a href="/status" style="color:#8cf">상태</a></small></p>
</body></html>"""


class CameraError(Exception):
    pass


class Camera(object):
    """카메라 1개를 백그라운드 스레드에서 읽어 최신 JPEG 1장을 보관한다."""

    def __init__(self, device, width, height, fps, quality, log, capture_factory=None, fail_limit_sec=3.0):
        self.device, self.width, self.height, self.fps, self.quality = device, width, height, fps, quality
        self.log = log
        self.capture_factory = capture_factory
        self.fail_limit_sec = fail_limit_sec
        self.cap = None
        self.cond = threading.Condition()
        self.jpeg = None
        self.seq = 0
        self.frames = 0
        self.read_failures = 0
        self.error = None
        self.running = False
        self.thread = None
        self.actual = None

    def open(self):
        import cv2
        self._cv2 = cv2
        cap = self.capture_factory(self.device) if self.capture_factory else cv2.VideoCapture(self.device)
        if not cap.isOpened():
            cap.release()
            raise CameraError("카메라 {} 열기 실패 (장치 없음, 다른 프로그램이 사용 중, 또는 권한 문제)".format(self.device))
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        ok, frame = False, None
        for _ in range(10):              # 첫 프레임 확인 (장치가 열려도 프레임이 안 오는 경우가 있음)
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.1)
        if not ok or frame is None:
            cap.release()
            raise CameraError("카메라 {}는 열렸지만 프레임을 읽지 못함".format(self.device))
        self.cap = cap
        self.actual = {"width": int(frame.shape[1]), "height": int(frame.shape[0]),
                       "fps_setting": cap.get(cv2.CAP_PROP_FPS)}
        self._store(frame)
        self.log.info("카메라 연결 성공: 장치 %s, 실제 프레임 %dx%d, FPS 설정값 %s",
                      self.device, self.actual["width"], self.actual["height"], self.actual["fps_setting"])

    def _store(self, frame):
        ok, buf = self._cv2.imencode(".jpg", frame, [int(self._cv2.IMWRITE_JPEG_QUALITY), self.quality])
        if not ok:
            return False
        with self.cond:
            self.jpeg = buf.tobytes()
            self.seq += 1
            self.frames += 1
            self.cond.notify_all()
        return True

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self.thread.start()

    def _loop(self):
        first_fail = None
        while self.running:
            ok, frame = self.cap.read()
            if ok and frame is not None and self._store(frame):
                first_fail = None
                continue
            self.read_failures += 1
            now = time.time()
            first_fail = first_fail or now
            if now - first_fail >= self.fail_limit_sec:
                self.error = "카메라 프레임 읽기가 {:.0f}초 동안 실패 (연결 끊김 가능)".format(self.fail_limit_sec)
                self.log.error(self.error)
                with self.cond:
                    self.cond.notify_all()
                self.running = False
                return
            time.sleep(0.05)

    def wait_frame(self, last_seq, timeout=2.0):
        with self.cond:
            if self.seq == last_seq and not self.error:
                self.cond.wait(timeout)
            return self.seq, self.jpeg

    def close(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            self.log.info("카메라 해제 완료 (총 %d프레임, 읽기 실패 %d회)", self.frames, self.read_failures)


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(camera, info, log):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):   # 기본 접속 로그는 줄이고 필요한 것만 남긴다
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.format(**info).encode("utf-8"))
            elif path == "/status":
                st = {"run_id": info["run_id"], "device": info["device"], "actual": camera.actual,
                      "frames": camera.frames, "read_failures": camera.read_failures, "error": camera.error}
                self._send(200, "application/json; charset=utf-8", json.dumps(st, ensure_ascii=False).encode("utf-8"))
            elif path == "/snapshot.jpg":
                _, jpg = camera.wait_frame(-1, 0)
                if camera.error or not jpg:
                    self._send(503, "text/plain; charset=utf-8", (camera.error or "프레임 없음").encode("utf-8"))
                else:
                    self._send(200, "image/jpeg", jpg)
            elif path == "/stream.mjpg":
                self._stream()
            else:
                self._send(404, "text/plain; charset=utf-8", "없는 주소".encode("utf-8"))

        def _stream(self):
            client = "{}:{}".format(*self.client_address[:2])
            log.info("스트림 연결: %s", client)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary={}".format(BOUNDARY))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq, sent = -1, 0
            try:
                while camera.running and not camera.error:
                    seq, jpg = camera.wait_frame(seq)
                    if jpg is None:
                        continue
                    self.wfile.write("--{}\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n\r\n".format(
                        BOUNDARY, len(jpg)).encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    sent += 1
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                pass
            log.info("스트림 종료: %s (%d프레임 전송)%s", client, sent, " — " + camera.error if camera.error else "")

    return Handler


def setup_logging(run_dir):
    log = logging.getLogger("camera_stream")
    log.handlers[:] = []
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    con = logging.StreamHandler(sys.stdout)
    con.setFormatter(fmt)
    log.addHandler(con)
    if run_dir:
        fh = logging.FileHandler(os.path.join(run_dir, "camera.log"), encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def make_run_dir(tag):
    base = os.path.join(LOG_ROOT, "{}_{}".format(time.strftime("%Y%m%d-%H%M%S"), tag))
    path, n = base, 1
    while os.path.exists(path):
        n += 1
        path = "{}-{}".format(base, n)
    os.makedirs(path)
    return path


def serve(args, log, run_id, capture_factory=None, ready=None, stop_event=None):
    """카메라를 열고 서버를 돌린다. 반환: 종료 코드. 어떤 경로로 끝나도 카메라를 해제한다."""
    cam = Camera(args.device, args.width, args.height, args.fps, args.quality, log, capture_factory)
    server = None
    result = {"run_id": run_id, "camera": "실패", "error": None}
    try:
        try:
            cam.open()
        except CameraError as e:
            result["error"] = str(e)
            log.error("카메라 연결 실패: %s — 서버를 열지 않습니다.", e)
            return 1, result, cam
        result["camera"] = "성공"
        result["actual"] = cam.actual
        cam.start()
        try:
            server = Server((args.host, args.port), make_handler(cam, {
                "device": args.device, "width": cam.actual["width"], "height": cam.actual["height"],
                "run_id": run_id}, log))
        except OSError as e:
            result["error"] = "서버 시작 실패 {}:{} ({})".format(args.host, args.port, e)
            log.error("%s — 포트를 다른 프로그램이 쓰는지 확인하세요.", result["error"])
            return 1, result, cam
        result["url"] = "http://{}:{}/".format(args.host, server.server_address[1])
        log.info("서버 시작: %s (젯슨 안에서만 열림. 노트북은 VS Code 포트 포워딩으로 접속)", result["url"])
        log.info("종료: Ctrl+C")
        t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        t.start()
        if ready:
            ready(server)
        while t.is_alive():
            if cam.error:
                result["error"] = cam.error
                log.error("카메라 오류로 서버를 종료합니다: %s", cam.error)
                break
            if stop_event is not None and stop_event.is_set():
                break
            time.sleep(0.2)
        return (1 if cam.error else 0), result, cam
    except KeyboardInterrupt:
        log.info("Ctrl+C: 서버와 카메라를 정리합니다.")
        return 0, result, cam
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
            log.info("서버 종료")
        cam.close()
        result["frames"] = cam.frames
        result["read_failures"] = cam.read_failures


def _sigterm(signum, frame):
    raise KeyboardInterrupt()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="USB 카메라 MJPEG 서버 (젯슨 127.0.0.1:8765)")
    p.add_argument("--device", type=int, default=0, help="카메라 번호 (/dev/videoN, 기본 0)")
    p.add_argument("--host", default="127.0.0.1", help="바인드 주소 (기본 127.0.0.1: 외부에 직접 열지 않음)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--quality", type=int, default=80, help="JPEG 품질 1~100")
    p.add_argument("--self-test", action="store_true", help="카메라 없이 가짜 프레임으로 서버 동작 확인")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        import camera_stream_tests
        return camera_stream_tests.main()
    signal.signal(signal.SIGTERM, _sigterm)
    run_dir = make_run_dir("camera")
    run_id = os.path.basename(run_dir)
    log = setup_logging(run_dir)
    log.info("실행 %s: 카메라 %s, %dx%d@%d, %s:%d", run_id, args.device, args.width, args.height, args.fps,
             args.host, args.port)
    rc, result, _ = serve(args, log, run_id)
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log.info("결과: 카메라 연결 %s%s / 로그 %s", result["camera"],
             ", 오류: " + result["error"] if result.get("error") else "", run_dir)
    return rc


if __name__ == "__main__":
    sys.exit(main())
