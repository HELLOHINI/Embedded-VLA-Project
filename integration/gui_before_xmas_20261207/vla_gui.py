# -*- coding: utf-8 -*-
"""VLA Pick & Place 웹 GUI (새 L2, 2026-11-24). 프로그램 하나로 카메라 · L1 검출 · 로봇 제어를 준비한다.

  python3 integration/vla_gui.py                 실제 로봇 (버튼을 눌러야 움직임)
  python3 integration/vla_gui.py --mock-arm      가짜 팔 (I2C·모터 사용 안 함) — 화면·중복 실행 방지·오류 처리 확인용
      --fake-detect   (가짜 팔과 함께) 화면 검출 대신 클래스별 고정 가짜 위치로 흐름 확인
  접속: 노트북에서 포트 8770 포워딩 후 http://localhost:8770

구성 (한 프로세스):
  - 카메라 스레드: vision/camera_stream.Camera (기존 코드) — camera_stream.py 를 따로 띄우지 않는다.
    시작할 때 이 프로젝트의 카메라 서버(camera_stream.py·l1_detect_stream.py·cube_target.py·이전 vla_gui.py)가
    카메라를 쥐고 있으면 SIGINT 로 정리한다 (그 밖의 프로그램은 건드리지 않고 오류 표시).
  - 검출 스레드: TensorRT 엔진을 시작 때 한 번 로드 (cube_target.Det, L1 코드) 하고 계속 재사용. 엔진은 이 스레드에서만 실행.
    평소에는 화면 표시용으로 주기 검출, 로봇 실행 중에는 표시용 검출을 멈추고 실행 요청만 처리.
  - 로봇 실행 스레드: 버튼마다 하나. 동시에 하나만 (대기열 없음, 실행 중 클릭은 거부·로그).
    모든 I2C 읽기·쓰기는 한 잠금으로 직렬화. 토크 해제는 실행 중에도 즉시 처리하고, 진행 작업은 다음 명령 전에 멈춘다.
  - 웹 서버: 영상(MJPEG) · 상태 · 로그 · 버튼 API.
클래스 실행 = 기존 검증 함수 재사용 (pick_place.position_from_detection / pick_cube.build / pick_cup.build /
  place_box.build / pick_place.run_stages / smooth_move.stream). 버튼 클릭이 실행 승인 (확인 입력 없음).
  LOOK 확인 -> 최신 화면 검출 -> 위치 -> 집기 계획 + 놓기 미리 계획 -> 집기 실행 -> 실제 읽기로 놓기 재계획 -> 놓기 -> LOOK.
  실패하면 그 단계에서 멈춤 (자동 재시도·자동 복귀 없음). 기록: robot/pick_logs/gui_<시각>.json
"""
import argparse
import contextlib
import glob
import io
import json
import os
import signal
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(PROJECT, "robot"), os.path.join(PROJECT, "vision")]

import numpy as np            # noqa: E402
import dofbot_kin as K        # noqa: E402
import move_xyz as M          # noqa: E402
import pick_cube as PC        # noqa: E402
import pick_cup as PCU        # noqa: E402
import pick_place as PP       # noqa: E402
import place_box as PB        # noqa: E402
import servo_read as SR       # noqa: E402
import zone_cal as ZC         # noqa: E402
import smooth_move as SM      # noqa: E402
import speed_profile as SP    # noqa: E402
import camera_controls as CC  # noqa: E402

PORT = 8770
CLASSES = [("wood_cube", "나무큐브"), ("pingpong", "탁구공"), ("eraser", "지우개"),
           ("battery", "건전지"), ("paper_cup", "종이컵"), ("vita500", "비타500")]
CLASS_KO = dict(CLASSES)
CLASS_KO["defect"] = "불량품"                  # 불량품 실행: defect 검출 -> 사진 특징으로 종류 판별 (integration/defect_kind.py) -> 그 정상 클래스 파지법
DEFECT_OVERLAY_S = 4.0
BOX_KO = {"blue": "왼쪽 박스", "red": "오른쪽 박스"}     # 2026-12-03 시험 기준 명칭 (내부 이름 blue = 왼쪽, red = 오른쪽 그대로)
LOOK_TOL_DEG = 1.5
OVERLAY_HZ = 5.0
SELECT_TIMEOUT_S = 60.0
MOCK_TIME_SCALE = 0.3          # 가짜 팔: 단계 대기 시간을 줄여서 흉내
MOTION_DEG = 0.5               # 실제 움직임 시작 판정 (첫 명령 뒤 관절 읽기 변화)
FAKE_XY = {"wood_cube": (200.0, -20.0), "pingpong": (200.0, 0.0), "eraser": (163.3, -3.5), "battery": (200.0, 0.0),
           "vita500": (172.2, -15.9), "paper_cup": (196.3, 56.4), "defect": (200.0, -20.0)}
LOG_DIR = PC.LOG_DIR
VITA_FAR_X_MM = 5.0             # 2026-12-03 사용자 지시: 비타500 먼 쪽 추가 x 보정 (mm)
VITA_FAR_BOTTOM_FRAC = 0.7      # 검출 박스 아랫변이 화면 위쪽 이 비율 안 (v <= 0.7 x 480 = 336 px) 이면 '먼 쪽'
DEFECT_ZONE_CLASSES = ("wood_cube", "pingpong")   # 불량품 실행 중 구역 보정을 쓰는 파지법 (2026-12-03 사용자 지시)
ZONE_EXCLUDED = ("paper_cup", "vita500")     # 구역 추가 보정 제외 클래스 (2026-12-01 사용자 지시: 종이컵, 이어서 비타500. 값은 zone_cal.json 에 그대로 보존)


# ------------------------------------------------------------------ 로그·상태
class LogBus(object):
    def __init__(self, keep=3000):
        self.lock = threading.Lock()
        self.items = []
        self.next_id = 1
        self.keep = keep

    def add(self, level, msg):
        t = time.time()
        with self.lock:
            it = {"id": self.next_id, "t": time.strftime("%H:%M:%S", time.localtime(t)) + ".{:03d}".format(int(t * 1000) % 1000),
                  "level": level, "msg": msg}
            self.next_id += 1
            self.items.append(it)
            if len(self.items) > self.keep:
                del self.items[:len(self.items) - self.keep]
        print("[{}] {} {}".format(it["t"], level, msg), flush=True)

    def since(self, after):
        with self.lock:
            return [i for i in self.items if i["id"] > after]


LOG = LogBus()


def info(msg):
    LOG.add("정보", msg)


def ok(msg):
    LOG.add("성공", msg)


def warn(msg):
    LOG.add("주의", msg)


def err(msg):
    LOG.add("오류", msg)


# ------------------------------------------------------------------ 카메라 점유·포트 정리
OUR_SERVERS = ("vision/camera_stream.py", "vision/l1_detect_stream.py", "vision/cube_target.py", "integration/vla_gui.py")


def _cmdline(pid):
    try:
        with open("/proc/{}/cmdline".format(pid), "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()
    except (OSError, IOError):
        return ""


def users_of(dev_prefix):
    me = os.getpid()
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            for fd in os.listdir("/proc/{}/fd".format(pid)):
                if os.readlink("/proc/{}/fd/{}".format(pid, fd)).startswith(dev_prefix):
                    out.append((int(pid), _cmdline(pid)))
                    break
        except (OSError, IOError):
            continue
    return out


def stop_our_servers():
    """이 프로젝트의 카메라 서버·이전 GUI 가 떠 있으면 SIGINT (Ctrl+C 와 같음) 로 정리. 그 밖의 프로세스는 건드리지 않음."""
    me = os.getpid()
    targets = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        cl = _cmdline(pid)
        if cl.startswith("python3") and any(s in cl for s in OUR_SERVERS):
            targets.append((int(pid), cl))
    for pid, cl in targets:
        warn("기존 서버 정리 (카메라·포트 충돌 방지): pid {} '{}' 에 Ctrl+C 신호".format(pid, cl))
        try:
            os.kill(pid, signal.SIGINT)
        except OSError:
            pass
    end = time.time() + 6.0
    while targets and time.time() < end:
        targets = [(p, c) for p, c in targets if os.path.exists("/proc/{}".format(p))]
        time.sleep(0.2)
    for pid, cl in targets:
        err("pid {} 가 아직 종료되지 않음: {}".format(pid, cl))


# ------------------------------------------------------------------ 클래스 간 중복 제거 (2026-12-03 사용자 지시)
CROSS_CLASS_IOU = 0.6     # 서로 다른 클래스 박스가 이만큼 겹치면 (IoU) 같은 물체로 보고 신뢰도 높은 것만 남김. 0 = 끔
# 기록 520건 확인: 같은 물체 중복 (건전지 0.78 / 비타500 0.59) IoU 0.97. 화면 대부분을 덮는 가짜 박스가 작은 물체를 품는 경우는
# IoU 0.06~0.09 라 해당 안 됨 (작은 실제 물체가 큰 가짜 박스 때문에 지워지지 않도록 '포함 비율' 이 아닌 IoU 사용)


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def cross_class_suppress(dets, iou_thr=CROSS_CLASS_IOU):
    """한 물체에 여러 클래스가 겹쳐 검출되면 신뢰도 가장 높은 것만 남김. 같은 클래스끼리는 기존 NMS 그대로.
    반환 (남긴 목록 (신뢰도 순), 지운 목록 [{..., suppressed_by: 클래스, iou}])."""
    if not iou_thr or len(dets) < 2:
        return list(dets), []
    keep, drop = [], []
    for d in sorted(dets, key=lambda t: -float(t["confidence"])):
        hit = next((k for k in keep if k["class_name"] != d["class_name"] and _iou(k["bbox_xyxy"], d["bbox_xyxy"]) >= iou_thr), None)
        if hit is None:
            keep.append(d)
        else:
            drop.append(dict(d, suppressed_by=hit["class_name"], suppressed_by_conf=hit["confidence"],
                             iou=round(_iou(hit["bbox_xyxy"], d["bbox_xyxy"]), 3)))
    return keep, drop


# ------------------------------------------------------------------ 검출 스레드 (엔진 한 번 로드)
class DetWorker(threading.Thread):
    def __init__(self, cam, gui):
        threading.Thread.__init__(self, name="detect", daemon=True)
        self.cam, self.gui = cam, gui
        self.cond = threading.Condition()
        self.req = None
        self.overlay = None           # (seq, jpeg, dets)
        self.paused = False
        self.ready = False
        self.error = None
        self.fk = None
        self.fk_error = None

    def run(self):
        import cv2
        import cube_target as CT
        self.cv2 = cv2
        try:
            t0 = time.time()
            self.det = CT.Det(120.0)
            first = self._frame(-1, 5.0)
            if first is not None:
                self.det.d.detect_once(first[1])         # 첫 실행 준비 (한 번만)
            self.ready = True
            ok("검출 모델 준비 완료 (엔진 로드 {:.1f} s, 이후 계속 재사용)".format(time.time() - t0))
            try:                                          # 불량품 종류 판별용 특징 엔진·참고 특징 (이 스레드에서 한 번 로드)
                import defect_kind as DK
                t1 = time.time()
                self.fk = (DK.FeatureNet(), DK.Refs())
                ok("불량품 판별 준비 완료 (특징 엔진·참고 {}장, {:.1f} s)".format(len(self.fk[1].kinds), time.time() - t1))
            except Exception as e2:   # noqa: BLE001
                self.fk = None
                self.fk_error = "불량품 판별 준비 실패: {}".format(e2)
                warn(self.fk_error + " — 정상 6클래스는 그대로 사용 가능")
            self.gui.update_phase()
        except Exception as e:   # noqa: BLE001
            self.error = "검출 모델 로드 실패: {}".format(e)
            err(self.error)
            self.gui.update_phase()
            return
        last_seq, last_t = -1, 0.0
        while not self.gui.stopping.is_set():
            with self.cond:
                req = self.req
            if req is not None:
                self._serve(req)
                continue
            if self.paused or time.time() - last_t < 1.0 / OVERLAY_HZ:
                with self.cond:
                    self.cond.wait(0.05)
                continue
            fr = self._frame(last_seq, 0.5)
            if fr is None:
                continue
            seq, img, jpg, cm = fr
            dets, _ = self.det.d.detect_once(img)
            dets, _drop = cross_class_suppress(dets, self.gui.cross_iou)
            ann = self.gui.zone_annotate(self.det.draw(img, dets), dets)
            okk, buf = cv2.imencode(".jpg", ann, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if okk:
                with self.cond:
                    self.overlay = (seq, buf.tobytes(), dets)
                    self.cond.notify_all()
            last_seq, last_t = seq, time.time()

    def _frame(self, last_seq, timeout):
        seq, jpg, cm, cw = self.cam.wait_new(last_seq, timeout)
        if jpg is None or seq == last_seq:
            return None
        img = self.cv2.imdecode(np.frombuffer(jpg, np.uint8), self.cv2.IMREAD_COLOR)
        return seq, img, jpg, cm

    def _serve(self, req):
        out = {"error": None}
        if req.get("kind") == "defect_kind":       # 불량품 종류 판별 (특징 엔진 상주, 이 스레드에서만 실행)
            try:
                import defect_kind as DK
                if self.fk is None:
                    out = {"ok": False, "why": self.fk_error or "불량품 판별 준비 안 됨"}
                else:
                    out = DK.classify(self.fk[0], self.fk[1], req["img"], req["bbox"])
            except Exception as e:   # noqa: BLE001
                out = {"ok": False, "why": "판별 실패: {}".format(e)}
            with self.cond:
                self.req = None
                req["result"] = out
                req["event"].set()
                self.cond.notify_all()
            return
        try:
            end = time.monotonic() + req["timeout"]
            fr = None
            seq = -1
            while time.monotonic() < end:
                fr = self._frame(seq, 0.5)
                if fr is not None and fr[3] is not None and fr[3] >= req["min_mono"]:
                    break
                if fr is not None:
                    seq = fr[0]
                fr = None
            if fr is None:
                out["error"] = "요청 이후 새 카메라 화면을 받지 못함"
            else:
                seq, img, jpg, cm = fr
                t0 = time.monotonic()
                dets, tt = self.det.d.detect_once(img)
                dets, drop = cross_class_suppress(dets, self.gui.cross_iou)
                out["suppressed"] = drop
                ann = self.gui.zone_annotate(self.det.draw(img, dets), dets)
                okk, buf = self.cv2.imencode(".jpg", ann, [int(self.cv2.IMWRITE_JPEG_QUALITY), 85])
                out.update(seq=seq, img=img, jpg=jpg, ann=buf.tobytes() if okk else None, dets=dets, cap_mono=cm,
                           detect_ms=round((time.monotonic() - t0) * 1000, 1))
                with self.cond:
                    self.overlay = (seq, out["ann"], dets)
        except Exception as e:   # noqa: BLE001
            out["error"] = "검출 실패: {}".format(e)
        with self.cond:
            self.req = None
            req["result"] = out
            req["event"].set()
            self.cond.notify_all()

    def defect_kind(self, img, bbox, timeout=5.0):
        if not self.ready:
            return {"ok": False, "why": "검출 모델 준비 전"}
        req = {"kind": "defect_kind", "img": img, "bbox": bbox, "event": threading.Event(), "result": None}
        with self.cond:
            self.req = req
            self.cond.notify_all()
        req["event"].wait(timeout)
        return req["result"] or {"ok": False, "why": "판별 응답 없음"}

    def fresh(self, min_mono, timeout=3.0):
        """min_mono 이후에 찍힌 화면으로 검출 (실행용). 반환 dict."""
        if not self.ready:
            return {"error": "검출 모델 준비 전"}
        req = {"min_mono": min_mono, "timeout": timeout, "event": threading.Event(), "result": None}
        with self.cond:
            self.req = req
            self.cond.notify_all()
        req["event"].wait(timeout + 2.0)
        return req["result"] or {"error": "검출 응답 없음"}


# ------------------------------------------------------------------ 로봇 (I2C 한 잠금)
class Robot(object):
    def __init__(self, mock, look_ref):
        self.mock = mock
        self.lock = threading.RLock()
        self.abort = threading.Event()
        self.abort_reason = ""
        self.torque = "알 수 없음"
        self.error = None
        self.dev = None
        try:
            if mock:
                self.dev = PC.MockArm(look_ref)
                self.torque = "켜짐 (가짜 팔)"
            else:
                users = SR.other_i2c_users()
                if users:
                    raise RuntimeError("다른 프로세스가 I2C 사용 중: {}".format(users))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    from Arm_Lib import Arm_Device
                    self.dev = Arm_Device()
        except Exception as e:   # noqa: BLE001
            self.error = "로봇 연결 실패: {}".format(e)

    def read(self, phase="before"):
        with self.lock:
            if self.mock:
                return list(self.dev.read())
            return M.read_now(phase=phase)

    def write6(self, *a):
        with self.lock:
            self.dev.Arm_serial_servo_write6(*a)

    def set_torque(self, on):
        with self.lock:
            if self.mock:
                out = ""
            else:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.dev.Arm_serial_set_torque(1 if on else 0)
                out = buf.getvalue().strip()
        self.torque = ("켜짐" if on else "해제") + (" (가짜 팔)" if self.mock else "")
        return out


class LockedDev(object):
    """run_stages·stream 이 쓰는 장치 대리자 (쓰기마다 I2C 잠금)."""

    def __init__(self, robot):
        self.robot = robot

    def Arm_serial_servo_write6(self, *a):
        self.robot.write6(*a)


class Hooks(object):
    """run_stages / smooth_move.stream 연결: 토크 해제 중단, 전송 시각, 대기 (첫 명령 뒤 실제 움직임 시작 감지)."""

    def __init__(self, gui, job):
        self.gui, self.job = gui, job

    def check(self):
        if self.gui.robot.abort.is_set():
            return self.gui.robot.abort_reason or "중단 — 이후 명령 보내지 않음"
        return None

    def stage(self, name):
        self.gui.set_stage(name)
        info("단계 시작: {}".format(name))

    def sent(self, name):
        j = self.job
        if j["t"].get("first_cmd_sent") is None:
            now = time.time()
            j["t"]["first_cmd_sent"] = round(now - j["t0"], 3)
            info("첫 명령 전송 ({}) — 버튼 후 {:.2f} s".format(name, now - j["t0"]))

    def wait(self, secs, mock):
        robot = self.gui.robot
        j = self.job
        if mock:
            if j["t"].get("motion_start") is None and j["t"].get("first_cmd_sent") is not None:
                j["t"]["motion_start"] = j["t"]["first_cmd_sent"]
                j["t"]["motion_note"] = "가짜 팔: 전송 시각과 같게 기록"
            robot.abort.wait(secs * MOCK_TIME_SCALE)
            return
        end = time.time() + secs
        if j["t"].get("motion_start") is None and j.get("ref_read"):
            ref = j["ref_read"]
            while time.time() < end and not robot.abort.is_set():
                try:
                    r = robot.read("after")
                except SystemExit as e:
                    warn("움직임 시작 확인 읽기 실패 (실행은 계속): {}".format(e))
                    break
                if max(abs(r[i] - ref[i]) for i in range(5)) > MOTION_DEG:
                    j["t"]["motion_start"] = round(time.time() - j["t0"], 3)
                    info("실제 움직임 시작 감지 — 버튼 후 {:.2f} s (관절 변화 > {} 도)".format(time.time() - j["t0"], MOTION_DEG))
                    break
                robot.abort.wait(0.05)
        left = end - time.time()
        if left > 0:
            robot.abort.wait(left)


# ------------------------------------------------------------------ GUI 본체
class Gui(object):
    def __init__(self, args):
        self.args = args
        self.cross_iou = 0.0 if args.no_cross_class_nms else CROSS_CLASS_IOU     # 클래스 간 중복 제거 IoU (0 = 끔)
        self.stopping = threading.Event()
        self.job_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.phase = "준비 중"
        self.job = None
        self.last_timing = None
        self.selection = None
        self.sel_jpg = None
        self.defect_label = None
        self.job_overlay = None                    # (번호, jpeg, 표시 끝 시각) — 불량품 판별 결과 화면
        self.look = json.load(open(os.path.join(PROJECT, "robot", "look_l2.json"), encoding="utf-8"))
        self.look_cmd = list(self.look["command"])
        self.look_ref = [s["mean"] for s in self.look["read_now_10"]["stats"]]
        self.C = self.look["camera_center_mm"]["value"]
        hf = sorted(glob.glob(os.path.join(PROJECT, "vision", "calib_l2", "H_*.json")))[-1]
        self.h_file = os.path.relpath(hf, PROJECT)
        self.H = np.array(json.load(open(hf, encoding="utf-8"))["H_pixel_to_world_mm"], float)
        self.grip = PC.load_grip()
        self.boxes = {n: PB.load_box(n)[1] for n in ("blue", "red")}
        self.place_cache = {}
        # 구역 추가 보정 (robot/zone_cal.py): 보정 모드 선택 상태 (모터와 무관), 마지막 시험 표시
        self.speed_mode = SP.load_mode()
        self.cam_ctrl = None                       # 카메라 밝기 (vision/camera_controls.py) 현재 값
        self._bright = (0.0, None)                 # (측정 시각, 화면 밝기 중앙값)          # 속도 모드 (robot/speed_profile.py): 기존 / 빠름
        self.zcal = ZC.load()
        self.zlock = threading.Lock()
        self.cal = {"on": False, "cls": ZC.CLASSES[0], "zone": ZC.ZONES[0], "box": "blue"}
        self.cal_last = None
        self._zone_frame = (None, None)
        self.cam = None
        self.det = None
        self.cam_error = None
        self.robot = None
        # 2026-12-05 채팅 명령 (L3~L5, integration/agent_l345.py): 기존 작업 함수를 감싸는 실행부. 실패해도 기존 GUI 는 그대로 동작
        self.agent, self.agent_error = None, None
        try:
            import agent_l345 as AG
            self.agent = AG.Agent(self, sys.modules[__name__])
        except Exception as e:   # noqa: BLE001
            self.agent_error = "채팅 명령 준비 실패: {}".format(e)

    # ---- 준비
    def start(self):
        info("준비 시작 (H {}, 카메라 중심 {}, LOOK {})".format(self.h_file, self.C, self.look_cmd))
        if self.args.fake_detect and not self.args.mock_arm:
            raise SystemExit("--fake-detect 는 --mock-arm 과 같이만 쓸 수 있음")
        stop_our_servers()
        self.robot = Robot(self.args.mock_arm, self.look_ref)
        if self.robot.error:
            err(self.robot.error)
        else:
            ok("로봇 연결 {} (명령은 버튼을 눌러야 보냄)".format("— 가짜 팔 (I2C·모터 사용 안 함)" if self.args.mock_arm else "완료 (I2C)"))
        threading.Thread(target=self._start_camera, name="cam-start", daemon=True).start()
        threading.Thread(target=self._warm_place_cache, name="place-cache", daemon=True).start()

    def _start_camera(self):
        import logging
        import camera_stream as CS
        lg = logging.getLogger("vla_gui.camera")
        users = users_of("/dev/video")
        if users:
            self.cam_error = "다른 프로그램이 카메라 사용 중: {}".format(users)
            err(self.cam_error)
            self.update_phase()
            return
        try:
            cam = CS.Camera(self.args.device, 640, 480, 30, 80, lg)
            cam.open()
            cam.start()
            self.cam = cam
            ok("카메라 준비 완료 (장치 {}, {})".format(self.args.device, cam.actual))
            self._apply_saved_camera()
        except Exception as e:   # noqa: BLE001
            self.cam_error = "카메라 열기 실패: {}".format(e)
            err(self.cam_error)
            self.update_phase()
            return
        self.det = DetWorker(cam, self)
        self.det.start()
        self.update_phase()

    def _apply_saved_camera(self):
        """저장된 카메라 밝기 설정이 있으면 적용 (없으면 카메라 값 그대로, 현재 값만 기록)."""
        try:
            saved = CC.load()
            if saved:
                okk, msg, now = CC.write(saved, self.args.device)
                (ok if okk else warn)("카메라 밝기 설정 (vision/camera_controls.json): " + msg)
            else:
                now = CC.read(self.args.device)
                info("카메라 밝기 설정 파일 없음 — 카메라 값 그대로 {}".format(now))
            self.cam_ctrl = now
        except Exception as e:   # noqa: BLE001  밝기 설정 실패는 영상·검출을 막지 않음
            warn("카메라 밝기 읽기·적용 실패: {}".format(e))

    def screen_brightness(self):
        """최근 카메라 화면의 밝기 중앙값 (2 초마다 한 번 계산)."""
        t, v = self._bright
        if self.cam and time.time() - t > 2.0:
            try:
                import cv2
                _seq, jpg, _a, _b = self.cam.latest()
                if jpg is not None:
                    im = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[:, :, 2]
                    v = {"median": int(np.median(hsv)), "saturated_pct": round(float((hsv >= 250).mean() * 100), 1)}
            except Exception:   # noqa: BLE001
                pass
            self._bright = (time.time(), v)
        return v

    def set_camera(self, body):
        if not self.cam:
            return False, "카메라 준비 전"
        if self.job is not None:
            return False, "실행 중에는 바꾸지 않음 (검출 화면이 바뀌므로)"
        vals = CC.defaults() if body.get("reset") else {k: body[k] for k in CC.CONTROLS if k in body}
        try:
            okk, msg, now = CC.write(vals, self.args.device)
        except Exception as e:   # noqa: BLE001
            return False, "카메라 값 쓰기 실패: {}".format(e)
        if now:
            self.cam_ctrl = now
        if okk:
            CC.save(now)
            self._bright = (0.0, None)
        (ok if okk else warn)("카메라 밝기: {} (저장, 재시작해도 유지)".format(msg) if okk else "카메라 밝기: " + msg)
        return okk, msg

    def _warm_place_cache(self):
        """박스 놓기 지점 후보를 클래스·박스별로 미리 찾아 둔다 (고정 계산). 실행 때는 최신 관절로 다시 검사."""
        t0 = time.time()
        n = 0
        for cls, _ in CLASSES:
            if cls == "paper_cup":                 # 종이컵: 컵 기울기 반영 놓기 후보 (robot/cup_place_cache.json, 처음 한 번만 오래 걸림)
                for b in ("blue", "red"):
                    try:
                        body = PCU.CupBody(None, PCU.PLACE_PROFILE["center_offset_mm"], PCU.NOMINAL_BODY["pg"], PCU.NOMINAL_BODY["below"])
                        c, best = PCU.release_candidates(body, b, self.boxes[b], float(PCU.J5_ROT))
                        if c:
                            self.place_cache[(cls, b)] = "cup"
                            n += 1
                    except Exception as e:   # noqa: BLE001
                        warn("종이컵 놓기 후보 미리 계산 오류 ({}): {}".format(b, e))
                continue
            try:
                pf, objp = self.profile(cls)
                xy = FAKE_XY[cls]
                st, e = self._plan_pick(cls, pf, xy, self.look_ref)[:2]
                if e or not st:
                    continue
                hold = list(st[-1]["expected_servo"]) + [float(self.grip[pf["j6_close_key"]])]
                for b in ("blue", "red"):
                    s2, e2, tried = PB.build(hold, self.boxes[b], self.grip, self.look_cmd, objp)
                    good = [t["release_xy"] for t in tried if t["result"] == "OK"]
                    if good:
                        self.place_cache[(cls, b)] = tuple(good[0])
                        n += 1
            except Exception as e:   # noqa: BLE001
                warn("놓기 후보 미리 계산 중 오류 ({}): {}".format(cls, e))
        miss = [CLASS_KO[c] + "·" + BOX_KO[b] for c, _ in CLASSES for b in ("blue", "red") if (c, b) not in self.place_cache]
        info("놓기 지점 미리 계산 {}개 ({:.1f} s){}".format(n, time.time() - t0, ", 후보 없음: {}".format(miss) if miss else ""))

    def update_phase(self):
        with self.state_lock:
            if self.cam_error or (self.det and self.det.error) or (self.robot and self.robot.error):
                self.phase = "오류"
            elif self.job is not None:
                self.phase = "실행 중"
            elif self.cam and self.det and self.det.ready and self.robot and not self.robot.error:
                if self.phase != "준비 완료":
                    ok("준비 완료 — 버튼으로 실행할 수 있음")
                self.phase = "준비 완료"
            else:
                self.phase = "준비 중"

    def state(self):
        j = self.job
        sel = self.selection
        return {"phase": self.phase, "torque": self.robot.torque if self.robot else "-",
                "camera": "오류: " + self.cam_error if self.cam_error else ("준비 완료" if self.cam else "준비 중"),
                "model": ("오류: " + self.det.error) if (self.det and self.det.error) else ("준비 완료" if (self.det and self.det.ready) else "준비 중"),
                "robot": ("오류: " + self.robot.error) if (self.robot and self.robot.error) else ("가짜 팔" if self.args.mock_arm else "연결됨"),
                "job": None if j is None else {"name": j["name"], "stage": j.get("stage"), "elapsed": round(time.time() - j["t0"], 1)},
                "selection": None if sel is None else {"id": sel["id"], "object": sel["object"], "candidates": sel["candidates"]},
                "last_timing": self.last_timing, "mock_arm": self.args.mock_arm, "fake_detect": self.args.fake_detect,
                "classes": CLASSES, "boxes": BOX_KO, "defect_label": self.defect_label, "speed_mode": self.speed_mode,
                "camera_ctrl": self.cam_ctrl, "screen_brightness": self.screen_brightness()}

    def set_stage(self, name):
        if self.job is not None:
            self.job["stage"] = name

    # ---- 버튼 처리 (요청 스레드)
    def request(self, kind, obj=None, box=None, zone=None):
        if kind == "stop":                          # 정지: 로봇만 연결되어 있으면 언제나
            if not self.robot or self.robot.error:
                warn("정지 불가 — 로봇 연결 안 됨")
                return False, "로봇 연결 안 됨"
            return self.stop_all()
        if kind == "torque_off":                    # 비상 정지 성격: 로봇만 연결되어 있으면 언제나
            if not self.robot or self.robot.error:
                warn("토크 해제 불가 — 로봇 연결 안 됨")
                return False, "로봇 연결 안 됨"
            return self.torque_off()
        if kind == "torque_on":
            if not self.robot or self.robot.error:
                warn("토크 실행 불가 — 로봇 연결 안 됨")
                return False, "로봇 연결 안 됨"
        elif self.phase != "준비 완료":
            warn("{} 무시 — 상태 '{}'".format(self._kind_ko(kind, obj, box), self.phase))
            return False, "상태 {}".format(self.phase)
        if not self.job_lock.acquire(False):
            warn("{} 무시 — 다른 동작 실행 중 (대기열 없음)".format(self._kind_ko(kind, obj, box)))
            return False, "실행 중"
        if self.robot.torque.startswith("해제") and kind != "torque_on":
            self.job_lock.release()
            warn("{} 무시 — 토크 해제 상태. '토크 실행' 후 사용".format(self._kind_ko(kind, obj, box)))
            return False, "토크 해제 상태"
        if kind == "torque_on":
            try:
                out = self.robot.set_torque(True)
                self.robot.abort.clear()
                self.robot.abort_reason = ""
                ok("토크 실행 (켜기) 명령 보냄{}".format(" — Arm_Lib: " + out if out else ""))
            finally:
                self.job_lock.release()
            return True, "토크 켜짐"
        if kind == "defect":
            obj = "defect"
        if kind in ("run", "defect", "caltest") and (obj not in CLASS_KO or box not in BOX_KO):
            self.job_lock.release()
            return False, "클래스·박스 이름 오류"
        if kind == "caltest" and (obj not in ZC.CLASSES or zone not in ZC.ZONES):
            self.job_lock.release()
            return False, "보정 시험: 정상 6 클래스·구역 P1~P6 만"
        name = "LOOK 복귀" if kind == "look" else "{} → {}".format(CLASS_KO[obj], BOX_KO[box])
        if kind == "caltest":
            name = "보정 시험 {} {} → {}".format(CLASS_KO[obj], zone, BOX_KO[box])
        self.job = {"name": name, "t0": time.time(), "t": {}, "stage": "접수", "cal_zone": zone if kind == "caltest" else None}
        self.update_phase()
        info("버튼 접수: {}".format(name))
        threading.Thread(target=self._job_main, args=(kind, obj, box), name="robot-job", daemon=True).start()
        return True, "시작"

    def _kind_ko(self, kind, obj, box):
        return {"look": "LOOK 복귀", "torque_on": "토크 실행", "torque_off": "토크 해제", "caltest": "보정 시험"}.get(
            kind, "{} → {}".format(CLASS_KO.get(obj, obj), BOX_KO.get(box, box)))

    def stop_all(self):
        """정지 버튼: 진행 작업은 다음 명령을 보내지 않고 대기도 바로 끝냄, 대상 선택 취소, 현재 관절 위치를 다시 명령해 그 자리에 멈춤 (토크 유지)."""
        self.robot.abort_reason = "정지 버튼 — 이후 명령 보내지 않음"
        self.robot.abort.set()
        sel = self.selection
        if sel:
            sel["choice"] = -1
            sel["event"].set()
        try:
            r = self.robot.read("after")
            c = [int(round(v)) for v in r[:6]]
            self.robot.write6(c[0], c[1], c[2], c[3], c[4], c[5], 300)
            warn("정지 — 현재 자세 {} 로 멈춤 (토크 유지). 진행 중 작업은 이후 명령을 보내지 않음".format(c))
            return True, "정지"
        except BaseException as e:   # noqa: BLE001
            warn("정지 — 작업 중단 신호는 보냄, 현재 자세 고정 명령 실패: {}".format(e))
            return True, "정지 (자세 고정 실패)"

    def torque_off(self):
        self.robot.abort_reason = "토크 해제로 중단 — 이후 명령 보내지 않음"
        self.robot.abort.set()                     # 진행 작업: 다음 명령 전에 멈춤
        sel = self.selection
        if sel:
            sel["choice"] = -1
            sel["event"].set()
        try:
            out = self.robot.set_torque(False)
            warn("토크 해제 명령 보냄 — 진행 중 작업은 이후 명령을 보내지 않음, 자동으로 다시 켜지 않음{}".format(
                " — Arm_Lib: " + out if out else ""))
            return True, "토크 해제"
        except Exception as e:   # noqa: BLE001
            err("토크 해제 실패: {}".format(e))
            return False, str(e)

    def set_speed(self, mode):
        if mode not in SP.MODES:
            return False, "모드는 기존 / 빠름"
        if self.job is not None:
            return False, "실행 중에는 바꾸지 않음"
        SP.save_mode(mode)
        self.speed_mode = mode
        info("속도 모드: {}{}".format(mode, " (경로 그대로, 이동 시간·대기 단축 — 빈 집게 {:g}°/s, 운반 {:g}°/s, 최소 {} ms)".format(
            SP.FAST["free_speed"], SP.FAST["carry_speed"], SP.FAST["min_ms"]) if mode == "빠름" else " (이전과 같음)"))
        return True, mode

    def select(self, sel_id, choice):
        sel = self.selection
        if not sel or sel["id"] != sel_id:
            return False, "선택 대기 없음"
        sel["choice"] = int(choice)
        sel["event"].set()
        return True, "선택"

    # ---- 로봇 작업 (실행 스레드)
    def _job_main(self, kind, obj, box):
        j = self.job
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tool": "integration/vla_gui.py", "kind": kind, "object": obj,
               "box_name": box, "mock_arm": self.args.mock_arm, "fake_detect": self.args.fake_detect, "h_file": self.h_file}
        if kind == "caltest":
            rec["cal_zone"] = j.get("cal_zone")
        mode = self.speed_mode
        j["speed_mode"] = rec["speed_mode"] = mode
        SP.apply_globals(mode, SM, PB)              # 연속 하강 끝 대기·'1 들어올림' 생략 범위 (이 작업 동안)
        try:
            if not self.robot.torque.startswith("해제"):
                self.robot.abort.clear()
                self.robot.abort_reason = ""
            if kind == "look":
                self._job_look(j, rec)
            else:
                self._job_cycle(j, rec, obj, box)
        except BaseException as e:   # noqa: BLE001  (SystemExit 포함: read_now 등)
            rec["stop"] = {"stage": j.get("stage"), "why": "예외: {}".format(e)}
            err("[중단] {} — {}: {}".format(j["name"], j.get("stage"), e))
            rec["traceback"] = traceback.format_exc()
        finally:
            rec["timing_s"] = j["t"]
            self.last_timing = dict(j["t"], name=j["name"], result="중단" if rec.get("stop") else "완료")
            log_path = self._save(rec)
            if kind == "caltest":
                self._cal_record(rec, obj, box, j.get("cal_zone"), log_path)
            self.selection = None
            self.job = None
            if self.det:
                self.det.paused = False
            self.job_lock.release()
            self.update_phase()

    def _stop(self, rec, stage, why, holding=None):
        rec["stop"] = {"stage": stage, "why": why}
        if holding:
            rec["holding_possible"] = True
        err("[중단] {} — {}{}".format(stage, why, " (물체를 잡은 상태일 수 있음, 자동 복귀 안 함)" if holding else ""))

    def _check_look(self, j, rec):
        j["stage"] = "LOOK 확인"
        cur = self.robot.read("before")
        j["t"]["look_read"] = round(time.time() - j["t0"], 3)
        dj = [round(x - y, 2) for x, y in zip(cur[:5], self.look_ref[:5])]
        rec["start_read"], rec["joint_diff_from_look"] = cur, dj
        if max(abs(v) for v in dj) > LOOK_TOL_DEG:
            self._stop(rec, "LOOK 확인", "LOOK 아님 (J1~J5 차이 {}) — 'LOOK 복귀' 버튼 먼저".format(dj))
            return None
        return cur

    def profile(self, cls):
        if cls == "paper_cup":
            pf = PCU.PLACE_PROFILE
        else:
            pf = PC.PROFILES[cls]
        objp = {"below_tip": pf["below_tip"], "half": pf["half"], "j6_hold_key": pf["j6_close_key"]}
        objp["height"] = float(pf.get("height") or (2.0 * pf["half"] if cls == "pingpong" else 30.0 if cls == "wood_cube" else 2.0 * pf["below_tip"]))   # 놓은 뒤 올라갈 높이 계산용
        if pf.get("center_offset_mm"):
            objp["center_offset_mm"] = pf["center_offset_mm"]
        if pf.get("hold_tol_deg"):
            objp["hold_tol_deg"] = pf["hold_tol_deg"]
        return pf, objp

    def _plan_pick(self, cls, pf, det_xy, cur, box=None, extra=None, bbox=None):
        """종이컵 pick_cup.build (들기는 놓기 '1 높이 들기' 와 합침), 그 밖 pick_cube.grasp_xy + pick_cube.build
        (박스가 정해지면 그 박스 운반 높이까지 한 번에 들기 — 놓기 '1 들어올림' 과 합침, 사용자 지시 A)."""
        if cls == "paper_cup":
            st, e, cinfo = PCU.build(det_xy, self.look_cmd, cur, self.grip, True, lift=box is None, extra=extra)
            return st, e, cinfo["targets"], cinfo
        real_xy, gi = PC.grasp_xy(det_xy, cls, True)
        if cls == "vita500" and bbox is not None and float(bbox[3]) <= VITA_FAR_BOTTOM_FRAC * 480.0:
            # 2026-12-03 사용자 지시: 비타500 (불량 포함) 이 로봇에서 먼 쪽 (검출 박스 아랫변이 화면 위쪽 70% 안) 이면 x +5. 가까우면 그대로
            gi = dict(gi, vita_far_x_mm=VITA_FAR_X_MM, grasp_target_before_vita_far_mm=list(real_xy),
                      vita_far_note="검출 박스 아랫변 v {:.0f} <= 화면 {:.0f}% ({:.0f})".format(float(bbox[3]), VITA_FAR_BOTTOM_FRAC * 100, VITA_FAR_BOTTOM_FRAC * 480))
            real_xy = (round(real_xy[0] + VITA_FAR_X_MM, 1) + 0.0, real_xy[1])
            gi["grasp_target_mm"] = list(real_xy)
        carry = None if box is None else self.boxes[box]["wall_height_mm"] + pf["below_tip"] + PB.CARRY_MARGIN
        if carry is not None and PB.HIGH_CARRY:    # 2026-12-03: 잡은 뒤 바로 높이 (물품 바닥 = 키 큰 물품 + 여유) 까지 한 번에 들기, 안 되면 아래 높이
            carry = max(carry, PB.TALL_OBJ_MM + PB.TALL_CLEAR_MM + pf["below_tip"])
        pf_pick = pf
        if extra:                                  # 기존 보정 다 적용한 목표에 구역 추가 보정 한 번 (운반 높이·놓기는 그대로)
            xy2, pf_pick = PC.apply_zone_extra(real_xy, pf, extra)
            gi = dict(gi, grasp_target_before_zone_mm=list(real_xy), zone_extra_mm=list(extra), grasp_target_mm=list(xy2))
            real_xy = xy2
        st, e = PC.build(real_xy, cur, self.grip, profile=pf_pick, lift_to_z=carry, j5_comp=not self.args.no_j5_comp,
                         j5_offset=float(extra[3]) if extra and len(extra) > 3 else 0.0)
        return st, e, gi, None

    def _zone_extra(self, j, rec, cls, d, pos, sel, det_xy):
        """구역 판정 (검출 박스 면적 중 구역 안 비율 >= 0.5, 최대) + 추가 보정값.
        반환 (dx, dy, dz) / None (적용 없음) / False (모호, 또는 보정 시험인데 구역 불일치 -> 중단).
        구역은 보정값 선택에만 쓰고, 집기 좌표 (det_xy) 는 기존 검출·위치 계산 그대로."""
        if rec.get("initial_class") == "defect" and cls not in DEFECT_ZONE_CLASSES:
            rec["zone_cal"] = {"applied": False, "why": "불량품 실행 — {} 파지법은 구역 보정 대상 아님".format(CLASS_KO.get(cls, cls))}
            return None
        # 2026-12-03 사용자 지시: 얼룩 나무큐브·찌그러진 탁구공 (불량품 판별 -> 나무큐브·탁구공 파지법) 은 정상품과 같은 6구역 보정 사용
        if cls in ZONE_EXCLUDED:                   # 2026-12-01 사용자 지시: 종이컵·비타500 은 구역 추가 보정 없이 기존 보정만 (구역 판정·중단도 안 함)
            rec["zone_cal"] = {"applied": False, "why": "{}은 구역 추가 보정 제외 (기존 보정만)".format(CLASS_KO.get(cls, cls))}
            info("구역 추가 보정 안 함 — {}은 제외 (기존 보정만)".format(CLASS_KO.get(cls, cls)))
            return None
        bbox = d.get("bbox_xyxy")
        if d.get("fake") and d.get("fake_zone"):
            bbox, _ = self._fake_zone_bbox(d["fake_zone"])
        if bbox is None:
            rec["zone_cal"] = {"applied": False, "why": "검출 박스 없음 (가짜 검출) — 구역 판정 안 함"}
            info("구역 판정 안 함 — 가짜 검출에 검출 박스 없음")
            return None
        with self.zlock:
            m = ZC.match_zone(bbox, self.zcal)
        zone = m["zone"]
        with self.zlock:
            off = ZC.offset(self.zcal, cls, zone) if (zone and self.zone_apply_on()) else None
            src = ZC.source_class(self.zcal, cls) if cls in ZC.CLASSES else cls
        why = m.get("why")
        if zone and not self.zone_apply_on():
            why = "구역 추가 보정 꺼짐 ({})".format("--no-zone-cal" if self.args.no_zone_cal else "zone_cal.json enabled=false")
        rec["zone_cal"] = {"bbox": m["bbox"], "match_status": m["status"], "zone": zone, "ratio": m["ratio"], "ratios": m["ratios"],
                           "detected_mm": [round(float(v), 1) for v in det_xy],
                           "offset_mm": list(off) if off else ([0.0, 0.0, 0.0, 0.0] if zone else None), "applied": bool(off), "why": why,
                           "source_class": src}
        info("구역 판정 (검출 박스 {} 면적 중 구역 안 비율): {} -> {}{}".format(
            m["bbox"], {k: "{:.0%}".format(v) for k, v in m["ratios"].items()} or "구역 미지정",
            ZC.match_text(m), (" · 추가 보정 dx {:+g} dy {:+g} dz {:+g} mm · dJ5 {:+g}도".format(*off)
                               + (" ({} 값 참조)".format(CLASS_KO.get(src, src)) if src != cls else "")) if off else (" · " + why if why else "")))
        if m["status"] == "ambiguous":
            self._stop(rec, "구역 판정", m["why"])
            return False
        if j.get("cal_zone") and zone != j["cal_zone"]:
            self._stop(rec, "구역 대상", "{} — 선택 구역 {} 가 아님, 보정 시험 실행 안 함".format(m.get("why") or "판정 구역 " + str(zone), j["cal_zone"]))
            return False
        return off

    def _plan_place(self, cls, box, objp, cur, grasp_servo=None):
        if cls == "paper_cup":                     # 컵 기울기 반영: 높이 들기 -> 박스 위 경유 -> 놓기 자세 -> 열기 -> 빠져나오기 -> LOOK
            st, e, cinfo = PCU.plan_place_cup(cur, box, self.boxes, self.grip, self.look_cmd, grasp_servo)
            if not e:
                info("종이컵 놓기 경로: 들기 z{} (컵 기울기 {}°) -> 박스 위 z{} -> 놓기 손끝 {} z{} (기울기 {}°, 컵 바닥 박스 바닥 위 {} mm) · {}".format(
                    cinfo["lift"]["z"], cinfo["lift"]["cup_tilt_deg"], cinfo["via"]["z"], cinfo["release"]["tip_xy"], cinfo["release"]["z"],
                    cinfo["release"]["cup_tilt_deg"], cinfo["release"]["cup_lowest_above_floor_mm"],
                    "지난번 경로 먼저 검사 → 통과" if cinfo.get("last_place_hit") else "검사 {}회로 찾음".format(cinfo.get("tries"))))
            return st, e, [cinfo]
        if box == "red":                           # 빨간 박스 = 파란 박스 놓기 지점의 팔 기준 대칭 (사용자 지시), 같은 검사
            ref = self.place_cache.get((cls, "blue"))
            st, e, tried, note = PB.build_symmetric(cur, "red", self.boxes, self.grip, self.look_cmd, objp,
                                                    ref_xy=ref if isinstance(ref, tuple) else None)
            if note:
                info("오른쪽 박스: " + note)
            return st, e, tried
        key = (cls, box)
        xy = self.place_cache.get(key)
        if xy:
            st, e = PB.build_at(cur, self.boxes[box], self.grip, self.look_cmd, xy, objp, require_high=PB.HIGH_CARRY)
            if not e:
                return st, None, [{"release_xy": list(xy), "result": "OK (미리 계산한 지점, 최신 관절로 다시 검사)"}]
        st, e, tried = PB.build(cur, self.boxes[box], self.grip, self.look_cmd, objp)
        if not e:
            good = [t["release_xy"] for t in tried if t["result"] == "OK"]
            if good:
                self.place_cache[key] = tuple(good[0])
        return st, e, tried

    def _detect(self, j, rec, cls, t_after):
        """최신 화면 검출 -> 대상 1개 (여러 개면 화면에서 선택). 반환 det dict 또는 None."""
        j["stage"] = "검출"
        if self.args.fake_detect:
            j["t"]["detect"] = round(time.time() - j["t0"], 3)
            warn("가짜 검출 사용 (--fake-detect): {} {}".format(CLASS_KO[cls], FAKE_XY[cls]))
            rec["fake_detect_xy"] = list(FAKE_XY[cls])
            if j.get("cal_zone"):
                warn("가짜 검출 보정 시험: 선택 구역 {} 가운데 픽셀을 기준점으로 사용 (흐름 확인용)".format(j["cal_zone"]))
                return {"fake": True, "fake_zone": j["cal_zone"]}
            return {"fake": True}
        self.det.paused = True
        res = self.det.fresh(t_after, 3.0)
        j["t"]["detect"] = round(time.time() - j["t0"], 3)
        if res.get("error"):
            self._stop(rec, "검출", res["error"])
            return None
        j["detect_ms"] = res.get("detect_ms")
        stem = os.path.join(LOG_DIR, "gui_" + time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(LOG_DIR, exist_ok=True)
        open(stem + ".jpg", "wb").write(res["jpg"])
        if res.get("ann"):
            open(stem + "_det.jpg", "wb").write(res["ann"])
        rec["images"] = [os.path.basename(stem + ".jpg"), os.path.basename(stem + "_det.jpg")]
        rec["detections"] = res["dets"]
        j["stem"], j["ann"], j["img"] = stem, res.get("ann"), res.get("img")
        cands = [dict(d, index=i) for i, d in enumerate(res["dets"]) if d["class_name"] == cls]
        info("검출 ({} ms): {}".format(res.get("detect_ms"), [(d["class_name"], round(d["confidence"], 2)) for d in res["dets"]] or "없음"))
        if res.get("suppressed"):
            rec["detections_suppressed"] = res["suppressed"]
            info("같은 물체 중복 검출 제외 (IoU >= {:g}, 신뢰도 높은 것만 남김): {}".format(self.cross_iou, ", ".join(
                "{} {:.2f} (-> {} {:.2f}, IoU {:.2f})".format(d["class_name"], d["confidence"], d["suppressed_by"], d["suppressed_by_conf"], d["iou"])
                for d in res["suppressed"])))
        if not cands:
            self._stop(rec, "검출", "{} 미검출 — 실행하지 않음".format(CLASS_KO[cls]))
            return None
        if j.get("agent_target") is not None and self.agent is not None:   # 채팅 명령 작업만: 대상 ID 의 후보를 위치로 자동 선택 (버튼 실행은 아래 그대로)
            return self.agent.choose_candidate(j, rec, cands, res)
        if j.get("cal_zone"):                      # 보정 시험: 선택 구역으로 판정되는 물체만 (다른 구역·모호·구역 없음은 집지 않음)
            with self.zlock:
                ms = [ZC.match_zone(c["bbox_xyxy"], self.zcal) for c in cands]
            rec["cal_candidates"] = [{"index": c["index"], "bbox": m["bbox"], "status": m["status"], "zone": m["zone"], "ratio": m["ratio"],
                                      "ratios": m["ratios"]} for c, m in zip(cands, ms)]
            keep = [c for c, m in zip(cands, ms) if m["status"] == "ok" and m["zone"] == j["cal_zone"]]
            info("보정 시험 {}: 검출된 {} {}개의 구역 판정 (검출 박스 면적 중 구역 안 비율) {}".format(
                j["cal_zone"], CLASS_KO[cls], len(cands),
                ["{} ({})".format(ZC.match_text(m), ", ".join("{} {:.0%}".format(k, v) for k, v in m["ratios"].items() if v > 0) or "겹침 없음")
                 for m in ms]))
            if not keep:
                whys = sorted(set(m.get("why") or "판정 구역 {}".format(m["zone"]) for m in ms))
                self._stop(rec, "구역 대상", "선택 구역 {} 로 판정된 {} 없음 ({}) — 다른 구역 물체는 집지 않음".format(
                    j["cal_zone"], CLASS_KO[cls], " / ".join(whys)))
                return None
            cands = keep
        if len(cands) == 1:
            return cands[0]
        # 여러 개: 화면에서 선택
        j["stage"] = "대상 선택 대기"
        self.sel_jpg = self._numbered(res["img"], cands)
        sel = {"id": int(time.time() * 1000), "object": CLASS_KO[cls], "event": threading.Event(), "choice": None,
               "candidates": [{"n": k + 1, "confidence": round(c["confidence"], 2), "bbox": [round(v) for v in c["bbox_xyxy"]]}
                              for k, c in enumerate(cands)]}
        self.selection = sel
        warn("{} {}개 검출 — 화면에서 대상을 선택하세요 ({} s 안, 선택 전에는 움직이지 않음)".format(
            CLASS_KO[cls], len(cands), int(SELECT_TIMEOUT_S)))
        t_s = time.time()
        sel["event"].wait(SELECT_TIMEOUT_S)
        self.selection = None
        j["t"]["selection_wait"] = round(time.time() - t_s, 3)
        ch = sel["choice"]
        if ch is None or ch < 1 or ch > len(cands):
            self._stop(rec, "대상 선택", "선택 안 함 / 시간 초과 / 취소 — 실행하지 않음")
            return None
        info("대상 {} 선택".format(ch))
        return cands[ch - 1]

    def _numbered(self, img, cands):
        import cv2
        im = img.copy()
        for k, c in enumerate(cands):
            x1, y1, x2, y2 = [int(round(v)) for v in c["bbox_xyxy"]]
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(im, str(k + 1), (x1 + 4, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(im, str(k + 1), (x1 + 4, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2, cv2.LINE_AA)
        okk, buf = cv2.imencode(".jpg", im)
        return buf.tobytes() if okk else None

    def _defect_kind(self, j, rec, d, box):
        """불량품: 선택한 defect 박스 사진으로 종류 판별 -> 정상 클래스 파지법 이름 또는 None (보류·중단)."""
        import defect_kind as DK
        j["stage"] = "불량품 종류 판별"
        if d.get("fake"):
            r = {"ok": True, "kind": "wood_cube_defect", "grasp_class": "wood_cube", "first": ["wood_cube_defect", 0.9], "gap": 0.2,
                 "grasp_gap": 0.2, "kind_ambiguous": False, "fake": True}
            warn("가짜 검출 모드: 판별도 가짜 (나무큐브 불량)")
        else:
            r = self.det.defect_kind(j["img"], d["bbox_xyxy"])
        rec["defect_detection"] = {"class_name": "defect", "confidence": d.get("confidence"), "bbox_xyxy": d.get("bbox_xyxy")}
        rec["defect_kind"] = r
        j["t"]["defect_kind"] = round(time.time() - j["t0"], 3)
        if r.get("similarity_by_kind"):
            info("불량품 판별 ({} ms) 유사도 (확률 아님): {}".format(r.get("ms"), ", ".join(
                "{} {:.3f}".format(DK.KIND_KO[k], v) for k, v in sorted(r["similarity_by_kind"].items(), key=lambda kv: -kv[1]))))
        if not r.get("ok"):
            self.defect_label = "defect / 판별 보류 ({})".format(r.get("why"))
            self._stop(rec, "불량품 판별", "{} — 실행하지 않음".format(r.get("why")))
            return None
        g = r["grasp_class"]
        kind_txt = DK.KIND_KO[r["kind"]] + (" (비타500 두 종류 애매)" if r.get("kind_ambiguous") else "")
        self.defect_label = "defect / {} / 파지법 {}".format(kind_txt, CLASS_KO[g])
        ok("defect / 판별 종류: {} / 적용 파지법: {} (1순위 유사도 {:.3f}, 1·2순위 차 {}, 다른 파지법과 차 {})".format(
            kind_txt, CLASS_KO[g], r["first"][1], r.get("gap"), r.get("grasp_gap")))
        j["name"] = "불량품({}) → {}".format(CLASS_KO[g], BOX_KO[box])
        if j.get("img") is not None and not d.get("fake"):
            import cv2
            im = j["img"].copy()
            x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 3)
            txt = "defect / {} / grasp {}".format(r["kind"], g)
            ty = y1 - 8 if y1 > 24 else y2 + 22
            cv2.putText(im, txt, (max(2, x1 - 40), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(im, txt, (max(2, x1 - 40), ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
            okk, buf = cv2.imencode(".jpg", im)
            if okk:
                self.job_overlay = (-int(time.time() * 1000), buf.tobytes(), time.time() + DEFECT_OVERLAY_S)
                open(j["stem"] + "_defect.jpg", "wb").write(buf.tobytes())
                rec.setdefault("images", []).append(os.path.basename(j["stem"] + "_defect.jpg"))
        return g

    def _job_cycle(self, j, rec, cls, box):
        defect = cls == "defect"
        if not defect:
            pf, objp = self.profile(cls)
            rec["profile"], rec["object_place"] = pf, objp
        cur = self._check_look(j, rec)
        if cur is None:
            return
        j["ref_read"] = cur
        t_look = time.monotonic()
        d = self._detect(j, rec, cls, t_look)
        if d is None:
            return
        if defect:                                 # 판별한 정상 클래스의 기존 흐름 그대로 (좌표는 원본 defect 박스)
            rec["initial_class"] = "defect"
            cls = self._defect_kind(j, rec, d, box)
            if cls is None:
                return
            rec["object"] = cls
            pf, objp = self.profile(cls)
            rec["profile"], rec["object_place"] = pf, objp
            if not d.get("fake"):
                d = dict(d, class_name=cls, defect_original_class="defect")
        # 위치 (기존 함수)
        j["stage"] = "위치 계산"
        pos = sel = None
        if d.get("fake"):
            det_xy = FAKE_XY[cls]
            if d.get("fake_zone"):
                _bb, det_xy = self._fake_zone_bbox(d["fake_zone"])
        elif cls == "paper_cup":
            det_xy, sel, why = PCU.reference_from_bbox(self.H, d["bbox_xyxy"])
            rec["position"] = {"detection": d, "selected_point": sel}
            if why:
                self._stop(rec, "기준점", why)
                return
            if j.get("ann"):
                u, v = sel["pixel_uv"]
                rec["images"].append(PCU.mark_image(j["ann"], u, v, det_xy, j["stem"] + "_sel.jpg"))
        else:
            pos = PP.position_from_detection(pf, d, self.H, self.C)
            rec["position"] = {"detection": d, "position": pos}
            if "error" in pos:
                self._stop(rec, "위치 계산", pos["error"])
                return
            if pos.get("cropped"):
                warn("잘린 물체 근사 기준점: 화면 안 박스 중앙 픽셀 {} = 높이 {:g} mm 점 -> {} mm".format(
                    pos["pixel_uv"], pos["ref_height_mm"], pos["center_mm"]))
                if j.get("ann"):
                    rec["images"].append(PCU.mark_image(j["ann"], pos["pixel_uv"][0], pos["pixel_uv"][1], pos["center_mm"], j["stem"] + "_sel.jpg"))
            det_xy = tuple(float(round(v, 1)) + 0.0 for v in pos["center_mm"])
        # 구역 추가 보정 (robot/zone_cal.py): 추가 보정 전 기준점 픽셀로 구역 -> 클래스·구역 dx·dy·dz (불량품 실행은 제외)
        extra = self._zone_extra(j, rec, cls, d, pos if cls != "paper_cup" and not d.get("fake") else None,
                                 sel if cls == "paper_cup" and not d.get("fake") else None, det_xy)
        if extra is False:
            return
        # 계획
        j["stage"] = "계획"
        pick_st, e, gi, cinfo = self._plan_pick(cls, pf, det_xy, cur, box, extra, bbox=None if d.get("fake") else d.get("bbox_xyxy"))
        zc = rec.get("zone_cal")
        if zc is not None:
            zc["target_before_zone_mm"] = gi.get("grasp_target_before_zone_mm", gi.get("grasp_target_mm"))
            gz = (pf["grasp_z"] if cls != "paper_cup" else PCU.GRASP_Z) + (extra[2] if extra else 0.0)
            zc["final_target_mm"] = list(gi.get("grasp_target_mm") or []) + [gz]
            zc["j5_cmd"] = next((s["cmd"][4] for s in pick_st if not s["stage"].startswith("0 ")), None)   # 실제 보낼 J5 명령 (종이컵 '0 팔 들기' 제외)
            if j.get("cal_zone"):
                self.cal_last = {"cls": cls, "zone": j["cal_zone"], "time": time.strftime("%H:%M:%S"), "result": "실행 중",
                                 "offset_mm": zc.get("offset_mm"), "bbox": zc.get("bbox"), "zone_ratio": zc.get("ratio"),
                                 "ratios": zc.get("ratios"), "detected_mm": zc.get("detected_mm"),
                                 "target_before_zone_mm": zc["target_before_zone_mm"], "final_target_mm": zc["final_target_mm"],
                                 "zone_offset_applied": zc.get("applied"), "j5_cmd": zc["j5_cmd"]}
            if extra:
                info("구역 추가 보정 적용: 집기 목표 {} -> {} (dx {:+g}, dy {:+g}, dz {:+g} mm, 집기 손끝 z {:g}) · dJ5 {:+g}도 -> J5 명령 {}".format(
                    zc["target_before_zone_mm"], gi.get("grasp_target_mm"), extra[0], extra[1], extra[2], gz, extra[3], zc["j5_cmd"]))
        rec.update(grasp_target=gi, pick_plan=pick_st, cup_plan_info=cinfo)
        info("{} 위치 {} -> 집기 목표 {} (x 시험 보정 {:+g} mm{})".format(CLASS_KO[cls], list(det_xy), gi.get("grasp_target_mm"),
                                                               gi.get("grasp_x_offset_mm", 0),
                                                               (", 종이컵 x {:+g} mm".format(gi["cup_x_extra_mm"]) if gi.get("cup_x_extra_mm") else "")
                                                               + (", 가까울수록 x {:+g} mm".format(gi["grasp_x_near_mm"]) if gi.get("grasp_x_near_mm") else "")
                                                               + (", 먼 쪽 x {:+g} mm ({})".format(gi["vita_far_x_mm"], gi["vita_far_note"]) if gi.get("vita_far_x_mm") else "")))
        if e:
            self._stop(rec, "집기 계획 " + e["stage"], e["why"])
            return
        jc = next((s["j5_comp"] for s in pick_st if s.get("j5_comp")), None)      # 비타500 은 "0 팔 들기" 다음 접근 단계에 있음
        if jc and jc.get("J1") is not None:
            info("J5 방향 보상: J1 {} · pitch {} · J5 {} -> {} · 예상 벌림 축 (시트 y 기준) {}° -> {}°{}".format(
                jc["J1"], jc["pitch"], jc["j5_before"], jc.get("j5_before_zone", jc.get("j5_after")), jc["axis_before_deg"], jc.get("axis_after_deg"),
                " · 구역 dJ5 {:+g}도 -> J5 {:g}".format(jc["j5_zone_offset"], jc["j5_after"]) if jc.get("j5_zone_offset") else ""))
        elif jc:
            info("J5 방향 보상 꺼짐 · 구역 dJ5 {:+g}도 -> J5 {} -> {:g}".format(jc.get("j5_zone_offset", 0), jc.get("j5_before"), jc.get("j5_after")))
        elif cls != "paper_cup":
            info("J5 방향 보상 꺼짐 (J5 = LOOK 값)")
        hold = list(pick_st[-1]["expected_servo"]) + [float(self.grip[pf["j6_close_key"]])]
        grasp_servo = next((s["expected_servo"] for s in pick_st if s["stage"].startswith(("5 닫기" if cls == "paper_cup" else "4"))), None)
        j["grasp_servo"] = grasp_servo
        mode = j.get("speed_mode", "기존")
        pick_st, sv_pick = SP.retime(pick_st, cur, cls, False, mode)          # 빠름: 경로 그대로 시간·대기만
        rec["pick_plan"] = pick_st                                             # 실제 보낼 시간으로 기록
        def place_preview(res):
            pst, pe, ptried = res
            raw = pst
            pst, svp = SP.retime(pst, hold, cls, True, mode) if not pe else (pst, 0.0)
            rec["place_plan_preview"] = {"stages": pst, "release_tries": ptried if len(ptried) <= 3 else len(ptried)}
            if mode == "빠름":
                info("속도 모드 빠름: 집기 {:.1f} s · 놓기 {:.1f} s 단축 예상 (경로는 기존 계획 그대로)".format(sv_pick, svp))
            return pst, raw, pe

        # 2026-12-01 사용자 지시 (종이컵 처음 동작까지 시간 단축): 종이컵은 놓기 경로를 뒤에서 계산하면서 집기 앞 단계
        #   ('0 팔 들기'·'1 접근', 컵에 닿지 않는 높이) 를 먼저 실행. 컵 쪽으로 내려가기 ('4 하강') 전에 놓기 경로 결과를 기다리고,
        #   놓기 경로가 없으면 컵 위 접근 자세에서 멈춤 (컵을 건드리거나 잡기 전). 놓기 경로·검사 자체는 이전과 같음
        bg_place = cls == "paper_cup" and not self.args.no_cup_bg_plan
        if bg_place:
            bg = {}

            def _bg():
                try:
                    bg["res"] = self._plan_place(cls, box, objp, hold, grasp_servo)
                except Exception as ex:   # noqa: BLE001
                    bg["res"] = ([], {"stage": "계산 오류", "why": repr(ex)}, [])
                bg["t"] = round(time.time() - j["t0"], 3)
            bg_th = threading.Thread(target=_bg, name="cup_place_plan", daemon=True)
            bg_th.start()
            j["t"]["plan"] = round(time.time() - j["t0"], 3)
            info("집기 계획 완료 (버튼 후 {:.2f} s): 집기 {}단계 — 놓기 경로는 움직이면서 계산, 컵으로 내려가기 전에 결과 확인".format(
                time.time() - j["t0"], len(pick_st)))
            place_st = place_raw = None
        else:
            place_st, place_raw, e = place_preview(self._plan_place(cls, box, objp, hold, grasp_servo))
            j["t"]["plan"] = round(time.time() - j["t0"], 3)
            if e:
                self._stop(rec, "놓기 계획 " + e["stage"], e["why"])
                return
            info("계획 완료 (버튼 후 {:.2f} s): 집기 {}단계, 놓기 {}단계".format(time.time() - j["t0"], len(pick_st), len(place_st)))
        lean = 0.0                                 # 2026-12-07 사용자 지시: 들기 + 2번 서보 뒤로를 멈추지 않고 한 번에 (종이컵은 놓기 계획 안에서 합침)
        if not bg_place:
            pick_st, lean = PB.merge_pick_place(pick_st, place_st)
            rec["pick_plan"], rec["pick_lean_j2_deg"] = pick_st, lean
        # 집기 실행
        open_pref, close_pref = ("3", "5") if cls == "paper_cup" else ("2", "4")
        hooks = Hooks(self, j)
        dev, reader = LockedDev(self.robot), (lambda: self.robot.read("after"))
        j["stage"] = "집기"
        if bg_place:
            k4 = next((i for i, s in enumerate(pick_st) if s["stage"].startswith("4 ")), len(pick_st))
            rows, stop = PP.run_stages(pick_st[:k4], dev, reader, self.args.mock_arm, open_stage_prefix=open_pref, hooks=hooks)
            if not stop:
                j["stage"] = "놓기 경로 계산 대기"
                t_w = time.time()
                while bg_th.is_alive():
                    bg_th.join(0.1)
                    why = hooks.check()
                    if why:
                        stop = {"stage": "놓기 경로 계산 대기", "why": why}
                        break
                if not stop:
                    j["t"]["place_plan_done"] = bg.get("t")
                    j["t"]["place_plan_wait"] = round(time.time() - t_w, 3)
                    place_st, place_raw, e = place_preview(bg["res"])
                    if e:
                        rec["pick_run"] = rows
                        self._log_rows(rows)
                        self._stop(rec, "놓기 계획 " + e["stage"], e["why"] + " — 컵 위 접근 자세에서 멈춤 (잡지 않음). 'LOOK 복귀' 로 돌아가기")
                        return
                    info("놓기 경로 계산 완료 (버튼 후 {:.2f} s, 접근 뒤 기다린 시간 {:.2f} s): 놓기 {}단계".format(
                        bg.get("t") or 0.0, j["t"]["place_plan_wait"], len(place_st)))
                    j["stage"] = "집기"
                    rows2, stop = PP.run_stages(pick_st[k4:], dev, reader, self.args.mock_arm, open_stage_prefix=open_pref, hooks=hooks)
                    rows = rows + rows2
        else:
            rows, stop = PP.run_stages(pick_st, dev, reader, self.args.mock_arm, open_stage_prefix=open_pref, hooks=hooks)
        rec["pick_run"] = rows
        self._log_rows(rows)
        if stop:
            held = any(r["stage"].split()[0] >= close_pref for r in rows if r["stage"][:1].isdigit())
            self._stop(rec, "집기 " + stop["stage"], stop["why"], held)
            return
        rec["pick_close_j6_read"] = next((r["read"][5] for r in rows if r["stage"].startswith(close_pref) and r.get("read")), None)
        ok("집기 단계 완료 (닫기 후 J6 읽기 {}; 잡혔는지는 사용자 확인)".format(
            None if rec["pick_close_j6_read"] is None else round(rec["pick_close_j6_read"], 1)))
        # 실제 읽기로 놓기 재계획
        j["stage"] = "놓기 재계획"
        if self.robot.abort.is_set():
            self._stop(rec, "놓기 재계획", "토크 해제로 중단", True)
            return
        now = self.robot.read("after")
        rec["after_pick_read"] = now
        dmax_hold = max(abs(a - b) for a, b in zip(now[:5], hold[:5]))
        if cls == "paper_cup" and mode == "빠름" and dmax_hold <= SP.CUP_REUSE_MAX_DEG:
            # 종이컵: 실제 자세가 미리 계산한 자세와 거의 같으면 놓기 계획 재사용 (컵 놓기 계산 수 초 생략)
            place_st, e, tried = place_raw, None, [{"result": "미리 계산한 놓기 계획 재사용 (관절 차 최대 {:.1f}도)".format(dmax_hold)}]
            info("종이컵 놓기 계획 재사용 — 집은 뒤 관절 차 최대 {:.1f}도 ≤ {}도".format(dmax_hold, SP.CUP_REUSE_MAX_DEG))
        else:
            base = [now[0], now[1] - lean] + list(now[2:])      # 젖히기 전 자세 기준으로 계획 (놓기 지점·자세 선택이 이전과 같게)
            place_st, e, tried = self._plan_place(cls, box, objp, base, j.get("grasp_servo"))
        if not e:
            place_st, _sv = SP.retime(place_st, [now[0], now[1] - lean] + list(now[2:]), cls, True, mode)
            place_st = PB.after_merged_lift(place_st, now, lean) if lean else PB.merge_inside(place_st, now)
        rec["place_plan"] = {"stages": place_st, "release_tries": tried if len(tried) <= 3 else len(tried)}
        if e:
            self._stop(rec, "놓기 재계획 " + e["stage"], e["why"], True)
            return
        j["stage"] = "놓기"
        rows, stop = PP.run_stages(place_st, dev, reader, self.args.mock_arm, hooks=hooks)
        rec["place_run"] = rows
        self._log_rows(rows)
        if stop:
            self._stop(rec, "놓기 " + stop["stage"], stop["why"], not any(r["stage"].startswith("4") for r in rows))
            return
        rec["result"] = "LOOK 복귀까지 실행. {} 가 {} 안에 들어갔는지는 사용자 확인".format(CLASS_KO[cls], BOX_KO[box])
        ok("{} (전체 {:.1f} s)".format(rec["result"], time.time() - j["t0"]))

    def _log_rows(self, rows):
        for r in rows:
            for w in [r] + list(r.get("smooth_rows") or []):
                if w.get("deviation_warning"):
                    warn("  {} {}: {}".format(r["stage"], "" if w is r else "경유점 {}".format(w.get("i")), w["deviation_warning"]))
            if r.get("read"):
                info("  {} — 읽기 {} 예상 대비 {}".format(r["stage"], [round(v, 1) for v in r["read"][:6]], r.get("err_vs_expected")))

    def _job_look(self, j, rec):
        j["stage"] = "LOOK 복귀 계획"
        cur = self.robot.read("before")
        j["ref_read"] = cur
        j["t"]["look_read"] = round(time.time() - j["t0"], 3)
        rec["start_read"] = cur
        dj = [round(x - y, 2) for x, y in zip(cur[:5], self.look_ref[:5])]
        if max(abs(v) for v in dj) <= LOOK_TOL_DEG and abs(cur[5] - self.look_cmd[5]) <= M.REACH_TOL_DEG:
            ok("이미 LOOK 자세 (J1~J5 차이 {}) — 명령 보내지 않음".format(dj))
            return
        # 기존 LOOK 복귀 검사 (place_box 와 같음): 관절 직선 경로의 J3·J4·손끝 높이, 두 박스 벽
        lowest = None
        for i in range(25):
            f = i / 24.0
            s = [a + (b - a) * f for a, b in zip(cur[:5], self.look_cmd[:5])]
            pts = K.joint_points(K.servo_to_q(s))
            z = min(p[2] for p in pts[1:])
            lowest = z if lowest is None else min(lowest, z)
        if lowest < M.MIN_PATH_Z:
            self._stop(rec, "LOOK 복귀", "경로 높이 {:.1f} < {} mm (현재 자세가 낮음) — 명령 보내지 않음".format(lowest, M.MIN_PATH_Z))
            return
        for b, box in self.boxes.items():
            w = PB.wall_violation(cur, self.look_cmd, box, False)
            if w:
                self._stop(rec, "LOOK 복귀", "{} 벽 검사: {} — 명령 보내지 않음".format(BOX_KO[b], w))
                return
        dmax = max(abs(a - b) for a, b in zip(cur[:5], self.look_cmd[:5]))
        st = [{"stage": "LOOK 복귀", "kind": "arm", "cmd": list(self.look_cmd), "time_ms": int(max(M.MIN_MS, dmax / M.SPEED_DEG_S * 1000)),
               "expected_servo": list(self.look_cmd[:5]),
               "real_pred": [round(v, 1) for v in M.model_to_real_pred(K.fk(K.servo_to_q(self.look_cmd[:5]))[:3])]}]
        j["t"]["plan"] = round(time.time() - j["t0"], 3)
        j["stage"] = "LOOK 복귀"
        st, _sv = SP.retime(st, cur, None, False, j.get("speed_mode", "기존"))
        rows, stop = PP.run_stages(st, LockedDev(self.robot), lambda: self.robot.read("after"), self.args.mock_arm, hooks=Hooks(self, j))
        rec["run"] = rows
        self._log_rows(rows)
        if stop:
            self._stop(rec, "LOOK 복귀 " + stop["stage"], stop["why"])
            return
        rec["result"] = "LOOK 복귀 완료"
        ok("LOOK 복귀 완료")

    def _save(self, rec):
        os.makedirs(LOG_DIR, exist_ok=True)
        base = os.path.join(LOG_DIR, "gui_{}{}".format(time.strftime("%Y%m%d-%H%M%S"), "_mock" if self.args.mock_arm else ""))
        p, k = base + ".json", 1
        while os.path.exists(p):
            k += 1
            p = "{}-{}.json".format(base, k)
        try:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=1, default=float)
            saved = os.path.relpath(p, PROJECT)
            t = rec.get("timing_s", {})
            info("기록: {} | 시간(버튼 기준 s): LOOK 읽기 {} · 검출 {} · 계획 {} · 첫 명령 전송 {} · 실제 움직임 시작 {}".format(
                os.path.relpath(p, PROJECT), t.get("look_read"), t.get("detect"), t.get("plan"), t.get("first_cmd_sent"), t.get("motion_start")))
            return saved
        except Exception as e:   # noqa: BLE001
            err("기록 저장 실패: {}".format(e))
            return None

    def frame_for_stream(self):
        jo = self.job_overlay
        if jo and time.time() < jo[2]:
            return jo[0], jo[1]
        if self.det and self.det.overlay is not None and not self.det.paused:
            return self.det.overlay[0], self.det.overlay[1]
        if self.cam:
            seq, jpg, _, _ = self.cam.latest()
            if self.cal["on"] and jpg is not None:        # 보정 모드: 검출 화면이 없을 때도 구역 표시 (화면 번호마다 한 번만 그림)
                if self._zone_frame[0] != seq:
                    import cv2
                    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    okk, buf = cv2.imencode(".jpg", self.zone_annotate(img, []), [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    self._zone_frame = (seq, buf.tobytes() if okk else jpg)
                return seq, self._zone_frame[1]
            return seq, jpg
        return None, None

    # ---- 구역 추가 보정 (robot/zone_cal.py)
    def zone_apply_on(self):
        return bool(self.zcal.get("enabled", True)) and not self.args.no_zone_cal

    def zone_annotate(self, img, dets):
        """보정 모드일 때 원본 영상 좌표에 지정 구역 P1~P6 (선택 구역 강조), 선택 클래스 검출 박스의 구역 판정·겹침 비율."""
        if not self.cal["on"]:
            return img
        try:
            import cv2
            with self.zlock:
                ZC.draw_zones(img, self.zcal, self.cal["zone"])
                ms = [(d, ZC.match_zone(d["bbox_xyxy"], self.zcal)) for d in dets or [] if d.get("class_name") == self.cal["cls"]]
            for d, m in ms:
                x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
                col = (0, 200, 0) if m["status"] == "ok" and m["zone"] == self.cal["zone"] else (0, 0, 255)
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                t = ZC.match_text(m)
                org = (x1 + 3, min(img.shape[0] - 6, y2 - 6))
                cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
            txt = "CAL {} {}".format(self.cal["cls"], self.cal["zone"]) + ("" if self.zone_apply_on() else " (zone offset OFF)")
            cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA)
        except Exception:   # noqa: BLE001  표시 실패는 무시
            pass
        return img

    def _fake_zone_bbox(self, zone):
        """가짜 검출 (--fake-detect) 보정 시험: 선택 구역 가운데 60% 크기 박스를 검출 박스로, 그 가운데 픽셀의 작업대 투영을 위치로 (흐름 확인용)."""
        import cube_target as CT
        with self.zlock:
            r = ZC.zone_rects(self.zcal).get(zone)
        if r is None:
            return None, FAKE_XY.get(self.cal["cls"], (200.0, 0.0))
        x0, y0, x1, y1 = r
        cx, cy, hw, hh = (x0 + x1) / 2.0, (y0 + y1) / 2.0, 0.3 * (x1 - x0), 0.3 * (y1 - y0)
        p = CT.apply_h(self.H, cx, cy)
        return [cx - hw, cy - hh, cx + hw, cy + hh], (round(float(p[0]), 1), round(float(p[1]), 1))

    def _cal_record(self, rec, cls, box, zone, log_path):
        st = rec.get("stop")
        z = rec.get("zone_cal") or {}
        summary = {"result": "완료 (LOOK 복귀까지 실행, 성공 여부는 사용자 판정)" if not st else "중단: {} — {}".format(st["stage"], st["why"]),
                   "box": box, "offset_mm": z.get("offset_mm"), "bbox": z.get("bbox"), "judged_zone": z.get("zone"),
                   "zone_ratio": z.get("ratio"), "ratios": z.get("ratios"), "candidates": rec.get("cal_candidates"), "j5_cmd": z.get("j5_cmd"),
                   "detected_mm": z.get("detected_mm"),
                   "target_before_zone_mm": z.get("target_before_zone_mm"), "final_target_mm": z.get("final_target_mm"),
                   "log": log_path, "mock_arm": self.args.mock_arm, "fake_detect": self.args.fake_detect,
                   "zone_offset_applied": z.get("applied")}
        cands = rec.get("cal_candidates") or []
        if not z and cands:                        # 구역 판정 단계에서 멈춘 경우: 후보의 검출 박스·비율을 표시
            c0 = cands[0]
            summary.update(bbox=c0.get("bbox"), judged_zone=c0.get("zone"), zone_ratio=c0.get("ratio"), ratios=c0.get("ratios"))
            if len(cands) > 1:
                summary["note"] = "후보 {}개 — 첫 후보 비율 표시 (전체는 candidates)".format(len(cands))
        with self.zlock:
            ZC.note_test(self.zcal, cls, zone, summary)
        self.cal_last = dict(summary, cls=cls, zone=zone, time=time.strftime("%H:%M:%S"))

    def zonecal_state(self):
        c, z = self.cal["cls"], self.cal["zone"]
        with self.zlock:
            vals = {k: dict(v) for k, v in self.zcal["values"][c].items()}
            src = ZC.source_class(self.zcal, c)
            eff = {k: {f: v.get(f, 0.0) for f in ("dx", "dy", "dz", "dj5")} for k, v in self.zcal["values"][src].items()}
            refs = dict(self.zcal.get("refs") or {})
            prog = {cc: {zz: self.zcal["values"][cc][zz]["status"] for zz in ZC.ZONES} for cc in ZC.CLASSES}
        return {"cal": dict(self.cal), "enabled": bool(self.zcal.get("enabled", True)), "cli_off": bool(self.args.no_zone_cal),
                "applied": self.zone_apply_on(), "values": vals, "progress": prog, "classes": [[k, CLASS_KO[k]] for k in ZC.CLASSES],
                "zones": ZC.ZONES, "last": self.cal_last, "history": ZC.read_history(c, z, 8),
                "zone_def": self.zcal.get("zone_def"), "limit_mm": ZC.LIMIT_MM,
                "zone_rects": {k: list(v) for k, v in ZC.zone_rects(self.zcal).items()}, "image_size": [ZC.IMG_W, ZC.IMG_H],
                "match_min": ZC.MATCH_MIN, "limit_j5_deg": ZC.LIMIT_J5_DEG, "source": src, "eff": eff, "refs": refs,
                "excluded": list(ZONE_EXCLUDED)}

    def zonecal_post(self, path, body):
        """보정 모드 API (모터 명령 없음; 시험 실행만 기존 request 로)."""
        if path == "/api/zonecal/select":
            if body.get("cls") is not None:
                if body["cls"] not in ZC.CLASSES:
                    return False, "정상 6 클래스만"
                self.cal["cls"] = body["cls"]
            if body.get("zone") is not None:
                if body["zone"] not in ZC.ZONES:
                    return False, "구역 오류"
                self.cal["zone"] = body["zone"]
            if body.get("box") in BOX_KO:
                self.cal["box"] = body["box"]
            if body.get("on") is not None:
                self.cal["on"] = bool(body["on"])
                info("보정 모드 {} (구역 표시)".format("켜짐" if self.cal["on"] else "꺼짐"))
            return True, "선택 {} {}".format(self.cal["cls"], self.cal["zone"])
        if path == "/api/zonecal/next":
            i, k = ZC.CLASSES.index(self.cal["cls"]), ZC.ZONES.index(self.cal["zone"])
            if k + 1 < len(ZC.ZONES):
                self.cal["zone"] = ZC.ZONES[k + 1]
            elif i + 1 < len(ZC.CLASSES):
                self.cal["cls"], self.cal["zone"] = ZC.CLASSES[i + 1], ZC.ZONES[0]
            else:
                return False, "마지막 (비타500 P6)"
            info("보정 대상: {} {}".format(CLASS_KO[self.cal["cls"]], self.cal["zone"]))
            return True, "다음"
        if path in ("/api/zonecal/set", "/api/zonecal/status"):
            if body.get("cls") != self.cal["cls"] or body.get("zone") != self.cal["zone"]:
                return False, "현재 선택한 클래스·구역만 바꿀 수 있음"
            with self.zlock:
                if path.endswith("set"):
                    okk, msg = ZC.set_offset(self.zcal, body["cls"], body["zone"], body.get("dx"), body.get("dy"), body.get("dz"),
                                             body.get("note", ""), dj5=body.get("dj5"))
                else:
                    okk, msg = ZC.set_status(self.zcal, body["cls"], body["zone"], body.get("status"), body.get("note", ""))
            (ok if okk else warn)("구역 보정: " + msg)
            return okk, msg
        if path == "/api/zonecal/zone":            # 구역 사각형 저장·지우기 (원본 영상 픽셀). 선택한 구역만
            if body.get("zone") != self.cal["zone"]:
                return False, "현재 선택한 구역만 지정할 수 있음"
            if self.job is not None:
                return False, "실행 중에는 구역을 바꾸지 않음"
            with self.zlock:
                okk, msg = ZC.set_zone_rect(self.zcal, body["zone"], body.get("rect"))
            (ok if okk else warn)("구역 지정: " + msg)
            return okk, msg
        if path == "/api/zonecal/ref":             # 클래스 보정값 참조 (선택한 클래스만)
            if body.get("cls") != self.cal["cls"]:
                return False, "현재 선택한 클래스만 바꿀 수 있음"
            if self.job is not None:
                return False, "실행 중에는 바꾸지 않음"
            with self.zlock:
                okk, msg = ZC.set_ref(self.zcal, body["cls"], body.get("ref"))
            (ok if okk else warn)("클래스 참조: " + msg)
            return okk, msg
        if path == "/api/zonecal/enable":
            with self.zlock:
                self.zcal["enabled"] = bool(body.get("enabled"))
                ZC.save(self.zcal)
                ZC.history({"event": "enabled", "new": self.zcal["enabled"]})
            info("구역 추가 보정 적용 {}".format("켜짐" if self.zcal["enabled"] else "꺼짐 (값은 그대로 보존)"))
            return True, "적용 {}".format(self.zcal["enabled"])
        if path == "/api/zonecal/test":
            if self.cal["cls"] in ZONE_EXCLUDED:
                return False, "{}은 구역 추가 보정 제외 (기존 보정만으로 실행) — 보정 시험 안 함".format(CLASS_KO.get(self.cal["cls"], self.cal["cls"]))
            box = body.get("box") or self.cal["box"]
            self.cal["box"] = box
            return self.request("caltest", self.cal["cls"], box, self.cal["zone"])
        return False, "알 수 없는 요청"

    def close(self):
        self.stopping.set()
        if self.cam:
            self.cam.close()


# ------------------------------------------------------------------ 웹
PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>VLA Pick &amp; Place</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f4f6f9;--card:#fff;--ink:#1d2433;--sub:#667085;--line:#e3e7ee;--acc:#2f6fed;--ok:#1a7f45;--warn:#b26b00;--bad:#c62828}
*{box-sizing:border-box} body{margin:0;font-family:"Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;align-items:center;gap:14px;padding:12px 20px;background:#1d2433;color:#fff}
header h1{font-size:18px;margin:0;font-weight:600} .pill{padding:4px 12px;border-radius:999px;font-size:13px;font-weight:600;background:#555}
.pill.준비완료{background:var(--ok)} .pill.실행중{background:var(--acc)} .pill.오류{background:var(--bad)} .pill.준비중{background:#8a6d00}
main{display:grid;grid-template-columns:minmax(420px,660px) 1fr;gap:16px;padding:16px 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.card h2{font-size:15px;margin:0 0 10px} #video{width:100%;border-radius:6px;background:#000;display:block}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;font-size:13px} .kv b{color:var(--sub);font-weight:500}
.ctrl{display:flex;gap:8px;flex-wrap:wrap} button{font:inherit;font-size:14px;border:1px solid var(--line);background:#fff;border-radius:8px;padding:8px 14px;cursor:pointer}
button:hover:not(:disabled){border-color:var(--acc)} button:disabled{opacity:.45;cursor:not-allowed}
button.danger{border-color:#e7b3b3;color:var(--bad);font-weight:600}
button.stop{background:var(--bad);color:#fff;border-color:var(--bad);font-weight:700;font-size:16px;padding:10px 26px} button.primary{background:var(--acc);color:#fff;border-color:var(--acc);font-weight:600}
.classes{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px}
.cls{border:1px solid var(--line);border-radius:8px;padding:10px} .cls .name{font-weight:600;margin-bottom:8px}
.seg{display:flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin-bottom:8px}
.seg button{flex:1;border:0;border-radius:0;padding:6px 4px;font-size:13px} .seg button.on{background:#e8eefc;color:var(--acc);font-weight:600}
.cls .run{width:100%}
#log{height:300px;overflow:auto;background:#0f1420;color:#d6deeb;font:12px/1.5 Menlo,Consolas,monospace;border-radius:6px;padding:8px}
#log .정보{color:#d6deeb} #log .성공{color:#7ee2a8} #log .주의{color:#ffd479} #log .오류{color:#ff8a80}
#sel{display:none;border:2px solid var(--warn)} #sel img{width:100%;border-radius:6px} #sel .ctrl{margin-top:8px}
.small{font-size:12px;color:var(--sub)} .timing{font-size:13px}
#zc .row{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:8px} #zc .row b{font-size:13px;color:var(--sub);min-width:58px}
#zc .zb{min-width:64px;padding:6px 8px;font-size:13px} #zc .zb.on{outline:2px solid var(--acc);font-weight:700}
#zc .zb.성공{background:#e3f5ea} #zc .zb.실패{background:#fde8e8} #zc input[type=number]{width:74px;font:inherit;font-size:14px;padding:5px;border:1px solid var(--line);border-radius:6px}
#zc input[type=text]{flex:1;min-width:120px;font:inherit;font-size:13px;padding:5px;border:1px solid var(--line);border-radius:6px}
#zc table{border-collapse:collapse;font-size:12px;width:100%} #zc td,#zc th{border:1px solid var(--line);padding:3px 5px;text-align:center}
#zc .hist{font-size:12px;color:var(--sub);max-height:120px;overflow:auto}
#chat_msgs{height:220px;overflow:auto;border:1px solid var(--line);border-radius:6px;padding:8px;font-size:13px;background:#fafbfd}
#chat_msgs .m{margin:4px 0;padding:6px 9px;border-radius:8px;max-width:92%;white-space:pre-wrap;word-break:break-all}
#chat_msgs .user{background:#e8eefc;margin-left:auto} #chat_msgs .agent{background:#fff;border:1px solid var(--line)}
#chat_msgs .t{font-size:11px;color:var(--sub);margin-right:6px} #chat_in{flex:1;min-width:200px;font:inherit;font-size:15px;padding:8px;border:1px solid var(--line);border-radius:8px}
#chat_steps table{border-collapse:collapse;font-size:12px;width:100%;margin-top:6px} #chat_steps td,#chat_steps th{border:1px solid var(--line);padding:3px 5px}
#chat_plan{font-size:11px;max-height:240px;overflow:auto;background:#0f1420;color:#d6deeb;padding:8px;border-radius:6px}
</style></head><body>
<header><h1>VLA 스마트 제조 셀 · Pick &amp; Place</h1><span id="phase" class="pill">준비 중</span><span id="jobname" class="small" style="color:#cfd6e4"></span></header>
<main>
<section>
  <div class="card"><h2>카메라 · L1 객체검출</h2><div id="vwrap" style="position:relative"><img id="video" src="/stream.mjpg" alt="카메라"><canvas id="zcanvas" style="position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;cursor:crosshair"></canvas></div><div id="defect_label" class="small" style="margin-top:6px"></div>
    <div class="ctrl" style="margin-top:8px;align-items:center;font-size:13px"><b style="color:var(--sub)">카메라 밝기</b>
      <input type="range" id="cam_b" min="-64" max="64" step="1" style="width:160px"><span id="cam_bv" style="min-width:28px">-</span>
      <label>역광 보정 <select id="cam_bl"><option value="0">0 (끔)</option><option value="1">1 (기본)</option><option value="2">2</option></select></label>
      <button id="cam_reset">기본값</button><span class="small" id="cam_info"></span></div>
    <p class="small" style="margin:4px 0 0">밝기를 낮추거나 역광 보정을 끄면 화면이 어두워집니다 (흰 지우개·건전지가 하얗게 날아갈 때). 값은 바로 반영되고 저장됩니다. 실행 중에는 바꿀 수 없습니다.</p></div>
  <div class="card" id="sel" style="margin-top:12px"><h2 id="seltitle">대상 선택</h2><img id="selimg" alt="후보"><div class="ctrl" id="selbtns"></div></div>
  <div class="card" style="margin-top:12px"><h2>실행 로그</h2><div id="log"></div></div>
</section>
<section>
  <div class="card"><h2>상태</h2><div class="kv" id="kv"></div></div>
  <div class="card" style="margin-top:12px"><h2>로봇 제어</h2>
    <div class="ctrl"><button class="stop" id="b_stop">정지</button><button class="danger" id="b_toff">토크 해제</button><button id="b_ton">토크 실행</button><button id="b_look">LOOK 복귀</button></div>
    <div class="ctrl" style="margin-top:8px;align-items:center"><b style="font-size:13px;color:var(--sub)">속도</b>
      <div class="seg" id="speedseg" style="margin:0;min-width:180px"><button data-m="기존">기존</button><button data-m="빠름">빠름</button></div>
      <span class="small">빠름: 경로는 그대로, 이동 시간·대기만 단축 (비타500·종이컵은 든 채 이동은 기존 속도)</span></div>
    <p class="small">버튼 클릭이 실행 승인입니다. 동작은 한 번에 하나만 실행되고, 실행 중 클릭은 무시됩니다. <b>정지</b>: 모든 동작을 멈추고 그 자세를 유지 (토크 유지). <b>토크 해제</b>: 힘을 뺌 (팔이 처질 수 있음). 둘 다 언제든 가능하며 진행 중 작업의 이후 명령을 보내지 않습니다.</p></div>
  <div class="card" style="margin-top:12px" id="chat"><h2>채팅 명령 (L3·L4·L5)</h2>
    <div class="small" id="chat_model"></div>
    <div id="chat_msgs" style="margin-top:6px"></div>
    <div class="ctrl" style="margin-top:8px"><input id="chat_in" type="text" autocomplete="off" placeholder="예: 불량품은 왼쪽 박스에 넣고 나머지는 오른쪽 박스에 넣어줘"><button class="primary" id="chat_send">실행</button></div>
    <div class="small" id="chat_status" style="margin-top:6px"></div>
    <div id="chat_steps"></div>
    <details style="margin-top:6px"><summary class="small">계획 JSON</summary><pre id="chat_plan"></pre></details>
    <p class="small">Enter 또는 실행 버튼이 실행 승인입니다 (단계별 확인 없음). 멈출 때는 위 <b>정지</b> 버튼. 전체 제한시간 180초 (넘으면 정지 — 그 자세 유지). 되묻기가 뜨면 답을 같은 칸에 입력하세요.</p></div>
  <div class="card" style="margin-top:12px"><h2>클래스 실행 (집기 → 박스 놓기 → LOOK 복귀)</h2><div class="classes" id="classes"></div>
    <p class="small">박스 색은 두 박스를 구분하는 이름일 뿐입니다. 실행 전 로봇이 LOOK 자세여야 합니다.</p></div>
  <div class="card" style="margin-top:12px"><h2>불량품 실행</h2>
    <div class="cls" id="defect_row" data-k="defect"><div class="name">불량품 (defect 검출 → 사진으로 종류 판별 → 그 종류의 기존 파지법)</div>
      <div class="seg"><button data-b="blue">왼쪽 박스</button><button data-b="red">오른쪽 박스</button></div><button class="run primary"></button></div>
    <p class="small">종류는 자동 판별합니다 (나무큐브·탁구공·종이컵 불량, 뚜껑 없는/라벨 없는 비타500). 목적지는 직접 고릅니다. 판별이 애매하면 실행하지 않습니다. 유사도는 확률이 아닙니다.</p></div>
  <div class="card" style="margin-top:12px" id="zc"><h2>구역 보정 모드 (정상 6 클래스 × P1~P6 추가 보정)</h2>
    <div class="row"><label><input type="checkbox" id="zc_on"> 보정 모드 (화면에 구역 표시)</label>
      <label style="margin-left:12px"><input type="checkbox" id="zc_en"> 구역 추가 보정 적용</label><span class="small" id="zc_en_note"></span></div>
    <div class="row"><b>클래스</b><span id="zc_cls"></span></div>
    <div class="row"><b>보정값</b><select id="zc_ref" style="font:inherit;font-size:14px;padding:5px;border:1px solid var(--line);border-radius:6px"></select>
      <span class="small" id="zc_ref_note"></span></div>
    <div class="row"><b>구역</b><span id="zc_zone"></span><button id="zc_next">다음 →</button></div>
    <div class="row"><b>구역 지정</b><label><input type="checkbox" id="zc_draw"> 카메라 화면에서 드래그 (선택 구역)</label>
      <button id="zc_rsave" class="primary" disabled>구역 저장</button><button id="zc_rcancel" disabled>취소</button><button id="zc_rdel">선택 구역 지우기</button></div>
    <div class="row small" id="zc_rinfo"></div>
    <div class="row"><b>추가 보정</b>dx <input type="number" step="0.5" id="zc_dx"> dy <input type="number" step="0.5" id="zc_dy"> dz <input type="number" step="0.5" id="zc_dz"> mm · J5 <input type="number" step="1" id="zc_dj5" title="5번 서보 명령에 더할 각도 (도)"> 도
      <button id="zc_save" class="primary">저장</button></div>
    <div class="row"><b>메모</b><input type="text" id="zc_note" placeholder="수정 이유·관찰 (저장·상태 변경 때 이력에 남음)"></div>
    <div class="row"><b>상태</b><span id="zc_status"></span><button data-s="성공">성공</button><button data-s="실패">실패</button><button data-s="미시험">미시험</button></div>
    <div class="row"><b>시험</b><div class="seg" style="margin:0"><button data-b="blue">왼쪽 박스</button><button data-b="red">오른쪽 박스</button></div>
      <button id="zc_test" class="primary">선택 구역 시험 1회</button></div>
    <div class="kv" id="zc_last"></div>
    <div style="margin-top:8px"><table id="zc_tab"></table></div>
    <div class="hist" id="zc_hist"></div>
    <p class="small">구역 P1~P6 은 카메라 화면에서 직접 드래그해 지정합니다 (저장 좌표는 카메라 원본 영상 픽셀, 재시작해도 유지). 이번 보정용 사용자 정의 영역이며 대회 공식 구역이 아닙니다.
      구역 판정: 검출 박스 면적 중 구역 안에 들어온 비율 ≥ 50% 인 구역 중 가장 큰 것 (구역 면적으로 나누지 않음). 최대 비율이 같으면 모호로 실행하지 않습니다.
      구역 지정은 어느 보정값을 쓸지만 정하고, 집기 좌표는 기존 검출·위치 계산으로 구합니다. 시험은 선택 구역으로 판정된 물체만 대상으로 하고, 없으면 실행하지 않습니다. 값은 현재 클래스·구역에만 저장됩니다 (±30 mm, J5 ±30도 안). J5 추가 보정은 방향 보상까지 계산한 5번 서보 명령에 더해지고, 접근부터 운반까지 같은 J5 로 유지되며 LOOK 복귀 때 원래 값으로 돌아갑니다. 불량품 실행에는 적용하지 않습니다.</p></div>
  <div class="card" style="margin-top:12px"><h2>최근 실행 시간 (버튼 기준 초)</h2><div class="timing" id="timing">-</div></div>
</section>
</main>
<script>
const BOX={blue:"왼쪽 박스",red:"오른쪽 박스"}; let dest={}; let classes=[]; let lastLog=0; let busy=false; let ready=false; let selId=null;
function post(u,b){return fetch(u,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b||{})}).then(r=>r.json()).catch(e=>({ok:false,msg:String(e)}));}
function buildClasses(list){classes=list;const box=document.getElementById("classes");box.innerHTML="";
 for(const [k,ko] of list){dest[k]=dest[k]||"blue";const d=document.createElement("div");d.className="cls";
  d.innerHTML=`<div class="name">${ko}</div><div class="seg"><button data-b="blue">왼쪽 박스</button><button data-b="red">오른쪽 박스</button></div><button class="run primary"></button>`;
  d.querySelectorAll(".seg button").forEach(b=>b.onclick=()=>{dest[k]=b.dataset.b;paint();});
  d.querySelector(".run").onclick=()=>post("/api/run",{object:k,box:dest[k]});
  d.dataset.k=k;box.appendChild(d);} paint();}
function paint(){document.querySelectorAll(".cls").forEach(d=>{const k=d.dataset.k;
  d.querySelectorAll(".seg button").forEach(b=>b.classList.toggle("on",b.dataset.b===dest[k]));
  const r=d.querySelector(".run");r.textContent=(k==="defect"?"불량품 실행 → ":"실행 → ")+BOX[dest[k]];r.disabled=busy||!ready;});
  document.getElementById("b_look").disabled=busy||!ready; document.getElementById("b_ton").disabled=busy;}
document.getElementById("b_toff").onclick=()=>post("/api/torque",{on:false});
(function(){const d=document.getElementById("defect_row");dest["defect"]="blue";
  d.querySelectorAll(".seg button").forEach(b=>b.onclick=()=>{dest["defect"]=b.dataset.b;paint();});
  d.querySelector(".run").onclick=()=>post("/api/defect",{box:dest["defect"]});})();
document.getElementById("b_stop").onclick=()=>post("/api/stop",{});
document.getElementById("b_ton").onclick=()=>post("/api/torque",{on:true});
document.getElementById("b_look").onclick=()=>post("/api/look",{});
let camEdit=0;
document.getElementById("cam_b").oninput=e=>{camEdit=Date.now();document.getElementById("cam_bv").textContent=e.target.value;};
document.getElementById("cam_b").onchange=e=>{camEdit=Date.now();post("/api/camera",{brightness:+e.target.value}).then(r=>{if(!r.ok) alert(r.msg);});};
document.getElementById("cam_bl").onchange=e=>{camEdit=Date.now();post("/api/camera",{backlight:+e.target.value}).then(r=>{if(!r.ok) alert(r.msg);});};
document.getElementById("cam_reset").onclick=()=>{camEdit=Date.now();post("/api/camera",{reset:true}).then(r=>{if(!r.ok) alert(r.msg);});};
document.querySelectorAll("#speedseg button").forEach(b=>b.onclick=()=>post("/api/speed",{mode:b.dataset.m}).then(r=>{if(!r.ok) alert(r.msg);}));
function st(){fetch("/api/state").then(r=>r.json()).then(s=>{
  if(!classes.length) buildClasses(s.classes);
  const p=document.getElementById("phase");p.textContent=s.phase;p.className="pill "+s.phase.replace(/ /g,"");
  busy=!!s.job; ready=(s.phase==="준비 완료"||s.phase==="실행 중"); paint();
  document.querySelectorAll("#speedseg button").forEach(b=>{b.classList.toggle("on",b.dataset.m===s.speed_mode);b.disabled=busy;});
  const cc=s.camera_ctrl||{}; if(Date.now()-camEdit>1500){ if(cc.brightness!=null){document.getElementById("cam_b").value=cc.brightness;document.getElementById("cam_bv").textContent=cc.brightness;}
    if(cc.backlight!=null) document.getElementById("cam_bl").value=cc.backlight; }
  ["cam_b","cam_bl","cam_reset"].forEach(id=>document.getElementById(id).disabled=busy||!s.camera_ctrl);
  const sb=s.screen_brightness; document.getElementById("cam_info").textContent=sb?`화면 밝기 중앙값 ${sb.median} · 포화 ${sb.saturated_pct}% (참고: 잘 되던 날 약 190~225)`:"";
  document.getElementById("defect_label").textContent=s.defect_label?("최근 불량품: "+s.defect_label):"";
  document.getElementById("jobname").textContent=s.job?`${s.job.name} · ${s.job.stage||""} · ${s.job.elapsed}s`:"";
  const kv=[["카메라",s.camera],["검출 모델",s.model],["로봇",s.robot],["토크",s.torque],["현재 작업",s.job?`${s.job.name} (${s.job.stage||""})`:"없음"]];
  if(s.mock_arm) kv.push(["모드","가짜 팔"+(s.fake_detect?" · 가짜 검출":"")+" (모터 명령 없음)"]);
  document.getElementById("kv").innerHTML=kv.map(([a,b])=>`<b>${a}</b><span>${b}</span>`).join("");
  const t=s.last_timing; if(t){document.getElementById("timing").innerHTML=`<b>${t.name}</b> (${t.result})<br>LOOK 읽기 ${t.look_read??"-"} · 검출 ${t.detect??"-"} · 계획 ${t.plan??"-"} · 첫 명령 전송 ${t.first_cmd_sent??"-"} · 실제 움직임 시작 ${t.motion_start??"-"}${t.selection_wait!=null?` · (대상 선택 대기 ${t.selection_wait})`:""}`;}
  const sel=document.getElementById("sel");
  if(s.selection){ if(selId!==s.selection.id){selId=s.selection.id;document.getElementById("seltitle").textContent=`${s.selection.object} 여러 개 검출 — 대상 선택`;
     document.getElementById("selimg").src="/selection.jpg?"+selId;
     const bt=document.getElementById("selbtns");bt.innerHTML="";
     for(const c of s.selection.candidates){const b=document.createElement("button");b.textContent=`${c.n}번 (신뢰도 ${c.confidence})`;b.onclick=()=>post("/api/select",{id:selId,choice:c.n});bt.appendChild(b);}
     const cb=document.createElement("button");cb.textContent="취소";cb.onclick=()=>post("/api/select",{id:selId,choice:-1});bt.appendChild(cb);}
     sel.style.display="block";} else {sel.style.display="none";selId=null;}
 }).catch(()=>{});}
function lg(){fetch("/api/log?after="+lastLog).then(r=>r.json()).then(items=>{const el=document.getElementById("log");const atEnd=el.scrollTop+el.clientHeight>=el.scrollHeight-20;
  for(const i of items){lastLog=i.id;const d=document.createElement("div");d.className=i.level;d.textContent=`${i.t} [${i.level}] ${i.msg}`;el.appendChild(d);}
  while(el.children.length>1500) el.removeChild(el.firstChild); if(items.length&&atEnd) el.scrollTop=el.scrollHeight;}).catch(()=>{});}
let zc=null, zcKey="", zcBox="blue";
const f1=v=>v==null?"-":(Array.isArray(v)?"("+v.map(x=>typeof x==="number"?x.toFixed(1):x).join(", ")+")":v);
function zcPost(u,b){return post(u,b).then(r=>{if(!r.ok) alert(r.msg); zcLoad(true); return r;});}
function zcLoad(force){fetch("/api/zonecal").then(r=>r.json()).then(z=>{zc=z; const c=z.cal, v=z.values[c.zone];
  document.getElementById("zc_on").checked=c.on; document.getElementById("zc_en").checked=z.enabled;
  document.getElementById("zc_en_note").textContent=z.cli_off?" (--no-zone-cal 로 실행 중 — 적용 안 됨)":(z.applied?"":" (꺼짐: 기존 목표 그대로)");
  const cl=document.getElementById("zc_cls"); cl.innerHTML="";
  const KO=Object.fromEntries(z.classes);
  for(const [k,ko] of z.classes){const b=document.createElement("button");b.className="zb"+(k===c.cls?" on":"");b.textContent=ko+(z.refs[k]?" →"+KO[z.refs[k]]:"")+((z.excluded||[]).includes(k)?" (제외)":"");b.onclick=()=>zcPost("/api/zonecal/select",{cls:k});cl.appendChild(b);}
  const rs=document.getElementById("zc_ref"); const refKey=c.cls+"/"+(z.refs[c.cls]||"")+"/"+JSON.stringify(z.refs);
  if(rs.dataset.k!==refKey){rs.dataset.k=refKey; rs.innerHTML=`<option value="">${KO[c.cls]} 자기 값 사용</option>`+
     z.classes.filter(([k])=>k!==c.cls).map(([k,ko])=>`<option value="${k}" ${z.refs[k]?"disabled":""}>${ko} 값 참조${z.refs[k]?" (불가: "+KO[z.refs[k]]+" 참조 중)":""}</option>`).join("");
     rs.value=z.refs[c.cls]||"";}
  const usedBy=z.classes.filter(([k])=>z.refs[k]===c.cls).map(([k,ko])=>ko);
  rs.disabled=usedBy.length>0;
  document.getElementById("zc_ref_note").textContent=z.source!==c.cls?`${KO[z.source]} 의 구역별 값을 그대로 사용 (${KO[z.source]} 값이 바뀌면 같이 바뀜, 자기 값은 보존)`:
     (usedBy.length?`${usedBy.join("·")} 가 이 클래스 값을 참조 중`:"");
  const ro=z.source!==c.cls; ["zc_dx","zc_dy","zc_dz","zc_dj5"].forEach(id=>document.getElementById(id).disabled=ro); document.getElementById("zc_save").disabled=ro;
  const zn=document.getElementById("zc_zone"); zn.innerHTML="";
  for(const p of z.zones){const s=z.values[p], e=z.eff[p];const b=document.createElement("button");b.className="zb "+s.status+(p===c.zone?" on":"");
    b.textContent=p+(z.zone_rects[p]?"":" (미지정)")+(e.dx||e.dy||e.dz||e.dj5?" *":"");b.title=`${s.status} · dx ${e.dx} dy ${e.dy} dz ${e.dz} · J5 ${e.dj5||0}도`;b.onclick=()=>{zPend=null;zcPost("/api/zonecal/select",{zone:p});};zn.appendChild(b);}
  const ev=z.eff[c.zone];
  const key=c.cls+"/"+c.zone+"/"+z.source+"/"+ev.dx+"/"+ev.dy+"/"+ev.dz+"/"+ev.dj5;
  if(force||key!==zcKey){zcKey=key;document.getElementById("zc_dx").value=ev.dx;document.getElementById("zc_dy").value=ev.dy;document.getElementById("zc_dz").value=ev.dz;document.getElementById("zc_dj5").value=ev.dj5||0;}
  document.getElementById("zc_status").textContent=`${v.status} (시험 ${v.tests}회)`;
  zcBox=c.box; document.querySelectorAll("#zc .seg button").forEach(b=>b.classList.toggle("on",b.dataset.b===zcBox));
  const zcEx=(z.excluded||[]).includes(c.cls); document.getElementById("zc_test").disabled=busy||!ready||zcEx; document.getElementById("zc_test").textContent=zcEx?`${KO[c.cls]}은 구역 보정 제외 (기존 보정만)`:`${c.zone} 시험 1회 → ${BOX[zcBox]}`;
  const L=z.last; const kv=[["현재",`${KO[c.cls]} · ${c.zone} · 추가 (${ev.dx}, ${ev.dy}, ${ev.dz}) mm · J5 ${ev.dj5>0?"+":""}${ev.dj5||0}도`+(z.source!==c.cls?` (${KO[z.source]} 값 참조)`:"")]];
  const pct=r=>r==null?"-":Math.round(r*100)+"%";
  if(L){kv.push(["마지막 시험",`${L.time} ${L.cls} ${L.zone}`],["검출 박스 (원본 px)",f1(L.bbox)],
     ["판정 구역 · 겹침 비율",L.judged_zone!==undefined?`${L.judged_zone||"없음"} ${pct(L.zone_ratio)}`:`${L.zone||""} ${pct(L.zone_ratio)}`],
     ["구역별 비율",L.ratios?Object.entries(L.ratios).map(([k,v])=>`${k} ${pct(v)}`).join(" · "):"-"],
     ["검출 위치 (mm)",f1(L.detected_mm)],
     ["기존 보정 후 목표",f1(L.target_before_zone_mm)],["최종 목표 x,y,z",f1(L.final_target_mm)],["적용 추가 보정 (dx,dy,dz,dJ5)",f1(L.offset_mm)+(L.zone_offset_applied?"":" (미적용)")],["J5 명령",L.j5_cmd??"-"],["결과",L.result]);}
  document.getElementById("zc_last").innerHTML=kv.map(([a,b])=>`<b>${a}</b><span>${b}</span>`).join("");
  const zr=z.zone_rects[c.zone]; document.getElementById("zc_rinfo").textContent=(zPend?`저장 전 ${c.zone}: ${f1(zPend)} (원본 px)`:
     `${c.zone} 구역: ${zr?f1(zr)+" (원본 px)":"미지정"} · 영상 ${z.image_size[0]}×${z.image_size[1]}`);
  document.getElementById("zc_rsave").disabled=!zPend; document.getElementById("zc_rcancel").disabled=!zPend; zDraw();
  let t="<tr><th></th>"+z.zones.map(p=>`<th>${p}</th>`).join("")+"</tr>";
  for(const [k,ko] of z.classes){t+=`<tr><th>${ko}</th>`+z.zones.map(p=>{const s=z.progress[k][p];return `<td style="background:${s==="성공"?"#e3f5ea":s==="실패"?"#fde8e8":"#fff"}">${s==="미시험"?"·":s}</td>`;}).join("")+"</tr>";}
  document.getElementById("zc_tab").innerHTML=t;
  document.getElementById("zc_hist").innerHTML=(z.history||[]).slice().reverse().map(e=>`${e.time} ${e.event}${e.event==="change"?` ${f1(e.old)}→${f1(e.new)}`:e.event==="status"?` ${e.old}→${e.new}`:e.event==="test"?` ${e.result}`:""}${e.note?" · "+e.note:""}`).join("<br>");
 }).catch(()=>{});}
// 구역 드래그: 화면 표시 크기 -> 카메라 원본 픽셀 (브라우저 확대·축소와 무관)
let zPend=null, zDrag=null;
const zcv=document.getElementById("zcanvas");
function zToOrig(ev){const r=zcv.getBoundingClientRect(), W=zc.image_size[0], H=zc.image_size[1];
  const x=Math.min(Math.max(ev.clientX-r.left,0),r.width), y=Math.min(Math.max(ev.clientY-r.top,0),r.height); return [x*W/r.width, y*H/r.height];}
function zDraw(){const r=zcv.getBoundingClientRect(); zcv.width=Math.round(r.width); zcv.height=Math.round(r.height);
  const g=zcv.getContext("2d"); g.clearRect(0,0,zcv.width,zcv.height); if(!zc) return;
  const sx=zcv.width/zc.image_size[0], sy=zcv.height/zc.image_size[1];
  const R=zDrag?[Math.min(zDrag[0],zDrag[2]),Math.min(zDrag[1],zDrag[3]),Math.max(zDrag[0],zDrag[2]),Math.max(zDrag[1],zDrag[3])]:zPend;
  if(R){g.setLineDash([6,4]);g.lineWidth=2;g.strokeStyle="#ff00ff";g.strokeRect(R[0]*sx,R[1]*sy,(R[2]-R[0])*sx,(R[3]-R[1])*sy);
    g.setLineDash([]);g.font="bold 16px sans-serif";g.fillStyle="#ff00ff";g.fillText(zc.cal.zone+" (저장 전)",R[0]*sx+4,R[1]*sy+18);}}
document.getElementById("zc_draw").onchange=e=>{zcv.style.pointerEvents=e.target.checked?"auto":"none"; if(e.target.checked&&!zc.cal.on) zcPost("/api/zonecal/select",{on:true});};
zcv.onmousedown=ev=>{if(!zc) return; const p=zToOrig(ev); zDrag=[p[0],p[1],p[0],p[1]]; zDraw(); ev.preventDefault();};
window.addEventListener("mousemove",ev=>{if(!zDrag) return; const p=zToOrig(ev); zDrag[2]=p[0]; zDrag[3]=p[1]; zDraw();});
window.addEventListener("mouseup",ev=>{if(!zDrag) return; const d=zDrag; zDrag=null;
  const R=[Math.min(d[0],d[2]),Math.min(d[1],d[3]),Math.max(d[0],d[2]),Math.max(d[1],d[3])].map(v=>Math.round(v*10)/10);
  zPend=(R[2]-R[0]>=4&&R[3]-R[1]>=4)?R:null; zLoadKeep();});
function zLoadKeep(){zcLoad(false);}
document.getElementById("zc_rsave").onclick=()=>{if(!zPend) return; const R=zPend; zcPost("/api/zonecal/zone",{zone:zc.cal.zone,rect:R}).then(r=>{if(r.ok) zPend=null; zcLoad(true);});};
document.getElementById("zc_rcancel").onclick=()=>{zPend=null; zcLoad(true);};
document.getElementById("zc_rdel").onclick=()=>{if(confirm(zc.cal.zone+" 구역을 지울까요? (추가 보정값은 그대로)")) zcPost("/api/zonecal/zone",{zone:zc.cal.zone,rect:null});};
window.addEventListener("resize",zDraw);
document.getElementById("zc_on").onchange=e=>zcPost("/api/zonecal/select",{on:e.target.checked});
document.getElementById("zc_en").onchange=e=>zcPost("/api/zonecal/enable",{enabled:e.target.checked});
document.getElementById("zc_ref").onchange=e=>{const c=zc.cal; zcPost("/api/zonecal/ref",{cls:c.cls,ref:e.target.value||null});};
document.getElementById("zc_next").onclick=()=>zcPost("/api/zonecal/next",{});
document.getElementById("zc_save").onclick=()=>{const c=zc.cal;zcPost("/api/zonecal/set",{cls:c.cls,zone:c.zone,dx:document.getElementById("zc_dx").value,
  dy:document.getElementById("zc_dy").value,dz:document.getElementById("zc_dz").value,dj5:document.getElementById("zc_dj5").value,note:document.getElementById("zc_note").value});};
document.querySelectorAll("#zc button[data-s]").forEach(b=>b.onclick=()=>{const c=zc.cal;zcPost("/api/zonecal/status",{cls:c.cls,zone:c.zone,status:b.dataset.s,note:document.getElementById("zc_note").value});});
document.querySelectorAll("#zc .seg button").forEach(b=>b.onclick=()=>zcPost("/api/zonecal/select",{box:b.dataset.b}));
document.getElementById("zc_test").onclick=()=>post("/api/zonecal/test",{box:zcBox}).then(r=>{if(!r.ok) alert(r.msg);});
setInterval(()=>zcLoad(false),800); zcLoad(true);
setInterval(st,400); setInterval(lg,400); st(); lg();
function esc(t){return String(t==null?"":t).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));}
let chatSig="";
function chatSend(){const i=document.getElementById("chat_in");const t=i.value.trim();if(!t)return;
  post("/api/agent/command",{text:t}).then(r=>{if(r.ok){i.value="";chatLoad();}else alert(r.msg);});}
document.getElementById("chat_send").onclick=chatSend;
document.getElementById("chat_in").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.isComposing&&e.keyCode!==229){e.preventDefault();chatSend();}});
function chatLoad(){fetch("/api/agent").then(r=>r.json()).then(a=>{
  if(a.error){document.getElementById("chat_model").textContent=a.error;return;}
  const sv=a.model.server||{}, lc=a.model.last_call;
  document.getElementById("chat_model").textContent=`명령 해석 모델: ${a.model.text} · 서버: ${sv.state||"-"}${sv.checked?" ("+sv.checked+" 확인"+(sv.rtt_s!=null?", "+sv.rtt_s+" s":"")+")":""}${sv.why?" "+sv.why:""}`+
    ` · 실제 모델 호출: 마지막 명령 ${a.model.last_cmd_calls==null?"-":a.model.last_cmd_calls+"회"}, 누적 ${a.model.calls_total||0}회${lc?" (마지막 응답 "+lc.time+", "+lc.seconds+" s, 검증 "+(lc.accepted?"통과":"실패")+")":""}`+
    ` · 영상 확인 모델: ${a.model.vision} · 좌우: 왼쪽=${a.boxes.left}, 오른쪽=${a.boxes.right}`;
  const sig=a.messages.length+"|"+(a.messages.length?a.messages[a.messages.length-1].text:"");
  if(sig!==chatSig){chatSig=sig;const box=document.getElementById("chat_msgs");
    box.innerHTML=a.messages.map(m=>`<div class="m ${m.role}"><span class="t">${esc(m.time)}</span>${esc(m.text)}</div>`).join("");box.scrollTop=box.scrollHeight;}
  let s=a.running?`실행 중 · 경과 ${a.elapsed} s / ${a.time_limit_s} s`:(a.pending?`되묻기 대기: ${a.pending}`:(a.result?`최종: ${a.result.status} (${a.result.elapsed_s!=null?a.result.elapsed_s+" s":""})`:""));
  document.getElementById("chat_status").textContent=s;
  document.getElementById("chat_send").disabled=a.running||!ready; document.getElementById("chat_in").disabled=a.running;
  document.getElementById("chat_steps").innerHTML=a.steps&&a.steps.length?`<table><tr><th>#</th><th>대상</th><th>목적지</th><th>상태</th><th>근거·비고</th></tr>`+
    a.steps.map(x=>`<tr><td>${x.n}</td><td>${esc(x.name)}</td><td>${esc(x.box)}</td><td>${esc(x.status)}</td><td>${esc(x.note)}</td></tr>`).join("")+`</table>`:"";
  document.getElementById("chat_plan").textContent=a.plan?JSON.stringify(a.plan,null,1):"";
}).catch(()=>{});}
setInterval(chatLoad,700); chatLoad();
</script></body></html>"""


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(gui):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj, ensure_ascii=False, default=float).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                b = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif path == "/api/state":
                self._json(gui.state())
            elif path == "/api/zonecal":
                self._json(gui.zonecal_state())
            elif path == "/api/agent":
                self._json(gui.agent.state() if gui.agent else {"error": gui.agent_error or "채팅 명령 없음"})
            elif path == "/api/log":
                after = 0
                if "after=" in self.path:
                    try:
                        after = int(self.path.split("after=")[1].split("&")[0])
                    except ValueError:
                        after = 0
                self._json(LOG.since(after))
            elif path == "/selection.jpg":
                b = gui.sel_jpg or b""
                self.send_response(200 if b else 404)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = None
                try:
                    while not gui.stopping.is_set():
                        seq, jpg = gui.frame_for_stream()
                        if jpg is None or seq == last:
                            time.sleep(0.04)
                            continue
                        last = seq
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.06)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            except ValueError:
                body = {}
            path = self.path.split("?")[0]
            if path == "/api/run":
                okk, msg = gui.request("run", body.get("object"), body.get("box"))
            elif path == "/api/look":
                okk, msg = gui.request("look")
            elif path == "/api/defect":
                okk, msg = gui.request("defect", "defect", body.get("box"))
            elif path == "/api/stop":
                okk, msg = gui.request("stop")
            elif path == "/api/torque":
                okk, msg = gui.request("torque_on" if body.get("on") else "torque_off")
            elif path == "/api/camera":
                okk, msg = gui.set_camera(body)
            elif path == "/api/speed":
                okk, msg = gui.set_speed(body.get("mode"))
            elif path == "/api/select":
                okk, msg = gui.select(body.get("id"), body.get("choice", -1))
            elif path.startswith("/api/zonecal/"):
                okk, msg = gui.zonecal_post(path, body)
            elif path == "/api/agent/command":
                okk, msg = gui.agent.submit(body.get("text")) if gui.agent else (False, gui.agent_error or "채팅 명령 없음")
            else:
                self.send_error(404)
                return
            self._json({"ok": okk, "msg": msg}, 200 if okk else 409)
    return H


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--host", default="127.0.0.1", help="기본 127.0.0.1 (노트북에서는 포트 포워딩으로 접속)")
    ap.add_argument("--device", type=int, default=0, help="카메라 번호")
    ap.add_argument("--mock-arm", action="store_true", help="가짜 팔 (I2C·모터 사용 안 함)")
    ap.add_argument("--fake-detect", action="store_true", help="(--mock-arm 전용) 클래스별 고정 가짜 위치")
    ap.add_argument("--no-j5-comp", action="store_true", help="J5 방향 보상 끄기 (이전처럼 J5 = LOOK 값)")
    ap.add_argument("--no-zone-cal", action="store_true",
                    help="구역 추가 보정 (robot/zone_cal.json) 적용 안 함 — 값은 보존, 기존 목표 그대로")
    ap.add_argument("--no-cross-class-nms", action="store_true",
                    help="한 물체에 여러 클래스가 겹쳐 검출돼도 모두 표시·사용 (이전 방식). 기본: IoU {} 이상 겹치면 신뢰도 높은 것만".format(CROSS_CLASS_IOU))
    ap.add_argument("--no-cup-bg-plan", action="store_true",
                    help="종이컵 놓기 경로를 움직이기 전에 다 계산 (이전 방식). 기본: 접근하면서 계산, 컵으로 내려가기 전에 확인")
    ap.add_argument("--no-yaw-align", action="store_true",
                    help="(물체 각도 정렬 기능은 2026-11-30 제거됨 — 이 옵션은 무시, 이전 실행 명령 호환용)")
    a = ap.parse_args(argv)
    gui = Gui(a)
    gui.start()
    try:
        srv = Server((a.host, a.port), make_handler(gui))
    except OSError as e:
        err("포트 {} 열기 실패: {}".format(a.port, e))
        gui.close()
        return 1
    ok("웹 GUI: http://{}:{} (노트북: 포트 {} 포워딩 후 http://localhost:{})".format(a.host, a.port, a.port, a.port))

    def bye(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, bye)
    try:
        srv.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        info("종료 요청 — 서버·카메라 정리 (로봇 명령은 보내지 않음)")
    finally:
        srv.server_close()
        gui.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
