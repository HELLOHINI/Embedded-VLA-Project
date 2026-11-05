#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DOFBOT 하드웨어 접근 안전 계층 (Python 3.6, Arm_Lib 0.0.5 기준).

주의: 이 파일은 과제에서 제공한 safety wrapper가 아니다. 제공 파일을 확보하지 못한 상태에서
2026-11-05 Claude가 Arm_Lib 소스와 사용자 안전 규칙을 근거로 새로 작성했다. 제공 파일을 확보하면 비교·교체한다.

모든 Arm_Lib 호출은 이 모듈의 SafeArm을 거친다.

근거 (설치된 /usr/local/lib/python3.6/dist-packages/Arm_Lib-0.0.5-py3.6.egg 소스):
- Arm_serial_servo_write(id, angle, time)는 각도·시간 범위를 검사하지 않는다.
  범위 밖 각도도 원시값으로 변환해 그대로 I2C로 보낸다. 그래서 검사는 이 계층이 맡는다.
- I2C 예외는 Arm_Lib 내부에서 잡혀 print만 된다. 예외가 없다고 성공한 것은 아니다.
  그래서 호출 중 stdout/stderr 출력을 가로채서 오류 문구를 검사한다.
- Arm_serial_servo_read는 I2C 예외, 원시 word 0, 변환 각도 범위 밖이면 None을 반환한다.
- 같은 서보를 간격 없이 연속으로 읽으면 word 0이 되어 None이 된다 (2026-11-05 실측).
  10 ms 이상 간격이면 정상이었다. 그래서 읽기 사이에 최소 간격(read_gap_sec)을 둔다.
- Arm_serial_set_torque는 6개 서보 모두에 적용된다.
"""

import contextlib
import io
import math
import numbers
import time

SERVO_IDS = (1, 2, 3, 4, 5, 6)

# Arm_Lib 변환식에 정의된 API 각도 범위 (안전한 이동 범위가 아니다)
API_RANGE = {1: (0, 180), 2: (0, 180), 3: (0, 180), 4: (0, 180), 5: (0, 270), 6: (0, 180)}
# 원시값 범위 (Arm_Lib 변환식)
RAW_RANGE = {1: (900, 3100), 2: (900, 3100), 3: (900, 3100), 4: (900, 3100),
             5: (380, 3700), 6: (900, 3100)}
# Arm_Lib가 쓰기와 읽기 양쪽에서 180-angle로 뒤집는 서보
INVERTED = (2, 3, 4)

# Arm_Lib가 print하는 오류 문구 (소스에서 확인한 문자열의 공통 부분)
ARM_LIB_ERROR_MARKERS = ("error", "Error", "I2C", "范围", "must be")


class SafetyRejected(Exception):
    """안전 계층이 입력을 거부함. 하드웨어 쓰기는 호출되지 않았다."""


class ArmFault(Exception):
    """통신·피드백 이상. 시험을 중단하고 추가 이동 명령을 보내지 않아야 한다."""


def raw_to_unclamped_angle(servo_id, raw):
    """원시값을 Arm_Lib 변환식으로 각도로 바꾼다 (범위 검사 없음, 진단 표시용)."""
    lo, hi = RAW_RANGE[servo_id]
    api_lo, api_hi = API_RANGE[servo_id]
    angle = (api_hi - api_lo) * (raw - lo) / float(hi - lo)
    if servo_id in INVERTED:
        angle = 180 - angle
    return angle


def _is_plain_int(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


class SafeArm(object):
    """Arm_Device 래퍼.

    - motion_enabled가 False이면 이동·토크 명령을 보내지 않는다 (SafetyRejected).
    - move()는 서보 번호, 각도(정수, API 범위와 허용 범위 안), 이동 시간, 1회 이동량을 모두 검사한 뒤에만
      Arm_serial_servo_write를 호출한다.
    - 모든 호출의 Arm_Lib 출력을 가로채 기록하고, 오류 문구가 있으면 ArmFault를 낸다.
    """

    def __init__(self, device, cfg, log, motion_enabled=False, clock=time.time, sleep=time.sleep):
        self.clock = clock
        self.sleep = sleep
        self.dev = device
        self.cfg = cfg
        self.log = log
        self.motion_enabled = motion_enabled
        self.write_calls = 0      # 실제 Arm_serial_servo_write 호출 수
        self.torque_calls = 0     # 실제 Arm_serial_set_torque 호출 수
        self._last_read = 0.0
        self.last_output = ""     # 마지막 호출의 Arm_Lib 출력
        self.read_retry_events = 0

    # ---------- 내부 ----------
    def _call(self, label, fn, *args):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                result = fn(*args)
        except (IOError, OSError) as e:
            self.last_output = buf.getvalue().strip()
            raise ArmFault("{}: 통신 예외 {}: {}".format(label, type(e).__name__, e))
        out = buf.getvalue().strip()
        self.last_output = out
        if out:
            self.log.warning("[Arm_Lib 출력] %s: %s", label, out)
            if any(m in out for m in ARM_LIB_ERROR_MARKERS):
                raise ArmFault("{}: Arm_Lib 오류 출력 '{}'".format(label, out))
        return result

    def _wait_read_gap(self):
        gap = self.cfg["read_gap_sec"]
        dt = self.clock() - self._last_read
        if dt < gap:
            self.sleep(gap - dt)

    # ---------- 검증 ----------
    @staticmethod
    def validate_servo(servo_id):
        if not _is_plain_int(servo_id) or servo_id not in SERVO_IDS:
            raise SafetyRejected("잘못된 서보 번호: {!r} (1~6 정수만 허용)".format(servo_id))

    def validate_angle(self, servo_id, angle, allowed):
        self.validate_servo(servo_id)
        if not _is_plain_int(angle):
            if isinstance(angle, float) and (math.isnan(angle) or math.isinf(angle)):
                raise SafetyRejected("각도 {!r}: NaN/무한대".format(angle))
            raise SafetyRejected("각도 {!r}: 정수가 아님 (Arm_Lib int() 절삭을 피하려고 정수만 허용)".format(angle))
        api_lo, api_hi = API_RANGE[servo_id]
        if not api_lo <= angle <= api_hi:
            raise SafetyRejected("서보 {} 각도 {}: API 범위 {}~{} 밖".format(servo_id, angle, api_lo, api_hi))
        if allowed is None:
            raise SafetyRejected("서보 {}: 허용 이동 범위가 설정되지 않음".format(servo_id))
        lo, hi = allowed
        if not lo <= angle <= hi:
            raise SafetyRejected("서보 {} 각도 {}: 이번 시험 허용 범위 {}~{} 밖".format(servo_id, angle, lo, hi))

    def validate_time(self, time_ms):
        lo, hi = self.cfg["min_move_ms"], self.cfg["max_move_ms"]
        if not _is_plain_int(time_ms):
            raise SafetyRejected("이동 시간 {!r}: 정수 ms가 아님".format(time_ms))
        if not lo <= time_ms <= hi:
            raise SafetyRejected("이동 시간 {} ms: 허용 {}~{} ms 밖".format(time_ms, lo, hi))

    def validate_step(self, current, angle, time_ms):
        delta = abs(angle - current)
        if delta > self.cfg["max_step_deg"]:
            raise SafetyRejected("1회 이동량 {}도 > 최대 {}도".format(delta, self.cfg["max_step_deg"]))
        if delta > 0:
            speed = delta / (time_ms / 1000.0)
            if speed > self.cfg["max_speed_deg_per_s"] + 1e-9:
                raise SafetyRejected("속도 {:.1f}도/s > 최대 {}도/s".format(speed, self.cfg["max_speed_deg_per_s"]))

    # ---------- 읽기 (이동 명령 아님) ----------
    def read_raw(self, servo_id):
        """Arm_serial_servo_read와 같은 레지스터 순서(id+0x30 요청 후 word 읽기)로 원시값만 읽는다.

        위치 레지스터(0x11~0x16)나 토크 레지스터(0x1A)는 건드리지 않는다.
        """
        self.validate_servo(servo_id)
        self._wait_read_gap()
        try:
            self.dev.bus.write_byte_data(self.dev.addr, servo_id + 0x30, 0x0)
            self.sleep(0.003)
            word = self.dev.bus.read_word_data(self.dev.addr, servo_id + 0x30)
        except (IOError, OSError) as e:
            return {"ok": False, "raw": None, "note": "원시값 읽기 통신 예외: {}".format(e)}
        finally:
            self._last_read = self.clock()
        if word == 0:
            return {"ok": False, "raw": 0, "note": "원시 word 0: 확장보드가 서보 응답을 받지 못함"}
        raw = (word >> 8 & 0xff) | (word << 8 & 0xff00)
        lo, hi = RAW_RANGE[servo_id]
        unclamped = raw_to_unclamped_angle(servo_id, raw)
        if not lo <= raw <= hi:
            return {"ok": False, "raw": raw, "unclamped_angle": unclamped,
                    "note": "원시값 {}이 Arm_Lib 변환 범위 {}~{} 밖 (환산 {:.1f}도, 참고용이며 명령에 사용하지 않음)".format(
                        raw, lo, hi, unclamped)}
        return {"ok": True, "raw": raw, "unclamped_angle": unclamped, "note": "범위 안"}

    def read_angle(self, servo_id):
        """각도를 읽는다. read_retries번 모두 실패하면 원시값을 진단하고 ArmFault."""
        self.validate_servo(servo_id)
        retries = self.cfg["read_retries"]
        last = None
        for attempt in range(1, retries + 1):
            self._wait_read_gap()
            try:
                value = self._call("서보{} 읽기".format(servo_id), self.dev.Arm_serial_servo_read, servo_id)
            finally:
                self._last_read = self.clock()
            if value is not None:
                lo, hi = API_RANGE[servo_id]
                if not lo <= value <= hi:
                    raise ArmFault("서보 {} 피드백 {}도가 API 범위 밖".format(servo_id, value))
                if attempt > 1:
                    self.read_retry_events += 1
                    self.log.warning("서보 %d 읽기: %d번째 시도에서 성공 (앞선 시도 None)", servo_id, attempt)
                return int(value)
            last = "None 반환"
            if attempt < retries:
                self.sleep(self.cfg["read_retry_delay_sec"])
        diag = self.read_raw(servo_id)
        raise ArmFault("서보 {} 각도 읽기 실패 ({}회, {}). 원시값 진단: {}".format(
            servo_id, retries, last, diag["note"]))

    # ---------- 명령 (motion_enabled일 때만) ----------
    def move(self, servo_id, angle, time_ms, allowed, current):
        """검사를 모두 통과해야만 Arm_serial_servo_write를 호출한다."""
        self.validate_angle(servo_id, angle, allowed)
        self.validate_time(time_ms)
        if not _is_plain_int(current):
            raise SafetyRejected("현재 각도 {!r}를 알 수 없어 이동 거부".format(current))
        self.validate_step(current, angle, time_ms)
        if not self.motion_enabled:
            raise SafetyRejected("이동 명령 비활성 상태 (dry-run/검증 모드)")
        self.log.info("[쓰기] 서보 %d -> %d도, %d ms", servo_id, angle, time_ms)
        self.write_calls += 1
        self._call("서보{} 쓰기".format(servo_id), self.dev.Arm_serial_servo_write, servo_id, angle, time_ms)

    def set_torque(self, on):
        if not self.motion_enabled:
            raise SafetyRejected("토크 명령 비활성 상태 (dry-run/검증 모드)")
        self.log.warning("[토크] %s 명령 (6개 서보 전체에 적용)", "켜기" if on else "해제")
        self.torque_calls += 1
        self._call("토크 {}".format("켜기" if on else "해제"), self.dev.Arm_serial_set_torque, 1 if on else 0)
