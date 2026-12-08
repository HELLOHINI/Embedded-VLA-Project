"""Text and result indicators for the button-free MuJoCo command panel."""
from collections import deque
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=8)
def _font(size, bold=False):
    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    noto = Path("/usr/share/fonts/opentype/noto")
    for path in (
        windows / ("malgunbd.ttf" if bold else "malgun.ttf"),
        noto / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"),
        Path("DejaVuSans.ttf"),
    ):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            pass
    return ImageFont.load_default()


def _fit(draw, text, font, width, row_limit):
    """Wrap Korean and English by pixel width, keeping explicit line breaks."""
    rows = []
    for paragraph in text.splitlines():
        line = ""
        for char in paragraph:
            if line and draw.textlength(line + char, font=font) > width:
                rows.append(line.rstrip())
                line = char.lstrip()
            else:
                line += char
        rows.append(line)
    if len(rows) > row_limit:
        rows = rows[:row_limit]
        while rows[-1] and draw.textlength(rows[-1] + "…", font=font) > width:
            rows[-1] = rows[-1][:-1]
        rows[-1] += "…"
    return rows


class CommandPanel:
    def __init__(self):
        self.submitted = ""
        self.robot_command = ""
        self.execution_log = deque(maxlen=40)
        self.results = {"pick": None, "sort": None}

    def begin(self, text):
        self.submitted = text
        self.robot_command = ""
        self.results = {"pick": None, "sort": None}

    def report(self, stage, success):
        # A later success in automatic sorting cannot erase an earlier failure.
        previous = self.results[stage]
        self.results[stage] = bool(success) if previous is None else previous and bool(success)

    def add_log(self, message):
        if message and (not self.execution_log or self.execution_log[-1] != message):
            self.execution_log.append(message)

    @staticmethod
    def microphone_bounds(width):
        return (width - 113, 103, width - 15, 143)

    def draw(self, width, height, angles, draft, focused, status, *, voice_state="idle"):
        bg = "#141a21"
        muted, text = "#9cabbc", "#e6edf6"
        accent = "#8fd1ff"
        image = Image.new("RGB", (width, height), bg)
        paint = ImageDraw.Draw(image)
        label, body, strong = _font(12, True), _font(14), _font(14, True)
        pad = 15
        inner = width - 2 * pad

        def caption(value, y):
            paint.text((pad, y), value, fill=muted, font=label)

        def paragraph(value, y, limit, color=text):
            for row, line in enumerate(_fit(paint, value, body, inner, limit)):
                paint.text((pad, y + 18 * row), line, fill=color, font=body)

        caption("관절 각도 (°)", 12)
        column = inner // 3
        for i, angle in enumerate(np.rad2deg(angles), 1):
            col, row = (i - 1) % 3, (i - 1) // 3
            x0, y0 = pad + col * column, 32 + row * 22
            paint.text((x0, y0), f"J{i}", fill=muted, font=body)
            paint.text((x0 + 26, y0), f"{angle:+.1f}", fill=text, font=strong)

        caption("명령 입력", 82)
        mic = self.microphone_bounds(width)
        bounds = (pad, 103, mic[0] - 8, 143)
        paint.rounded_rectangle(bounds, radius=5, fill="#0d141d",
                                outline="#6aadd7" if focused else "#3a5267")
        field = draft or "마이크 또는 텍스트 입력 · Enter로 전송"
        for row, line in enumerate(_fit(paint, field, body, bounds[2] - bounds[0] - 16, 2)):
            paint.text((pad + 8, 104 + 17 * row), line, fill=text if draft else muted, font=body)

        mic_text, mic_fill = {
            "idle": ("마이크", "#23445b"),
            "recording": ("녹음 완료", "#8a3442"),
            "processing": ("변환 중", "#314052"),
        }[voice_state]
        paint.rounded_rectangle(mic, radius=5, fill=mic_fill)
        paint.text(((mic[0] + mic[2]) // 2, 123), mic_text, fill=text,
                   font=strong, anchor="mm")

        caption("입력된 명령어", 148)
        paragraph(self.submitted or "—", 169, 2)
        caption("변환된 로봇 명령", 209)
        commands = _fit(paint, self.robot_command or "—", body, inner, 4)
        for row, line in enumerate(commands):
            paint.text((pad, 229 + 16 * row), line, fill=accent, font=body)

        results_top = height - 42
        log_top = 240 + 16 * len(commands)
        caption("실행 로그", log_top)
        log_rows = max(1, (results_top - log_top - 21) // 17)
        history = list(self.execution_log) or ([status] if status else ["—"])
        rows = []
        for event in history:
            rows.extend(_fit(paint, event, body, inner, min(3, log_rows)))
        for row, line in enumerate(rows[-log_rows:]):
            paint.text((pad, log_top + 19 + row * 17), line, fill=text, font=body)

        paint.line((pad, results_top, width - pad, results_top), fill="#33404e")
        for col, (stage, name) in enumerate((("pick", "파지"), ("sort", "분류"))):
            done = self.results[stage]
            color, value = {
                None: ("#708092", "대기"),
                True: ("#50d894", "성공"),
                False: ("#fc7778", "실패"),
            }[done]
            x0, y0 = pad + inner * col // 2, results_top + 19
            paint.ellipse((x0, y0 - 5, x0 + 11, y0 + 6), fill=color)
            paint.text((x0 + 20, y0 - 9), f"{name}  {value}", fill=text, font=strong)
        return np.asarray(image), bounds
