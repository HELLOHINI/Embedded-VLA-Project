"""MuJoCo scene and camera feeds in a single GLFW window."""
import re
from threading import Event, Thread

import cv2
import glfw
import mujoco
import numpy as np

from scene_objects import BOXES, DEFECT_TYPES, OBJECT_POSITIONS
from vision import CAMERA_HEIGHT, CAMERA_WIDTH, AmbiguousTarget, TargetWithoutDepth


def parse_command(text):
    text = " ".join(text.casefold().split()).rstrip(".")
    if text in ("put down", "auto sort", "look"):
        return text
    move = re.fullmatch(r"move to (\w+) box", text)
    if move:
        box = move[1]
        if box not in BOXES:
            raise ValueError("Choose blue box or red box.")
        return ("sort", None, box)
    pick = re.fullmatch(r"pick ([\w ]+?)(?: and move to (\w+) box)?", text)
    if pick:
        name = "_".join(pick[1].split())
        box = pick[2]
        if name not in OBJECT_POSITIONS and name not in DEFECT_TYPES:
            raise ValueError("Use an object name shown above.")
        if box is None:
            return f"pick {name}"
        if box not in BOXES:
            raise ValueError("Choose blue box or red box.")
        return ("sort", name, box)
    raise ValueError("Use pick, put down, move to a box, auto sort, or look.")


class LiveCamera:
    def __init__(self, source):
        self.frame = None
        self.status = "Connecting"
        self.stop = Event()
        Thread(target=self._read, args=(source,), daemon=True).start()

    def _read(self, source):
        cap = cv2.VideoCapture()
        try:
            if source.isdecimal():
                opened = cap.open(int(source))
            else:
                opened = cap.open(source, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000,
                ])
            if not opened:
                self.status = "Could not open camera"
                return
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.frame = None
                    self.status = "Camera feed ended"
                    return
                self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        except cv2.error:
            self.frame = None
            self.status = "Camera capture failed"
        finally:
            cap.release()


class SimulationWindow:
    object_buttons = tuple(OBJECT_POSITIONS)
    manual_scene_targets = False
    show_pick_place_buttons = True
    auto_sort_label = "L2 Auto sort"

    def __init__(self, model, data, live_source, commands=None, detector=None):
        self.model, self.data, self.live_source = model, data, live_source
        self.sheet_homography = None
        self.look_camera_pose = None
        self.window = None
        self.context = None
        self.renderer = None
        self.live = None
        self.detector = detector
        self.wrist_frame = None
        self.measured_target = None
        self.next_frame_time = 0.0
        self.commands = commands
        self.remaining = set()
        self.available = set()
        self.selected = None
        self.sort_target = None
        self.held = None
        self.busy = False
        self.buttons = []
        self.command_bounds = None
        self.command_text = ""
        self.command_focused = False
        self.command_error = ""

    def __enter__(self):
        if not glfw.init():
            raise RuntimeError("MuJoCo 창을 열 수 없습니다. 그래픽 데스크톱에서 실행하세요.")
        try:
            self.window = glfw.create_window(1160, 720, "DoFBot MuJoCo", None, None)
            if not self.window:
                raise RuntimeError("MuJoCo OpenGL 창을 만들 수 없습니다.")
            glfw.set_window_size_limits(self.window, 920, 560, glfw.DONT_CARE, glfw.DONT_CARE)
            glfw.make_context_current(self.window)
            glfw.swap_interval(1)
            self.context = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)
            self.scene = mujoco.MjvScene(self.model, maxgeom=1000)
            self.options = mujoco.MjvOption()
            self.perturb = mujoco.MjvPerturb()
            self.camera = mujoco.MjvCamera()
            self.camera.lookat[:] = [0.07, 0, 0.17]
            self.camera.distance = 1.03
            self.camera.azimuth, self.camera.elevation = 158, -32
            self.cursor = glfw.get_cursor_pos(self.window)
            glfw.set_cursor_pos_callback(self.window, self._drag)
            glfw.set_scroll_callback(self.window, self._scroll)
            glfw.set_mouse_button_callback(self.window, self._click)
            glfw.set_char_callback(self.window, self._command_char)
            glfw.set_key_callback(self.window, self._command_key)
            self.renderer = mujoco.Renderer(self.model, CAMERA_HEIGHT, CAMERA_WIDTH)
            if self.live_source is not None:
                self.live = LiveCamera(self.live_source)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self.detector is not None:
            self.detector.close()
        if self.live is not None:
            self.live.stop.set()
        if self.renderer is not None:
            self.renderer.close()
        if self.window is not None:
            glfw.make_context_current(self.window)
            if self.context is not None:
                self.context.free()
            glfw.destroy_window(self.window)
        glfw.terminate()

    def is_running(self):
        glfw.poll_events()
        return not glfw.window_should_close(self.window)

    def _drag(self, window, x, y):
        px, py = self.cursor
        self.cursor = (x, y)
        width, height = glfw.get_window_size(window)
        if height == 0 or x > width * 0.60:
            return
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        mujoco.mjv_moveCamera(self.model, action, (x - px) / height, (y - py) / height,
                              self.scene, self.camera)

    def _scroll(self, window, _x, y):
        width, _ = glfw.get_window_size(window)
        if self.cursor[0] >= width * .60:
            return
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.08 * y,
                              self.scene, self.camera)

    def set_controls(self, available, held, busy):
        self.remaining = set(available)
        self.held, self.busy = held, busy

    def _update_available(self, targets):
        self.available = {
            name for name in self.remaining
            if self.manual_scene_targets or len(targets.get(name, ())) == 1
        }
        if self.selected not in self.available:
            self.selected = None

    def set_sort_target(self, name):
        self.sort_target = name

    def _click(self, window, button, action, _mods):
        if button != glfw.MOUSE_BUTTON_LEFT or action != glfw.PRESS or self.commands is None:
            return
        width, height = glfw.get_window_size(window)
        fb_width, fb_height = glfw.get_framebuffer_size(window)
        if not width or not height:
            return
        x, y = glfw.get_cursor_pos(window)
        x, y = x * fb_width / width, y * fb_height / height
        self.command_focused = False
        if self.command_bounds is not None:
            left, top, right, bottom = self.command_bounds
            if left <= x < right and top <= y < bottom:
                self.command_focused = True
                return
        for left, top, right, bottom, kind, key, enabled in self.buttons:
            if enabled and left <= x < right and top <= y < bottom:
                if key == "quit":
                    self.commands.put(None)
                    return
                if self.busy and key != "reset":
                    return
                if kind == "object":
                    self.selected = None if self.selected == key else key
                elif kind == "box":
                    target = self.held or self.selected
                    if target:
                        self.commands.put(("sort", target, key))
                        self.selected = None
                        self.busy = True
                elif key == "pick":
                    if self.held is None and self.selected in self.available:
                        self.commands.put(f"pick {self.selected}")
                        self.selected = None
                        self.busy = True
                elif key == "put down":
                    if self.held is not None:
                        self.commands.put(key)
                        self.busy = True
                elif key == "auto sort":
                    self.commands.put(key)
                    self.selected = None
                    self.busy = True
                else:
                    self.commands.put(key)
                break

    def _command_char(self, _window, codepoint):
        if self.command_focused and 32 <= codepoint < 127 and len(self.command_text) < 160:
            self.command_text += chr(codepoint)
            self.command_error = ""

    def _command_key(self, window, key, _scancode, action, mods):
        if not self.command_focused or action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key == glfw.KEY_BACKSPACE:
            self.command_text = self.command_text[:-1]
            self.command_error = ""
        elif key == glfw.KEY_ESCAPE:
            self.command_focused = False
        elif action == glfw.PRESS and key == glfw.KEY_V and mods & (glfw.MOD_CONTROL | glfw.MOD_SUPER):
            clipboard = glfw.get_clipboard_string(window)
            if isinstance(clipboard, bytes):
                clipboard = clipboard.decode("utf-8", errors="replace")
            if clipboard:
                pasted = " ".join(clipboard.split())
                self.command_text = (self.command_text + "".join(c for c in pasted if c.isascii()))[:160]
                self.command_error = ""
        elif action == glfw.PRESS and key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            if not self.command_text.strip() or self.commands is None:
                return
            if self.busy:
                self.command_error = "Wait for the current action."
                return
            try:
                command = parse_command(self.command_text)
            except ValueError as error:
                self.command_error = str(error)
                return
            self.commands.put(command)
            self.selected = None
            self.busy = True
            self.command_text = ""
            self.command_error = ""

    def _read_wrist(self):
        self.renderer.update_scene(self.data, camera="wrist")
        self.wrist_frame = self.renderer.render()[..., :3]
        self.next_frame_time = self.data.time + 0.08
        return self.wrist_frame

    def invalidate_wrist_frame(self):
        self.wrist_frame = None
        self.measured_target = None
        if self.detector is not None:
            self.detector.invalidate()

    def _capture_rgbd(self):
        rgb = self._read_wrist().copy()
        self.renderer.enable_depth_rendering()
        try:
            depth = self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()
        camera = self.data.camera("wrist")
        paper = self.model.geom("paper")
        homography = None
        if self.look_camera_pose is not None and np.allclose(
                np.r_[camera.xpos, camera.xmat], self.look_camera_pose, rtol=0, atol=1e-7):
            homography = self.sheet_homography
        return (rgb, depth, camera.xpos.copy(), camera.xmat.copy(),
                float(self.model.camera("wrist").fovy[0]), paper.pos.copy(), paper.size.copy(), homography)

    def capture_observations(self, name=None):
        if self.detector is None:
            raise ValueError("카메라로 집으려면 YOLO를 켜고 실행하세요.")
        frame = self._capture_rgbd()
        try:
            _, result = self.detector.pool.submit(
                self.detector.infer_on_mat, *frame, target=name).result()
        except Exception as error:
            raise ValueError(f"카메라 추론 실패: {error}") from error
        return result

    def observe_target(self, name):
        self.measured_target = None
        result = self.capture_observations(name)
        matches = result["mat_targets"].get(name, ())
        if len(matches) > 1:
            raise AmbiguousTarget(f"{name}: 작업지에 떨어진 검출 후보가 여러 개 있습니다.")
        if not matches:
            if any(box["name"] == name for box in result["boxes"]):
                raise TargetWithoutDepth(f"{name}: YOLO는 검출했지만 작업지 위의 집기 좌표를 얻지 못했습니다.")
            return None
        self.measured_target = name, matches[0].center
        return result["mat_targets"]

    def _draw_feed(self, rect, frame, title, status=""):
        mujoco.mjr_rectangle(rect, 0.08, 0.09, 0.10, 1)
        if frame is not None and rect.width > 0 and rect.height > 30:
            scale = min(rect.width / frame.shape[1], (rect.height - 28) / frame.shape[0])
            width, height = max(1, int(frame.shape[1] * scale)), max(1, int(frame.shape[0] * scale))
            rgb = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            image_rect = mujoco.MjrRect(rect.left + (rect.width - width) // 2,
                                        rect.bottom + (rect.height - 28 - height) // 2, width, height)
            mujoco.mjr_drawPixels(np.ascontiguousarray(rgb[::-1]).reshape(-1), None, image_rect, self.context)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           rect, title, status, self.context)

    def _draw_joint_angles(self, rect, joint_angles):
        mujoco.mjr_rectangle(rect, 0.12, 0.14, 0.16, 1)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           rect, "Joint angles (deg)", "", self.context)
        column_width = rect.width // 3
        for column, angles in enumerate(np.rad2deg(joint_angles).reshape(2, 3).T):
            column_rect = mujoco.MjrRect(rect.left + column * column_width, rect.bottom,
                                        column_width, rect.height - 24)
            labels = "\n".join(f"J{joint} {value:+.1f}" for joint, value in
                               zip((column + 1, column + 4), angles))
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               column_rect, labels, "", self.context)

    def _draw_object_position(self, viewport):
        if self.measured_target is None or viewport.width < 280:
            return
        name, measured = self.measured_target
        x, y, z = measured * 1000
        panel = np.full((68, 260, 3), (24, 29, 35), dtype=np.uint8)
        cv2.putText(panel, name, (10, 18), cv2.FONT_HERSHEY_SIMPLEX,
                    .51, (242, 245, 249), 1, cv2.LINE_AA)
        cv2.putText(panel, "Camera XY / surface Z | mm", (10, 37), cv2.FONT_HERSHEY_SIMPLEX,
                    .43, (160, 173, 188), 1, cv2.LINE_AA)
        cv2.putText(panel, f"X {x:+.1f}   Y {y:+.1f}   Z {z:+.1f}", (10, 57),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (242, 245, 249), 1, cv2.LINE_AA)
        height, width = panel.shape[:2]
        rect = mujoco.MjrRect(viewport.left + viewport.width - width - 12,
                              viewport.bottom + 12, width, height)
        mujoco.mjr_drawPixels(np.ascontiguousarray(panel[::-1]).reshape(-1), None, rect, self.context)

    def _draw_detections(self, viewport, detections, targets, status):
        classes = {}
        for detection in detections:
            name = detection["name"]
            count, confidence = classes.get(name, (0, 0.))
            classes[name] = count + 1, max(confidence, detection["confidence"])
        rows = [f"{name} x{count} {confidence:.0%} | "
                + {0: "no XY", 1: "XY ready"}.get(len(targets.get(name, ())), "ambiguous")
                for name, (count, confidence) in classes.items()]
        if not rows:
            rows = [status]
        panel = np.full((32 + 20 * len(rows), 250, 3), (24, 29, 35), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(panel, f"YOLO detections ({len(detections)})", (10, 19), font, .49,
                    (242, 245, 249), 1, cv2.LINE_AA)
        for index, row in enumerate(rows):
            cv2.putText(panel, row, (10, 39 + 20 * index), font, .45,
                        (141, 222, 176) if classes else (160, 173, 188), 1, cv2.LINE_AA)
        height, width = panel.shape[:2]
        rect = mujoco.MjrRect(viewport.left + 12, viewport.bottom + 12, width, height)
        mujoco.mjr_drawPixels(np.ascontiguousarray(panel[::-1]).reshape(-1), None, rect, self.context)

    def _draw_controls(self, left, width, height, window_height):
        self.buttons.clear()
        panel = np.full((height, width, 3), (24, 29, 35), dtype=np.uint8)
        radius = max(8, width // 44)
        object_rows = (len(self.object_buttons) + 1) // 2
        action_rows = 4 if self.show_pick_place_buttons else 3
        row_height = min((height - 95) // (object_rows + action_rows), max(25, width // 11))
        button_width = (width - 3 * radius) // 2

        def button(index, text, kind, key, enabled, color=(57, 68, 82)):
            col, row = index % 2, index // 2
            x = radius + col * (button_width + radius)
            y = 31 + row * row_height
            x2, y2 = x + button_width, y + row_height - 4
            fill = color if enabled else (38, 44, 52)
            cv2.rectangle(panel, (x, y), (x2 - 1, y2 - 1), fill, -1)
            scale = min(.62, (button_width - 14) /
                        max(1, cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]))
            cv2.putText(panel, text, (x + 7, y + (row_height + 8) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (242, 245, 249) if enabled else (137, 146, 156), 1, cv2.LINE_AA)
            self.buttons.append((left + x, window_height - height + y, left + x2,
                                 window_height - height + y2, kind, key, enabled))

        selection = self.held or self.selected
        if self.busy:
            label = "Working..."
        elif self.held:
            label = f"Holding {self.held}"
        else:
            label = f"Selected {selection}" if selection else (
                ("Select an object" if self.manual_scene_targets else "Select a detected object")
                if self.available else "No confirmed target")
        cv2.putText(panel, label, (radius, 20), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    (233, 240, 249), 1, cv2.LINE_AA)
        for index, name in enumerate(self.object_buttons):
            button(index, name, "object", name,
                   name in self.available and not self.busy and self.held is None,
                   (41, 103, 126) if name == self.selected else (57, 68, 82))
        row = 2 * object_rows
        for index, (key, (name, _, color)) in enumerate(BOXES.items()):
            button(row + index, name, "box", key, bool(selection) and not self.busy,
                   tuple(int(180 * value + 20) for value in color))
        row += 2
        if self.show_pick_place_buttons:
            button(row, "Pick", "command", "pick",
                   self.selected in self.available and self.held is None and not self.busy)
            button(row + 1, "Put down", "command", "put down",
                   self.held is not None and not self.busy)
            row += 2
        button(row, "LOOK", "command", "look", not self.busy and self.held is None)
        button(row + 1, "Reset", "command", "reset", True)
        button(row + 2, "Quit", "command", "quit", True, (111, 59, 64))
        button(row + 3, self.auto_sort_label, "command", "auto sort",
               bool(self.held or ((self.manual_scene_targets or self.detector is not None) and self.remaining))
               and not self.busy, (41, 103, 126))
        self._draw_command_input(panel, left, window_height, radius)
        rect = mujoco.MjrRect(left, 0, width, height)
        mujoco.mjr_drawPixels(np.ascontiguousarray(panel[::-1]).reshape(-1), None, rect, self.context)

    def _draw_command_input(self, panel, left, window_height, inset):
        self.command_bounds = None
        if self.commands is None:
            return
        height, width = panel.shape[:2]
        top, bottom = height - 54, height - 24
        right = width - inset
        self.command_bounds = (left + inset, window_height - height + top,
                               left + right, window_height - height + bottom)
        cv2.rectangle(panel, (inset, top), (right - 1, bottom - 1), (17, 21, 26), -1)
        border = (79, 166, 187) if self.command_focused else (77, 89, 103)
        cv2.rectangle(panel, (inset, top), (right - 1, bottom - 1), border, 1)
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, .48
        content = self.command_text or "Type a command"
        caret = "|" if self.command_text and self.command_focused else ""
        while cv2.getTextSize(content + caret, font, scale, 1)[0][0] > right - inset - 16:
            content = content[1:]
        cv2.putText(panel, content + caret, (inset + 8, top + 20), font, scale,
                    (238, 244, 250) if self.command_text else (157, 168, 180), 1, cv2.LINE_AA)
        help_text = self.command_error or "Enter to run"
        cv2.putText(panel, help_text, (inset, height - 8), font, .43,
                    (247, 154, 149) if self.command_error else (163, 175, 188), 1, cv2.LINE_AA)

    def draw(self, status, joint_angles):
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        if self.wrist_frame is None or self.data.time >= self.next_frame_time:
            self._read_wrist()
        wrist_preview = self.wrist_frame
        detections = []
        targets = {}
        detection_status = "Waiting for a frame"
        if self.detector is not None:
            self.detector.update(self._capture_rgbd)
            annotated = self.detector.display()
            if annotated is not None:
                wrist_preview = annotated
                detections = self.detector.result["boxes"]
                targets = self.detector.result["mat_targets"]
                detection_status = "No objects detected"
            elif self.detector.error:
                detection_status = "YOLO error (see terminal)"
        self._update_available(targets)
        glfw.make_context_current(self.window)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)
        scene_width = int(width * 0.60)
        main = mujoco.MjrRect(0, 0, scene_width, height)
        mujoco.mjv_updateScene(self.model, self.data, self.options, self.perturb,
                               self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(main, self.scene, self.context)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                           main, status, "", self.context)
        self._draw_object_position(main)
        if self.detector is not None:
            self._draw_detections(main, detections, targets, detection_status)
        self._draw_sidebar(scene_width, width, height, wrist_preview, joint_angles)
        glfw.swap_buffers(self.window)

    def _draw_sidebar(self, scene_width, width, height, wrist_preview, joint_angles):
        sidebar_width = width - scene_width
        control_height = min(410, max(304, int(height * .51)))
        footer_height = control_height + 94
        camera_height = height - footer_height
        pane_height = camera_height // 2 if self.live else camera_height
        self._draw_feed(mujoco.MjrRect(scene_width, height - pane_height, sidebar_width, pane_height),
                        wrist_preview, "MuJoCo wrist camera")
        if self.live:
            self._draw_feed(mujoco.MjrRect(scene_width, footer_height, sidebar_width,
                                           camera_height - pane_height),
                            self.live.frame, "Real DoFBot camera",
                            self.live.status if self.live.frame is None else "")
        self._draw_joint_angles(mujoco.MjrRect(scene_width, control_height, sidebar_width, 94),
                                joint_angles)
        self._draw_controls(scene_width, sidebar_width, control_height, height)
