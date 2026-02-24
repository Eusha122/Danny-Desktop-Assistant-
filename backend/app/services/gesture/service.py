from __future__ import annotations

import ctypes
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


@dataclass
class GestureStatus:
    running: bool
    enabled: bool
    runtime_ready: bool
    last_action: str | None = None
    last_error: str | None = None


class _LegacyHand:
    def __init__(self, landmarks: list[object]) -> None:
        self.landmark = landmarks


class _LegacyResult:
    def __init__(self, hands: list[_LegacyHand]) -> None:
        self.multi_hand_landmarks = hands


class _TasksHandsAdapter:
    def __init__(self, mp_module: object, landmarker: object) -> None:
        self._mp = mp_module
        self._landmarker = landmarker

    def process(self, rgb_frame: object) -> _LegacyResult:
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=rgb_frame,
        )
        detected = self._landmarker.detect(image)
        hands: list[_LegacyHand] = []
        for hand_landmarks in (detected.hand_landmarks or []):
            points = []
            for point in hand_landmarks:
                points.append(point)
            hands.append(_LegacyHand(points))
        return _LegacyResult(hands)

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass


class GestureService:
    def __init__(self, model_path: Path) -> None:
        self._model_path = model_path
        self._running = False
        self._enabled = False
        self._runtime_ready = False
        self._last_action: str | None = None
        self._last_error: str | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._camera_index = 0
        self._tasks_model_url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        )
        self._tasks_model_path = (
            self._model_path
            if self._model_path.suffix.lower() == ".task"
            else self._model_path.parent / "hand_landmarker.task"
        )
        self._last_volume_at = 0.0
        self._last_onehand_volume_at = 0.0
        self._last_click_at = 0.0
        self._prev_index_y: float | None = None
        self._prev_pinch_distance: float | None = None
        self._prev_two_hands_center_x: float | None = None
        self._volume_swipe_accumulator = 0.0
        self._onehand_volume_accumulator = 0.0
        self._smooth_cursor_x: float | None = None
        self._smooth_cursor_y: float | None = None
        self._pinch_active = False
        self._dragging = False
        self._cursor_sensitivity_x = 1.45
        self._cursor_sensitivity_y = 1.25
        self._cursor_deadzone_px = 2.0

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def model_exists(self) -> bool:
        return self._model_path.exists()

    @property
    def runtime_ready(self) -> bool:
        with self._lock:
            return self._runtime_ready

    @property
    def last_action(self) -> str | None:
        with self._lock:
            return self._last_action

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def status(self) -> GestureStatus:
        with self._lock:
            return GestureStatus(
                running=self._running,
                enabled=self._enabled,
                runtime_ready=self._runtime_ready,
                last_action=self._last_action,
                last_error=self._last_error,
            )

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._enabled = False
            self._runtime_ready = False
            self._stop_event.set()
            thread = self._thread
        self._release_drag_if_needed()
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        with self._lock:
            self._thread = None

    def enable(self) -> None:
        with self._lock:
            self._enabled = True
            self._runtime_ready = False
            self._last_error = None
            self._last_action = "Initializing gesture runtime."

    def disable(self) -> None:
        with self._lock:
            self._enabled = False
        self._release_drag_if_needed()

    def process_gesture(self, motion: str) -> str:
        if not self.enabled:
            return "Gesture processing is disabled."
        normalized = " ".join((motion or "").lower().split())
        if not normalized:
            return "Gesture motion is empty."

        if normalized in {"scroll", "scroll down", "swipe down"}:
            if self._scroll_global("down", steps=2):
                return "Scrolled down."
            return "Scroll action failed."
        if normalized in {"scroll up", "swipe up"}:
            if self._scroll_global("up", steps=2):
                return "Scrolled up."
            return "Scroll action failed."
        if normalized in {"volume up", "increase volume"}:
            if self._press_volume_key(up=True):
                return "Increased volume."
            return "Volume action failed."
        if normalized in {"volume down", "decrease volume"}:
            if self._press_volume_key(up=False):
                return "Decreased volume."
            return "Volume action failed."
        if normalized in {"pointer", "mouse"}:
            return "Pointer control is active while gesture mode is enabled."
        return f"Unsupported gesture motion: {motion}"

    def _run_loop(self) -> None:
        camera = None
        cv2 = None
        hands = None
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    running = self._running
                    enabled = self._enabled
                if not running:
                    break
                if not enabled:
                    time.sleep(0.08)
                    continue

                if cv2 is None or hands is None:
                    ok, cv2, hands, error = self._create_tracker()
                    if not ok:
                        self._set_runtime(False, error=error)
                        time.sleep(1.0)
                        continue
                    self._set_runtime(True, error=None)

                if camera is None:
                    camera = self._open_camera(cv2)
                    if camera is None:
                        self._set_runtime(False, error="Could not open camera.")
                        time.sleep(0.8)
                        continue

                ok, frame = camera.read()
                if not ok:
                    self._set_runtime(False, error="Camera frame read failed.")
                    time.sleep(0.03)
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                if not result.multi_hand_landmarks:
                    self._release_drag_if_needed()
                    self._prev_index_y = None
                    self._prev_pinch_distance = None
                    self._prev_two_hands_center_x = None
                    self._onehand_volume_accumulator = 0.0
                    time.sleep(0.01)
                    continue

                all_hands = result.multi_hand_landmarks
                if len(all_hands) >= 2 and self._handle_two_hand_volume_mode(all_hands):
                    self._release_drag_if_needed()
                    self._prev_index_y = None
                    self._prev_pinch_distance = None
                    self._onehand_volume_accumulator = 0.0
                    time.sleep(0.008)
                    continue

                self._prev_two_hands_center_x = None
                self._volume_swipe_accumulator = 0.0
                landmarks = all_hands[0].landmark
                index_tip = landmarks[8]
                thumb_tip = landmarks[4]
                self._set_action("Hand detected.")

                self._move_cursor(index_tip.x, index_tip.y)
                self._detect_vertical_volume_from_motion(index_tip.y)
                self._detect_pinch_click_and_drag(
                    thumb_tip.x,
                    thumb_tip.y,
                    index_tip.x,
                    index_tip.y,
                )
                time.sleep(0.008)
        except Exception as exc:
            self._set_runtime(False, error=f"Gesture loop error: {exc}")
        finally:
            if camera is not None:
                try:
                    camera.release()
                except Exception:
                    pass
            if hands is not None:
                try:
                    hands.close()
                except Exception:
                    pass
            self._set_runtime(False)

    def _create_tracker(self) -> tuple[bool, object | None, object | None, str | None]:
        try:
            import cv2  # type: ignore
            import mediapipe as mp  # type: ignore
        except Exception:
            return (
                False,
                None,
                None,
                "Gesture dependencies missing. Install from requirements.voice.txt.",
            )
        try:
            # Old API path (classic MediaPipe).
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    model_complexity=0,
                    min_detection_confidence=0.55,
                    min_tracking_confidence=0.55,
                )
                return True, cv2, hands, None

            # New API path (MediaPipe Tasks-only package).
            model_path = self._ensure_tasks_model()
            if model_path is None:
                return (
                    False,
                    None,
                    None,
                    "Could not prepare hand_landmarker.task model.",
                )
            vision = mp.tasks.vision
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.55,
                min_hand_presence_confidence=0.55,
                min_tracking_confidence=0.55,
            )
            landmarker = vision.HandLandmarker.create_from_options(options)
            hands = _TasksHandsAdapter(mp_module=mp, landmarker=landmarker)
            return True, cv2, hands, None
        except Exception as exc:
            return False, None, None, f"Could not initialize hand tracker: {exc}"

    def _ensure_tasks_model(self) -> Path | None:
        target = self._tasks_model_path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            return None
        if target.exists() and target.stat().st_size > 100000:
            return target
        try:
            with urlopen(self._tasks_model_url, timeout=25) as response:
                payload = response.read()
        except (TimeoutError, URLError):
            return None
        except Exception:
            return None
        if len(payload) < 100000:
            return None
        try:
            target.write_bytes(payload)
        except Exception:
            return None
        return target

    @staticmethod
    def _open_camera(cv2: object) -> object | None:
        try:
            cap_dshow = getattr(cv2, "CAP_DSHOW", None)
            if cap_dshow is not None and sys.platform == "win32":
                camera = cv2.VideoCapture(0, cap_dshow)
            else:
                camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                camera.release()
                return None
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return camera
        except Exception:
            return None

    def _move_cursor(self, norm_x: float, norm_y: float) -> None:
        if sys.platform != "win32":
            return
        try:
            user32 = ctypes.windll.user32
            width = int(user32.GetSystemMetrics(0))
            height = int(user32.GetSystemMetrics(1))
            adj_x = 0.5 + (norm_x - 0.5) * self._cursor_sensitivity_x
            adj_y = 0.5 + (norm_y - 0.5) * self._cursor_sensitivity_y
            adj_x = max(0.0, min(1.0, adj_x))
            adj_y = max(0.0, min(1.0, adj_y))
            target_x = max(0, min(width - 1, int(adj_x * width)))
            target_y = max(0, min(height - 1, int(adj_y * height)))

            if self._smooth_cursor_x is None or self._smooth_cursor_y is None:
                self._smooth_cursor_x = float(target_x)
                self._smooth_cursor_y = float(target_y)
            else:
                dx = target_x - self._smooth_cursor_x
                dy = target_y - self._smooth_cursor_y
                distance = math.hypot(dx, dy)
                if distance < self._cursor_deadzone_px:
                    return
                alpha = 0.24 if distance < 40 else 0.38
                self._smooth_cursor_x = (
                    self._smooth_cursor_x + (target_x - self._smooth_cursor_x) * alpha
                )
                self._smooth_cursor_y = (
                    self._smooth_cursor_y + (target_y - self._smooth_cursor_y) * alpha
                )

            user32.SetCursorPos(int(self._smooth_cursor_x), int(self._smooth_cursor_y))
        except Exception:
            pass

    def _detect_vertical_volume_from_motion(self, index_y: float) -> None:
        if self._pinch_active:
            return
        now = time.monotonic()
        if self._prev_index_y is None:
            self._prev_index_y = index_y
            return
        delta = index_y - self._prev_index_y
        self._prev_index_y = index_y
        self._onehand_volume_accumulator += delta
        if now - self._last_onehand_volume_at < 0.03:
            return
        unit = 0.010
        steps = int(abs(self._onehand_volume_accumulator) / unit)
        if steps <= 0:
            return
        steps = max(1, min(10, steps))
        # On camera coordinates, moving hand up means Y decreases.
        volume_up = self._onehand_volume_accumulator < 0
        for _ in range(steps):
            self._press_volume_key(up=volume_up)
        consumed = unit * steps
        if volume_up:
            self._onehand_volume_accumulator = min(
                0.0, self._onehand_volume_accumulator + consumed
            )
        else:
            self._onehand_volume_accumulator = max(
                0.0, self._onehand_volume_accumulator - consumed
            )
        self._last_onehand_volume_at = now
        self._set_action(
            f"One-hand volume {'up' if volume_up else 'down'} ({steps} step(s))."
        )

    def _detect_pinch_click_and_drag(
        self,
        thumb_x: float,
        thumb_y: float,
        index_x: float,
        index_y: float,
    ) -> None:
        now = time.monotonic()
        distance = math.dist((thumb_x, thumb_y), (index_x, index_y))
        pinch_down_threshold = 0.045
        pinch_release_threshold = 0.060
        if not self._pinch_active and distance <= pinch_down_threshold:
            self._pinch_active = True
            self._mouse_left_down()
            self._dragging = True
            self._last_click_at = now
            self._set_action("Pinch hold (drag).")
            return
        if self._pinch_active and distance >= pinch_release_threshold:
            self._pinch_active = False
            self._release_drag_if_needed()
            self._set_action("Pinch released.")

    def _handle_two_hand_volume_mode(self, all_hands: list[object]) -> bool:
        hand1 = all_hands[0].landmark
        hand2 = all_hands[1].landmark
        index1 = hand1[8]
        index2 = hand2[8]
        thumb1 = hand1[4]
        thumb2 = hand2[4]
        wrist1 = hand1[0]
        wrist2 = hand2[0]
        index_gap = math.dist((index1.x, index1.y), (index2.x, index2.y))
        thumb_gap = math.dist((thumb1.x, thumb1.y), (thumb2.x, thumb2.y))
        wrist_gap = math.dist((wrist1.x, wrist1.y), (wrist2.x, wrist2.y))
        two_hands_joined = index_gap <= 0.18 and thumb_gap <= 0.22 and wrist_gap <= 0.34
        if not two_hands_joined:
            self._prev_two_hands_center_x = None
            self._volume_swipe_accumulator = 0.0
            return False

        center_x = (index1.x + index2.x) * 0.5
        if self._prev_two_hands_center_x is None:
            self._prev_two_hands_center_x = center_x
            self._volume_swipe_accumulator = 0.0
            self._set_action("Two-hand volume mode.")
            return True

        delta_x = center_x - self._prev_two_hands_center_x
        self._prev_two_hands_center_x = center_x
        self._volume_swipe_accumulator += delta_x
        now = time.monotonic()
        if now - self._last_volume_at < 0.03:
            return True
        unit = 0.012
        steps = int(abs(self._volume_swipe_accumulator) / unit)
        if steps <= 0:
            return True
        steps = max(1, min(12, steps))
        up = self._volume_swipe_accumulator > 0
        for _ in range(steps):
            self._press_volume_key(up=up)
        consumed = unit * steps
        if up:
            self._volume_swipe_accumulator = max(0.0, self._volume_swipe_accumulator - consumed)
        else:
            self._volume_swipe_accumulator = min(0.0, self._volume_swipe_accumulator + consumed)
        self._last_volume_at = now
        self._set_action(
            f"Two-hand volume {'up' if up else 'down'} ({steps} step(s))."
        )
        return True

    def _scroll_global(self, direction: str, steps: int = 1) -> bool:
        if sys.platform != "win32":
            return False
        try:
            user32 = ctypes.windll.user32
            wheel_flag = 0x0800
            steps = max(1, min(8, int(steps)))
            notch = 120 if direction == "up" else -120
            for _ in range(steps * 3):
                user32.mouse_event(wheel_flag, 0, 0, notch, 0)
                time.sleep(0.004)
            return True
        except Exception:
            return False

    def _press_volume_key(self, up: bool) -> bool:
        if sys.platform != "win32":
            return False
        try:
            user32 = ctypes.windll.user32
            vk = 0xAF if up else 0xAE
            key_up_flag = 0x0002
            user32.keybd_event(vk, 0, 0, 0)
            user32.keybd_event(vk, 0, key_up_flag, 0)
            return True
        except Exception:
            return False

    def _mouse_left_down(self) -> bool:
        if sys.platform != "win32":
            return False
        try:
            user32 = ctypes.windll.user32
            left_down_flag = 0x0002
            user32.mouse_event(left_down_flag, 0, 0, 0, 0)
            return True
        except Exception:
            return False

    def _mouse_left_up(self) -> bool:
        if sys.platform != "win32":
            return False
        try:
            user32 = ctypes.windll.user32
            left_up_flag = 0x0004
            user32.mouse_event(left_up_flag, 0, 0, 0, 0)
            return True
        except Exception:
            return False

    def _release_drag_if_needed(self) -> None:
        if self._dragging:
            self._mouse_left_up()
            self._dragging = False
        self._pinch_active = False

    def _set_runtime(self, ready: bool, error: str | None = None) -> None:
        with self._lock:
            self._runtime_ready = ready
            if error is not None:
                self._last_error = error
                self._last_action = None
            elif ready:
                self._last_error = None
                if (
                    self._last_action is None
                    or self._last_action.startswith("Initializing gesture runtime")
                ):
                    self._last_action = "Gesture runtime ready."

    def _set_action(self, text: str) -> None:
        with self._lock:
            self._last_action = text
