from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
import time
from typing import Any


@dataclass
class EmotionResult:
    ok: bool
    label: str | None = None
    confidence: float | None = None
    message: str = ""
    error_code: str | None = None


@dataclass
class EmotionStatus:
    runtime_ready: bool
    last_label: str | None
    last_confidence: float | None
    last_error: str | None
    checked_at_utc: datetime | None


class EmotionService:
    _LABELS = {
        0: "angry",
        1: "disgust",
        2: "fear",
        3: "happy",
        4: "neutral",
        5: "sad",
        6: "surprise",
    }

    def __init__(
        self,
        model_json_path: Path,
        model_weights_path: Path,
        camera_index: int = 0,
        sample_seconds: float = 1.5,
    ) -> None:
        self._model_json_path = Path(model_json_path)
        self._model_weights_path = Path(model_weights_path)
        self._camera_index = int(camera_index)
        self._sample_seconds = max(0.8, float(sample_seconds))
        self._lock = RLock()
        self._model: Any = None
        self._runtime_ready = False
        self._last_label: str | None = None
        self._last_confidence: float | None = None
        self._last_error: str | None = None
        self._checked_at_utc: datetime | None = None

    def status(self) -> EmotionStatus:
        with self._lock:
            return EmotionStatus(
                runtime_ready=self._runtime_ready,
                last_label=self._last_label,
                last_confidence=self._last_confidence,
                last_error=self._last_error,
                checked_at_utc=self._checked_at_utc,
            )

    def analyze(self) -> EmotionResult:
        if not self._ensure_model_loaded():
            detail = ""
            with self._lock:
                if self._last_error:
                    short = " ".join(self._last_error.split())
                    if len(short) > 220:
                        short = short[:220].rstrip() + "..."
                    detail = f" Details: {short}"
            return EmotionResult(
                ok=False,
                message=(
                    "Emotion model isn't ready. Check model path or dependencies."
                    f"{detail}"
                ),
                error_code="model_unavailable",
            )

        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore
        except Exception as exc:
            self._set_error(f"Emotion dependencies missing: {exc}")
            return EmotionResult(
                ok=False,
                message="Emotion detector dependencies are missing (opencv/numpy).",
                error_code="dependency_missing",
            )

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        if face_cascade.empty():
            self._set_error("Face cascade could not be loaded.")
            return EmotionResult(
                ok=False,
                message="I could not initialize face detection.",
                error_code="cascade_unavailable",
            )

        camera = None
        try:
            cap_dshow = getattr(cv2, "CAP_DSHOW", None)
            camera = cv2.VideoCapture()
            open_timeout_prop = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
            read_timeout_prop = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
            if open_timeout_prop is not None:
                camera.set(open_timeout_prop, 1800)
            if read_timeout_prop is not None:
                camera.set(read_timeout_prop, 1800)
            if cap_dshow is not None:
                camera.open(self._camera_index, cap_dshow)
            else:
                camera.open(self._camera_index)
            if not camera.isOpened():
                self._set_error("Camera could not be opened.")
                return EmotionResult(
                    ok=False,
                    message="I couldn't access the camera right now.",
                    error_code="camera_unavailable",
                )
            deadline = time.monotonic() + self._sample_seconds
            predictions: list[Any] = []
            while time.monotonic() < deadline:
                ok, frame = camera.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                if len(faces) == 0:
                    continue
                x, y, w, h = max(faces, key=lambda item: int(item[2]) * int(item[3]))
                region = gray[y : y + h, x : x + w]
                if region.size == 0:
                    continue
                region = cv2.resize(region, (48, 48))
                features = region.astype("float32") / 255.0
                features = features.reshape(1, 48, 48, 1)
                with self._lock:
                    model = self._model
                if model is None:
                    self._set_error("Emotion model unloaded unexpectedly.")
                    return EmotionResult(
                        ok=False,
                        message="Emotion model is not loaded.",
                        error_code="model_unloaded",
                    )
                output = model.predict(features, verbose=0)
                if output is None:
                    continue
                row = output[0]
                if getattr(row, "shape", None) is None:
                    continue
                if len(row) < 7:
                    continue
                predictions.append(row[:7])
            if not predictions:
                self._set_error("No face detected in sample window.")
                return EmotionResult(
                    ok=False,
                    message="I couldn't detect your face. Please face the camera and try again.",
                    error_code="no_face",
                )
            avg = np.mean(np.array(predictions), axis=0)
            idx = int(np.argmax(avg))
            label = self._LABELS.get(idx, "unknown")
            confidence = float(avg[idx]) * 100.0
            with self._lock:
                self._runtime_ready = True
                self._last_label = label
                self._last_confidence = confidence
                self._last_error = None
                self._checked_at_utc = datetime.now(timezone.utc)
            return EmotionResult(
                ok=True,
                label=label,
                confidence=confidence,
                message=f"Your mood looks mostly {label} ({confidence:.0f}% confidence).",
                error_code=None,
            )
        except Exception as exc:
            self._set_error(f"Emotion analysis failed: {exc}")
            return EmotionResult(
                ok=False,
                message="I hit an error while checking your mood.",
                error_code="inference_error",
            )
        finally:
            if camera is not None:
                try:
                    camera.release()
                except Exception:
                    pass

    def _ensure_model_loaded(self) -> bool:
        with self._lock:
            if self._model is not None:
                return True
        if not self._model_json_path.exists() or not self._model_weights_path.exists():
            self._set_error("Emotion model files are missing.")
            return False
        try:
            from keras.models import model_from_json  # type: ignore
            import keras  # type: ignore
        except Exception as exc:
            self._set_error(f"Keras import failed: {exc}")
            return False
        custom_objects = {
            "Sequential": getattr(keras, "Sequential", None),
            "InputLayer": getattr(keras.layers, "InputLayer", None),
            "Conv2D": getattr(keras.layers, "Conv2D", None),
            "MaxPooling2D": getattr(keras.layers, "MaxPooling2D", None),
            "Dropout": getattr(keras.layers, "Dropout", None),
            "Flatten": getattr(keras.layers, "Flatten", None),
            "Dense": getattr(keras.layers, "Dense", None),
        }
        custom_objects = {
            key: value for key, value in custom_objects.items() if value is not None
        }
        try:
            model_json = self._model_json_path.read_text(encoding="utf-8")
            model = model_from_json(
                model_json,
                custom_objects=custom_objects,
            )
            model.load_weights(str(self._model_weights_path))
        except Exception as exc:
            self._set_error(f"Model load failed: {exc}")
            return False
        with self._lock:
            self._model = model
            self._runtime_ready = True
            self._last_error = None
        return True

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._runtime_ready = False
            self._last_error = message
            self._checked_at_utc = datetime.now(timezone.utc)
