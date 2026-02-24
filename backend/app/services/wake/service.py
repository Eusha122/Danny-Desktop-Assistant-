from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from threading import RLock
from typing import Any


@dataclass
class WakeDetectionResult:
    detected: bool
    wake_phrase: str | None
    remaining_text: str


class WakeWordService:
    """
    Wake word service with two modes:
    1) Audio wake detection via openWakeWord (preferred when available).
    2) Text heuristic fallback (always available).
    """

    def __init__(self, wake_word: str, model_path: Path) -> None:
        self._wake_word = wake_word.strip().lower()
        self._model_path = model_path
        self._running = False
        self._lock = RLock()
        self._audio_model: Any | None = None
        self._audio_enabled = False
        self._audio_engine_error: str | None = None
        self._audio_model_key: str | None = None
        self._audio_threshold = self._read_threshold()
        self._frame_size = 1280  # openWakeWord default frame at 16kHz (80ms)
        self._allow_default_models = self._read_bool_env(
            "DANNY_WAKE_ALLOW_DEFAULT_MODELS",
            default=False,
        )
        model_key_override = os.getenv("DANNY_WAKE_MODEL_KEY", "").strip()
        self._model_key_override = model_key_override or None

    @property
    def running(self) -> bool:
        return self._running

    @property
    def model_exists(self) -> bool:
        return self._model_path.exists()

    @property
    def audio_enabled(self) -> bool:
        with self._lock:
            return self._audio_enabled

    @property
    def audio_engine_error(self) -> str | None:
        with self._lock:
            return self._audio_engine_error

    def start(self) -> None:
        self._running = True
        self._load_audio_engine()

    def stop(self) -> None:
        self._running = False
        with self._lock:
            self._audio_model = None
            self._audio_enabled = False

    def detect(self, raw_utterance: str, transcribed_text: str) -> WakeDetectionResult:
        """
        Unified wake detection:
        - Try audio wake if payload contains PCM16 base64 and engine is loaded.
        - Otherwise fallback to text-based wake detection.
        """
        audio = self._decode_pcm16_payload(raw_utterance)
        if audio is not None and self.audio_enabled:
            audio_wake = self._detect_from_audio(audio)
            if audio_wake.detected:
                text_guess = self.detect_from_text(transcribed_text)
                if text_guess.detected:
                    return text_guess
                normalized_text = " ".join((transcribed_text or "").strip().lower().split())
                return WakeDetectionResult(
                    detected=True,
                    wake_phrase=self._wake_word,
                    remaining_text=normalized_text,
                )
        return self.detect_from_text(transcribed_text)

    def detect_from_text(self, text: str) -> WakeDetectionResult:
        normalized = " ".join(text.strip().lower().split())
        # Common STT confusions for "danny" on noisy mics.
        normalized = re.sub(
            r"\b(daddy|dadi|benny|beni|denny)\b",
            self._wake_word,
            normalized,
        )
        if not normalized:
            return WakeDetectionResult(
                detected=False,
                wake_phrase=None,
                remaining_text="",
            )

        direct = self._wake_word
        with_space = f"{self._wake_word} "
        with_comma = f"{self._wake_word}, "

        if normalized == direct:
            return WakeDetectionResult(
                detected=True,
                wake_phrase=direct,
                remaining_text="",
            )
        if normalized.startswith(with_comma):
            remaining = normalized[len(with_comma) :].strip()
            if self._is_just_wake_word(remaining):
                remaining = ""
            return WakeDetectionResult(
                detected=True,
                wake_phrase=direct,
                remaining_text=remaining,
            )
        if normalized.startswith(with_space):
            remaining = normalized[len(with_space) :].strip()
            if self._is_just_wake_word(remaining):
                remaining = ""
            return WakeDetectionResult(
                detected=True,
                wake_phrase=direct,
                remaining_text=remaining,
            )

        first_token, remaining = self._split_first_token(normalized)
        if first_token and self._looks_like_wake(first_token):
            return WakeDetectionResult(
                detected=True,
                wake_phrase=first_token,
                remaining_text=remaining,
            )

        # Greeting fallback only (ex: "hello danny", "hey danny open youtube").
        tokens = [t for t in re.findall(r"[a-z0-9']+", normalized) if t]
        if len(tokens) >= 2 and tokens[0] in {
            "hi",
            "hello",
            "hey",
            "yo",
            "ok",
            "okay",
            "please",
            "uh",
            "um",
        } and self._looks_like_wake(tokens[1]):
            remaining_tokens = tokens[2:]
            remaining_text = " ".join(remaining_tokens).strip()
            if self._is_just_wake_word(remaining_text):
                remaining_text = ""
            return WakeDetectionResult(
                detected=True,
                wake_phrase=tokens[1],
                remaining_text=remaining_text,
            )
        return WakeDetectionResult(
            detected=False,
            wake_phrase=None,
            remaining_text=normalized,
        )

    @staticmethod
    def _read_threshold() -> float:
        raw = os.getenv("DANNY_WAKE_THRESHOLD", "").strip()
        if not raw:
            return 0.45
        try:
            value = float(raw)
        except ValueError:
            return 0.45
        return max(0.05, min(0.95, value))

    @staticmethod
    def _read_bool_env(name: str, default: bool = False) -> bool:
        raw = os.getenv(name, "").strip().lower()
        if not raw:
            return default
        return raw in {"1", "true", "yes", "on"}

    def _load_audio_engine(self) -> None:
        with self._lock:
            if self._audio_model is not None:
                return

        use_custom_model = self._model_path.exists()
        if not use_custom_model and not self._allow_default_models:
            with self._lock:
                self._audio_engine_error = (
                    f"Wake model not found at {self._model_path}. "
                    "Using text-based wake fallback."
                )
                self._audio_enabled = False
            return

        try:
            from openwakeword.model import Model as OpenWakeWordModel  # type: ignore
        except Exception as exc:
            with self._lock:
                self._audio_engine_error = f"openWakeWord import failed: {exc}"
                self._audio_enabled = False
            return

        model_kwargs: dict[str, Any] = {}
        if use_custom_model:
            model_kwargs["wakeword_models"] = [str(self._model_path)]

        try:
            model = OpenWakeWordModel(**model_kwargs)
        except Exception as exc:
            with self._lock:
                self._audio_engine_error = f"openWakeWord model load failed: {exc}"
                self._audio_enabled = False
            return

        model_key = None
        try:
            model_names = list(getattr(model, "models", {}).keys())
            model_key = self._select_audio_model_key(model_names)
        except Exception:
            model_key = None

        with self._lock:
            self._audio_model = model
            self._audio_model_key = model_key
            self._audio_enabled = True
            self._audio_engine_error = None

    def _select_audio_model_key(self, model_names: list[str]) -> str | None:
        if not model_names:
            return None
        if self._model_key_override:
            override = self._model_key_override.lower()
            for name in model_names:
                if str(name).lower() == override:
                    return name
        wake = self._wake_word
        best = None
        best_score = 0.0
        for name in model_names:
            clean = " ".join(str(name).lower().replace("_", " ").split())
            ratio = SequenceMatcher(None, clean, wake).ratio()
            if wake in clean:
                ratio += 0.25
            if ratio > best_score:
                best_score = ratio
                best = name
        if best is None:
            return model_names[0]
        return best

    def _detect_from_audio(self, audio) -> WakeDetectionResult:
        model = None
        model_key = None
        with self._lock:
            model = self._audio_model
            model_key = self._audio_model_key
        if model is None:
            return WakeDetectionResult(False, None, "")

        best_score = 0.0
        try:
            total = int(getattr(audio, "shape", [0])[0])
            if total <= 0:
                return WakeDetectionResult(False, None, "")
            idx = 0
            while idx < total:
                frame = audio[idx : idx + self._frame_size]
                idx += self._frame_size
                if int(getattr(frame, "shape", [0])[0]) < self._frame_size:
                    break
                scores = model.predict(frame)
                if not isinstance(scores, dict):
                    continue
                if model_key and model_key in scores:
                    score = float(scores.get(model_key) or 0.0)
                elif scores:
                    score = max(float(v or 0.0) for v in scores.values())
                else:
                    score = 0.0
                if score > best_score:
                    best_score = score
        except Exception:
            return WakeDetectionResult(False, None, "")

        if best_score >= self._audio_threshold:
            return WakeDetectionResult(
                detected=True,
                wake_phrase=self._wake_word,
                remaining_text="",
            )
        return WakeDetectionResult(False, None, "")

    @staticmethod
    def _extract_audio_b64(raw: str) -> str | None:
        value = (raw or "").strip()
        lower = value.lower()
        prefixes = (
            "audio:pcm16;base64,",
            "pcm16:",
            "audio_b64:",
            "pcm16_b64:",
        )
        for prefix in prefixes:
            if lower.startswith(prefix):
                payload = value[len(prefix) :].strip()
                return payload or None
        if value.startswith("{") and value.endswith("}"):
            try:
                payload = json.loads(value)
            except json.JSONDecodeError:
                return None
            if isinstance(payload, dict):
                for key in ("audio_b64", "pcm16_b64"):
                    candidate = payload.get(key)
                    if isinstance(candidate, str) and candidate.strip():
                        return candidate.strip()
        return None

    def _decode_pcm16_payload(self, raw: str):
        encoded = self._extract_audio_b64(raw)
        if not encoded:
            return None
        try:
            decoded = base64.b64decode(encoded, validate=True)
        except Exception:
            return None
        if len(decoded) < self._frame_size * 2:
            return None
        try:
            import numpy as np
        except Exception:
            return None
        return np.frombuffer(decoded, dtype=np.int16)

    def _looks_like_wake(self, token: str) -> bool:
        common_aliases = {
            self._wake_word,
            "dani",
            "dany",
            "denny",
            "dannie",
            "donny",
            "daddy",
            "dadi",
            "benny",
            "beni",
        }
        if token in common_aliases:
            return True
        if token == self._wake_word:
            return True
        if abs(len(token) - len(self._wake_word)) > 2:
            return False
        ratio = SequenceMatcher(None, token, self._wake_word).ratio()
        return ratio >= 0.78

    def _is_just_wake_word(self, text: str) -> bool:
        cleaned = re.sub(r"[^a-z0-9 ]+", " ", text).strip()
        if not cleaned:
            return True
        tokens = [t for t in cleaned.split() if t]
        if not tokens:
            return True
        return all(self._looks_like_wake(token) for token in tokens)

    @staticmethod
    def _split_first_token(text: str) -> tuple[str, str]:
        parts = text.split(maxsplit=1)
        token = parts[0] if parts else ""
        token = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", token)
        if not token:
            return "", text
        remaining = parts[1].strip() if len(parts) > 1 else ""
        return token, remaining
