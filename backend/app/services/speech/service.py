from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from threading import RLock


@dataclass
class TranscriptionResult:
    text: str
    confidence: float
    source: str


class SpeechToTextService:
    """
    Backend STT service.

    Backward compatible behavior:
    - Plain text utterances are passed through unchanged.

    Real STT behavior:
    - If utterance contains PCM16 audio payload (base64), transcribe with
      faster-whisper when available.
    """

    def __init__(self, model_dir: Path) -> None:
        self._model_dir = Path(model_dir)
        self._running = False
        self._lock = RLock()
        self._model = None
        self._model_loaded = False
        self._model_load_attempted = False
        self._load_error: str | None = None
        self._model_name_or_path = self._resolve_model_name_or_path()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def model_dir_exists(self) -> bool:
        return self._model_dir.exists()

    @property
    def model_loaded(self) -> bool:
        with self._lock:
            return self._model_loaded

    @property
    def load_error(self) -> str | None:
        with self._lock:
            return self._load_error

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False
        with self._lock:
            self._model = None
            self._model_loaded = False

    def transcribe_utterance(self, utterance: str) -> TranscriptionResult:
        raw = (utterance or "").strip()
        normalized = " ".join(raw.split())
        if not normalized:
            return TranscriptionResult(text="", confidence=0.0, source="speech_empty")

        audio = self._decode_pcm16_payload(raw)
        if audio is None:
            # Current voice daemon already sends text transcripts. Keep this path
            # stable so backend behavior does not regress.
            return TranscriptionResult(
                text=normalized,
                confidence=0.95,
                source="speech_text_passthrough",
            )

        if not self._ensure_model_loaded():
            return TranscriptionResult(
                text="",
                confidence=0.0,
                source="speech_audio_unavailable",
            )

        try:
            text, confidence = self._transcribe_audio(audio)
        except Exception:
            return TranscriptionResult(
                text="",
                confidence=0.0,
                source="speech_audio_error",
            )

        normalized_text = " ".join(text.split()).strip()
        if not normalized_text:
            return TranscriptionResult(text="", confidence=0.0, source="speech_audio")
        return TranscriptionResult(
            text=normalized_text,
            confidence=max(0.0, min(1.0, confidence)),
            source="speech_audio_faster_whisper",
        )

    def _resolve_model_name_or_path(self) -> str | None:
        if self._model_dir.exists():
            return str(self._model_dir)
        # Optional override for backend STT loading by model name
        # (for example: base.en, small.en).
        override = os.getenv("DANNY_STT_MODEL", "").strip()
        if override:
            return override
        return "base.en"

    def _set_load_error(self, message: str) -> None:
        with self._lock:
            self._load_error = message

    def _ensure_model_loaded(self) -> bool:
        with self._lock:
            if self._model is not None:
                return True
            if self._model_load_attempted:
                return False
            self._model_load_attempted = True

        model_name_or_path = self._model_name_or_path
        if not model_name_or_path:
            self._set_load_error(
                "No STT model configured. Set stt_model_dir to an existing path or DANNY_STT_MODEL."
            )
            return False

        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception as exc:
            self._set_load_error(f"faster-whisper import failed: {exc}")
            return False

        try:
            cpu_threads = max(1, (os.cpu_count() or 4) // 2)
            model = WhisperModel(
                model_name_or_path,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
                num_workers=1,
            )
        except Exception as exc:
            self._set_load_error(f"STT model load failed: {exc}")
            return False

        with self._lock:
            self._model = model
            self._model_loaded = True
            self._load_error = None
        return True

    @staticmethod
    def _extract_audio_b64(raw: str) -> str | None:
        value = raw.strip()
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
        if len(decoded) < 4:
            return None
        try:
            import numpy as np
        except Exception:
            return None
        audio = np.frombuffer(decoded, dtype=np.int16).astype(np.float32) / 32768.0
        if getattr(audio, "size", 0) == 0:
            return None
        return audio

    def _transcribe_audio(self, audio) -> tuple[str, float]:
        with self._lock:
            model = self._model
        if model is None:
            raise RuntimeError("STT model is not loaded.")

        segments, _info = model.transcribe(
            audio,
            language="en",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            # VAD is already handled by the voice daemon endpointing.
            # Disabling here reduces backend STT latency.
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
        )

        text_parts: list[str] = []
        logprobs: list[float] = []
        for segment in segments:
            part = str(getattr(segment, "text", "")).strip()
            if part:
                text_parts.append(part)
            avg_lp = getattr(segment, "avg_logprob", None)
            if isinstance(avg_lp, (float, int)):
                logprobs.append(float(avg_lp))

        text = " ".join(text_parts).strip()
        if not text:
            return "", 0.0
        if not logprobs:
            return text, 0.75

        avg_lp = sum(logprobs) / len(logprobs)
        # Map approximate avg logprob range to [0,1] confidence.
        confidence = max(0.0, min(1.0, 1.0 + (avg_lp / 4.0)))
        return text, confidence
