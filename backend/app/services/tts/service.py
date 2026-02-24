import asyncio
import queue
import re
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from threading import Event, Lock, Thread
from pathlib import Path


@dataclass
class SpeakResult:
    speech_id: str
    started: bool
    message: str


@dataclass
class StopResult:
    stopped: bool
    speech_id: str | None
    reason: str


class _AudioQueueReader:
    """Minimal blocking reader that feeds PyAV from queued bytes."""

    def __init__(self, audio_queue: "queue.Queue[bytes | None]", stop_event: Event) -> None:
        self._queue = audio_queue
        self._stop_event = stop_event
        self._buffer = bytearray()
        self._eof = False

    def read(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        while not self._eof and (size < 0 or len(self._buffer) < size):
            try:
                chunk = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._stop_event.is_set():
                    self._eof = True
                    break
                continue
            if chunk is None:
                self._eof = True
                break
            self._buffer.extend(chunk)
            if size < 0:
                break
        if size < 0 or size > len(self._buffer):
            size = len(self._buffer)
        out = bytes(self._buffer[:size])
        del self._buffer[:size]
        return out

    def readable(self) -> bool:
        return True


class TTSService:
    """
    Local TTS service with interruption support.

    Edge TTS is the only supported backend.
    """

    def __init__(
        self,
        backend: str = "edge_tts",
        piper_exe_path: Path | None = None,
        voice_model_path: Path | None = None,
        voice_config_path: Path | None = None,
        edge_tts_voice: str | None = None,
    ) -> None:
        self._running = False
        self._lock = Lock()
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._speech_id: str | None = None
        self._playing = False
        self._engine = None
        self._backend_active = "edge-tts"
        self._last_error: str | None = None
        # Keep these args for backward-compatible constructor signature.
        _ = backend
        _ = piper_exe_path
        _ = voice_model_path
        _ = voice_config_path
        self._edge_tts_voice = (edge_tts_voice or "en-US-GuyNeural").strip()
        # Keep speech slightly brisk but natural for conversational use.
        self._edge_tts_rate = "+8%"
        self._current_process: subprocess.Popen | None = None
        self._current_wav_path: Path | None = None
        self._current_mci_alias: str | None = None
        self._resume_text: str | None = None
        self._current_chunks: list[str] = []
        self._current_chunk_index: int = 0

    @property
    def running(self) -> bool:
        return self._running

    @property
    def playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def backend_active(self) -> str:
        with self._lock:
            return self._backend_active

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def speech_id(self) -> str | None:
        with self._lock:
            return self._speech_id

    @property
    def resume_available(self) -> bool:
        with self._lock:
            return bool(self._resume_text)

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self.stop_speaking(reason="shutdown")
        self._running = False

    def speak(self, text: str) -> SpeakResult:
        if not self._running:
            return SpeakResult(
                speech_id="",
                started=False,
                message="TTS service is not running.",
            )

        normalized = " ".join(text.strip().split())
        if not normalized:
            return SpeakResult(
                speech_id="",
                started=False,
                message="No text to speak.",
            )
        if not self._can_use_edge_tts():
            with self._lock:
                self._last_error = (
                    "edge-tts is unavailable. Install `edge-tts` and run on Windows."
                )
                self._backend_active = "edge-tts"
            return SpeakResult(
                speech_id="",
                started=False,
                message="edge-tts is unavailable.",
            )

        with self._lock:
            # Stop any previous playback
            self._stop_event.set()
            if self._engine is not None:
                try:
                    self._engine.stop()
                except Exception:
                    pass
            self._last_error = None
            self._stop_event = Event()
            self._speech_id = str(uuid.uuid4())
            speech_id = self._speech_id
            self._playing = True
            self._resume_text = None

        self._thread = Thread(
            target=self._playback_loop,
            args=(speech_id, normalized, self._stop_event),
            daemon=True,
        )
        self._thread.start()
        return SpeakResult(speech_id=speech_id, started=True, message="Speaking.")

    def resume(self) -> SpeakResult:
        with self._lock:
            text = (self._resume_text or "").strip()
        if not text:
            return SpeakResult(
                speech_id="",
                started=False,
                message="Nothing to continue.",
            )
        result = self.speak(text)
        if result.started:
            return SpeakResult(
                speech_id=result.speech_id,
                started=True,
                message="Continuing.",
            )
        return result

    def stop_speaking(self, reason: str = "stop") -> StopResult:
        engine = None
        thread = None
        process = None
        mci_alias = None
        with self._lock:
            speech_id = self._speech_id
            was_playing = self._playing
            self._playing = False
            self._stop_event.set()
            engine = self._engine
            thread = self._thread
            process = self._current_process
            self._current_process = None
            wav_path = self._current_wav_path
            self._current_wav_path = None
            mci_alias = self._current_mci_alias
            self._current_mci_alias = None
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        if process is not None:
            try:
                process.terminate()
            except Exception:
                pass
        if sys.platform == "win32":
            try:
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
            if mci_alias:
                self._mci_send(f"stop {mci_alias}")
                self._mci_send(f"close {mci_alias}")
        if wav_path is not None:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.35)
        if not was_playing:
            return StopResult(stopped=False, speech_id=speech_id, reason="not_playing")
        return StopResult(stopped=True, speech_id=speech_id, reason=reason)

    def _playback_loop(self, speech_id: str, text: str, stop_event: Event) -> None:
        wav_path: Path | None = None
        chunks = [text] if self._can_use_live_streaming() else self._split_speak_chunks(text)
        completed = False
        had_error = False
        try:
            with self._lock:
                self._backend_active = "edge-tts"
                self._current_chunks = list(chunks)
                self._current_chunk_index = 0
            for index, chunk in enumerate(chunks):
                with self._lock:
                    self._current_chunk_index = index
                if stop_event.is_set():
                    break
                try:
                    self._speak_with_edge_tts(speech_id, chunk, stop_event)
                except Exception as exc:
                    had_error = True
                    with self._lock:
                        self._last_error = f"edge-tts failed: {exc}"
                    break
                if stop_event.is_set():
                    break
            completed = (not stop_event.is_set()) and (not had_error)
        finally:
            remaining_text = ""
            if not completed:
                remaining_start = min(
                    max(0, self._current_chunk_index),
                    max(0, len(chunks) - 1),
                )
                remaining_chunks = chunks[remaining_start:]
                remaining_text = " ".join(part.strip() for part in remaining_chunks if part.strip()).strip()
            with self._lock:
                if self._engine is not None:
                    try:
                        self._engine.stop()
                    except Exception:
                        pass
                self._engine = None
                self._current_process = None
                wav_path = self._current_wav_path
                self._current_wav_path = None
                self._current_mci_alias = None
                self._current_chunks = []
                self._current_chunk_index = 0
                self._resume_text = None if completed else (remaining_text or self._resume_text)
            if wav_path is not None:
                try:
                    wav_path.unlink(missing_ok=True)
                except Exception:
                    pass

        with self._lock:
            if self._speech_id == speech_id:
                self._playing = False

    @staticmethod
    def _split_speak_chunks(text: str) -> list[str]:
        # Keep chunks reasonably large to avoid long inter-sentence gaps
        # from repeated edge-tts generation while still allowing resume.
        sentences = [
            segment.strip()
            for segment in re.split(r"(?<=[.!?])\s+", text)
            if segment.strip()
        ]
        if not sentences:
            return [text]
        chunks: list[str] = []
        current = ""
        for sentence in sentences:
            candidate = (current + " " + sentence).strip() if current else sentence
            if len(candidate) <= 1200:
                current = candidate
                continue
            if current:
                chunks.append(current)
            current = sentence
        if current:
            chunks.append(current)
        return chunks

    def _can_use_edge_tts(self) -> bool:
        if sys.platform != "win32":
            return False
        try:
            __import__("edge_tts")
        except Exception:
            return False
        return True

    def _can_use_live_streaming(self) -> bool:
        if not self._can_use_edge_tts():
            return False
        try:
            __import__("av")
            __import__("sounddevice")
        except Exception:
            return False
        return True

    def _speak_with_edge_tts(self, speech_id: str, text: str, stop_event: Event) -> None:
        if self._can_use_live_streaming():
            try:
                with self._lock:
                    self._backend_active = "edge-tts-live"
                self._speak_with_edge_tts_live(speech_id, text, stop_event)
                return
            except Exception:
                # Fall back to the file-based path if live streaming fails.
                pass
        with self._lock:
            self._backend_active = "edge-tts"
        self._speak_with_edge_tts_file(speech_id, text, stop_event)

    def _speak_with_edge_tts_live(self, speech_id: str, text: str, stop_event: Event) -> None:
        if sys.platform != "win32":
            raise RuntimeError("edge-tts live backend is only implemented for Windows.")

        import av  # type: ignore[import-not-found]
        import edge_tts  # type: ignore[import-not-found]
        import sounddevice as sd  # type: ignore[import-not-found]

        audio_queue: "queue.Queue[bytes | None]" = queue.Queue(maxsize=96)
        producer_error: list[Exception] = []

        def _queue_put(chunk: bytes | None) -> None:
            while True:
                if stop_event.is_set():
                    return
                try:
                    audio_queue.put(chunk, timeout=0.05)
                    return
                except queue.Full:
                    continue

        async def _producer() -> None:
            stream = None
            try:
                communicator = edge_tts.Communicate(
                    text=text.strip(),
                    voice=self._edge_tts_voice,
                    rate=self._edge_tts_rate,
                )
                stream = communicator.stream()
                async for item in stream:
                    if stop_event.is_set():
                        break
                    if item.get("type") != "audio":
                        continue
                    data = item.get("data")
                    if isinstance(data, (bytes, bytearray)) and data:
                        _queue_put(bytes(data))
            except Exception as exc:
                producer_error.append(exc)
            finally:
                if stream is not None:
                    try:
                        await stream.aclose()
                    except Exception:
                        pass
                while True:
                    try:
                        audio_queue.put(None, timeout=0.05)
                        break
                    except queue.Full:
                        if stop_event.is_set():
                            break
                        continue

        producer_thread = Thread(target=lambda: asyncio.run(_producer()), daemon=True)
        producer_thread.start()

        out_stream = None
        container = None
        resampler = None
        try:
            reader = _AudioQueueReader(audio_queue, stop_event)
            container = av.open(reader, format="mp3", mode="r")
            target_rate = 24000
            target_channels = 1
            resampler = av.audio.resampler.AudioResampler(
                format="s16",
                layout="mono",
                rate=target_rate,
            )
            out_stream = sd.OutputStream(
                samplerate=target_rate,
                channels=target_channels,
                dtype="int16",
                latency="low",
                blocksize=0,
            )
            out_stream.start()

            for packet in container.demux():
                if stop_event.is_set():
                    break
                if packet.stream.type != "audio":
                    continue
                for frame in packet.decode():
                    if stop_event.is_set():
                        break
                    converted = resampler.resample(frame)
                    if converted is None:
                        continue
                    frames = converted if isinstance(converted, list) else [converted]
                    for out_frame in frames:
                        if stop_event.is_set():
                            break
                        pcm = out_frame.to_ndarray()
                        if pcm is None:
                            continue
                        if pcm.ndim == 1:
                            pcm = pcm.reshape(-1, 1)
                        elif pcm.ndim == 2:
                            pcm = pcm.T.copy(order="C")
                        if pcm.size == 0:
                            continue
                        out_stream.write(pcm)

            if not stop_event.is_set() and resampler is not None and out_stream is not None:
                tail = resampler.resample(None)
                if tail is not None:
                    tail_frames = tail if isinstance(tail, list) else [tail]
                    for out_frame in tail_frames:
                        pcm = out_frame.to_ndarray()
                        if pcm is None:
                            continue
                        if pcm.ndim == 1:
                            pcm = pcm.reshape(-1, 1)
                        elif pcm.ndim == 2:
                            pcm = pcm.T.copy(order="C")
                        if pcm.size > 0:
                            out_stream.write(pcm)
        finally:
            producer_thread.join(timeout=0.35)
            if out_stream is not None:
                try:
                    out_stream.stop()
                except Exception:
                    pass
                try:
                    out_stream.close()
                except Exception:
                    pass
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass

        if producer_error and not stop_event.is_set():
            raise RuntimeError(str(producer_error[0]))

    def _speak_with_edge_tts_file(self, speech_id: str, text: str, stop_event: Event) -> None:
        if sys.platform != "win32":
            raise RuntimeError("edge-tts backend is only implemented for Windows.")

        # Generate MP3 via edge-tts CLI module, then play it with Windows MCI.
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tmp_path = Path(tmp.name)
        tmp.close()
        mci_alias = f"dannytts_{speech_id.replace('-', '')[:16]}"

        with self._lock:
            if self._speech_id != speech_id:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass
                return
            self._current_wav_path = tmp_path
            self._current_mci_alias = mci_alias

        cmd = [
            sys.executable,
            "-m",
            "edge_tts",
            "--voice",
            self._edge_tts_voice,
            "--rate",
            self._edge_tts_rate,
            "--text",
            text.strip(),
            "--write-media",
            str(tmp_path),
        ]

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
        )
        with self._lock:
            self._current_process = process

        try:
            while process.poll() is None:
                if stop_event.is_set():
                    try:
                        process.terminate()
                    except Exception:
                        pass
                    break
                time.sleep(0.02)
        finally:
            with self._lock:
                self._current_process = None
            try:
                _out, err = process.communicate(timeout=0.2)
            except Exception:
                err = b""

        if stop_event.is_set():
            return
        if process.returncode not in (0, None):
            detail = (err or b"").decode("utf-8", errors="ignore").strip()
            raise RuntimeError(f"edge-tts exited with code {process.returncode}: {detail or 'no stderr'}")
        if not tmp_path.exists() or tmp_path.stat().st_size < 2000:
            raise RuntimeError("edge-tts did not produce audio.")

        open_result = self._mci_send(
            f'open "{tmp_path}" type mpegvideo alias {mci_alias}'
        )
        if open_result is None:
            raise RuntimeError("MCI failed to open generated edge-tts audio.")
        play_result = self._mci_send(f"play {mci_alias}")
        if play_result is None:
            self._mci_send(f"close {mci_alias}")
            raise RuntimeError("MCI failed to start edge-tts playback.")

        while True:
            if stop_event.is_set():
                self._mci_send(f"stop {mci_alias}")
                self._mci_send(f"close {mci_alias}")
                return
            mode = self._mci_send(f"status {mci_alias} mode")
            if mode is None:
                self._mci_send(f"close {mci_alias}")
                return
            if mode.strip().lower() not in {"playing", "seeking"}:
                break
            time.sleep(0.05)

        self._mci_send(f"close {mci_alias}")

    @staticmethod
    def _mci_send(command: str) -> str | None:
        if sys.platform != "win32":
            return None
        try:
            import ctypes

            buffer = ctypes.create_unicode_buffer(255)
            rc = ctypes.windll.winmm.mciSendStringW(command, buffer, 254, 0)
            if rc != 0:
                return None
            return buffer.value
        except Exception:
            return None
