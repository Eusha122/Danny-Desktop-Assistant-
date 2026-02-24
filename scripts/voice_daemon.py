from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import re
import sys
import time
from collections import deque
from difflib import SequenceMatcher
from pathlib import Path
from threading import Event, Thread
from urllib.error import URLError
from urllib.request import Request, urlopen

import sounddevice as sd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.config import load_app_config

FW_BEAM_SIZE_DEFAULT = 1
FW_MIN_SILENCE_MS_DEFAULT = 240
FW_START_THRESHOLD_DEFAULT = 0.0085
FW_END_THRESHOLD_DEFAULT = 0.006
FW_MAX_UTTERANCE_SEC_DEFAULT = 12.0
FW_MIN_UTTERANCE_SEC_DEFAULT = 0.18
FW_CALIBRATE_SECONDS_DEFAULT = 0.6
FW_START_MULTIPLIER_DEFAULT = 3.0
FW_END_MULTIPLIER_DEFAULT = 2.0
FW_NOISE_FLOOR_ALPHA_DEFAULT = 0.03
FRAGMENT_JOIN_WINDOW_SEC = 0.35
BARGE_IN_STOP_MIN_INTERVAL_SEC = 0.35
TTS_LOOPBACK_GUARD_UNTIL = 0.0
TTS_LOOPBACK_LAST_SET_AT = 0.0
TTS_LOOPBACK_LAST_TEXT_NORM = ""


def parse_args() -> argparse.Namespace:
    config = load_app_config()
    parser = argparse.ArgumentParser(
        description="Run live microphone loop for Danny (offline STT)."
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List audio input devices and exit.",
    )
    parser.add_argument(
        "--api-base",
        default=f"http://{config.default_host}:{config.default_port}",
        help="Danny backend API base URL.",
    )
    parser.add_argument(
        "--engine",
        choices=("faster-whisper", "vosk"),
        default="faster-whisper",
        help="STT engine. faster-whisper is recommended for accuracy on CPU.",
    )
    parser.add_argument(
        "--model-dir",
        default=str(config.stt_model_dir),
        help="Path to Vosk model directory (used only with --engine vosk).",
    )
    parser.add_argument(
        "--fw-model",
        default="base.en",
        help="faster-whisper model size/name (recommended: base.en or small.en).",
    )
    parser.add_argument(
        "--fw-device",
        default="cpu",
        help="faster-whisper device (cpu/cuda).",
    )
    parser.add_argument(
        "--fw-compute-type",
        default="int8",
        help="faster-whisper compute type (recommended on CPU: int8).",
    )
    parser.add_argument(
        "--fw-beam-size",
        type=int,
        default=FW_BEAM_SIZE_DEFAULT,
        help="faster-whisper beam size (accuracy vs speed tradeoff).",
    )
    parser.add_argument(
        "--fw-min-silence-ms",
        type=int,
        default=FW_MIN_SILENCE_MS_DEFAULT,
        help="Silence duration to finalize an utterance.",
    )
    parser.add_argument(
        "--fw-start-threshold",
        type=float,
        default=FW_START_THRESHOLD_DEFAULT,
        help="RMS threshold to start speech detection.",
    )
    parser.add_argument(
        "--fw-end-threshold",
        type=float,
        default=FW_END_THRESHOLD_DEFAULT,
        help="RMS threshold considered silent while in speech.",
    )
    parser.add_argument(
        "--fw-max-utterance-sec",
        type=float,
        default=FW_MAX_UTTERANCE_SEC_DEFAULT,
        help="Max utterance length before forced transcription.",
    )
    parser.add_argument(
        "--fw-min-utterance-sec",
        type=float,
        default=FW_MIN_UTTERANCE_SEC_DEFAULT,
        help="Minimum speech length to transcribe.",
    )
    parser.add_argument(
        "--fw-calibrate-seconds",
        type=float,
        default=FW_CALIBRATE_SECONDS_DEFAULT,
        help="Seconds of ambient silence to auto-calibrate thresholds at startup (0 to disable).",
    )
    parser.add_argument(
        "--fw-start-multiplier",
        type=float,
        default=FW_START_MULTIPLIER_DEFAULT,
        help="Auto-threshold multiplier for speech start over measured noise floor.",
    )
    parser.add_argument(
        "--fw-end-multiplier",
        type=float,
        default=FW_END_MULTIPLIER_DEFAULT,
        help="Auto-threshold multiplier for speech end over measured noise floor.",
    )
    parser.add_argument(
        "--fw-noise-floor-alpha",
        type=float,
        default=FW_NOISE_FLOOR_ALPHA_DEFAULT,
        help="Adaptive noise floor smoothing factor (higher reacts faster).",
    )
    parser.add_argument(
        "--stt-profile",
        default="config/stt_profile.json",
        help="Optional JSON profile from scripts/mic_tuner.py.",
    )
    parser.add_argument(
        "--no-stt-profile",
        action="store_true",
        help="Ignore stt profile even if file exists.",
    )
    parser.add_argument(
        "--custom-names",
        default="eusha,danny",
        help="Comma-separated names to bias recognition prompt.",
    )
    parser.add_argument(
        "--custom-phrases-file",
        default="config/stt_phrases.txt",
        help="Optional text file with one custom phrase per line.",
    )
    parser.add_argument(
        "--samplerate",
        type=int,
        default=16000,
        help="Microphone sample rate (Hz).",
    )
    parser.add_argument(
        "--device",
        default="",
        help="Input device id/name (optional).",
    )
    parser.add_argument(
        "--wake-word",
        default=config.wake_word,
        help="Wake word.",
    )
    parser.add_argument(
        "--speak-replies",
        action="store_true",
        help="Send assistant replies to /tts/speak.",
    )
    parser.add_argument(
        "--barge-in-stop",
        dest="barge_in_stop",
        action="store_true",
        default=True,
        help="Immediately stop TTS when speech starts (recommended).",
    )
    parser.add_argument(
        "--no-barge-in-stop",
        dest="barge_in_stop",
        action="store_false",
        help="Disable immediate TTS stop on speech start.",
    )
    parser.add_argument(
        "--backend-stt",
        action="store_true",
        help=(
            "Send finalized PCM16 audio to backend /voice/process and let backend "
            "SpeechToTextService (faster-whisper) transcribe."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print more diagnostics.",
    )
    parser.add_argument(
        "--debug-partials",
        action="store_true",
        help="Print partial recognition text (useful for debugging).",
    )
    parser.add_argument(
        "--early-wake",
        action="store_true",
        help="Trigger wake from partial speech (may cause repeated wake triggers).",
    )
    return parser.parse_args()


def post_json(base: str, path: str, payload: dict[str, object], timeout: float = 20.0) -> dict[str, object]:
    request = Request(
        url=f"{base.rstrip('/')}{path}",
        method="POST",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except TimeoutError as exc:
        raise URLError(f"timeout contacting backend: {exc}") from exc


def get_json(base: str, path: str, timeout: float = 10.0) -> dict[str, object]:
    request = Request(url=f"{base.rstrip('/')}{path}", method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except TimeoutError as exc:
        raise URLError(f"timeout contacting backend: {exc}") from exc


def request_tts_barge_in_stop(api_base: str, verbose: bool) -> None:
    try:
        payload = post_json(api_base, "/tts/stop", {}, timeout=2.0)
        if verbose and bool(payload.get("stopped")):
            print("[barge-in] requested immediate tts stop")
        if bool(payload.get("stopped")):
            _clear_tts_loopback_guard()
    except URLError:
        # Best-effort only.
        return


def _normalize_for_compare(text: str) -> str:
    lowered = (text or "").lower()
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return " ".join(lowered.split())


def _estimate_tts_seconds(text: str) -> float:
    words = re.findall(r"\S+", text or "")
    return max(1.2, min(18.0, (len(words) / 2.8) + 0.9))


def _set_tts_loopback_guard(text: str) -> None:
    global TTS_LOOPBACK_GUARD_UNTIL, TTS_LOOPBACK_LAST_SET_AT, TTS_LOOPBACK_LAST_TEXT_NORM
    normalized = _normalize_for_compare(text)
    if not normalized:
        return
    now = time.time()
    TTS_LOOPBACK_LAST_TEXT_NORM = normalized
    TTS_LOOPBACK_LAST_SET_AT = now
    TTS_LOOPBACK_GUARD_UNTIL = max(
        TTS_LOOPBACK_GUARD_UNTIL,
        now + _estimate_tts_seconds(text),
    )


def _clear_tts_loopback_guard() -> None:
    global TTS_LOOPBACK_GUARD_UNTIL
    TTS_LOOPBACK_GUARD_UNTIL = 0.0


def _is_tts_guard_active() -> bool:
    return time.time() <= TTS_LOOPBACK_GUARD_UNTIL


def _should_block_while_tts(text: str, wake_word: str) -> bool:
    if not _is_tts_guard_active():
        return False
    if _contains_wake_invocation(text, wake_word):
        return False
    if _is_direct_interrupt_command(text):
        return False
    return True


def _is_direct_interrupt_command(text: str) -> bool:
    normalized = " ".join((text or "").lower().split())
    if not normalized:
        return False
    compact = re.sub(r"[^a-z0-9\s]", " ", normalized)
    compact = " ".join(compact.split())
    if "alarm" in compact and re.search(
        r"\b(stop|dismiss|silence|cancel|turn off|off)\b", compact
    ):
        return True
    if compact in {
        "stop alarm",
        "stop the alarm",
        "alarm off",
        "danny alarm off",
        "danny stop alarm",
        "danny stop the alarm",
    }:
        return True
    if compact in {
        "stop",
        "stop now",
        "stop it",
        "cancel",
        "cancel it",
        "cancel writing",
        "stop writing",
        "stop typing",
        "stop generating",
        "stop talking",
        "stop speaking",
    }:
        return True
    return bool(
        re.match(
            r"^(?:danny\s+)?(?:stop|cancel)\s+(?:writing|typing|generating|talking|speaking)(?:\s+now)?$",
            compact,
        )
    )


def _contains_wake_invocation(text: str, wake_word: str) -> bool:
    normalized = " ".join((text or "").lower().split())
    if not normalized:
        return False
    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    normalized = " ".join(normalized.split())
    wake = wake_word.lower().strip()
    if not wake:
        return False
    if re.search(rf"\b{re.escape(wake)}\b", normalized):
        return True
    # Common STT miss for "danny" specifically.
    if wake == "danny" and re.search(r"\bdadd?y\b", normalized):
        return True
    # Friendly prefixes like "hey danny", "ok danny", "okay danny".
    return bool(
        re.search(
            rf"\b(?:hey|ok|okay|yo|hello|hi)\s+{re.escape(wake)}\b",
            normalized,
        )
    )


def _is_probable_tts_loopback(text: str, wake_word: str) -> bool:
    normalized = _normalize_for_compare(text)
    if not normalized:
        return True
    if _contains_wake_invocation(normalized, wake_word):
        return False
    if _is_direct_interrupt_command(normalized):
        return False
    if not TTS_LOOPBACK_LAST_TEXT_NORM:
        return False

    now = time.time()
    similarity = SequenceMatcher(None, normalized, TTS_LOOPBACK_LAST_TEXT_NORM).ratio()
    heard_tokens = set(normalized.split())
    tts_tokens = set(TTS_LOOPBACK_LAST_TEXT_NORM.split())
    overlap = len(heard_tokens & tts_tokens) / max(1, len(heard_tokens))

    if now <= TTS_LOOPBACK_GUARD_UNTIL:
        if (
            normalized in TTS_LOOPBACK_LAST_TEXT_NORM
            or TTS_LOOPBACK_LAST_TEXT_NORM in normalized
            or similarity >= 0.55
            or overlap >= 0.55
        ):
            return True

    # Even outside strict guard, still drop near-identical echoes for a short tail.
    if now - TTS_LOOPBACK_LAST_SET_AT <= 8.0:
        if similarity >= 0.82 or overlap >= 0.9:
            return True
    return False


def process_transcript(
    api_base: str,
    transcript: str,
    speak_replies: bool,
    verbose: bool,
    wake_word: str,
) -> None:
    payload = post_json(api_base, "/voice/process", {"utterance": transcript}, timeout=120.0)
    _handle_voice_response(
        api_base=api_base,
        payload=payload,
        speak_replies=speak_replies,
        verbose=verbose,
        print_transcribed=False,
        wake_word=wake_word,
    )


def process_pcm16_audio(
    api_base: str,
    raw_pcm: bytes,
    speak_replies: bool,
    verbose: bool,
    wake_word: str,
) -> None:
    encoded = base64.b64encode(raw_pcm).decode("ascii")
    payload = post_json(
        api_base,
        "/voice/process",
        {"utterance": f"pcm16:{encoded}"},
        timeout=120.0,
    )
    _handle_voice_response(
        api_base=api_base,
        payload=payload,
        speak_replies=speak_replies,
        verbose=verbose,
        print_transcribed=True,
        wake_word=wake_word,
    )


def _handle_voice_response(
    api_base: str,
    payload: dict[str, object],
    speak_replies: bool,
    verbose: bool,
    print_transcribed: bool,
    wake_word: str,
) -> None:
    transcribed_text = str(payload.get("transcribed_text", "")).strip()
    note = str(payload.get("note", "")).strip()
    command = payload.get("command")
    wake_detected = bool(payload.get("wake_detected"))
    if transcribed_text and _should_block_while_tts(transcribed_text, wake_word):
        if verbose:
            print(f"[gate] ignored while Danny speaking: {transcribed_text}")
        return
    if transcribed_text and _is_probable_tts_loopback(transcribed_text, wake_word):
        if not wake_detected:
            if verbose:
                print(f"[echo] dropped loopback transcript: {transcribed_text}")
            return
    if print_transcribed and transcribed_text:
        print(f"[you] {transcribed_text}")
    quiet_notes = {"No speech detected.", "Duplicate voice input ignored."}

    if command and isinstance(command, dict):
        reply = str(command.get("assistant_reply", "")).strip()
        intent = str(command.get("intent", "")).strip()
        action_detail = str(command.get("action_detail", "")).strip().lower()
        intent_label = intent
        if intent == "unknown" and "assistant:creator" not in action_detail:
            intent_label = "chat"
        if reply:
            print(f"[assistant:{intent_label}] {reply}")
            if speak_replies and intent not in {"continue"}:
                try:
                    speak_text = _speech_friendly_reply(reply)
                    if speak_text:
                        tts_payload = post_json(
                            api_base,
                            "/tts/speak",
                            {"text": speak_text},
                            timeout=15.0,
                        )
                        if bool(tts_payload.get("started")):
                            _set_tts_loopback_guard(speak_text)
                except URLError:
                    print("[warn] Could not call /tts/speak (backend unreachable).")
    else:
        if note and note not in quiet_notes and (wake_detected or verbose):
            print(f"[voice] {note}")
            if speak_replies and wake_detected:
                try:
                    tts_payload = post_json(
                        api_base,
                        "/tts/speak",
                        {"text": note},
                        timeout=15.0,
                    )
                    if bool(tts_payload.get("started")):
                        _set_tts_loopback_guard(note)
                except URLError:
                    print("[warn] Could not call /tts/speak (backend unreachable).")


def _load_custom_phrases(path: str, inline_names: str) -> list[str]:
    phrases: list[str] = []
    for part in inline_names.split(","):
        clean = part.strip().lower()
        if clean:
            phrases.append(clean)

    file_path = Path(path)
    if file_path.exists():
        for line in file_path.read_text(encoding="utf-8").splitlines():
            clean = line.strip().lower()
            if clean and not clean.startswith("#"):
                phrases.append(clean)

    dedup: list[str] = []
    seen: set[str] = set()
    for phrase in phrases:
        if phrase in seen:
            continue
        seen.add(phrase)
        dedup.append(phrase)
    return dedup


def _build_stt_prompt(wake_word: str, phrases: list[str]) -> str:
    base_keywords = [
        wake_word.lower(),
        "open",
        "play",
        "search",
        "youtube",
        "spotify",
        "facebook",
        "google",
        "vs code",
        "write",
        "stop writing",
        "backspace",
        "undo",
        "delete word",
        "clear everything",
        "volume",
        "mute",
        "unmute",
        "sleep",
        "alarm",
        "set alarm",
        "stop alarm",
        "alarm off",
        "cancel alarm",
    ]
    merged = [item for item in base_keywords if item]
    merged.extend(phrases)
    dedup = []
    seen: set[str] = set()
    for token in merged:
        token = token.strip().lower()
        if not token or token in seen:
            continue
        seen.add(token)
        dedup.append(token)
    joined = ", ".join(dedup[:80])
    return (
        "Transcribe English voice commands for a desktop assistant. "
        "Prefer these words and names exactly when heard: "
        f"{joined}."
    )


def _load_stt_profile(path: str) -> dict[str, object]:
    profile_path = Path(path)
    if not profile_path.exists():
        return {}
    try:
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def _apply_stt_profile_defaults(args: argparse.Namespace) -> None:
    if args.no_stt_profile:
        return
    payload = _load_stt_profile(args.stt_profile)
    if not payload:
        return
    mapping: list[tuple[str, str, object]] = [
        ("fw_start_threshold", "fw_start_threshold", FW_START_THRESHOLD_DEFAULT),
        ("fw_end_threshold", "fw_end_threshold", FW_END_THRESHOLD_DEFAULT),
        ("fw_start_multiplier", "fw_start_multiplier", FW_START_MULTIPLIER_DEFAULT),
        ("fw_end_multiplier", "fw_end_multiplier", FW_END_MULTIPLIER_DEFAULT),
        ("fw_min_silence_ms", "fw_min_silence_ms", FW_MIN_SILENCE_MS_DEFAULT),
        ("fw_calibrate_seconds", "fw_calibrate_seconds", FW_CALIBRATE_SECONDS_DEFAULT),
    ]
    applied: list[str] = []
    for arg_name, key, default_value in mapping:
        current = getattr(args, arg_name)
        if current != default_value:
            continue
        candidate = payload.get(key)
        if candidate is None:
            continue
        try:
            casted = type(default_value)(candidate)
        except Exception:
            continue
        setattr(args, arg_name, casted)
        applied.append(f"{arg_name}={casted}")
    if applied:
        print(f"Loaded STT profile from {args.stt_profile}: " + ", ".join(applied))


def normalize_transcript(text: str, wake_word: str) -> str:
    normalized = " ".join(text.strip().split())
    lowered = normalized.lower()
    lowered = re.sub(r"\b(v s code)\b", "vs code", lowered)
    lowered = re.sub(r"\byou tube\b", "youtube", lowered)
    # Do not globally replace "you do" -> "youtube" because it breaks
    # questions like "what can you do". Restrict it to media command contexts.
    lowered = re.sub(r"\bopen\s+you do\b", "open youtube", lowered)
    lowered = re.sub(r"\bsearch\s+you do\b", "search youtube", lowered)
    lowered = re.sub(r"\bon you do\b", "on youtube", lowered)
    lowered = re.sub(r"\bin you do\b", "in youtube", lowered)
    lowered = re.sub(r"\bface book\b", "facebook", lowered)
    lowered = re.sub(r"\bsportify\b", "spotify", lowered)
    lowered = re.sub(r"\bspotfy\b", "spotify", lowered)
    lowered = re.sub(r"\b(wrrtting|writting)\b", "writing", lowered)
    lowered = re.sub(r"\b(writhg|writh|wriht)\b", "write", lowered)
    lowered = re.sub(r"\bwrithing\b", "writing", lowered)
    lowered = re.sub(r"\brighte\b", "write", lowered)
    lowered = re.sub(r"\brighting\b", "writing", lowered)
    lowered = re.sub(r"\bdonny\b", wake_word, lowered)
    lowered = re.sub(r"\bdani\b", wake_word, lowered)
    lowered = re.sub(r"\bdany\b", wake_word, lowered)
    lowered = re.sub(r"\bdaniel\b", wake_word, lowered)
    lowered = re.sub(r"\bbenn?y\b", wake_word, lowered)
    lowered = re.sub(r"\bdadd?y\b", wake_word, lowered)
    lowered = re.sub(r"\beail\b", "email", lowered)
    lowered = re.sub(r"\bemial\b", "email", lowered)
    write_markers = (
        "code",
        "python",
        "javascript",
        "java",
        "function",
        "script",
        "essay",
        "paragraph",
        "email",
        "letter",
        "poem",
        "story",
        "article",
        "blog",
        "sentence",
    )
    write_variants = ("right ", "rite ", "wright ", "write ", "writ ")

    for variant in write_variants:
        if lowered.startswith(f"{wake_word} {variant}"):
            tail = lowered[len(wake_word) + len(variant) + 1 :].strip()
            if any(marker in tail for marker in write_markers):
                return f"{wake_word} write {tail}"

    for variant in write_variants:
        if lowered.startswith(variant):
            tail = lowered[len(variant) :].strip()
            if any(marker in tail for marker in write_markers):
                return f"write {tail}"

    if lowered.startswith(f"{wake_word} right "):
        tail = lowered[len(wake_word) + 7 :].strip()
        if any(marker in tail for marker in write_markers):
            return f"{wake_word} write {tail}"
    lowered = re.sub(r"\bopen the youtube\b", "open youtube", lowered)
    lowered = re.sub(r"\bopen the facebook\b", "open facebook", lowered)
    lowered = re.sub(r"\bopen the google\b", "open google", lowered)
    lowered = re.sub(r"\bsit in the alarm\b", "set alarm", lowered)
    lowered = re.sub(r"\bsit an alarm\b", "set alarm", lowered)
    lowered = re.sub(r"\bsit alarm\b", "set alarm", lowered)
    lowered = re.sub(r"\bset in the alarm\b", "set alarm", lowered)
    lowered = re.sub(r"\balaram\b", "alarm", lowered)
    lowered = re.sub(r"\bcencle\b", "cancel", lowered)
    return lowered


def _is_likely_fragment(text: str, wake_word: str) -> bool:
    lowered = " ".join(text.lower().split())
    normalized = re.sub(r"[^a-z0-9\s']", " ", lowered)
    normalized = " ".join(normalized.split())
    if not lowered:
        return False
    if normalized == wake_word:
        return False
    safe_singletons = {
        "yes",
        "no",
        "stop",
        "stop writing",
        "stop typing",
        "stop generating",
        "stop talking",
        "continue",
        "resume",
        "cancel",
    }
    if normalized in safe_singletons:
        return False
    command_markers = (
        "open ",
        "open inbox",
        "inbox",
        "search ",
        "play ",
        "write ",
        "writing",
        "type ",
        "scroll ",
        "swipe ",
        "click ",
        "tap ",
        "mute",
        "unmute",
        "volume",
        "gesture",
        "sleep",
        "wake",
        "remember",
        "forget",
        "backspace",
        "undo",
        "delete ",
        "clear ",
        "send",
        "alarm",
    )
    if any(marker in normalized for marker in command_markers):
        return False
    question_markers = (
        "who ",
        "what ",
        "when ",
        "where ",
        "why ",
        "how ",
        "do you ",
        "can you ",
        "could you ",
        "would you ",
        "is ",
        "are ",
        "tell me ",
    )
    if any(normalized.startswith(marker) for marker in question_markers):
        return False
    words = normalized.split()
    if words and wake_word in words:
        return False
    if len(words) <= 2:
        return True
    if len(words) <= 6 and words[-1] in {"and", "or", "to", "for", "with", "about", "of", "the"}:
        return True
    if words[-1] in {"and", "or", "to", "for", "with", "about", "of", "the"}:
        return True
    return False


def _has_wake_token(text: str, wake_word: str) -> bool:
    normalized = re.sub(r"[^a-z0-9\s']", " ", text.lower())
    normalized = " ".join(normalized.split())
    return wake_word in normalized.split()


def _looks_like_command_or_question(text: str, wake_word: str) -> bool:
    normalized = re.sub(r"[^a-z0-9\s']", " ", text.lower())
    normalized = " ".join(normalized.split())
    if not normalized:
        return False
    if _has_wake_token(normalized, wake_word):
        return True
    command_markers = (
        "open ",
        "open inbox",
        "inbox",
        "search ",
        "play ",
        "write ",
        "type ",
        "scroll ",
        "swipe ",
        "click ",
        "tap ",
        "stop",
        "continue",
        "resume",
        "volume",
        "mute",
        "unmute",
        "gesture",
        "sleep",
        "wake",
        "remember",
        "forget",
        "backspace",
        "undo",
        "delete ",
        "clear ",
        "time",
        "send",
        "alarm",
        "set alarm",
        "stop alarm",
        "alarm off",
    )
    if any(marker in normalized for marker in command_markers):
        return True
    question_markers = (
        "who ",
        "what ",
        "when ",
        "where ",
        "why ",
        "how ",
        "do you ",
        "can you ",
        "could you ",
        "would you ",
        "is ",
        "are ",
        "tell me ",
    )
    return any(normalized.startswith(marker) for marker in question_markers)


def _is_low_confidence_transcript(
    text: str,
    wake_word: str,
    avg_logprob: float | None,
    avg_no_speech: float | None,
) -> bool:
    normalized = re.sub(r"[^a-z0-9\s']", " ", text.lower())
    normalized = " ".join(normalized.split())
    if not normalized:
        return True
    words = normalized.split()
    if "alarm" in normalized and _is_direct_interrupt_command(normalized):
        return False
    if "alarm" in normalized and _looks_like_command_or_question(normalized, wake_word):
        return False
    if _has_wake_token(normalized, wake_word):
        return False
    if _looks_like_command_or_question(normalized, wake_word):
        # Keep explicit commands/questions unless confidence is extremely poor.
        if avg_logprob is not None and avg_logprob <= -2.2:
            return True
        if avg_no_speech is not None and avg_no_speech >= 0.92 and len(words) <= 8:
            return True
        return False
    short_allowed = {
        "yes",
        "yeah",
        "yep",
        "no",
        "nope",
        "ok",
        "okay",
        "send",
        "send it",
        "cancel",
        "stop",
        "continue",
        "resume",
    }
    if normalized in short_allowed:
        return False
    if len(words) <= 2:
        if avg_no_speech is not None and avg_no_speech >= 0.86:
            return True
        if avg_logprob is not None and avg_logprob <= -1.75:
            return True
        return False
    if avg_no_speech is not None and avg_no_speech >= 0.75 and len(words) <= 10:
        return True
    if avg_logprob is not None and avg_logprob <= -1.35 and len(words) <= 12:
        return True
    return False


def _speech_friendly_reply(text: str) -> str:
    reply = " ".join((text or "").strip().split())
    if not reply:
        return reply
    if "I found multiple matches. Which one do you want?" in reply:
        return "I found multiple matches. Say first, second, or third."
    # Make dry-run narration sound human instead of reading symbols/URLs.
    dry_open = re.match(r"^Dry run: would open (https?://\S+)\.?$", reply, flags=re.IGNORECASE)
    if dry_open:
        url = dry_open.group(1)
        host = re.sub(r"^https?://", "", url, flags=re.IGNORECASE).strip("/")
        host = host.replace("www.", "")
        host = host.split("/", 1)[0]
        host = host.rstrip(".,;:!?")
        return f"I would open {host}."
    dry_play = re.match(
        r"^Dry run: would play '?(.*?)'? on (YouTube|Spotify)\.?$",
        reply,
        flags=re.IGNORECASE,
    )
    if dry_play:
        query = dry_play.group(1).strip()
        provider = dry_play.group(2)
        return f"I would play {query} on {provider}."
    reply = re.sub(r"https?://\S+", "that link", reply, flags=re.IGNORECASE)
    reply = re.sub(r"#\w+", "", reply)
    reply = reply.replace("|", " ")
    reply = re.sub(
        r"Say the number, for example:\s*\d+\.?",
        "Say first, second, or third.",
        reply,
        flags=re.IGNORECASE,
    )
    reply = re.sub(
        r"Say first, second, third, or a number\.?",
        "Say first, second, or third.",
        reply,
        flags=re.IGNORECASE,
    )
    reply = reply.replace(":", " ")
    reply = re.sub(r"\s+", " ", reply).strip()
    return reply


def run_vosk(args: argparse.Namespace, api_base: str) -> None:
    try:
        from vosk import KaldiRecognizer, Model
    except ModuleNotFoundError:
        raise SystemExit(
            "Vosk is not installed. Run: pip install -r requirements.voice.txt"
        )

    model_dir = Path(args.model_dir).resolve()
    if not model_dir.exists():
        raise SystemExit(
            "Vosk model path not found: "
            f"{model_dir}\nDownload a model from https://alphacephei.com/vosk/models "
            "and extract it under models/stt/, then pass --model-dir."
        )

    print(f"Loading Vosk model from: {model_dir}")
    model = Model(str(model_dir))
    recognizer = KaldiRecognizer(model, args.samplerate)
    recognizer.SetWords(False)

    audio_queue: queue.Queue[bytes] = queue.Queue()
    device = None if not str(args.device).strip() else args.device
    wake_word = str(args.wake_word or "danny").strip().lower()
    last_partial_print = 0.0
    last_partial_text = ""
    last_wake_sent = 0.0
    last_text = ""
    pending_fragment = ""
    pending_fragment_at = 0.0
    last_barge_in_stop_at = 0.0

    def flush_pending_fragment_if_due() -> None:
        nonlocal pending_fragment, pending_fragment_at, last_text
        if not pending_fragment:
            return
        now = time.time()
        if (now - pending_fragment_at) < FRAGMENT_JOIN_WINDOW_SEC:
            return
        transcript = pending_fragment
        pending_fragment = ""
        pending_fragment_at = 0.0
        if _is_low_confidence_transcript(
            transcript,
            wake_word=wake_word,
            avg_logprob=None,
            avg_no_speech=None,
        ):
            if args.verbose:
                print(f"[stt] dropped low-confidence fragment: {transcript}")
            return
        if transcript == last_text:
            return
        if _should_block_while_tts(transcript, wake_word):
            if args.verbose:
                print(f"[gate] ignored while Danny speaking: {transcript}")
            return
        last_text = transcript
        print(f"[you] {transcript}")
        try:
            process_transcript(
                api_base=api_base,
                transcript=transcript,
                speak_replies=args.speak_replies,
                verbose=args.verbose,
                wake_word=wake_word,
            )
        except URLError:
            print("[error] Backend request failed. Retrying on next phrase.")

    def callback(indata, frames, time, status) -> None:  # type: ignore[no-untyped-def]
        if status:
            print(f"[audio] {status}")
        audio_queue.put(bytes(indata))

    print("Voice daemon started (Vosk). Speak naturally. Press Ctrl+C to stop.")
    print("Tip: say only 'danny' to open session mode, then continue without wake word.")
    if device is not None:
        print(f"Using input device override: {device}")
    if args.debug_partials:
        print("Debug partials: on")

    try:
        with sd.RawInputStream(
            samplerate=args.samplerate,
            blocksize=4000,
            device=device,
            dtype="int16",
            channels=1,
            callback=callback,
        ):
            while True:
                flush_pending_fragment_if_due()
                data = audio_queue.get()
                if not recognizer.AcceptWaveform(data):
                    if args.debug_partials:
                        now = time.time()
                        if now - last_partial_print >= 0.75:
                            partial = json.loads(recognizer.PartialResult()).get("partial", "")
                            partial = str(partial).strip()
                            if partial and partial != last_partial_text:
                                print(f"[partial] {partial}")
                                last_partial_text = partial
                            last_partial_print = now

                    partial_text = ""
                    try:
                        partial_text = str(
                            json.loads(recognizer.PartialResult()).get("partial", "")
                        ).strip()
                    except Exception:
                        partial_text = ""
                    if (
                        args.barge_in_stop
                        and partial_text
                        and _contains_wake_invocation(partial_text, wake_word)
                    ):
                        now = time.time()
                        if (
                            now - last_barge_in_stop_at
                            >= BARGE_IN_STOP_MIN_INTERVAL_SEC
                        ):
                            request_tts_barge_in_stop(
                                api_base=api_base,
                                verbose=args.verbose,
                            )
                            last_barge_in_stop_at = now
                    # Optional early wake from partial text.
                    if args.early_wake:
                        if partial_text and wake_word and wake_word in partial_text.lower():
                            now = time.time()
                            if now - last_wake_sent >= 2.0:
                                last_wake_sent = now
                                try:
                                    process_transcript(
                                        api_base=api_base,
                                        transcript=wake_word,
                                        speak_replies=args.speak_replies,
                                        verbose=args.verbose,
                                        wake_word=wake_word,
                                    )
                                except URLError:
                                    pass
                    continue
                result = json.loads(recognizer.Result())
                transcript = str(result.get("text", "")).strip()
                if not transcript:
                    continue
                transcript = normalize_transcript(transcript, wake_word)
                now = time.time()
                if pending_fragment and (now - pending_fragment_at) <= FRAGMENT_JOIN_WINDOW_SEC:
                    transcript = f"{pending_fragment} {transcript}".strip()
                    pending_fragment = ""
                    pending_fragment_at = 0.0
                if transcript == wake_word:
                    if now - last_wake_sent < 1.5:
                        continue
                    last_wake_sent = now
                if transcript == last_text:
                    continue
                if _is_likely_fragment(transcript, wake_word):
                    pending_fragment = transcript
                    pending_fragment_at = now
                    continue
                if _should_block_while_tts(transcript, wake_word):
                    if args.verbose:
                        print(f"[gate] ignored while Danny speaking: {transcript}")
                    continue
                if _is_probable_tts_loopback(transcript, wake_word):
                    if args.verbose:
                        print(f"[echo] dropped loopback transcript: {transcript}")
                    continue
                if (
                    args.barge_in_stop
                    and _contains_wake_invocation(transcript, wake_word)
                    and (now - last_barge_in_stop_at) >= BARGE_IN_STOP_MIN_INTERVAL_SEC
                ):
                    request_tts_barge_in_stop(
                        api_base=api_base,
                        verbose=args.verbose,
                    )
                    last_barge_in_stop_at = now
                if _is_low_confidence_transcript(
                    transcript,
                    wake_word=wake_word,
                    avg_logprob=None,
                    avg_no_speech=None,
                ):
                    if args.verbose:
                        print(f"[stt] dropped low-confidence transcript: {transcript}")
                    continue
                last_text = transcript
                print(f"[you] {transcript}")
                try:
                    process_transcript(
                        api_base=api_base,
                        transcript=transcript,
                        speak_replies=args.speak_replies,
                        verbose=args.verbose,
                        wake_word=wake_word,
                    )
                except URLError:
                    print("[error] Backend request failed. Retrying on next phrase.")
    except KeyboardInterrupt:
        print("\nStopped voice daemon.")


def run_faster_whisper(args: argparse.Namespace, api_base: str) -> None:
    try:
        import numpy as np
    except ModuleNotFoundError:
        raise SystemExit(
            "numpy is not installed. Run: pip install -r requirements.voice.txt"
        )
    use_backend_stt = bool(args.backend_stt)
    WhisperModel = None
    if not use_backend_stt:
        try:
            from faster_whisper import WhisperModel as _WhisperModel
        except ModuleNotFoundError:
            raise SystemExit(
                "faster-whisper is not installed. Run: pip install -r requirements.voice.txt"
            )
        WhisperModel = _WhisperModel

    wake_word = str(args.wake_word or "danny").strip().lower()
    phrases = _load_custom_phrases(args.custom_phrases_file, args.custom_names)
    initial_prompt = _build_stt_prompt(wake_word, phrases)

    model = None
    backend_queue: queue.Queue[bytes | None] | None = None
    backend_worker_stop: Event | None = None
    backend_worker_thread: Thread | None = None
    if use_backend_stt:
        print(
            "Backend STT mode enabled: finalized PCM audio will be sent to /voice/process."
        )
        backend_queue = queue.Queue(maxsize=2)
        backend_worker_stop = Event()

        def _backend_sender_worker() -> None:
            while not backend_worker_stop.is_set():
                try:
                    item = backend_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    return
                try:
                    process_pcm16_audio(
                        api_base=api_base,
                        raw_pcm=item,
                        speak_replies=args.speak_replies,
                        verbose=args.verbose,
                        wake_word=wake_word,
                    )
                except URLError:
                    print("[error] Backend request failed. Retrying on next phrase.")

        backend_worker_thread = Thread(target=_backend_sender_worker, daemon=True)
        backend_worker_thread.start()
    else:
        cpu_threads = max(1, (os.cpu_count() or 4) // 2)
        print(
            f"Loading faster-whisper model '{args.fw_model}' "
            f"(device={args.fw_device}, compute_type={args.fw_compute_type}, threads={cpu_threads})"
        )
        model = WhisperModel(
            args.fw_model,
            device=args.fw_device,
            compute_type=args.fw_compute_type,
            cpu_threads=cpu_threads,
            num_workers=1,
        )
        # Warm-up once so first real utterance is faster.
        try:
            warm_audio = np.zeros(int(args.samplerate * 0.35), dtype=np.float32)
            _segments, _ = model.transcribe(
                warm_audio,
                language="en",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                without_timestamps=True,
            )
        except Exception:
            pass

    audio_queue: queue.Queue[bytes] = queue.Queue()
    device = None if not str(args.device).strip() else args.device
    blocksize = 1280  # 80ms @ 16kHz for faster endpointing
    chunk_ms = (blocksize / float(args.samplerate)) * 1000.0
    pre_roll_chunks = max(1, int(300 / chunk_ms))
    pre_roll: deque[bytes] = deque(maxlen=pre_roll_chunks)

    in_speech = False
    speech_chunks: list[bytes] = []
    speech_ms = 0.0
    silence_ms = 0.0
    last_text = ""
    last_wake_sent = 0.0
    pending_fragment = ""
    pending_fragment_at = 0.0
    last_barge_in_stop_at = 0.0
    noise_floor = max(1e-4, float(args.fw_end_threshold) / 2.0)
    # Keep endpointing responsive for assistant command-and-response.
    effective_min_silence_ms = min(max(220.0, float(args.fw_min_silence_ms)), 1200.0)
    calibration_samples: list[float] = []
    calibration_ms = 0.0
    calibration_target_ms = max(0.0, float(args.fw_calibrate_seconds) * 1000.0)
    calibrated = calibration_target_ms <= 0.0

    def clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    def compute_thresholds() -> tuple[float, float]:
        auto_start = noise_floor * max(1.0, float(args.fw_start_multiplier))
        auto_end = noise_floor * max(1.0, float(args.fw_end_multiplier))
        # Keep thresholds sensitive enough for normal speaking volume even
        # when ambient noise estimate spikes.
        start_threshold = clamp(
            min(float(args.fw_start_threshold), max(0.006, auto_start * 1.35)),
            0.004,
            0.03,
        )
        end_threshold = clamp(
            min(float(args.fw_end_threshold), max(0.003, auto_end * 1.35)),
            0.0025,
            max(0.0045, start_threshold * 0.85),
        )
        return start_threshold, end_threshold

    def callback(indata, frames, time, status) -> None:  # type: ignore[no-untyped-def]
        if status:
            print(f"[audio] {status}")
        audio_queue.put(bytes(indata))

    def flush_pending_fragment_if_due() -> None:
        nonlocal pending_fragment, pending_fragment_at, last_text
        if not pending_fragment:
            return
        now = time.time()
        if (now - pending_fragment_at) < FRAGMENT_JOIN_WINDOW_SEC:
            return
        transcript = pending_fragment
        pending_fragment = ""
        pending_fragment_at = 0.0
        if _is_low_confidence_transcript(
            transcript,
            wake_word=wake_word,
            avg_logprob=None,
            avg_no_speech=None,
        ):
            if args.verbose:
                print(f"[stt] dropped low-confidence fragment: {transcript}")
            return
        if transcript == last_text:
            return
        if _should_block_while_tts(transcript, wake_word):
            if args.verbose:
                print(f"[gate] ignored while Danny speaking: {transcript}")
            return
        last_text = transcript
        print(f"[you] {transcript}")
        try:
            process_transcript(
                api_base=api_base,
                transcript=transcript,
                speak_replies=args.speak_replies,
                verbose=args.verbose,
                wake_word=wake_word,
            )
        except URLError:
            print("[error] Backend request failed. Retrying on next phrase.")

    def transcribe_pcm16(raw_pcm: bytes) -> tuple[str, float | None, float | None]:
        if not raw_pcm:
            return "", None, None
        if model is None:
            return "", None, None
        audio = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = model.transcribe(
            audio,
            language="en",
            beam_size=max(1, int(args.fw_beam_size)),
            best_of=max(1, int(args.fw_beam_size)),
            temperature=0.0,
            # Endpointing is already handled in this daemon.
            # Disabling model VAD avoids extra mid-sentence splitting.
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=initial_prompt,
            without_timestamps=True,
        )
        text_parts: list[str] = []
        logprobs: list[float] = []
        no_speech_values: list[float] = []
        for segment in segments:
            part = str(segment.text).strip()
            if part:
                text_parts.append(part)
            avg_lp = getattr(segment, "avg_logprob", None)
            if isinstance(avg_lp, (float, int)):
                logprobs.append(float(avg_lp))
            no_speech = getattr(segment, "no_speech_prob", None)
            if isinstance(no_speech, (float, int)):
                no_speech_values.append(float(no_speech))
        transcript = " ".join(text_parts).strip()
        avg_logprob = (sum(logprobs) / len(logprobs)) if logprobs else None
        avg_no_speech = (
            sum(no_speech_values) / len(no_speech_values) if no_speech_values else None
        )
        return transcript, avg_logprob, avg_no_speech

    print("Voice daemon started (faster-whisper). Speak naturally. Press Ctrl+C to stop.")
    print("Tip: say only 'danny' to open session mode, then continue without wake word.")
    if device is not None:
        print(f"Using input device override: {device}")
    if args.verbose:
        print(
            "Endpointing: "
            f"start>{args.fw_start_threshold}, "
            f"end<{args.fw_end_threshold}, "
            f"silence={effective_min_silence_ms}ms"
        )
    if not calibrated:
        print(
            f"Calibrating ambient noise for {args.fw_calibrate_seconds:.1f}s. "
            "Please stay silent."
        )

    try:
        with sd.RawInputStream(
            samplerate=args.samplerate,
            blocksize=blocksize,
            device=device,
            dtype="int16",
            channels=1,
            callback=callback,
        ):
            while True:
                flush_pending_fragment_if_due()
                data = audio_queue.get()
                samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                if samples.size == 0:
                    continue
                rms = float(np.sqrt(np.mean((samples / 32768.0) ** 2)))
                start_threshold, end_threshold = compute_thresholds()

                if not calibrated:
                    calibration_samples.append(rms)
                    calibration_ms += chunk_ms
                    if calibration_ms >= calibration_target_ms:
                        sorted_samples = sorted(calibration_samples)
                        if sorted_samples:
                            idx = int(0.7 * (len(sorted_samples) - 1))
                            measured = sorted_samples[idx]
                            # Guard against bad calibration (speaking during calibration,
                            # fan noise spikes) that makes wake detection too insensitive.
                            if measured > 0.010:
                                noise_floor = 0.0038
                            else:
                                noise_floor = max(1e-4, min(measured, 0.0055))
                        calibrated = True
                        start_threshold, end_threshold = compute_thresholds()
                        print(
                            "Calibration complete: "
                            f"noise_floor={noise_floor:.5f}, "
                            f"start>{start_threshold:.5f}, "
                            f"end<{end_threshold:.5f}"
                        )
                    continue

                if not in_speech and rms < start_threshold * 0.9:
                    alpha = clamp(float(args.fw_noise_floor_alpha), 0.001, 0.2)
                    noise_floor = (1.0 - alpha) * noise_floor + alpha * rms
                    start_threshold, end_threshold = compute_thresholds()

                if not in_speech:
                    pre_roll.append(data)
                    if rms >= start_threshold:
                        # Do not stop TTS on arbitrary speech energy; we require
                        # wake-word evidence from transcription before barge-in.
                        in_speech = True
                        speech_chunks = list(pre_roll)
                        pre_roll.clear()
                        speech_ms = len(speech_chunks) * chunk_ms
                        silence_ms = 0.0
                    continue

                speech_chunks.append(data)
                speech_ms += chunk_ms
                if rms <= end_threshold:
                    silence_ms += chunk_ms
                else:
                    silence_ms = 0.0

                silence_target_ms = effective_min_silence_ms
                min_utterance_ms = float(args.fw_min_utterance_sec) * 1000.0
                if speech_ms >= 2400.0:
                    silence_target_ms = max(silence_target_ms, 560.0)
                if speech_ms >= 7000.0:
                    silence_target_ms = max(silence_target_ms, 800.0)
                if speech_ms >= 12000.0:
                    silence_target_ms = max(silence_target_ms, 950.0)
                reached_silence = (
                    silence_ms >= silence_target_ms
                    and speech_ms >= min_utterance_ms
                )
                reached_max = speech_ms >= float(args.fw_max_utterance_sec) * 1000.0
                if not (reached_silence or reached_max):
                    continue

                raw_pcm = b"".join(speech_chunks)
                in_speech = False
                speech_chunks = []
                speech_ms = 0.0
                silence_ms = 0.0

                if use_backend_stt:
                    if backend_queue is not None:
                        try:
                            backend_queue.put_nowait(raw_pcm)
                        except queue.Full:
                            # Keep newest audio chunk so interaction stays responsive.
                            try:
                                _ = backend_queue.get_nowait()
                            except queue.Empty:
                                pass
                            try:
                                backend_queue.put_nowait(raw_pcm)
                            except queue.Full:
                                pass
                    continue

                transcript, avg_logprob, avg_no_speech = transcribe_pcm16(raw_pcm)
                if not transcript:
                    continue
                transcript = normalize_transcript(transcript, wake_word)
                if _is_low_confidence_transcript(
                    transcript,
                    wake_word=wake_word,
                    avg_logprob=avg_logprob,
                    avg_no_speech=avg_no_speech,
                ):
                    if args.verbose:
                        print(
                            "[stt] dropped low-confidence transcript "
                            f"(logprob={avg_logprob}, no_speech={avg_no_speech}): {transcript}"
                        )
                    continue
                now = time.time()
                if pending_fragment and (now - pending_fragment_at) <= FRAGMENT_JOIN_WINDOW_SEC:
                    transcript = f"{pending_fragment} {transcript}".strip()
                    pending_fragment = ""
                    pending_fragment_at = 0.0
                if transcript == wake_word:
                    if now - last_wake_sent < 1.5:
                        continue
                    last_wake_sent = now
                if transcript == last_text:
                    continue
                if _is_likely_fragment(transcript, wake_word):
                    pending_fragment = transcript
                    pending_fragment_at = now
                    continue
                if _should_block_while_tts(transcript, wake_word):
                    if args.verbose:
                        print(f"[gate] ignored while Danny speaking: {transcript}")
                    continue
                if _is_probable_tts_loopback(transcript, wake_word):
                    if args.verbose:
                        print(f"[echo] dropped loopback transcript: {transcript}")
                    continue
                if (
                    args.barge_in_stop
                    and _contains_wake_invocation(transcript, wake_word)
                    and (now - last_barge_in_stop_at) >= BARGE_IN_STOP_MIN_INTERVAL_SEC
                ):
                    request_tts_barge_in_stop(
                        api_base=api_base,
                        verbose=args.verbose,
                    )
                    last_barge_in_stop_at = now
                last_text = transcript
                print(f"[you] {transcript}")
                try:
                    process_transcript(
                        api_base=api_base,
                        transcript=transcript,
                        speak_replies=args.speak_replies,
                        verbose=args.verbose,
                        wake_word=wake_word,
                    )
                except URLError:
                    print("[error] Backend request failed. Retrying on next phrase.")
    except KeyboardInterrupt:
        print("\nStopped voice daemon.")
    finally:
        if backend_worker_stop is not None:
            backend_worker_stop.set()
        if backend_queue is not None:
            try:
                backend_queue.put_nowait(None)
            except queue.Full:
                try:
                    _ = backend_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    backend_queue.put_nowait(None)
                except queue.Full:
                    pass
        if backend_worker_thread is not None and backend_worker_thread.is_alive():
            backend_worker_thread.join(timeout=0.6)


def main() -> None:
    args = parse_args()
    _apply_stt_profile_defaults(args)
    api_base = args.api_base.rstrip("/")

    if args.list_devices:
        devices = sd.query_devices()
        print("Audio devices (input-capable):")
        for idx, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            name = dev.get("name", "")
            default_sr = dev.get("default_samplerate", "")
            print(f"- {idx}: {name} (default_sr={default_sr})")
        return

    try:
        health = get_json(api_base, "/health")
    except URLError:
        raise SystemExit(
            f"Backend unreachable at {api_base}.\n"
            "Start FastAPI first, then re-run voice_daemon.\n"
            "Example: python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload"
        )

    print(f"Danny backend: {health.get('status')} ({api_base})")
    if args.backend_stt and args.engine == "vosk":
        print(
            "[warn] --backend-stt currently applies to --engine faster-whisper. "
            "Vosk mode will use local transcription."
        )
    if args.engine == "vosk":
        run_vosk(args, api_base)
    else:
        run_faster_whisper(args, api_base)


if __name__ == "__main__":
    main()
