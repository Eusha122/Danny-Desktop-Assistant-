from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tune microphone thresholds for Danny faster-whisper endpointing."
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
        "--ambient-seconds",
        type=float,
        default=3.0,
        help="Seconds of silence capture.",
    )
    parser.add_argument(
        "--speech-seconds",
        type=float,
        default=8.0,
        help="Seconds of normal speech capture.",
    )
    parser.add_argument(
        "--out",
        default="config/stt_profile.json",
        help="Output profile JSON path.",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List audio input devices and exit.",
    )
    return parser.parse_args()


def rms_from_chunk(raw: bytes) -> float:
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    norm = samples / 32768.0
    return float(np.sqrt(np.mean(norm * norm)))


def capture_rms_series(
    samplerate: int,
    seconds: float,
    device: str | None,
    prompt: str,
) -> list[float]:
    target_chunks = max(1, int(seconds * 10))  # 100ms blocksize below
    audio_queue: queue.Queue[bytes] = queue.Queue()
    series: list[float] = []

    def callback(indata, frames, timing, status) -> None:  # type: ignore[no-untyped-def]
        if status:
            print(f"[audio] {status}")
        audio_queue.put(bytes(indata))

    print(prompt)
    print(f"Capturing for {seconds:.1f}s...")
    with sd.RawInputStream(
        samplerate=samplerate,
        blocksize=1600,  # 100ms at 16kHz
        device=device,
        dtype="int16",
        channels=1,
        callback=callback,
    ):
        while len(series) < target_chunks:
            raw = audio_queue.get()
            series.append(rms_from_chunk(raw))
    return series


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    arr = np.array(values, dtype=np.float32)
    return float(np.percentile(arr, p))


def recommend_thresholds(ambient: list[float], speech: list[float]) -> dict[str, float]:
    amb_p70 = percentile(ambient, 70)
    amb_p95 = percentile(ambient, 95)
    sp_p30 = percentile(speech, 30)
    sp_p50 = percentile(speech, 50)

    # Keep thresholds stable and conservative for noisy rooms.
    base_start = max(amb_p95 * 2.2, (amb_p95 + sp_p30) / 2.0)
    base_end = max(amb_p70 * 1.8, amb_p95 * 1.2)
    start_threshold = min(max(base_start, 0.008), 0.08)
    end_threshold = min(max(min(base_end, start_threshold * 0.85), 0.004), 0.05)

    # Higher noise -> stricter multipliers and longer silence.
    noise_ratio = start_threshold / max(amb_p70, 1e-4)
    if noise_ratio < 2.4:
        start_multiplier = 3.6
        end_multiplier = 2.4
        min_silence_ms = 900
    elif noise_ratio < 3.2:
        start_multiplier = 3.3
        end_multiplier = 2.2
        min_silence_ms = 800
    else:
        start_multiplier = 3.0
        end_multiplier = 2.0
        min_silence_ms = 700

    return {
        "ambient_rms_p70": round(amb_p70, 6),
        "ambient_rms_p95": round(amb_p95, 6),
        "speech_rms_p30": round(sp_p30, 6),
        "speech_rms_p50": round(sp_p50, 6),
        "fw_start_threshold": round(start_threshold, 6),
        "fw_end_threshold": round(end_threshold, 6),
        "fw_start_multiplier": float(start_multiplier),
        "fw_end_multiplier": float(end_multiplier),
        "fw_min_silence_ms": int(min_silence_ms),
        "fw_calibrate_seconds": 2.5,
    }


def main() -> None:
    args = parse_args()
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

    device = None if not str(args.device).strip() else args.device
    print("Danny Mic Tuner")
    print("Step 1/2: keep silent (no speaking, no keyboard noise).")
    time.sleep(0.5)
    ambient = capture_rms_series(
        samplerate=args.samplerate,
        seconds=max(1.0, float(args.ambient_seconds)),
        device=device,
        prompt="Ambient capture started...",
    )

    print("Step 2/2: speak normally using assistant-style commands.")
    print("Example: danny open youtube, danny write a short essay about space.")
    time.sleep(0.8)
    speech = capture_rms_series(
        samplerate=args.samplerate,
        seconds=max(3.0, float(args.speech_seconds)),
        device=device,
        prompt="Speech capture started...",
    )

    profile = recommend_thresholds(ambient, speech)
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    print("\nTuning complete.")
    print(f"Saved profile: {output_path.resolve()}")
    print(json.dumps(profile, indent=2))
    print("\nRun Danny with these tuned values:")
    print(
        "python scripts/voice_daemon.py "
        "--engine faster-whisper "
        "--fw-model base.en "
        "--fw-compute-type int8 "
        f"--fw-start-threshold {profile['fw_start_threshold']} "
        f"--fw-end-threshold {profile['fw_end_threshold']} "
        f"--fw-start-multiplier {profile['fw_start_multiplier']} "
        f"--fw-end-multiplier {profile['fw_end_multiplier']} "
        f"--fw-min-silence-ms {profile['fw_min_silence_ms']} "
        f"--fw-calibrate-seconds {profile['fw_calibrate_seconds']} "
        '--custom-names "eusha,danny" '
        "--speak-replies"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(1)
